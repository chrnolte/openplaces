"""Manufactured homes: the calibrated morphology classifier that
scores a footprint's probability of being one, and the per-parcel
community flag read off the final classes."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from openplaces.core.tax_class import (
    TAX_CLASS_PARTS,
    TAX_SUBCLASS_PARTS,
    coalesce_tax_class,
    tax_class_columns,
)
from openplaces.io.curator import CurateState, _register


def aligned_homes(
    lot: pd.Series,
    aspect: pd.Series,
    bearing: pd.Series,
    *,
    min_aspect: float,
    window_degrees: float,
) -> pd.Series:
    """Largest group of a lot's long homes that share one orientation.

    Per row, for the row's lot: the most homes with an aspect of at
    least *min_aspect* whose long-axis bearings fit inside one window
    of *window_degrees*, on the circle of period 180 (a long axis has
    no direction, so 179 and 1 degree are 2 degrees apart). Every
    pairwise difference in the group is at most the window. Rows
    without a lot, an aspect or a bearing take no part.

    Parameters
    ----------
    lot : pandas.Series
        The lot of each home; pass only the rows that are homes.
    aspect : pandas.Series
        Long over short side of each home's bounding rectangle.
    bearing : pandas.Series
        Each home's long-axis bearing, degrees modulo 180.
    min_aspect : float
        Aspect from which a home counts as long.
    window_degrees : float
        Width of the window, at least 0 and under 180.

    Returns
    -------
    pandas.Series
        The group's size for each row's lot (0 where the lot has no
        long home), indexed like *lot*.
    """
    if not 0 <= window_degrees < 180:
        raise ValueError(f'window_degrees must be in [0, 180); got {window_degrees}.')
    aspect = pd.to_numeric(aspect, errors='coerce')
    bearing = pd.to_numeric(bearing, errors='coerce')
    long_ = (aspect >= min_aspect) & bearing.notna() & lot.notna()
    out = pd.Series(0, index=lot.index, dtype='int64')
    if not long_.any():
        return out
    codes, lots = pd.factorize(lot[long_])
    b = np.mod(bearing[long_].to_numpy(dtype=float), 180.0)
    # Every lot gets its own stretch of one number line, 512 wide, with
    # each bearing written twice, at b and at b + 180 (below 360), so a
    # window wrapping past 180 reads on as a plain interval. For each
    # home, the bearings in [b, b + window] of its own lot are counted
    # with two binary searches over the sorted line: O(m log m) for m
    # long homes, no loop over lots, and never a pair table. A window
    # under 180 cannot reach a home's own second copy.
    key = codes * 512.0 + b
    line = np.sort(np.concatenate([key, key + 180.0]))
    # Rounding slack, far below a degree and above the float spacing
    # of a key near 512 times the number of lots.
    slack = 1e-6
    upper = np.searchsorted(line, key + window_degrees + slack, side='right')
    lower = np.searchsorted(line, key - slack, side='left')
    per_lot = (
        pd.Series(upper - lower).groupby(codes).max().set_axis(lots[np.unique(codes)])
    )
    return lot.astype(object).map(per_lot).fillna(0).astype('int64')


def is_manufactured_home_park(
    homes: pd.Series,
    aligned: pd.Series,
    *,
    more_than: int = 3,
    homes_at_least: int | None = None,
    aligned_homes_at_least: int | None = None,
) -> pd.Series:
    """Whether a lot of manufactured homes is a park, per lot.

    The one place the park rule lives. Without *homes_at_least* or
    *aligned_homes_at_least*, a lot is a park where it holds more than
    *more_than* homes. With them: a park where it holds at least
    *homes_at_least* homes, or at least *aligned_homes_at_least* long
    homes sharing one orientation (*aligned*, from
    :func:`aligned_homes`).

    Parameters
    ----------
    homes : pandas.Series
        Manufactured homes per lot.
    aligned : pandas.Series
        Largest group of the lot's long homes inside one bearing
        window, aligned to *homes*.
    more_than : int, optional
        The count rule used when both arms are None (default 3).
    homes_at_least, aligned_homes_at_least : int, optional
        The count arm and the aligned-homes arm; None leaves an arm
        off.
    """
    homes = pd.to_numeric(homes, errors='coerce').fillna(0)
    if homes_at_least is None and aligned_homes_at_least is None:
        return homes > more_than
    park = pd.Series(False, index=homes.index)
    if homes_at_least is not None:
        park |= homes >= homes_at_least
    if aligned_homes_at_least is not None:
        group = pd.to_numeric(aligned, errors='coerce').fillna(0)
        park |= group >= aligned_homes_at_least
    return park


# Rewrites both columns on every row from the final classes, so it
# decides them in the building curate; the lot vote's flag that
# copy_from_curated_entity carries in is only written there. The lot
# side keeps a proxy until a second parcel pass reads this flag
# (plans/occupancy-and-dwellings-one-decider.md, O5).
@_register(
    'flag_manufactured_home_communities',
    phase='infer',
    reads=['occupancy_type', 'parcel_id', '{aspect_column}', '{bearing_column}'],
    writes=['{output}', '{count_column}'],
    decides=['{output}', '{count_column}'],
)
def flag_manufactured_home_communities(
    state: CurateState,
    min_homes: int = 3,
    output: str = 'manufactured_home_community',
    count_column: str = 'n_manufactured_homes_per_parcel',
    homes_at_least: int | None = None,
    aligned_homes_at_least: int | None = None,
    min_aspect: float = 2.5,
    bearing_window_degrees: float = 15.0,
    aspect_column: str = 'aspect_ratio',
    bearing_column: str = 'long_axis_bearing',
) -> CurateState:
    """Flag parcels whose manufactured-home footprints make a park.

    Recomputed from the FINAL footprint occupancy (after imagery, vote, and height
    refinement), so it reflects the richest manufactured-home evidence — a
    correction the one-pass parcel lane cannot see, since it runs before footprint
    curation. Written as footprint columns: a per-parcel count and a boolean flag,
    under the same name (*output*, default ``manufactured_home_community``) the
    parcel curation lane's own ``classify_parcel_land_use`` flag uses -- this
    step's value is the intentional final word, overwriting whatever
    ``copy_from_curated_entity`` relayed from the parcel lane earlier in this
    recipe (already consumed by then, see ``classify_occupancy_by_source_vote``). A
    future second parcel pass can write this correction back to the parcel
    dataset.

    The rule is :func:`is_manufactured_home_park`: with *homes_at_least*
    or *aligned_homes_at_least* set, a parcel is a park where it holds
    that many homes, or where at least *aligned_homes_at_least* of its
    homes with an aspect of *min_aspect* or more have long-axis bearings
    inside one window of *bearing_window_degrees*, modulo 180
    (:func:`aligned_homes`); otherwise where it holds more than
    *min_homes*.

    Parameters
    ----------
    min_homes : int, optional
        Without the two arms below, a parcel is a community when it carries
        strictly more than this many manufactured-home footprints (default
        3, i.e. 4+).
    output : str, optional
        Boolean community-flag column (default manufactured_home_community).
    count_column : str, optional
        Per-parcel manufactured-home count column
        (default n_manufactured_homes_per_parcel).
    homes_at_least : int, optional
        The count arm: a park from this many homes on.
    aligned_homes_at_least : int, optional
        The aligned-homes arm: a park from this many long homes sharing
        one orientation.
    min_aspect : float, optional
        Aspect from which a home counts as long (default 2.5).
    bearing_window_degrees : float, optional
        Width of the bearing window, degrees (default 15).
    aspect_column, bearing_column : str, optional
        A home's aspect and long-axis bearing (default aspect_ratio and
        long_axis_bearing, from derive_indicators' shape_metric, one
        rectangle for both).

    Raises
    ------
    ValueError
        With the aligned-homes arm on, where the parcel holds a
        manufactured home and either column is absent: every small park
        would otherwise read as a family lot without a word.
    """
    from openplaces.io.curator.occupancy import get_occupancy_config

    curated = state.curated
    # Prefer the globally-unique parcel_id over locally-scoped fallbacks (see
    # copy_from_curated_entity for why); grouping by a non-unique key
    # would silently pool unrelated parcels' counts together.
    parcel_col = next(
        (
            c
            for c in (
                'parcel_id',
                'parcel_id_local',
                'parcel_id_tax',
                'parcel_id_assessor',
            )
            if c in curated.columns
        ),
        None,
    )
    if parcel_col is None or 'occupancy_type' not in curated.columns:
        return state

    config = get_occupancy_config(state)
    mh_label = (
        config.get('rules', {})
        .get('manufactured_home_geometry', {})
        .get('class', 'Manufactured Home')
    )
    is_mh = curated['occupancy_type'].astype(object).eq(mh_label)
    lot = curated[parcel_col]
    counts = is_mh.astype(int).groupby(lot).transform('sum')
    curated[count_column] = counts.fillna(0).astype('int64')
    aligned = pd.Series(0, index=curated.index, dtype='int64')
    if aligned_homes_at_least is not None and is_mh.any():
        absent = [
            c for c in (aspect_column, bearing_column) if c not in curated.columns
        ]
        if absent:
            raise ValueError(
                f'flag_manufactured_home_communities: {", ".join(absent)} '
                'missing; derive it with derive_indicators (shape_metric) '
                'before this step, or leave aligned_homes_at_least unset.'
            )
        homes = is_mh.to_numpy()
        # Positions, not labels: the curated index need not be unique.
        home_lots = lot[homes].astype(object).reset_index(drop=True)
        group = aligned_homes(
            home_lots,
            curated.loc[homes, aspect_column].reset_index(drop=True),
            curated.loc[homes, bearing_column].reset_index(drop=True),
            min_aspect=min_aspect,
            window_degrees=bearing_window_degrees,
        )
        per_lot = group.groupby(home_lots).first()
        aligned = lot.astype(object).map(per_lot).fillna(0).astype('int64')
    curated[output] = is_manufactured_home_park(
        curated[count_column],
        aligned,
        more_than=min_homes,
        homes_at_least=homes_at_least,
        aligned_homes_at_least=aligned_homes_at_least,
    ).to_numpy()
    state.curated = curated

    if state.verbose:
        n_comm = int(curated.loc[curated[output], parcel_col].nunique())
        print(f'  flag_manufactured_home_communities: {n_comm:,} community parcels.')
    return state


def _exterior_vertex_counts(geoms: np.ndarray) -> np.ndarray:
    """Vertices of each polygon's exterior ring, closing point not counted.

    Holes are not counted, and anything but a single polygon (a
    multipolygon, a missing geometry) counts 0. An empty polygon counts
    -1, its empty ring's no coordinates less the closing point.
    """
    import shapely

    geoms = np.asarray(geoms, dtype=object)
    counts = np.zeros(len(geoms), dtype=np.int64)
    polygons = shapely.get_type_id(geoms) == shapely.GeometryType.POLYGON
    rings = shapely.get_exterior_ring(geoms[polygons])
    counts[polygons] = shapely.get_num_coordinates(rings) - 1
    return counts


#: Slack, in meters, on the envelope bound in `_nearest_distances`: far
#: above the rounding of a distance between coordinates of this size.
_ENVELOPE_SLACK_M = 1e-3


def _nearest_distances(tree, geoms: np.ndarray, n_rows: int) -> np.ndarray:
    """Each geometry's distance to its nearest other geometry within 200 m.

    Another geometry means another row: a duplicate outline is 0 m
    away. A geometry with none within 200 m reads 200.

    Parameters
    ----------
    tree : shapely.STRtree
        Tree built on *geoms*.
    geoms : numpy.ndarray
        Metric geometries, positionally.
    n_rows : int
        Number of geometries.
    """
    import shapely

    geoms = np.asarray(geoms, dtype=object)
    query, other = tree.query(geoms, predicate='dwithin', distance=200.0)
    apart = query != other
    query, other = query[apart], other[apart]
    if not len(query):
        return np.full(n_rows, 200.0)
    # Two geometries are never closer than their envelopes, so a pair
    # whose envelopes are farther apart than a distance already found
    # for its row cannot be that row's minimum. Measuring only the
    # others gives the same minimum as measuring every pair within
    # 200 m, at a fraction of the cost where buildings stand dense.
    bounds = shapely.bounds(geoms)
    gap_x = np.maximum(bounds[other, 0] - bounds[query, 2], 0.0)
    gap_x = np.maximum(gap_x, bounds[query, 0] - bounds[other, 2])
    gap_y = np.maximum(bounds[other, 1] - bounds[query, 3], 0.0)
    gap_y = np.maximum(gap_y, bounds[query, 1] - bounds[other, 3])
    gap = np.hypot(gap_x, gap_y)
    order = np.lexsort((gap, query))
    starts = np.r_[True, query[order][1:] != query[order][:-1]]
    closest = order[starts]
    found = np.full(n_rows, np.inf)
    found[query[closest]] = shapely.distance(
        geoms[query[closest]], geoms[other[closest]]
    )
    # A missing distance compares false, so its row keeps every pair.
    keep = ~(gap > found[query] + _ENVELOPE_SLACK_M)
    distances = shapely.distance(geoms[query[keep]], geoms[other[keep]])
    return (
        pd.Series(distances)
        .groupby(query[keep])
        .min()
        .reindex(range(n_rows), fill_value=200.0)
        .values
    )


def _score_manufactured_home_candidates(
    work,
    assessor_labels,
    *,
    mh_label,
    sf_label,
    aspect_min,
    area_max,
    plausible_aspect_min,
    plausible_area_max_m2,
    model_type,
    min_training_samples,
    verbose,
):
    """Score candidate footprints for manufactured-home probability.

    Runs the heavy morphology, neighborhood, and model work on the candidate
    subset only. Geometry is reprojected to a local metre-based CRS (centered on
    the data) so distances — ``dwithin`` queries and nearest neighbor — are
    correct regardless of the stored CRS. Returns a dict with the
    ``p_manufactured_home`` Series indexed like *work*.
    """
    import pandas as pd
    from shapely.strtree import STRtree
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC

    from openplaces.geo.polygon import local_metric_crs
    from openplaces.io.harmonizer.spine import get_oriented_dims

    orig_index = work.index
    work = work.reset_index(drop=True)
    assessor_labels = pd.Series(
        np.asarray(assessor_labels, dtype=object), index=work.index
    )
    n_rows = len(work)

    # Metric geometry for every distance/shape computation.
    geom = work.geometry.to_crs(local_metric_crs(work))
    area = pd.to_numeric(work['area_m2'], errors='coerce').to_numpy()
    perimeter = geom.length.values
    perimeter_sq = np.clip(perimeter**2, a_min=1e-6, a_max=None)
    compactness = 4 * np.pi * area / perimeter_sq

    dims = geom.map(get_oriented_dims)
    angle = np.array([x[0] for x in dims])
    length = np.array([x[1] for x in dims])
    width = np.array([x[2] for x in dims])
    width_clip = np.clip(width, a_min=1e-6, a_max=None)
    aspect_ratio = length / width_clip
    rectangularity = area / np.clip(length * width, a_min=1e-6, a_max=None)
    n_vertices = _exterior_vertex_counts(geom.values)

    # Prefer the globally-unique parcel_id over locally-scoped fallbacks, same
    # rationale as flag_manufactured_home_communities above. An explicit
    # preference tuple, not work.columns iteration order, so this doesn't
    # depend on incidental column placement.
    parcel_col = next(
        (
            c
            for c in (
                'parcel_id',
                'parcel_id_local',
                'parcel_id_tax',
                'parcel_id_assessor',
            )
            if c in work.columns
        ),
        None,
    )
    if parcel_col is not None and work[parcel_col].notna().any():
        n_structures_on_parcel = (
            work[parcel_col].map(work[parcel_col].value_counts()).values
        )
    else:
        n_structures_on_parcel = np.ones(n_rows)

    tree = STRtree(geom.values)
    idx_query, idx_tree = tree.query(geom.values, predicate='dwithin', distance=100.0)
    df_pairs = pd.DataFrame({'query_idx': idx_query, 'tree_idx': idx_tree})
    df_pairs_no_self = df_pairs[df_pairs['query_idx'] != df_pairs['tree_idx']]

    # Per-row neighbor statistics over the 100m pairs (positional, empty-safe).
    is_elongated = (aspect_ratio >= aspect_min) & (area <= area_max)
    q = df_pairs_no_self['query_idx'].to_numpy()
    t = df_pairs_no_self['tree_idx'].to_numpy()
    if len(q):
        index = range(n_rows)
        density = np.bincount(q, minlength=n_rows)[:n_rows]
        size_std = (
            pd.Series(area[t]).groupby(q).std(ddof=0).reindex(index, fill_value=0.0)
        ).to_numpy()
        orientation_std = (
            pd.Series(angle[t]).groupby(q).std(ddof=0).reindex(index, fill_value=0.0)
        ).to_numpy()
        share_elongated = (
            pd.Series(is_elongated[t].astype(float))
            .groupby(q)
            .mean()
            .reindex(index, fill_value=0.0)
        ).to_numpy()
    else:
        density = np.zeros(n_rows, dtype=int)
        size_std = np.zeros(n_rows)
        orientation_std = np.zeros(n_rows)
        share_elongated = np.zeros(n_rows)

    nn_dist = _nearest_distances(tree, geom.values, n_rows)

    features = pd.DataFrame(
        {
            'area': area,
            'perimeter': perimeter,
            'compactness': compactness,
            'length': length,
            'width': width,
            'aspect_ratio': aspect_ratio,
            'rectangularity': rectangularity,
            'n_vertices': n_vertices,
            'n_structures_on_parcel': n_structures_on_parcel,
            'local_density': density,
            'size_std': size_std,
            'orientation_std': orientation_std,
            'share_elongated': share_elongated,
            'nn_dist': nn_dist,
        }
    )

    # Tier 3: imagery predictions, if present.
    cv_prob = pd.Series(np.nan, index=work.index)
    cv_cols = [
        'p_manufactured_home_cv',
        'manufactured_home_cv',
        'occupancy_brails',
        'occupancy_type_brails',
    ]
    cv_col = next((c for c in cv_cols if c in work.columns), None)
    if cv_col is not None:
        if pd.api.types.is_numeric_dtype(work[cv_col]):
            cv_prob = pd.to_numeric(work[cv_col], errors='coerce')
        else:
            terms = work[cv_col].astype(str).str.upper()
            cv_prob.loc[terms.str.contains('MANUFACTURED|MOBILE', na=False)] = 1.0
            cv_prob.loc[terms.str.contains('SINGLE FAMILY|SINGLE-FAMILY', na=False)] = (
                0.0
            )

    # Tier 2: local footprint-morphology model.
    train_mask = assessor_labels.notna()
    n_mfg = int((assessor_labels == mh_label).sum())
    n_sf = int((assessor_labels == sf_label).sum())

    xgb_available = False
    if model_type == 'xgboost':
        try:
            from xgboost import XGBClassifier

            xgb_available = True
        except ImportError:
            model_type = 'calibrated_logistic'

    X = features.fillna(0.0)
    p_mfg_morph = pd.Series(0.0, index=work.index)
    model_trained = False

    if n_mfg >= min_training_samples and n_sf >= min_training_samples:
        X_train = X[train_mask.to_numpy()]
        y_train = (assessor_labels[train_mask] == mh_label).astype(int)

        if model_type == 'calibrated_logistic':
            model = LogisticRegression(
                solver='liblinear', max_iter=1000, random_state=42
            )
        elif model_type == 'random_forest':
            model = RandomForestClassifier(n_estimators=100, random_state=42)
        elif model_type == 'gradient_boosting':
            base_model = GradientBoostingClassifier(n_estimators=100, random_state=42)
            model = CalibratedClassifierCV(estimator=base_model, method='sigmoid', cv=3)
        elif model_type == 'svm':
            model = SVC(probability=True, random_state=42)
        elif model_type == 'xgboost' and xgb_available:
            from xgboost import XGBClassifier

            model = XGBClassifier(random_state=42, eval_metric='logloss')
        else:
            model = LogisticRegression(
                solver='liblinear', max_iter=1000, random_state=42
            )

        try:
            model.fit(X_train, y_train)
            if isinstance(model, LogisticRegression):
                coef = model.coef_[0]
                intercept = model.intercept_[0]
                z = X.mul(coef, axis=1).sum(axis=1) + intercept
                probs = 1.0 / (1.0 + np.exp(-z.to_numpy()))
                p_mfg_morph = pd.Series(probs, index=work.index)
            elif hasattr(model, 'predict_proba'):
                probs = model.predict_proba(X)
                p_mfg_morph = pd.Series(probs[:, 1], index=work.index)
            else:
                p_mfg_morph = pd.Series(model.predict(X), index=work.index, dtype=float)
            model_trained = True
        except Exception as e:
            if verbose:
                print(
                    f'    Failed to fit model {model_type}: {e}. '
                    f'Falling back to rule-based morphology.'
                )

    if not model_trained:
        # Fallback rule-based morphology classifier. The area term grades
        # over the full plausible range: an earlier /100 denominator
        # saturated it at 0.5 for everything under
        # plausible_area_max_m2 - 100 (~150 m2), so a shed, a single-wide
        # and a bungalow all scored alike and p >= 0.5 fired on 17-58% of
        # all footprints per county. Graded continuously, a high p needs
        # genuine elongation AND a genuinely small area together.
        aspect = X['aspect_ratio']
        area_val = X['area']
        aspect_score = np.clip((aspect - 1.5) / 1.0, 0, 1) * 0.5
        area_score = (
            np.clip((plausible_area_max_m2 - area_val) / plausible_area_max_m2, 0, 1)
            * 0.5
        )
        p_mfg_morph = aspect_score + area_score
        model_type = 'rule_based_fallback'

    # Integrate all tiers into a probability and provenance (vectorized).
    plausible_dim = (features['area'] <= plausible_area_max_m2) & (
        features['aspect_ratio'] >= plausible_aspect_min
    )

    is_candidate = (assessor_labels == mh_label) | (p_mfg_morph >= 0.5)
    # The 100 m pairs of the neighbor statistics above, not a second
    # query of the same tree.
    if len(q) > 0:
        cand_vals = is_candidate.to_numpy().astype(int)
        nearby_cands = (
            pd.Series(cand_vals[t])
            .groupby(q)
            .sum()
            .reindex(range(n_rows), fill_value=0)
            .to_numpy()
        )
    else:
        nearby_cands = np.zeros(n_rows, dtype=int)
    cluster_support = (nearby_cands >= 2) | (
        features['n_structures_on_parcel'].to_numpy() >= 3
    )

    assessor_mh = (assessor_labels == mh_label).to_numpy()
    assessor_sf = (assessor_labels == sf_label).to_numpy()
    morph = p_mfg_morph.to_numpy()
    cv = cv_prob.to_numpy(dtype=float)
    plausible = plausible_dim.to_numpy()

    rule_sf = assessor_sf & ~((morph > 0.75) & plausible)
    decided = assessor_mh | rule_sf
    cv_valid = ~decided & ~np.isnan(cv) & (cv >= 0.5) & plausible
    morph_cluster = ~decided & ~cv_valid & (morph >= 0.5) & cluster_support

    conditions = [assessor_mh, rule_sf, cv_valid, morph_cluster]
    p_mfg_out = pd.Series(
        np.select(
            conditions, [np.ones(n_rows), np.zeros(n_rows), cv, morph], default=morph
        ),
        index=work.index,
    )

    return {
        'p_manufactured_home': pd.Series(p_mfg_out.to_numpy(), index=orig_index),
    }


#: Where the parcel's use text is read, in order; the first present
#: entry is used. Crosswalked-vocabulary variants first: the ruleset is
#: matched with coerce_to_class, which honours no `reviewed` flag, so
#: an unreviewed rule such as `\bMH\b` would otherwise fire on a raw
#: land-use code that merely contains those letters. A tuple is the
#: assessor's class read from its parts (`core.tax_class`).
PARCEL_USE_COLUMNS = (
    'tax_class_text_parcel',
    'tax_class_text',
    tuple(tax_class_columns(TAX_SUBCLASS_PARTS, '_parcel')),
    'tax_class_label_parcel',
    tuple(tax_class_columns(TAX_CLASS_PARTS, '_parcel')),
    TAX_SUBCLASS_PARTS,
    'tax_class_label',
    TAX_CLASS_PARTS,
)


def _flat_names(entries) -> list[str]:
    """Every column name of *entries*, tuples spelled out."""
    names = []
    for entry in entries:
        names += [entry] if isinstance(entry, str) else list(entry)
    return names


def _first_present(frame, entries) -> pd.Series | None:
    """The first entry of *entries* present on *frame*, as one series.

    A name is read as it is; a tuple of names is coalesced per row
    (`core.tax_class.coalesce_tax_class`). None where none is present.
    """
    for entry in entries:
        if isinstance(entry, str):
            if entry in frame.columns:
                return frame[entry]
            continue
        values = coalesce_tax_class(frame, tuple(entry))
        if values is not None:
            return values
    return None


def _classifier_writes(args) -> list[str]:
    """The class and its sidecar, where the step is told to write them."""
    if not args.get('update_occupancy'):
        return []
    return ['occupancy_type', 'occupancy_type_source']


# The probability is rebuilt on every row, so it is decided; area_m2
# is written only where absent, and the class only on request, as a
# correction of the rows the classifier claims.
@_register(
    'classify_manufactured_homes',
    phase='infer',
    reads=[
        '{class_column}',
        'area_m2',
        *_flat_names(PARCEL_USE_COLUMNS),
        'damage_category',
    ],
    writes=['p_manufactured_home', 'area_m2', _classifier_writes],
    decides=['p_manufactured_home'],
)
def classify_manufactured_homes(
    state: CurateState,
    ruleset: str | None = None,
    model_type: str = 'calibrated_logistic',
    min_training_samples: int = 10,
    plausible_aspect_min: float = 1.8,
    plausible_area_max_m2: float = 250.0,
    update_occupancy: bool = False,
    class_column: str = 'occupancy_type',
) -> CurateState:
    """Estimate manufactured vs single-family probability from a 3-tier model.

    Emits the ``p_manufactured_home`` evidence column. Class names and the
    geometry thresholds come from the recipe ``occupancy`` block; assessor labels
    come from the shared keyword *ruleset*, so this step stays vocabulary-neutral.
    By default it does not assign ``occupancy_type`` — the generic
    ``resolve_by_vote`` step weighs ``p_manufactured_home`` against the other
    indicators and makes the canonical call.

    Parameters
    ----------
    state : CurateState
        The curation state with the target GeoDataFrame in state.curated.
    ruleset : str, optional
        Filename of the keyword ruleset CSV (beside the curate recipe) used to
        derive Tier 1 assessor labels from the parcel use column. When omitted,
        Tier 1 is inactive and the morphology model relies on its fallback.
    model_type : str, optional
        Type of footprint morphology classifier:
        'calibrated_logistic' (default), 'random_forest', 'gradient_boosting',
        'svm', or 'xgboost' (if installed).
    min_training_samples : int, optional
        Minimum number of assessor-labeled structures for each class to train
        the local morphology model. If not met, falls back to a rule-based
        scoring model. With 0 labels of a class the fit fails and the fixed
        score is used anyway, so the number matters only for a unit with 1
        to 9 labels of a class. No recipe sets it, and set to 0 it changed
        nothing on the 13 units of plans/rule-thresholds-inventory.md:

        Measured 2026-11-24 on US-PA-HU: at 0, 0 of 54,297 rows change.

        To settle: a national count of roll labels per class and unit; if
        no unit has 1 to 9, the number does no work.
    plausible_aspect_min, plausible_area_max_m2 : float, optional
        Relaxed geometry envelope (aspect ratio at least, area at most) used to
        gate imagery/morphology overrides of assessor labels. The trained
        model may overrule a roll's Single-Family label only on an outline
        at least *plausible_aspect_min* times as long as wide; below 1.8 the
        fixed score cannot exceed 0.75, so only the trained model is affected.
        It is looser than the recipe's aspect_min (2.5) on purpose and is not
        aligned with it (plans/rule-thresholds-inventory.md, section 8.4).
        Largest unit of the 13 in that plan, with the aspect minimum at 0:

        Measured 2026-11-24 on US-TX-GAL: at 0, 14 buildings change.
    update_occupancy : bool, optional
        If True, also writes the manufactured/single-family call straight into
        ``occupancy_type``. Default False: leave that to ``resolve_by_vote``.
    class_column : str, optional
        Class column whose known non-residential classes leave a row out
        of the estimate (default `occupancy_type`). The building curate
        runs this step before its class is decided and names the class
        its sources give (`occupancy_type_prevote`).
    """

    from openplaces.io.curator.occupancy import (
        coerce_to_class,
        get_occupancy_config,
        load_ruleset,
    )

    curated = state.curated
    if curated.empty:
        return state

    # Vocabulary and thresholds from the recipe occupancy block.
    config = get_occupancy_config(state)
    rule_cfg = config.get('rules', {})
    geom_rule = rule_cfg.get('manufactured_home_geometry', {})
    mh_label = geom_rule.get('class', 'Manufactured Home')
    sf_label = rule_cfg.get('single_family_dwellings', {}).get('class', 'Single-Family')
    aspect_min = float(geom_rule.get('aspect_min', 2.5))
    area_max = float(geom_rule.get('area_max_m2', 185.0))

    # --- Tier 1 assessor labels (cheap keyword coercion; computed for all rows
    # so the candidate gate and the morphology model can both use them) ---
    assessor_labels = pd.Series(pd.NA, index=curated.index, dtype=object)
    use_values = _first_present(curated, PARCEL_USE_COLUMNS)
    if use_values is not None and ruleset is not None:
        coerced = coerce_to_class(use_values, load_ruleset(state, ruleset))
        assessor_labels = coerced.where(coerced.isin([mh_label, sf_label]))

    if 'area_m2' not in curated.columns:
        from openplaces.core.schema import is_synthetic_geometry
        from openplaces.geo.polygon import get_areas

        area_mask = ~is_synthetic_geometry(curated, state.recipe.get('entity'))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            curated['area_m2'] = get_areas(curated, unit='m2', mask=area_mask)

    # --- Candidate gate ---
    # Manufactured vs single-family discrimination only applies to small
    # residential footprints; structures that are large, or positively classified
    # as non-residential, are never manufactured homes. Restrict the heavy
    # morphology / neighborhood / model / clustering work to candidates (plus any
    # assessor-labeled row, so the model keeps both-class training data). Each
    # clause filters: `is_small` drops large structures, `not_nonresidential`
    # drops known commercial/industrial, `has_label` adds back labeled rows.
    residential_classes = set(config.get('residential_classes', []))
    # Secondary footprints (non-primary structures, common for park homes the
    # priority rule demoted) must stay eligible so they get a real probability.
    secondary_class = config.get('secondary_class')
    keep_classes = residential_classes | (
        {secondary_class} if secondary_class else set()
    )
    area_vals = pd.to_numeric(curated['area_m2'], errors='coerce')
    is_small = area_vals <= plausible_area_max_m2
    if class_column in curated.columns and residential_classes:
        occ = curated[class_column].astype(object)
        # Unknown occupancy is kept (cannot be ruled out); only a known class
        # outside the residential/secondary set is excluded.
        not_nonresidential = occ.isna() | occ.isin(keep_classes)
    else:
        grp = _first_present(
            curated, ('tax_class_label_parcel', TAX_CLASS_PARTS, 'damage_category')
        )
        if grp is not None:
            grp = grp.astype(object)
            not_nonresidential = grp.isna() | grp.str.startswith('Residential').fillna(
                False
            )
        else:
            not_nonresidential = pd.Series(True, index=curated.index)
    has_label = assessor_labels.notna()
    candidate = (is_small & not_nonresidential) | has_label

    if state.verbose:
        print(
            f'  classify_manufactured_homes: {int(candidate.sum()):,} candidates of '
            f'{len(curated):,} structures (small={int(is_small.sum()):,}, '
            f'not-nonresidential={int(not_nonresidential.sum()):,}, '
            f'assessor-labeled={int(has_label.sum()):,}); model_type={model_type}'
        )

    # Full-length output defaults to "not a manufactured home"; candidates are
    # scored on a reprojected metric geometry inside the helper.
    p_mfg_out = pd.Series(0.0, index=curated.index)
    if candidate.any():
        scored = _score_manufactured_home_candidates(
            curated.loc[candidate],
            assessor_labels.loc[candidate],
            mh_label=mh_label,
            sf_label=sf_label,
            aspect_min=aspect_min,
            area_max=area_max,
            plausible_aspect_min=plausible_aspect_min,
            plausible_area_max_m2=plausible_area_max_m2,
            model_type=model_type,
            min_training_samples=min_training_samples,
            verbose=state.verbose,
        )
        idx = scored['p_manufactured_home'].index
        p_mfg_out.loc[idx] = scored['p_manufactured_home']

    curated['p_manufactured_home'] = p_mfg_out.astype(float)
    p_sf_out = 1.0 - p_mfg_out

    # --- Optional: write the call straight into occupancy_type ---
    # Off by default: resolve_by_vote owns the canonical occupancy decision and
    # weighs p_manufactured_home against the other indicators.
    if update_occupancy:
        mask_mfg = p_mfg_out >= 0.5
        mask_sf = (p_sf_out >= 0.5) & (curated.get('occupancy_type') == mh_label)

        occ = (
            curated['occupancy_type'].astype(object).copy()
            if 'occupancy_type' in curated.columns
            else pd.Series(pd.NA, index=curated.index, dtype=object)
        )
        occ.loc[mask_mfg] = mh_label
        occ.loc[mask_sf] = sf_label
        curated['occupancy_type'] = pd.Categorical(occ)
        from openplaces.io.curator.provenance import record_source

        record_source(curated, 'occupancy_type', mask_mfg | mask_sf, 'classifier')

    state.curated = curated
    if state.verbose:
        mfg_cnt = int((p_mfg_out >= 0.5).sum())
        sf_cnt = int((p_sf_out >= 0.5).sum())
        print(
            f'  classify_manufactured_homes: classified {mfg_cnt:,} manufactured '
            f'homes and {sf_cnt:,} single family homes.'
        )

    return state
