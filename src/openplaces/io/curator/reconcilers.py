"""Curation steps that resolve conflicts between competing source columns.

Reconciliation picks (or blends) a single canonical value when two or more
columns disagree. It is distinct from imputation (filling missing values) and
inference (deriving a brand-new concept).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from openplaces.io.curator import CurateState, _register
from openplaces.table import summarize_conflicts


def _source_token(col: str, default: str | None = None) -> str:
    """Return the provenance token for *col*: its source suffix, or *default*.

    A column with no provenance suffix at all (e.g. a bare canonical name
    like ``structure_value``) falls back to *default* when given, else to
    *col* itself. An imputed-evidence column (``land_value_market_imputed_parcel``)
    has no single token: :func:`pick_first_value` carries its own per-row
    sidecar instead (:func:`_imputed_column_tokens`).
    """
    from openplaces.io.curator.formatters import _split_source

    token = _split_source(col)[1]
    if token is not None:
        return token
    return col if default is None else default


def _imputed_column_tokens(curated, col: str) -> pd.Series:
    """The per-row tokens of an imputed-evidence column *col*.

    A column such as ``land_value_market_imputed`` is a passthrough of the
    source's real value on most rows and an estimate only on the rest
    (see :func:`~openplaces.io.curator.land_value.impute_land_value`), so
    only its own ``{col}_source`` sidecar says which rows were filled and
    how. Its *name* says neither: a token read from the name marked
    assessed values imputed, and named no method. No shipping recipe
    lists such a column in a priority.

    Raises
    ------
    ValueError
        If *col* has no sidecar.
    """
    from openplaces.io.curator.provenance import source_column

    side = source_column(col)
    if side not in curated.columns:
        raise ValueError(
            f'pick_first_value: {col!r} holds estimates but has no {side!r}, '
            'so the rows it supplies cannot say whether, or how, they were '
            'filled. Carry the sidecar onto the frame, or list a column '
            'that has one.'
        )
    return curated[side].astype(object)


def find_placeholder_values(
    values: pd.Series,
    below: float,
    min_count: int = 50,
    window: float = 25,
    ratio: float = 10,
) -> list[float]:
    """Return the values of a column that stand alone as a spike.

    A source that knows no year often writes one fixed year instead of
    leaving the cell empty. Where that year is inside the plausible
    range, a range cannot tell it from a real one; its distribution
    can. A real old year has neighbors: a county with buildings of
    1790 has buildings of the 1780s and 1800s too. A placeholder has
    none: thousands of rows on one year and almost nothing near it.

    A value is returned where it lies below *below*, at least
    *min_count* rows state it, and they are at least *ratio* times the
    rows stating any other value within *window* of it. Nothing is
    compared across sources or units: the test reads one column of the
    table at hand.

    Only values below *below* are tested, because the test is unsafe
    for recent years: a source that labels one subdivision states one
    recent year and little near it, and that year is real.

    Parameters
    ----------
    values : pandas.Series
        One candidate column; text that is no number counts as missing.
    below : float
        Only values under this are tested.
    min_count : int, optional
        The least rows a value needs to be tested (default 50).
    window : float, optional
        How far, on either side, other values count as neighbors
        (default 25).
    ratio : float, optional
        How many times the neighbors' rows the value's rows must be
        (default 10).

    Returns
    -------
    list of float
        The placeholder values, ascending; empty where there is none.
    """
    numbers = pd.to_numeric(values, errors='coerce').dropna()
    counts = numbers.value_counts()
    found = []
    for value, n in counts[(counts.index < below) & (counts >= min_count)].items():
        near = (counts.index >= value - window) & (counts.index <= value + window)
        neighbors = int(counts[near].sum()) - int(n)
        if n >= ratio * neighbors:
            found.append(float(value))
    return sorted(found)


@_register(
    'pick_first_value',
    phase='reconcile',
    reads=[lambda args: [c for cols in args['priority'].values() for c in cols]],
    writes=['{priority:keys}', '{priority:keys}_source'],
    decides=['{priority:keys}'],
    deprecated=('reconcile_values',),
)
def pick_first_value(
    state: CurateState,
    priority: dict[str, list[str]],
    valid_range: dict[str, list[float]] | None = None,
    placeholder_below: dict[str, float] | None = None,
) -> CurateState:
    """Pick each target's first present value from source columns, in order.

    For every target feature, the first non-null value across the listed
    source columns wins. Source columns are given by their explicit,
    already-suffixed names so the selection is unambiguous.

    Parameters
    ----------
    priority : dict of {feature: [source_column, ...]}
        Each key is the canonical output column; the value is an ordered list of
        existing source columns to try. Missing columns are skipped.

        Example::

            priority:
              n_dwellings: [n_dwellings_overture, n_dwellings_parcel]
              year_built: [year_built_parcel, year_built_footprint_ncdps]
              improvement_value_market: [improvement_value_market_parcel]
    valid_range : dict of {feature: [min, max] or str}, optional
        Inclusive plausibility bounds per feature, as two numbers or
        the name of a shared range (`YEAR_BUILT_RANGE`,
        `core.attribute_registry.NAMED_RANGES`). An out-of-range value
        in a candidate column is treated as missing, so selection falls
        through to the next source instead of shipping a sentinel (an
        assessor roll's year_built of 1 or 1000 meaning "unknown"), and
        provenance credits the source that actually supplied the value.
    placeholder_below : dict of {feature: number}, optional
        Per feature, the value under which a candidate column is
        searched for a placeholder inside the range: one value that
        thousands of rows state and almost none state anything near
        (:func:`find_placeholder_values`, each candidate column of the
        unit on its own). Such a value is treated as missing, like an
        out-of-range one. `{year_built: 1800}` reads a county's 1600
        on 6,069 buildings as no year and keeps a town's real 1700s,
        which have neighbors.
    """
    from openplaces.core.attribute_registry import resolve_valid_range
    from openplaces.io.curator.provenance import record_source, record_sources

    curated = state.curated
    for feature, source_cols in priority.items():
        cols = [c for c in source_cols if c in curated.columns]
        if not cols:
            continue
        sub = curated[cols]
        bounds = (valid_range or {}).get(feature)
        if bounds is not None:
            lo, hi = resolve_valid_range(bounds)
            numeric = sub.apply(pd.to_numeric, errors='coerce')
            sub = sub.where(numeric.ge(lo) & numeric.le(hi))
        below = (placeholder_below or {}).get(feature)
        if below is not None:
            for col in cols:
                found = find_placeholder_values(sub[col], below)
                if not found:
                    continue
                hit = pd.to_numeric(sub[col], errors='coerce').isin(found)
                sub = sub.assign(**{col: sub[col].mask(hit)})
                if state.verbose:
                    print(
                        f'  pick_first_value: {col} placeholder '
                        f'{found} on {int(hit.sum()):,d} rows, read as missing'
                    )
        curated[feature] = sub.bfill(axis=1).iloc[:, 0]
        # Record which source column supplied each chosen value: the token is the
        # winning column's provenance suffix (parcel/nsi/overture).
        notnull = sub.notna()
        has_value = notnull.any(axis=1)
        winning = notnull.idxmax(axis=1)
        for col in cols:
            mask = has_value & winning.eq(col)
            if not mask.any():
                continue
            if '_imputed' in col:
                record_sources(
                    curated,
                    feature,
                    _imputed_column_tokens(curated, col),
                    mask=mask,
                    clear_missing=True,
                )
            else:
                record_source(curated, feature, mask, _source_token(col))
    state.curated = curated
    return state


def _resolve_admin_group(
    state: CurateState, curated, admin_level: int
) -> pd.Series | None:
    """Return a per-row admin-unit id `Series` at *admin_level*, or `None`.

    `None` means every row of *curated* belongs to the same admin unit --
    either because *admin_level* is at or above the level this curate call
    already processes one unit of (see :func:`impute_land_value`'s note that
    each call already processes exactly one admin unit, with no per-row
    admin id column required), or because a finer per-row group could not be
    resolved (no usable geometry, or no admin boundaries at that level) --
    callers should then treat the whole chunk (`state.admin_id`) as one
    group.

    When a finer level is requested and an ``admin{admin_level}_id`` column
    isn't already present, one is derived by spatially joining each row's
    centroid to :func:`~openplaces.io.readers.get_admin`'s boundaries for
    *admin_level* within `state.admin_id` -- the same fallback path
    :func:`~openplaces.io.enricher.parcels._resolve_calibrate_group_col`
    uses for town-level grouping. Never raises.
    """
    if admin_level <= state.admin_id.get_level():
        return None

    existing_col = f'admin{admin_level}_id'
    if existing_col in curated.columns:
        return curated[existing_col]

    geom = getattr(curated, 'geometry', None)
    if geom is None or geom.isna().all():
        return None

    try:
        from openplaces.io.readers import get_admin

        units = get_admin(state.admin_id, admin_level, geom=True)
    except Exception:
        return None
    if units.empty:
        return None

    import warnings

    import geopandas as gpd

    with warnings.catch_warnings():
        # Coarse "which admin unit is this footprint in" -- a geographic-CRS
        # centroid is imprecise by at most a few meters, irrelevant next to
        # an admin unit's own size, so this is safe to silence rather than
        # reproject first.
        warnings.filterwarnings('ignore', 'Geometry is in a geographic CRS')
        centroids = geom.centroid
    points = gpd.GeoDataFrame(
        geometry=centroids, index=curated.index, crs=curated.crs
    ).to_crs(units.crs)
    joined = gpd.sjoin(points, units[['geometry']], how='left', predicate='within')
    id_col = existing_col if existing_col in joined.columns else 'index_right'
    return joined[id_col].reindex(curated.index)


# Emptying a cell is a decision about it, but the column is decided by
# the step that wrote it (in the building curate,
# split_curated_values), and a recipe declares one decider per
# column, so this gate declares only that it writes
# (plans/account-values-one-deciding-step.md, V1).
@_register(
    'empty_selected_cells',
    phase='reconcile',
    reads=[
        '{condition_column}',
        lambda args: [
            i['column']
            for i in args.get('indicators') or ()
            if isinstance(i, dict) and isinstance(i.get('column'), str)
        ],
    ],
    writes=['{column}', '{column}_source'],
    deprecated=('suppress_where',),
)
def empty_selected_cells(
    state: CurateState,
    column: str | list[str],
    condition_column: str | None = None,
    condition_value: object = True,
    indicators: list[dict] | None = None,
) -> CurateState:
    """Empty the listed cells, and their source labels, where a condition holds.

    A generic evidence-validity gate: some upstream determination (e.g. a
    land-use classification) can invalidate an otherwise-present value
    without itself being a competing source to reconcile against. Distinct
    from ``pick_first_value`` (picks among several present sources) and
    imputation (fills a *missing* value) — this only removes a value that
    should not have been trusted in the first place.

    The condition is *condition_column* equal to *condition_value*, every
    entry of *indicators* holding, or both together. A nulled cell's
    provenance sidecar is cleared with it, because a null cell has no
    source.

    Parameters
    ----------
    column : str or list of str
        Column(s) to null out. An absent column is skipped.
    condition_column : str, optional
        Column whose value triggers the suppression.
    condition_value : optional
        Value that triggers suppression (default ``True``, for a boolean
        flag column).
    indicators : list of dict, optional
        Predicates in the shared voting vocabulary
        (:func:`~openplaces.io.curator.indicators.evaluate_indicator`),
        all of which must hold. They allow a condition over several
        columns, which the equality test cannot express: a value on a
        geometry too small to be the building it is valued as, say.
    """
    import numpy as np

    from openplaces.io.curator.indicators import evaluate_indicator
    from openplaces.io.curator.provenance import source_column

    if condition_column is None and not indicators:
        raise ValueError('empty_selected_cells needs a condition_column or indicators.')

    curated = state.curated
    if condition_column is not None and condition_column not in curated.columns:
        return state

    condition = pd.Series(True, index=curated.index)
    if condition_column is not None:
        condition &= (
            curated[condition_column].astype(object) == condition_value
        ).fillna(False)
    for indicator in indicators or []:
        condition &= evaluate_indicator(curated, indicator)

    columns = [column] if isinstance(column, str) else list(column)
    n_suppressed = {}
    for col in columns:
        if col not in curated.columns:
            continue
        mask = condition & curated[col].notna()
        if mask.any():
            curated.loc[mask, col] = np.nan
            side = source_column(col)
            if side in curated.columns:
                curated[side] = curated[side].astype(object)
                curated.loc[mask, side] = pd.NA
        n_suppressed[col] = int(mask.sum())
    state.curated = curated

    if state.verbose:
        print(f'  empty_selected_cells: suppressed {n_suppressed}.')
    return state


REVIEWED_CORRECTION_SOURCE = 'reviewed_correction'


def _corrected_columns(arguments: dict) -> list[str]:
    """The columns a corrections sidecar names, with their sidecars.

    Read from the sidecar the step's `corrections_id` names, so a
    lineage query lists the step beside the columns it sets and no
    other. A sidecar that cannot be read declares every column.
    """
    from openplaces.io.curator.provenance import source_column
    from openplaces.recipe import get_recipe_by_id

    try:
        table = get_recipe_by_id(arguments['corrections_id'], dtype=str)
        named = sorted(set(table['column'].dropna()))
    except (KeyError, FileNotFoundError, OSError, ValueError, TypeError):
        return ['*']
    return [*named, *(source_column(c) for c in named)]


# The columns it sets are named by the sidecar's rows, which its
# declaration reads, and it decides none: each cell it sets overrides
# one entity's decided value.
@_register(
    'apply_reviewed_corrections',
    phase='infer',
    reads=['{id_column}'],
    writes=[_corrected_columns],
)
def apply_reviewed_corrections(
    state: CurateState,
    corrections_id: str,
    id_column: str,
) -> CurateState:
    """Set listed cells to values a person checked against a cited source.

    For the single entity no rule gets right and no source corrects: a
    long-term care hospital the address points count as two dwellings,
    say. Each row of the sidecar names one entity, one column, the value
    and the evidence, so the correction is reviewable in a diff and the
    cell says where it came from (``{column}_source`` is
    ``reviewed_correction``). An empty value sets the cell missing.

    The sidecar is keyed by entity id, and a footprint's id is minted
    from its outline, so a listed id can vanish when the footprint layer
    is rebuilt from another source. Such rows are reported, never
    silently dropped, so the correction can be re-keyed.

    Parameters
    ----------
    corrections_id : str
        Recipe id of the sidecar CSV, with columns *id_column*,
        ``column``, ``value`` and ``reason``.
    id_column : str
        Entity id the sidecar is keyed by: a column of the curated
        table, or its index name.
    """
    import warnings

    from openplaces.io.curator.provenance import source_column
    from openplaces.recipe import get_recipe_by_id

    table = get_recipe_by_id(corrections_id, dtype=str)
    curated = state.curated
    ids = (
        curated[id_column]
        if id_column in curated.columns
        else pd.Series(curated.index, index=curated.index)
    ).astype('string')
    applied, missing = 0, []
    for row in table.itertuples(index=False):
        entity_id = getattr(row, id_column)
        mask = (ids == entity_id).fillna(False)
        if not mask.any():
            missing.append(entity_id)
            continue
        col, value = row.column, row.value
        if col in curated.columns and pd.api.types.is_numeric_dtype(curated[col]):
            value = pd.to_numeric(value, errors='raise') if pd.notna(value) else np.nan
        elif pd.isna(value):
            value = pd.NA
        if col not in curated.columns:
            curated[col] = pd.Series(pd.NA, index=curated.index, dtype=object)
        elif isinstance(curated[col].dtype, pd.CategoricalDtype):
            curated[col] = curated[col].astype(object)
        curated.loc[mask, col] = value
        side = source_column(col)
        if side not in curated.columns:
            curated[side] = pd.Series(pd.NA, index=curated.index, dtype=object)
        curated[side] = curated[side].astype(object)
        curated.loc[mask, side] = (
            REVIEWED_CORRECTION_SOURCE if pd.notna(value) else pd.NA
        )
        applied += int(mask.sum())
    state.curated = curated
    if missing:
        warnings.warn(
            f'apply_reviewed_corrections: {len(missing)} id(s) in '
            f'{corrections_id} are not in the curated table: {missing}',
            stacklevel=2,
        )
    if state.verbose:
        print(f'  apply_reviewed_corrections: set {applied} cell(s).')
    return state


# A gate, declared as writing: it empties a value it finds invalid and
# chooses none. In the parcel curate divide_account_values decides the
# value columns it gates (plans/account-values-one-deciding-step.md),
# as empty_selected_cells gates structure_value after its decider.
@_register(
    'null_out_of_range',
    phase='reconcile',
    reads=['{columns}'],
    writes=['{columns}', '{columns}_source'],
)
def null_out_of_range(
    state: CurateState,
    columns: str | list[str],
    minimum: float | None = None,
    maximum: float | None = None,
) -> CurateState:
    """Treat a value outside inclusive plausibility bounds as unknown.

    A validity gate on the value itself, the sibling of ``empty_selected_cells``
    (which gates on another column). An out-of-range value is nulled and
    its provenance sidecar cleared, so imputation may fill and mark it
    rather than a sentinel shipping as a figure.

    The motivating case is an assessor source that computes improvement
    value as total minus land. Where assessed land exceeds the taxable
    total (a use-value deferral) the difference is negative, and a
    negative assessed value is not an assessment. Downstream, the
    apportionment conservation check assumes non-negative references, so
    a negative that survives here surfaces there as a misleading
    "over-allocated" error rather than as what it is.

    Parameters
    ----------
    columns : str or list of str
        Column(s) to validate. An absent column is skipped.
    minimum : float, optional
        Inclusive lower bound; None leaves it unbounded.
    maximum : float, optional
        Inclusive upper bound; None leaves it unbounded.
    """
    import numpy as np

    from openplaces.io.curator.provenance import source_column

    if minimum is None and maximum is None:
        raise ValueError('null_out_of_range needs a minimum, a maximum, or both.')
    curated = state.curated
    for column in [columns] if isinstance(columns, str) else list(columns):
        if column not in curated.columns:
            continue
        numeric = pd.to_numeric(curated[column], errors='coerce')
        mask = pd.Series(False, index=curated.index)
        if minimum is not None:
            mask |= numeric.lt(float(minimum))
        if maximum is not None:
            mask |= numeric.gt(float(maximum))
        mask &= numeric.notna()
        if mask.any():
            curated.loc[mask, column] = np.nan
            side = source_column(column)
            if side in curated.columns:
                # A null cell has no source.
                curated[side] = curated[side].astype(object)
                curated.loc[mask, side] = pd.NA
        if state.verbose:
            print(
                f'  null_out_of_range: {int(mask.sum()):,} {column!r} value(s) '
                f'outside [{minimum}, {maximum}] treated as unknown.'
            )
    state.curated = curated
    return state


@_register(
    'empty_all_zero_columns',
    phase='reconcile',
    reads=['{columns}'],
    writes=['{columns}', '{columns}_source'],
)
def empty_all_zero_columns(
    state: CurateState,
    columns: str | list[str],
    min_rows: int = 50,
) -> CurateState:
    """Empty a column where a source states 0 on every row of the unit.

    A source that writes 0 for "not recorded" states 0 on all of a
    unit's rows; a real roll has a value above 0 somewhere. Within each
    group of rows sharing one `_source` label (the whole column where it
    has no sidecar), a column whose stated values are all 0, on at least
    *min_rows* rows, is emptied there with its label, so that a later
    step may fill and mark it instead of a placeholder shipping as a
    figure (maintainer, 2026-12-15, "YB2 zeros and model"). A group
    with any value above 0 keeps its zeros: there a 0 is a statement.

    Land and improvement value in two counties (the first also states
    a total, above 0 on 94.8% of its lots):
    Measured 2026-12-15 on US-NC-UNI: 0 on all 117,125 lots stating them.
    Measured 2026-12-15 on US-NC-YAN: 0 on all 17,378 lots.

    Parameters
    ----------
    columns : str or list of str
        Column(s) to check. An absent column is skipped.
    min_rows : int, optional
        Fewest rows stating 0 in one source group for the group to be
        read as a placeholder; below it, a handful of vacant lots would
        qualify.
    """
    import numpy as np

    from openplaces.io.curator.provenance import source_column

    if min_rows < 1:
        raise ValueError('empty_all_zero_columns needs min_rows of at least 1.')
    curated = state.curated
    for column in [columns] if isinstance(columns, str) else list(columns):
        if column not in curated.columns:
            continue
        numeric = pd.to_numeric(curated[column], errors='coerce')
        side = source_column(column)
        if side in curated.columns:
            group = curated[side].astype('string').fillna('')
        else:
            group = pd.Series('', index=curated.index, dtype='string')
        stated = numeric.notna()
        n_stated = stated.groupby(group).transform('sum')
        n_zero = numeric.eq(0).groupby(group).transform('sum')
        mask = stated & n_zero.eq(n_stated) & n_stated.ge(int(min_rows))
        if mask.any():
            curated.loc[mask, column] = np.nan
            if side in curated.columns:
                # A null cell has no source.
                curated[side] = curated[side].astype(object)
                curated.loc[mask, side] = pd.NA
        if state.verbose:
            print(
                f'  empty_all_zero_columns: {int(mask.sum()):,} {column!r} '
                'zero(s) read as not recorded.'
            )
    state.curated = curated
    return state


# Corrects the sources' class only where a reviewed keyword rule
# disagrees, so it writes its target and decides nothing. In the
# building curate the target is the evidence column the main vote reads
# as its base, so the keyword ranks ahead of the weighted vote there
# without being one more weighted voter beside occupancy_group_tax
# (two readings of one roll; design limit L6). It also writes the
# parcel's proposal and the conflict summary.
@_register(
    'override_occupancy_by_keywords',
    phase='infer',
    reads=['{target}', '{parcel_column}'],
    writes=[
        '{target}',
        '{target}_source',
        'occupancy_type_parcel',
        'occupancy_type_conflict',
    ],
    deprecated=('resolve_occupancy',),
)
def override_occupancy_by_keywords(
    state: CurateState,
    ruleset: str,
    parcel_column: str = 'tax_class_label_parcel',
    target: str = 'occupancy_type',
) -> CurateState:
    """Override the occupancy class where a reviewed keyword names another.

    It also writes the parcel's proposed class and a summary of
    disagreeing sources. The base ``occupancy_type`` (from
    ``classify_occupancy_by_source_vote``) follows the recipe's evidence
    priority. This step applies the high-confidence reviewed
    keyword override, records the parcel-proposed class, and
    summarizes evidence disagreements. All columns and class labels
    come from the recipe ``occupancy`` block; the keyword rules come from
    *ruleset*.

    The single class correction here is a ``reviewed`` keyword rule whose class
    differs from the base. Value-share and dwelling-count class assignment now
    happen in the generic ``resolve_by_vote`` step, which weighs them against
    one another rather than letting the last correction win.

    ``occupancy_type_parcel`` is the keyword proposal, else the class coerced from
    the parcel evidence column (the evidence entry whose ``label`` is ``parcel``).
    ``occupancy_type_conflict`` is a categorical summary of every present
    occupancy evidence (NSI, FEMA, parcel, and any other source in
    ``occupancy.evidence``) for rows where two or more disagree (else null),
    with sources grouped by unique value — e.g.
    ``"nsi/parcel: Single Family | fema: Manufactured Home"`` (see
    :func:`_summarize_conflicts`). To keep the column low-cardinality, every
    non-residential class is collapsed into a single bucket label
    (``occupancy.conflict_other_label``, default ``Non-Residential``), so only
    residential — or residential-vs-non-residential — disagreements are
    surfaced.

    Parameters
    ----------
    ruleset : str
        Filename of the keyword ruleset CSV stored beside the curate recipe.
    parcel_column : str, optional
        Parcel land-use column the keyword rules match against.
    target : str, optional
        Class column to correct, with its `{target}_source` (default
        `occupancy_type`). The building curate corrects the evidence
        column that the main vote reads as its base.
    """
    from openplaces.io.curator.occupancy import (
        bucket_to_residential,
        coerce_to_class,
        get_occupancy_config,
        load_ruleset,
        match_ruleset,
    )

    curated = state.curated
    if target not in curated or parcel_column not in curated:
        return state

    config = get_occupancy_config(state)
    class_rules = load_ruleset(state, config['class_map'])
    evidence = config.get('evidence', [])

    # Keyword proposal from the parcel land-use string.
    terms = curated[parcel_column].astype(object)
    proposal, reviewed = match_ruleset(terms, load_ruleset(state, ruleset))

    # occupancy_type_parcel: keyword proposal, else the parcel-evidence class.
    # Select the parcel evidence by its label so inserting other sources (e.g.
    # FEMA) ahead of it does not shift a positional index onto the wrong column.
    parcel_ev = next((ev for ev in evidence if ev.get('label') == 'parcel'), None)
    if parcel_ev is None and len(evidence) > 1:
        parcel_ev = evidence[1]
    parcel_col = parcel_ev['column'] if parcel_ev else None
    parcel_class = proposal.copy()
    if parcel_col and parcel_col in curated.columns:
        parcel_class = parcel_class.fillna(
            coerce_to_class(curated[parcel_col], class_rules)
        )

    from openplaces.io.curator.provenance import record_source

    base = curated[target].astype(object).copy()
    secondary = config.get('secondary_class')

    # Correction 1: reviewed keyword override.
    apply_kw = proposal.notna() & reviewed & (proposal != base)
    if secondary is not None:
        apply_kw &= base.ne(secondary)
    base.loc[apply_kw] = proposal.loc[apply_kw]
    if apply_kw.any():
        record_source(curated, target, apply_kw, 'keyword')

    # Conflict summary across every present occupancy evidence (NSI, FEMA, parcel,
    # and any future source), coerced and compared at residential granularity.
    # Each non-residential class is collapsed into one bucket label so the column
    # stays low-cardinality — residential disagreements (incl. residential vs
    # non-residential) are surfaced, while two differing non-residential categories
    # (e.g. Retail vs Hotel) are not.
    present = [
        (
            ev.get('label', ev['column']),
            bucket_to_residential(curated[ev['column']], config, class_rules),
        )
        for ev in evidence
        if ev['column'] in curated.columns
    ]
    conflict = summarize_conflicts(present, curated.index)

    curated[target] = pd.Categorical(base)
    curated['occupancy_type_parcel'] = pd.Categorical(parcel_class)
    curated['occupancy_type_conflict'] = pd.Categorical(conflict)
    state.curated = curated

    has_conflict = conflict.notna()
    report_path = None
    if has_conflict.any():
        from openplaces.path import reports_path

        summary = (
            pd.DataFrame(
                {
                    parcel_column: terms[has_conflict],
                    'occupancy_type_conflict': conflict[has_conflict],
                }
            )
            .groupby(['occupancy_type_conflict', parcel_column], dropna=False)
            .size()
            .rename('count')
            .reset_index()
            .sort_values('count', ascending=False, ignore_index=True)
        )
        report_path = reports_path(state.admin_id, filename='occupancy-conflicts.csv')
        report_path.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(report_path, index=False)

    if state.verbose:
        print(
            f'  override_occupancy_by_keywords: {int(apply_kw.sum()):,} '
            'keyword overrides, '
            f'{int(has_conflict.sum()):,} evidence conflicts'
            + (f' (report: {report_path})' if report_path is not None else '')
        )

    return state


def _vote_reads(args) -> list[str]:
    """Columns a vote reads: its target, its base column and every
    indicator's column, guards and refinement included."""
    from openplaces.io.curator.indicators import indicator_columns
    from openplaces.io.curator.provenance import source_column

    base = args.get('base_column')
    refine = args.get('refine') or {}
    return [
        args['target'],
        *([base, source_column(base)] if base else []),
        *indicator_columns(args.get('decisions')),
        *indicator_columns(args.get('guards')),
        *indicator_columns(refine.get('decisions')),
    ]


def _vote_refine_writes(args) -> list[str]:
    """The snapshot column a vote's refinement writes, if any."""
    refine = args.get('refine') or {}
    return [refine['base_output']] if refine.get('base_output') else []


def _vote_decides(args) -> list[str]:
    """The columns a vote decides: none where it keeps unclaimed rows.

    A vote with `preserve_base: false` rebuilds its target (and the
    flag read off its winner) from its own decisions on every row, so
    it is the column's decider. So does a vote with a `base_column`:
    it writes every row, from its decisions or from that column. A vote
    that keeps the target's own value where no decision is eligible
    corrects an earlier decision and only writes, so the target keeps
    the decider that set it. Listed in `writes` as well, which the
    declaration requires of `decides`.
    """
    if args.get('preserve_base', True) and not args.get('base_column'):
        return []
    return [name for name in (args['target'], args.get('flag_column')) if name]


@_register(
    'resolve_by_vote',
    phase='infer',
    reads=[_vote_reads],
    writes=[
        '{target}',
        '{target}_source',
        '{base_output}',
        '{flag_column}',
        '{review_column}',
        '{score_columns:values}',
        _vote_refine_writes,
        _vote_decides,
    ],
    decides=[_vote_decides],
)
def resolve_by_vote(
    state: CurateState,
    target: str,
    decisions: list[dict],
    preserve_base: bool = True,
    base_output: str | None = None,
    default_source: str = 'vote',
    score_columns: dict[str, str] | None = None,
    review_column: str | None = None,
    review_margin: float = 1.0,
    flag_column: str | None = None,
    flag_class: str | None = None,
    append_source: bool = False,
    base_column: str | None = None,
    guards: list[dict] | None = None,
    refine: dict | None = None,
) -> CurateState:
    """Set *target* by tallying weighted votes from independent indicators.

    The single voting seam of the curate stage. Each decision proposes one
    class and lists indicators (predicates over existing columns); scoring,
    eligibility, and tie-breaking are delegated to
    :func:`~openplaces.io.curator.indicators.score_decisions`, so every
    classification in the pipeline resolves the same way.

    Vocabulary-neutral by construction: it holds no class names or thresholds
    of its own, so the same step decides occupancy, land use, or any other
    categorical column. New evidence (e.g. a model probability) joins a
    decision as one more weighted indicator without code changes — a
    ``numeric_at_least`` over ``p_manufactured_home`` is all it takes.

    Parameters
    ----------
    target : str
        Categorical column to write (e.g. ``occupancy_type``). Created as an
        all-missing column first when not already present, so this step can
        populate a brand-new derived classification, not just correct one.
    decisions : list of dict
        Ordered candidate classes; see
        :func:`~openplaces.io.curator.indicators.score_decisions` for the
        ``{class, min_score, indicators, require, source}`` contract. A
        decision's ``source`` is the provenance token recorded in
        ``{target}_source`` for the rows it wins, so the single reason column
        distinguishes one decision's outcome from another.
    base_output : str, optional
        Column to snapshot *target*'s incoming value into, written **before**
        any decision is scored so the decisions themselves can ``require`` it.
        That is what lets a vote refine its own target — a height band asking
        "was this Multi-Family before this step?" — without the first decision
        to fire changing the answer for the ones after it.
    preserve_base : bool, optional
        When True (default), rows where no decision is eligible keep
        *target*'s existing value — the step corrects an existing
        classification. When False, *target* is rebuilt from the vote alone
        and rows no decision claimed are left missing, for the case where
        this vote *is* the classification rather than a correction to one.
    default_source : str, optional
        Provenance token for decisions that set no ``source`` of their own
        (default ``'vote'``).
    score_columns : dict of {class: column}, optional
        Expose named decisions' raw weighted scores as columns; the scores
        come ungated from
        :func:`~openplaces.io.curator.indicators.score_decisions`.
    review_column : str, optional
        Boolean column flagging rows where the winning decision beat an
        eligible runner-up (among decisions that individually reached their
        own ``min_score``) by less than *review_margin* — the unresolved
        confusion cases worth a second look. A winner with no eligible
        runner-up has no margin at all and is never flagged: it is
        uncontested, not narrowly won. Left unset by default.
    review_margin : float, optional
        Score margin below which *review_column* is set (default 1.0).
    flag_column, flag_class : str, optional
        When both are given, write a boolean *flag_column* set where the
        vote's winner equals *flag_class*.
    append_source : bool, optional
        When True, a row this vote decides keeps the token already in
        ``{target}_source`` and gains this vote's token after a ``+``
        (``overture_count+nsi_fema+height_band``) instead of having it
        replaced. For a vote that refines an earlier decision rather
        than making a new one, such as a height band splitting a
        Multi-Family class: the refinement is worth recording, but
        overwriting the token would erase the evidence that decided the
        class it refines. A row with no earlier token gets this vote's
        token alone. Default False.
    base_column : str, optional
        Evidence column whose value, and whose `{base_column}_source`
        label, a row no decision claims takes. The vote then writes
        every row of *target* and decides it, while the evidence column
        stays as its sources left it. The building curate's class takes
        the class its sources name (`occupancy_type_prevote`) this way.
        Not with `preserve_base: false`.
    guards : list of dict, optional
        Decisions scored once more after the vote, on the class it
        wrote, each correcting the rows it claims and keeping the rest
        (a vote with `preserve_base`, default source `vote`). For a
        state rule that withdraws a class the vote reached on evidence
        the state does not accept: the US-MA patch sets one that keeps
        Manufactured Home only where a source states it.
    refine : dict, optional
        A vote that splits a decided class into finer ones, run last:
        `decisions` (each requiring the class it splits, read from
        `base_output`), `base_output` (the class before the split) and
        `default_source` (its token, appended to the deciding token).
        The building curate splits Multi-Family into height bands.
    """
    from openplaces.io.curator.provenance import source_column

    if base_column and not preserve_base:
        raise ValueError('resolve_by_vote: base_column needs preserve_base.')
    curated = state.curated
    if not decisions:
        return state
    if base_column:
        # Rows no decision claims take the evidence column's class and
        # label: the vote writes every row, and the evidence stays as
        # its sources left it.
        empty = pd.Series(pd.NA, index=curated.index, dtype=object)
        base_side = source_column(base_column)
        curated[target] = curated.get(base_column, empty).astype(object).copy()
        curated[source_column(target)] = (
            curated[base_side].astype(object).copy()
            if base_side in curated.columns
            else empty.copy()
        )
    _vote_once(
        state,
        target,
        decisions,
        base_output=base_output,
        preserve_base=preserve_base,
        default_source=default_source,
        score_columns=score_columns,
        review_column=review_column,
        review_margin=review_margin,
        flag_column=flag_column,
        flag_class=flag_class,
        append_source=append_source,
    )
    if guards:
        _vote_once(state, target, guards)
    if refine:
        _vote_once(
            state,
            target,
            refine['decisions'],
            base_output=refine.get('base_output'),
            default_source=refine.get('default_source', 'vote'),
            append_source=True,
        )
    return state


def _vote_once(
    state: CurateState,
    target: str,
    decisions: list[dict],
    base_output: str | None = None,
    preserve_base: bool = True,
    default_source: str = 'vote',
    score_columns: dict[str, str] | None = None,
    review_column: str | None = None,
    review_margin: float = 1.0,
    flag_column: str | None = None,
    flag_class: str | None = None,
    append_source: bool = False,
) -> None:
    """One round of `resolve_by_vote` on *state*, in place."""
    from openplaces.io.curator.indicators import score_decisions
    from openplaces.io.curator.provenance import (
        TOKEN_SEPARATOR,
        record_source,
        record_sources,
        source_column,
    )

    curated = state.curated
    if target not in curated.columns:
        curated[target] = pd.Series(pd.NA, index=curated.index, dtype=object)

    base = curated[target].astype(object).copy()
    # Snapshot before scoring: decisions may `require` this column, and a
    # value written mid-vote would make the outcome depend on decision order.
    if base_output:
        curated[base_output] = pd.Categorical(base)
    winner, token, best_score, second_score, class_scores = score_decisions(
        curated,
        decisions,
        set(score_columns) if score_columns else None,
        default_source=default_source,
    )
    for cls, column in (score_columns or {}).items():
        if cls in class_scores:
            curated[column] = class_scores[cls]
    token = token.where(token.notna(), default_source)

    assign = winner.notna()
    if preserve_base:
        base.loc[assign] = winner.loc[assign]
        curated[target] = pd.Categorical(base)
    else:
        curated[target] = pd.Categorical(winner)
    side = source_column(target)
    if append_source and side in curated.columns:
        earlier = curated[side].astype(object)
        has_earlier = earlier.notna() & earlier.astype(str).ne('')
        combined = token.astype(object).where(
            ~has_earlier, earlier.astype(str) + TOKEN_SEPARATOR + token.astype(str)
        )
        record_sources(curated, target, combined, mask=assign)
    else:
        for tok in token[assign].dropna().unique():
            record_source(curated, target, assign & token.eq(tok), tok)

    if flag_column and flag_class is not None:
        curated[flag_column] = winner.eq(flag_class).fillna(False).to_numpy()
    if review_column:
        margin = best_score - second_score
        curated[review_column] = (assign & (margin < review_margin)).to_numpy()
    state.curated = curated

    if state.verbose:
        counts = winner[assign].value_counts()
        summary = ', '.join(f'{k}={v:,d}' for k, v in counts.items()) or 'none'
        extra = ''
        if review_column:
            extra = f', {int(curated[review_column].sum()):,} flagged for review'
        print(f'  resolve_by_vote: {target} -> {summary}{extra}')


# Recipe role keys accepted by reconcile_addresses: address_full is a
# one-line string to parse; the rest are the component keys of
# openplaces.geo.address.ADDRESS_COMPONENTS, used verbatim.
@_register('reconcile_addresses', phase='reconcile')
def reconcile_addresses(state: CurateState, **kwargs) -> CurateState:
    """Curate-stage wrapper: reconcile addresses on ``state.curated``.

    Thin wrapper around the shared, state-agnostic
    :func:`~openplaces.io.harmonizer.addresses.reconcile_addresses_df` (see
    that function's docstring for parameters and behavior) -- the harmonize
    stage now runs the same reconciliation earlier, against ``state.spine``,
    for entities this step's config was moved there for (see
    ``US_footprint-spine-2026.yaml``/``US_parcel-spine-2026.yaml``); this
    curate-stage registration remains available for any recipe that still
    wants to reconcile addresses at curate time.
    """
    from openplaces.io.harmonizer.addresses import reconcile_addresses_df

    state.curated = reconcile_addresses_df(
        state.curated, state.admin_id, state.verbose, **kwargs
    )
    return state
