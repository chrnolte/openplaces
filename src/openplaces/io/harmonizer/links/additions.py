"""Add spine rows a reference implies and the spine lacks
(infer_spine_additions), and the value-density helper it reads.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from openplaces.core.tax_class import TAX_CLASS_PARTS, coalesce_tax_class
from openplaces.core.value_basis import (
    EVIDENCE_BASES,
    read_value_parts_on_one_basis,
    swap_value_basis,
)
from openplaces.geo.ids import (
    add_openlocationcode_index,
)
from openplaces.io.harmonizer import (
    HarmonizeState,
    _register,
)
from openplaces.io.transform import make_index_unique
from openplaces.recipe import (
    source_id_from_recipe_id,
)

#: In-memory column holding a lot's replayed land use (never written).
LOT_USE_COLUMN = '_tax_class_lot'

#: In-memory column holding a reference lot's assessor class, its
#: words or else a crosswalk's translation (never written).
LOT_TAX_CLASS_COLUMN = '_tax_class'


#: In-memory column holding a lot's improvement value as the gates of
#: `infer_spine_additions` read it (never written): the market value
#: where the lot states one, else its assessed value.
IMPROVEMENT_READ_COLUMN = '_improvement_read'


def read_gate_improvement(ref_polys: pd.DataFrame) -> pd.DataFrame | None:
    """*ref_polys* with the improvement value the gates read, and its
    density.

    The value and its density (the prepared reference's `_per_ha`
    columns, one per basis) are read for a threshold test
    (:func:`openplaces.core.value_basis.read_value_parts_on_one_basis`):
    market where the lot states it, else assessed, one basis per lot.
    The thresholds are calibrated on the same column, so a unit whose
    lots state only assessed values is held to its own assessed
    values. Adds `IMPROVEMENT_READ_COLUMN` and the same name with the
    suffix `_per_ha`, each where the reference carries it on some
    basis.

    Returns
    -------
    pandas.DataFrame or None
        None where the reference states neither on any basis.
    """
    market = 'improvement_value_market'
    out = None
    for column, target in (
        (market, IMPROVEMENT_READ_COLUMN),
        (f'{market}_per_ha', f'{IMPROVEMENT_READ_COLUMN}_per_ha'),
    ):
        names = (swap_value_basis(column, basis) for basis in EVIDENCE_BASES)
        if not any(name in ref_polys.columns for name in names):
            continue
        read, _basis = read_value_parts_on_one_basis(ref_polys, [column])
        out = (ref_polys if out is None else out).assign(**{target: read[column]})
    return out


def _positive_value_density(values: pd.Series) -> pd.Series:
    """Coerce a value-per-hectare column to numeric, keeping only real ones.

    Anything that is not a strictly positive, finite number becomes NaN.
    Assessor sources spell "this parcel has no building" three different
    ways -- a null improvement value, a literal 0, and (via a zero-area
    geometry) an infinite density -- and treating any of them as a small
    positive number is what lets a vacant lot pass a value threshold.
    Collapsing all three to NaN here means callers can express "has a real
    improvement value" as a single ``notna()`` check.
    """
    numeric = pd.to_numeric(values, errors='coerce').replace([np.inf, -np.inf], np.nan)
    return numeric.where(numeric > 0)


def _values_from_lot_recipe(
    state: HarmonizeState, ref_polys: pd.DataFrame, recipe_id: str, lot_values_from: str
) -> pd.DataFrame:
    """*ref_polys* with each lot's improvement value the larger of its
    own and the one the parcel spine states, on each basis (market and
    assessed) separately, and its value per hectare recomputed from
    that.

    The reference rows the overlay linked are often a cadastral layer
    with no value of its own: the parcel geospine joins the roll onto
    its lots by id, after this recipe has run. Where the reference
    carries no value at all (New Hanover's county layer, MassGIS) the
    step made no fallback anywhere in the unit.

    Measured 2026-11-18 on US-NC-NHA: 0 fallback outlines before, 2,495 after.

    The values are replayed with :func:`lot_structure_evidence`, as the
    building geospine's split step does, rather than read from the
    parcel geospine's output, which is built later and would make the
    two geospines depend on each other. The larger value is kept, not
    the replayed one alone, because the parcel spine's pick can be worse
    than the reference's: on US-NC-CAR it states 0 from the statewide
    layer for 236 lots the county's own layer values as houses.
    """
    from openplaces.io.harmonizer.links.parcel_pieces import (
        IMPROVEMENT_VALUE_ASSESSED_COLUMN,
        IMPROVEMENT_VALUE_COLUMN,
        lot_structure_evidence,
    )
    from openplaces.io.harmonizer.links.spatial import reference_rows
    from openplaces.recipe import apply_recipe_patches, get_recipe_by_id

    raw, _ = reference_rows(recipe_id, state.admin_id)
    if raw is None or len(raw) == 0:
        return ref_polys
    values_recipe, _ = apply_recipe_patches(
        get_recipe_by_id(lot_values_from), state.admin_id
    )
    evidence = lot_structure_evidence(
        state,
        raw,
        recipe_id,
        values_recipe,
        columns=(
            IMPROVEMENT_VALUE_COLUMN,
            IMPROVEMENT_VALUE_ASSESSED_COLUMN,
            *TAX_CLASS_PARTS,
        ),
    )
    ref_polys = ref_polys.copy()
    # The lot's land use as the parcel spine will state it, for
    # exclude_use_pattern: many cadastral layers carry none of their own.
    ref_polys[LOT_USE_COLUMN] = coalesce_tax_class(evidence).reindex(ref_polys.index)
    area_ha_col = next(
        (c for c in ('area_ha', 'area_ha_geometry') if c in ref_polys.columns), None
    )
    # Each basis on its own column, so that a gate reading them never
    # mixes the two on one lot.
    for column in (IMPROVEMENT_VALUE_COLUMN, IMPROVEMENT_VALUE_ASSESSED_COLUMN):
        replayed = pd.to_numeric(
            evidence[column].reindex(ref_polys.index), errors='coerce'
        )
        own = (
            pd.to_numeric(ref_polys[column], errors='coerce')
            if column in ref_polys.columns
            else pd.Series(np.nan, index=ref_polys.index)
        )
        # The larger of the two: a lot shows a building where either
        # source values one. The parcel spine's own pick can be a stale
        # 0 from a lower-ranked statewide layer where the county's layer
        # values the house, and the reference's own can be missing or 0
        # where the roll values it.
        ref_polys[column] = pd.concat([replayed, own], axis=1).max(axis=1)
        if area_ha_col is not None:
            ref_polys[f'{column}_per_ha'] = ref_polys[column] / ref_polys[area_ha_col]
    replayed = (
        evidence[[IMPROVEMENT_VALUE_COLUMN, IMPROVEMENT_VALUE_ASSESSED_COLUMN]]
        .reindex(ref_polys.index)
        .notna()
        .any(axis=1)
    )
    if state.verbose:
        print(
            f'  Infer: improvement value from {lot_values_from} on '
            f'{int(replayed.sum()):,d} of {len(ref_polys):,d} lots'
        )
    return ref_polys


#: Two polygons' improvement values within this many dollars read as one
#: value the layer repeats (the parcel curate's `divide_account_values`
#: uses the same tolerance for the same test).
REPEATED_VALUE_TOLERANCE = 1.0


#: The keys a lot's improvement value can reach it by: the parcel
#: geospine's link passes join on the standardized key (passes 1 and 4,
#: the rolls) and on the two punctuation-free keys (passes 2 and 3).
ACCOUNT_KEY_COLUMNS = ('parcel_id_local', 'parcel_id_alnum', 'parcel_id_alnum_pin')


def account_value_density(
    ref_polys: pd.DataFrame,
    key_columns: tuple[str, ...] = ACCOUNT_KEY_COLUMNS,
    value_column: str = 'improvement_value_market',
    tolerance: float = REPEATED_VALUE_TOLERANCE,
) -> pd.Series:
    """Improvement value per hectare, a repeated account value counted once.

    One roll account is often several polygons, and its whole
    improvement then sits on each: a statewide layer joined to its roll
    by the account key states it on every polygon (Florida's, Texas's),
    and the parcel geospine's link passes, which `lot_values_from`
    replays, write a roll account's value onto every lot naming its
    key. Per polygon, that value over the polygon's own area reads as a
    dense improvement on every lot of the account, and each lot without
    an outline would get a stand-in building. Where polygons sharing a
    key all state the same positive value (within *tolerance*), the
    value is the account's, and its density is that value over the
    summed area of those polygons: the improvement as it would sit on
    the account's land if spread over it. Each key a pass can join on
    is tried (*key_columns*, those present), and a polygon takes the
    largest such group it belongs to, so an account counts once over
    its lots' combined area whichever pass reached them. A polygon of
    an account drawn once keeps its own value over its own area, so a
    single-lot account that states an improvement keeps its stand-in.

    Why not a dominant lot or a share by area: this is the gate that
    asks whether a lot shows a building's value at all, before any
    building exists, and an account's improvement stands somewhere on
    its land. Divided over all of it, a plat of hundreds of forest lots
    sharing one timber account reads as the forest it is. A polygon
    whose layer states no value is not given one (design limit L25):
    the sum runs over the polygons stating the repeated value only.
    Measured 2026-11-18 on US-FL-SJ: 4,298 of 28,141 stand-ins go, none single-lot.
    Measured 2026-11-18 on US-TX-BRA: 3,782 of 30,220 stand-ins go, none single-lot.

    Parameters
    ----------
    ref_polys : pandas.DataFrame
        The prepared parcel reference, one row per polygon, with an
        area column (`area_ha` or `area_ha_geometry`).
    key_columns : tuple of str
        The account keys to group by; a punctuation-free key absent
        from *ref_polys* is derived as the link pass derives it.
    value_column : str
        The improvement value.
    tolerance : float
        Largest spread of the values on one key that still reads as one
        repeated value.

    Returns
    -------
    pandas.Series
        Value per hectare per polygon, aligned to *ref_polys*: the
        reference's own density (*value_column* with the suffix
        `_per_ha`) where the value or the area is not there to divide.
    """
    density_column = f'{value_column}_per_ha'
    density = (
        pd.to_numeric(ref_polys[density_column], errors='coerce')
        if density_column in ref_polys.columns
        else pd.Series(np.nan, index=ref_polys.index)
    )
    area = _area_ha(ref_polys)
    if area is None or value_column not in ref_polys.columns:
        return density
    value = pd.to_numeric(ref_polys[value_column], errors='coerce')
    if density_column not in ref_polys.columns:
        density = value / area
    divisor = area.copy()
    for key, repeated in _repeated_groups(
        ref_polys, key_columns, value_column, tolerance
    ):
        summed = area.where(repeated).groupby(key.where(repeated)).transform('sum')
        divisor = divisor.where(~repeated, np.fmax(divisor, summed))
    counted_once = divisor.gt(area)
    return density.where(~counted_once, value / divisor)


def _area_ha(ref_polys: pd.DataFrame) -> pd.Series | None:
    """A polygon's area in hectares, or None where no area column exists."""
    column = next(
        (c for c in ('area_ha', 'area_ha_geometry') if c in ref_polys.columns), None
    )
    if column is None:
        return None
    return pd.to_numeric(ref_polys[column], errors='coerce')


def _repeated_groups(
    ref_polys: pd.DataFrame,
    key_columns: tuple[str, ...],
    value_column: str,
    tolerance: float,
):
    """Per account key, the key and the polygons repeating one value on it.

    Yields `(key, repeated)` for each of *key_columns* the reference
    carries (a punctuation-free key is derived as `link_by_id` derives
    it): *repeated* is True on a polygon whose key 2 or more polygons
    share, all stating the same positive value within *tolerance*. That
    is one account's value written on each of its lots, which is how
    `account_value_density` and the rule on accounts with a drawn
    outline (`beside_drawn_account`) read an account.
    """
    from openplaces.geo.ids import PARCEL_ID_ALNUM_KEYS, add_parcel_id_alnum
    from openplaces.io.harmonizer.links.by_id import _placeholder_key_mask

    area = _area_ha(ref_polys)
    if area is None or value_column not in ref_polys.columns:
        return
    value = pd.to_numeric(ref_polys[value_column], errors='coerce')
    for key_column in key_columns:
        if key_column in ref_polys.columns:
            key = ref_polys[key_column]
        elif key_column in PARCEL_ID_ALNUM_KEYS:
            # Derived as link_by_id derives it; a reference without the
            # id columns has no such key.
            try:
                key = add_parcel_id_alnum(ref_polys.copy(), key=key_column)[key_column]
            except (KeyError, ValueError, TypeError):
                continue
        else:
            continue
        key = key.astype('string')
        stating = value.gt(0) & ~_placeholder_key_mask(key) & area.gt(0)
        grouped = value.where(stating).groupby(key.where(stating))
        n = grouped.transform('count')
        spread = grouped.transform('max') - grouped.transform('min')
        repeated = (stating & n.ge(2) & spread.le(tolerance)).fillna(False)
        if repeated.any():
            yield key, repeated.astype(bool)


def beside_drawn_account(
    ref_polys: pd.DataFrame,
    with_footprint: pd.Index,
    key_columns: tuple[str, ...] = ACCOUNT_KEY_COLUMNS,
    value_column: str = 'improvement_value_market',
    tolerance: float = REPEATED_VALUE_TOLERANCE,
) -> pd.Series:
    """True on a polygon of an account that has a drawn outline elsewhere.

    An account is read as `account_value_density` reads it: polygons
    sharing an account key and repeating one value. Where any polygon
    of such an account carries a drawn footprint, the account's
    building is drawn, and a stand-in on its other polygons would be a
    second building made from the same value. The maintainer's labels
    of 2026-11-18 read five of seven such stand-ins as no building.
    Measured 2026-11-18 on US-TX-BRA: 12,786 stand-ins on 8,117 such accounts.

    Parameters
    ----------
    ref_polys : pandas.DataFrame
        The prepared parcel reference, one row per polygon.
    with_footprint : pandas.Index
        Polygon ids that carry a drawn footprint.
    key_columns, value_column, tolerance
        As in `account_value_density`.

    Returns
    -------
    pandas.Series
        Boolean, aligned to *ref_polys*.
    """
    drawn = pd.Series(ref_polys.index.isin(with_footprint), index=ref_polys.index)
    beside = pd.Series(False, index=ref_polys.index)
    for key, repeated in _repeated_groups(
        ref_polys, key_columns, value_column, tolerance
    ):
        group = key.where(repeated)
        has_drawn = (drawn & repeated).groupby(group).transform('any')
        beside |= (repeated & has_drawn.reindex(ref_polys.index)).fillna(False)
    return beside & ~drawn


def _excluded_lots(
    ref_polys: pd.DataFrame,
    candidates: pd.Index,
    group_col: str | None,
    with_footprint: pd.Index,
    area_quantile_max: float | None,
    use_pattern: str | None,
    verbose: bool,
    area_m2_min: float | None = None,
) -> pd.Series:
    """Candidates never made an outline: a land use that improves land
    without a building (*use_pattern*), a lot larger than the
    *area_quantile_max* quantile of the lots that carry a real footprint,
    or a lot smaller than *area_m2_min*.
    """
    out = pd.Series(False, index=candidates)
    if use_pattern:
        text = pd.Series('', index=candidates, dtype='string')
        for col in (group_col, LOT_USE_COLUMN):
            if col and col in ref_polys.columns:
                text = (
                    text
                    + ' '
                    + ref_polys[col].reindex(candidates).astype('string').fillna('')
                )
        by_use = text.str.contains(use_pattern, case=False, regex=True).fillna(False)
        out |= by_use.astype(bool)
        if verbose:
            print(f'  Infer: {int(by_use.sum()):,d} candidates excluded by land use')
    area_col = next(
        (c for c in ('area_ha', 'area_ha_geometry') if c in ref_polys.columns), None
    )
    if area_quantile_max is not None and area_col is not None:
        area = pd.to_numeric(ref_polys[area_col], errors='coerce')
        cap = area[ref_polys.index.isin(with_footprint)].quantile(
            float(area_quantile_max)
        )
        if pd.notna(cap):
            by_area = area.reindex(candidates).gt(cap).fillna(False)
            out |= by_area
            if verbose:
                print(
                    f'  Infer: {int(by_area.sum()):,d} candidates over '
                    f'{cap:,.2f} ha excluded'
                )
    if area_m2_min is not None and area_col is not None:
        # A sliver of an account passes the value gate on the account's
        # density and would stand in as a building of a few square
        # meters; resolve_spine drops a drawn outline that small. The
        # land-use exclusion catches most of them today, by chance.
        # Measured 2026-11-22 on US-FL-LI: 48 candidates under 10 m2.
        area_m2 = pd.to_numeric(ref_polys[area_col], errors='coerce') * 10_000
        by_size = area_m2.reindex(candidates).lt(float(area_m2_min)).fillna(False)
        out |= by_size
        if verbose:
            print(
                f'  Infer: {int(by_size.sum()):,d} candidates under '
                f'{float(area_m2_min):,.0f} m2 excluded'
            )
    return out


# The lot values are replayed from the configuration of the recipe
# lot_values_from names, never read from its output (that recipe runs
# later); they are that recipe's column.
@_register(
    'infer_spine_additions',
    phase='geometry',
    writes=['geometry', 'geometry_source', 'geometry_source_id'],
    reads_from={
        'lot_values_from': ['improvement_value_market', 'improvement_value_assessed']
    },
)
def infer_spine_additions(
    state: HarmonizeState,
    entity_type: str | None = None,
    recipe_id: str | None = None,
    thresholds: dict | None = None,
    lot_values_from: str | None = None,
    exclude_use_pattern: str | None = None,
    skip_beside_drawn_account: bool = True,
) -> HarmonizeState:
    """Add spine entries inferred from a reference crosswalk.

    For each reference polygon that has no existing spine coverage and
    exceeds the improvement-value threshold, creates a new spine geometry
    equal to the reference polygon geometry.  The threshold is what keeps a
    vacant lot from becoming a building, so it is applied unconditionally:
    a candidate must carry a strictly positive, finite improvement value per
    hectare, above half its land-use group's *value_per_ha_quantile* and
    never below the reference-wide floor at that same quantile (measured
    only over parcels that do carry a real footprint and a positive value).
    A value the layer repeats on every polygon of one account counts once
    over the account's summed area (`account_value_density`), so a plat
    of lots sharing one account's improvement is not read as a building
    on each lot.
    A reference with no land-use group column at all is held to the
    reference-wide floor alone, and one where no footprint-carrying parcel
    reports a positive value is skipped with a warning rather than inferred
    against an uncalibrated threshold.

    The improvement value is read for a threshold test
    (`read_gate_improvement`): the market value where the lot states
    one, else its assessed value, one basis per lot. In a state that
    assesses at a fraction of market value, the calibrated thresholds
    come from those assessed values too.

    The inferred GeoDataFrame is stored in
    ``state.metadata['inferred_from_<recipe_id>']`` for use by
    ``add_source_evidence``.

    Parameters
    ----------
    entity_type : str, optional
        Selects all crosswalks matching this type via
        ``state.reference_types``.
    recipe_id : str, optional
        Explicit crosswalk key to use.  Takes precedence over entity_type.
    thresholds : dict, optional
        ``n_per_group_min`` (float, default 0.2) — minimum mean spine count
        per purpose group to be eligible for inference; not applied when the
        reference carries no group column.
        ``value_per_ha_quantile`` (float, default 0.05) — quantile of
        improvement value per hectare used as the lower inference bound.
        ``group_gate_value_per_m2`` (float, optional) - a candidate with at
        least this improvement value per square meter passes the group
        gate whatever its group; for a county whose use codes lag new
        construction (set in its patch recipe).
        ``lot_area_quantile_max`` (float, optional) - a candidate larger
        than this quantile of the lot areas that carry a real footprint
        is not made one outline: on a lot that large the parcel's shape
        says nothing about the building's.
        ``lot_area_m2_min`` (float, optional) - a candidate smaller than
        this is not made an outline: a sliver of a lot is no building's
        shape. Set to the floor `resolve_spine` holds drawn outlines to.
    exclude_use_pattern : str, optional
        Regular expression, case-insensitive, over the lot's land use (the
        reference's group and the one the parcel spine states): a match
        is never made an outline. For land uses that carry assessed
        improvements without a building, such as open space, boat slips
        and parking.
    lot_values_from : str, optional
        The recipe whose `link_by_id` passes give a lot its improvement
        value (`US_parcel-geospine-2026`). When set, both gates read the
        larger of the reference layer's own value, which a cadastral
        layer often lacks, and the one the parcel spine will state.
    skip_beside_drawn_account : bool, optional
        Make no outline on a polygon of an account that has a drawn
        footprint on another of its polygons (`beside_drawn_account`;
        default True). A condominium cluster outline does not count as
        the account's drawn footprint. False keeps the value gates alone. An account
        with no drawn footprint keeps one outline per polygon that
        passes the gates, each later valued with its own lot's share.
    """
    if state.spine is None:
        return state

    thresholds = thresholds or {}
    n_min: float = thresholds.get('n_per_group_min', 0.2)
    q: float = thresholds.get('value_per_ha_quantile', 0.05)

    if recipe_id is None and entity_type is not None:
        candidates = list(state.get_crosswalks_by_type(entity_type).keys())
        if not candidates:
            if state.verbose:
                print(
                    f'  Infer: no crosswalk for entity_type={entity_type!r}; skipping.'
                )
            return state
        recipe_id = candidates[0]

    if recipe_id is None:
        warnings.warn('infer_spine_additions: no recipe_id resolved.')
        return state

    crosswalk = state.crosswalks.get(recipe_id)
    ref_polys = state.references.get(recipe_id)
    if crosswalk is None or ref_polys is None:
        warnings.warn(
            f'infer_spine_additions: crosswalk or reference for '
            f'{recipe_id!r} not found in state.'
        )
        return state

    if lot_values_from:
        ref_polys = _values_from_lot_recipe(
            state, ref_polys, recipe_id, lot_values_from
        )

    read_polys = read_gate_improvement(ref_polys)
    density_col = f'{IMPROVEMENT_READ_COLUMN}_per_ha'
    if read_polys is None or density_col not in read_polys.columns:
        if state.verbose:
            print(
                '  Infer: no improvement value per hectare available; '
                'skipping parcel-based inference.'
            )
        return state
    ref_polys = read_polys

    # Parcels carry the assessor's class (its words, else a crosswalk's
    # translation, read as one column); fall back to damage_* for a
    # building/footprint reference.  A reference with neither -- several county
    # parcel sources publish no land-use code at all -- gets a single ungrouped
    # threshold instead of a per-group one, never *no* threshold: a missing
    # group column used to switch both gates below to unconditionally True, so
    # every unmatched parcel, vacant land included, became an inferred
    # footprint (observed as ~20-37% parcel-sourced spine rows in the
    # group-less NC counties, against ~2-6% elsewhere).
    tax_class = coalesce_tax_class(ref_polys)
    if tax_class is not None:
        ref_polys = ref_polys.assign(**{LOT_TAX_CLASS_COLUMN: tax_class})
        group_col = LOT_TAX_CLASS_COLUMN
    elif 'damage_category' in ref_polys.columns:
        group_col = 'damage_category'
    else:
        group_col = None
    if group_col is None and state.verbose:
        print(
            f'  Infer: {recipe_id} carries no tax class or damage_category; '
            'using an ungrouped value threshold.'
        )

    ref_stat_cols = [
        c
        for c in [
            group_col,
            density_col,
            'has_duplicate_geometry',
        ]
        if c is not None and c in ref_polys.columns
    ]

    has_dup = 'has_duplicate_geometry' in ref_polys.columns
    ref_no_dup = (
        ref_polys[~ref_polys['has_duplicate_geometry']] if has_dup else ref_polys
    )

    footprint_ref_data = crosswalk[['link']].join(
        ref_no_dup[ref_stat_cols],
        on='parcel_id',
        how='inner',
    )

    has_group = group_col is not None and group_col in footprint_ref_data.columns
    n_footprints_per_group = (
        (
            (
                footprint_ref_data[group_col].value_counts()
                / ref_polys[group_col].value_counts()
            )
            .fillna(0)
            .rename('n_footprints_mean')
        )
        if has_group
        else pd.Series(dtype=float)
    )

    imp_val_q_col = f'{density_col}_q{q}'
    has_imp = density_col in footprint_ref_data.columns

    # A parcel's $0 (or missing) improvement value means "no building", not
    # "a very cheap building" -- sources spell the same fact both ways, and
    # some spell it only as 0.  Keeping those rows in the quantiles below
    # drags a mostly-vacant group's q-th percentile to 0, which silently
    # disarms the gate they are supposed to calibrate.  An infinite density
    # (a zero-area parcel) is likewise not evidence of a building.
    if has_imp and has_group:
        linked = footprint_ref_data[
            _positive_value_density(footprint_ref_data[density_col]).notna()
        ]
        imp_val_q_by_group = (
            linked.sample(frac=1)
            .reset_index()
            .drop_duplicates('parcel_id', keep=False)
            .groupby(group_col)[density_col]
            .quantile((q, 0.5))
            .unstack()
            .rename(columns={q: imp_val_q_col, 0.5: f'{density_col}_median'})
            if not linked.empty
            else None
        )
    else:
        imp_val_q_by_group = None

    parcel_ids_with_footprint = crosswalk.index.get_level_values('parcel_id').unique()
    mask_without_footprint = ~ref_polys.index.isin(parcel_ids_with_footprint)
    # A parcel outside the unit's extent is one the parcel geospine
    # drops as a stray, by the same rule; an outline made from it
    # would have no parcel here and lie in another unit.
    from openplaces.io.harmonizer.spine import in_unit_extent

    mask_without_footprint &= in_unit_extent(ref_polys, state.admin_id)

    # Reference-wide lower bound, calibrated on the parcels that *do* carry a
    # real footprint: how little assessed improvement per hectare still comes
    # with a building here.  It is the sole threshold when there is no group
    # column, and the floor under every per-group threshold otherwise.
    imp_val_floor = np.nan
    if has_imp:
        floor_sample = _positive_value_density(
            ref_polys.loc[
                ref_polys.index.isin(parcel_ids_with_footprint),
                density_col,
            ]
        ).dropna()
        if not floor_sample.empty:
            imp_val_floor = floor_sample.quantile(q)

    if not has_imp or pd.isna(imp_val_floor):
        # No parcel has both a linked footprint and a positive improvement
        # value, so there is nothing to calibrate a threshold against (a
        # source that maps an improvement value but ships it empty, or
        # reports it only as part of a combined total).  Inferring on an
        # uncalibrated threshold is what produced the vacant-land
        # footprints; infer nothing instead, and say so.
        warnings.warn(
            f'infer_spine_additions: no parcel in {recipe_id!r} has both a '
            f'linked footprint and a positive improvement value for '
            f'{state.admin_id}, so no value threshold can be calibrated; '
            'skipping parcel-based inference.',
            stacklevel=2,
        )
        return state

    if state.verbose:
        print(f'  Infer: footprint if improvement value > $ {imp_val_floor:,.0f}/ha')

    candidate_cols = [
        c
        for c in [
            group_col,
            IMPROVEMENT_READ_COLUMN,
            density_col,
            'has_duplicate_geometry',
            'geometry',
        ]
        if c is not None and c in ref_polys.columns
    ]
    ref_candidates = ref_polys[mask_without_footprint][candidate_cols].copy()

    if imp_val_q_by_group is not None:
        ref_candidates = ref_candidates.join(imp_val_q_by_group, on=group_col)
    if not n_footprints_per_group.empty:
        ref_candidates = ref_candidates.join(n_footprints_per_group, on=group_col)

    n_col_ok = (
        ref_candidates['n_footprints_mean'].gt(n_min)
        if 'n_footprints_mean' in ref_candidates.columns
        else pd.Series(True, index=ref_candidates.index)
    )

    # The value gate always applies.  Half the candidate's own group's q-th
    # percentile where that exists, never below the reference-wide floor;
    # the floor alone otherwise.  A group with no threshold of its own (an
    # unseen group, or one whose linked parcels all report 0) falls back to
    # the floor rather than to no gate -- note clip(lower=NaN) is a silent
    # no-op in pandas, so that NaN has to be filled explicitly.
    # The candidate's own density, with an account value its layer
    # repeats on several polygons counted once over the account's land
    # (account_value_density). The threshold above stays calibrated on
    # each polygon's stated density, as before.
    candidate_per_ha = _positive_value_density(
        account_value_density(ref_polys, value_column=IMPROVEMENT_READ_COLUMN).reindex(
            ref_candidates.index
        )
    )
    if imp_val_q_col in ref_candidates.columns:
        threshold = (
            pd.to_numeric(ref_candidates[imp_val_q_col], errors='coerce')
            .div(2)
            .clip(lower=imp_val_floor)
            .fillna(imp_val_floor)
        )
    else:
        threshold = pd.Series(imp_val_floor, index=ref_candidates.index)
    # notna() carries the "positive improvement value" requirement: an
    # unbuilt parcel is not a missing footprint, whichever way its source
    # spells the absence.
    val_col_ok = candidate_per_ha.notna() & candidate_per_ha.gt(threshold)

    # A lot whose use code lags its construction (a county that codes a
    # new subdivision's lots "VAC RES" until reappraisal) sits in a group
    # with few footprints and fails the group gate though the roll values
    # a house on it. Enough improvement per square meter passes the group
    # gate instead; the value gate still applies. Off unless a recipe
    # sets it, because a group's rate is what holds back vacant land in
    # counties whose codes are current.
    bypass = thresholds.get('group_gate_value_per_m2')
    if bypass is not None:
        n_col_ok = n_col_ok | candidate_per_ha.div(10_000).ge(float(bypass)).fillna(
            False
        )

    exclude = _excluded_lots(
        ref_polys,
        ref_candidates.index,
        group_col,
        parcel_ids_with_footprint,
        thresholds.get('lot_area_quantile_max'),
        exclude_use_pattern,
        state.verbose,
        area_m2_min=thresholds.get('lot_area_m2_min'),
    )

    if skip_beside_drawn_account:
        # A condominium cluster outline is not the account's drawn
        # building here: it carries no overlap area of its own in the
        # building overlay, so the parcel curate's divide_account_values
        # cannot weigh the account's lots by it and divides by lot area,
        # where a stand-in is what receives a lot's share.
        # Measured 2026-11-18 on US-TX-BRA: 1,233 of 1,354 valued lots kept.
        from openplaces.io.harmonizer.links.condo_clusters import (
            CLUSTER_SOURCE_PREFIX,
        )

        source = (
            state.spine['geometry_source']
            if ('geometry_source' in state.spine.columns)
            else pd.Series(pd.NA, index=state.spine.index)
        )
        cluster_ids = set(
            state.spine.index[
                source.astype('string').str.startswith(CLUSTER_SOURCE_PREFIX, na=False)
            ]
        )
        pairs = crosswalk.index.to_frame(index=False)
        drawn_lots = pd.Index(
            pairs.loc[~pairs.iloc[:, 0].isin(cluster_ids), 'parcel_id'].unique()
        )
        beside = beside_drawn_account(
            ref_polys, drawn_lots, value_column=IMPROVEMENT_READ_COLUMN
        ).reindex(ref_candidates.index, fill_value=False)
        if state.verbose:
            print(
                f'  Infer: {int((beside & n_col_ok & val_col_ok).sum()):,d} '
                'candidates of accounts drawn on another lot left out'
            )
        exclude = exclude | beside

    mask_inferred = n_col_ok & val_col_ok & ~exclude
    ref_inferred = ref_candidates[mask_inferred]

    footprints_from_ref = add_openlocationcode_index(
        ref_inferred[['geometry']].reset_index(), name=state.spine.index.name
    )
    footprints_from_ref = footprints_from_ref[
        ~footprints_from_ref.index.isin(state.spine.index)
    ]
    _source_id = source_id_from_recipe_id(recipe_id)
    _et = entity_type or recipe_id.rsplit('_', 1)[-1].split('-', 1)[0]
    footprints_from_ref['geometry_source'] = f'{_et}.{_source_id}'
    # Record which reference entity seeded each inferred row. Provenance a
    # reader can use directly, and what lets an attribute-only successor
    # recipe rebuild metadata['inferred_from_{recipe_id}'] from the saved
    # spine alone (see load_geospine) -- the in-memory frame below does
    # not survive the geometry/attribute recipe split.
    footprints_from_ref['geometry_source_id'] = footprints_from_ref['parcel_id']

    state.spine = pd.concat(
        [
            state.spine,
            footprints_from_ref[['geometry', 'geometry_source', 'geometry_source_id']],
        ]
    ).sort_index()

    if state.spine.index.duplicated().any():
        n_dup = state.spine.index.duplicated().sum()
        warnings.warn(f'{n_dup} duplicate spine IDs for {state.admin_id}.')
        state.spine = make_index_unique(state.spine, sort_duplicates_by_area=True)

    if state.verbose:
        print(
            f'  Infer: +{len(footprints_from_ref):,d} reference-inferred spine entries'
        )
    if state.timer:
        state.timer.mark('Infer')

    state.metadata[f'inferred_from_{recipe_id}'] = footprints_from_ref
    return state
