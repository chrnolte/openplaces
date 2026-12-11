"""Registered curation steps that estimate a missing parcel land value.

Land-value imputation and inference is expected to grow into a substantial area
of this codebase, so it gets its own submodule rather than living alongside the
generic gap-fillers in :mod:`imputers`.

The step `impute_land_value` reads its inputs once (`_Inputs`), derives the
cohort bands (`_Bands`), learns tiered group statistics through one
`_TierLearner` for both estimators, chooses between them per row (and per
admin unit where asked), and writes the two outputs with their provenance.
Split that way on 2026-09-29 from one 655-line body built on nested
closures; the arithmetic is unchanged, and the parcel oracle pinned it.
"""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd

from openplaces.core.provenance import ImputationMethod, mark_imputed, mark_open
from openplaces.io.curator import CurateState, _register

_DEFAULT_RESIDENTIAL_CLASSES = [
    'Single-Family',
    'Multi-Family',
    'Manufactured Home',
    'Manufactured Home Park',
    'Multiple Single-Family',
    'Townhome',
    'Condominium',
    'Residential',
]

_RATE_STATISTICS = ('mean', 'median', 'min', 'max')
_ESTIMATORS = ('rate', 'land_share', 'hybrid')
#: Built share of a lot: footprint area over lot area. Bin edges chosen
#: to separate an empty lot from a suburban house from a covered urban
#: one; the residual signal it carries is monotonic across all five
#: states measured 2026-09-22.
_DEFAULT_COVERAGE_BINS = [0.02, 0.05, 0.10, 0.20, 0.40]
# How far a roll's total may exceed land plus other value before a 0
# improvement reads as contradicted. Rolls round each figure on its
# own, some to the dollar and some to $10 or $100, and a structure
# worth less than this is no structure value for any use of it.
_ZERO_IMPROVEMENT_TOLERANCE = 100.0
_SQFT_TO_M2 = 0.09290304


def _incoming_source(curated, column: str) -> pd.Series:
    """Return *column*'s per-row provenance token, or a constant fallback.

    Falls back to the column's own name where no ``{column}_source``
    sidecar exists yet -- honest ("this came from the land_value_market column")
    and, more importantly, non-null, so a passthrough row is never left
    looking like a row nothing decided.
    """
    from openplaces.io.curator.provenance import source_column

    side = source_column(column)
    if side in curated.columns:
        return curated[side].astype(object)
    return pd.Series(column, index=curated.index, dtype=object)


#: Peer-group columns in words, for a label's bracket, short enough to
#: read in a table: `use` is residential or not, `class` the land use
#: class. A column not listed reads as its name without underscores.
_PEER_WORDS = {
    'address_street': 'street',
    'land_use_class': 'class',
    '_is_residential': 'use',
    '_size_band': 'lot size',
    '_coverage_band': 'coverage',
    'tax_class_label': 'use group',
}


def _peer_words(tier_cols, other_classes: bool = False) -> str:
    """The peer group of a tier, in words (`peers by street and city`).

    *other_classes* says the peers are of other classes than the
    record's (a class taken off the share learns from its neighbors):
    `other-class peers by city and use`. Commas are left out, since
    they separate the bracket's items.
    """
    words = [
        _PEER_WORDS.get(c, ' '.join(c.replace('_', ' ').split())) for c in tier_cols
    ]
    joined = words[0] if len(words) == 1 else f'{" ".join(words[:-1])} and {words[-1]}'
    head = 'other-class peers by' if other_classes else 'peers by'
    return f'{head} {joined}'


def _open_rows(state: CurateState, curated, columns) -> pd.Series:
    """Rows none of whose *columns* a public bundle would withhold.

    Asks the delivery's own redaction rules
    (`redaction.find_restricted`, over the restricted inputs
    `terms.restricted_inputs` lists for this unit) rather than a second
    reading of the tokens, so an estimate learned only from these rows
    saw nothing a public bundle may not carry. A missing cell is never
    withheld, so a candidate whose land value is empty is open when
    the values it is estimated from are.
    """
    from openplaces.core.attribute_registry import PROVENANCE_SOURCE_SUFFIX
    from openplaces.io.delivery.redaction import find_restricted
    from openplaces.io.delivery.terms import restricted_inputs

    is_open = pd.Series(True, index=curated.index)
    recipe = state.recipe.get('recipe_id') or state.recipe
    sources = restricted_inputs(recipe, [str(state.admin_id)])
    if not sources:
        return is_open
    columns = [c for c in dict.fromkeys(columns) if c in curated.columns]
    keep = columns + [
        f'{c}{PROVENANCE_SOURCE_SUFFIX}'
        for c in [*columns, 'geometry']
        if f'{c}{PROVENANCE_SOURCE_SUFFIX}' in curated.columns
    ]
    frame = pd.DataFrame(curated[keep])
    admin_column = '_open_rows_admin_id'
    frame[admin_column] = str(state.admin_id)
    found = find_restricted(frame, sources, admin_column)
    is_open &= ~found['rows']
    for column in columns:
        if column in found['cells']:
            is_open &= ~found['cells'][column]
    return is_open


def _lot_key(curated) -> pd.Series | None:
    """Identical-geometry key per record, or None where none can be formed.

    The key `_share_of_lot` divides a lot by, and the one that tells a
    lot's repeated figure from a record's own (see `_read_inputs`).
    """
    if 'geometry' not in curated.columns:
        return None
    try:
        return gpd.GeoSeries(curated['geometry'], index=curated.index).to_wkb()
    except Exception:
        return None


def _share_of_lot(curated, lot_value, improvement_value_market) -> pd.Series:
    """Split each lot's estimated land value among the records on that lot.

    A condominium development is one lot carrying one land value, and the
    assessor writes one record per unit -- every record repeating the
    development's whole area. Multiplying the local rate by that area
    therefore charges each unit for the entire lot: measured in Beaufort
    NC, 169 of 360 condo records share a geometry with another, in groups
    of up to 44, one of them spanning 212.9 ha. This divides the lot's
    value instead of repeating it, which is the same conservation rule
    :data:`~openplaces.io.harmonizer.apportion.WHOLE_VALUE_COLUMNS`
    applies when a parcel's value reaches several buildings.

    **Lots are identified by identical geometry, never by identical
    area.** A platted subdivision sells many lots cut to the same size, so
    an area key would split their land values between unrelated
    neighbours: in the same county 635 Single-Family parcels share an area
    with another (groups up to 7) while only 18 share a *geometry* (groups
    of 2, which are true duplicates). Area identity would have introduced
    a worse bug than the one being fixed.

    Each record's share is proportional to its own improvement value,
    which mirrors how a condominium declaration assigns percentage
    interest in the common area -- a penthouse holds more of the land than
    a studio. Where a group's improvement values are all missing or zero
    there is nothing to weight by, and the lot is split evenly.

    Returns
    -------
    pandas.Series
        Per-record land value, aligned to *curated*. Identical to
        *lot_value* for any record that does not share its geometry, so a
        pipeline whose parcels are all distinct is unaffected.
    """
    key = _lot_key(curated)
    if key is None:
        return lot_value

    shared = key.notna() & key.duplicated(keep=False)
    if not shared.any():
        return lot_value

    result = lot_value.copy()
    # Force plain float64 rather than a nullable dtype before any numpy
    # call: a source whose improvement value arrives as pandas `Float64`
    # propagates `pd.NA` through the groupby, and `np.where` raises
    # "boolean value of NA is ambiguous" on the mask instead of treating
    # it as False. New Hanover NC hit exactly that.
    weight = pd.Series(
        pd.to_numeric(improvement_value_market, errors='coerce').to_numpy(
            dtype='float64', na_value=np.nan
        ),
        index=curated.index,
    )
    weight = weight.where(weight > 0).fillna(0.0)
    group = key.where(shared)
    total = weight.groupby(group).transform('sum').to_numpy(dtype='float64')
    size = group.groupby(group).transform('size').to_numpy(dtype='float64')
    # Fall back to an even split only where no record on the lot carries a
    # usable improvement value; a partly-populated group still weights by
    # what it has. np.where evaluates both branches, so both divisions are
    # guarded rather than relying on the mask to skip them.
    safe_total = np.where(total > 0, total, 1.0)
    safe_size = np.where(size > 0, size, 1.0)
    fraction = np.where(total > 0, weight.to_numpy() / safe_total, 1.0 / safe_size)
    result.loc[shared] = (lot_value * pd.Series(fraction, index=curated.index)).loc[
        shared
    ]
    return result


def _fit_exponent(area: np.ndarray, land: np.ndarray, bands: int = 5) -> float | None:
    """Elasticity of land value to lot area, from quantile medians.

    Fitted on band medians rather than on rows, so one mispriced parcel
    cannot set the slope, and clipped to [0, 1]: land value that falls
    as a lot grows, or rises faster than its area, is an artifact of
    the records rather than a property of a market.
    """
    if len(area) < bands * 2:
        return None
    try:
        band = pd.qcut(area, bands, labels=False, duplicates='drop')
    except ValueError:
        return None
    x, y = [], []
    for k in pd.unique(band[~pd.isna(band)]):
        keep = band == k
        a, v = np.median(area[keep]), np.median(land[keep])
        if a > 0 and v > 0:
            x.append(np.log(a))
            y.append(np.log(v))
    if len(x) < 3:
        return None
    slope = np.polyfit(x, y, 1)[0]
    return float(np.clip(slope, 0.0, 1.0))


def _resolve_rate_exponent(
    rate_exponent, curated, city_column, land_value_market, parcel_area, rate_donor
) -> pd.Series:
    """Per-row exponent for the per-area rate, fixed or fitted per city."""
    if rate_exponent != 'fitted':
        return pd.Series(float(rate_exponent), index=curated.index)

    area = parcel_area.where(rate_donor)
    chunk = _fit_exponent(
        area[rate_donor].to_numpy(dtype='float64'),
        land_value_market[rate_donor].to_numpy(dtype='float64'),
    )
    out = pd.Series(np.nan, index=curated.index)
    if city_column in curated.columns:
        city = curated[city_column].astype('string')
        for rows in curated.groupby(city, dropna=False).groups.values():
            donors = rows.intersection(curated.index[rate_donor])
            if not len(donors):
                continue
            fitted = _fit_exponent(
                parcel_area.loc[donors].to_numpy(dtype='float64'),
                land_value_market.loc[donors].to_numpy(dtype='float64'),
            )
            if fitted is not None:
                out.loc[rows] = fitted
    # A city too small to fit takes the chunk's, and a chunk too small
    # to fit keeps the old assumption rather than inventing one.
    return out.fillna(chunk if chunk is not None else 1.0)


@dataclass
class _Inputs:
    """The columns `impute_land_value` reads, parsed once, and the masks
    every estimator shares. Series are aligned to the curated index."""

    land_value_market: pd.Series
    improvement_value_market: pd.Series
    footprint_area: pd.Series
    parcel_area: pd.Series
    total_value_market: pd.Series
    has_area: pd.Series
    is_residential: pd.Series
    candidate: pd.Series
    rate_donor: pd.Series
    share_donor: pd.Series
    recorded_total: pd.Series
    recorded_land: pd.Series
    has_recorded_land: pd.Series
    other_value_market: pd.Series
    lot_total_repeated: pd.Series
    exponent: pd.Series
    per_area: pd.Series
    land_share: pd.Series


def _read_inputs(
    curated,
    *,
    land_value_column: str,
    improvement_value_column: str,
    footprint_area_column: str,
    parcel_area_column: str,
    total_value_column: str,
    other_value_column: str,
    land_use_column: str,
    peer_group_column: str,
    residential_classes: list[str],
    footprint_ratio_threshold: float,
    min_donor_area_ha: float,
    rate_exponent,
    city_column: str,
    use_share: bool,
) -> _Inputs:
    """Parse the value columns and derive candidacy, donors and the rates."""
    land_value_market = pd.to_numeric(curated[land_value_column], errors='coerce')
    improvement_value_market = pd.to_numeric(
        curated[improvement_value_column], errors='coerce'
    )
    footprint_area = pd.to_numeric(curated[footprint_area_column], errors='coerce')
    parcel_area = pd.to_numeric(curated[parcel_area_column], errors='coerce')

    # has_area gates both candidacy and donor eligibility on the LOT area --
    # that's what the rate/estimate below actually divides/multiplies by, not
    # footprint_area (used only for the eligibility signal further down).
    has_area = parcel_area.notna() & (parcel_area > 0)
    land_missing = land_value_market.isna() | (land_value_market <= 0)
    improvement_ok = improvement_value_market.notna() & (improvement_value_market > 0)
    is_residential = curated[land_use_column].astype(object).isin(residential_classes)

    peer_median = footprint_area.groupby(
        curated[peer_group_column], observed=True
    ).transform('median')
    footprint_heavy = (footprint_area > footprint_ratio_threshold * peer_median) & (
        peer_median > 0
    )

    # A land share multiplies the record's own value, not its lot area,
    # so it needs no area to produce an estimate.
    candidate = (
        land_missing
        & improvement_ok
        & (has_area | use_share)
        & (is_residential | footprint_heavy)
    )

    # A donor teaches a per-area rate by division, so a parcel whose
    # recorded area is a rounding artifact rather than a lot teaches an
    # arbitrarily large one. Measured in Beaufort NC: the three donors
    # under 0.0001 ha carry a median rate of $39bn/ha, and the county's
    # single worst donor reaches $291bn/ha. Excluding them costs almost
    # nothing (they are a few hundred rows in ~675,000 donors) and is the
    # same shape of guard as the degenerate-join-key blanking in
    # io.harmonizer.links -- a value too extreme to be real is dropped
    # before it can teach anything, not after.
    rate_donor = (
        land_value_market.notna()
        & (land_value_market > 0)
        & has_area
        & (parcel_area >= min_donor_area_ha)
    )
    # How land value scales with lot area. The shipped rate assumes
    # strict proportionality, `land = rate * area`, an exponent of 1.
    # Measured inside the estimator's own city cohorts on 2026-09-21,
    # over 1.92 million donors in six states, the elasticity of $/ha to
    # lot area is -0.42 to -1.06, which puts the exponent at roughly
    # 0.2 to 0.6 and never near 1. That single wrong assumption
    # produces both of the rate's failures: a small lot gets too little
    # land, so its structure value runs high, and a large lot gets too
    # much, so its structure is erased.
    exponent = _resolve_rate_exponent(
        rate_exponent, curated, city_column, land_value_market, parcel_area, rate_donor
    )
    per_area = (land_value_market / parcel_area.pow(exponent)).where(rate_donor)
    # A share is bounded in (0, 1), so the ratio blow-up the area guard
    # exists for cannot happen; a share donor only needs both parts.
    share_donor = land_value_market.notna() & (land_value_market > 0) & improvement_ok
    land_share = (
        land_value_market / (land_value_market + improvement_value_market)
    ).where(share_donor)

    # A recorded total is better evidence than any neighbour's rate, and
    # it splits the candidates into two genuinely different populations
    # (measured over 10,268 imputed rows in 76 rebuilt CHEER counties):
    #
    #  - total == improvement (65.2%): the source folded land into the
    #    improvement figure, which is the premise this whole step rests
    #    on. Nothing to recover, so the rate estimate stands -- but it is
    #    now capped, because land cannot exceed the parcel's whole value.
    #  - total > improvement (33.5%): a real land component was recorded
    #    all along and is total - improvement (less a roll's other value,
    #    below). No estimate needed, and the improvement figure is already
    #    land-free, so it must NOT be reduced afterwards. Two exceptions
    #    go to the rate instead: a total repeated on every record of a
    #    lot, and a residual that is only the other value.
    #
    # On the second group the estimate was not merely unnecessary but
    # wrong in both directions: median $35,438 against a recorded
    # $119,698, and a worst case of $486,079,430 against $37,053,906.
    total_value_market = (
        pd.to_numeric(curated[total_value_column], errors='coerce')
        if total_value_column in curated.columns
        else pd.Series(np.nan, index=curated.index)
    )
    recorded_total = total_value_market.notna() & (total_value_market > 0)
    # **A total repeated on every record of a lot is the lot's, not the
    # record's.** Some rolls write the building's whole total on each
    # condo unit while the improvement value is the unit's own, so
    # total - improvement charges every unit for the whole building.
    # Measured 2026-10-16 on US-NC-BUN: all 4,494 rows this subtraction
    # filled shared a lot geometry with a record carrying the identical
    # total, and they added $59.5B of land against about $12.8B
    # recorded in the county (one unit: $74,122,400 total, $512,000
    # improvement). Such rows are left to the rate, which
    # `_share_of_lot` divides among the lot's records. Dividing the
    # repeated total instead would fill a value from what co-occurs
    # under a shared key, which is not done here.
    lot_total_repeated = pd.Series(False, index=curated.index)
    key = _lot_key(curated)
    if key is not None:
        on_lot = key.notna() & recorded_total
        lot_total_repeated = on_lot & pd.DataFrame(
            {'key': key.where(on_lot), 'total': total_value_market.where(on_lot)}
        ).duplicated(keep=False)
    # **What a total holds beyond land and building is not land.**
    # MassGIS rolls state total = land + building + other, where other
    # is yard items (sheds, pools, paving). On a condo unit whose land is
    # 0, total - improvement is therefore the other value, read as land.
    # Measured 2026-11-28 on US-MA-SOM: on all 2,143 properties with land
    # 0 and a total above improvement, the residual equals OTHER_VAL
    # exactly. Subtracting it leaves no residual there, so those rows
    # fall to the rate. A source without the column subtracts nothing.
    other_value_market = (
        pd.to_numeric(curated[other_value_column], errors='coerce')
        .clip(lower=0)
        .fillna(0)
        if other_value_column in curated.columns
        else pd.Series(0.0, index=curated.index)
    )
    recorded_land = total_value_market - improvement_value_market - other_value_market
    has_recorded_land = (
        candidate
        & recorded_total
        & ~lot_total_repeated
        & improvement_value_market.notna()
        & (recorded_land > 0)
    )
    return _Inputs(
        land_value_market=land_value_market,
        improvement_value_market=improvement_value_market,
        footprint_area=footprint_area,
        parcel_area=parcel_area,
        total_value_market=total_value_market,
        has_area=has_area,
        is_residential=is_residential,
        candidate=candidate,
        rate_donor=rate_donor,
        share_donor=share_donor,
        recorded_total=recorded_total,
        recorded_land=recorded_land,
        has_recorded_land=has_recorded_land,
        other_value_market=other_value_market,
        lot_total_repeated=lot_total_repeated,
        exponent=exponent,
        per_area=per_area,
        land_share=land_share,
    )


@dataclass
class _Bands:
    """The stratifiers the share tiers use, None where a band cannot be
    formed; `far` is the floor-area ratio the hybrid switch reads."""

    far: pd.Series
    size_band: pd.Series | None
    coverage_band: pd.Series | None

    def derived(self) -> dict:
        return {
            '_size_band': self.size_band,
            '_coverage_band': self.coverage_band,
        }


def _derive_bands(
    curated,
    inputs: _Inputs,
    *,
    use_share: bool,
    floor_area_columns: list[str] | None,
    city_column: str,
    size_bands: int,
    footprint_area_column: str,
    coverage_bins: list[float] | None,
) -> _Bands:
    """Floor-area ratio, lot-size band and built coverage per row."""
    parcel_area, has_area = inputs.parcel_area, inputs.has_area
    far = pd.Series(np.nan, index=curated.index)
    present_floor_columns = [
        c for c in (floor_area_columns or []) if c in curated.columns
    ]
    if use_share and present_floor_columns:
        floor_sqft = pd.Series(np.nan, index=curated.index)
        for col in present_floor_columns:
            value = pd.to_numeric(curated[col], errors='coerce')
            floor_sqft = floor_sqft.fillna(value.where(value > 0))
        far = (floor_sqft * _SQFT_TO_M2) / (parcel_area * 10_000).where(has_area)

    # Lot-size band and built coverage, the two stratifiers the default
    # share tiers use. Size is cut *inside* the city, so "small" means
    # small for that place rather than for the country, and it needs
    # nothing the rate did not already need. Coverage needs only
    # geometry, which is why it reaches sources carrying no floor area
    # at all (Florida and Wisconsin: 0% floor area, 76% and 82%
    # footprint area, measured 2026-09-22).
    size_band = None
    coverage_band = None
    if use_share:
        ranked = parcel_area.where(has_area)
        if city_column in curated.columns:

            def _bands(values: pd.Series) -> pd.Series:
                if values.notna().sum() < size_bands * 2:
                    return pd.Series(np.nan, index=values.index)
                return pd.qcut(values, size_bands, labels=False, duplicates='drop')

            # Rows without a city form one group of their own. Keyed
            # on an empty string, not left NA: grouping by a string
            # column with dropna=False names that group pd.NA, and
            # transform's result-name check then raises "boolean value
            # of NA is ambiguous" (US-MA-SAL, 2026-10-16).
            size_band = ranked.groupby(
                curated[city_column].astype('string').fillna('')
            ).transform(_bands)
        elif ranked.notna().sum() >= size_bands * 2:
            size_band = pd.qcut(ranked, size_bands, labels=False, duplicates='drop')
        if footprint_area_column in curated.columns:
            built = pd.to_numeric(curated[footprint_area_column], errors='coerce') / (
                parcel_area * 10_000
            ).where(has_area)
            coverage_band = pd.cut(
                built,
                [0.0, *(coverage_bins or _DEFAULT_COVERAGE_BINS), np.inf],
                right=False,
                labels=False,
            )
    return _Bands(far, size_band, coverage_band)


class _TierLearner:
    """Tier-by-tier group statistic over donors, for one curated frame.

    Both estimators (the per-area rate and the land share) learn the same
    way: try each tier's grouping columns in order, take the *statistic*
    of the donors' value per group where at least *min_group_size* back
    it, and give a wanted row the first tier that has a group for it.
    """

    def __init__(
        self,
        curated,
        derived: dict,
        is_residential: pd.Series,
        fallback_group_column: str,
        statistic: str,
        min_group_size: int,
    ):
        self.curated = curated
        self.derived = derived
        self.is_residential = is_residential
        self.fallback_group_column = fallback_group_column
        self.statistic = statistic
        self.min_group_size = min_group_size

    def frame(self, cols: list[str]) -> pd.DataFrame | None:
        """The grouping columns as a frame, or None if one is unavailable."""
        data = {}
        for col in cols:
            if col == '_is_residential':
                data[col] = self.is_residential
            elif col in self.derived:
                if self.derived[col] is None:
                    return None
                data[col] = self.derived[col]
            elif col in self.curated.columns:
                data[col] = self.curated[col]
            else:
                return None
        return pd.DataFrame(data, index=self.curated.index)

    def learn(
        self, tiers, is_donor, donor_value, wanted, method=None, other_classes=False
    ):
        """Estimate per wanted row from the first tier with enough donors.

        Returns the estimate and the label per row, missing where no
        tier reached the row. The label names *method* and, in words,
        the peer group (`imputed from area rate (peers by street and
        city)`); *other_classes* says the peers are of other classes
        than the record's. Without *method* (a scoring run whose labels
        are dropped) none is written.
        """
        curated = self.curated
        estimate = pd.Series(np.nan, index=curated.index)
        tier_used = pd.Series(pd.NA, index=curated.index, dtype=object)
        for tier_cols in [*tiers, [self.fallback_group_column]]:
            still_needed = wanted & estimate.isna()
            if not still_needed.any():
                break
            tier_df = self.frame(tier_cols)
            if tier_df is None:
                continue
            key_present = tier_df.notna().all(axis=1)
            donor_mask = is_donor & key_present
            if not donor_mask.any():
                continue
            donor_tier = tier_df.loc[donor_mask].copy()
            donor_tier['_value'] = donor_value.loc[donor_mask]
            grouped = donor_tier.groupby(tier_cols, observed=True)['_value']
            rate = grouped.agg(self.statistic)
            rate = rate.where(grouped.size() >= self.min_group_size).dropna()
            if rate.empty:
                continue
            mapped = tier_df.merge(
                rate.rename('_estimate').reset_index(), on=tier_cols, how='left'
            )['_estimate']
            mapped.index = curated.index

            fill = still_needed & key_present & mapped.notna()
            estimate.loc[fill] = mapped.loc[fill]
            if method is not None:
                tier_used.loc[fill] = mark_imputed(
                    None, method, detail=_peer_words(tier_cols, other_classes)
                )
        return estimate, tier_used


def _prefers_share_by_unit(
    state: CurateState,
    learner: _TierLearner,
    inputs: _Inputs,
    *,
    group_tiers,
    share_group_tiers,
    choice_admin_level: int,
    choice_min_donors: int,
) -> pd.Series:
    """Per row, whether its admin unit's donors favor the land share.

    Each donor is estimated from the *other* half of the unit's donors,
    so no donor is scored against a peer group it belongs to and neither
    estimator can recover a row by remembering it.
    """
    from openplaces.io.curator.reconcilers import _resolve_admin_group

    curated = learner.curated
    land_value_market, improvement_value_market = (
        inputs.land_value_market,
        inputs.improvement_value_market,
    )
    fold = pd.Series(
        (
            pd.util.hash_pandas_object(curated.index.to_series(), index=False) % 2
        ).to_numpy()
        == 1,
        index=curated.index,
    )

    def _out_of_sample(tiers, donors, value):
        out = pd.Series(np.nan, index=curated.index)
        for side in (True, False):
            wanted = donors & (fold != side)
            if not wanted.any():
                continue
            part, _ = learner.learn(tiers, donors & (fold == side), value, wanted)
            out = out.where(~wanted, part)
        return out

    # A donor's improvement value excludes its land; a candidate's
    # holds both, which is what makes it a candidate. Fold the land
    # back in so a donor is scored in the shape a candidate arrives
    # in, not in one no candidate ever has.
    folded = improvement_value_market.add(land_value_market, fill_value=0)
    lot = _out_of_sample(
        group_tiers, inputs.rate_donor & inputs.has_area, inputs.per_area
    )
    by_rate_oos = _share_of_lot(
        curated, lot * inputs.parcel_area.pow(inputs.exponent), folded
    )
    by_share_oos = (
        _out_of_sample(share_group_tiers, inputs.share_donor, inputs.land_share)
        * folded
    )
    scored = (
        inputs.rate_donor
        & (land_value_market > 0)
        & by_rate_oos.notna()
        & by_share_oos.notna()
    )
    group = _resolve_admin_group(state, curated, choice_admin_level)
    units = (
        pd.Series(str(state.admin_id), index=curated.index)
        if group is None
        else group.fillna(str(state.admin_id))
    )
    err_rate = (by_rate_oos / land_value_market - 1).abs().where(scored)
    err_share = (by_share_oos / land_value_market - 1).abs().where(scored)
    prefers = (scored.groupby(units).transform('sum') >= choice_min_donors) & (
        err_share.groupby(units).transform('median')
        < err_rate.groupby(units).transform('median')
    )
    if state.verbose:
        chosen = sorted(units[prefers].unique())
        print(
            f'  impute_land_value: {len(chosen):,} of '
            f'{units.nunique():,} admin unit(s) lead with the land '
            f'share ({", ".join(map(str, chosen[:8]))}'
            f'{", ..." if len(chosen) > 8 else ""}).'
        )
    return prefers.fillna(False)


def _estimate_by_rate(learner: _TierLearner, inputs: _Inputs, group_tiers):
    """The per-area rate over the lot, divided among the records on it
    and capped at a recorded total."""
    curated = learner.curated
    rate, rate_tier = learner.learn(
        group_tiers,
        inputs.rate_donor,
        inputs.per_area,
        inputs.candidate & inputs.has_area,
        method=ImputationMethod.AREA_RATE,
    )
    # rate * area is the value of the LOT, which is not the same
    # thing as the value of the parcel record when several records
    # share one lot.
    lot_value = rate * inputs.parcel_area.pow(inputs.exponent)
    by_rate = _share_of_lot(curated, lot_value, inputs.improvement_value_market)
    # Conservation: a parcel cannot hold more land value than its
    # own recorded total. Only bites where a total was recorded.
    by_rate = by_rate.where(
        ~inputs.recorded_total, np.minimum(by_rate, inputs.total_value_market)
    )
    return by_rate, rate_tier


def _estimate_by_share(
    learner: _TierLearner,
    inputs: _Inputs,
    *,
    in_share_class: pd.Series,
    share_group_tiers,
    group_tiers,
):
    """The land share of the record's own value; a class taken off the
    share gets the neighbouring rate over its lot instead."""
    curated = learner.curated
    improvement_value_market = inputs.improvement_value_market
    # A class named in `share_classes` is one whose recorded land
    # figure is a bookkeeping convention rather than a price: the
    # ratio of a condominium's land rate to its neighbours' runs
    # from 0.001 to 5.7 across ten counties, and it sorts by county
    # inside one statewide source. So those rows learn from the
    # residential land around them and **never from their own
    # class**, which is also why they are excluded from the donor
    # side of both calls. Before 2026-09-22 the opposite held: the
    # class-keyed tiers ran first, so 12,784 of Boston's 17,771
    # condominium estimates came from 79 condominium donors and
    # reproduced whatever convention the assessor used.
    clean_donor = inputs.share_donor & ~in_share_class
    share, share_tier = learner.learn(
        share_group_tiers,
        clean_donor,
        inputs.land_share,
        inputs.candidate & ~in_share_class,
        method=ImputationMethod.VALUE_SHARE,
    )
    # The candidate's improvement value already holds its land (that
    # is what makes it a candidate), and a recorded total equal to it
    # is the same figure, so the share applies to the improvement
    # value either way. share < 1 keeps the structure positive.
    by_share = share * improvement_value_market

    # **A share is not transferable across densities; a rate is.**
    # A share says "land is 40% of what this property is worth",
    # which is a statement about a house on its own lot. Applied to
    # a unit in a 200-unit building it prices that lot's land at
    # roughly the number of units times the neighbourhood rate. So
    # a class routed here takes the neighbouring land *rate* over
    # its lot, and `_share_of_lot` then divides that one lot value
    # among the records standing on it, weighted by what each is
    # worth. The lot keeps the whole estimate however many records
    # share it, which is the invariant the maintainer set on
    # 2026-09-22: a building may hold a fraction, the parcel holds
    # all of it.
    class_rate, class_tier = learner.learn(
        group_tiers,
        inputs.rate_donor & ~in_share_class,
        inputs.per_area,
        inputs.candidate & in_share_class & inputs.has_area,
        # A per-area rate, not a share, learned from peers of other
        # classes: the class was routed off the share onto its
        # neighbors' rate.
        method=ImputationMethod.AREA_RATE,
        other_classes=True,
    )
    by_class = _share_of_lot(
        curated,
        class_rate * inputs.parcel_area.pow(inputs.exponent),
        improvement_value_market,
    )
    # Land cannot take more than the record's own value, the same
    # conservation the rate path applies against a recorded total.
    by_class = np.minimum(by_class, improvement_value_market)
    use_class = in_share_class & by_class.notna()
    by_share = by_share.where(~use_class, by_class)
    share_tier = share_tier.where(~use_class, class_tier)
    return by_share, share_tier


def _write_outputs(
    curated,
    inputs: _Inputs,
    shared: pd.Series,
    tier_used: pd.Series,
    *,
    land_value_column: str,
    improvement_value_column: str,
    output_land_value: str,
    output_improvement_value: str,
    improvement_from_total: bool = False,
    open_estimate: bool = False,
    stated_zero_column: str | None = None,
) -> pd.Series:
    """Write the two coalesced outputs and their provenance; return the
    mask of rows this step estimated. With *open_estimate*, every
    estimate's label also says it was learned from open values only
    (`mark_open`), which `io.delivery.redaction` reads, so it may ship
    where the unit's restricted values are withheld. With
    *improvement_from_total*, a 0 improvement under a larger total
    takes the remainder."""
    from openplaces.io.curator.provenance import record_sources

    # The arithmetic is the method itself, with no source in brackets
    # (`imputed from total minus improvement`).
    recorded_token = mark_imputed(None, ImputationMethod.TOTAL_MINUS_IMPROVEMENT)
    recorded_improvement_token = mark_imputed(None, ImputationMethod.TOTAL_MINUS_LAND)
    if open_estimate:
        tier_used = tier_used.map(mark_open, na_action='ignore')
        recorded_token = mark_open(recorded_token)
        recorded_improvement_token = mark_open(recorded_improvement_token)
    land_value_market, improvement_value_market = (
        inputs.land_value_market,
        inputs.improvement_value_market,
    )
    has_recorded_land = inputs.has_recorded_land
    has_estimate = inputs.candidate & shared.notna() & ~has_recorded_land

    land_value_market_imputed = pd.Series(np.nan, index=curated.index)
    has_real_land = land_value_market.notna() & (land_value_market > 0)
    land_value_market_imputed.loc[has_real_land] = land_value_market.loc[has_real_land]
    land_value_market_imputed.loc[has_estimate] = shared.loc[has_estimate]
    land_value_market_imputed.loc[has_recorded_land] = inputs.recorded_land.loc[
        has_recorded_land
    ]

    improvement_value_market_imputed = pd.Series(np.nan, index=curated.index)
    # A recorded 0 is the roll's statement that the lot carries no
    # structure value (vacant land, a shed the assessor does not
    # value), and this column reaches a building as structure_value,
    # where a 0 is kept rather than filled (maintainer, 2026-09-22).
    # But a 0 is a statement only where the roll's own figures agree
    # with it: land valued, and a total, where given, no larger than
    # land plus other value. Some sources write 0 where the county
    # reported no split at all. Measured 2026-10-31 on US-NC-UNI:
    # 108,516 of 115,646 parcels carry a total with land and
    # improvement both 0, and Forsyth NC's blank records carry 0 for
    # both with no total. Such a 0 says nothing and stays missing
    # (maintainer, 2026-10-31). Land keeps its > 0 test: a 0 land
    # value is a gap this step estimates.
    zero = improvement_value_market.eq(0)
    beyond_land = (
        inputs.total_value_market
        - land_value_market.fillna(0)
        - inputs.other_value_market
    ).where(inputs.recorded_total)
    total_agrees = ~inputs.recorded_total | (beyond_land <= _ZERO_IMPROVEMENT_TOLERANCE)
    # A 0 the account division put on a lot, every account reaching it
    # having placed its stated improvement on its other lots, is the
    # roll's statement for this lot (divide_account_values,
    # on_other_lots). The total test cannot confirm it where the total
    # and the land are not one statement: on a total-only roll the lot
    # holds the roll's total by area beside the parcel layer's land.
    # Measured 2026-11-17 on US-TX-HRD: 518 buildings' 0 went missing without it.
    if stated_zero_column and stated_zero_column in curated.columns:
        placed = curated[stated_zero_column].astype('boolean').fillna(False)
        total_agrees = total_agrees | placed.astype(bool)
    stated_zero = zero & (land_value_market > 0) & total_agrees
    # Where the total exceeds land and other value, the remainder may be
    # the structure's value: the same arithmetic as recorded land
    # above, mirrored. Only where a county's recipe says so: in most
    # counties the remainder is a fraction of a structure value (yard
    # items, an outbuilding, a home listed apart), so by default the
    # contradicted 0 stays missing. Never on a total repeated across a
    # lot's records, which is the lot's, not this record's (see
    # _read_inputs).
    has_recorded_improvement = (
        zero
        & (land_value_market > 0)
        & ~total_agrees
        & ~inputs.lot_total_repeated
        & improvement_from_total
    )
    has_real_improvement = (improvement_value_market > 0) | stated_zero
    improvement_value_market_imputed.loc[has_real_improvement] = (
        improvement_value_market.loc[has_real_improvement]
    )
    improvement_value_market_imputed.loc[has_recorded_improvement] = beyond_land.loc[
        has_recorded_improvement
    ]
    # Subtract only where the land estimate was carved out of this same
    # improvement figure. A recorded-total row's improvement value already
    # excludes land, so subtracting again would charge it twice.
    # A result at or below 0 means our own land estimate reached the
    # roll's value. It stays missing: a 0 would claim the building is
    # worth nothing on the strength of our estimate (and later get the
    # reason `no_value`, a statement about the roll).
    remainder = (
        improvement_value_market.loc[has_estimate]
        - land_value_market_imputed.loc[has_estimate]
    )
    remainder = remainder.where(remainder > 0)
    improvement_value_market_imputed.loc[has_estimate] = remainder
    has_remainder = has_estimate & improvement_value_market_imputed.notna()

    curated[output_land_value] = land_value_market_imputed
    curated[output_improvement_value] = improvement_value_market_imputed

    # Provenance for both outputs. Each is a passthrough of a real
    # assessed value on most rows and this step's own estimate on the
    # rest, and only this step knows which is which per row -- what
    # reaches a downstream step is two columns of dollars with nothing
    # to tell them apart. So record both sides: the incoming token
    # carried forward for a passthrough, and the peer-group tier that
    # produced the estimate, marked imputed, for the rest. The two
    # masks are disjoint by construction (has_estimate only ever holds
    # where the source left the value missing), so the write order
    # between them does not matter.
    record_sources(
        curated,
        output_land_value,
        _incoming_source(curated, land_value_column),
        mask=has_real_land & ~has_estimate,
    )
    # The labels name their method and peers already
    # (`imputed from area rate (peers by city)`, _TierLearner.learn).
    record_sources(
        curated, output_land_value, tier_used, mask=has_estimate, imputed=True
    )
    # Its own token: this land value is arithmetic on the parcel's own
    # recorded figures, not a neighbour's rate, and a reader deciding how
    # far to trust a number needs to be able to tell those apart. Still
    # marked imputed -- openplaces filled the cell either way.
    record_sources(
        curated,
        output_land_value,
        pd.Series(recorded_token, index=curated.index, dtype=object),
        mask=has_recorded_land,
        method=ImputationMethod.TOTAL_MINUS_IMPROVEMENT,
    )

    # improvement_value_market_imputed is the parcel's own improvement figure
    # minus the land value imputed above, so on an estimated row it is
    # derived twice over and inherits that row's tier. It carried no
    # provenance at all before, and it is the column that reaches a
    # footprint as structure_value -- which is how the delivered
    # structure_value_source came to read `parcel` for a number no
    # assessor ever wrote.
    record_sources(
        curated,
        output_improvement_value,
        _incoming_source(curated, improvement_value_column),
        mask=has_real_improvement & ~has_estimate,
    )
    record_sources(
        curated,
        output_improvement_value,
        tier_used,
        mask=has_remainder,
        imputed=True,
    )
    record_sources(
        curated,
        output_improvement_value,
        pd.Series(recorded_improvement_token, index=curated.index, dtype=object),
        mask=has_recorded_improvement,
        method=ImputationMethod.TOTAL_MINUS_LAND,
    )
    return has_estimate


def _impute_frame(
    state: CurateState,
    curated,
    *,
    estimate: bool,
    open_estimate: bool,
    land_value_column,
    improvement_value_column,
    total_value_column,
    other_value_column,
    footprint_area_column,
    parcel_area_column,
    land_use_column,
    residential_classes,
    peer_group_column,
    footprint_ratio_threshold,
    city_column,
    group_tiers,
    fallback_group_column,
    statistic,
    min_donor_area_ha,
    min_group_size,
    output_land_value,
    output_improvement_value,
    improvement_from_total,
    stated_zero_column,
    rate_exponent,
    floor_area_columns,
    share_group_tiers,
    size_bands,
    coverage_bins,
    share_classes,
    share_min_floor_area_ratio,
    share_when_rate_reaches,
    choose_estimator_by_admin_unit,
    choice_admin_level,
    choice_min_donors,
    use_rate,
    use_share,
) -> pd.Series:
    """Run `impute_land_value` on *curated*, in place; return the mask
    of rows it estimated. Without *estimate*, only the passthrough and
    the recorded-total land are written, which read nothing beyond the
    row itself."""
    inputs = _read_inputs(
        curated,
        land_value_column=land_value_column,
        improvement_value_column=improvement_value_column,
        footprint_area_column=footprint_area_column,
        parcel_area_column=parcel_area_column,
        total_value_column=total_value_column,
        other_value_column=other_value_column,
        land_use_column=land_use_column,
        peer_group_column=peer_group_column,
        residential_classes=residential_classes,
        footprint_ratio_threshold=footprint_ratio_threshold,
        min_donor_area_ha=min_donor_area_ha,
        rate_exponent=rate_exponent,
        city_column=city_column,
        use_share=use_share,
    )
    bands = _derive_bands(
        curated,
        inputs,
        use_share=use_share,
        floor_area_columns=floor_area_columns,
        city_column=city_column,
        size_bands=size_bands,
        footprint_area_column=footprint_area_column,
        coverage_bins=coverage_bins,
    )
    learner = _TierLearner(
        curated,
        bands.derived(),
        inputs.is_residential,
        fallback_group_column,
        statistic,
        min_group_size,
    )

    # land_value_market_imputed/improvement_value_market_imputed are the parcel's final,
    # best-available land/improvement value: a passthrough of the real value
    # wherever one exists, overridden only on the rows this step itself
    # derived an estimate for. Subtraction (in _write_outputs) must never
    # apply to a passthrough row: a normally, separately-assessed parcel's
    # improvement_value_market was never conflated with land in the first place.
    shared = pd.Series(np.nan, index=curated.index)
    tier_used = pd.Series(pd.NA, index=curated.index, dtype=object)
    by_rate = rate_tier = None
    if estimate and use_rate:
        by_rate, rate_tier = _estimate_by_rate(learner, inputs, group_tiers)
        shared, tier_used = by_rate, rate_tier
    if estimate and use_share:
        in_share_class = curated[land_use_column].astype(object).isin(share_classes)
        by_share, share_tier = _estimate_by_share(
            learner,
            inputs,
            in_share_class=in_share_class,
            share_group_tiers=share_group_tiers,
            group_tiers=group_tiers,
        )
        if use_rate:
            # Hybrid: the rate stays wherever it is reliable and the
            # share takes over where the rate is known to fail. Scored
            # 2026-09-17 on a 20% holdout of recorded land values (NC
            # 84,214, TX 91,896, Boston area 31,791): the share cut the
            # median absolute error on Condominium records from 0.67 to
            # 0.23 (NC) and 0.43 to 0.20 (TX), removed the rate's -45% to
            # -96% bias at floor-area ratios of 1.5 and above, and never
            # erased a structure where the rate erased 2.6-3.6%; but the
            # rate stayed better on low-density TX Single-Family (0.05
            # against 0.15), whose appraisal districts price land by
            # area. The switch was never worse than the rate in any
            # class and region tested.
            switch = by_share.notna() & (
                in_share_class
                | (bands.far >= share_min_floor_area_ratio).fillna(False)
                | by_rate.isna()
                | (
                    by_rate >= share_when_rate_reaches * inputs.improvement_value_market
                ).fillna(False)
            )
            if choose_estimator_by_admin_unit:
                prefers = _prefers_share_by_unit(
                    state,
                    learner,
                    inputs,
                    group_tiers=group_tiers,
                    share_group_tiers=share_group_tiers,
                    choice_admin_level=choice_admin_level,
                    choice_min_donors=choice_min_donors,
                )
                switch = switch | (prefers & by_share.notna())
            shared = by_rate.where(~switch, by_share)
            tier_used = rate_tier.where(~switch, share_tier)
        else:
            shared, tier_used = by_share, share_tier

    has_estimate = _write_outputs(
        curated,
        inputs,
        shared,
        tier_used,
        land_value_column=land_value_column,
        improvement_value_column=improvement_value_column,
        output_land_value=output_land_value,
        output_improvement_value=output_improvement_value,
        improvement_from_total=improvement_from_total,
        open_estimate=open_estimate,
        stated_zero_column=stated_zero_column,
    )

    return has_estimate


def _impute_open_only(state: CurateState, curated, columns, settings) -> pd.Series:
    """`impute_land_value` with *open_only*: learn from and estimate the
    open rows alone, write the rest without estimates; return the mask
    of rows estimated.

    The open rows run as a frame of their own, so every statistic the
    estimators compute (peer medians, fitted exponents, tiers, lot
    shares, the per-unit choice) sees no restricted value, not only the
    donor pool.
    """
    from openplaces.io.curator.provenance import source_column

    outputs = [settings['output_land_value'], settings['output_improvement_value']]
    outputs += [source_column(column) for column in outputs]
    is_open = _open_rows(state, curated, columns)
    parts, estimated = [], []
    for rows, estimate in ((is_open, True), (~is_open, False)):
        if not rows.any():
            continue
        part = curated.loc[rows].copy()
        estimated.append(
            _impute_frame(
                state, part, estimate=estimate, open_estimate=estimate, **settings
            )
        )
        parts.append(part.reindex(columns=outputs))
    combined = (
        pd.concat(parts).reindex(curated.index)
        if parts
        else pd.DataFrame(index=curated.index, columns=outputs)
    )
    for column in outputs:
        curated[column] = combined[column]
    if state.verbose:
        print(
            f'  impute_land_value: {int(is_open.sum()):,} of {len(curated):,} '
            'rows are open.'
        )
    if not estimated:
        return pd.Series(False, index=curated.index)
    return pd.concat(estimated).reindex(curated.index, fill_value=False)


@_register(
    'impute_land_value',
    phase='infer',
    reads=[
        '{land_value_column}',
        '{improvement_value_column}',
        '{total_value_column}',
        '{other_value_column}',
        '{footprint_area_column}',
        '{parcel_area_column}',
        '{land_use_column}',
        '{peer_group_column}',
        '{street_column}',
        '{city_column}',
        '{floor_area_columns}',
        '{stated_zero_column}',
    ],
    writes=[
        '{output_land_value}',
        '{output_improvement_value}',
        '{output_land_value}_source',
        '{output_improvement_value}_source',
    ],
    decides=['{output_land_value}', '{output_improvement_value}'],
)
def impute_land_value(
    state: CurateState,
    land_value_column: str = 'land_value_market',
    improvement_value_column: str = 'improvement_value_market',
    total_value_column: str = 'total_value_market',
    other_value_column: str = 'other_value_market',
    footprint_area_column: str = 'footprint_area_m2_in_parcel',
    parcel_area_column: str = 'area_ha',
    land_use_column: str = 'land_use_class',
    residential_classes: list[str] | None = None,
    peer_group_column: str = 'tax_class_label',
    footprint_ratio_threshold: float = 0.25,
    street_column: str = 'address_street',
    city_column: str = 'city',
    group_tiers: list[list[str]] | None = None,
    fallback_group_column: str = '_is_residential',
    statistic: str = 'median',
    min_donor_area_ha: float = 0.004,
    min_group_size: int = 5,
    output_land_value: str = 'land_value_market_imputed',
    output_improvement_value: str = 'improvement_value_market_imputed',
    estimator: str = 'rate',
    rate_exponent: float | str = 1.0,
    floor_area_columns: list[str] | None = None,
    share_group_tiers: list[list[str]] | None = None,
    size_bands: int = 5,
    coverage_bins: list[float] | None = None,
    share_classes: list[str] | None = None,
    share_min_floor_area_ratio: float = 1.0,
    share_when_rate_reaches: float = 1.0,
    choose_estimator_by_admin_unit: bool = False,
    choice_admin_level: int = 3,
    choice_min_donors: int = 100,
    open_only: bool = False,
    improvement_from_total: bool = False,
    stated_zero_column: str | None = None,
) -> CurateState:
    """Estimate a land value for parcels the source data left at 0/NaN.

    A parcel is a candidate when *land_value_column* is 0 or missing,
    *improvement_value_column* is present and positive (there is real assessed
    value on record -- a parcel missing both is a data gap, not a
    land-value-specific one, and is left untouched), *parcel_area_column* is a
    real positive value (needed to ever compute a dollar estimate), and there
    is evidence it should carry a land value: *land_use_column* is one of
    *residential_classes*, or this parcel's *footprint_area_column* exceeds
    *footprint_ratio_threshold* times the median *footprint_area_column*
    among parcels sharing its *peer_group_column* value.

    It reads the market basis only (the `_market` columns, ruling
    M40b): land, improvement, total and donors share that one basis,
    and a unit without market values gets no estimate from it.

    **Never confound *footprint_area_column* (total building footprint area)
    with *parcel_area_column* (the parcel's own lot area).** Land value is
    conventionally priced per unit of *land*, not per unit of building -- a
    small house on a large lot and a large house on a small lot can have very
    different footprint areas for similar lot sizes. *footprint_area_column*
    is used **only** for the footprint-share eligibility signal above ("is
    there a disproportionately large structure here"); the per-area rate and
    the final dollar estimate below always use *parcel_area_column* instead.

    Under the standard assessor identity ``total = land + improvement``,
    a *total_value_column* worth having changes what this step should do,
    and since 2026-08 enough sources map one that both cases are live.
    Where a recorded total **exceeds** the improvement figure, the land
    component was recorded all along and is exactly ``total -
    improvement``: that is used directly, no rate involved, and the
    improvement figure is left alone because it already excludes land.
    Where the total **equals** the improvement figure, the source folded
    land into it -- the premise this step exists for -- so the learned
    rate is used and then capped at the total, because no parcel holds
    more land value than its whole assessed value. A parcel with no
    recorded total falls back to the uncapped rate, as before.

    The per-area estimate is a *local* ``land_value_market / parcel_area`` rate --
    never ``improvement_value_market``, and never divided by footprint area -- learned
    from donor parcels (real, positive *land_value_column*, real positive
    *parcel_area_column*) sharing an increasingly broad cohort, tried in order
    via *group_tiers*: each tier is a list of column names donors and
    candidates are grouped by (default two tiers, ``[street_column,
    city_column]`` then ``[city_column, fallback_group_column]``, where
    *street_column* defaults to ``'address_street'`` -- the genuinely parsed,
    canonical street name
    :func:`openplaces.io.harmonizer.addresses.reconcile_addresses_df` writes at
    harmonize time, not a name this step derives itself -- skipped
    automatically when a tier's own columns are absent, or when a
    candidate's own key has a missing component: a merge on a missing key
    never matches, so it simply falls through to the next tier). A tier's
    group rate is suppressed when fewer than *min_group_size* donors back it.
    After every configured tier, a final, unconditional fallback groups donors
    by *fallback_group_column* alone (default ``'_is_residential'``, a
    synthetic residential-vs-non-residential split reusing
    *residential_classes* -- grouping this broadly, rather than by an exact
    category like *peer_group_column*, matters: a narrow category (e.g. a
    specific condominium use-subtype) can have too few *recorded* land values
    to be a reliable donor pool, and worse, per-unit condo land values are
    structurally smaller than a typical lot's, systematically biasing a
    narrowly-scoped fallback low). Since each curate call already processes
    exactly one admin-3 (county) unit (``process_by.admin_level: 3``), this
    last-resort fallback tier is implicitly county-scoped for free too -- but
    a county can span towns with wildly different land economics (a real
    Middlesex County, MA measurement: one town's average recorded rate was
    ~3.4x the county-wide average), so the second, *city*-scoped tier exists
    specifically to catch a candidate whose own street tier failed (e.g. no
    same-street donor at all, or an upstream address-parsing gap left its
    *street_column* unmatched to any real neighbor) *before* diluting it
    across the whole county. Extending the tier chain further (a future
    near-house-number match, an ``admin4_id`` or ``census_block_group_id``
    cohort) is a matter of adding another entry to *group_tiers* once the
    backing column exists; unresolved tiers are skipped gracefully rather than
    raising.

    *output_land_value*/*output_improvement_value* are the parcel's final,
    best-available land/improvement value, not sparse imputation-only
    columns: a row with a real *land_value_column* passes it straight through
    to *output_land_value* unchanged (real value wins, always); only a
    candidate row an estimate was actually found for gets
    ``rate * parcel_area`` instead. *output_improvement_value* mirrors
    *improvement_value_column* everywhere, **except** on that same
    estimated subset, where it becomes ``improvement_value_market -
    land_value_market_imputed`` instead, and missing (with no label) where
    that is 0 or less: a 0 would claim the building is worth nothing on
    the strength of this step's own land estimate, which the roll never
    said. A 0 the roll states is untouched -- subtracting only where
    *this step itself* derived the land estimate out of that same
    improvement value; a parcel whose land was already properly, separately
    assessed must never have it subtracted a second time. A row with neither
    a real value nor an estimate (missing and ineligible, or the group
    statistic was absent -- the same "left missing" behavior as
    :func:`imputers.impute_from_group_statistic`) stays missing in both
    outputs.

    Parameters
    ----------
    land_value_column, improvement_value_column : str, optional
        Bare parcel value columns (defaults ``'land_value_market'``,
        ``'improvement_value_market'``).
    footprint_area_column : str, optional
        Per-parcel total *building footprint* area in m2, clipped to each
        parcel's own boundary (default ``'footprint_area_m2_in_parcel'``,
        written by
        :func:`openplaces.io.harmonizer.attributes.summarize_footprint_morphology`).
        Used **only** for the footprint-share eligibility ratio -- never for
        the rate or the final dollar estimate; see *parcel_area_column*.
    parcel_area_column : str, optional
        The parcel's own polygon (lot) area in ha (default ``'area_ha'``,
        written by :func:`openplaces.io.curator.inferers.derive_metrics` from
        the parcel's real geometry). Used for the per-area rate and the final
        dollar estimate -- land value is priced per unit of land, not per
        unit of building.
    land_use_column : str, optional
        Parcel land-use class (default ``'land_use_class'``).
    residential_classes : list of str, optional
        Classes eligible on residential grounds alone (default: the standard
        residential subtypes, including ``'Condominium'``).
    peer_group_column : str, optional
        Cohort column for the footprint-area-share eligibility test (default
        ``'tax_class_label'``).
    footprint_ratio_threshold : float, optional
        A parcel is eligible on footprint-share grounds when its
        *footprint_area_column* exceeds this fraction of its peer group's
        median (default 0.25).
    street_column, city_column : str, optional
        Evidence columns for the default local grouping tier (defaults
        ``'address_street'``, ``'city'``).
    group_tiers : list of list of str, optional
        Ordered local-to-broad grouping tiers, tried before
        *fallback_group_column* alone (default two tiers: ``[street_column,
        city_column]``, then ``[city_column, fallback_group_column]`` --
        the latter catches a street-tier miss without diluting the rate
        across the whole county the way the final, unconditional fallback
        does).
    fallback_group_column : str, optional
        Guaranteed final grouping column (default ``'_is_residential'``, a
        synthetic residential-vs-non-residential split -- see above for why
        not a finer category).
    statistic : {'mean', 'median', 'min', 'max'}, optional
        Cohort statistic for the per-area rate (default ``'median'``).

        **Not the mean**, and the difference is not academic. A per-area
        rate is a ratio whose denominator can be near zero, so its
        distribution has a long right tail that no amount of donor
        cleaning removes: across the ten surveyed North Carolina counties
        the mean donor rate is **1,017x the median** ($273,028,985/ha
        against $268,485/ha). Using the mean inflated the region's imputed
        land value to **$64.96bn**, with a single 82 ha parcel imputed at
        $2.95bn; the median puts the same total at **$548m** and the worst
        row at $26m. Because an over-imputed land value is subtracted from
        the parcel's improvement value, that inflation also erased the
        structure value of 755 parcels ($94.0m); the median leaves 402
        ($33.7m). Prefer a rank statistic for any ratio a cohort is
        pooled over.
    total_value_column : str, optional
        Column holding the parcel's whole assessed value (default
        ``total_value_market``). Drives both the direct land recovery and the
        conservation cap described above; absent or non-positive, neither
        applies and the step behaves as it did before.
    other_value_column : str, optional
        Column holding the part of the total that is neither land nor
        building (default other_value_market, MassGIS's OTHER_VAL). Subtracted
        from the total before the rest is read as land; absent, nothing
        is subtracted.
    min_donor_area_ha : float, optional
        Smallest lot area, in hectares, that may teach a per-area rate
        (default 0.004 ha, about 40 m2 -- smaller than a parking space,
        so not a lot anyone assessed). Guards the rate against parcels
        whose recorded area is a rounding artifact. With *statistic* left
        at its default this is belt-and-braces (the median is already
        robust to them, and the guard changes the region total by 0.01%);
        it earns its place for a small cohort, where a handful of
        degenerate donors can move the median itself.
    min_group_size : int, optional
        Minimum donor count for a group's rate to be used (default 5).
    output_land_value, output_improvement_value : str, optional
        Final, coalesced output column names (defaults ``'land_value_market_imputed'``,
        ``'improvement_value_market_imputed'``) -- real value passed through, imputed
        estimate only where the real value was missing and eligible. A
        recorded 0 improvement passes through as 0 only where land is
        valued and the total, if given, exceeds land and other value by
        at most $100. Otherwise the 0 states nothing and stays missing:
        beside a 0 or missing land value the source reported no split,
        and under a larger total the roll's own figures contradict it.
    improvement_from_total : bool, optional
        Under a total larger than land and other value, take the
        remainder as the improvement value (label `imputed from total
        minus land`) instead of leaving it missing (default False).
        Off by default because the remainder is usually not a
        structure value: on primary buildings in NC and TX, compared
        per m2 with their county's median structure value,
        Measured 2026-10-31 on US: 29,645 of 47,255 remainders under 20%.
        Set it in a county's patch recipe once that county's remainder
        is shown to be the structure.
    stated_zero_column : str, optional
        Boolean column marking lots whose 0 improvement is where the
        roll's accounts put it, all of their stated improvement on
        their other lots (`divide_account_values`' *on_other_lots*). On
        such a lot a 0 stays a stated 0 whatever the total test says,
        provided land is valued (default none: the total test alone).
    estimator : {'rate', 'land_share', 'hybrid'}, optional
        How a land value is estimated (default ``'rate'``, everything
        described above). ``'hybrid'`` keeps the rate and switches a
        row to the land share where the rate is known to fail: its
        class is in *share_classes*, its floor-area ratio is at least
        *share_min_floor_area_ratio*, it has no rate estimate, or the
        rate estimate reaches *share_when_rate_reaches* of its recorded
        value.

        ``'land_share'`` learns the donors' share of value that is land,
        ``land / (land + improvement)``, and multiplies the candidate's
        improvement value by it, which on a candidate already holds the
        land (a recorded total equal to it is the same figure, and a
        larger one takes the recorded-total route above instead). Its
        provenance labels name the method and the peers
        (`imputed from value share (peers by city and use)`, against
        `imputed from area rate (...)` for the rate),
        because the rate and the share end in the same two fallback
        tiers and a peer group alone could not say which estimator
        priced the row. A class taken off the share (*share_classes*)
        gets the rate (`imputed from area rate (other-class peers by
        city and use)`).
        A share lies below 1, so the estimate never
        exceeds the recorded value and never erases a structure value,
        and each record prices only its own value, so the shared-lot
        split and the total cap do not apply. Its default tiers are
        class-aware: ``[street, city, land_use]``, ``[city, land_use]``,
        ``[land_use]``, then ``[city, _size_band, _coverage_band]``,
        ``[city, _size_band]``, ``[city, _is_residential]`` and finally
        ``[_is_residential]``.

        Why not the rate: a per-area rate ignores how much building
        stands on the lot, and a residential rate learned mostly from
        low-density lots undershoots dense ones.
        Measured 2026-09-17 on US-MA: on 494,307 recorded Single- and
        Multi-Family parcels around Boston, the rate estimate's median
        bias ran from +6% at a floor-area ratio below 0.5 to -55% at
        1.5-2 and -88% above 3, which is where condominium parcels sit;
        a land share matched on city and floor-area ratio had no median
        bias at any density. On large
        condominium lots the rate fails the other way and exceeds the
        whole recorded value (722 NC and 138 TX parcels had their
        structure value set to 0). The share must be class-aware: TX
        condominium records carry almost no land (median share 0.007),
        so an all-class share would erase their structures.
    rate_exponent : float or ``'fitted'``, optional
        How land value scales with lot area: the rate estimates
        ``k * area ** rate_exponent`` (default 1.0, strict
        proportionality, which is what the step has always assumed).
        ``'fitted'`` measures it per city from that city's own donors,
        on lot-size band medians so one mispriced parcel cannot set the
        slope, clipped to [0, 1], falling back to the whole chunk and
        then to 1.0. Measured inside the estimator's own cohorts over
        1.92 million donors in six states, the fitted value is 0.18 to
        0.47 and never approaches 1, and on a holdout it beat the
        proportional rate in all five states tested. It did **not**
        beat the land share everywhere (the share still won in NC, FL
        and WI), so it is a better candidate rather than a replacement.
    floor_area_columns : list of str, optional
        Parcel floor-area columns in square feet, first non-missing
        wins (``'land_share'`` and ``'hybrid'``). Divided by lot area
        they give the floor-area ratio that
        *share_min_floor_area_ratio* reads.
    size_bands : int, optional
        Quantile bands of lot area, cut inside each city (default 5).
        The land share groups lots by city and lot-size band; banding by
        size was chosen on the 2026-09-22 holdout, the count 5 was not
        measured. With one band (the city alone), largest unit of the 13
        in plans/rule-thresholds-inventory.md:

        Measured 2026-11-24 on US-WI-VI: one band, 6 imputed values change.
    coverage_bins : list of float, optional
        Bin edges for built coverage, footprint area over lot area
        (default ``[0.02, 0.05, 0.1, 0.2, 0.4]``).
    share_group_tiers : list of list of str, optional
        Tiers for the land share, tried before *fallback_group_column*
        (default: the class-aware list under *estimator*). *group_tiers*
        stays the rate's.
    share_classes : list of str, optional
        Land-use classes taken off the share and off the donor pool
        entirely (default ``['Condominium']``). Such a class gets the
        neighbouring land *rate* over its lot, divided among the
        records on that lot by :func:`_share_of_lot`, and it never
        learns from its own class: a condominium's recorded land rate
        runs from 0.001 to 5.7 times its neighbours' and sorts by
        county inside one statewide source, so it records a convention
        rather than a price.
    share_min_floor_area_ratio : float, optional
        ``'hybrid'`` only: floor-area ratio from which the share is used
        (default 1.0). Needs *floor_area_columns*.
    share_when_rate_reaches : float, optional
        ``'hybrid'`` only: fraction of the recorded value at which a rate
        estimate is replaced by the share (default 1.0, the point at
        which the rate would take the record's whole value and leave no
        structure). It was 0.9 until 2026-09-21; on a 20% holdout the
        band between 0.9 and 1.0 was 220 better against 290 worse rows
        in coastal TX, where no unit prefers the share, and it carried
        the one regression the earlier build shipped (TX Townhome, 37
        better against 39 worse, now 31 against 27).
    choose_estimator_by_admin_unit : bool, optional
        ``'hybrid'`` only: decide per admin unit which estimator leads,
        from each unit's own donors (default False). See the note below.
    choice_admin_level : int, optional
        Level of the unit that choice is made for (default 3); at or
        above the level this call processes, the whole chunk is one unit.
    choice_min_donors : int, optional
        Donors a unit needs before it may choose the share (default
        100); below that it keeps the rate.
    open_only : bool, optional
        Learn only from rows a public bundle may carry, and estimate
        only such rows (default False). A row is open when the
        delivery's redaction rules withhold none of the columns this
        step reads on it (its values, area, class, street and city,
        and its outline). Every estimate then carries the open marker
        (`imputed from value share (peers by city and class, open
        values only)`), which the
        delivery's rule 5 exempts, so it ships where the unit's
        restricted values are withheld. A candidate that is not open,
        or whose open peer groups are too small, stays missing; a row
        that is not open still gets its passthrough values and its
        recorded-total land, which read nothing beyond the row.

        Not the default: where a county's roll is restricted, its
        rows are the only donors, and where it is open, nothing
        changes. On a 20% holdout of recorded residential land values,
        the share of held-out rows estimated, all donors then open:

        Measured 2026-10-24 on US-VA-FA: 210 rows open; estimated 100% then 0%.
        Measured 2026-10-24 on US-NC-EDG: 18 rows open; estimated 100% then 0%.
        Measured 2026-10-24 on US-MA-BOS: all rows open; estimates identical.

    Notes
    -----
    **Which estimator leads is a property of the assessor, not of the
    row.**
    Measured 2026-09-21 on US: on a 20% holdout (median relative error),
    the per-area rate is far better in coastal TX (0.061 against the
    share's 0.166, appraisal districts there price land by area) and
    clearly worse around Boston (0.156 against 0.109). No per-row rule
    recovers that: applied to every row the share is 1.67 better per
    worse row in MA, 1.25 in NC and 0.52 in TX. So with
    *choose_estimator_by_admin_unit* the step scores both estimators on
    each unit's own recorded land values, splitting the donors in two
    halves and predicting each half from the other so that no donor is
    scored against a peer group it belongs to, and the share leads the
    unit only where it wins there. A unit that keeps the rate still
    applies the *share_classes*, *share_min_floor_area_ratio* and
    *share_when_rate_reaches* rules row by row, which is what stops a
    rate unit erasing a structure value. Scored on the half that did not
    choose: MA 0.155 to 0.109, NC 0.150 to 0.119, TX 0.059 to 0.058,
    pooled 0.123 to 0.100, with no erased structure values.

    A per-unit choice, rather than one global rule, is also the pattern
    :func:`~openplaces.io.curator.estimators.stories.decide_stories` (its
    roll gap fill) already uses. It is a two-way comparison of medians
    between two
    deterministic estimators, with no trained model, no record linking
    and no neighbor geometry.
    """
    curated = state.curated
    required = {
        land_value_column,
        improvement_value_column,
        footprint_area_column,
        parcel_area_column,
        land_use_column,
        peer_group_column,
    }
    missing = required - set(curated.columns)
    if missing:
        if state.verbose:
            print(f'  impute_land_value: {sorted(missing)} missing; skipping.')
        return state

    if statistic not in _RATE_STATISTICS:
        raise ValueError(
            f'Unknown statistic {statistic!r}; expected one of {_RATE_STATISTICS}.'
        )
    if estimator not in _ESTIMATORS:
        raise ValueError(
            f'Unknown estimator {estimator!r}; expected one of {_ESTIMATORS}.'
        )
    use_rate = estimator in ('rate', 'hybrid')
    use_share = estimator in ('land_share', 'hybrid')
    if residential_classes is None:
        residential_classes = _DEFAULT_RESIDENTIAL_CLASSES
    if share_classes is None:
        share_classes = ['Condominium']
    if group_tiers is None:
        group_tiers = [
            [street_column, city_column],
            [city_column, fallback_group_column],
        ]
    if share_group_tiers is None:
        # `_size_band` and `_coverage_band` replaced `_density_bin`
        # here on 2026-09-22. The floor-area ratio the density bin needs
        # is simply absent from two of the five states measured (Florida
        # and Wisconsin record no floor area at all), and where it does
        # exist, city + size + coverage predicted a held-out land share
        # at least as well everywhere but Massachusetts, where it lost by
        # 0.131 against 0.123. Size alone, which costs nothing the rate
        # did not already need, carries most of the gain.
        share_group_tiers = [
            [street_column, city_column, land_use_column],
            [city_column, land_use_column],
            [land_use_column],
            [city_column, '_size_band', '_coverage_band'],
            [city_column, '_size_band'],
            [city_column, fallback_group_column],
        ]

    settings = dict(
        land_value_column=land_value_column,
        improvement_value_column=improvement_value_column,
        total_value_column=total_value_column,
        other_value_column=other_value_column,
        footprint_area_column=footprint_area_column,
        parcel_area_column=parcel_area_column,
        land_use_column=land_use_column,
        residential_classes=residential_classes,
        peer_group_column=peer_group_column,
        footprint_ratio_threshold=footprint_ratio_threshold,
        city_column=city_column,
        group_tiers=group_tiers,
        fallback_group_column=fallback_group_column,
        statistic=statistic,
        min_donor_area_ha=min_donor_area_ha,
        min_group_size=min_group_size,
        output_land_value=output_land_value,
        output_improvement_value=output_improvement_value,
        improvement_from_total=improvement_from_total,
        stated_zero_column=stated_zero_column,
        rate_exponent=rate_exponent,
        floor_area_columns=floor_area_columns,
        share_group_tiers=share_group_tiers,
        size_bands=size_bands,
        coverage_bins=coverage_bins,
        share_classes=share_classes,
        share_min_floor_area_ratio=share_min_floor_area_ratio,
        share_when_rate_reaches=share_when_rate_reaches,
        choose_estimator_by_admin_unit=choose_estimator_by_admin_unit,
        choice_admin_level=choice_admin_level,
        choice_min_donors=choice_min_donors,
        use_rate=use_rate,
        use_share=use_share,
    )
    if open_only:
        # Every column the estimators read on a row, synthetic bands
        # aside: an estimate is open only if none of them is withheld.
        columns = [
            land_value_column,
            improvement_value_column,
            total_value_column,
            other_value_column,
            footprint_area_column,
            parcel_area_column,
            land_use_column,
            peer_group_column,
            street_column,
            city_column,
            *(floor_area_columns or []),
            *(c for tier in [*group_tiers, *share_group_tiers] for c in tier),
        ]
        has_estimate = _impute_open_only(
            state, curated, [c for c in columns if not c.startswith('_')], settings
        )
    else:
        has_estimate = _impute_frame(
            state, curated, estimate=True, open_estimate=False, **settings
        )

    state.curated = curated
    if state.verbose:
        n = int(has_estimate.sum())
        print(
            f'  impute_land_value: {output_land_value} estimated for '
            f'{n:,} rows' + (' from open donors only.' if open_only else '.')
        )
    return state
