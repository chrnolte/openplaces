"""Tests for `impute_land_value` (land_value.py)."""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Polygon

from openplaces.core.schema import AdminId
from openplaces.io.curator import CurateState
from openplaces.io.curator.land_value import impute_land_value
from openplaces.io.curator.provenance import is_imputed

#: The label of an estimate from the last-resort peer group.
RESIDENTIAL_RATE = 'imputed from area rate (peers by use)'
TOTAL_MINUS_IMPROVEMENT = 'imputed from total minus improvement'


def _state(df: pd.DataFrame) -> CurateState:
    return CurateState(
        recipe={},
        entity_recipe={},
        admin_id=AdminId('US'),
        verbose=False,
        timer=None,
        curated=df,
    )


def _row(**overrides) -> dict:
    row = {
        'land_value_market': None,
        'improvement_value_market': None,
        'footprint_area_m2_in_parcel': None,
        'area_ha': None,
        'land_use_class': None,
        'tax_class_label': None,
        'address_street': None,
        'city': None,
    }
    row.update(overrides)
    return row


def _frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_imputes_land_value_for_residential_candidate():
    # Three donors with a known, constant $/m2-of-lot rate (200), residential
    # like the candidate (no street/city on either side, so this exercises
    # the fallback tier -- grouped by residential-ness, not tax_class_label).
    donors = [
        _row(
            land_use_class='Single-Family',
            land_value_market=v,
            area_ha=100,
        )
        for v in (10_000, 20_000, 30_000)
    ]
    candidate = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=50_000,
        area_ha=100,
    )
    df = _frame([*donors, candidate])
    out = impute_land_value(_state(df), min_group_size=3).curated

    assert out['land_value_market_imputed'].iloc[-1] == 200 * 100
    assert out['improvement_value_market_imputed'].iloc[-1] == 50_000 - 200 * 100


def test_rate_and_estimate_use_parcel_area_not_footprint_area():
    # Two donors with IDENTICAL land_value_market/m2 (same true rate, 200/m2 of lot)
    # but WILDLY DIFFERENT footprint_area_m2_in_parcel -- if the rate were ever
    # computed against footprint area instead of lot area, these two donors
    # would disagree and/or the final estimate would be wrong. A candidate
    # with its own small footprint on a much larger lot must get an estimate
    # based on its *lot* area (m2), not its footprint.
    donors = [
        _row(
            land_use_class='Single-Family',
            land_value_market=20_000,
            area_ha=100,
            footprint_area_m2_in_parcel=10,  # tiny building on this lot
        ),
        _row(
            land_use_class='Single-Family',
            land_value_market=20_000,
            area_ha=100,
            footprint_area_m2_in_parcel=90,  # huge building on the same-size lot
        ),
        _row(
            land_use_class='Single-Family',
            land_value_market=20_000,
            area_ha=100,
            footprint_area_m2_in_parcel=50,
        ),
    ]
    candidate = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=50_000,
        area_ha=500,  # a large lot...
        footprint_area_m2_in_parcel=5,  # ...with a tiny footprint on it
    )
    df = _frame([*donors, candidate])
    out = impute_land_value(_state(df), min_group_size=3).curated

    # Donor rate is 200/m2 of LOT regardless of their footprint sizes; the
    # candidate's estimate must be rate * its own LOT area (500), not its
    # footprint area (5).
    assert out['land_value_market_imputed'].iloc[-1] == 200 * 500


def test_donor_rate_never_reflects_improvement_value():
    # A donor with a distinctive land_value_market but a wildly different
    # improvement_value_market: the learned rate must track land_value_market only.
    donors = [
        _row(
            land_use_class='Single-Family',
            land_value_market=v,
            improvement_value_market=999_999_999,  # deliberately unrelated/huge
            area_ha=100,
        )
        for v in (10_000, 20_000, 30_000)
    ]
    candidate = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=50_000,
        area_ha=100,
    )
    df = _frame([*donors, candidate])
    out = impute_land_value(_state(df), min_group_size=3).curated
    assert out['land_value_market_imputed'].iloc[-1] == 200 * 100


def test_real_land_value_passes_through_unchanged():
    # A row with a real, already-present land_value_market:
    # land_value_market_imputed and improvement_value_market_imputed
    # must passthrough the real values unchanged
    # (not stay missing, and not have anything subtracted) -- these are the
    # parcel's final, best-available values, not sparse imputation-only
    # columns.
    df = _frame(
        [
            _row(
                land_use_class='Single-Family',
                land_value_market=5_000,
                improvement_value_market=50_000,
                area_ha=100,
            )
        ]
    )
    out = impute_land_value(_state(df), min_group_size=1).curated
    assert out['land_value_market_imputed'].iloc[0] == 5_000
    assert out['improvement_value_market_imputed'].iloc[0] == 50_000


def test_improvement_value_passes_through_when_not_a_candidate():
    # land_value_market is missing but the row is not eligible for imputation
    # (non-residential, not footprint-heavy relative to its peers): no land
    # estimate is made, so land_value_market_imputed stays missing, but
    # improvement_value_market_imputed must still passthrough the real
    # improvement_value_market unchanged -- there's nothing to subtract when no land
    # value was ever derived from it.
    peers = [
        _row(
            tax_class_label='COMMERCIAL',
            land_use_class='Commercial',
            land_value_market=v,
            improvement_value_market=100_000 - v,
            area_ha=100,
            footprint_area_m2_in_parcel=100,
        )
        for v in (10_000, 20_000, 30_000)
    ]
    not_a_candidate = _row(
        tax_class_label='COMMERCIAL',
        land_use_class='Commercial',
        land_value_market=0,
        improvement_value_market=500_000,
        area_ha=25,
        # Exactly 25% of the group median (100, computed including this row)
        # -- the ">" comparison isn't satisfied, so not footprint-heavy.
        footprint_area_m2_in_parcel=25,
    )
    df = _frame([*peers, not_a_candidate])
    out = impute_land_value(_state(df), min_group_size=3).curated
    assert pd.isna(out['land_value_market_imputed'].iloc[-1])
    assert out['improvement_value_market_imputed'].iloc[-1] == 500_000


def test_recorded_zero_improvement_passes_through_as_zero():
    # A roll that values a lot's structures at 0 states a value; it
    # reaches a building as structure_value, and a missing cell there
    # is what delivery imputation fills. The 0 keeps the roll's token.
    # A missing improvement value stays missing.
    donors = [
        _row(land_use_class='Single-Family', land_value_market=v, area_ha=100)
        for v in (10_000, 20_000, 30_000)
    ]
    zero = _row(
        land_use_class='Single-Family',
        land_value_market=15_000,
        improvement_value_market=0,
        area_ha=100,
    )
    # A total within rounding of land plus other value agrees with the 0.
    zero_total_agrees = _row(
        land_use_class='Single-Family',
        land_value_market=15_000,
        improvement_value_market=0,
        total_value_market=15_050,
        area_ha=100,
    )
    zero_other_value = _row(
        land_use_class='Single-Family',
        land_value_market=15_000,
        improvement_value_market=0,
        total_value_market=17_000,
        other_value_market=2_000,
        area_ha=100,
    )
    unknown = _row(
        land_use_class='Single-Family', land_value_market=15_000, area_ha=100
    )
    df = _frame([*donors, zero, zero_total_agrees, zero_other_value, unknown])
    df['improvement_value_market_source'] = 'roll'
    out = impute_land_value(_state(df), min_group_size=3).curated

    for i in (3, 4, 5):
        assert out['improvement_value_market_imputed'].iloc[i] == 0
        assert out['improvement_value_market_imputed_source'].iloc[i] == 'roll'
    assert pd.isna(out['improvement_value_market_imputed'].iloc[6])
    assert pd.isna(out['improvement_value_market_imputed_source'].iloc[6])


def test_zero_improvement_without_land_is_no_split_reported():
    # A source that reports only a total, or nothing, writes 0 into land
    # and improvement alike. That 0 states nothing about the structure,
    # so it stays missing for delivery imputation to fill, and the
    # parcel keeps its total.
    total_only = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=0,
        total_value_market=180_000,
        area_ha=100,
    )
    blank = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=0,
        area_ha=100,
    )
    df = _frame([total_only, blank])
    df['improvement_value_market_source'] = 'roll'
    out = impute_land_value(_state(df), min_group_size=1).curated

    assert out['improvement_value_market_imputed'].isna().all()
    if 'improvement_value_market_imputed_source' in out:
        assert out['improvement_value_market_imputed_source'].isna().all()
    assert out['land_value_market_imputed'].isna().all()
    assert out['total_value_market'].iloc[0] == 180_000


def test_zero_improvement_under_a_larger_total_is_the_remainder():
    # The roll's own total contradicts the 0. Where a county's recipe
    # says the remainder is the structure, total - land - other value
    # replaces the 0, marked imputed with its own token. A total
    # repeated across a lot's records is the lot's, not the record's,
    # and derives nothing.
    remainder = _row(
        land_use_class='Single-Family',
        land_value_market=20_000,
        improvement_value_market=0,
        total_value_market=95_000,
        other_value_market=5_000,
        area_ha=100,
    )
    repeated = [
        _row(
            land_use_class='Condominium',
            land_value_market=20_000,
            improvement_value_market=0,
            total_value_market=900_000,
            area_ha=1,
        )
        for _ in range(2)
    ]
    df = _geo_frame([remainder, *repeated], [_box(0), _box(10), _box(10)])
    df['improvement_value_market_source'] = 'roll'
    # By default the contradicted 0 states nothing and stays missing.
    default = impute_land_value(_state(df.copy()), min_group_size=1).curated
    assert default['improvement_value_market_imputed'].isna().all()

    out = impute_land_value(
        _state(df), min_group_size=1, improvement_from_total=True
    ).curated
    assert out['improvement_value_market_imputed'].iloc[0] == 70_000
    source = out['improvement_value_market_imputed_source'].iloc[0]
    assert source == 'imputed from total minus land'
    assert is_imputed(pd.Series([source])).iloc[0]
    assert out['improvement_value_market_imputed'].iloc[1:].isna().all()


def test_footprint_ratio_detection_fires_above_threshold():
    # Three non-residential peers (footprint area 100, also donors) plus a
    # candidate whose FOOTPRINT area (1000) is far more than 25% of the
    # group's median (100) -> eligible on footprint-share grounds despite
    # not being residential. The candidate's LOT area (m2) is set to a
    # different value (2000) than its footprint area (1000), to confirm the
    # eligibility test and the value estimate correctly use their own,
    # separate area columns. Fallback tier groups by residential-ness: all
    # rows here are non-residential (Commercial), so they share one group.
    peers = [
        _row(
            tax_class_label='COMMERCIAL',
            land_use_class='Commercial',
            land_value_market=v,
            improvement_value_market=100_000 - v,
            area_ha=100,
            footprint_area_m2_in_parcel=100,
        )
        for v in (10_000, 20_000, 30_000)
    ]
    candidate = _row(
        tax_class_label='COMMERCIAL',
        land_use_class='Commercial',
        land_value_market=0,
        improvement_value_market=500_000,
        area_ha=2000,
        footprint_area_m2_in_parcel=1000,
    )
    df = _frame([*peers, candidate])
    out = impute_land_value(_state(df), min_group_size=3).curated
    # rate (200/m2 of lot) * the candidate's own LOT area (2000), not its
    # footprint area (1000).
    assert out['land_value_market_imputed'].iloc[-1] == 200 * 2000


def test_footprint_ratio_detection_does_not_fire_at_threshold():
    # Candidate's own FOOTPRINT area (25) is exactly 25% of the group median
    # (100, computed including the candidate itself) -> the ">" comparison
    # is not satisfied, and land_use_class is non-residential, so it's not a
    # candidate at all.
    peers = [
        _row(
            tax_class_label='COMMERCIAL',
            land_use_class='Commercial',
            land_value_market=v,
            improvement_value_market=100_000 - v,
            area_ha=100,
            footprint_area_m2_in_parcel=100,
        )
        for v in (10_000, 20_000, 30_000)
    ]
    candidate = _row(
        tax_class_label='COMMERCIAL',
        land_use_class='Commercial',
        land_value_market=0,
        improvement_value_market=500_000,
        area_ha=25,
        footprint_area_m2_in_parcel=25,
    )
    df = _frame([*peers, candidate])
    out = impute_land_value(_state(df), min_group_size=3).curated
    assert pd.isna(out['land_value_market_imputed'].iloc[-1])


def test_tier1_street_city_wins_over_broader_fallback():
    # Fallback-tier donors (different street, non-residential so they'd never
    # match the residential fallback bucket either) carry a $/m2-of-lot rate
    # of 1000; same-street/city donors carry a distinct rate of 500. The
    # candidate shares the street/city cohort, so it must pick up the local
    # rate (500), not the broader fallback rate (1000) -- proving tier order,
    # not just that *some* estimate was produced. address_street here is
    # already the parsed, canonical street name (as
    # reconcile_addresses_df would write it) -- no house number, no unit
    # suffix to worry about at this layer.
    fallback_donors = [
        _row(
            land_use_class='Single-Family',
            land_value_market=100_000,
            area_ha=100,
            address_street='OTHER AVE',
            city='TOWNA',
        )
        for _ in range(5)
    ]
    street_donors = [
        _row(
            land_use_class='Single-Family',
            land_value_market=50_000,
            area_ha=100,
            address_street='MAIN ST',
            city='TOWNA',
        )
        for _ in range(2)
    ]
    candidate = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=200_000,
        area_ha=100,
        address_street='MAIN ST',
        city='TOWNA',
    )
    df = _frame([*fallback_donors, *street_donors, candidate])
    out = impute_land_value(_state(df), min_group_size=2).curated

    assert out['land_value_market_imputed'].iloc[-1] == 500 * 100
    assert (
        out['land_value_market_imputed_source'].iloc[-1]
        == 'imputed from area rate (peers by street and city)'
    )


def test_city_tier_wins_over_county_wide_fallback():
    # Regression test for a real Middlesex County, MA case: the candidate's
    # own street has no donors at all (e.g. an address-parsing gap left it
    # unmatched to any real same-street neighbor), so tier 1 must fail. The
    # candidate's city (TOWNA) has a distinct, lower $/area-of-lot rate (500)
    # than a different city (TOWNB, rate 5000) -- if the final,
    # unconditional _is_residential-only tier fired instead of the
    # intermediate city tier, the estimate would reflect a blend of both
    # cities (a ~5.5x-too-high rate here), not the pure TOWNA rate.
    city_donors = [
        _row(
            land_use_class='Single-Family',
            land_value_market=50_000,
            area_ha=100,
            address_street=f'OTHER ST {i}',
            city='TOWNA',
        )
        for i in range(5)
    ]
    other_city_donors = [
        _row(
            land_use_class='Single-Family',
            land_value_market=500_000,
            area_ha=100,
            address_street=f'FAR ST {i}',
            city='TOWNB',
        )
        for i in range(5)
    ]
    candidate = _row(
        land_use_class='Condominium',
        land_value_market=0,
        improvement_value_market=200_000,
        area_ha=100,
        address_street='MAIN ST',
        city='TOWNA',
    )
    df = _frame([*city_donors, *other_city_donors, candidate])
    out = impute_land_value(_state(df), min_group_size=5).curated

    assert out['land_value_market_imputed'].iloc[-1] == 50_000
    assert (
        out['land_value_market_imputed_source'].iloc[-1]
        == 'imputed from area rate (peers by city and use)'
    )


def test_tier1_gracefully_skipped_when_city_missing():
    # The candidate's own city is NaN, so its street/city key can never match
    # any donor group (by construction, regardless of what donor groups
    # exist) -- it must fall straight through to the residential fallback
    # without raising.
    fallback_donors = [
        _row(
            land_use_class='Single-Family',
            land_value_market=100_000,
            area_ha=100,
        )
        for _ in range(3)
    ]
    candidate = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=200_000,
        area_ha=100,
        address_street='MAIN ST',
        city=None,
    )
    df = _frame([*fallback_donors, candidate])
    out = impute_land_value(_state(df), min_group_size=3).curated

    assert out['land_value_market_imputed'].iloc[-1] == 1_000 * 100
    assert out['land_value_market_imputed_source'].iloc[-1] == RESIDENTIAL_RATE


def test_improvement_value_imputed_missing_where_land_reaches_it():
    # Donor rate (2000/m2 of lot) applied to the candidate's area would
    # exceed its own improvement_value_market -> the remainder is left
    # missing, with no label, never 0 and never negative.
    donors = [
        _row(
            land_use_class='Single-Family',
            land_value_market=v,
            area_ha=100,
        )
        for v in (190_000, 200_000, 210_000)
    ]
    candidate = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=50_000,
        area_ha=100,
    )
    df = _frame([*donors, candidate])
    out = impute_land_value(_state(df), min_group_size=3).curated

    assert out['land_value_market_imputed'].iloc[-1] == 200_000
    assert pd.isna(out['improvement_value_market_imputed'].iloc[-1])
    # No label is written (the sidecar may not exist at all).
    side = out.get('improvement_value_market_imputed_source')
    assert side is None or pd.isna(side.iloc[-1])


def test_improvement_value_imputed_positive_remainder_unchanged():
    donors = [
        _row(land_use_class='Single-Family', land_value_market=v, area_ha=100)
        for v in (190_000, 200_000, 210_000)
    ]
    candidate = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=250_000,
        area_ha=100,
    )
    out = impute_land_value(
        _state(_frame([*donors, candidate])), min_group_size=3
    ).curated
    assert out['improvement_value_market_imputed'].iloc[-1] == 50_000
    assert is_imputed(out['improvement_value_market_imputed_source']).iloc[-1]


def test_group_below_min_group_size_left_unimputed():
    donor = _row(land_use_class='Single-Family', land_value_market=100_000, area_ha=100)
    candidate = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=200_000,
        area_ha=100,
    )
    df = _frame([donor, candidate])
    out = impute_land_value(_state(df), min_group_size=2).curated
    assert pd.isna(out['land_value_market_imputed'].iloc[-1])


def test_condominium_imputed_like_other_residential_classes():
    # Donors are Single-Family, not Condominium -- the whole point of the
    # residential-wide fallback bucket is that a condo candidate can learn
    # from its (far more numerous, non-condo) residential neighbors instead
    # of being isolated with a thin, systematically-low condo-only sample.
    donors = [
        _row(
            land_use_class='Single-Family',
            land_value_market=v,
            area_ha=100,
        )
        for v in (10_000, 20_000, 30_000)
    ]
    candidate = _row(
        land_use_class='Condominium',
        land_value_market=0,
        improvement_value_market=50_000,
        area_ha=100,
    )
    df = _frame([*donors, candidate])
    # Default residential_classes (not overridden) must already include
    # 'Condominium'.
    out = impute_land_value(_state(df), min_group_size=3).curated
    assert out['land_value_market_imputed'].iloc[-1] == 200 * 100


def test_provenance_distinguishes_imputed_rows_from_passthrough_rows():
    donors = [
        _row(
            land_use_class='Single-Family',
            land_value_market=v,
            area_ha=100,
        )
        for v in (10_000, 20_000, 30_000)
    ]
    untouched = _row(
        land_use_class='Single-Family',
        land_value_market=15_000,
        improvement_value_market=50_000,
        area_ha=100,
    )
    candidate = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=50_000,
        area_ha=100,
    )
    df = _frame([*donors, untouched, candidate])
    out = impute_land_value(_state(df), min_group_size=3).curated

    sources = out['land_value_market_imputed_source']
    assert sources.iloc[-1] == RESIDENTIAL_RATE

    # The 'untouched' row's real land_value_market passes through into the final
    # column, and now says so: a passthrough carries the incoming column's
    # own provenance rather than nothing, so every row of the column can be
    # told apart as observed or estimated. Leaving it null was the gap --
    # a reader could not distinguish "real value" from "not decided".
    assert out['land_value_market_imputed'].iloc[-2] == 15_000
    assert sources.iloc[-2] == 'land_value_market'
    assert not is_imputed(sources).iloc[-2]
    assert is_imputed(sources).iloc[-1]


def test_derived_improvement_value_is_marked_imputed():
    donors = [
        _row(land_use_class='Single-Family', land_value_market=v, area_ha=100)
        for v in (10_000, 20_000, 30_000)
    ]
    untouched = _row(
        land_use_class='Single-Family',
        land_value_market=15_000,
        improvement_value_market=50_000,
        area_ha=100,
    )
    candidate = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=50_000,
        area_ha=100,
    )
    df = _frame([*donors, untouched, candidate])
    out = impute_land_value(_state(df), min_group_size=3).curated

    # improvement_value_market_imputed is improvement_value_market
    # minus the imputed land value on a candidate row -- derived from
    # a derived number -- and is what reaches a footprint as
    # structure_value.
    sources = out['improvement_value_market_imputed_source']
    assert sources.iloc[-1] == RESIDENTIAL_RATE
    assert is_imputed(sources).iloc[-1]
    assert sources.iloc[-2] == 'improvement_value_market'
    assert not is_imputed(sources).iloc[-2]


def test_missing_required_column_is_a_no_op():
    df = _frame(
        [_row(land_value_market=0, improvement_value_market=50_000, area_ha=100)]
    ).drop(columns=['land_use_class'])
    out = impute_land_value(_state(df), min_group_size=1).curated
    assert 'land_value_market_imputed' not in out.columns


def test_missing_parcel_area_column_is_a_no_op():
    df = _frame([_row(land_value_market=0, improvement_value_market=50_000)]).drop(
        columns=['area_ha']
    )
    out = impute_land_value(_state(df), min_group_size=1).curated
    assert 'land_value_market_imputed' not in out.columns


def test_rate_is_a_median_not_a_mean():
    # Four honest donors at 200/ha and one extreme one. The mean rate is
    # 40,160/ha and the median 200/ha, so the two statistics disagree by
    # 200x on the same cohort -- which is the whole reason the default is
    # the median. Measured on real data, the mean donor rate across the
    # ten surveyed NC counties is 1,017x the median.
    donors = [
        _row(land_use_class='Single-Family', land_value_market=20_000, area_ha=100)
        for _ in range(4)
    ]
    outlier = _row(land_use_class='Single-Family', land_value_market=200_000, area_ha=1)
    candidate = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=5_000_000,
        area_ha=100,
    )
    df = _frame([*donors, outlier, candidate])
    out = impute_land_value(_state(df), min_group_size=3).curated

    assert out['land_value_market_imputed'].iloc[-1] == 200 * 100  # median
    assert out['land_value_market_imputed'].iloc[-1] != 40_160 * 100  # mean


def test_mean_is_still_available_when_a_recipe_asks_for_it():
    donors = [
        _row(land_use_class='Single-Family', land_value_market=20_000, area_ha=100)
        for _ in range(4)
    ]
    outlier = _row(land_use_class='Single-Family', land_value_market=200_000, area_ha=1)
    candidate = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=5_000_000,
        area_ha=100,
    )
    df = _frame([*donors, outlier, candidate])
    out = impute_land_value(_state(df), min_group_size=3, statistic='mean').curated
    assert out['land_value_market_imputed'].iloc[-1] == 40_160 * 100


def test_a_donor_with_a_rounding_artifact_area_cannot_teach_a_rate():
    # A parcel recorded at 0.000001 ha with a real land value implies a
    # rate of 20 billion per hectare. It is not a lot, so it is not a
    # donor -- the guard drops it before it can teach anything.
    donors = [
        _row(land_use_class='Single-Family', land_value_market=20_000, area_ha=100)
        for _ in range(3)
    ]
    degenerate = _row(
        land_use_class='Single-Family', land_value_market=20_000, area_ha=0.000001
    )
    candidate = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=10_000_000,
        area_ha=100,
    )
    df = _frame([*donors, degenerate, candidate])
    out = impute_land_value(_state(df), min_group_size=3, statistic='mean').curated
    # With the degenerate donor excluded the mean is the honest 200/ha.
    assert out['land_value_market_imputed'].iloc[-1] == 200 * 100


def test_a_condominium_is_still_imputed_and_still_subtracted():
    # Shared-lot classes stay covered: the point of the rate fix was to
    # stop over-imputing them, never to drop them. A condo's land value is
    # still learned from non-condo neighbours, still written, and still
    # subtracted from its improvement value -- that subtraction is how a
    # condo's combined assessed figure gets split into land and structure.
    donors = [
        _row(land_use_class='Single-Family', land_value_market=20_000, area_ha=100)
        for _ in range(3)
    ]
    condo = _row(
        land_use_class='Condominium',
        land_value_market=0,
        improvement_value_market=300_000,
        area_ha=1,
    )
    df = _frame([*donors, condo])
    out = impute_land_value(_state(df), min_group_size=3).curated

    assert out['land_value_market_imputed'].iloc[-1] == 200 * 1
    assert out['improvement_value_market_imputed'].iloc[-1] == 300_000 - 200
    assert is_imputed(out['land_value_market_imputed_source']).iloc[-1]


def test_over_imputation_leaves_the_structure_value_missing():
    # The residual the rate fix does NOT remove: where the imputed land
    # value exceeds the whole improvement value, the structure value is
    # left missing, not written as 0 (402 parcels across the ten
    # surveyed counties land here, down from 755 under the mean).
    donors = [
        _row(land_use_class='Single-Family', land_value_market=1_000_000, area_ha=1)
        for _ in range(3)
    ]
    condo = _row(
        land_use_class='Condominium',
        land_value_market=0,
        improvement_value_market=5_000,
        area_ha=1,
    )
    df = _frame([*donors, condo])
    out = impute_land_value(_state(df), min_group_size=3).curated
    assert out['land_value_market_imputed'].iloc[-1] == 1_000_000
    assert pd.isna(out['improvement_value_market_imputed'].iloc[-1])
    side = out.get('improvement_value_market_imputed_source')
    assert side is None or pd.isna(side.iloc[-1])


def _geo_frame(rows: list[dict], geoms) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(rows, geometry=list(geoms), crs='EPSG:4326')


def _box(x: float) -> Polygon:
    return Polygon([(x, 0), (x + 1, 0), (x + 1, 1), (x, 1)])


def test_records_sharing_a_lot_split_its_value_instead_of_repeating_it():
    # Three donors establish 200/ha. Four condo records share ONE lot
    # geometry, each repeating the lot's whole 1 ha area -- the shape that
    # charged every unit for the entire development.
    donors = [
        _row(land_use_class='Single-Family', land_value_market=20_000, area_ha=100)
        for _ in range(3)
    ]
    units = [
        _row(
            land_use_class='Condominium',
            land_value_market=0,
            improvement_value_market=100_000,
            area_ha=1,
        )
        for _ in range(4)
    ]
    geoms = [_box(0), _box(2), _box(4)] + [_box(10)] * 4
    out = impute_land_value(
        _state(_geo_frame([*donors, *units], geoms)), min_group_size=3
    ).curated

    lot = 200 * 1
    shares = out['land_value_market_imputed'].iloc[-4:]
    assert (shares == lot / 4).all()
    # Conservation: the lot never gives out more land value than it holds.
    assert shares.sum() == pytest.approx(lot)


def test_a_lot_is_split_by_improvement_value_not_evenly():
    # A penthouse holds more of the common land than a studio, which is how
    # a condominium declaration assigns percentage interest.
    donors = [
        _row(land_use_class='Single-Family', land_value_market=20_000, area_ha=100)
        for _ in range(3)
    ]
    big = _row(
        land_use_class='Condominium',
        land_value_market=0,
        improvement_value_market=300_000,
        area_ha=1,
    )
    small = _row(
        land_use_class='Condominium',
        land_value_market=0,
        improvement_value_market=100_000,
        area_ha=1,
    )
    geoms = [_box(0), _box(2), _box(4), _box(10), _box(10)]
    out = impute_land_value(
        _state(_geo_frame([*donors, big, small], geoms)), min_group_size=3
    ).curated

    lot = 200 * 1
    assert out['land_value_market_imputed'].iloc[-2] == pytest.approx(lot * 0.75)
    assert out['land_value_market_imputed'].iloc[-1] == pytest.approx(lot * 0.25)


def test_a_total_repeated_on_every_unit_of_a_lot_is_not_the_units_own():
    # Buncombe NC writes the building's total on each condo unit while
    # the improvement value is the unit's. total - improvement would
    # give each unit 9,900,000 of land; the rate gives the lot 200,
    # divided among its records.
    donors = [
        _row(land_use_class='Single-Family', land_value_market=20_000, area_ha=100)
        for _ in range(3)
    ]
    units = [
        _row(
            land_use_class='Condominium',
            land_value_market=0,
            improvement_value_market=100_000,
            total_value_market=10_000_000,
            area_ha=1,
        )
        for _ in range(4)
    ]
    geoms = [_box(0), _box(2), _box(4)] + [_box(10)] * 4
    out = impute_land_value(
        _state(_geo_frame([*donors, *units], geoms)), min_group_size=3
    ).curated

    shares = out['land_value_market_imputed'].iloc[-4:]
    assert shares.sum() == pytest.approx(200)
    assert (
        out['land_value_market_imputed_source'].iloc[-4:] != TOTAL_MINUS_IMPROVEMENT
    ).all()


def test_a_units_own_total_on_a_shared_lot_still_gives_its_land():
    # Distinct totals on one lot are each unit's own figure, so the
    # subtraction stands.
    donors = [
        _row(land_use_class='Single-Family', land_value_market=20_000, area_ha=100)
        for _ in range(3)
    ]
    units = [
        _row(
            land_use_class='Condominium',
            land_value_market=0,
            improvement_value_market=100_000,
            total_value_market=total,
            area_ha=1,
        )
        for total in (130_000, 150_000)
    ]
    geoms = [_box(0), _box(2), _box(4), _box(10), _box(10)]
    out = impute_land_value(
        _state(_geo_frame([*donors, *units], geoms)), min_group_size=3
    ).curated
    assert out['land_value_market_imputed'].iloc[-2:].tolist() == [30_000, 50_000]


def test_identical_area_with_different_geometry_is_never_split():
    # The trap this keys on geometry to avoid: a platted subdivision sells
    # many lots cut to the same size. Splitting their land value between
    # unrelated neighbours would be a worse bug than the one being fixed --
    # measured in Beaufort NC, 635 Single-Family parcels share an area with
    # another while only 18 share a geometry.
    donors = [
        _row(land_use_class='Single-Family', land_value_market=20_000, area_ha=100)
        for _ in range(3)
    ]
    neighbours = [
        _row(
            land_use_class='Single-Family',
            land_value_market=0,
            improvement_value_market=150_000,
            area_ha=1,
        )
        for _ in range(3)
    ]
    # Same area_ha, deliberately DIFFERENT geometries.
    geoms = [_box(0), _box(2), _box(4), _box(20), _box(22), _box(24)]
    out = impute_land_value(
        _state(_geo_frame([*donors, *neighbours], geoms)), min_group_size=3
    ).curated
    assert (out['land_value_market_imputed'].iloc[-3:] == 200 * 1).all()


def test_a_shared_lot_with_no_improvement_values_splits_evenly():
    donors = [
        _row(land_use_class='Single-Family', land_value_market=20_000, area_ha=100)
        for _ in range(3)
    ]
    # improvement_value_market present (candidacy needs it) but equal, so the
    # weighting degenerates to an even split by construction.
    units = [
        _row(
            land_use_class='Condominium',
            land_value_market=0,
            improvement_value_market=50_000,
            area_ha=1,
        )
        for _ in range(2)
    ]
    geoms = [_box(0), _box(2), _box(4), _box(10), _box(10)]
    out = impute_land_value(
        _state(_geo_frame([*donors, *units], geoms)), min_group_size=3
    ).curated
    assert (out['land_value_market_imputed'].iloc[-2:] == 100).all()


def test_a_frame_without_geometry_behaves_exactly_as_before():
    donors = [
        _row(land_use_class='Single-Family', land_value_market=20_000, area_ha=100)
        for _ in range(3)
    ]
    candidate = _row(
        land_use_class='Condominium',
        land_value_market=0,
        improvement_value_market=100_000,
        area_ha=1,
    )
    out = impute_land_value(
        _state(_frame([*donors, candidate])), min_group_size=3
    ).curated
    assert out['land_value_market_imputed'].iloc[-1] == 200 * 1


def test_a_recorded_total_recovers_land_directly_without_a_rate():
    # total > improvement means the source recorded a land component all
    # along: land is exactly total - improvement, and no neighbour's rate
    # should get a vote. Donors here imply 200/ha, which on this 1 ha lot
    # would give 200 -- the test fails if the estimate is used instead.
    donors = [
        _row(land_use_class='Single-Family', land_value_market=20_000, area_ha=100)
        for _ in range(3)
    ]
    recorded = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=180_000,
        total_value_market=250_000,
        area_ha=1,
    )
    out = impute_land_value(
        _state(_frame([*donors, recorded])), min_group_size=3
    ).curated

    assert out['land_value_market_imputed'].iloc[-1] == 70_000
    assert out['land_value_market_imputed_source'].iloc[-1] == TOTAL_MINUS_IMPROVEMENT
    assert is_imputed(out['land_value_market_imputed_source']).iloc[-1]


def test_a_totals_other_value_is_not_read_as_land():
    # MassGIS: total = land + building + other. With land 0 the
    # residual is the other value (yard items), which is not land, so
    # the rate decides: 200/ha on this 1 ha lot.
    donors = [
        _row(land_use_class='Single-Family', land_value_market=20_000, area_ha=100)
        for _ in range(3)
    ]
    condo = _row(
        land_use_class='Condominium',
        land_value_market=0,
        improvement_value_market=2_000_000,
        total_value_market=2_006_000,
        other_value_market=6_000,
        area_ha=1,
    )
    out = impute_land_value(_state(_frame([*donors, condo])), min_group_size=3).curated
    assert out['land_value_market_imputed'].iloc[-1] == 200
    assert out['land_value_market_imputed_source'].iloc[-1] != TOTAL_MINUS_IMPROVEMENT


def test_land_beyond_the_other_value_is_still_recovered():
    donors = [
        _row(land_use_class='Single-Family', land_value_market=20_000, area_ha=100)
        for _ in range(3)
    ]
    recorded = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=180_000,
        total_value_market=250_000,
        other_value_market=10_000,
        area_ha=1,
    )
    out = impute_land_value(
        _state(_frame([*donors, recorded])), min_group_size=3
    ).curated
    assert out['land_value_market_imputed'].iloc[-1] == 60_000


def test_a_recorded_total_does_not_also_reduce_the_improvement_value():
    # The subtraction exists only for a source that folded land INTO the
    # improvement figure. Where total > improvement it plainly did not, so
    # subtracting would charge the parcel for its land twice.
    donors = [
        _row(land_use_class='Single-Family', land_value_market=20_000, area_ha=100)
        for _ in range(3)
    ]
    recorded = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=180_000,
        total_value_market=250_000,
        area_ha=1,
    )
    out = impute_land_value(
        _state(_frame([*donors, recorded])), min_group_size=3
    ).curated
    assert out['improvement_value_market_imputed'].iloc[-1] == 180_000


def test_an_estimate_is_capped_at_the_parcels_own_total_value():
    # total == improvement: the source folded land in, so the rate is the
    # right tool -- but a parcel cannot hold more land value than its whole
    # assessed value. Uncapped the rate would give 1,000,000 here.
    donors = [
        _row(land_use_class='Single-Family', land_value_market=1_000_000, area_ha=1)
        for _ in range(3)
    ]
    candidate = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=90_000,
        total_value_market=90_000,
        area_ha=1,
    )
    out = impute_land_value(
        _state(_frame([*donors, candidate])), min_group_size=3
    ).curated
    assert out['land_value_market_imputed'].iloc[-1] == 90_000
    assert is_imputed(out['land_value_market_imputed_source']).iloc[-1]


def test_no_recorded_total_leaves_the_rate_uncapped():
    donors = [
        _row(land_use_class='Single-Family', land_value_market=1_000_000, area_ha=1)
        for _ in range(3)
    ]
    candidate = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=90_000,
        area_ha=1,
    )
    out = impute_land_value(
        _state(_frame([*donors, candidate])), min_group_size=3
    ).curated
    assert out['land_value_market_imputed'].iloc[-1] == 1_000_000


def test_a_total_below_the_improvement_value_is_left_to_the_rate():
    # An internally inconsistent record (total < improvement) is not
    # evidence of a land component; it falls through to the normal path
    # rather than producing a negative land value.
    donors = [
        _row(land_use_class='Single-Family', land_value_market=20_000, area_ha=100)
        for _ in range(3)
    ]
    odd = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=100_000,
        total_value_market=80_000,
        area_ha=1,
    )
    out = impute_land_value(_state(_frame([*donors, odd])), min_group_size=3).curated
    assert out['land_value_market_imputed'].iloc[-1] >= 0
    assert out['land_value_market_imputed_source'].iloc[-1] != TOTAL_MINUS_IMPROVEMENT


def test_nullable_dtypes_do_not_break_the_lot_split():
    # A source whose values arrive as pandas nullable Float64/Int64 rather
    # than numpy floats propagates pd.NA into the groupby, and numpy then
    # refuses to evaluate the mask ("boolean value of NA is ambiguous").
    # New Hanover NC failed a whole county rebuild on exactly this.
    donors = [
        _row(land_use_class='Single-Family', land_value_market=20_000, area_ha=100)
        for _ in range(3)
    ]
    units = [
        _row(
            land_use_class='Condominium',
            land_value_market=0,
            improvement_value_market=100_000,
            area_ha=1,
        )
        for _ in range(2)
    ]
    orphan = _row(
        land_use_class='Condominium',
        land_value_market=0,
        improvement_value_market=None,
        area_ha=1,
    )
    geoms = [_box(0), _box(2), _box(4), _box(10), _box(10), _box(30)]
    df = _geo_frame([*donors, *units, orphan], geoms)
    for col in ('land_value_market', 'improvement_value_market', 'area_ha'):
        df[col] = df[col].astype('Float64')

    out = impute_land_value(_state(df), min_group_size=3).curated
    assert out['land_value_market_imputed'].iloc[-3:-1].tolist() == [100.0, 100.0]


# estimator='land_share'


def test_land_share_multiplies_the_records_own_value():
    # Donors hold 25%, 30% and 35% of their value as land (median 30%).
    donors = [
        _row(
            land_use_class='Single-Family',
            land_value_market=land,
            improvement_value_market=100_000 - land,
            area_ha=0.05,
        )
        for land in (25_000, 30_000, 35_000)
    ]
    candidate = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=400_000,
        area_ha=0.05,
    )
    df = _frame([*donors, candidate])
    out = impute_land_value(
        _state(df), min_group_size=3, estimator='land_share'
    ).curated

    assert out['land_value_market_imputed'].iloc[-1] == pytest.approx(0.30 * 400_000)
    assert out['improvement_value_market_imputed'].iloc[-1] == pytest.approx(
        0.70 * 400_000
    )


def test_land_share_never_erases_a_structure_value():
    # A large lot whose per-area rate would exceed its whole value.
    donors = [
        _row(
            land_use_class='Single-Family',
            land_value_market=900_000,
            improvement_value_market=100_000,
            area_ha=1,
        )
        for _ in range(3)
    ]
    big_lot_condo = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=500_000,
        area_ha=10,
    )
    df = _frame([*donors, big_lot_condo])
    rate = impute_land_value(_state(df.copy()), min_group_size=3).curated
    share = impute_land_value(
        _state(df.copy()), min_group_size=3, estimator='land_share'
    ).curated

    assert pd.isna(rate['improvement_value_market_imputed'].iloc[-1])
    assert share['improvement_value_market_imputed'].iloc[-1] > 0


def test_a_share_class_learns_from_other_classes_not_its_own():
    # Retired on 2026-09-22 the opposite rule, which this test used to
    # pin: a condominium candidate took the condominium donors' share.
    # Their recorded land is a bookkeeping convention (the ratio of a
    # condominium's land rate to its neighbours' runs 0.001 to 5.7 and
    # sorts by county inside one statewide source), so learning from
    # them reproduced the convention. It now learns from the
    # residential land around it, and condominium donors feed nothing.
    condo_donors = [
        _row(
            land_use_class='Condominium',
            land_value_market=1_000,
            improvement_value_market=199_000,
            city='A',
            area_ha=0.1,
        )
        for _ in range(3)
    ]
    house_donors = [
        _row(
            land_use_class='Single-Family',
            land_value_market=100_000,
            improvement_value_market=100_000,
            city='A',
            area_ha=0.1,
        )
        for _ in range(3)
    ]
    condo = _row(
        land_use_class='Condominium',
        land_value_market=0,
        improvement_value_market=200_000,
        city='A',
        area_ha=0.1,
    )
    df = _frame([*condo_donors, *house_donors, condo])
    out = impute_land_value(
        _state(df), min_group_size=3, estimator='land_share'
    ).curated

    # The houses' land rate over the condominium's own lot (100,000 per
    # ha over 0.1 ha), never the condominium donors' recorded 0.005
    # share, which would have given 1,000.
    assert out['land_value_market_imputed'].iloc[-1] == pytest.approx(100_000)
    token = out['land_value_market_imputed_source'].iloc[-1]
    assert token == 'imputed from area rate (other-class peers by city and use)'


def test_a_lot_keeps_the_whole_estimate_however_many_units_share_it():
    # The maintainer's invariant, 2026-09-22: a building may hold a
    # fraction of the land value, the parcel holds all of it. Four
    # condominium records on one outline must together be worth the
    # neighbourhood rate over that one lot, not four times it.
    lot = Polygon([(0, 0), (0, 100), (100, 100), (100, 0)])
    donors = [
        _row(
            land_use_class='Single-Family',
            land_value_market=50_000,
            improvement_value_market=50_000,
            city='A',
            area_ha=0.5,
        )
        for _ in range(3)
    ]
    units = [
        _row(
            land_use_class='Condominium',
            land_value_market=0,
            improvement_value_market=300_000,
            city='A',
            area_ha=1.0,
        )
        for _ in range(4)
    ]
    df = gpd.GeoDataFrame(
        _frame([*donors, *units]),
        geometry=[None, None, None, lot, lot, lot, lot],
        crs='EPSG:3857',
    )
    out = impute_land_value(_state(df), min_group_size=3, estimator='hybrid').curated
    # Donor rate is 50,000 over 0.5 ha = 100,000 per ha, and the lot is
    # 1 ha, so the four records share 100,000 rather than taking it each.
    on_the_lot = out['land_value_market_imputed'].iloc[3:]
    assert on_the_lot.sum() == pytest.approx(100_000)
    assert on_the_lot.tolist() == pytest.approx([25_000] * 4)
    token = out['land_value_market_imputed_source'].iloc[-1]
    assert token.startswith('imputed from area rate (other-class peers by')


def test_a_share_class_does_not_feed_another_classs_estimate():
    # Condominium rows leave the donor pool entirely, not just their
    # own class's tiers: a Single-Family candidate must be priced by
    # the houses alone even where condominiums outnumber them.
    condo_donors = [
        _row(
            land_use_class='Condominium',
            land_value_market=1_000,
            improvement_value_market=199_000,
            city='A',
            area_ha=0.1,
        )
        for _ in range(9)
    ]
    house_donors = [
        _row(
            land_use_class='Single-Family',
            land_value_market=100_000,
            improvement_value_market=100_000,
            city='A',
            area_ha=0.1,
        )
        for _ in range(3)
    ]
    house = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=200_000,
        city='A',
        area_ha=0.1,
    )
    df = _frame([*condo_donors, *house_donors, house])
    out = impute_land_value(
        _state(df), min_group_size=3, estimator='land_share'
    ).curated
    assert out['land_value_market_imputed'].iloc[-1] == pytest.approx(0.5 * 200_000)


def test_the_size_band_tier_prices_a_candidate_by_its_own_lot_size():
    # A class with too few donors of its own falls through to the size
    # band, which replaced the floor-area-ratio density bin on
    # 2026-09-22: small lots here carry a fifth of their value in land,
    # large ones three fifths, and a city-wide median would split the
    # difference at 0.4.
    # The lot areas differ inside each band: identical values would
    # give `qcut` a repeated edge, and both bands would collapse into
    # one, which is a property of the fixture rather than of the rule.
    small = [
        _row(
            land_use_class='Single-Family',
            land_value_market=20_000,
            improvement_value_market=80_000,
            city='A',
            area_ha=a,
        )
        for a in (0.010, 0.012, 0.014, 0.016)
    ]
    large = [
        _row(
            land_use_class='Single-Family',
            land_value_market=60_000,
            improvement_value_market=40_000,
            city='A',
            area_ha=a,
        )
        for a in (0.9, 1.0, 1.1, 1.2)
    ]
    candidate = _row(
        land_use_class='Townhome',
        land_value_market=0,
        improvement_value_market=100_000,
        city='A',
        area_ha=0.011,
    )
    out = impute_land_value(
        _state(_frame([*small, *large, candidate])),
        min_group_size=3,
        size_bands=2,
        estimator='land_share',
    ).curated
    assert out['land_value_market_imputed'].iloc[-1] == pytest.approx(0.2 * 100_000)
    token = out['land_value_market_imputed_source'].iloc[-1]
    assert token.startswith('imputed from value share (peers by city and lot size')


def test_a_density_bin_is_no_longer_in_the_default_share_tiers():
    # It needs a roll floor area, which Florida and Wisconsin do not
    # record at all, so the tier could never fire there.
    dense = [
        _row(
            land_use_class='Multi-Family',
            land_value_market=20_000,
            improvement_value_market=80_000,
            city='A',
            area_ha=0.01,
            living_area_sqft=2.5 * 100 / 0.09290304,
        )
        for _ in range(3)
    ]
    sparse = [
        _row(
            land_use_class='Single-Family',
            land_value_market=60_000,
            improvement_value_market=40_000,
            city='A',
            area_ha=0.1,
            living_area_sqft=0.2 * 1000 / 0.09290304,
        )
        for _ in range(3)
    ]
    condo = _row(
        land_use_class='Condominium',
        land_value_market=0,
        improvement_value_market=500_000,
        city='A',
        area_ha=0.02,
        living_area_sqft=2.2 * 200 / 0.09290304,
    )
    df = _frame([*dense, *sparse, condo])
    out = impute_land_value(
        _state(df),
        min_group_size=3,
        estimator='land_share',
        floor_area_columns=['living_area_sqft'],
    ).curated

    # The condominium takes the neighbouring land RATE over its own lot:
    # the six donors' rates are 2,000,000 and 600,000 per ha, median
    # 1,300,000, over 0.02 ha. Not the dense donors' 0.2 share the
    # density tier used to supply, which would have given 100,000.
    assert out['land_value_market_imputed'].iloc[-1] == pytest.approx(26_000)
    assert '_density_bin' not in out['land_value_market_imputed_source'].iloc[-1]


def test_land_share_without_floor_area_falls_back_to_residential():
    donors = [
        _row(
            land_use_class='Single-Family',
            land_value_market=40_000,
            improvement_value_market=60_000,
            city='A',
            area_ha=0.1,
        )
        for _ in range(3)
    ]
    condo = _row(
        land_use_class='Condominium',
        land_value_market=0,
        improvement_value_market=300_000,
        city='A',
        area_ha=0.02,
    )
    df = _frame([*donors, condo])
    out = impute_land_value(
        _state(df),
        min_group_size=3,
        estimator='land_share',
        floor_area_columns=['living_area_sqft'],
    ).curated

    # Donor rate 40,000 over 0.1 ha, over the condominium's 0.02 ha lot.
    assert out['land_value_market_imputed'].iloc[-1] == pytest.approx(8_000)
    assert is_imputed(out['land_value_market_imputed_source']).iloc[-1]


def test_share_and_rate_tokens_differ_on_the_tier_they_share():
    # Both estimators end in [city, _is_residential]; the token has to
    # say which one priced the row.
    donors = [
        _row(
            land_use_class='Single-Family',
            land_value_market=40_000,
            improvement_value_market=60_000,
            city='A',
            area_ha=0.1,
        )
        for _ in range(3)
    ]
    # Not a Condominium: that class no longer uses the share at all, so
    # it could not tell the two tokens apart any more.
    candidate = _row(
        land_use_class='Townhome',
        land_value_market=0,
        improvement_value_market=300_000,
        city='A',
        area_ha=0.02,
    )
    frame = _frame([*donors, candidate])
    by_rate = impute_land_value(_state(frame.copy()), min_group_size=3).curated
    by_share = impute_land_value(
        _state(frame.copy()), min_group_size=3, estimator='land_share'
    ).curated

    rate_token = by_rate['land_value_market_imputed_source'].iloc[-1]
    share_token = by_share['land_value_market_imputed_source'].iloc[-1]
    peers = '(peers by city and use)'
    assert rate_token == f'imputed from area rate {peers}'
    assert share_token == f'imputed from value share {peers}'


def test_land_share_keeps_the_recorded_total_route():
    donors = [
        _row(
            land_use_class='Single-Family',
            land_value_market=40_000,
            improvement_value_market=60_000,
            area_ha=0.1,
        )
        for _ in range(3)
    ]
    recorded = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=150_000,
        total_value_market=200_000,
        area_ha=0.1,
    )
    df = _frame([*donors, recorded])
    out = impute_land_value(
        _state(df), min_group_size=3, estimator='land_share'
    ).curated

    assert out['land_value_market_imputed'].iloc[-1] == 50_000
    assert out['improvement_value_market_imputed'].iloc[-1] == 150_000


def _hybrid_donors():
    # Rate 100,000 $/ha; land share 20%.
    return [
        _row(
            land_use_class='Single-Family',
            land_value_market=10_000,
            improvement_value_market=40_000,
            area_ha=0.1,
        )
        for _ in range(3)
    ]


def test_hybrid_keeps_the_rate_where_it_is_reliable():
    house = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=300_000,
        area_ha=0.2,
    )
    out = impute_land_value(
        _state(_frame([*_hybrid_donors(), house])),
        min_group_size=3,
        estimator='hybrid',
    ).curated
    assert out['land_value_market_imputed'].iloc[-1] == pytest.approx(20_000)


def test_a_condominium_takes_the_neighbouring_rate_over_its_own_lot():
    # Was `test_hybrid_uses_the_share_for_condominiums`, which expected
    # the donors' 20% share of the unit's own value (60,000). A share
    # does not travel across densities: it would have priced this lot's
    # land at the unit count times the neighbourhood rate. The rate
    # does travel, so the answer is 100,000 per ha over 0.2 ha.
    condo = _row(
        land_use_class='Condominium',
        land_value_market=0,
        improvement_value_market=300_000,
        area_ha=0.2,
    )
    out = impute_land_value(
        _state(_frame([*_hybrid_donors(), condo])),
        min_group_size=3,
        estimator='hybrid',
    ).curated
    assert out['land_value_market_imputed'].iloc[-1] == pytest.approx(20_000)
    token = out['land_value_market_imputed_source'].iloc[-1]
    assert token.startswith('imputed from area rate (other-class peers by')


def test_hybrid_uses_the_share_where_the_rate_would_erase_the_structure():
    big_lot = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=300_000,
        area_ha=5,
    )
    out = impute_land_value(
        _state(_frame([*_hybrid_donors(), big_lot])),
        min_group_size=3,
        estimator='hybrid',
    ).curated
    assert out['land_value_market_imputed'].iloc[-1] == pytest.approx(0.2 * 300_000)
    assert out['improvement_value_market_imputed'].iloc[-1] > 0


def test_hybrid_uses_the_share_on_dense_lots():
    dense = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=300_000,
        area_ha=0.02,
        living_area_sqft=1.5 * 200 / 0.09290304,
    )
    donors = [dict(d, living_area_sqft=None) for d in _hybrid_donors()]
    out = impute_land_value(
        _state(_frame([*donors, dense])),
        min_group_size=3,
        estimator='hybrid',
        floor_area_columns=['living_area_sqft'],
    ).curated
    assert out['land_value_market_imputed'].iloc[-1] == pytest.approx(0.2 * 300_000)


def _sqrt_scaling_donors(city='A'):
    """Donors whose land value grows with the square root of lot area.

    Land is 100,000 * sqrt(area_ha), so the exponent is 0.5 and a
    proportional rate cannot fit them: its median $/ha is set by the
    middle of the size range and is wrong at both ends.
    """
    return [
        _row(
            land_use_class='Single-Family',
            land_value_market=100_000 * a**0.5,
            improvement_value_market=100_000,
            city=city,
            area_ha=a,
        )
        for a in (0.04, 0.09, 0.16, 0.25, 0.36, 0.49, 0.64, 0.81, 1.0, 1.21)
    ]


def test_a_fitted_exponent_recovers_a_square_root_scaling():
    candidate = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=500_000,
        city='A',
        area_ha=4.0,
    )
    out = impute_land_value(
        _state(_frame([*_sqrt_scaling_donors(), candidate])),
        min_group_size=2,
        rate_exponent='fitted',
    ).curated
    # 100,000 * sqrt(4) = 200,000, within the tolerance a five-band
    # median fit leaves.
    assert out['land_value_market_imputed'].iloc[-1] == pytest.approx(200_000, rel=0.1)


def test_the_proportional_rate_overprices_the_same_large_lot():
    # The default is unchanged, and on these donors it is wrong: it
    # charges a 4 ha lot as though land scaled with area.
    candidate = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=500_000,
        city='A',
        area_ha=4.0,
    )
    out = impute_land_value(
        _state(_frame([*_sqrt_scaling_donors(), candidate])),
        min_group_size=2,
    ).curated
    assert out['land_value_market_imputed'].iloc[-1] > 300_000


def test_a_fitted_exponent_never_leaves_the_unit_interval():
    # Land value that falls as a lot grows is an artifact of the
    # records, not a market, and neither is one rising faster than area.
    falling = [
        _row(
            land_use_class='Single-Family',
            land_value_market=1_000_000 / a,
            improvement_value_market=100_000,
            city='A',
            area_ha=a,
        )
        for a in (0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8, 25.6, 51.2)
    ]
    candidate = _row(
        land_use_class='Single-Family',
        land_value_market=0,
        improvement_value_market=500_000,
        city='A',
        area_ha=1.0,
    )
    out = impute_land_value(
        _state(_frame([*falling, candidate])),
        min_group_size=2,
        rate_exponent='fitted',
    ).curated
    # Clipped to 0, so every lot in the city takes the same land value
    # rather than a negative slope being extrapolated.
    assert out['land_value_market_imputed'].iloc[-1] > 0


def test_unknown_estimator_raises():
    df = _frame([_row(land_use_class='Single-Family', land_value_market=1, area_ha=1)])
    with pytest.raises(ValueError, match='estimator'):
        impute_land_value(_state(df), estimator='hedonic')


# Per-admin-unit choice of estimator. Two towns in one chunk, each
# internally consistent under a different rule, so the outcome does not
# depend on how the donor halves happen to split: every donor of Ayer
# holds the same land share (0.4) whatever its lot size, and every donor
# of Bede the same rate per hectare (100) whatever its value.
_AREAS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25]


def _two_town_donors() -> list[dict]:
    share_town = [
        _row(
            land_use_class='Single-Family',
            city='Ayer',
            admin3_id='US-XX-AAA',
            land_value_market=400,
            improvement_value_market=600,
            area_ha=a,
        )
        for a in _AREAS
    ]
    rate_town = [
        _row(
            land_use_class='Single-Family',
            city='Bede',
            admin3_id='US-XX-BBB',
            land_value_market=100 * a,
            improvement_value_market=50_000,
            area_ha=a,
        )
        for a in _AREAS
    ]
    return [*share_town, *rate_town]


def _ayer_candidate(**overrides) -> dict:
    return _row(
        land_use_class='Single-Family',
        city='Ayer',
        admin3_id='US-XX-AAA',
        land_value_market=0,
        improvement_value_market=1_000,
        area_ha=7,
        **overrides,
    )


def _hybrid(df, **kwargs):
    return impute_land_value(
        _state(df),
        min_group_size=2,
        estimator='hybrid',
        **kwargs,
    ).curated


def test_a_unit_whose_donors_favor_the_share_leads_with_it():
    df = _frame([*_two_town_donors(), _ayer_candidate()])
    out = _hybrid(df, choose_estimator_by_admin_unit=True, choice_min_donors=4)
    # 0.4 of the record's own value, not a rate times its 7 ha lot.
    assert out['land_value_market_imputed'].iloc[-1] == pytest.approx(0.4 * 1_000)
    assert 'value share' in out['land_value_market_imputed_source'].iloc[-1]


def test_the_per_unit_choice_is_off_unless_asked_for():
    df = _frame([*_two_town_donors(), _ayer_candidate()])
    out = _hybrid(df)
    estimate = out['land_value_market_imputed'].iloc[-1]
    assert estimate != pytest.approx(0.4 * 1_000)
    assert 'value share' not in out['land_value_market_imputed_source'].iloc[-1]


def test_a_unit_with_too_few_donors_keeps_the_rate():
    df = _frame([*_two_town_donors(), _ayer_candidate()])
    out = _hybrid(df, choose_estimator_by_admin_unit=True, choice_min_donors=1_000)
    assert out['land_value_market_imputed'].iloc[-1] != pytest.approx(0.4 * 1_000)


def test_a_unit_that_keeps_the_rate_still_hands_over_an_erasing_row():
    # Bede's donors favor the rate, and 100/ha over a 900 ha lot would
    # take more than this record's whole value. The row-by-row rules
    # still fire inside a rate unit, so the share takes it.
    erasing = _row(
        land_use_class='Single-Family',
        city='Bede',
        admin3_id='US-XX-BBB',
        land_value_market=0,
        improvement_value_market=1_000,
        area_ha=900,
    )
    df = _frame([*_two_town_donors(), erasing])
    out = _hybrid(df, choose_estimator_by_admin_unit=True, choice_min_donors=4)
    estimate = out['land_value_market_imputed'].iloc[-1]
    assert estimate < 1_000
    assert 'value share' in out['land_value_market_imputed_source'].iloc[-1]


def test_the_share_takes_over_only_at_the_whole_recorded_value():
    # A rate estimate of 95% of the record's value leaves a structure
    # value standing, so the default (1.0) leaves it with the rate.
    donors = [
        _row(
            land_use_class='Single-Family',
            city='Bede',
            land_value_market=100 * a,
            improvement_value_market=50_000,
            area_ha=a,
        )
        for a in _AREAS
    ]
    near = _row(
        land_use_class='Single-Family',
        city='Bede',
        land_value_market=0,
        improvement_value_market=1_000,
        area_ha=9.5,
    )
    out = _hybrid(_frame([*donors, near]))
    assert out['land_value_market_imputed'].iloc[-1] == pytest.approx(950)
    assert 'value share' not in out['land_value_market_imputed_source'].iloc[-1]
    out_09 = _hybrid(_frame([*donors, near]), share_when_rate_reaches=0.9)
    assert 'value share' in out_09['land_value_market_imputed_source'].iloc[-1]
