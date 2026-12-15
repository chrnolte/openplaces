"""Tests for `pick_first_value`."""

from __future__ import annotations

import pandas as pd
import pytest

from openplaces.core.schema import AdminId
from openplaces.io.curator import CurateState
from openplaces.io.curator.reconcilers import pick_first_value


def _state(df: pd.DataFrame) -> CurateState:
    return CurateState(
        recipe={},
        entity_recipe={},
        admin_id=AdminId('US'),
        verbose=False,
        timer=None,
        curated=df,
    )


def test_first_non_null_source_wins_in_priority_order():
    df = pd.DataFrame(
        {
            'value_parcel': [None, 5.0],
            'value_nsi': [10.0, 20.0],
        }
    )
    out = pick_first_value(
        _state(df), priority={'value': ['value_parcel', 'value_nsi']}
    ).curated
    assert out['value'].tolist() == [10.0, 5.0]


def test_missing_source_column_is_skipped_not_raised():
    df = pd.DataFrame({'value_parcel': [1.0]})
    out = pick_first_value(
        _state(df), priority={'value': ['value_parcel', 'value_missing']}
    ).curated
    assert out['value'].tolist() == [1.0]


def test_provenance_token_is_registered_suffix_for_normal_source():
    df = pd.DataFrame({'value_parcel': [1.0]})
    out = pick_first_value(_state(df), priority={'value': ['value_parcel']}).curated
    assert out['value_source'].iloc[0] == 'parcel'


def test_an_imputed_source_carries_its_own_sidecar():
    # land_value_market_imputed_parcel ends in the registered '_parcel' suffix, but
    # its winning token must not read 'parcel' (indistinguishable from a
    # genuine land_value_market_parcel win), nor a bare 'imputed' read from the
    # column's name (which marked passthrough rows and named no method):
    # each row takes the column's own token.
    df = pd.DataFrame(
        {
            'land_value_market_parcel': [None, None],
            'land_value_market_imputed_parcel': [42_000.0, 50_000.0],
            'land_value_market_imputed_parcel_source': [
                'imputed from area rate (peers by city)',
                'fabricatedroll',
            ],
        }
    )
    out = pick_first_value(
        _state(df),
        priority={
            'land_value_market': [
                'land_value_market_parcel',
                'land_value_market_imputed_parcel',
            ]
        },
    ).curated
    assert out['land_value_market'].tolist() == [42_000.0, 50_000.0]
    assert out['land_value_market_source'].tolist() == [
        'imputed from area rate (peers by city)',
        'fabricatedroll',
    ]


def test_an_imputed_source_without_a_sidecar_raises():
    df = pd.DataFrame(
        {
            'land_value_market_parcel': [None],
            'land_value_market_imputed_parcel': [42_000.0],
        }
    )
    with pytest.raises(ValueError, match='land_value_market_imputed_parcel_source'):
        pick_first_value(
            _state(df),
            priority={
                'land_value_market': [
                    'land_value_market_parcel',
                    'land_value_market_imputed_parcel',
                ]
            },
        )


def _years(parcel, ncdps):
    return pd.DataFrame(
        {
            'year_built_parcel': pd.Series(parcel, dtype='float64'),
            'year_built_footprint_ncdps': pd.Series(ncdps, dtype='float64'),
        }
    )


def _pick_year(df):
    return pick_first_value(
        _state(df),
        priority={'year_built': ['year_built_parcel', 'year_built_footprint_ncdps']},
        valid_range={'year_built': [1500, 2035]},
        placeholder_below={'year_built': 1800},
    ).curated


def test_a_year_standing_alone_as_a_spike_is_read_as_missing():
    # A fabricated county: 60 buildings on 1600 in the roll's lane, two
    # stray years near it, the rest recent. The other lane states a
    # real year on the first building.
    parcel = [1600.0] * 60 + [1612.0, 1640.0] + [1975.0] * 30
    ncdps = [1984.0] + [None] * (len(parcel) - 1)
    out = _pick_year(_years(parcel, ncdps))

    # The placeholder falls through to the next lane, which is credited
    assert out['year_built'].iloc[0] == 1984.0
    assert out['year_built_source'].iloc[0] == 'ncdps'
    # and stays empty, unlabeled, where no lane states a year.
    assert out['year_built'].iloc[1:60].isna().all()
    assert out['year_built_source'].iloc[1:60].isna().all()
    # The stray early years are too few to call a placeholder.
    assert out['year_built'].iloc[60:62].tolist() == [1612.0, 1640.0]
    assert out['year_built'].iloc[62:].eq(1975.0).all()


def test_a_real_early_year_with_neighbors_stays():
    # A fabricated old town: 60 buildings on 1750, a rounded but real
    # year, and 40 spread over the decades around it.
    parcel = [1750.0] * 60 + [float(y) for y in range(1730, 1770)]
    out = _pick_year(_years(parcel, [None] * len(parcel)))

    assert out['year_built'].notna().all()
    assert out['year_built'].eq(1750.0).sum() == 61


def test_a_recent_year_is_never_tested_as_a_placeholder():
    # One subdivision built in one year, and nothing else in the lane.
    parcel = [2005.0] * 80
    out = _pick_year(_years(parcel, [None] * len(parcel)))

    assert out['year_built'].eq(2005.0).all()


def test_each_lane_is_tested_on_its_own():
    # 1600 is a placeholder in the roll's lane only: 30 buildings carry
    # it in the other lane, too few to test, and keep it.
    parcel = [1600.0] * 60 + [None] * 30
    ncdps = [None] * 60 + [1600.0] * 30
    out = _pick_year(_years(parcel, ncdps))

    assert out['year_built'].iloc[:60].isna().all()
    assert out['year_built'].iloc[60:].eq(1600.0).all()


def test_the_building_curate_reads_placeholder_years_as_missing():
    from openplaces.recipe import get_recipe_by_id

    steps = [
        s
        for s in get_recipe_by_id('US_building-openplaces-2026')['pipeline']
        if s['step'] == 'pick_first_value' and 'year_built' in s['priority']
    ]
    (step,) = steps

    assert step['placeholder_below'] == {'year_built': 1800}


def test_real_source_still_wins_over_imputed_when_present():
    df = pd.DataFrame(
        {
            'land_value_market_parcel': [100_000.0],
            'land_value_market_imputed_parcel': [42_000.0],
        }
    )
    out = pick_first_value(
        _state(df),
        priority={
            'land_value_market': [
                'land_value_market_parcel',
                'land_value_market_imputed_parcel',
            ]
        },
    ).curated
    assert out['land_value_market'].iloc[0] == 100_000.0
    assert out['land_value_market_source'].iloc[0] == 'parcel'


def test_imputed_source_wins_when_listed_first():
    # Generic mechanism test: a source listed first in priority wins via
    # bfill regardless of which of the two columns is "real" vs. "imputed" --
    # order alone decides. (US_footprint-cheer-2026 no longer reconciles
    # improvement_value_market this way -- land_value.py now computes the
    # real-or-imputed coalesce directly, and split_curated_values writes
    # the footprint's bare land_value_market/improvement_value_market
    # straight from that;
    # this test just pins down pick_first_value' own priority-order
    # semantics in isolation.)
    df = pd.DataFrame(
        {
            'improvement_value_market_parcel': [500_000.0],
            'improvement_value_market_imputed_parcel': [380_000.0],
            'improvement_value_market_imputed_parcel_source': [
                'imputed from value share (peers by city)'
            ],
        }
    )
    out = pick_first_value(
        _state(df),
        priority={
            'improvement_value_market': [
                'improvement_value_market_imputed_parcel',
                'improvement_value_market_parcel',
            ]
        },
    ).curated
    assert out['improvement_value_market'].iloc[0] == 380_000.0
    assert out['improvement_value_market_source'].iloc[0] == (
        'imputed from value share (peers by city)'
    )
