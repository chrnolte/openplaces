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
