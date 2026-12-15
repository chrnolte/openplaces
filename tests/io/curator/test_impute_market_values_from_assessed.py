"""Tests for `impute_market_values_from_assessed`."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from openplaces.core.provenance import is_imputed
from openplaces.core.schema import AdminId
from openplaces.io.curator import CurateState
from openplaces.io.curator.imputers import impute_market_values_from_assessed
from openplaces.recipe import apply_recipe_patches, get_recipe_by_id


def _state(df: pd.DataFrame) -> CurateState:
    return CurateState(
        recipe={},
        entity_recipe={},
        admin_id=AdminId('US', 'NC'),
        verbose=False,
        timer=None,
        curated=df,
    )


def _lots() -> pd.DataFrame:
    # Fabricated lots: market stated, assessed only, assessed 0,
    # nothing stated, and a stated market 0 beside an assessed value.
    return pd.DataFrame(
        {
            'improvement_value_market': [200.0, np.nan, np.nan, np.nan, 0.0],
            'improvement_value_assessed': [150.0, 300.0, 0.0, np.nan, 90.0],
            'improvement_value_market_source': ['roll', None, None, None, 'roll'],
            'improvement_value_assessed_source': ['roll'] * 5,
        }
    )


def test_a_missing_market_value_takes_the_assessed_one_marked_imputed():
    out = impute_market_values_from_assessed(
        _state(_lots()), columns=['improvement_value_market']
    ).curated
    assert out['improvement_value_market'].tolist()[:2] == [200.0, 300.0]
    assert out['improvement_value_market_source'].iloc[0] == 'roll'
    label = out['improvement_value_market_source'].iloc[1]
    assert label == 'imputed from assessed value (roll)'
    assert bool(is_imputed(pd.Series([label])).iloc[0])


def test_an_assessed_zero_or_nothing_is_not_copied():
    out = impute_market_values_from_assessed(
        _state(_lots()), columns=['improvement_value_market']
    ).curated
    assert out['improvement_value_market'].iloc[2:4].isna().all()
    assert out['improvement_value_market_source'].iloc[2:4].isna().all()


def test_a_stated_market_zero_stays():
    out = impute_market_values_from_assessed(
        _state(_lots()), columns=['improvement_value_market']
    ).curated
    assert out['improvement_value_market'].iloc[4] == 0.0
    assert out['improvement_value_market_source'].iloc[4] == 'roll'


def test_the_assessed_column_is_not_changed():
    before = _lots()
    out = impute_market_values_from_assessed(
        _state(before.copy()), columns=['improvement_value_market']
    ).curated
    pd.testing.assert_series_equal(
        out['improvement_value_assessed'], before['improvement_value_assessed']
    )
    assert out['improvement_value_assessed_source'].tolist() == ['roll'] * 5


def test_land_and_total_are_filled_by_default_and_the_ratio_applies():
    df = pd.DataFrame(
        {
            'land_value_assessed': [100.0],
            'total_value_assessed': [400.0],
            'improvement_value_assessed': [300.0],
        }
    )
    out = impute_market_values_from_assessed(_state(df), ratio=1.25).curated
    assert out['land_value_market'].iloc[0] == 125.0
    assert out['total_value_market'].iloc[0] == 500.0
    assert out['improvement_value_market'].iloc[0] == 375.0
    # No label on the assessed value: the method alone.
    assert out['land_value_market_source'].iloc[0] == 'imputed from assessed value'


def test_a_column_without_its_assessed_sibling_is_skipped():
    df = pd.DataFrame({'land_value_market': [np.nan]})
    out = impute_market_values_from_assessed(_state(df)).curated
    assert out['land_value_market'].isna().all()
    assert 'improvement_value_market' not in out.columns


def test_only_market_columns_and_a_positive_ratio_are_accepted():
    df = pd.DataFrame({'land_value_assessed': [1.0]})
    with pytest.raises(ValueError, match='market'):
        impute_market_values_from_assessed(_state(df), columns=['land_value_assessed'])
    with pytest.raises(ValueError, match='ratio'):
        impute_market_values_from_assessed(_state(df), ratio=0)


def test_only_the_north_carolina_patch_runs_the_step():
    # The fill is a state's choice, made late: before the land value
    # estimate in North Carolina, and nowhere in the national recipe.
    def steps(admin_id):
        recipe, _ = apply_recipe_patches(
            get_recipe_by_id('US_parcel-openplaces-2026'), admin_id
        )
        return [step['step'] for step in recipe['pipeline']]

    national = steps(AdminId('US', 'TX', 'GA'))
    assert 'impute_market_values_from_assessed' not in national
    state = steps(AdminId('US', 'NC', 'WIS'))
    at = state.index('impute_market_values_from_assessed')
    assert state[at + 1] == 'impute_land_value'
