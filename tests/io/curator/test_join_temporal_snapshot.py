"""Tests for the `join_temporal_snapshot` curate step.

Uses the real `US-FL_property-fldor-2026` recipe id (so `get_entities`
resolves a real recipe definition) but writes small, fabricated property
rows to its output path under a temporary data root -- no real property
or transaction data, per AGENTS.md's no-personal-data rule.
"""

from __future__ import annotations

import pandas as pd
import pytest

from openplaces.config import cfg
from openplaces.core.schema import AdminId
from openplaces.io import to_parquet
from openplaces.io.curator import CurateState
from openplaces.io.curator.transactions import (
    join_temporal_snapshot,
    take_next_roll_when_built,
)
from openplaces.recipe import get_output_path, get_recipe_by_id

PROPERTY_RECIPE_ID = 'US-FL_property-fldor-2026'
COUNTY = 'US-FL-PO'


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    dirs = dict(cfg.config['directories'])
    dirs['data_root'] = tmp_path
    for name in ('core', 'external', 'raw', 'cache', 'out', 'share'):
        dirs[name] = tmp_path / 'data' / name
    dirs['heap'] = tmp_path / 'data/cache/_heap'
    dirs['logs'] = tmp_path / 'data/cache/_logs'
    monkeypatch.setitem(cfg.config, 'directories', dirs)
    return tmp_path


def _write_property_snapshots(rows):
    recipe = get_recipe_by_id(PROPERTY_RECIPE_ID)
    df = pd.DataFrame(rows)
    path = get_output_path(recipe, AdminId(COUNTY), partition_id='all')
    to_parquet(df, path)


def _state(df: pd.DataFrame) -> CurateState:
    return CurateState(
        recipe={},
        entity_recipe={},
        admin_id=AdminId(COUNTY),
        verbose=False,
        timer=None,
        curated=df,
    )


def test_backward_match_prefers_same_year(data_root):
    _write_property_snapshots(
        [
            {'parcel_id_assessor': 'A', 'tax_year': 2019, 'year_built': 1990},
            {'parcel_id_assessor': 'A', 'tax_year': 2020, 'year_built': 1990},
        ]
    )
    tx = pd.DataFrame({'parcel_id_assessor': ['A'], 'sale_year': [2020]})
    out = join_temporal_snapshot(
        _state(tx),
        recipe_id=PROPERTY_RECIPE_ID,
        join_key='parcel_id_assessor',
        date_column='sale_year',
        vintage_column='tax_year',
        direction='backward',
        match_type_column='property_match_type',
        columns=['tax_year', 'year_built'],
    ).curated
    assert out['tax_year'].iloc[0] == 2020
    assert out['property_match_type'].iloc[0] == 'exact'


def test_backward_match_falls_back_to_prior_year(data_root):
    _write_property_snapshots(
        [{'parcel_id_assessor': 'A', 'tax_year': 2018, 'year_built': 1990}]
    )
    tx = pd.DataFrame({'parcel_id_assessor': ['A'], 'sale_year': [2020]})
    out = join_temporal_snapshot(
        _state(tx),
        recipe_id=PROPERTY_RECIPE_ID,
        join_key='parcel_id_assessor',
        date_column='sale_year',
        vintage_column='tax_year',
        direction='backward',
        match_type_column='property_match_type',
        columns=['tax_year', 'year_built'],
    ).curated
    assert out['tax_year'].iloc[0] == 2018
    assert out['property_match_type'].iloc[0] == 'backward_fallback'


def test_backward_never_matches_a_later_year(data_root):
    _write_property_snapshots(
        [{'parcel_id_assessor': 'A', 'tax_year': 2022, 'year_built': 2021}]
    )
    tx = pd.DataFrame({'parcel_id_assessor': ['A'], 'sale_year': [2020]})
    out = join_temporal_snapshot(
        _state(tx),
        recipe_id=PROPERTY_RECIPE_ID,
        join_key='parcel_id_assessor',
        date_column='sale_year',
        vintage_column='tax_year',
        direction='backward',
        match_type_column='property_match_type',
        columns=['tax_year', 'year_built'],
    ).curated
    assert pd.isna(out['tax_year'].iloc[0])


def test_only_unmatched_and_restrict_to_scope_the_forward_pass(data_root):
    _write_property_snapshots(
        [{'parcel_id_assessor': 'A', 'tax_year': 2022, 'year_built': 2021}]
    )
    tx = pd.DataFrame(
        {
            'parcel_id_assessor': ['A', 'B'],
            'sale_year': [2020, 2020],
            'sale_vacant': ['Improved property', 'Vacant land'],
            'property_match_type': [pd.NA, pd.NA],
        }
    )
    out = join_temporal_snapshot(
        _state(tx),
        recipe_id=PROPERTY_RECIPE_ID,
        join_key='parcel_id_assessor',
        date_column='sale_year',
        vintage_column='tax_year',
        direction='forward',
        only_unmatched=True,
        restrict_to={'column': 'sale_vacant', 'equals': 'Improved property'},
        match_type_column='property_match_type',
        columns=['tax_year', 'year_built'],
    ).curated
    # A: improved and unmatched -> forward-matched to 2022.
    assert out.loc[out['parcel_id_assessor'] == 'A', 'tax_year'].iloc[0] == 2022
    # B: vacant -> restrict_to excludes it even though unmatched.
    assert pd.isna(out.loc[out['parcel_id_assessor'] == 'B', 'tax_year'].iloc[0])


def test_exact_offset_requires_precise_year_and_uses_prefix(data_root):
    _write_property_snapshots(
        [
            {
                'parcel_id_assessor': 'A',
                'tax_year': 2020,
                'tax_class_code': 'Vacant Residential',
            },
            {
                'parcel_id_assessor': 'A',
                'tax_year': 2021,
                'tax_class_code': 'Single Family',
            },
        ]
    )
    tx = pd.DataFrame({'parcel_id_assessor': ['A'], 'sale_year': [2020]})
    out = join_temporal_snapshot(
        _state(tx),
        recipe_id=PROPERTY_RECIPE_ID,
        join_key='parcel_id_assessor',
        date_column='sale_year',
        vintage_column='tax_year',
        offset_years=1,
        direction='exact',
        prefix='next_year_',
        columns=['tax_class_code'],
    ).curated
    assert out['next_year_tax_class_code'].iloc[0] == 'Single Family'


def test_exact_offset_requires_offset_years():
    tx = pd.DataFrame({'parcel_id_assessor': ['A'], 'sale_year': [2020]})
    with pytest.raises(ValueError):
        join_temporal_snapshot(
            _state(tx),
            recipe_id=PROPERTY_RECIPE_ID,
            join_key='parcel_id_assessor',
            date_column='sale_year',
            vintage_column='tax_year',
            direction='exact',
            columns=['tax_class_code'],
        )


def test_join_key_normalized_across_dash_format_boundary(data_root):
    # Dashed on the property side, bare digits on the transaction side --
    # the same physical parcel, different raw string.
    _write_property_snapshots(
        [
            {
                'parcel_id_assessor': '11-20-26-0300-000-12800',
                'tax_year': 2020,
                'year_built': 1990,
            }
        ]
    )
    tx = pd.DataFrame(
        {'parcel_id_assessor': ['112026030000012800'], 'sale_year': [2020]}
    )
    out = join_temporal_snapshot(
        _state(tx),
        recipe_id=PROPERTY_RECIPE_ID,
        join_key='parcel_id_assessor',
        date_column='sale_year',
        vintage_column='tax_year',
        direction='backward',
        columns=['tax_year', 'year_built'],
    ).curated
    assert out['tax_year'].iloc[0] == 2020


def test_minted_key_compared_exactly_when_not_normalized(data_root):
    # Two different parcels whose minted keys differ only in where the
    # segment separator falls (fabricated). Stripped, both read '123'.
    _write_property_snapshots(
        [
            {'parcel_id_local': '1|23', 'tax_year': 2020, 'year_built': 1990},
            {'parcel_id_local': '12|3', 'tax_year': 2020, 'year_built': 2005},
        ]
    )
    tx = pd.DataFrame({'parcel_id_local': ['12|3'], 'sale_year': [2020]})
    out = join_temporal_snapshot(
        _state(tx),
        recipe_id=PROPERTY_RECIPE_ID,
        join_key='parcel_id_local',
        normalize_key=False,
        date_column='sale_year',
        vintage_column='tax_year',
        direction='backward',
        match_type_column='property_match_type',
        columns=['tax_year', 'year_built'],
    ).curated
    assert out['year_built'].iloc[0] == 2005
    assert out['property_match_type'].iloc[0] == 'exact'
    # The key on the sale row is left as it was.
    assert out['parcel_id_local'].iloc[0] == '12|3'


def test_join_keys_are_tried_in_order_each_exact(data_root):
    # Fabricated: the roll states both keys; the sales state one or both.
    _write_property_snapshots(
        [
            {
                'parcel_id_admin2': 'S1',
                'parcel_id_local': 'NEW1',
                'tax_year': 2020,
                'year_built': 1990,
            },
            {
                'parcel_id_admin2': 'S2',
                'parcel_id_local': 'L2',
                'tax_year': 2020,
                'year_built': 1985,
            },
            {
                'parcel_id_admin2': 'S3',
                'parcel_id_local': 'L3',
                'tax_year': 2020,
                'year_built': 2001,
            },
        ]
    )
    tx = pd.DataFrame(
        {
            'sale': ['renumbered', 'county_key_only', 'state_key_unknown', 'none'],
            # The first sale names its parcel by an old county number.
            'parcel_id_admin2': ['S1', None, 'S9', None],
            'parcel_id_local': ['OLD1', 'L2', 'L3', None],
            'sale_year': [2020, 2020, 2020, 2020],
        }
    )
    out = join_temporal_snapshot(
        _state(tx),
        recipe_id=PROPERTY_RECIPE_ID,
        join_key=['parcel_id_admin2', 'parcel_id_local'],
        normalize_key=False,
        date_column='sale_year',
        vintage_column='tax_year',
        direction='backward',
        match_type_column='property_match_type',
        columns=['tax_year', 'year_built'],
    ).curated.set_index('sale')
    assert out.loc['renumbered', 'year_built'] == 1990
    assert out.loc['county_key_only', 'year_built'] == 1985
    assert out.loc['state_key_unknown', 'year_built'] == 2001
    assert out.loc['none', 'property_match_type'] == 'no_key'
    assert pd.isna(out.loc['none', 'year_built'])


def test_a_missing_key_never_meets_another_missing_key(data_root):
    # A roll row and a sale both missing the first key must not match on
    # it; the sale here has no second key either, so it has no key.
    _write_property_snapshots(
        [
            {
                'parcel_id_admin2': None,
                'parcel_id_local': 'L1',
                'tax_year': 2020,
                'year_built': 1990,
            }
        ]
    )
    tx = pd.DataFrame(
        {'parcel_id_admin2': ['S1'], 'parcel_id_local': [None], 'sale_year': [2020]}
    )
    out = join_temporal_snapshot(
        _state(tx),
        recipe_id=PROPERTY_RECIPE_ID,
        join_key=['parcel_id_admin2', 'parcel_id_local'],
        date_column='sale_year',
        vintage_column='tax_year',
        direction='backward',
        match_type_column='property_match_type',
        columns=['tax_year', 'year_built'],
    ).curated
    assert pd.isna(out['year_built'].iloc[0])


def test_source_token_marks_neighboring_years_imputed(data_root):
    # Fabricated: A has a roll in its sale year, B only an earlier one.
    _write_property_snapshots(
        [
            {'parcel_id_assessor': 'A', 'tax_year': 2020, 'year_built': 1990},
            {'parcel_id_assessor': 'B', 'tax_year': 2018, 'year_built': 1975},
        ]
    )
    tx = pd.DataFrame(
        {'parcel_id_assessor': ['A', 'B', 'C'], 'sale_year': [2020, 2020, 2020]}
    )
    out = join_temporal_snapshot(
        _state(tx),
        recipe_id=PROPERTY_RECIPE_ID,
        join_key='parcel_id_assessor',
        date_column='sale_year',
        vintage_column='tax_year',
        direction='backward',
        prefix='at_sale_',
        match_type_column='property_match_type',
        columns=['tax_year', 'year_built'],
        source_token='fldor',
    ).curated
    source = out.set_index('parcel_id_assessor')['at_sale_year_built_source']
    assert source['A'] == 'fldor'
    assert source['B'] == 'imputed from different year (fldor)'
    assert pd.isna(source['C'])
    # Which roll was read is stated either way, so it carries no sidecar.
    assert 'at_sale_tax_year_source' not in out.columns


def test_no_source_token_writes_no_sidecar(data_root):
    _write_property_snapshots(
        [{'parcel_id_assessor': 'A', 'tax_year': 2018, 'year_built': 1990}]
    )
    tx = pd.DataFrame({'parcel_id_assessor': ['A'], 'sale_year': [2020]})
    out = join_temporal_snapshot(
        _state(tx),
        recipe_id=PROPERTY_RECIPE_ID,
        join_key='parcel_id_assessor',
        date_column='sale_year',
        vintage_column='tax_year',
        direction='backward',
        columns=['tax_year', 'year_built'],
    ).curated
    assert not [c for c in out.columns if c.endswith('_source')]


def _roll(key, year, market, land, year_built):
    return {
        'parcel_id_local': key,
        'tax_year': year,
        'total_value_market': market,
        'land_value_market': land,
        'year_built': year_built,
    }


def test_a_house_finished_in_its_sale_year_takes_the_next_roll(data_root):
    # Fabricated rolls. A: lot in 2020, house built 2020 on the 2021
    # roll. B: house built 2021, after its 2020 sale. C: sold as land.
    _write_property_snapshots(
        [
            _roll('A', 2020, 50, 50, None),
            _roll('A', 2021, 250, 50, 2020),
            _roll('B', 2020, 40, 40, None),
            _roll('B', 2021, 240, 40, 2021),
            _roll('C', 2020, 30, 30, None),
            _roll('C', 2021, 230, 30, 2020),
        ]
    )
    tx = pd.DataFrame(
        {
            'parcel_id_local': ['A', 'B', 'C'],
            'sale_year': [2020, 2020, 2020],
            'sale_vacant': ['Improved property', 'Improved property', 'Vacant land'],
        }
    )
    columns = ['tax_year', 'year_built', 'total_value_market', 'land_value_market']
    state = join_temporal_snapshot(
        _state(tx),
        recipe_id=PROPERTY_RECIPE_ID,
        join_key='parcel_id_local',
        normalize_key=False,
        date_column='sale_year',
        vintage_column='tax_year',
        direction='backward',
        prefix='at_sale_',
        match_type_column='property_match_type',
        columns=columns,
        source_token='fldor',
    )
    out = take_next_roll_when_built(
        state,
        recipe_id=PROPERTY_RECIPE_ID,
        join_key='parcel_id_local',
        date_column='sale_year',
        vintage_column='tax_year',
        columns=columns,
        prefix='at_sale_',
        restrict_to={'column': 'sale_vacant', 'equals': 'Improved property'},
        source_token='fldor',
    ).curated.set_index('parcel_id_local')

    assert out.loc['A', 'property_match_type'] == 'built_in_sale_year'
    assert out.loc['A', 'at_sale_tax_year'] == 2021
    assert out.loc['A', 'at_sale_total_value_market'] == 250
    # Not the as-of join's other_year: the two fills are told apart.
    assert out.loc['A', 'at_sale_total_value_market_source'] == (
        'imputed from next year (fldor)'
    )
    # Built after the sale: the sale-year roll stands.
    assert out.loc['B', 'property_match_type'] == 'exact'
    assert out.loc['B', 'at_sale_total_value_market'] == 40
    assert out.loc['B', 'at_sale_total_value_market_source'] == 'fldor'
    # Sold as land: never considered.
    assert out.loc['C', 'property_match_type'] == 'exact'
    assert out.loc['C', 'at_sale_tax_year'] == 2020


def test_a_stated_building_count_decides_where_no_market_land_is_stated(
    data_root,
):
    """A roll before 2009 states no market land, so its values cannot say
    vacant; a stated count of 0 buildings can, and the next roll's count
    then decides. A missing count is no 0. Fabricated rolls: D states 0
    then 1 building; E states no count; F states 0 then no count."""

    def roll(key, year, n_buildings, year_built):
        return {
            'parcel_id_local': key,
            'tax_year': year,
            'total_value_market': 100.0,
            'land_value_market': None,
            'n_buildings': n_buildings,
            'year_built': year_built,
        }

    _write_property_snapshots(
        [
            roll('D', 2005, 0, None),
            roll('D', 2006, 1, 2005),
            roll('E', 2005, None, None),
            roll('E', 2006, 1, 2005),
            roll('F', 2005, 0, None),
            roll('F', 2006, None, 2005),
        ]
    )
    tx = pd.DataFrame(
        {
            'parcel_id_local': ['D', 'E', 'F'],
            'sale_year': [2005] * 3,
            'sale_vacant': ['Improved property'] * 3,
        }
    )
    columns = ['tax_year', 'year_built', 'total_value_market', 'n_buildings']
    state = join_temporal_snapshot(
        _state(tx),
        recipe_id=PROPERTY_RECIPE_ID,
        join_key='parcel_id_local',
        normalize_key=False,
        date_column='sale_year',
        vintage_column='tax_year',
        direction='backward',
        prefix='at_sale_',
        match_type_column='property_match_type',
        columns=columns,
    )
    state.curated['at_sale_land_value_market'] = float('nan')
    kwargs = dict(
        recipe_id=PROPERTY_RECIPE_ID,
        join_key='parcel_id_local',
        date_column='sale_year',
        vintage_column='tax_year',
        columns=columns,
        prefix='at_sale_',
        restrict_to={'column': 'sale_vacant', 'equals': 'Improved property'},
    )
    # Without the count no row qualifies: there is no market land.
    plain = take_next_roll_when_built(
        _state(state.curated.copy()), **kwargs
    ).curated.set_index('parcel_id_local')
    assert (plain['property_match_type'] == 'exact').all()
    out = take_next_roll_when_built(
        state, structure_column='n_buildings', **kwargs
    ).curated.set_index('parcel_id_local')
    assert out.loc['D', 'property_match_type'] == 'built_in_sale_year'
    assert out.loc['D', 'at_sale_tax_year'] == 2006
    assert out.loc['E', 'property_match_type'] == 'exact'
    assert out.loc['F', 'property_match_type'] == 'exact'
