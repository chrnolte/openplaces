"""Tests for the `decide_dwellings_at_sale` curate step.

The roll panel is written under the real `US-FL_property-fldor-2026`
recipe id to a temporary data root, so `get_entities` resolves a real
recipe; every row, key and count is fabricated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from openplaces.config import cfg
from openplaces.core.provenance import read_label
from openplaces.core.schema import AdminId
from openplaces.io import to_parquet
from openplaces.io.curator import CurateState
from openplaces.io.curator.estimators.dwellings_at_sale import (
    AT_SALE_DWELLING_REASONS,
    decide_dwellings_at_sale,
)
from openplaces.io.delivery import share_columns, share_derived_from
from openplaces.io.delivery.redaction import WITHHELD, withhold
from openplaces.recipe import apply_recipe_patches, get_output_path, get_recipe_by_id

PANEL = 'US-FL_property-fldor-2026'
COUNTY = 'US-FL-PO'
FLORIDA = {
    'vacant_when': {'column': 'sale_vacant', 'equals': ['Vacant land', 'V']},
    'improved_when': {'column': 'sale_vacant', 'equals': ['Improved property', 'I']},
    'recipe_id': PANEL,
    'join_key': ['parcel_id_local'],
    'source_token': 'fldor',
}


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


def _write_panel(rows):
    path = get_output_path(get_recipe_by_id(PANEL), AdminId(COUNTY), partition_id='all')
    to_parquet(pd.DataFrame(rows), path)


def _roll(key, year, count):
    return {'parcel_id_local': key, 'tax_year': year, 'n_dwellings': count}


def _sales(**columns) -> pd.DataFrame:
    n = len(next(iter(columns.values())))
    base = {
        'parcel_id_local': [f'K{i}' for i in range(n)],
        'sale_year': [2010] * n,
        'n_dwellings': [1.0] * n,
        'n_dwellings_source': ['fldor'] * n,
        'year_built': [1990.0] * n,
        'property_match_type': ['no_panel'] * n,
        'at_sale_tax_year': [np.nan] * n,
        'at_sale_living_area_sqft': [np.nan] * n,
        'at_sale_n_buildings': [np.nan] * n,
        'sale_vacant': ['Improved property'] * n,
    }
    base.update(columns)
    return pd.DataFrame(base, index=pd.Index([f't{i}' for i in range(n)], name='tid'))


def _run(frame, **params) -> pd.DataFrame:
    state = CurateState(
        recipe={},
        entity_recipe={},
        admin_id=AdminId(COUNTY),
        verbose=False,
        timer=None,
        curated=frame.copy(),
    )
    return decide_dwellings_at_sale(state, **params).curated


def _row(out, i):
    tid = f't{i}'
    return (
        out.loc[tid, 'at_sale_n_dwellings'],
        out.loc[tid, 'at_sale_n_dwellings_source'],
        out.loc[tid, 'at_sale_n_dwellings_reason'],
    )


# Rule 1


def test_rule_1_reads_the_roll_the_join_chose(data_root):
    _write_panel([_roll('K0', 2010, 2.0), _roll('K1', 2011, 3.0)])
    frame = _sales(
        property_match_type=['exact', 'built_in_sale_year'],
        at_sale_tax_year=[2010.0, 2011.0],
    )
    out = _run(frame, **FLORIDA)
    assert _row(out, 0) == (2.0, 'fldor', 'stated_by_roll')
    assert _row(out, 1) == (3.0, 'imputed from next year (fldor)', 'stated_by_roll')


def test_rule_1_reads_a_count_the_sale_states_above_0():
    frame = _sales(n_units=[3.0, 0.0], source=['widor', 'widor'])
    frame['n_dwellings'] = [np.nan, np.nan]
    out = _run(frame, stated_count_column='n_units')
    assert _row(out, 0) == (3.0, 'widor', 'stated_by_sale')
    # RETR's 0 means "not stated": no count, not a stated 0.
    value, label, reason = _row(out, 1)
    assert pd.isna(value) and pd.isna(label) and reason == 'no_count'


# Rule 2


def test_rule_2_a_vacant_sale_is_0_whatever_stands_today():
    frame = _sales(sale_vacant=['Vacant land', 'V'], year_built=[2015.0, 1990.0])
    frame['n_dwellings'] = [1.0, 2.0]
    out = _run(frame, **{k: FLORIDA[k] for k in ('vacant_when', 'improved_when')})
    for i in (0, 1):
        assert _row(out, i) == (0.0, 'imputed from sale vacant', 'nothing_stood')


def test_rule_2_the_sale_year_roll_states_no_structure(data_root):
    _write_panel([_roll(f'K{i}', 2010, np.nan) for i in range(3)])
    frame = _sales(
        property_match_type=['exact'] * 3,
        at_sale_tax_year=[2010.0] * 3,
        at_sale_living_area_sqft=[0.0, 0.0, 1200.0],
        sale_vacant=[None, 'Improved property', None],
    )
    out = _run(frame, **FLORIDA)
    assert _row(out, 0) == (0.0, 'imputed from at sale n buildings', 'nothing_stood')
    # A sale marked improved, or a roll stating living area, is no
    # statement that nothing stood.
    assert _row(out, 1)[2] == 'assumed_unchanged'
    assert _row(out, 2)[2] == 'assumed_unchanged'


# Rules 3 to 6


def test_rule_3_built_after_the_sale_is_empty():
    out = _run(_sales(year_built=[2011.0, 2010.0]))
    value, label, reason = _row(out, 0)
    assert pd.isna(value) and pd.isna(label) and reason == 'built_after_sale'
    # Built in the sale year is not after it: whole years, strictly.
    assert _row(out, 1)[2] == 'assumed_unchanged'


def test_rule_4_a_later_roll_stating_another_count_empties(data_root):
    _write_panel(
        [_roll('K0', 2012, 1.0), _roll('K0', 2015, 3.0), _roll('K1', 2010, 4.0)]
    )
    frame = _sales(sale_year=[2010, 2010])
    out = _run(frame, **FLORIDA)
    value, _, reason = _row(out, 0)
    assert pd.isna(value) and reason == 'changed_after_sale'
    # A roll of the sale's own year is not after it.
    assert _row(out, 1) == (
        1.0,
        'imputed from current value (fldor)',
        'assumed_unchanged',
    )


def test_rule_5_takes_the_nearest_later_roll_then_today(data_root):
    _write_panel(
        [
            _roll('K0', 2009, 5.0),
            _roll('K0', 2012, 1.0),
            _roll('K0', 2014, 1.0),
            _roll('K1', 2013, np.nan),
        ]
    )
    frame = _sales(n_dwellings=[1.0, 1.0], n_dwellings_source=['fldor', None])
    out = _run(frame, **FLORIDA)
    assert _row(out, 0) == (
        1.0,
        'imputed from different year (fldor)',
        'assumed_unchanged',
    )
    assert _row(out, 1) == (1.0, 'imputed from current value', 'assumed_unchanged')


def test_rule_5_off_leaves_no_count():
    out = _run(_sales(year_built=[1990.0]), assume_unchanged=False)
    value, label, reason = _row(out, 0)
    assert pd.isna(value) and pd.isna(label) and reason == 'no_count'


def test_rule_6_no_count_at_all():
    frame = _sales(year_built=[np.nan])
    frame['n_dwellings'] = [np.nan]
    value, label, reason = _row(_run(frame), 0)
    assert pd.isna(value) and pd.isna(label) and reason == 'no_count'


# The order of the rules, and what is never changed


def test_the_first_rule_that_holds_decides(data_root):
    _write_panel([_roll('K0', 2010, 2.0), _roll('K2', 2015, 7.0)])
    frame = _sales(
        # 0: stated by the roll and vacant: the roll's count.
        # 1: vacant and built after: 0.
        # 2: built after and a later roll states another count.
        # 3: stated by the sale and vacant: the sale's count.
        property_match_type=['exact', 'no_key', 'not_in_panel', 'no_key'],
        at_sale_tax_year=[2010.0, np.nan, np.nan, np.nan],
        sale_vacant=['Vacant land', 'Vacant land', 'Improved property', 'V'],
        year_built=[1990.0, 2012.0, 2012.0, 1990.0],
        n_units=[np.nan, np.nan, np.nan, 2.0],
        source=['fldor'] * 4,
    )
    out = _run(frame, stated_count_column='n_units', **FLORIDA)
    reasons = out['at_sale_n_dwellings_reason'].tolist()
    assert reasons == [
        'stated_by_roll',
        'nothing_stood',
        'built_after_sale',
        'stated_by_sale',
    ]
    assert out['at_sale_n_dwellings'].tolist()[:2] == [2.0, 0.0]


def test_a_stated_cell_is_never_overwritten():
    frame = _sales(sale_vacant=['Vacant land', 'Vacant land'], year_built=[2015.0] * 2)
    frame['at_sale_n_dwellings'] = [4.0, 4.0]
    frame['at_sale_n_dwellings_source'] = ['massgis', 'imputed from different year (x)']
    out = _run(frame, **{k: FLORIDA[k] for k in ('vacant_when', 'improved_when')})
    assert _row(out, 0) == (4.0, 'massgis', 'stated_by_roll')
    # An imputed cell is no statement: the rules decide it.
    assert _row(out, 1) == (0.0, 'imputed from sale vacant', 'nothing_stood')


def test_every_row_has_a_reason_from_the_fixed_list(data_root):
    _write_panel([_roll('K0', 2010, 1.0), _roll('K1', 2014, 3.0)])
    frame = _sales(
        property_match_type=['exact', 'no_key', 'no_key', 'no_key', 'no_key'],
        at_sale_tax_year=[2010.0] + [np.nan] * 4,
        sale_vacant=['Improved property', None, 'V', None, None],
        year_built=[1990.0, 1990.0, 1990.0, 2020.0, np.nan],
    )
    frame.loc['t4', 'n_dwellings'] = np.nan
    out = _run(frame, **FLORIDA)
    reasons = out['at_sale_n_dwellings_reason']
    assert reasons.notna().all()
    assert set(reasons) <= set(AT_SALE_DWELLING_REASONS)
    assert len(AT_SALE_DWELLING_REASONS) == 7


def test_rules_1_and_2_use_no_value_dated_after_the_sale(data_root):
    # Changing today's count, today's year built or a later roll
    # leaves every row decided by rules 1 and 2 as it was.
    frame = _sales(
        property_match_type=['exact', 'no_key', 'exact', 'no_key'],
        at_sale_tax_year=[2010.0, np.nan, 2010.0, np.nan],
        sale_vacant=['Improved property', 'Vacant land', None, None],
        n_units=[np.nan, np.nan, np.nan, 2.0],
        source=['fldor'] * 4,
    )
    params = dict(FLORIDA, stated_count_column='n_units')
    _write_panel([_roll('K0', 2010, 2.0), _roll('K2', 2010, np.nan)])
    first = _run(frame, **params)
    early = first['at_sale_n_dwellings_reason'].isin(
        ['stated_by_roll', 'stated_by_sale', 'nothing_stood']
    )
    assert early.all()
    _write_panel(
        [
            _roll('K0', 2010, 2.0),
            _roll('K2', 2010, np.nan),
            *(_roll(f'K{i}', 2016, 9.0) for i in range(4)),
        ]
    )
    later = frame.assign(n_dwellings=[6.0] * 4, year_built=[2014.0] * 4)
    second = _run(later, **params)
    columns = [
        'at_sale_n_dwellings',
        'at_sale_n_dwellings_source',
        'at_sale_n_dwellings_reason',
    ]
    pd.testing.assert_frame_equal(first[columns], second[columns])


def test_the_labels_read_back(data_root):
    _write_panel([_roll('K1', 2010, 2.0), _roll('K2', 2013, 1.0)])
    frame = _sales(
        sale_vacant=['V', 'Improved property', 'Improved property', None],
        property_match_type=['no_key', 'built_in_sale_year', 'no_key', 'no_key'],
        at_sale_tax_year=[np.nan, 2010.0, np.nan, np.nan],
        sale_year=[2010, 2009, 2010, 2010],
    )
    out = _run(frame, **FLORIDA)
    labels = out['at_sale_n_dwellings_source'].map(read_label)
    assert labels['t0'].methods == ('column_rule',)
    assert labels['t0'].columns == ('sale vacant',)
    assert labels['t1'].methods == ('next_year',)
    assert labels['t1'].sources == ('fldor',)
    assert labels['t2'].methods == ('other_year',)
    assert labels['t2'].sources == ('fldor',)
    assert labels['t3'].methods == ('current_value',)
    assert labels['t3'].sources == ('fldor',)
    assert all(label.imputed for label in labels)


# The recipes


def _pipeline(admin_id):
    recipe, _ = apply_recipe_patches(
        get_recipe_by_id('US_transaction-openplaces-2026'), AdminId(admin_id)
    )
    return recipe['pipeline']


def test_the_florida_passes_no_longer_write_the_count():
    pipeline = _pipeline('US-FL-LA')
    names = [step['step'] for step in pipeline]
    decide = names.index('decide_dwellings_at_sale')
    passes = [
        (i, step)
        for i, step in enumerate(pipeline)
        if step['step'] in ('join_temporal_snapshot', 'take_next_roll_when_built')
    ]
    assert len(passes) == 3
    for i, step in passes:
        assert i < decide
        assert 'n_dwellings' not in step['columns']
        assert 'n_buildings' in step['columns']
    step = pipeline[decide]
    assert step['recipe_id'] == PANEL
    assert step['vacant_when']['column'] == 'sale_vacant'


@pytest.mark.parametrize(
    ('admin_id', 'expected'),
    [
        ('US-WI-DA', {'stated_count_column': 'n_units'}),
        (
            'US-NC-PIT',
            {'vacant_when': {'column': 'conveyance_type', 'equals': 'SLTYLND'}},
        ),
        ('US-MA-SOM', {'assume_unchanged': False}),
        ('US-TX-GAL', {}),
    ],
)
def test_each_state_names_its_own_statements(admin_id, expected):
    (step,) = [
        s for s in _pipeline(admin_id) if s['step'] == 'decide_dwellings_at_sale'
    ]
    params = {k: v for k, v in step.items() if k != 'step'}
    for key, value in expected.items():
        assert params[key] == value
    if not expected:
        assert params == {}


def test_delivery_lists_the_count_and_reason():
    # The count's _source sidecar ships with it automatically; the
    # recipe may not name it (export_delivery refuses a duplicate).
    recipe = get_recipe_by_id('US_transaction-openplaces-2026')
    columns, _ = share_columns(recipe)
    assert 'at_sale_n_dwellings' in columns
    assert 'at_sale_n_dwellings_reason' in columns
    assert 'at_sale_n_dwellings_source' not in columns


def test_delivery_withholds_a_restricted_count_and_its_reason():
    restricted, open_unit = 'US-NC-AL', 'US-NC-BB'
    roll = {
        'source_id': 'closedroll',
        'recipe_id': f'{restricted}_property-closedroll-2026',
        'license': 'fabricated: no redistribution',
        'terms_url': 'https://example.org/terms',
        'reasons': ['redistribution restricted'],
        'entity_type': 'property',
        'admin_id': restricted,
        'attributes': ['n_dwellings', 'year_built'],
        'layer_source': False,
        'via_entities': [],
    }
    sales = pd.DataFrame(
        {
            'admin3_id': [restricted, open_unit],
            'n_dwellings': [1.0, 1.0],
            'n_dwellings_source': ['closedroll', 'openroll'],
            'at_sale_n_dwellings': [1.0, 1.0],
            'at_sale_n_dwellings_source': [
                'imputed from current value (closedroll)',
                'imputed from current value (openroll)',
            ],
            'at_sale_n_dwellings_reason': ['assumed_unchanged'] * 2,
        },
        index=pd.Index(['t1', 't2'], name='transaction_id'),
    )
    derived = share_derived_from(get_recipe_by_id('US_transaction-openplaces-2026'))
    out, _ = withhold(
        sales,
        [roll],
        'admin3_id',
        {'closedroll', 'openroll'},
        supplied={},
        derived_from=derived,
    )
    assert out['at_sale_n_dwellings'].isna().tolist() == [True, False]
    assert out['at_sale_n_dwellings_source'].tolist()[0] == WITHHELD
    assert out['at_sale_n_dwellings_reason'].isna().tolist() == [True, False]
