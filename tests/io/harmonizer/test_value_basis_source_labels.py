"""Harmonize labels a flagged value column as its source recipe asks.

A source recipe lists value columns whose basis it infers
(`basis_inferred`, ruling M42) and columns it derives from the row's
own stated values (`derived_columns`). Every writer of a source's
label (`union_spine_sources`, `resolve_spine`, `link_by_id`) marks
those columns the same way, and changes no value. The table and the
recipe are fabricated.
"""

import numpy as np
import pandas as pd

import openplaces.io.harmonizer as harmonizer
import openplaces.io.harmonizer.spine as spine_module
from openplaces.core.schema import AdminId
from openplaces.io.harmonizer import (
    HarmonizeState,
    _mark_source_label,
    _read_label_rules,
)
from openplaces.io.harmonizer.links.by_id import _link_attributes
from openplaces.io.harmonizer.links.combine import RowRule
from openplaces.io.harmonizer.links.own_layer import value_group_writes
from openplaces.io.harmonizer.links.roll_values import _coarser_than

RECIPE_ID = 'US-NC_property-fabroll-2026'
RECIPE = {
    'recipe_id': RECIPE_ID,
    'admin_id': 'US-NC',
    'basis_inferred': ['land_value_assessed'],
    'derived_columns': {'land_value_market': 'assessment_ratio'},
}


def _source_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            'parcel_id_local': ['A1', 'A2'],
            'land_value_assessed': [100.0, 200.0],
            'land_value_market': [250.0, np.nan],
            'total_value_market': [900.0, 800.0],
        }
    )


def _state() -> HarmonizeState:
    return HarmonizeState(
        recipe={'admin_id': AdminId('US')},
        admin_id=AdminId('US-NC-NH'),
        verbose=False,
        timer=None,
        spine=None,
    )


def _patch_recipe(monkeypatch):
    def fake(recipe_id, **_kwargs):
        if recipe_id == RECIPE_ID:
            return RECIPE
        raise OSError(f'Not found: {recipe_id}')

    monkeypatch.setattr(harmonizer, 'get_recipe_by_id', fake)


def test_rules_read_the_recipe_keys():
    rules = _read_label_rules(RECIPE)
    assert rules.basis_inferred == ('land_value_assessed',)
    assert rules.derived == {'land_value_market': 'assessment_ratio'}
    assert rules.columns == ['land_value_assessed', 'land_value_market']
    assert _read_label_rules({'columns': {}}).columns == []


def test_marking_leaves_other_columns_and_missing_labels():
    rules = _read_label_rules(RECIPE)
    assert _mark_source_label(rules, 'total_value_market', 'fabroll') == 'fabroll'
    labels = pd.Series(['fabroll', None, 'not_on_roll'])
    marked = _mark_source_label(rules, 'land_value_assessed', labels)
    assert marked.tolist()[0] == 'fabroll (basis inferred)'
    assert pd.isna(marked.tolist()[1])
    assert marked.tolist()[2] == 'not_on_roll'


def test_union_spine_sources_labels_flagged_columns(monkeypatch):
    _patch_recipe(monkeypatch)
    table = _source_table()
    monkeypatch.setattr(spine_module, 'get_entities', lambda *a, **k: table.copy())

    state = spine_module.union_spine_sources(
        _state(),
        sources=[
            {'auto_discover': False},
            {'recipe_id': RECIPE_ID, 'label': 'fabroll'},
        ],
    )

    spine = state.spine
    assert spine['source'].tolist() == ['fabroll', 'fabroll']
    assert spine['land_value_assessed_source'].tolist() == [
        'fabroll (basis inferred)',
        'fabroll (basis inferred)',
    ]
    derived = spine['land_value_market_source']
    assert derived.iloc[0] == 'imputed from assessment ratio (fabroll)'
    assert pd.isna(derived.iloc[1])
    # An unflagged column keeps the convention: no sidecar.
    assert 'total_value_market_source' not in spine.columns
    # No value changes.
    pd.testing.assert_series_equal(
        spine['land_value_market'], table['land_value_market'], check_names=False
    )


def test_link_by_id_labels_flagged_columns(monkeypatch):
    _patch_recipe(monkeypatch)
    ref = _source_table()
    spine = pd.DataFrame({'parcel_id_local': ['A1', 'A2']}, index=['p1', 'p2'])
    skey = spine['parcel_id_local'].astype('string')
    rkey = ref['parcel_id_local'].astype('string')

    _link_attributes(
        _state(),
        spine,
        skey,
        rkey,
        ref,
        recipe_id=RECIPE_ID,
        spine_key='parcel_id_local',
        ref_key='parcel_id_local',
        columns=['land_value_assessed', 'land_value_market', 'total_value_market'],
        suffix=None,
        track_provenance='all',
        fill_only=False,
    )

    assert spine['land_value_assessed_source'].tolist() == [
        'fabroll (basis inferred)',
        'fabroll (basis inferred)',
    ]
    assert spine.loc['p1', 'land_value_market_source'] == (
        'imputed from assessment ratio (fabroll)'
    )
    assert pd.isna(spine.loc['p2', 'land_value_market_source'])
    assert spine['total_value_market_source'].tolist() == ['fabroll', 'fabroll']
    assert spine['land_value_assessed'].tolist() == [100.0, 200.0]


ROW_RECIPE_ID = 'US-FL_property-fabrows-2026'
ROW_RECIPE = {
    'recipe_id': ROW_RECIPE_ID,
    'admin_id': 'US-FL',
    'derived_columns': {
        'land_value_market': {
            'method': 'classified_use',
            'where': [{'column': 'land_value_use', 'at_least': 0}],
        },
    },
}


def _row_table() -> pd.DataFrame:
    # Row A1 has classified land, so its market land is derived; A2
    # states market land; A3 states none.
    return pd.DataFrame(
        {
            'parcel_id_local': ['A1', 'A2', 'A3'],
            'land_value_market': [410.0, 100.0, np.nan],
            'land_value_use': [20.0, np.nan, np.nan],
        }
    )


def test_rules_read_a_row_condition():
    rules = _read_label_rules(ROW_RECIPE)
    assert rules.derived == {'land_value_market': 'classified_use'}
    assert rules.derived_where == {
        'land_value_market': [{'column': 'land_value_use', 'at_least': 0}]
    }
    # Without the rows, a label claims no derivation.
    assert _mark_source_label(rules, 'land_value_market', 'fabrows') == 'fabrows'


def test_union_spine_sources_labels_only_the_derived_rows(monkeypatch):
    table = _row_table()

    def fake(recipe_id, **_kwargs):
        if recipe_id == ROW_RECIPE_ID:
            return ROW_RECIPE
        raise OSError(f'Not found: {recipe_id}')

    monkeypatch.setattr(harmonizer, 'get_recipe_by_id', fake)
    monkeypatch.setattr(spine_module, 'get_entities', lambda *a, **k: table.copy())

    state = spine_module.union_spine_sources(
        _state(),
        sources=[
            {'auto_discover': False},
            {'recipe_id': ROW_RECIPE_ID, 'label': 'fabrows'},
        ],
    )

    labels = state.spine['land_value_market_source']
    assert labels.iloc[0] == 'imputed from classified use value (fabrows)'
    # A stated cell is the row source's own and carries no label.
    assert pd.isna(labels.iloc[1])
    assert pd.isna(labels.iloc[2])


def test_link_by_id_labels_only_the_derived_rows(monkeypatch):
    def fake(recipe_id, **_kwargs):
        if recipe_id == ROW_RECIPE_ID:
            return ROW_RECIPE
        raise OSError(f'Not found: {recipe_id}')

    monkeypatch.setattr(harmonizer, 'get_recipe_by_id', fake)
    ref = _row_table()
    spine = pd.DataFrame({'parcel_id_local': ['A2', 'A1']}, index=['p2', 'p1'])

    _link_attributes(
        _state(),
        spine,
        spine['parcel_id_local'].astype('string'),
        ref['parcel_id_local'].astype('string'),
        ref,
        recipe_id=ROW_RECIPE_ID,
        spine_key='parcel_id_local',
        ref_key='parcel_id_local',
        columns=['land_value_market'],
        suffix=None,
        track_provenance='all',
        fill_only=False,
    )

    assert spine.loc['p1', 'land_value_market_source'] == (
        'imputed from classified use value (fabrows)'
    )
    assert spine.loc['p2', 'land_value_market_source'] == 'fabrows'
    assert spine['land_value_market'].tolist() == [100.0, 410.0]


def test_a_layers_own_derived_value_stands_on_the_lots_it_draws():
    derived = 'imputed from assessment ratio (fabroll)'
    spine = pd.DataFrame(
        {
            'geometry_source': ['fabroll', 'fabroll'],
            'land_value_market': [250.0, np.nan],
            'land_value_market_source': [derived, None],
            'total_value_market': [900.0, 800.0],
            'total_value_market_source': ['fabroll', 'fabroll'],
        },
        index=['p1', 'p2'],
    )
    rule = RowRule(
        overwrite=pd.Series(True, index=spine.index),
        fill=pd.Series(False, index=spine.index),
        values=('land_value_market', 'total_value_market'),
    )
    incoming = {
        'land_value_market': pd.Series([250.0, np.nan], index=spine.index),
        'total_value_market': pd.Series([900.0, 800.0], index=spine.index),
    }

    def land(marked):
        writes = value_group_writes(
            spine,
            rule,
            incoming,
            'fabroll',
            protected={'land_value_market'},
            marked=marked,
        )
        return writes['land_value_market'][0]

    assert land({'land_value_market': derived}).tolist()[0] == 250.0
    # Read as another source's, the layer's own join emptied it.
    assert pd.isna(land(None).tolist()[0])


def test_not_on_roll_reads_the_source_before_the_bracket():
    labels = pd.Series(
        [
            'statewide (basis inferred)',
            'imputed from assessment ratio (statewide)',
            'county (basis inferred)',
        ]
    )
    scopes = {'statewide': 2, 'county': 3}
    assert _coarser_than(labels, scopes, 3).tolist() == [True, True, False]
