"""The steps of the occupancy and dwelling chain declare their columns.

plans/occupancy-and-dwellings-one-decider.md, O1. A step decides a
column only where it rebuilds every row of it; a step that keeps rows
it does not claim writes. Every id, class and count below is
fabricated.
"""

from __future__ import annotations

import pandas as pd

from openplaces.core.schema import AdminId
from openplaces.io.curator import CurateState
from openplaces.io.curator.estimators.manufactured_homes import (
    flag_manufactured_home_communities,
)
from openplaces.io.curator.imputers import (
    impute_from_group_statistic,
    impute_n_dwellings,
)
from openplaces.io.curator.indicators import indicator_columns
from openplaces.io.curator.land_use import classify_land_use
from openplaces.io.curator.reconcilers import resolve_by_vote
from openplaces.io.steps import resolve_step_columns, undeclared_new_columns

DECISIONS = [
    {
        'class': 'Multi-Family',
        'indicators': [
            {'type': 'numeric_at_least', 'column': 'count_a', 'min': 2},
            {
                'type': 'any_of',
                'indicators': [
                    {'type': 'equals', 'column': 'kind_b', 'value': 'not_a_column'},
                    {
                        'type': 'value_share_below',
                        'value': 'part_c',
                        'total': ['part_c', 'part_d'],
                        'max_ratio': 0.5,
                    },
                ],
            },
        ],
        'require': [{'type': 'not_null', 'column': 'gate_e'}],
        'insufficient_alone': {
            'labels': ['shape'],
            'where': {'type': 'in_set', 'column': 'context_f', 'values': ['x']},
        },
    },
    {'class_column': 'earlier_g', 'indicators': [{'type': 'not_null', 'column': 'h'}]},
]


def _state(curated):
    return CurateState(
        recipe={},
        entity_recipe={},
        admin_id=AdminId('US', 'XX', 'YY'),
        verbose=False,
        timer=None,
        curated=curated,
    )


def test_indicator_columns_walks_nested_indicators_and_decisions():
    assert indicator_columns(DECISIONS) == [
        'count_a',
        'kind_b',
        'part_c',
        'part_d',
        'gate_e',
        'context_f',
        'earlier_g',
        'h',
    ]


def test_an_equals_value_is_a_literal_not_a_column():
    found = indicator_columns([{'type': 'equals', 'column': 'a', 'value': 'b'}])
    assert found == ['a']


def test_a_vote_that_rebuilds_its_target_decides_it_and_its_flag():
    params = {
        'target': 'class_z',
        'decisions': DECISIONS,
        'preserve_base': False,
        'flag_column': 'flag_y',
        'flag_class': 'Multi-Family',
        'review_column': 'review_x',
    }
    resolved = resolve_step_columns(resolve_by_vote, params)
    assert resolved.decides == {'class_z', 'flag_y'}
    assert {'class_z', 'class_z_source', 'flag_y', 'review_x'} <= resolved.writes
    assert {'class_z', 'count_a', 'gate_e', 'earlier_g'} <= resolved.reads


def test_a_vote_that_keeps_unclaimed_rows_only_writes():
    params = {'target': 'class_z', 'decisions': DECISIONS, 'base_output': 'before_w'}
    resolved = resolve_step_columns(resolve_by_vote, params)
    assert resolved.decides == frozenset()
    assert {'class_z', 'class_z_source', 'before_w'} <= resolved.writes


def test_a_vote_adds_no_column_it_does_not_declare():
    curated = pd.DataFrame({'count_a': [3, 1, None], 'gate_e': [1, 1, 1]})
    params = {
        'target': 'class_z',
        'decisions': DECISIONS[:1],
        'preserve_base': False,
        'base_output': 'before_w',
        'flag_column': 'flag_y',
        'flag_class': 'Multi-Family',
        'review_column': 'review_x',
    }
    before = list(curated.columns)
    out = resolve_by_vote(_state(curated.copy()), **params).curated
    assert out['class_z'].astype(object).tolist()[0] == 'Multi-Family'
    assert undeclared_new_columns(resolve_by_vote, params, before, out.columns) == []


#: A fabricated class vote in the shape of the building curate's
#: decider: a residual on one dwelling, a guard that withdraws a class
#: where no source states it, and height bands as a refinement.
_ONE_DECIDER = {
    'target': 'class_z',
    'base_column': 'sources_w',
    'decisions': [
        {
            'class': 'Multi-Family',
            'source': 'multi',
            'indicators': [{'type': 'numeric_at_least', 'column': 'count_a', 'min': 2}],
        },
        {
            'class': 'Manufactured Home',
            'source': 'shape',
            'indicators': [
                {
                    'type': 'numeric_at_least',
                    'column': 'long_b',
                    'min': 3,
                    'label': 'shape',
                }
            ],
        },
    ],
    'guards': [
        {
            'class': 'Single-Family',
            'require': [
                {'type': 'equals', 'column': 'class_z', 'value': 'Manufactured Home'},
                {'type': 'is_null', 'column': 'stated_c'},
            ],
            'indicators': [{'type': 'is_null', 'column': 'stated_c', 'label': 'guard'}],
        }
    ],
    'refine': {
        'base_output': 'before_v',
        'default_source': 'band',
        'decisions': [
            {
                'class': 'Low-Rise Multi-Family',
                'require': [
                    {'type': 'equals', 'column': 'before_v', 'value': 'Multi-Family'}
                ],
                'indicators': [
                    {'type': 'numeric_at_most', 'column': 'floors_d', 'max': 3}
                ],
            }
        ],
    },
}


def test_a_vote_with_a_base_column_decides_its_target():
    resolved = resolve_step_columns(resolve_by_vote, _ONE_DECIDER)
    assert resolved.decides == {'class_z'}
    assert {'sources_w', 'sources_w_source', 'stated_c', 'floors_d'} <= resolved.reads
    assert {'class_z', 'class_z_source', 'before_v'} <= resolved.writes


def test_the_decider_takes_the_sources_class_guards_and_bands_in_one_step():
    curated = pd.DataFrame(
        {
            'sources_w': ['Retail', 'Single-Family', 'Single-Family', None, 'Office'],
            'sources_w_source': ['fema', 'nsi', 'nsi', None, 'keyword'],
            'count_a': [None, 4, None, None, None],
            'long_b': [None, None, 4, 4, None],
            'stated_c': [None, None, None, 'roll', None],
            'floors_d': [None, 2, None, None, None],
        }
    )
    # A target written before the step is rebuilt, not kept.
    curated['class_z'] = 'stale'
    before = list(curated.columns)
    out = resolve_by_vote(_state(curated.copy()), **_ONE_DECIDER).curated
    assert out['class_z'].astype(object).tolist() == [
        'Retail',
        'Low-Rise Multi-Family',
        'Single-Family',
        'Manufactured Home',
        'Office',
    ]
    assert out['class_z_source'].astype(object).tolist() == [
        'fema',
        'multi+band',
        'guard',
        'shape',
        'keyword',
    ]
    # The evidence column stays as its sources left it.
    assert out['sources_w'].tolist() == curated['sources_w'].tolist()
    assert undeclared_new_columns(resolve_by_vote, _ONE_DECIDER, before, out) == []


def test_the_community_flag_decides_both_columns_it_writes():
    curated = pd.DataFrame(
        {
            'parcel_id': ['lot1'] * 5 + ['lot2'],
            'occupancy_type': ['Manufactured Home'] * 4
            + ['Secondary', 'Single-Family'],
        }
    )
    resolved = resolve_step_columns(flag_manufactured_home_communities, {})
    assert resolved.decides == {
        'manufactured_home_community',
        'n_manufactured_homes_per_parcel',
    }
    before = list(curated.columns)
    out = flag_manufactured_home_communities(_state(curated.copy())).curated
    assert out['manufactured_home_community'].tolist() == [True] * 5 + [False]
    assert (
        undeclared_new_columns(flag_manufactured_home_communities, {}, before, out)
        == []
    )


def test_fills_write_and_a_cohort_statistic_decides():
    fill = resolve_step_columns(impute_n_dwellings, {})
    assert fill.decides == frozenset()
    assert {'n_dwellings', 'n_dwellings_source'} == fill.writes
    assert 'occupancy_type_building_nsi' in fill.reads

    land_use = resolve_step_columns(
        classify_land_use,
        {
            'codes': [{'column': 'code_a', 'table': 'codes-b', 'recipe': 'r'}],
            'building_recipe_id': 'buildings-c',
        },
    )
    assert land_use.decides == {'land_use_class'}
    assert land_use.writes == {'land_use_class', 'land_use_class_source'}
    assert {'tax_class_text', 'code_a', 'building_style'} <= land_use.reads

    cohort = resolve_step_columns(
        impute_from_group_statistic,
        {'group_column': 'use_a', 'value_column': 'group_b', 'output': 'group_c'},
    )
    assert cohort.decides == {'group_c'}
    assert cohort.reads == {'use_a', 'group_b'}
