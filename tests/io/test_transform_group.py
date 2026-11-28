"""The `group` transformation: one value chosen across a key's rows."""

import pandas as pd
import pytest

from openplaces.io.transform import apply_transformation

STEP = {
    'type': 'group',
    'operation': 'weighted_mode',
    'inputs': ['kind', 'value'],
    'args': {'by': 'account'},
    'output': 'kind',
}


def _apply(rows):
    df = pd.DataFrame(rows, columns=['account', 'kind', 'value'])
    return apply_transformation(df, STEP, silent=True)['kind'].tolist()


def test_the_kind_holding_most_value_wins_over_the_first_row():
    # A complex listed clubhouse first: its apartments hold the value.
    out = _apply(
        [
            ['A', 'club', '200'],
            ['A', 'apartments', '900'],
            ['A', 'apartments', '800'],
            ['B', 'office', '50'],
        ]
    )
    assert out == ['apartments', 'apartments', 'apartments', 'office']


def test_weights_sum_per_kind_before_comparing():
    out = _apply(
        [
            ['A', 'warehouse', '400'],
            ['A', 'office', '300'],
            ['A', 'office', '300'],
        ]
    )
    assert set(out) == {'office'}


def test_no_weight_counts_each_row_once_and_ties_keep_file_order():
    assert set(_apply([['A', 'x', None], ['A', 'y', ''], ['A', 'y', None]])) == {'y'}
    assert set(_apply([['A', 'x', '5'], ['A', 'y', '5']])) == {'x'}


def test_a_row_without_a_kind_gets_its_group_value_and_no_key_gets_none():
    out = _apply([['A', None, '10'], ['A', 'shop', '1'], [None, 'shop', '9']])
    assert out[:2] == ['shop', 'shop']
    assert pd.isna(out[2])


def test_count_distinct_counts_records_not_rows_and_skips_rows_without_group():
    df = pd.DataFrame(
        {
            'record': ['r1', 'r1', 'r2', 'r3', 'r4'],
            'project': ['P', 'P', 'P', 'Q', None],
        }
    )
    step = {
        'type': 'group',
        'operation': 'count_distinct',
        'inputs': ['record'],
        'args': {'by': 'project'},
        'output': 'n_records_per_project',
    }
    out = apply_transformation(df, step, silent=True)['n_records_per_project']
    assert out.iloc[:4].tolist() == [2, 2, 2, 1]
    assert pd.isna(out.iloc[4])


def test_count_distinct_gives_none_to_a_catch_all_value_only_when_whole():
    df = pd.DataFrame(
        {
            'record': ['r1', 'r2', 'r3', 'r4'],
            'project': ['No Group', 'No Group', 'No Group;P', 'P'],
        }
    )
    step = {
        'type': 'group',
        'operation': 'count_distinct',
        'inputs': ['record'],
        'args': {'by': 'project', 'no_group': ['No Group']},
        'output': 'n',
    }
    out = apply_transformation(df, step, silent=True)['n']
    assert out.iloc[:2].isna().all()
    # A list cell naming the catch-all is its own group, as written.
    assert out.iloc[2:].tolist() == [1, 1]


def test_unknown_group_operation_raises():
    df = pd.DataFrame({'account': ['A'], 'kind': ['x'], 'value': [1]})
    with pytest.raises(RuntimeError, match='Unknown group operation'):
        apply_transformation(df, {**STEP, 'operation': 'median'}, silent=True)
