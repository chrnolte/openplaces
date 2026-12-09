"""The transformation types that write a value on one basis per row.

`copy_where` copies a column only on rows where a condition on another
holds; `scale_by_ratio` multiplies a column by a per-row ratio of two
others. All values are fabricated.
"""

import numpy as np
import pandas as pd
import pytest

from openplaces.io.transform import apply_transformation


def _copy(df, where, silent=True):
    config = {
        'type': 'copy_where',
        'input': 'value',
        'where': where,
        'output': 'copied',
    }
    return apply_transformation(df.copy(), config, silent=silent)['copied']


def test_copy_where_equals_copies_only_matching_rows():
    df = pd.DataFrame(
        {'value': [100.0, 200.0, 300.0, 400.0], 'flag': [0, 5, np.nan, 0]}
    )
    out = _copy(df, {'column': 'flag', 'equals': 0})
    assert out.tolist()[0] == 100.0
    assert out.tolist()[3] == 400.0
    assert out.iloc[[1, 2]].isna().all()


def test_copy_where_equals_compares_numbers_with_text():
    df = pd.DataFrame({'value': [1.0, 2.0, 3.0], 'flag': ['0', '7', None]})
    out = _copy(df, {'column': 'flag', 'equals': 0})
    assert out.iloc[0] == 1.0
    assert out.iloc[1:].isna().all()


def test_copy_where_not_equals_skips_missing_condition():
    df = pd.DataFrame({'value': [1.0, 2.0, 3.0], 'flag': [0, 9, np.nan]})
    out = _copy(df, {'column': 'flag', 'not_equals': 0})
    assert out.isna().tolist() == [True, False, True]


def test_copy_where_not_startswith_excludes_prefixes_and_missing():
    df = pd.DataFrame(
        {
            'value': [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            'code': ['101', '601', '712', ' 805', None, '0601'],
        }
    )
    where = {'column': 'code', 'not_startswith': ['6', '7', '8', '06']}
    out = _copy(df, where)
    assert out.iloc[0] == 10.0
    assert out.iloc[1:].isna().all()


def test_copy_where_startswith_accepts_a_string():
    df = pd.DataFrame({'value': [1.0, 2.0], 'code': ['A1', 'B1']})
    out = _copy(df, {'column': 'code', 'startswith': 'A'})
    assert out.iloc[0] == 1.0
    assert pd.isna(out.iloc[1])


def test_copy_where_missing_and_at_least_combine_in_a_list():
    df = pd.DataFrame(
        {
            'value': [1.0, 2.0, 3.0, 4.0, 5.0],
            'flag': [np.nan, 5.0, np.nan, np.nan, np.nan],
            'year': [2025, 2025, 2008, None, 2009],
        }
    )
    where = [
        {'column': 'flag', 'missing': True},
        {'column': 'year', 'at_least': 2009},
    ]
    out = _copy(df, where)
    assert out.isna().tolist() == [False, True, True, True, False]


def test_copy_where_missing_counts_blank_text_and_needs_the_column():
    df = pd.DataFrame({'value': [1.0, 2.0, 3.0], 'flag': ['', ' ', 'x']})
    out = _copy(df, {'column': 'flag', 'missing': True})
    assert out.isna().tolist() == [False, False, True]
    # An absent field states nothing, so no row qualifies.
    out = _copy(df, {'column': 'absent', 'missing': True})
    assert out.isna().all()
    with pytest.raises(RuntimeError, match='missing: true'):
        _copy(df, {'column': 'flag', 'missing': False})


def test_copy_where_in_matches_whole_cells_only():
    # A list of classes ('1,6') is not the class '1' or '6'.
    df = pd.DataFrame(
        {'value': [1.0, 2.0, 3.0, 4.0, 5.0], 'cls': ['1', '1,6', ' 6', '5M', None]}
    )
    out = _copy(df, {'column': 'cls', 'in': ['1', '2', '3', '6', '7']})
    assert out.isna().tolist() == [False, True, False, True, True]


def test_copy_where_reads_a_categorical_or_numeric_code():
    df = pd.DataFrame(
        {'value': [1.0, 2.0, 3.0], 'code': pd.Categorical(['101', '701', '340'])}
    )
    out = _copy(df, {'column': 'code', 'not_startswith': ['7']})
    assert out.isna().tolist() == [False, True, False]
    df['code'] = [101, 701, 340]
    out = _copy(df, {'column': 'code', 'not_startswith': ['7']})
    assert out.isna().tolist() == [False, True, False]


def test_copy_where_absent_condition_column_writes_nothing():
    df = pd.DataFrame({'value': [1.0, 2.0]})
    with pytest.warns(UserWarning, match='condition column'):
        out = _copy(df, {'column': 'flag', 'equals': 0}, silent=False)
    assert out.isna().all()


def test_copy_where_needs_exactly_one_test():
    df = pd.DataFrame({'value': [1.0], 'flag': [0]})
    with pytest.raises(RuntimeError, match='exactly one'):
        _copy(df, {'column': 'flag', 'equals': 0, 'startswith': '0'})


def _scale(df):
    config = {
        'type': 'scale_by_ratio',
        'input': 'part',
        'numerator': 'num',
        'denominator': 'den',
        'output': 'scaled',
    }
    return apply_transformation(df.copy(), config, silent=True)['scaled']


def test_scale_by_ratio_multiplies_by_the_row_ratio():
    df = pd.DataFrame(
        {'part': [50.0, 30.0], 'num': [200.0, 90.0], 'den': [100.0, 60.0]}
    )
    out = _scale(df)
    assert out.tolist() == pytest.approx([100.0, 45.0])


def test_scale_by_ratio_writes_nothing_without_a_usable_ratio():
    df = pd.DataFrame(
        {
            'part': [50.0, 50.0, 50.0, 50.0, np.nan],
            'num': [np.nan, 200.0, 200.0, 200.0, 200.0],
            'den': [100.0, 0.0, -5.0, np.nan, 100.0],
        }
    )
    out = _scale(df)
    assert out.isna().all()
    assert not np.isinf(out.fillna(0)).any()


def test_scale_by_ratio_reads_text_as_numbers():
    df = pd.DataFrame({'part': ['10'], 'num': ['30'], 'den': ['15']})
    assert _scale(df).iloc[0] == pytest.approx(20.0)
