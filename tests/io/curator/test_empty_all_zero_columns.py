"""A value a source states as 0 on every row of a unit is "not recorded".

Fabricated lots. The rule reads one source group at a time, so a
county layer of zeros beside a roll with real values loses its zeros
and the roll keeps its own.
"""

import numpy as np
import pandas as pd
import pytest

from openplaces.io.curator.reconcilers import empty_all_zero_columns


class _State:
    def __init__(self, curated):
        self.curated = curated
        self.verbose = False


def _state(values, sources=None):
    data = {'land_value_assessed': values}
    if sources is not None:
        data['land_value_assessed_source'] = sources
    return _State(pd.DataFrame(data))


def test_a_column_of_zeros_is_emptied_with_its_label():
    state = _state([0.0] * 60 + [np.nan] * 5, ['srca'] * 60 + [None] * 5)
    out = empty_all_zero_columns(state, columns='land_value_assessed').curated
    assert out['land_value_assessed'].isna().all()
    assert out['land_value_assessed_source'].isna().all()


def test_a_column_with_one_value_above_zero_keeps_its_zeros():
    state = _state([0.0] * 60 + [5000.0], ['srca'] * 61)
    out = empty_all_zero_columns(state, columns='land_value_assessed').curated
    assert out['land_value_assessed'].eq(0).sum() == 60
    assert out['land_value_assessed_source'].notna().all()


def test_each_source_group_is_read_alone():
    values = [0.0] * 60 + [0.0, 7000.0, 9000.0]
    sources = ['srca'] * 60 + ['srcb'] * 3
    out = empty_all_zero_columns(
        _state(values, sources), columns='land_value_assessed'
    ).curated
    assert out['land_value_assessed'].iloc[:60].isna().all()
    assert out['land_value_assessed'].iloc[60:].tolist() == [0.0, 7000.0, 9000.0]
    assert out['land_value_assessed_source'].iloc[60:].tolist() == ['srcb'] * 3


def test_a_few_zeros_are_not_a_placeholder():
    state = _state([0.0] * 49, ['srca'] * 49)
    out = empty_all_zero_columns(state, columns='land_value_assessed').curated
    assert out['land_value_assessed'].eq(0).all()


def test_a_column_without_a_sidecar_is_read_whole():
    out = empty_all_zero_columns(
        _state([0.0] * 50), columns=['land_value_assessed', 'not_there']
    ).curated
    assert out['land_value_assessed'].isna().all()


def test_min_rows_below_one_is_refused():
    with pytest.raises(ValueError, match='min_rows'):
        empty_all_zero_columns(_state([0.0]), columns='land_value_assessed', min_rows=0)
