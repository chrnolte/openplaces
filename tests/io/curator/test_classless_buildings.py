"""An empty class says why, and a standing check counts the reasons.

Every label, class and source id below is fabricated.
"""

import pandas as pd
import pytest

from openplaces.core.schema import AdminId
from openplaces.io.curator import CurateState, classless

CLASS = 'occupancy_type'


def _state(curated):
    return CurateState(
        recipe={'entity': {'entity_type': 'building'}},
        entity_recipe={},
        admin_id=AdminId('US', 'XX', 'YY'),
        verbose=False,
        timer=None,
        curated=curated,
    )


def _record(curated):
    return classless.record_classless_reasons(_state(curated)).curated


def test_each_empty_class_states_one_of_three_reasons():
    out = _record(
        pd.DataFrame(
            {
                CLASS: [None, None, None, None, 'Single-Family'],
                'occupancy_type_source': [None, None, None, None, 'nsi'],
                'tax_class_label_parcel': ['ZZ LABEL', 'QQ VACANT', ' ', None, 'X'],
                'occupancy_group_tax_source': [
                    None,
                    'srca+names no class',
                    None,
                    None,
                    'srca+keywords',
                ],
            }
        )
    )
    assert out['occupancy_type_source'].tolist() == [
        'label not read',
        'label names no class',
        'no label',
        'no label',
        'nsi',
    ]


def test_a_label_an_earlier_step_left_is_kept():
    out = _record(
        pd.DataFrame(
            {
                CLASS: [None],
                'occupancy_type_source': ['srcb'],
                'tax_class_label_parcel': ['ZZ LABEL'],
            }
        )
    )
    assert out['occupancy_type_source'].tolist() == ['srcb+label not read']


def test_without_a_label_column_every_empty_class_has_no_label():
    out = _record(pd.DataFrame({CLASS: [None, 'Secondary']}))
    assert out['occupancy_type_source'].iloc[0] == 'no label'
    assert pd.isna(out['occupancy_type_source'].iloc[1])


def _frame(n_buildings, n_not_read, n_stop=0, n_none=0):
    reasons = (
        ['label not read'] * n_not_read
        + ['label names no class'] * n_stop
        + ['no label'] * n_none
    )
    n_classed = n_buildings - len(reasons)
    return pd.DataFrame(
        {
            CLASS: [None] * len(reasons) + ['Single-Family'] * n_classed,
            'occupancy_type_source': reasons + ['nsi'] * n_classed,
        }
    )


def test_counts_by_reason():
    counts = classless.count_classless_buildings(_frame(200, 1, 3, 5))
    assert counts['n_buildings'] == 200
    assert counts['n_classless'] == 9
    assert counts['label not read'] == 1
    assert counts['label names no class'] == 3
    assert counts['no label'] == 5
    assert counts['n_classless_no_reason'] == 0


@pytest.mark.parametrize(
    ('n_not_read', 'fails'),
    [(10, False), (11, True)],
    ids=['at the limit', 'above it'],
)
def test_the_unit_fails_above_one_percent_unread(n_not_read, fails):
    # 10 of 1,000 is exactly 1% and passes; 11 is above it.
    counts = classless.count_classless_buildings(_frame(1000, n_not_read))
    assert counts['fails'] is fails


def test_other_reasons_never_fail_a_unit():
    counts = classless.count_classless_buildings(_frame(100, 0, 40, 40))
    assert counts['fails'] is False


def test_a_unit_with_no_buildings_passes():
    empty = pd.DataFrame({CLASS: pd.Series([], dtype=object)})
    counts = classless.count_classless_buildings(empty)
    assert counts['n_buildings'] == 0
    assert counts['fails'] is False
    assert classless.count_classless_buildings(None)['fails'] is False


def test_the_report_is_written_and_changes_no_column(tmp_path, monkeypatch):
    import openplaces.path

    target = tmp_path / 'cache' / 'classless-buildings.csv'
    monkeypatch.setattr(openplaces.path, 'cache_path', lambda *a, **k: target)
    curated = _frame(50, 2, 1)
    before = curated.copy()
    state = classless.report_classless_buildings(_state(curated))
    pd.testing.assert_frame_equal(state.curated, before)
    report = pd.read_csv(target)
    assert report.loc[0, 'admin_id'] == 'US-XX-YY'
    assert report.loc[0, 'label not read'] == 2
    assert bool(report.loc[0, 'fails']) is True
    assert state.metadata['classless_buildings']['n_classless'] == 3
