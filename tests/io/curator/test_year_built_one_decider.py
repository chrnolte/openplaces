"""One deciding step for a building's year built, and the checks around it.

Rule 1: NSI's block median is no lane of the building's `year_built`;
it stays on the row as an input of the delivery imputation. Rule 2:
where several records meet on one building, the earliest stated year
wins, never a mean, in curate only. Rule 3 (interim): one named range,
shared by the building pick and the lot and sale reductions. All rows
are fabricated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from openplaces.core.attribute_registry import (
    YEAR_BUILT_RANGE,
    resolve_valid_range,
)
from openplaces.core.schema import AdminId
from openplaces.io.curator import CurateState, aggregation
from openplaces.io.curator.reconcilers import pick_first_value
from openplaces.io.harmonizer.apportion import apportion_reference_values
from openplaces.recipe import get_recipe_by_id

BUILDING_CURATE = 'US_building-openplaces-2026'


def _state(curated: pd.DataFrame) -> CurateState:
    return CurateState(
        recipe={},
        entity_recipe={},
        admin_id=AdminId('US', 'XX', 'YY'),
        verbose=False,
        timer=None,
        curated=curated,
    )


def _pairs():
    # B1 sits on two lots, B2 on one; overlap areas are made up.
    return pd.DataFrame(
        [('B1', 'L1', 100.0), ('B1', 'L2', 50.0), ('B2', 'L2', 80.0)],
        columns=['bid', 'parcel_id', 'area_intersection_m2'],
    )


def _years():
    return pd.DataFrame({'year_built': [1950.0, 1981.0]}, index=pd.Index(['L1', 'L2']))


def test_apportion_keeps_the_mean_by_default():
    # Harmonize recipes call the default; their output must not move.
    out = apportion_reference_values(_pairs(), _years(), spine_id_col='bid')
    assert out.loc['B1', 'year_built'] == pytest.approx(1965.5)
    assert out.loc['B2', 'year_built'] == 1981.0


def test_apportion_takes_the_earliest_year_under_min():
    out = apportion_reference_values(
        _pairs(), _years(), spine_id_col='bid', year_built_rule='min'
    )
    assert out.loc['B1', 'year_built'] == 1950.0
    assert out.loc['B2', 'year_built'] == 1981.0


def test_apportion_reads_the_zero_placeholder_as_no_year():
    years = pd.DataFrame({'year_built': [0.0, 1981.0]}, index=pd.Index(['L1', 'L2']))
    out = apportion_reference_values(
        _pairs(), years, spine_id_col='bid', year_built_rule='min'
    )
    assert out.loc['B1', 'year_built'] == 1981.0


def test_apportion_refuses_an_unknown_rule():
    with pytest.raises(ValueError, match='year_built_rule'):
        apportion_reference_values(
            _pairs(), _years(), spine_id_col='bid', year_built_rule='median'
        )


def test_split_curated_values_asks_for_the_earliest_year():
    # The curate caller of the shared branch is the only one that
    # passes 'min'; harmonize keeps the default.
    import inspect

    from openplaces.io.curator import evidence

    source = inspect.getsource(evidence.split_curated_values)
    assert "year_built_rule='min'" in source


def test_named_range_resolves_and_an_unknown_name_raises():
    assert resolve_valid_range('YEAR_BUILT_RANGE') == (1500.0, 2035.0)
    assert resolve_valid_range([1, 2]) == (1.0, 2.0)
    assert YEAR_BUILT_RANGE == (1500, 2035)
    with pytest.raises(ValueError, match='NOT_A_RANGE'):
        resolve_valid_range('NOT_A_RANGE')


def test_pick_skips_placeholder_years_for_the_next_lane():
    # 999 and 8505 stand for "unknown" on two made-up rolls; the pick
    # passes them over for the NCDPS year, and a row with no year in
    # range in any lane stays empty.
    df = pd.DataFrame(
        {
            'year_built_parcel': [999.0, 1962.0, 8505.0, np.nan],
            'year_built_footprint_ncdps': [1971.0, 1940.0, 3000.0, 1988.0],
        }
    )
    out = pick_first_value(
        _state(df),
        priority={'year_built': ['year_built_parcel', 'year_built_footprint_ncdps']},
        valid_range={'year_built': 'YEAR_BUILT_RANGE'},
    ).curated
    assert out['year_built'].tolist()[:2] == [1971.0, 1962.0]
    assert pd.isna(out['year_built'].iloc[2])
    assert out['year_built'].iloc[3] == 1988.0


@pytest.fixture
def properties(monkeypatch):
    rows = pd.DataFrame(
        {
            'parcel_id_local': ['p1', 'p1', 'p2', 'p3'],
            'year_built': [999.0, 1950.0, 8505.0, 1975.0],
        }
    )
    monkeypatch.setattr(
        aggregation,
        'get_entities',
        lambda recipe_id, admin_id, columns=None, missing='raise': rows[
            [c for c in columns if c in rows.columns]
        ],
    )
    monkeypatch.setattr(
        aggregation,
        'describe_recipe',
        lambda recipe_id, admin_id: pd.DataFrame(index=rows.columns),
    )


def test_lot_reduction_drops_placeholders_before_the_earliest(properties):
    curated = pd.DataFrame({'parcel_id_local': ['p1', 'p2', 'p3']})
    out = aggregation.aggregate_from_entities(
        _state(curated),
        'r',
        columns={'year_built': 'min'},
        valid_range={'year_built': 'YEAR_BUILT_RANGE'},
    ).curated
    # 999 would have won the minimum; 8505 is the lot's only year.
    assert out['year_built'].iloc[0] == 1950.0
    assert pd.isna(out['year_built'].iloc[1])
    assert out['year_built'].iloc[2] == 1975.0


def test_a_stated_cell_outside_the_range_is_emptied_with_its_label(properties):
    curated = pd.DataFrame(
        {
            'parcel_id_local': ['p1', 'p9'],
            'year_built': [1.0, 3000.0],
            'year_built_source': ['parcel', 'parcel'],
        }
    )
    out = aggregation.aggregate_from_entities(
        _state(curated),
        'r',
        columns={'year_built': 'min'},
        valid_range={'year_built': 'YEAR_BUILT_RANGE'},
    ).curated
    # p1 is refilled from its properties; p9 has none and stays empty.
    assert out['year_built'].iloc[0] == 1950.0
    assert pd.isna(out['year_built'].iloc[1])
    assert pd.isna(out['year_built_source'].iloc[1])


def test_the_guard_holds_where_the_reference_has_no_rows(monkeypatch):
    monkeypatch.setattr(
        aggregation,
        'describe_recipe',
        lambda recipe_id, admin_id: pd.DataFrame(
            index=['parcel_id_local', 'year_built']
        ),
    )
    monkeypatch.setattr(
        aggregation,
        'get_entities',
        lambda *args, **kwargs: pd.DataFrame(columns=['parcel_id_local']),
    )
    curated = pd.DataFrame({'parcel_id_local': ['p1'], 'year_built': [999.0]})
    out = aggregation.aggregate_from_entities(
        _state(curated),
        'r',
        columns={'year_built': 'min'},
        valid_range={'year_built': 'YEAR_BUILT_RANGE'},
    ).curated
    assert pd.isna(out['year_built'].iloc[0])


def test_a_declared_label_column_takes_a_token_where_no_year_was_found():
    # A unit whose roll states no year: the label column exists from
    # the start, empty, and the pick writes a token into it where a
    # later lane has a year.
    from openplaces.io.curator.formatters import add_empty_columns

    df = pd.DataFrame(
        {
            'year_built_parcel': [np.nan, np.nan],
            'year_built_footprint_ncdps': [np.nan, 1990.0],
        }
    )
    state = add_empty_columns(_state(df), columns=['year_built_source'])
    assert state.curated['year_built_source'].dtype == object
    out = pick_first_value(
        state,
        priority={'year_built': ['year_built_parcel', 'year_built_footprint_ncdps']},
    ).curated
    assert pd.isna(out['year_built_source'].iloc[0])
    assert 'ncdps' in out['year_built_source'].iloc[1]


def _building_steps():
    return get_recipe_by_id(BUILDING_CURATE)['pipeline']


def test_the_building_year_has_one_pick_and_no_nsi_lane():
    picks = [
        step
        for step in _building_steps()
        if step['step'] == 'pick_first_value' and 'year_built' in step['priority']
    ]
    assert len(picks) == 1
    (pick,) = picks
    lanes = pick['priority']['year_built']
    assert lanes == ['year_built_parcel', 'year_built_footprint_ncdps']
    assert not [lane for lane in lanes if 'nsi' in lane]
    assert pick['valid_range']['year_built'] == 'YEAR_BUILT_RANGE'
    assert 'phase_override' not in pick


def test_the_nsi_block_median_stays_on_the_row_for_the_imputation():
    from openplaces.io.building_imputation import (
        NUMERIC_INPUTS,
        TARGETS,
        applies_to,
        labels_for,
    )

    median = 'year_built_block_median_building_nsi'
    carried = [
        step
        for step in _building_steps()
        if median in str(step) and step['step'] != 'pick_first_value'
    ]
    assert carried, 'the block median must still reach the curated rows'
    # The imputation reads it as an input, never as a label, and a
    # primary building whose year the pick left empty is a cell it fills.
    assert median in NUMERIC_INPUTS
    (spec,) = [t for t in TARGETS if t.column == 'year_built']
    frame = pd.DataFrame(
        {
            'year_built': [np.nan, np.nan, 1961.0],
            'year_built_source': [np.nan, np.nan, 'parcel'],
            median: [1984.0, 1984.0, 1984.0],
            'occupancy_type': ['Single-Family', 'Secondary', 'Single-Family'],
        }
    )
    to_fill = applies_to(spec, frame) & labels_for(spec, frame, train=False).isna()
    assert to_fill.tolist() == [True, False, False]
    # A filled cell names the model and carries the imputed marker.
    from openplaces.io import building_imputation

    label = building_imputation._model_label('v0.0')
    assert building_imputation.is_imputed(pd.Series([label])).all()
