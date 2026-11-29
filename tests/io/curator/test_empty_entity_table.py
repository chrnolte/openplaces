"""A curate of an entity table without rows leaves a marker, runs no step.

Harmonize leaves a marker (no column, no row, a reason) for a unit that
has nothing to build from. No curate step has an entity to work on
there, so none is run; the curate leaves a marker with the entity's
reason. An entity table without rows that records no reason (written
before markers) stops the curate.
"""

import pandas as pd
import pytest

import openplaces.io.curator as cur
from openplaces.core.schema import AdminId
from openplaces.io.curator import _STEP_REGISTRY, Curator
from openplaces.io.harmonizer.source_outputs import UnexplainedEmptySpineError
from openplaces.io.ingester.empty_outputs import write_empty_marker
from openplaces.io.readers import empty_reason, is_placeholder_output, run_record


def _curate(monkeypatch, tmp_path, entity, step, entity_file=None):
    saved = []
    out = tmp_path / 'curated.parquet'
    monkeypatch.setattr(cur, 'get_entities', lambda *a, **k: entity.copy())
    monkeypatch.setattr(cur, 'save_parquet', lambda frame, *a, **k: saved.append(frame))
    monkeypatch.setattr(cur, 'get_output_path', lambda *a, **k: out)
    monkeypatch.setattr(
        'openplaces.io.readers.list_entity_output_paths',
        lambda *a, **k: [entity_file],
    )
    monkeypatch.setitem(_STEP_REGISTRY, 't_step', step)
    curator = Curator.__new__(Curator)
    curator.recipe = {'recipe_id': 'US_parcel-x-2026', 'pipeline': [{'step': 't_step'}]}
    curator.entity_recipe = {'recipe_id': 'US_parcel-y-2026'}
    curator.verbose = False
    curator.save_statistics = False
    curator.skip_steps = set()
    curator._timer = None
    curator._curate_one(AdminId('US-XX-YY'))
    return saved, out


def _needs_area(state):
    state.curated['area_m2'] = state.curated['area_ha'] * 10_000
    return state


def test_an_empty_entity_leaves_a_marker_with_its_reason(monkeypatch, tmp_path):
    entity_file = write_empty_marker(
        tmp_path / 'spine.parquet', 'not_published', 'no parcel source covers it'
    )
    with pytest.warns(UserWarning, match='left a marker'):
        saved, out = _curate(
            monkeypatch, tmp_path, pd.DataFrame(), _needs_area, entity_file
        )
    assert saved == []
    assert is_placeholder_output(out)
    assert empty_reason(out) == 'not_published'
    assert run_record(out)['steps'] == [['read', 0]]


def test_an_entity_without_rows_or_reason_stops_the_curate(monkeypatch, tmp_path):
    entity_file = tmp_path / 'spine.parquet'
    pd.DataFrame({'_join_id': pd.Series(dtype='int64')}).to_parquet(entity_file)
    with pytest.raises(UnexplainedEmptySpineError, match='does not record why'):
        _curate(monkeypatch, tmp_path, pd.DataFrame(), _needs_area, entity_file)


def test_a_table_with_rows_runs_its_steps(monkeypatch, tmp_path):
    entity = pd.DataFrame({'area_ha': [0.1]}, index=pd.Index(['p1'], name='parcel_id'))
    (saved,), _ = _curate(monkeypatch, tmp_path, entity, _needs_area)
    assert saved.loc['p1', 'area_m2'] == 1_000
