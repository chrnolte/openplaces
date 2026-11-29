"""A later stage leaves a marker, not a table without rows (ruling M21 a).

The marker sits at the output's path, has no column and no row, and
holds the reason: the inputs' own, or `not_published` where there was
nothing to read. A missing input, or one without rows and without a
reason, stops the run. Every input here is fabricated.
"""

from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import pandas as pd
import pytest

import openplaces.io.harmonizer.source_outputs as so
from openplaces.core.schema import AdminId
from openplaces.flow.dag import needs_rerun
from openplaces.flow.job_record import file_state
from openplaces.io import read_parquet
from openplaces.io.ingester.empty_outputs import is_empty_marker, write_empty_marker
from openplaces.io.readers import (
    _concat_recipe_files,
    describe_empty_output,
    empty_reason,
    is_placeholder_output,
)

UNIT = AdminId('US-XX-YY')


def _state(**metadata):
    return SimpleNamespace(admin_id=UNIT, metadata=dict(metadata))


def _legacy_placeholder(path: Path) -> Path:
    """A table without rows as harmonize wrote it before markers."""
    pd.DataFrame({'_join_id': pd.Series(dtype='int64')}).to_parquet(path)
    return path


def _patch_paths(monkeypatch, mapping):
    monkeypatch.setattr(
        'openplaces.io.readers.list_entity_output_paths',
        lambda recipe, admin_id, layer=None: mapping[
            recipe['recipe_id'] if isinstance(recipe, dict) else recipe
        ],
    )


# The marker and its readers.


def test_a_marker_is_a_placeholder_with_a_reason(tmp_path):
    marker = write_empty_marker(tmp_path / 'm.parquet', 'not_published', 'nothing')
    assert is_placeholder_output(marker)
    assert is_empty_marker(marker)
    assert empty_reason(marker) == 'not_published'
    legacy = _legacy_placeholder(tmp_path / 'old.parquet')
    assert is_placeholder_output(legacy)
    assert not is_empty_marker(legacy)


def test_readers_return_an_empty_table_for_a_marker(tmp_path):
    marker = write_empty_marker(tmp_path / 'm.parquet', 'not_published', 'nothing')
    assert read_parquet(marker).shape == (0, 0)
    assert list(read_parquet(marker, columns=['a', 'b']).columns) == ['a', 'b']
    drawn = read_parquet(marker, geom=True)
    assert isinstance(drawn, gpd.GeoDataFrame) and drawn.empty
    drawn = read_parquet(marker, geom='simplified', columns=['a'])
    assert list(drawn.columns) == ['a', 'geometry']


def test_a_legacy_table_without_rows_still_reads(tmp_path):
    legacy = _legacy_placeholder(tmp_path / 'old.parquet')
    assert read_parquet(legacy).empty
    assert read_parquet(legacy, geom=True).empty


def test_a_multi_unit_read_leaves_the_marker_out(tmp_path):
    marker = write_empty_marker(tmp_path / 'm.parquet', 'not_published', 'nothing')
    real = tmp_path / 'r.parquet'
    pd.DataFrame({'area_ha': [1.0]}).to_parquet(real)
    combined = _concat_recipe_files([marker, real], columns=['area_ha'])
    assert list(combined['area_ha']) == [1.0]


def test_one_sentence_for_a_marker_a_legacy_file_and_a_missing_one(tmp_path):
    marker = write_empty_marker(
        tmp_path / 'm.parquet', 'not_published', 'no parcel source covers US-XX-YY'
    )
    assert describe_empty_output(marker) == (
        'm.parquet: no rows; not_published: no parcel source covers US-XX-YY'
    )
    legacy = _legacy_placeholder(tmp_path / 'old.parquet')
    assert 'no recorded reason' in describe_empty_output(legacy)
    assert describe_empty_output(tmp_path / 'gone.parquet') == (
        'gone.parquet: not built (no file).'
    )
    full = tmp_path / 'full.parquet'
    pd.DataFrame({'a': [1]}).to_parquet(full)
    assert describe_empty_output(full) is None


def test_the_dag_counts_a_marker_as_built_and_its_digest_holds(tmp_path):
    path = tmp_path / 'm.parquet'
    write_empty_marker(path, 'not_published', 'nothing', run_record={'commit': 'a'})
    first = file_state(path)
    # A rerun writes the same marker with another run record.
    write_empty_marker(path, 'not_published', 'nothing', run_record={'commit': 'b'})
    assert file_state(path) == first
    assert not needs_rerun([path], [])


# What the marker says, and when the run stops instead.


def test_a_reason_a_step_set_is_used(monkeypatch):
    state = _state(**{so.EMPTY_REASON_METADATA_KEY: ('not_published', 'no unit')})
    assert so.choose_empty_reason(state) == ('not_published', 'no unit')


def test_inputs_empty_for_a_reason_are_inherited(monkeypatch, tmp_path):
    a = write_empty_marker(tmp_path / 'a.parquet', 'source_has_none', 'none in a')
    _patch_paths(monkeypatch, {'src-a': [a]})
    state = _state()
    so.note_source_read(state, 'src-a', 0)
    reason, detail = so.choose_empty_reason(state)
    assert reason == 'source_has_none'
    assert 'none in a' in detail


def test_a_source_with_rows_outside_the_unit_is_not_covered(monkeypatch, tmp_path):
    a = write_empty_marker(tmp_path / 'a.parquet', 'not_published', 'none in a')
    _patch_paths(monkeypatch, {'src-a': [a]})
    state = _state()
    so.note_source_read(state, 'src-a', 0)
    so.note_source_read(state, 'statewide', 0, outside_unit=True)
    reason, detail = so.choose_empty_reason(state)
    assert reason == 'not_covered'
    assert 'statewide hold rows, none inside US-XX-YY' in detail


def test_an_input_without_a_reason_stops_the_run(monkeypatch, tmp_path):
    legacy = _legacy_placeholder(tmp_path / 'old.parquet')
    _patch_paths(monkeypatch, {'src-a': [legacy]})
    state = _state()
    so.note_source_read(state, 'src-a', 0)
    with pytest.raises(so.UnexplainedEmptySpineError, match='records why'):
        so.choose_empty_reason(state)


def test_a_missing_input_stops_the_run(monkeypatch, tmp_path):
    _patch_paths(monkeypatch, {'src-a': [tmp_path / 'missing.parquet']})
    state = _state()
    so.note_source_read(state, 'src-a', 0)
    with pytest.raises(so.UnexplainedEmptySpineError):
        so.choose_empty_reason(state)


def test_no_record_of_what_was_read_stops_the_run():
    with pytest.raises(so.UnexplainedEmptySpineError, match='no step recorded'):
        so.choose_empty_reason(_state())


def test_rows_removed_by_a_step_get_no_marker():
    state = _state()
    so.note_source_read(state, 'src-a', 12)
    assert so.choose_empty_reason(state) is None


# The two paths that read a missing input as "none".


def test_a_missing_bundled_layer_raises(monkeypatch):
    monkeypatch.setattr(
        'openplaces.recipe.get_recipe_by_id', lambda rid: {'stage': 'ingest'}
    )
    seen = {}

    def _unbuilt(recipe, admin_id, layer=None):
        seen['layer'] = layer
        return [Path('US-XX-YY_property-fabricated-2026.parquet')]

    monkeypatch.setattr(so, 'unbuilt_outputs', _unbuilt)
    with pytest.raises(so.SourceNotIngestedError, match='layer property'):
        so.require_source_ingested(
            'US-XX_parcel-fabricated-2026', UNIT, 'union_spine_sources', 'property'
        )
    assert seen['layer'] == 'property'


def test_union_spine_sources_checks_a_bundled_layer(monkeypatch):
    from openplaces.io.harmonizer import spine

    monkeypatch.setattr(
        spine,
        '_expand_auto_discover',
        lambda sources, state: [
            {'recipe_id': 'US-XX_parcel-fabricated-2026', 'layer': 'property'}
        ],
    )
    monkeypatch.setattr(spine, 'get_entities', lambda *a, **k: pd.DataFrame())
    calls = []
    monkeypatch.setattr(
        spine, 'require_source_ingested', lambda *a, **k: calls.append(k.get('layer'))
    )
    state = SimpleNamespace(
        admin_id=UNIT, metadata={}, recipe={'entity': None}, verbose=False, timer=None
    )
    with pytest.warns(UserWarning, match='no rows loaded'):
        spine.union_spine_sources(state, sources=[{'auto_discover': True}])
    assert calls == ['property']
    assert state.metadata[so.SOURCES_READ_KEY][0]['layer'] == 'property'


@pytest.mark.parametrize(
    ('built', 'raises'), [(False, True), (True, False)], ids=['missing', 'built']
)
def test_a_transaction_link_needs_its_spine_built(monkeypatch, built, raises):
    monkeypatch.setattr(
        'openplaces.recipe.get_recipe_by_id', lambda rid: {'admin_id': AdminId('US')}
    )
    monkeypatch.setattr(
        'openplaces.io.readers.entity_outputs_exist', lambda recipe, admin_id: built
    )
    if raises:
        with pytest.raises(so.SourceNotIngestedError, match='run_stage harmonize'):
            so.require_spine_built('US_parcel-spine-2026', UNIT, 'link_transactions')
    else:
        so.require_spine_built('US_parcel-spine-2026', UNIT, 'link_transactions')


def test_a_spine_outside_the_unit_is_not_owed(monkeypatch):
    monkeypatch.setattr(
        'openplaces.recipe.get_recipe_by_id', lambda rid: {'admin_id': AdminId('CO')}
    )
    so.require_spine_built('CO_parcel-spine-2026', UNIT, 'link_transactions')


# Admin layers per parent unit.


def test_a_parent_without_a_unit_at_the_level_is_not_published(monkeypatch):
    from openplaces.io.harmonizer import discover

    monkeypatch.setattr(
        discover,
        'find_admin_source_recipes',
        lambda *a, **k: [{'recipe_id': 'admin-a', 'admin_id': ''}],
    )
    monkeypatch.setattr(discover, 'get_admin_ids', lambda *a, **k: [])
    state = SimpleNamespace(
        admin_id=UNIT,
        metadata={},
        recipe={'admin_level': 4},
        verbose=False,
        timer=None,
    )
    discover.discover_sources(state)
    assert so.choose_empty_reason(state) == (
        'not_published',
        'no admin level 4 unit lies within US-XX-YY',
    )


# Enrich of a spine without rows.


def test_an_enrich_of_an_empty_spine_leaves_a_marker(monkeypatch, tmp_path):
    from openplaces.io import enricher as enr

    spine = write_empty_marker(tmp_path / 's.parquet', 'not_covered', 'none here')
    _patch_paths(monkeypatch, {'US_parcel-spine-2026': [spine]})
    out = tmp_path / 'evidence.parquet'
    monkeypatch.setattr(enr, 'get_output_path', lambda *a, **k: out)
    enricher = enr.Enricher.__new__(enr.Enricher)
    enricher.recipe = {'recipe_id': 'US_parcel_fabricated-2026'}
    enricher.entity_recipe = {'recipe_id': 'US_parcel-spine-2026'}
    enricher._save_empty_marker(UNIT)
    assert is_empty_marker(out)
    assert empty_reason(out) == 'not_covered'
