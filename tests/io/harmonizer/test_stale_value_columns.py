"""An ingest stored before value columns named their basis is refused.

A renamed value column whose meaning changed (`land_value`, now
`land_value_market`) has no read alias, so a stale ingest would read as
one without values. The harmonizer's source check and the direct
readers refuse it by name. Fabricated frames only.
"""

import pandas as pd
import pytest

import openplaces.io.readers as readers
import openplaces.recipe as recipe_module
from openplaces.io.harmonizer import source_outputs
from openplaces.io.harmonizer.source_outputs import (
    SourceNotIngestedError,
    StaleValueColumnsError,
    refuse_stale_value_columns,
    require_source_ingested,
)

RECIPE = {'recipe_id': 'US-XX_parcel-test-2026', 'stage': 'ingest'}


@pytest.fixture
def stored(tmp_path, monkeypatch):
    """Point the ingest recipe at one file the test writes."""
    path = tmp_path / 'US-XX-AA_parcel-test-2026.parquet'
    monkeypatch.setattr(source_outputs, 'is_undiscoverable', lambda _r: False)
    monkeypatch.setattr(recipe_module, 'get_recipe_by_id', lambda _r: dict(RECIPE))
    monkeypatch.setattr(readers, 'list_entity_output_paths', lambda *_a, **_k: [path])
    monkeypatch.setattr(source_outputs, 'unbuilt_outputs', lambda *_a, **_k: [])
    return path


def _write(path, columns):
    frame = pd.DataFrame({c: [1.0, 2.0] for c in columns})
    frame.index = pd.Index(['a', 'b'], name='parcel_id')
    frame.to_parquet(path)


def test_stale_ingest_raises_with_its_column_names(stored):
    _write(stored, ['land_value', 'improvement_value', 'land_value_assessed'])

    with pytest.raises(StaleValueColumnsError) as err:
        require_source_ingested(RECIPE['recipe_id'], 'US-XX-AA', 'resolve_spine')

    message = str(err.value)
    assert 'land_value, improvement_value' in message
    assert 'land_value_assessed' not in message
    assert 're-ingest this source' in message
    assert stored.name in message
    # The family of the error require_source_ingested raises already.
    assert isinstance(err.value, SourceNotIngestedError)


def test_a_retired_total_name_is_refused_by_a_direct_reader(stored):
    _write(stored, ['market_value'])

    with pytest.raises(StaleValueColumnsError, match='market_value'):
        refuse_stale_value_columns(RECIPE['recipe_id'], 'US-XX-AA', 'join')


def test_current_ingest_passes(stored):
    _write(
        stored,
        [
            'land_value_market',
            'improvement_value_assessed',
            'land_value_use',
            'land_value_per_ha_log_region_nb',
        ],
    )

    require_source_ingested(RECIPE['recipe_id'], 'US-XX-AA', 'resolve_spine')
    refuse_stale_value_columns(RECIPE['recipe_id'], 'US-XX-AA', 'join')


def test_empty_marker_passes(stored):
    pd.DataFrame(index=pd.RangeIndex(0)).to_parquet(stored)

    require_source_ingested(RECIPE['recipe_id'], 'US-XX-AA', 'resolve_spine')


def test_a_later_stage_output_is_not_checked(stored, monkeypatch):
    _write(stored, ['land_value'])
    monkeypatch.setattr(
        recipe_module,
        'get_recipe_by_id',
        lambda _r: {'recipe_id': 'US_parcel-spine-2026', 'stage': 'harmonize'},
    )

    refuse_stale_value_columns('US_parcel-spine-2026', 'US-XX-AA', 'join')
