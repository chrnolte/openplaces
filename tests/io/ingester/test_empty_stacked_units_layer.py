"""A parcel ingest whose lots each carry one record still writes its
property layer, as a table without rows that says why.

The stacked-units split wrote the implicit property layer only when it
moved rows. A unit with no stacked units then had a parcel file and no
property file, and the property spine, which reads a missing file as a
unit never ingested, raised `SourceNotIngestedError` for it (Lavaca
County TX, Gates County NC, 2026-12-03). Every row here is fabricated.
"""

from __future__ import annotations

import warnings

import geopandas as gpd
import pandas as pd
import pyarrow.parquet as pq
import pytest
from shapely.geometry import box

import openplaces.io.harmonizer.source_outputs as source_outputs
import openplaces.io.harmonizer.spine as spine_module
import openplaces.io.ingester.scope as scope_module
import openplaces.recipe as recipe_module
from openplaces import cfg
from openplaces.core.schema import AdminId, Entity
from openplaces.io.harmonizer import HarmonizeState
from openplaces.io.harmonizer.source_outputs import (
    SourceNotIngestedError,
    require_source_ingested,
)
from openplaces.io.ingester import Ingester
from openplaces.io.ingester.scope import unbuilt_outputs
from openplaces.io.ingester.table_ingester import TableIngester
from openplaces.io.readers import EMPTY_DETAIL_KEY, empty_reason
from openplaces.recipe import _add_stacked_units_layer, get_output_path
from openplaces.timing import Timer

PARCELS = 'US-ZZ_parcel-fab-2026'
ROLL = 'US-ZZ_property-roll-2026'


@pytest.fixture
def cache_to_tmp(tmp_path, monkeypatch):
    monkeypatch.setitem(cfg.config['directories'], 'cache', tmp_path)
    return tmp_path


def _recipe(process_level=3):
    recipe = {
        'stage': 'ingest',
        'recipe_id': PARCELS,
        'admin_id': AdminId('US-ZZ'),
        'entity': Entity('parcel', 'fab', '2026'),
        'save_to': {'data_dir': 'cache', 'admin_level': 3},
        'process_by': {'admin_level': process_level},
    }
    _add_stacked_units_layer(recipe)
    return recipe


def _preprocessed(gdf):
    """The table as preprocessing leaves it (with `geo_id`)."""
    recipe = {
        'stage': 'ingest',
        'entity': Entity('parcel', 'fab', '2026'),
        'save_to': {'data_dir': 'cache'},
    }
    _add_stacked_units_layer(recipe)
    ingester = TableIngester(recipe, {}, {'admin_id_to_process': 'US-ZZ'}, None, None)
    ingester.timer = Timer('test')
    ingester._note_read(len(gdf))
    return ingester._preprocess_recipe_data(gdf)


def _table(recipe, chunk, units):
    table = TableIngester(
        recipe,
        {'partition_id_to_download': None, 'empty_reasons': {}},
        {'admin_id_to_process': chunk},
        None,
        Timer('test'),
        admin_ids_to_save=units,
    )
    table.is_primary = True
    return table


def _split_and_save(table, gdf):
    """What `TableIngester.process` does after preprocessing."""
    table._note_read(len(gdf))
    parcels, properties = table._split_stacked_units(gdf)
    table._save_recipe_data(parcels)
    if properties is not None:
        table._save_stacked_units_layer(parcels, properties)
    return parcels, properties


def _detail(path):
    return pq.read_metadata(path).metadata[EMPTY_DETAIL_KEY.encode()].decode()


def _lots(n, x0=0):
    return gpd.GeoDataFrame(
        {
            'parcel_id_local': [f'L{x0 + i}' for i in range(n)],
            'land_value_market': [1.0] * n,
        },
        geometry=[box(x0 + i, 0, x0 + i + 1, 1) for i in range(n)],
        crs='EPSG:4326',
    )


def test_a_split_without_stacks_writes_an_empty_property_layer(cache_to_tmp):
    recipe = _recipe()
    table = _table(recipe, 'US-ZZ-AAA', ['US-ZZ-AAA'])

    parcels, properties = _split_and_save(table, _preprocessed(_lots(3)))

    assert len(parcels) == 3 and properties.empty
    assert 'lot_id_local' in properties.columns
    layer = get_output_path(recipe, 'US-ZZ-AAA', layer='property')
    assert layer.exists()
    assert empty_reason(layer) == 'nothing_stacked'
    assert 'no stacked units in the parcel table' in _detail(layer)
    assert get_output_path(recipe, 'US-ZZ-AAA').exists()


def test_a_split_by_unit_writes_a_layer_for_every_unit(cache_to_tmp):
    # One chunk saved as two units: AAA holds a stack, BBB none.
    recipe = _recipe(process_level=2)
    stacked = _lots(1)
    stacked = pd.concat([stacked, stacked.assign(parcel_id_local='U2')])
    gdf = pd.concat([stacked, _lots(2, x0=10)], ignore_index=True)
    gdf = _preprocessed(gpd.GeoDataFrame(gdf, crs='EPSG:4326'))
    gdf['admin3_id'] = ['US-ZZ-AAA', 'US-ZZ-AAA', 'US-ZZ-BBB', 'US-ZZ-BBB']
    table = _table(recipe, 'US-ZZ', ['US-ZZ-AAA', 'US-ZZ-BBB'])

    with warnings.catch_warnings():
        # No unit is reported missing from the layer.
        warnings.filterwarnings('error', message='.*not found in data')
        _split_and_save(table, gdf)

    aaa = get_output_path(recipe, 'US-ZZ-AAA', layer='property')
    bbb = get_output_path(recipe, 'US-ZZ-BBB', layer='property')
    assert len(pd.read_parquet(aaa)) == 2 and empty_reason(aaa) is None
    assert empty_reason(bbb) == 'nothing_stacked'


def test_a_recipe_without_the_implicit_layer_gets_none(cache_to_tmp):
    recipe = _recipe()
    recipe['additional_layers'] = []
    table = _table(recipe, 'US-ZZ-AAA', ['US-ZZ-AAA'])

    _, properties = _split_and_save(table, _preprocessed(_lots(2)))

    assert properties is None


def test_the_fill_gives_an_uncovered_unit_a_layer_with_its_reason(cache_to_tmp):
    recipe = _recipe()
    ingester = Ingester.__new__(Ingester)
    ingester.recipe = recipe
    ingester.admin_ids_to_save = ['US-ZZ-AAA']
    ingester.verbose = False
    ingester._unavailable_units = {'US-ZZ-AAA'}

    ingester._record_units_the_source_does_not_cover()

    assert empty_reason(get_output_path(recipe, 'US-ZZ-AAA')) == 'not_published'
    layer = get_output_path(recipe, 'US-ZZ-AAA', layer='property')
    assert empty_reason(layer) == 'not_published'


def test_a_recipe_whose_split_never_runs_is_not_a_discovered_layer():
    # placeslab fmv keys its own index (no geo_id), so its split never
    # runs and it writes no layer; it is excluded from auto-discovery,
    # so no property spine expects that layer.
    from openplaces.recipe import find_additional_layer_recipes, get_recipe_by_id

    for recipe_id in ('US_parcel-placeslab-fmv2026', 'US_parcel-placeslab-fmv2026open'):
        recipe = get_recipe_by_id(recipe_id)
        assert 'create_index' in recipe and recipe['exclude_from_auto_discover']
        assert any(
            s.get('stacked_units_layer') for s in recipe.get('additional_layers', [])
        )
    found = {
        m['recipe_id'] for m in find_additional_layer_recipes('property', 'US-NC-GAT')
    }
    assert found and not any('placeslab' in rid for rid in found)


# The property spine


@pytest.fixture
def spine_world(cache_to_tmp, monkeypatch):
    recipes = {PARCELS: _recipe()}
    monkeypatch.setattr(
        recipe_module, 'get_recipe_by_id', lambda rid, **k: recipes[rid]
    )
    monkeypatch.setattr(
        scope_module,
        '_get_output_admin_ids',
        lambda recipe, admin_id: ([AdminId(str(admin_id))], [], []),
    )
    monkeypatch.setattr(scope_module, 'crosswalk_coverage', lambda recipe: None)
    monkeypatch.setattr(source_outputs, 'is_undiscoverable', lambda rid: False)
    return recipes


def test_a_unit_never_ingested_still_raises(spine_world):
    recipe = spine_world[PARCELS]
    assert unbuilt_outputs(recipe, 'US-ZZ-AAA', layer='property')
    with pytest.raises(SourceNotIngestedError):
        require_source_ingested(PARCELS, 'US-ZZ-AAA', 'x', layer='property')


def test_the_property_spine_builds_from_the_roll_beside_an_empty_layer(
    spine_world, monkeypatch
):
    recipe = spine_world[PARCELS]
    _split_and_save(_table(recipe, 'US-ZZ-AAA', ['US-ZZ-AAA']), _preprocessed(_lots(3)))
    assert unbuilt_outputs(recipe, 'US-ZZ-AAA', layer='property') == []

    roll = pd.DataFrame({'property_id_assessor': ['A1', 'A2']})
    monkeypatch.setattr(
        spine_module,
        '_expand_auto_discover',
        lambda sources, state: [
            {'recipe_id': ROLL},
            {'recipe_id': PARCELS, 'layer': 'property', 'stacked_units_layer': True},
        ],
    )
    monkeypatch.setattr(
        spine_module,
        'get_entities',
        lambda rid, admin_id, layer=None, **k: (
            roll
            if rid == ROLL
            else pd.read_parquet(get_output_path(recipe, admin_id, layer=layer))
        ),
    )
    monkeypatch.setattr(spine_module, 'restrict_to_admin_by_name', lambda df, *a: df)
    state = HarmonizeState(
        recipe={
            'admin_id': AdminId('US'),
            'entity': Entity('property', 'spine', '2026'),
        },
        admin_id=AdminId('US-ZZ-AAA'),
        verbose=False,
        timer=None,
    )

    state = spine_module.union_spine_sources(state, sources=[{'auto_discover': True}])

    assert len(state.spine) == 2
