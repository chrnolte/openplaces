"""Tests for the land-value region and raster-at-centroid steps."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point, box

import openplaces.io.enricher.regions as regions_mod
import openplaces.io.enricher.zonal as zonal_mod
from openplaces.core.schema import AdminId
from openplaces.io.enricher import EnrichState
from openplaces.io.enricher.regions import assign_land_value_region
from openplaces.io.enricher.zonal import sample_raster_at_centroids

ALBERS = 'EPSG:5070'


def _state(spine):
    return EnrichState(
        recipe={},
        entity_recipe={},
        admin_id=AdminId('US-NC-XX'),
        verbose=False,
        timer=None,
        spine=spine,
        evidence=pd.DataFrame(index=spine.index),
    )


def _spine():
    # Two fabricated footprints in two regions, one offshore.
    geometry = [
        box(100, 100, 110, 110),
        box(1100, 100, 1110, 110),
        box(5000, 0, 5010, 10),
    ]
    return gpd.GeoDataFrame(
        {'footprint_id': ['a', 'b', 'c']}, geometry=geometry, crs=ALBERS
    ).set_index('footprint_id')


def test_region_type_and_core_distance(monkeypatch):
    regions = gpd.GeoDataFrame(
        {
            'land_value_region_id': ['r1', 'r2'],
            'land_value_region_type': ['metro', 'rec'],
        },
        geometry=[box(0, 0, 1000, 1000), box(1000, 0, 2000, 1000)],
        crs=ALBERS,
    )
    cores = gpd.GeoDataFrame(
        {
            'land_value_region_id': ['r1', 'r2'],
            'land_value_region_type': ['metro', 'rec'],
        },
        geometry=[Point(105, 3105), Point(1105, 105)],
        crs=ALBERS,
    )
    datasets = {'R': regions, 'C': cores}
    monkeypatch.setattr(
        regions_mod, 'get_dataset', lambda rid, admin_id, geom=False: datasets[rid]
    )
    state = assign_land_value_region(_state(_spine()), 'R', 'C')
    ev = state.evidence
    assert ev['land_value_region_type'].tolist()[:2] == ['metro', 'rec']
    assert ev.loc['a', 'distance_to_land_value_core_km'] == pytest.approx(3.0)
    assert ev.loc['b', 'distance_to_land_value_core_km'] == pytest.approx(0.0)
    assert pd.isna(ev.loc['c', 'land_value_region_id'])


def _stub_raster_recipe(monkeypatch, path, recipe_admin='US', save_level=1):
    """Stand in for a raster recipe saved at *save_level*; record reads."""
    calls = []
    recipe = {'admin_id': AdminId(recipe_admin)}
    monkeypatch.setattr(zonal_mod, 'get_recipe_by_id', lambda rid: recipe)
    monkeypatch.setattr(zonal_mod, 'get_save_admin_level', lambda r: save_level)

    def fake_get_dataset(recipe, admin_id=None, partition_id=None):
        # As get_output_path does: a unit outside the recipe is refused.
        if not recipe['admin_id'].is_parent_or_equal_of(AdminId(admin_id)):
            raise ValueError(f'{admin_id} is not within the scope of the recipe.')
        calls.append((str(admin_id), partition_id))
        return path

    monkeypatch.setattr(zonal_mod, 'get_dataset', fake_get_dataset)
    return calls


def _write_raster(path):
    data = np.array([[1.0, 2.0], [0.0, 4.0]], dtype='float32')
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        height=2,
        width=2,
        count=1,
        dtype='float32',
        crs=ALBERS,
        transform=from_origin(0, 1000, 1000, 500),
        nodata=0,
    ) as dst:
        dst.write(data, 1)
    return path


def test_centroid_raster_is_read_at_the_unit_of_the_recipe(monkeypatch, tmp_path):
    path = _write_raster(tmp_path / 'values.tif')
    calls = _stub_raster_recipe(monkeypatch, path)
    # No admin_id: the unit's ancestor at the raster's save level.
    sample_raster_at_centroids(_state(_spine()), 'V', 'value')
    assert calls == [('US', None)]


def test_centroid_raster_keeps_the_explicit_admin_id(monkeypatch, tmp_path):
    path = _write_raster(tmp_path / 'values.tif')
    calls = _stub_raster_recipe(monkeypatch, path, save_level=2)
    sample_raster_at_centroids(_state(_spine()), 'V', 'value', admin_id='US-TX')
    assert calls == [('US-TX', None)]


def test_centroid_raster_of_another_country_is_refused(monkeypatch, tmp_path):
    path = _write_raster(tmp_path / 'values.tif')
    calls = _stub_raster_recipe(monkeypatch, path)
    state = _state(_spine())
    state.admin_id = AdminId('CO-AN-ABC')
    with pytest.raises(ValueError, match='not within the scope'):
        sample_raster_at_centroids(state, 'V', 'value')
    assert calls == []


def test_the_land_value_raster_resolves_to_the_same_file(monkeypatch):
    """The enrich recipe names no admin_id; a US county reads the US file."""
    from openplaces.recipe import get_output_path, get_recipe_by_id

    recipe_id = 'US_land-values-placeslab-fmv2010'
    seen = []
    monkeypatch.setattr(
        zonal_mod,
        'get_dataset',
        lambda recipe, admin_id, partition_id=None: seen.append(
            get_output_path(recipe, admin_id, partition_id=partition_id)
        ),
    )
    zonal_mod.resolve_raster_reference(_state(_spine()), raster_recipe_id=recipe_id)
    assert seen == [get_output_path(get_recipe_by_id(recipe_id), 'US')]


def test_raster_value_under_the_centroid(monkeypatch, tmp_path):
    path = tmp_path / 'values.tif'
    data = np.array([[1.0, 2.0], [0.0, 4.0]], dtype='float32')
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        height=2,
        width=2,
        count=1,
        dtype='float32',
        crs=ALBERS,
        transform=from_origin(0, 1000, 1000, 500),
        nodata=0,
    ) as dst:
        dst.write(data, 1)
    _stub_raster_recipe(monkeypatch, path)
    state = sample_raster_at_centroids(_state(_spine()), 'V', 'value')
    values = state.evidence['value']
    # 'a' sits in the bottom-left cell, which holds the nodata value 0.
    assert np.isnan(values['a'])
    assert values['b'] == pytest.approx(4.0)
    assert np.isnan(values['c'])
