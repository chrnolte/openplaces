"""Mean slope and elevation per parcel from a DEM (measure_slope,
zonal_stats), and the recipe that writes them on US parcels.

Every value here is fabricated: a DEM that is an inclined plane on its
west half and flat on its east half, with boxes drawn on it.
"""

from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from openplaces.core.schema import AdminId
from openplaces.io.enricher import EnrichState, lookup_step
from openplaces.io.enricher import zonal as zonal_module
from openplaces.recipe import get_recipe_by_id

CRS = 'EPSG:32617'
X0, Y0 = 400_000.0, 3_900_000.0
CELL = 10.0
SIZE = 120
RISE = 0.25
ANGLE = math.degrees(math.atan(RISE))


def _dem(path):
    # West half rises RISE per meter eastward; east half is flat at the
    # height the slope reaches, so the two meet without a step.
    x = (np.arange(SIZE) + 0.5) * CELL
    half = SIZE * CELL / 2
    row = np.where(x < half, 50 + RISE * x, 50 + RISE * half)
    z = np.repeat(row[None, :], SIZE, axis=0).astype('float32')
    z[-5:, :] = -999999.0
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        height=SIZE,
        width=SIZE,
        count=1,
        dtype='float32',
        crs=CRS,
        transform=from_origin(X0, Y0, CELL, CELL),
        nodata=-999999.0,
    ) as dst:
        dst.write(z, 1)
    return path


BOXES = {
    'sloped': box(X0 + 120, Y0 - 600, X0 + 420, Y0 - 300),
    'flat': box(X0 + 780, Y0 - 600, X0 + 1080, Y0 - 300),
    'outside': box(X0 + 5000, Y0 - 600, X0 + 5100, Y0 - 500),
}


@pytest.fixture
def dem(tmp_path):
    return str(_dem(tmp_path / 'dem.tif'))


@pytest.fixture(autouse=True)
def _raster_paths_as_given(monkeypatch):
    monkeypatch.setattr(zonal_module, 'resolve_raster_path', lambda p: p)


def _state(crs='EPSG:4326'):
    spine = gpd.GeoDataFrame(
        {'geometry': list(BOXES.values())},
        index=pd.Index(list(BOXES), name='parcel_id'),
        crs=CRS,
    ).to_crs(crs)
    return EnrichState(
        recipe={},
        entity_recipe={},
        admin_id=AdminId('US-NC-ABC'),
        verbose=False,
        timer=None,
        spine=spine,
        evidence=pd.DataFrame(index=spine.index),
    )


def test_a_sloped_parcel_gets_the_angle_and_a_flat_one_zero(dem):
    evidence = lookup_step('measure_slope')(_state(), raster_path=dem).evidence
    assert evidence.loc['sloped', 'slope'] == pytest.approx(ANGLE, abs=0.05)
    assert evidence.loc['flat', 'slope'] == pytest.approx(0.0, abs=0.05)


def test_a_parcel_off_the_dem_is_missing(dem):
    evidence = lookup_step('measure_slope')(_state(), raster_path=dem).evidence
    assert np.isnan(evidence.loc['outside', 'slope'])


@pytest.mark.parametrize(
    'options, tolerance',
    [
        ({'gradient': 'horn'}, 0.05),
        ({'cell_size_m': 10.0}, 0.05),
        ({'resampling': 'nearest'}, 0.05),
        # Albers equal-area (places' grid) is not conformal: here it
        # stretches east-west distances by under 1 percent, which
        # reads as about 0.1 degree on this plane.
        ({'crs': 'EPSG:5070'}, 0.2),
    ],
)
def test_options_keep_the_angle_of_a_plane(dem, options, tolerance):
    evidence = lookup_step('measure_slope')(
        _state(), raster_path=dem, **options
    ).evidence
    assert evidence.loc['sloped', 'slope'] == pytest.approx(ANGLE, abs=tolerance)


def test_the_column_is_named_by_the_recipe(dem):
    evidence = lookup_step('measure_slope')(
        _state(), raster_path=dem, column='slope_30m'
    ).evidence
    assert list(evidence.columns) == ['slope_30m']


def test_an_unknown_gradient_raises_before_any_work(dem):
    with pytest.raises(ValueError, match='gradient'):
        lookup_step('measure_slope')(_state(), raster_path=dem, gradient='sobel')


def test_mean_elevation_is_the_plane_under_the_parcel(dem):
    evidence = lookup_step('zonal_stats')(
        _state(), 'elevation', raster_path=dem, column='elevation'
    ).evidence
    # The sloped box spans x 120 to 420 m: mean height 50 + RISE * 270.
    assert evidence.loc['sloped', 'elevation'] == pytest.approx(50 + RISE * 270, 0.01)
    assert evidence.loc['flat', 'elevation'] == pytest.approx(50 + RISE * 600, 0.01)


RECIPE = 'US_parcel_land-elevation-usgs-3dep'


def test_the_recipe_writes_elevation_and_slope_from_3dep():
    recipe = get_recipe_by_id(RECIPE)
    assert recipe['stage'] == 'enrich'
    steps = {s['step']: s for s in recipe['pipeline']}
    assert steps['zonal_stats']['column'] == 'elevation'
    assert steps['zonal_stats']['stat'] == 'mean'
    assert steps['measure_slope']['column'] == 'slope'
    for step in steps.values():
        assert step['raster_recipe_id'] == 'US_land-elevation-usgs-3dep'
    assert recipe['dataset'].source.redistribution_restricted is False
    assert recipe['dataset'].source.license.startswith('public-domain')


def test_the_parcel_curate_takes_openplaces_terrain_and_keeps_the_frozen_aside():
    curate = get_recipe_by_id('US_parcel-openplaces-2026')
    merges = [s for s in curate['pipeline'] if s['step'] == 'merge_enrichments']
    specs = {r['recipe_id']: r['columns'] for m in merges for r in m['recipes']}
    assert specs[RECIPE] == {'elevation': 'elevation', 'slope': 'slope'}
    frozen = specs['US_parcel_parcel-placeslab-fmv2026']
    assert frozen['elevation_fmv2026'] == 'elevation_placeslab'
    assert frozen['slope_fmv2026'] == 'slope_placeslab'
    # No other enrichment writes the plain names.
    writers = [
        rid
        for rid, cols in specs.items()
        if {'elevation', 'slope'} & set(cols.values())
    ]
    assert writers == [RECIPE]
