"""`fetch_raster_from_vrt` clips to the units that have a polygon.

A global raster recipe is clipped to the world's countries, and the
admin spine lists codes it draws no outline for. A unit without a
polygon clips nothing: the clip is that of the other units, and a
boundary with no polygon at all raises.

Fixture: a fabricated 4 x 4 raster and a boundary of one square plus one
row without geometry.
"""

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from openplaces.io.ingester.raster_ingester import fetch_raster_from_vrt


@pytest.fixture
def raster(tmp_path):
    path = tmp_path / 'source.tif'
    data = np.arange(16, dtype='uint16').reshape(1, 4, 4) + 1
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        width=4,
        height=4,
        count=1,
        dtype='uint16',
        crs='EPSG:4326',
        transform=from_origin(0.0, 4.0, 1.0, 1.0),
    ) as dst:
        dst.write(data)
    return path


def test_unit_without_geometry_is_left_out_of_the_clip(raster, tmp_path):
    square = box(0.0, 2.0, 2.0, 4.0)
    with_gap = gpd.GeoDataFrame(geometry=[square, None], crs='EPSG:4326')
    alone = gpd.GeoDataFrame(geometry=[square], crs='EPSG:4326')

    out = fetch_raster_from_vrt(with_gap, tmp_path / 'gap.tif', str(raster), 65535)
    ref = fetch_raster_from_vrt(alone, tmp_path / 'alone.tif', str(raster), 65535)
    with rasterio.open(out) as a, rasterio.open(ref) as b:
        assert a.nodata == 65535
        np.testing.assert_array_equal(a.read(), b.read())
        assert set(np.unique(a.read())) == {1, 2, 5, 6}


def test_boundary_without_any_geometry_raises(raster, tmp_path):
    empty = gpd.GeoDataFrame(geometry=[None], crs='EPSG:4326')
    with pytest.raises(ValueError, match='holds no geometry'):
        fetch_raster_from_vrt(empty, tmp_path / 'none.tif', str(raster), 65535)
