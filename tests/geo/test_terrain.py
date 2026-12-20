"""Slope from an elevation raster (geo.terrain).

Every elevation here is fabricated: inclined planes of known angle,
on a metric grid and on a geographic one.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from openplaces.geo.terrain import (
    compute_slope_degrees,
    warp_elevation,
    write_slope_raster,
)

UTM = 'EPSG:32617'


def _plane(rows, cols, cell, rise_x, rise_y=0.0):
    """Elevations rising *rise_x* per meter eastward, *rise_y* northward."""
    x = (np.arange(cols) + 0.5) * cell
    y = (rows - np.arange(rows) - 0.5) * cell
    return 100 + rise_x * x[None, :] + rise_y * y[:, None]


@pytest.mark.parametrize('gradient', ['four_neighbor', 'horn'])
def test_a_plane_has_its_angle_in_every_inner_cell(gradient):
    z = _plane(6, 7, 10.0, rise_x=0.3, rise_y=0.4)
    slope = compute_slope_degrees(z, 10.0, 10.0, gradient)
    expected = math.degrees(math.atan(0.5))
    assert np.allclose(slope[1:-1, 1:-1], expected)


def test_flat_ground_is_zero_and_the_outer_ring_is_missing():
    slope = compute_slope_degrees(np.full((4, 5), 7.0), 30.0, 30.0)
    assert np.all(slope[1:-1, 1:-1] == 0)
    assert np.isnan(slope[0]).all() and np.isnan(slope[-1]).all()
    assert np.isnan(slope[:, 0]).all() and np.isnan(slope[:, -1]).all()


def test_a_missing_elevation_takes_out_the_cells_that_read_it():
    z = _plane(7, 7, 10.0, rise_x=0.1)
    z[3, 3] = np.nan
    four = compute_slope_degrees(z, 10.0, 10.0, 'four_neighbor')
    # The four edge neighbors read it; the cell itself and its
    # diagonal neighbors do not.
    for r, c in [(2, 3), (4, 3), (3, 2), (3, 4)]:
        assert np.isnan(four[r, c])
    assert not np.isnan(four[3, 3]) and not np.isnan(four[2, 2])
    horn = compute_slope_degrees(z, 10.0, 10.0, 'horn')
    assert np.isnan(horn[2:5, 2:5]).sum() == 8
    assert not np.isnan(horn[3, 3])


def test_cell_size_scales_the_gradient():
    z = _plane(5, 5, 1.0, rise_x=1.0)
    # Read as 1 m cells the plane rises 1 m per meter (45 degrees);
    # read as 2 m cells, half that.
    assert compute_slope_degrees(z, 1.0, 1.0)[2, 2] == pytest.approx(45.0)
    assert compute_slope_degrees(z, 2.0, 2.0)[2, 2] == pytest.approx(
        math.degrees(math.atan(0.5))
    )


def test_unknown_gradient_and_bad_cell_size_raise():
    with pytest.raises(ValueError, match='gradient'):
        compute_slope_degrees(np.zeros((3, 3)), 1.0, 1.0, 'sobel')
    with pytest.raises(ValueError, match='positive'):
        compute_slope_degrees(np.zeros((3, 3)), 0.0, 1.0)


def _write(path, data, crs, transform, nodata=-999999.0):
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype='float32',
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(data.astype('float32'), 1)
    return path


def test_a_metric_dem_warped_to_coarser_cells_keeps_its_angle(tmp_path):
    origin_x, origin_y = 500_000.0, 4_000_000.0
    z = _plane(60, 60, 10.0, rise_x=0.2)
    dem = _write(tmp_path / 'dem.tif', z, UTM, from_origin(origin_x, origin_y, 10, 10))
    bounds = (origin_x + 150, origin_y - 450, origin_x + 450, origin_y - 150)
    out = write_slope_raster(dem, tmp_path / 'slope.tif', bounds, UTM, 30.0)
    with rasterio.open(out) as src:
        slope = src.read(1)
        assert src.res == (30.0, 30.0)
        left, bottom, right, top = src.bounds
    assert left <= bounds[0] and bottom <= bounds[1]
    assert right >= bounds[2] and top >= bounds[3]
    inner = slope[1:-1, 1:-1]
    assert np.allclose(inner, math.degrees(math.atan(0.2)), atol=1e-3)


def test_nodata_becomes_missing_and_the_grid_starts_on_a_cell_multiple(tmp_path):
    z = _plane(30, 30, 10.0, rise_x=0.1)
    z[:, :10] = -999999.0
    dem = _write(tmp_path / 'dem.tif', z, UTM, from_origin(0, 300, 10, 10))
    elevation, transform = warp_elevation(dem, (5, 5, 295, 295), UTM, 30.0)
    assert transform.c % 30 == 0 and transform.f % 30 == 0
    # Columns over the nodata third are missing, never -999999.
    assert np.nanmin(elevation) > 0
    assert np.isnan(elevation[:, 1]).all()


def test_a_geographic_dem_has_its_angle_in_meters(tmp_path):
    # A plane rising 0.1 m per meter northward, written on a 1/3 arc
    # second grid in NAD83 like 3DEP.
    cell_deg = 1 / 10800
    lat0, lon0 = 35.6, -82.6
    rows, cols = 120, 120
    meters_per_deg = 111_000.0
    lat = lat0 - (np.arange(rows) + 0.5) * cell_deg
    z = np.repeat(((lat - lat.min()) * meters_per_deg * 0.1)[:, None], cols, axis=1)
    dem = _write(
        tmp_path / 'dem.tif',
        z,
        'EPSG:4269',
        from_origin(lon0, lat0, cell_deg, cell_deg),
    )
    utm = 'EPSG:32617'
    with rasterio.open(dem) as src:
        b = rasterio.warp.transform_bounds(src.crs, utm, *src.bounds)
    inner = (b[0] + 150, b[1] + 150, b[2] - 150, b[3] - 150)
    out = write_slope_raster(dem, tmp_path / 'slope.tif', inner, utm, 30.0)
    with rasterio.open(out) as src:
        slope = src.read(1)
    middle = slope[3:-3, 3:-3]
    # The meters per degree of latitude near 35.6 N differ from the
    # 111 km used to build the plane by under 0.2 %.
    assert np.nanmedian(middle) == pytest.approx(math.degrees(math.atan(0.1)), rel=0.01)


def test_a_geographic_target_crs_is_refused(tmp_path):
    dem = _write(
        tmp_path / 'dem.tif', np.zeros((5, 5)), UTM, from_origin(0, 50, 10, 10)
    )
    with pytest.raises(ValueError, match='projected'):
        warp_elevation(dem, (0, 0, 1, 1), 'EPSG:4326', 30.0)
