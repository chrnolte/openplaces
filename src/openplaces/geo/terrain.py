"""
Slope from a digital elevation model.

A DEM stored in geographic coordinates (USGS 3DEP is NAD83 latitude and
longitude) has no slope until its cells have a size in meters. The
functions here warp a window of the DEM onto a square grid in a
projected CRS, at a cell size the caller chooses, and compute the slope
angle of every cell from its neighbors' elevations. The warp and the
gradient are separate so that the gradient can be tested on a plain
array.

Two gradients are offered. `four_neighbor` takes central differences
over the four edge neighbors of a cell, which is what Google Earth
Engine's `ee.Terrain.slope` documents and what the `places` predictor
`slope` was computed with. `horn` is the 3 by 3 weighted difference of
Horn (1981), the default of `gdaldem slope` and of most GIS software;
it smooths more, so on rough terrain it reads somewhat lower.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds

GRADIENTS = ('four_neighbor', 'horn')


def compute_slope_degrees(
    elevation: np.ndarray,
    cell_size_x: float,
    cell_size_y: float,
    gradient: str = 'four_neighbor',
) -> np.ndarray:
    """Slope angle in degrees of every cell of an elevation array.

    Parameters
    ----------
    elevation : numpy.ndarray
        Two-dimensional elevations, in the same unit as the cell sizes
        (meters). NaN marks a cell without a value.
    cell_size_x, cell_size_y : float
        Cell width and height, positive.
    gradient : {'four_neighbor', 'horn'}
        `four_neighbor`: central differences over the left and right,
        and the upper and lower neighbor. `horn`: Horn's 3 by 3
        weighted differences.

    Returns
    -------
    numpy.ndarray
        float64 slope in degrees, 0 for a flat cell. NaN on the outer
        ring of cells (a neighbor is missing) and wherever a neighbor
        the gradient reads is NaN.

    Raises
    ------
    ValueError
        For an unknown *gradient* or a cell size that is not positive.
    """
    if gradient not in GRADIENTS:
        raise ValueError(f'gradient must be one of {GRADIENTS}, got {gradient!r}.')
    if not (cell_size_x > 0 and cell_size_y > 0):
        raise ValueError('Cell sizes must be positive.')
    z = np.pad(np.asarray(elevation, dtype=np.float64), 1, constant_values=np.nan)
    # Shifted views of the padded array: n is the row above (north),
    # s below, w to the left, e to the right.
    n = z[:-2, 1:-1]
    s = z[2:, 1:-1]
    w = z[1:-1, :-2]
    e = z[1:-1, 2:]
    if gradient == 'four_neighbor':
        dz_dx = (e - w) / (2 * cell_size_x)
        dz_dy = (n - s) / (2 * cell_size_y)
    else:
        nw, ne = z[:-2, :-2], z[:-2, 2:]
        sw, se = z[2:, :-2], z[2:, 2:]
        dz_dx = ((ne + 2 * e + se) - (nw + 2 * w + sw)) / (8 * cell_size_x)
        dz_dy = ((nw + 2 * n + ne) - (sw + 2 * s + se)) / (8 * cell_size_y)
    return np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))


def warp_elevation(
    dem_path,
    bounds: tuple,
    crs,
    cell_size_m: float,
    resampling: str = 'bilinear',
) -> tuple[np.ndarray, object]:
    """Warp the part of a DEM under *bounds* onto a square metric grid.

    The grid's origin is snapped to a multiple of *cell_size_m*, so two
    runs over overlapping bounds share their cells, and it reaches one
    cell beyond *bounds* on every side, so a cell at the edge of
    *bounds* still has the neighbors a gradient reads.

    Parameters
    ----------
    dem_path : str or Path
        Single-band elevation raster, any CRS. Its nodata cells become
        NaN.
    bounds : tuple of float
        (minx, miny, maxx, maxy) in *crs*.
    crs
        Target CRS; projected, in meters.
    cell_size_m : float
        Cell size of the grid.
    resampling : str
        A `rasterio.warp.Resampling` name (`bilinear`, `nearest`,
        `average`, `cubic`).

    Returns
    -------
    elevation : numpy.ndarray
        float64 elevations, NaN where the DEM has none.
    transform : affine.Affine
        Transform of *elevation* in *crs*.

    Raises
    ------
    ValueError
        If *crs* is geographic or *cell_size_m* is not positive.
    """
    dst_crs = rasterio.crs.CRS.from_user_input(crs)
    if dst_crs.is_geographic:
        raise ValueError('Slope needs a projected CRS in meters.')
    if not cell_size_m > 0:
        raise ValueError('cell_size_m must be positive.')
    minx = math.floor(bounds[0] / cell_size_m) * cell_size_m - cell_size_m
    miny = math.floor(bounds[1] / cell_size_m) * cell_size_m - cell_size_m
    maxx = math.ceil(bounds[2] / cell_size_m) * cell_size_m + cell_size_m
    maxy = math.ceil(bounds[3] / cell_size_m) * cell_size_m + cell_size_m
    width = round((maxx - minx) / cell_size_m)
    height = round((maxy - miny) / cell_size_m)
    dst_transform = from_origin(minx, maxy, cell_size_m, cell_size_m)
    out = np.full((height, width), np.nan, dtype=np.float64)

    with rasterio.open(dem_path) as src:
        # Read only the source window under the grid, two source cells
        # wider so the resampling kernel has its neighbors at the edge.
        src_bounds = transform_bounds(dst_crs, src.crs, minx, miny, maxx, maxy)
        window = from_bounds(*src_bounds, transform=src.transform)
        window = (
            Window(
                window.col_off - 2,
                window.row_off - 2,
                window.width + 4,
                window.height + 4,
            )
            .round_offsets(op='floor')
            .round_lengths(op='ceil')
        )
        window = window.intersection(Window(0, 0, src.width, src.height))
        data = src.read(1, window=window).astype(np.float64)
        if src.nodata is not None and not np.isnan(src.nodata):
            data[data == src.nodata] = np.nan
        reproject(
            data,
            out,
            src_transform=src.window_transform(window),
            src_crs=src.crs,
            src_nodata=np.nan,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=np.nan,
            resampling=Resampling[resampling],
        )
    return out, dst_transform


def write_slope_raster(
    dem_path,
    out_path,
    bounds: tuple,
    crs,
    cell_size_m: float = 30.0,
    gradient: str = 'four_neighbor',
    resampling: str = 'bilinear',
) -> Path:
    """Write the slope in degrees of the DEM under *bounds* as a GeoTIFF.

    The DEM is warped onto a *cell_size_m* grid in *crs*
    (:func:`warp_elevation`) and its slope computed there
    (:func:`compute_slope_degrees`). The file is float32 with NaN as
    nodata. Its outer ring of cells is NaN, so *bounds* themselves are
    covered.

    Parameters
    ----------
    dem_path : str or Path
        Elevation raster, in meters.
    out_path : str or Path
        GeoTIFF to write.
    bounds, crs, cell_size_m, resampling
        As for :func:`warp_elevation`.
    gradient : {'four_neighbor', 'horn'}
        As for :func:`compute_slope_degrees`.

    Returns
    -------
    Path
        *out_path*.
    """
    elevation, transform = warp_elevation(
        dem_path, bounds, crs, cell_size_m, resampling=resampling
    )
    slope = compute_slope_degrees(elevation, cell_size_m, cell_size_m, gradient)
    out_path = Path(out_path)
    with rasterio.open(
        out_path,
        'w',
        driver='GTiff',
        height=slope.shape[0],
        width=slope.shape[1],
        count=1,
        dtype='float32',
        crs=rasterio.crs.CRS.from_user_input(crs),
        transform=transform,
        nodata=float('nan'),
        compress='deflate',
    ) as dst:
        dst.write(slope.astype('float32'), 1)
    return out_path
