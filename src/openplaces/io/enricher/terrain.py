"""
Enrichment step for slope, derived from an elevation raster per run.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import geopandas as gpd

from openplaces.geo.terrain import GRADIENTS, write_slope_raster
from openplaces.io.enricher import EnrichState, _register
from openplaces.io.enricher.zonal import resolve_raster_reference, sample_raster


# The slope raster is computed for the unit's extent and sampled at
# once, then deleted: at 30 m a county's grid takes seconds to derive,
# so keeping it would only add a derived file to the cache that the
# DEM's own ingest does not know about.
@_register('measure_slope', reads=['geometry'], writes=['{column}'])
def measure_slope(
    state: EnrichState,
    raster_recipe_id: str | None = None,
    raster_path: str | None = None,
    column: str = 'slope',
    stat: str = 'mean',
    cell_size_m: float = 30.0,
    gradient: str = 'four_neighbor',
    resampling: str = 'bilinear',
    crs: str | None = None,
    method: str = 'exactextract',
    raster_admin_id=None,
) -> EnrichState:
    """Measure each entity's slope, in degrees, from an elevation raster.

    The elevation raster under the spine's extent is warped onto a
    square grid of *cell_size_m* cells in a metric CRS (bilinear by
    default), the slope angle of every cell is computed from its
    neighbors (`geo.terrain.compute_slope_degrees`), and *stat* of
    those cells is taken over each polygon as `zonal_stats` does (by
    default exactextract, each cell weighted by the fraction of it
    inside the polygon). Cells next to a missing elevation have no
    slope and count in neither the sum nor the weight, so a polygon on
    the edge of the elevation raster gets the slope of its covered
    part, and a polygon with no covered cell gets missing.

    The defaults reproduce the `places` predictor `slope`: 30 m cells
    and central differences over the four edge neighbors of a cell
    (Google Earth Engine's `ee.Terrain.slope`). `places` computed on
    the CONUS Albers grid (EPSG:5070); the default CRS here is the UTM
    zone of the unit, which keeps angles true in any country.

    Parameters
    ----------
    raster_recipe_id, raster_path, raster_admin_id
        The elevation raster, in meters, as for `zonal_stats`: a raster
        dataset recipe (which gives the DAG the dependency) or a path.
    column : str
        Evidence column.
    stat : str
        Statistic over the polygon's cells, as for `zonal_stats`.
    cell_size_m : float
        Cell size of the grid the slope is computed on.
    gradient : {'four_neighbor', 'horn'}
        Difference scheme (`geo.terrain`).
    resampling : str
        How elevations are warped onto the grid (a
        `rasterio.warp.Resampling` name).
    crs : str, optional
        Metric CRS of the grid; the UTM zone of the spine when not given.
    method : {'exactextract', 'rasterstats', 'rasterized'}
        Zonal-statistics back end, as for `zonal_stats`.

    Raises
    ------
    ValueError
        Without spine geometry, for an unknown *gradient*, or for a
        geographic *crs*.
    """
    if gradient not in GRADIENTS:
        raise ValueError(f'gradient must be one of {GRADIENTS}, got {gradient!r}.')
    spine = state.spine
    if not isinstance(spine, gpd.GeoDataFrame):
        raise ValueError(
            "This step requires spine geometry; set 'spine_geom: true' on "
            'the enrich recipe.'
        )
    dem_path = resolve_raster_reference(
        state, raster_path, raster_recipe_id, None, None, raster_admin_id
    )
    polygons = spine[spine.geometry.notna() & ~spine.geometry.is_empty]
    if polygons.empty:
        state.evidence[column] = float('nan')
        return state
    grid_crs = crs if crs is not None else polygons.estimate_utm_crs()
    bounds = tuple(polygons.to_crs(grid_crs).total_bounds)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        slope_path = write_slope_raster(
            dem_path,
            Path(tmp) / 'slope.tif',
            bounds,
            grid_crs,
            cell_size_m=cell_size_m,
            gradient=gradient,
            resampling=resampling,
        )
        return sample_raster(
            state, str(slope_path), column, stat, column=column, method=method
        )
