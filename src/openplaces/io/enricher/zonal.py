"""
Enrichment steps for zonal statistics.
"""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import rasterio
from shapely.geometry import box

from openplaces.core.schema import AdminId
from openplaces.geo.raster import (
    compute_class_shares,
    sample_exactextract,
    sample_rasterized,
    sample_rasterstats,
)
from openplaces.io.enricher import EnrichState, _register
from openplaces.io.readers import get_dataset
from openplaces.path import resolve_raster_path
from openplaces.recipe import get_recipe_by_id, get_save_admin_level

_METHODS = {
    'exactextract': sample_exactextract,
    'rasterstats': sample_rasterstats,
    'rasterized': sample_rasterized,
}


def resolve_raster_reference(
    state: EnrichState,
    raster_path: str | None = None,
    raster_recipe_id: str | None = None,
    layer: str | None = None,
    year: int | str | None = None,
    raster_admin_id=None,
    partition: str | None = None,
):
    """Return the raster file a step should sample, by path or by recipe.

    A recipe names a raster in one of two ways. *raster_path* is a
    location under the configured external directory (or absolute), for products
    placed by hand. *raster_recipe_id* names a raster dataset recipe,
    optionally with a derived *layer* and *year* (a ``{layer}_{year}``
    partition written by the Ingester's ``derived_layers``), or with a
    *year* alone for a recipe ingested one file per year
    (`download_by: partition: year`); the file is
    looked up at the admin unit of that recipe's save level that contains
    the unit being enriched, so a department-wide raster serves every
    municipality inside it. Naming a recipe rather than a path is what
    lets the DAG see the dependency.

    Exactly one of *raster_path* and *raster_recipe_id* is required.
    *raster_admin_id* names the raster's own admin unit outright, for a
    spine processed at a coarser level than the raster is saved at (a
    national transaction spine against a departmental product), where
    truncation cannot find it. *partition* names one download partition
    of *raster_recipe_id* outright (a month of a recipe ingested one
    file per month); it excludes *layer* and *year*.
    """
    if (raster_path is None) == (raster_recipe_id is None):
        raise ValueError('Pass exactly one of raster_path and raster_recipe_id.')
    if partition is not None and (
        raster_path is not None or layer is not None or year is not None
    ):
        raise ValueError(
            'partition names a partition of raster_recipe_id; it excludes '
            'raster_path, layer and year.'
        )
    if raster_path is not None:
        return resolve_raster_path(raster_path)

    recipe = get_recipe_by_id(raster_recipe_id)
    # A raster ingested one file per year (`download_by: partition:
    # year`) is read by its year alone; a derived layer needs both.
    partition_year = None
    if layer is None and year is not None and _partitioned_by_year(recipe):
        partition_year = year
    save_level = get_save_admin_level(recipe)
    if raster_admin_id is not None:
        admin_id = AdminId(raster_admin_id)
    else:
        admin_id = state.admin_id
        if admin_id is not None and admin_id.get_level() > save_level:
            admin_id = admin_id.truncate_to_level(save_level)
        elif admin_id is not None and admin_id.get_level() < save_level:
            raise ValueError(
                f'{raster_recipe_id} saves at admin level {save_level}, coarser '
                f'units like {admin_id} cannot be resolved to one; pass '
                'raster_admin_id.'
            )
    partition_id = None
    if partition is not None:
        partition_id = str(partition)
    elif partition_year is not None:
        partition_id = str(partition_year)
    elif layer is not None or year is not None:
        if layer is None or year is None:
            raise ValueError('layer and year go together for a derived raster.')
        partition_id = f'{layer}_{year}'
    return get_dataset(recipe, admin_id, partition_id=partition_id)


def _partitioned_by_year(recipe) -> bool:
    """Whether a raster recipe saves one file per year."""
    download_by = recipe.get('download_by') or {}
    return isinstance(download_by, dict) and download_by.get('partition') == 'year'


def sample_raster(
    state: EnrichState,
    raster_path: str | None,
    raster_key: str,
    stat: str,
    column: str | None = None,
    method: str = 'exactextract',
    raster_recipe_id: str | None = None,
    layer: str | None = None,
    year: int | str | None = None,
    raster_admin_id=None,
) -> EnrichState:
    """Sample a raster over the spine's polygons and write *column*.

    Parameters
    ----------
    raster_path : str, optional
        Path to the raster file, relative to the external directory or
        absolute.
        Alternatively name a recipe through *raster_recipe_id*.
    raster_key : str
        Label used to build the default column name and (for
        ``method='exactextract'``) passed to
        :func:`~openplaces.geo.raster.zonal_stats_with_exactextract` as the
        output column prefix.
    stat : str
        Statistic to compute (e.g. ``'mean'``, ``'max'``). ``'exactextract'``
        and ``'rasterstats'`` accept whatever their respective libraries
        support; ``'rasterized'`` supports ``mean``, ``max``, ``min``,
        ``sum``, ``std``, ``count``.
    column : str, optional
        Evidence column name. Defaults to ``f'{raster_key}_{stat}'``.
    method : {'exactextract', 'rasterstats', 'rasterized'}
        Zonal-statistics implementation (see
        :mod:`openplaces.geo.raster`). ``'exactextract'`` (default) is the
        most accurate (fractional pixel-area weighting). ``'rasterstats'``
        uses the ``rasterstats`` library. ``'rasterized'`` burns parcels to
        the raster grid and aggregates with numpy.
    raster_recipe_id : str, optional
        Raster dataset recipe to sample instead of a path; with *layer*
        and *year*, one of its derived layers. See
        :func:`resolve_raster_reference`.
    layer, year : optional
        Derived layer name and year under *raster_recipe_id*.
    raster_admin_id : str, optional
        Admin unit the raster is saved for, when it cannot be inferred
        from the unit being enriched.
    """
    raster_path = resolve_raster_reference(
        state, raster_path, raster_recipe_id, layer, year, raster_admin_id
    )

    if method not in _METHODS:
        raise ValueError(f'method must be one of {list(_METHODS)}, got {method!r}')
    column = column or f'{raster_key}_{stat}'

    spine = state.spine
    if not isinstance(spine, gpd.GeoDataFrame):
        raise ValueError(
            "This step requires spine geometry; set 'spine_geom: true' on "
            'the enrich recipe.'
        )

    with rasterio.open(raster_path) as src:
        raster_crs = src.crs
        raster_bounds = tuple(src.bounds)

    if method == 'rasterized':
        parcels_r = _spine_in_raster_crs(state, spine, raster_crs, raster_bounds)
    else:
        parcels_r = _polygons_on_raster(spine, raster_crs, raster_bounds)

    if parcels_r.empty:
        state.evidence[column] = pd.NA
        return state

    if method == 'rasterized':
        values = sample_rasterized(
            parcels_r, raster_path, raster_key, stat, grid_cache=state.grid_cache
        )
    else:
        values = _METHODS[method](parcels_r, raster_path, raster_key, stat)
    state.evidence[column] = values.reindex(state.evidence.index)
    return state


def _polygons_on_raster(spine, raster_crs, raster_bounds):
    """The spine's polygons in *raster_crs* that touch the raster's bounds."""
    parcels_r = spine.to_crs(raster_crs)
    parcels_r = parcels_r[
        parcels_r.geometry.geom_type.isin(['Polygon', 'MultiPolygon'])
    ]
    return parcels_r[parcels_r.intersects(box(*raster_bounds))]


def _spine_in_raster_crs(state, spine, raster_crs, raster_bounds):
    """`_polygons_on_raster`, computed once per spine, CRS and extent.

    Every year of an annual layer shares the CRS and extent, so this
    returns one and the same frame for all of them, which is what lets
    `sample_rasterized` find its burned grid again (it keys on that
    frame's identity). The entry holds *spine* and is checked with
    `is`: an id() is reused only after its object is gone, and enrich
    steps write evidence, never the spine.
    """
    key = (
        'spine_in_raster_crs',
        id(spine),
        raster_crs.to_wkt() if raster_crs is not None else None,
        raster_bounds,
    )
    hit = state.grid_cache.get(key)
    if hit is not None and hit[0] is spine:
        return hit[1]
    parcels_r = _polygons_on_raster(spine, raster_crs, raster_bounds)
    state.grid_cache[key] = (spine, parcels_r)
    return parcels_r


def _raster_column(arguments) -> list[str]:
    """The evidence column, `{raster_key}_{stat}` unless one is named.

    *stat* defaults differ by step, so the caller's default is read
    from *arguments*, which carry the step's own defaults.
    """
    if arguments.get('column'):
        return [arguments['column']]
    if arguments.get('raster_key') is None:
        return []
    return [f'{arguments["raster_key"]}_{arguments.get("stat")}']


# Enrich steps write and never decide: a run over some sub-units
# merges with the stored output, which keeps the rows it did not
# reach (Enricher.run).
@_register('sample_raster_at_centroids', reads=['geometry'], writes=['{column}'])
def sample_raster_at_centroids(
    state: EnrichState,
    raster_recipe_id: str,
    column: str,
    admin_id: str | None = None,
) -> EnrichState:
    """Write the raster value under each entity's centroid as *column*.

    For entities far smaller than a raster cell (building footprints on a
    480 m grid), the cell under the centroid is the zonal mean, without
    the cost of a polygon overlay per entity.

    Parameters
    ----------
    raster_recipe_id : str
        Dataset recipe of the raster (`is_raster: true`).
    column : str
        Evidence column name.
    admin_id : str, optional
        Admin unit the raster recipe is stored under. Default: the unit
        of the raster recipe's save level that contains the unit being
        enriched (see :func:`resolve_raster_reference`).

    Raises
    ------
    ValueError
        If the raster recipe does not cover the unit being enriched, so
        that a unit of one country never reads another country's raster.
    """
    import numpy as np

    spine = state.spine
    if not isinstance(spine, gpd.GeoDataFrame):
        raise ValueError(
            "This step requires spine geometry; set 'spine_geom: true' on "
            'the enrich recipe.'
        )
    raster_path = resolve_raster_reference(
        state, raster_recipe_id=raster_recipe_id, raster_admin_id=admin_id
    )
    with rasterio.open(raster_path) as src:
        points = spine.to_crs(src.crs).geometry.centroid
        rows, cols = rasterio.transform.rowcol(
            src.transform, points.x.to_numpy(), points.y.to_numpy()
        )
        rows, cols = np.asarray(rows), np.asarray(cols)
        inside = (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)
        values = np.full(len(points), np.nan)
        band = src.read(1)
        values[inside] = band[rows[inside], cols[inside]]
        if src.nodata is not None:
            values[values == src.nodata] = np.nan
    state.evidence[column] = pd.Series(values, index=points.index).reindex(
        state.evidence.index
    )
    return state


@_register('zonal_stats', reads=['geometry'], writes=[_raster_column])
def zonal_stats(
    state: EnrichState,
    raster_key: str,
    raster_path: str | None = None,
    stat: str = 'mean',
    column: str | None = None,
    method: str = 'exactextract',
    raster_recipe_id: str | None = None,
    layer: str | None = None,
    year: int | str | None = None,
    raster_admin_id=None,
) -> EnrichState:
    """Compute per-parcel zonal statistics from a raster (elevation, slope, ...).

    See :func:`sample_raster` for parameter details.
    """
    return sample_raster(
        state,
        raster_path,
        raster_key,
        stat,
        column,
        method,
        raster_recipe_id=raster_recipe_id,
        layer=layer,
        year=year,
        raster_admin_id=raster_admin_id,
    )


_COMBINATIONS = ('mean', 'sum')


# One step for several rasters, where zonal_stats writes one column per
# raster: a seasonal normal is defined over three monthly rasters, and
# a column per month would put twelve columns nobody asked for into the
# registry. The mean over a polygon is linear, so combining the
# per-raster means equals the mean of a combined raster wherever the
# rasters share their cells without a value, and no combined raster has
# to be written.
@_register('combine_raster_means', reads=['geometry'], writes=['{column}'])
def combine_raster_means(
    state: EnrichState,
    raster_recipe_id: str,
    partitions: list,
    column: str,
    combine: str = 'mean',
    raster_admin_id=None,
) -> EnrichState:
    """Combine each entity's mean over several rasters into *column*.

    Each raster is one partition of *raster_recipe_id* (a month of a
    recipe ingested one file per month). For every partition the mean
    of the raster's cells over the entity's polygon is measured, each
    cell weighted by the fraction of it inside the polygon
    (exactextract), cells without a value counting in neither part. The
    per-partition means are then combined: their plain mean (`mean`,
    every partition weighing the same, whatever the number of days of
    its month) or their sum (`sum`). An entity without a value in any
    one partition gets a missing value, never a combination of the
    others.

    Parameters
    ----------
    raster_recipe_id : str
        Raster dataset recipe downloaded by partition.
    partitions : list of str
        Partition ids of *raster_recipe_id* to combine, at least one,
        none repeated.
    column : str
        Evidence column name.
    combine : {'mean', 'sum'}
        How the per-partition means are combined. Default `mean`.
    raster_admin_id : str, optional
        Admin unit the rasters are saved for, when it cannot be
        inferred from the unit being enriched (see
        :func:`resolve_raster_reference`).

    Raises
    ------
    ValueError
        Without spine geometry, for an unknown *combine*, or for an
        empty or repeating *partitions*.
    """
    if combine not in _COMBINATIONS:
        raise ValueError(f'combine must be one of {_COMBINATIONS}, got {combine!r}')
    if isinstance(partitions, str) or not partitions:
        raise ValueError('partitions lists at least one partition id.')
    partitions = [str(p) for p in partitions]
    if len(set(partitions)) != len(partitions):
        raise ValueError(f'partitions repeats an id: {partitions}')
    spine = state.spine
    if not isinstance(spine, gpd.GeoDataFrame):
        raise ValueError(
            "This step requires spine geometry; set 'spine_geom: true' on "
            'the enrich recipe.'
        )

    means = []
    for partition in partitions:
        raster_path = resolve_raster_reference(
            state,
            raster_recipe_id=raster_recipe_id,
            raster_admin_id=raster_admin_id,
            partition=partition,
        )
        with rasterio.open(raster_path) as src:
            raster_crs = src.crs
            raster_bounds = tuple(src.bounds)
        # Reprojected once where the partitions share CRS and extent.
        polygons = _spine_in_raster_crs(state, spine, raster_crs, raster_bounds)
        if polygons.empty:
            values = pd.Series(float('nan'), index=state.evidence.index)
        else:
            values = sample_exactextract(polygons, raster_path, column, 'mean')
            values = values.reindex(state.evidence.index)
        means.append(values.astype('float64').rename(partition))

    table = pd.concat(means, axis=1)
    # skipna=False: one partition without a value leaves the entity
    # without one.
    if combine == 'mean':
        state.evidence[column] = table.mean(axis=1, skipna=False)
    else:
        state.evidence[column] = table.sum(axis=1, skipna=False)
    return state


def _class_share_columns(classes, sums) -> dict:
    """The step's output columns, each mapped to the class codes it sums.

    Raises
    ------
    ValueError
        For an empty *classes*, a code that is not an integer, a sum
        without codes, or a column named twice.
    """
    if not classes:
        raise ValueError('classes maps at least one class code to a column.')
    columns = {}
    for code, column in classes.items():
        columns.setdefault(column, []).append(code)
        if len(columns[column]) > 1:
            raise ValueError(f'Column {column!r} is named for two classes.')
    for column, codes in (sums or {}).items():
        if column in columns:
            raise ValueError(f'Column {column!r} is named twice.')
        if not codes:
            raise ValueError(f'The sum {column!r} lists no class codes.')
        columns[column] = list(codes)
    for column, codes in columns.items():
        for code in codes:
            if isinstance(code, bool) or not isinstance(code, int):
                raise ValueError(
                    f'Class codes are integers; {column!r} lists {code!r}.'
                )
    return columns


# Writes a column per class and per sum, so it is its own step rather
# than an option of zonal_stats, whose one `stat` names one column.
@_register(
    'measure_class_shares',
    reads=['geometry'],
    writes=['{classes:values}', '{sums:keys}'],
)
def measure_class_shares(
    state: EnrichState,
    classes: dict,
    sums: dict | None = None,
    raster_path: str | None = None,
    raster_recipe_id: str | None = None,
    year: int | str | None = None,
    raster_admin_id=None,
) -> EnrichState:
    """Measure each entity's area share of the classes of a categorical raster.

    One exactextract pass over the spine's polygons measures every
    class at once (`geo.raster.compute_class_shares`): a share is the
    part of the polygon's area covered by cells of that class, over
    the part covered by cells with any value, each cell weighted by
    the fraction of it inside the polygon. Nodata cells count in
    neither part, so a polygon partly on nodata gets the shares of its
    valid area and a polygon entirely on nodata (or off the raster)
    gets missing values, never 0. Every class the raster holds counts
    in the denominator, listed or not; in a land-cover product open
    water is a class like any other, so a lakefront parcel's shares
    are of its whole covered area, water included. A listed class
    absent from a polygon is 0.

    Each polygon is measured on its own, so overlapping polygons each
    get their full measure and a value does not depend on which other
    entities share the run. In a series recipe the step therefore
    measures only the entities a period's requests name.

    Parameters
    ----------
    classes : dict
        Class code (int) to output column, e.g. `41:
        land_cover_forest_deciduous_share`.
    sums : dict, optional
        Output column to a list of class codes whose shares it adds,
        e.g. `land_cover_forest_share: [41, 42, 43]`. A code need not
        be listed in *classes*. Missing where the polygon has no valid
        cell, as the classes are.
    raster_path, raster_recipe_id, year, raster_admin_id
        The raster, as for :func:`zonal_stats`; with a recipe ingested
        one file per year, *year* names the file.

    Raises
    ------
    ValueError
        Without spine geometry, or for a malformed *classes* or *sums*.
    """
    columns = _class_share_columns(classes, sums)
    spine = state.spine
    if not isinstance(spine, gpd.GeoDataFrame):
        raise ValueError(
            "This step requires spine geometry; set 'spine_geom: true' on "
            'the enrich recipe.'
        )
    raster_path = resolve_raster_reference(
        state, raster_path, raster_recipe_id, None, year, raster_admin_id
    )
    with rasterio.open(raster_path) as src:
        raster_crs = src.crs
        raster_bounds = tuple(src.bounds)
    # Reprojected once per unit and raster grid (every year of an
    # annual product shares it), then cut to the entities asked for.
    polygons = _spine_in_raster_crs(state, spine, raster_crs, raster_bounds)
    if state.entities is not None:
        polygons = polygons[polygons.index.isin(state.entities)]

    codes = sorted({code for codes in columns.values() for code in codes})
    shares = compute_class_shares(polygons, raster_path, codes)
    for column, column_codes in columns.items():
        values = shares[column_codes].sum(axis=1, min_count=1)
        state.evidence[column] = values.reindex(state.evidence.index)
    return state


# Each polygon is measured alone (exactextract), so the series loop may
# hand this step only the entities a period's requests name.
measure_class_shares.measures_each_entity_alone = True
