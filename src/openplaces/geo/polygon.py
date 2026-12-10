"""
polygon.py

Core geometry and polygon operations on GeoDataFrames and Shapely geometries.
No recipe, admin, or heavy I/O dependencies.
"""

import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import shapely
import shapely.ops
from polylabel import polylabel
from shapely.geometry import MultiPolygon, Point, Polygon

from openplaces.core.constants import AC_TO_HA, M2_PER_AREA_UNIT, M2_TO_SQFT
from openplaces.geo.crs_transforms import get_or_resolve_crs_transform
from openplaces.table import reduce_groups, require_unique_index

PROJ4 = {
    'ortho': '+proj=ortho +lat_0={LAT} +lon_0={LON} +x_0=0 +y_0=0 '
    '+ellps=WGS84 +units=m +no_defs',
    'aeqd': '+proj=aeqd +lat_0={LAT} +lon_0={LON} +x_0=0 +y_0=0 '
    '+datum=WGS84 +units=m +no_defs',
    'moon': '+proj=nsper +h=384400000 +lon_0={LON} +lat_0={LAT} +ellps=WGS84',
    'landsat': '+proj=nsper +h=705000 +lon_0={LON} +lat_0={LAT} +ellps=WGS84',
    'eck': '+proj=eck4 +ellps=WGS84',
}


def local_metric_crs(gdf):
    """Return a meter-based CRS centered on *gdf*, valid anywhere on Earth.

    Builds an Azimuthal Equidistant projection centered on the data's bounding-box
    center, so meter distances are accurate for a local (admin-unit scale) extent
    regardless of hemisphere, UTM zone, or the antimeridian. Use this for
    distance-based operations (nearest-neighbor, ``dwithin`` queries, DBSCAN eps)
    on data that may be stored in a geographic CRS.

    Prefer this over ``GeoDataFrame.estimate_utm_crs()`` when robustness to
    equator/zone boundaries matters; AEQD is recentered per dataset so those are
    not special cases. For area (not distance) use an equal-area CRS via
    ``get_areas`` instead.

    Parameters
    ----------
    gdf : GeoDataFrame or GeoSeries
        Geometries to find a local projection for. Reprojected to EPSG:4326 to
        read longitude/latitude bounds; the input is not modified.
    """
    geographic = gdf.geometry if isinstance(gdf, gpd.GeoDataFrame) else gdf
    if geographic.crs is not None and geographic.crs.to_epsg() != 4326:
        geographic = geographic.to_crs(4326)
    minx, miny, maxx, maxy = geographic.total_bounds
    lon, lat = (minx + maxx) / 2, (miny + maxy) / 2
    return pyproj.CRS.from_proj4(PROJ4['aeqd'].format(LAT=lat, LON=lon))


def reproject(gdf, crs, pinned=True):
    """Reproject *gdf* to *crs*, using a deterministic, git-pinned operation.

    Plain `to_crs()` lets PROJ dynamically resolve the "best available"
    operation for a CRS pair -- for a datum change (e.g. NAD83-based state
    plane to WGS84), that resolution can silently pick a much lower-accuracy
    operation depending on network access and which grid files happen to be
    cached locally, with no error, only an easily-missed `UserWarning`. This
    surfaced as a several-cm-to-decimeter mismatch between two independently
    ingested vintages of the same parcels. See `openplaces.geo.crs_transforms`
    for the registry this pins against.

    Parameters
    ----------
    gdf : GeoDataFrame or GeoSeries
        Geometries to reproject.
    crs : Any
        Target CRS, in any form `pyproj.CRS` accepts.
    pinned : bool, default True
        If True (default), use the operation registered for `(gdf.crs, crs)`
        in `geo.crs_transforms`, resolving and registering it on first use if
        not already present. If False, use plain `to_crs()` instead -- PROJ's
        dynamic resolution, no registry involved.

    Returns
    -------
    GeoDataFrame or GeoSeries
        Same type as *gdf*, reprojected to *crs*.
    """
    if gdf.crs is None or not pinned or pyproj.CRS(gdf.crs) == pyproj.CRS(crs):
        return gdf.to_crs(crs)

    entry = get_or_resolve_crs_transform(gdf.crs, crs)
    transformer = pyproj.Transformer.from_pipeline(entry['operation_definition'])
    is_frame = isinstance(gdf, gpd.GeoDataFrame)
    geometry = gdf.geometry.values if is_frame else gdf.values
    transformed = shapely.transform(geometry, transformer.transform, interleaved=False)
    geoseries = gpd.GeoSeries(transformed, index=gdf.index, crs=crs)
    if not is_frame:
        return geoseries
    result = gdf.copy()
    result[result.geometry.name] = geoseries
    return result


def fix_polygons(gdf):
    """Fix invalid geometries in a GeoDataFrame using make_valid.

    A geometry carrying a non-finite coordinate is blanked rather than
    repaired. `shapely.make_valid` raises `GEOSException` on one instead
    of returning a usable shape, so a single such row would otherwise
    abort a whole ingest -- and it is not a hypothetical: a source that
    has one of a point's two coordinates but not the other emits
    `POINT (31.995378 NaN)` (measured: 9 rows in the first 400,000 of the
    Texas Shovels permit export, none at all in the North Carolina one,
    which is why this only surfaces on some sources). A vertex at an
    unknown coordinate carries the same information as no geometry at
    all, and :func:`has_geometry` already filters missing geometries, so
    blanking loses nothing a caller could have used.

    Parameters
    ----------
    gdf : GeoDataFrame
        GeoDataFrame that may have invalid geometries.
    """
    gdf = gdf.copy()
    geometry = gdf.geometry
    invalid = (~geometry.is_valid) & geometry.notna()
    if not invalid.any():
        return gdf

    values = geometry[invalid].values
    # Only the already-invalid subset is scanned, so the coordinate pull
    # stays proportional to the damage rather than to the dataset.
    coords, index = shapely.get_coordinates(values, return_index=True)
    broken = np.zeros(len(values), dtype=bool)
    nonfinite = ~np.isfinite(coords).all(axis=1)
    if nonfinite.any():
        broken[np.unique(index[nonfinite])] = True

    repaired = np.empty(len(values), dtype=object)
    repaired[broken] = None
    if (~broken).any():
        repaired[~broken] = shapely.make_valid(values[~broken])
    gdf.loc[invalid, 'geometry'] = repaired
    return gdf


def has_geometry(gdf):
    """Get boolean Series identifying entries with valid geometries

    Returns True for entries with non-empty and non-null geometries.

    Parameters
    ----------
    gdf : GeoDataFrame or GeoSeries
        Input Geodataframe or Geoseries
    """

    # Silence the warnings about the behavior of .notna()
    # filterwarnings('ignore', 'GeoSeries.notna', UserWarning)

    if isinstance(gdf, gpd.GeoDataFrame):
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', 'GeoSeries.notna', UserWarning)
            return ~gdf['geometry'].is_empty & gdf['geometry'].notna()
    elif isinstance(gdf, gpd.GeoSeries):
        return ~gdf.is_empty & gdf.notna()
    else:
        raise ValueError('Not a Geodataframe or Geoseries: ' + str(gdf))


def clean_polygons(gdf):
    """Return GeoDataFrame with only clean and valid polygons

    Attempts to fix (zero-buffer) invalid polygons and drops empty
    polygons (and those with unfixable errors).
    """

    original_len = len(gdf)
    gdf = gdf.copy()

    # 1. Remove null geometries and fix any invalid geometries
    gdf = gdf[has_geometry(gdf)]

    if (~gdf.geometry.is_valid).any():
        gdf = fix_polygons(gdf)

    # Drop invalid geometries
    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.is_valid]

    removed = original_len - len(gdf)
    if removed > 0:
        warnings.warn(
            f'clean_geometry: removed {removed} of {original_len} features '
            f'(null, empty, invalid, or non-polygon geometries). '
            f'{len(gdf)} features remain.',
            stacklevel=3,
        )

    return gdf


def dissolve_by_key(gdf, key: str):
    """Fold the rows that share a source key into one row each.

    For a source that draws one record as several polygon rows and
    repeats the record's values on each (Florida DEP's state-owned lands
    layer repeats one acquisition's price on every polygon of it). The
    folded row's geometry is the union of its rows' polygons. Every
    other column keeps its value only where all rows of the key state
    the same one, a missing value counting as a value: a column the rows
    disagree on is left missing, never taken from one of them and never
    filled from another row of the key.

    Only the source's own key groups rows. Nothing is grouped by
    location, contiguity or by values the rows happen to share.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        Rows to fold.
    key : str
        Column naming the record each row belongs to. Rows where it is
        missing, and rows alone on their key, pass through unchanged.

    Returns
    -------
    tuple of (geopandas.GeoDataFrame, int, int, pandas.Series)
        The frame with one row per key (each folded row keeps the index
        label of the key's first row, and rows keep their input order),
        the number of rows folded, the number of rows they became, and
        per column the number of keys whose rows disagreed, so that the
        column was left missing on the folded row.
    """
    if key not in gdf.columns:
        raise ValueError(f'dissolve_by_key: no column {key!r} to dissolve by.')
    geometry = gdf.geometry.name
    shared = gdf[key].notna() & gdf[key].duplicated(keep=False)
    if not shared.any():
        return gdf, 0, 0, pd.Series(dtype='int64')
    members = gdf.loc[shared]
    groups = members.groupby(key, sort=False)
    others = [c for c in members.columns if c not in (key, geometry)]
    # nunique with dropna=False counts a missing value as a value, so a
    # key whose rows are half empty does not agree (L25: no filling
    # from a co-occurring value of the same key).
    agree = groups[others].nunique(dropna=False).eq(1)
    first = members.loc[~members[key].duplicated(keep='first')]
    folded = first[others].set_axis(first[key].to_numpy()).copy()
    n_disagree = (~agree).sum().astype('int64')
    for column in others:
        disagree = ~agree[column].reindex(folded.index).to_numpy()
        if disagree.any():
            folded[column] = folded[column].mask(disagree)
    unions = groups[geometry].agg(lambda s: shapely.union_all(s.to_numpy()))
    folded[key] = folded.index
    folded[geometry] = unions.reindex(folded.index).to_numpy()
    folded.index = pd.Index(first.index, name=gdf.index.name)
    kept = gdf.loc[~shared]
    folded = gpd.GeoDataFrame(folded[list(gdf.columns)], geometry=geometry, crs=gdf.crs)
    result = pd.concat([kept, folded])
    result = result.loc[gdf.index[gdf.index.isin(result.index)]]
    result = gpd.GeoDataFrame(result, geometry=geometry, crs=gdf.crs)
    return result, int(shared.sum()), len(folded), n_disagree


def get_areas(gdf, unit='ha', crs='epsg:6933', mask=None):
    """Compute areas of polygons in a GeoDataFrame

    Parameters
    ----------
    gdf : GeoDataFrame
        Geodataframe with polygons
    unit : str
        Area unit.
        Currently interpreted: 'm2', 'ha', 'km2', 'ac', 'ft2', 'sqft'
    crs : coordinate reference system
        Coordinate system in which computation takes places
        Has to be equal-area and use meters as its unit.
    mask : array-like of bool, optional
        Restrict the computation to these rows only -- reprojection and
        area measurement are skipped (not computed then discarded) for
        excluded rows, which come back NaN. Default: compute for every row.
    """

    if not crs_is_mea(crs):
        raise Exception(
            'Areas can currently only be computed in equal-'
            'area projections that use meters as units. '
            'Requested CRS is: ' + str(crs)
        )

    full_index = gdf.index
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        gdf = gdf.loc[mask]

    gdf = gdf[['geometry']].copy()

    if gdf.crs != crs:
        gdf = gdf.to_crs(crs)

    if unit == 'm2':
        areas = gdf.area.rename('area_m2')
    elif unit == 'ha':
        areas = gdf.area.div(1e4).rename('area_ha')
    elif unit == 'ac':
        areas = gdf.area.div(1e4 * AC_TO_HA).rename('area_ac')
    elif unit == 'km2':
        areas = gdf.area.div(1e6).rename('area_km2')
    elif unit in ['ft2', 'sqft']:
        areas = gdf.area.mul(M2_TO_SQFT).rename(f'area_{unit}')
    elif unit == 'sqmi':
        areas = gdf.area.div(1e4 * AC_TO_HA * 640).rename('area_sqmi')
    else:
        raise Exception('Unit not yet interpreted:' + str(unit))

    if mask is None:
        return areas
    # Place the masked results positionally, never by reindexing: a spine
    # index can carry duplicate labels (identical source geometries share
    # a geo_id), and reindex raises on duplicates.
    out = np.full(len(full_index), np.nan)
    out[mask] = areas.to_numpy()
    return pd.Series(out, index=full_index, name=areas.name)


_AREA_UNITS = ('km2', 'ha', 'm2', 'ac', 'sqft', 'sqmi')


def convert_area(value, from_unit: str, to_unit: str):
    """Convert a raw area value/array (not a per-area rate) between units.

    Complements `get_areas` (computes area directly from geometry in a
    chosen unit). Distinct from `io.transform.convert_area_unit`, which
    converts a *per-area rate* (e.g. a $/m2 price) and is the mathematically
    inverse operation -- do not substitute one for the other.
    """
    for unit in (from_unit, to_unit):
        if unit not in _AREA_UNITS:
            raise ValueError(
                f'Unsupported area unit {unit!r}; must be one of {_AREA_UNITS}.'
            )
    if from_unit == to_unit:
        return value
    return value * M2_PER_AREA_UNIT[from_unit] / M2_PER_AREA_UNIT[to_unit]


def resolve_area(gdf, unit: str = 'm2', column: str | None = None):
    """Resolve each row's area in `unit`.

    Reuses an existing canonical `area_{src_unit}` column when present
    (converted via `convert_area`); computes live from geometry via
    `get_areas` only when none exists.

    Parameters
    ----------
    unit : str
        Desired output unit (default 'm2'); one of `km2`, `ha`, `m2`, `ac`,
        `sqft`.
    column : str, optional
        An explicit column to read, named `area_{src_unit}` (its own unit is
        parsed from that suffix, then converted to `unit`). When None
        (default), auto-detects the first of `area_m2`, `area_ha`,
        `area_km2`, `area_ac`, `area_sqft` present on `gdf`, in that order.
    """

    def _unit_of(col: str) -> str:
        for u in _AREA_UNITS:
            if col == f'area_{u}':
                return u
        raise ValueError(
            f'Column {col!r} is not a recognized area_<unit> column; '
            f'expected one of {[f"area_{u}" for u in _AREA_UNITS]}.'
        )

    if column is not None:
        src_unit = _unit_of(column)
        return convert_area(gdf[column].astype(float).to_numpy(), src_unit, unit)

    for src_unit in _AREA_UNITS:
        col = f'area_{src_unit}'
        if col in gdf.columns:
            return convert_area(gdf[col].astype(float).to_numpy(), src_unit, unit)

    return get_areas(gdf, unit).to_numpy()


def crs_is_mea(crs):
    """Check if projection is an equal-area projection and uses meters.

    Detects Albers Equal Area and Cylindric Equal Area projections.

    Parameters
    ----------
    crs : pyproj CRS
        Coordinate Reference System
    """

    if not isinstance(crs, pyproj.CRS):
        if isinstance(crs, str):
            crs = pyproj.CRS(crs)
        else:
            raise Exception(
                'CRS type not yet implemented in `openplaces.geo.vector.crs_is_mea`: '
                + str(type(crs))
                + ': '
                + str(crs)
            )

    # Scope the suppression: a bare filterwarnings('default') does not
    # restore the caller's filter, it prepends an entry that overrides
    # whatever the caller had set, for the rest of the process.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=UserWarning)
        crs_dict = crs.to_dict()

    return (crs_dict['proj'] in ['cea', 'aea']) and (crs_dict['units'] == 'm')


def get_lat_long_centroids(gdf, crs='epsg:4326', geom=False):
    """Get centroids (lat, long, geometry) in geographic projection.

    Parameters
    ----------
    gdf : GeoDataFrame
        Geodataframe
    crs : projection
        Projection in which centroids will be computed.
        Should be geographic, as 'lat' and 'long' columns are returned.
    geom : bool
        If True, returns GeoDataFrame with point geometries in same
        projection as `gdf`.
    """

    crs_orig = gdf.crs

    gdf = gdf[['geometry']].copy()

    # Project geodataframe to requested projection
    if crs != crs_orig:
        gdf = gdf.to_crs(crs)

    # Suppress the geographic-CRS centroid warning for this call only:
    # filterwarnings('default') afterwards would leave a global entry
    # overriding the caller's own filter rather than restoring it.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=UserWarning)
        gdf['geometry'] = gdf['geometry'].centroid

    gdf['lat'] = gdf.geometry.y
    gdf['long'] = gdf.geometry.x

    if geom and crs != crs_orig:
        gdf = gdf.to_crs(crs_orig)

    return gdf if geom else gdf.drop(columns='geometry')


def get_pois(
    d,
    how='points',
    precision_ratio=0.001,
    prec_min=0.5,
    crs='epsg:3395',
    orthogonal=False,
):
    """Get the Poles of Inaccessibility (PoI) for a polygon geodataframe

    Parameters
    ----------
    d : GeoDataFrame or GeoSeries
        Geodataframe or GeoSeries containing polygons
    how : str
        Determines how POIs will be returned. Options include:
        'tuples': Series of tuples: (x, y, radius)
        'dataframe': DataFrame with columns: ('x_poi', 'y_poi', 'r_poi')
        'points': Geodataframe with points
        'points_only': Geoseries of points
        'circles': Geodataframe with circles / ellipses
        'circles_only': Geoseries of circles / ellipses
    precision_ratio : float
        Precision ratio used to define the precisions for:
        1. the polygon simplification algorithm
        2. the algorithm which finds the largest inscribed circle
        The precisions for both algorithms will be computed as:
        precision_ratio * square root of polygon area
    prec_min : float
        Minimum tolerance for both algorithms, defined in CRS units.
    crs : CRS
        Coordinate reference system (CRS) for computation of PoIs.
        This argument will be ignored if orthogonal is set to True.
        Mercator ('epsg:3395') is good for labels (more weight on width)
    orthogonal : bool
        If True, uses orthogonal projection around centroid to find PoI.
        Slower, but closer to real POI than using any single projection.
    """

    if isinstance(d, gpd.GeoDataFrame):
        dg = d['geometry'].copy()
    elif isinstance(d, gpd.GeoSeries):
        dg = d.copy()
    else:
        raise Exception('d must be GeoDataFrame or GeoSeries.')

    if orthogonal:
        if how in ['points', 'points_only']:
            geom = 'point'
        elif how in ['circles', 'circles_only']:
            geom = 'circle'
        else:
            geom = None
        pois = dg.apply(
            lambda x: get_poi_ortho(x, precision_ratio, prec_min, geom=geom)
        )
        if how == 'tuples':
            return pois.apply(tuple, 1)
        if how == 'df':
            return pois
        pois['geometry'] = gpd.GeoSeries(pois['geometry'], crs=dg.crs)
        if how in ['points_only', 'circles_only']:
            return pois['geometry']
        if how in ['points', 'circles']:
            return pois[['x_poi', 'y_poi', 'r_poi', 'geometry']]
    else:
        if dg.crs.is_geographic and crs is None:
            warnings.warn(
                'Geographic CRS passed to lib.gis.get_pois(). '
                'Consider using a projected CRS for the PoI computation.'
            )

        reproject = dg.crs != crs
        if reproject:
            crs_orig = dg.crs
            dg = dg.to_crs(crs)

        pois = (
            dg.apply(lambda x: get_poi(x, precision_ratio, prec_min))
            .apply(pd.Series)
            .rename(columns={0: 'x_poi', 1: 'y_poi', 2: 'r_poi'})
        )
        points = [Point(x, y) for x, y in zip(pois['x_poi'], pois['y_poi'])]
        poi_points = gpd.GeoDataFrame(pois, crs=dg.crs, geometry=points)

        if reproject:
            poi_points_orig = poi_points.to_crs(crs_orig)
            poi_points_orig['x_poi'] = poi_points_orig['geometry'].x
            poi_points_orig['y_poi'] = poi_points_orig['geometry'].y
            poi_points['x_poi'] = poi_points_orig['x_poi']
            poi_points['y_poi'] = poi_points_orig['y_poi']

        if how in ['circles', 'circles_only']:
            poi_circles = poi_points.copy()
            poi_circles['geometry'] = poi_circles.apply(
                lambda x: x['geometry'].buffer(x['r_poi']), 1
            )
            if reproject:
                poi_circles = poi_circles.to_crs(crs_orig)

        if reproject:
            poi_points = poi_points_orig

        if how == 'tuples':
            return poi_points.apply(tuple, 1)
        if how == 'dataframe':
            return poi_points[[v for v in poi_points if v != 'geometry']]
        if how == 'points':
            return poi_points
        if how == 'points_only':
            return poi_points['geometry']
        if how == 'circles':
            return poi_circles
        if how == 'circles_only':
            return poi_circles['geometry']

        raise Exception("Cannot interpret how='" + how + "'")


def get_poi(geom, precision_ratio=0.001, prec_min=0.5):
    """Get Pole of Inaccessibility (PoI) for a polygon geometry

    Returns the PoI as a pandas Series of (x, y, radius).

    Parameters
    ----------
    geom : Polygon or MultiPolygon
        Polygon for which largest inscribed circle is to be found
    precision_ratio : float
        Precision ratio used to define the precisions for:
        1. the polygon simplification algorithm
        2. the algorithm which finds the largest inscribed circle
        The precisions for both algorithms will be computed as:
        precision_ratio * square root of polygon area
    prec_min : float
        Minimum tolerance for both algorithms, defined in CRS units.

    Notes
    -----
    The precision has a major influence on performance. For geohashing,
    a precision_ratio of 0.05 appears to strike a good balance between
    uniqueness (0.1 is already unique), computation speed (0.01 is much
    slower) and correctness (0.1 can be quite off in some locations).

    No PoI will be computed for polygons whose area is smaller than the
    square of the polygon-specific tolerance. Function will return
    (None, None, None).
    """

    if isinstance(geom, Polygon):
        prec = max(geom.area**0.5 * precision_ratio, prec_min)
        if geom.area < prec * prec / 4:
            return None, None, None
        (x, y), r = polylabel(
            get_polygon_xy(geom.simplify(prec)),
            precision=prec,
            with_distance=True,
        )
    elif isinstance(geom, MultiPolygon):
        x, y, r = None, None, None
        for poly in geom.geoms:
            prec = max(poly.area**0.5 * precision_ratio, prec_min)
            # Skip processing polygons that are too small
            if poly.area < prec * prec / 4:
                continue
            (xi, yi), ri = polylabel(
                get_polygon_xy(poly.simplify(prec)),
                precision=prec,
                with_distance=True,
            )
            if r is None or ri > r:
                x, y, r = xi, yi, ri
    else:
        raise TypeError(
            'Not an accepted geometry type for GID computation: ' + str(type(geom))
        )
    return (x, y, r)


def get_poi_ortho(
    poly, precision_ratio=0.001, prec_min=0.5, geom=None, crs_orig='epsg:4326'
):
    """Get POI with local ortho projection

    Parameters
    ----------
    poly : Polygon
        Polygon geometry
    precision_ratio : float
        Precision ratio used to define the precisions for:
        1. the polygon simplification algorithm
        2. the algorithm which finds the largest inscribed circle
        The precisions for both algorithms will be computed as:
        precision_ratio * square root of polygon area
    prec_min : float
        Minimum tolerance for both algorithms, defined in CRS units.
    geom : str
        If 'point', adds point geometry
        If 'circle', adds circle geometry
    crs_orig : str
        Original projection (of Polygon).
        Defaults to WGS84
    """

    # Get lat / long from centroid
    poly_c = poly.centroid
    lat, lon = poly_c.y, poly_c.x

    # Prepare transformers
    orig = pyproj.CRS(crs_orig)
    ortho = pyproj.CRS(get_proj4('ortho', lat, lon))
    to_ortho = pyproj.Transformer.from_crs(orig, ortho, always_xy=True).transform
    to_orig = pyproj.Transformer.from_crs(ortho, orig, always_xy=True).transform

    # Identify Point of Inaccessibility in orthogonal projection
    x_ortho, y_ortho, r = get_poi(
        shapely.ops.transform(to_ortho, poly), precision_ratio, prec_min
    )

    # Create geometries and reproject them
    point_ortho = Point(x_ortho, y_ortho)
    point_orig = shapely.ops.transform(to_orig, point_ortho)

    if geom is None:
        return pd.Series({'x_poi': point_orig.x, 'y_poi': point_orig.y, 'r_poi': r})
    elif geom == 'point':
        return pd.Series(
            {
                'x_poi': point_orig.x,
                'y_poi': point_orig.y,
                'r_poi': r,
                'geometry': point_orig,
            }
        )
    elif geom == 'circle':
        circle_ortho = point_ortho.buffer(r)
        circle_orig = shapely.ops.transform(to_orig, circle_ortho)
        return pd.Series(
            {
                'x_poi': point_orig.x,
                'y_poi': point_orig.y,
                'r_poi': r,
                'geometry': circle_orig,
            }
        )


def get_polygon_xy(geom):
    """Get a list of x/y coordinates from a shapely Polygon

    Returns a list of lists, one for each ring (exterior or interiors),
    each containing lists of points (x, y).

    MultiPolygons are not accepted.

    Parameters
    ----------
    geom : Polygon
        Polygon
    """

    xy_ext = [[x, y] for x, y in zip(geom.exterior.xy[0], geom.exterior.xy[1])]

    if len(geom.interiors) == 0:
        return [xy_ext]

    xy_int_list = []
    for interior in geom.interiors:
        xy = zip(interior.xy[0], interior.xy[1])
        xy_int_list += [[[x, y] for x, y in xy]]
    return [xy_ext] + xy_int_list


#: The methods `measure_length_and_width` knows, each with the plain
#: phrase a provenance label names its width by (`describe_width_method`
#: fills in the number of cuts).
LENGTH_WIDTH_METHODS = {
    'minimum_rotated_rectangle': 'minimum rotated rectangle',
    'median_cross_section': 'median of {n_cuts} cross sections',
}

#: Cuts across the long axis `median_cross_section` takes by default;
#: why 11, with the measurements, in `measure_length_and_width`.
DEFAULT_N_CUTS = 11


def describe_width_method(method: str, n_cuts: int = DEFAULT_N_CUTS) -> str:
    """Return the plain phrase a label names a width method by.

    Parameters
    ----------
    method : str
        A key of `LENGTH_WIDTH_METHODS`.
    n_cuts : int, default DEFAULT_N_CUTS
        The number of cuts, for `median_cross_section`.

    Returns
    -------
    str
        `minimum rotated rectangle`, or `median of 11 cross sections`.
    """
    _check_width_method(method, n_cuts)
    return LENGTH_WIDTH_METHODS[method].format(n_cuts=n_cuts)


def read_width_method(label) -> tuple[str, int] | None:
    """Return the method and number of cuts a width label names.

    The inverse of `describe_width_method`, read from the bracket at the
    end of a label (`obm (median of 11 cross sections)`), so a piece
    cut later is measured the way its row was.

    Parameters
    ----------
    label : str or None
        A `width_source` or `width_median_source` label.

    Returns
    -------
    tuple of (str, int) or None
        The method and the number of cuts (DEFAULT_N_CUTS for the
        rectangle, which takes none), or None where the label names no
        known method.
    """
    if label is None or (not isinstance(label, str) and pd.isna(label)):
        return None
    text = str(label)
    bracketed = text.endswith(')') and ' (' in text
    inner = text[text.rfind(' (') + 2 : -1] if bracketed else text
    for method, phrase in LENGTH_WIDTH_METHODS.items():
        head, found, tail = phrase.partition('{n_cuts}')
        if not found:
            if inner == phrase:
                return method, DEFAULT_N_CUTS
            continue
        if inner.startswith(head) and inner.endswith(tail):
            count = inner[len(head) : len(inner) - len(tail)]
            if count.isdigit() and int(count) > 0:
                return method, int(count)
    return None


def _check_width_method(method: str, n_cuts) -> None:
    if method not in LENGTH_WIDTH_METHODS:
        raise ValueError(
            f'Unknown length and width method {method!r}; expected one of '
            f'{sorted(LENGTH_WIDTH_METHODS)}.'
        )
    if isinstance(n_cuts, bool) or not isinstance(n_cuts, int | np.integer):
        raise ValueError(f'n_cuts must be a whole number, not {n_cuts!r}.')
    if n_cuts < 1:
        raise ValueError(f'n_cuts must be at least 1, not {n_cuts}.')


def measure_cross_sections(geometries, n_cuts: int = DEFAULT_N_CUTS) -> np.ndarray:
    """Return the length inside each polygon of cuts across its long axis.

    The long axis is the long side of the polygon's minimum rotated
    rectangle (`shapely.oriented_envelope`), the rectangle the
    `minimum_rotated_rectangle` method measures. The rectangle's length
    is split into *n_cuts* equal segments and each polygon is cut at
    their midpoints by a line perpendicular to the long axis, across
    the whole rectangle, so no cut lies on the rectangle's ends. A
    cut's length is the total length of the line inside the polygon:
    across a hole or between the parts of a multipolygon it counts only
    what lies inside.

    Parameters
    ----------
    geometries : array-like of shapely geometries
        Polygons or multipolygons in a metric CRS.
    n_cuts : int, default DEFAULT_N_CUTS
        Cuts per polygon, at least 1.

    Returns
    -------
    numpy.ndarray
        Shape `(len(geometries), n_cuts)`, in the geometries' units,
        ordered along the long axis; NaN rows where the polygon is
        missing, empty or has a rectangle without area.
    """
    _check_width_method('median_cross_section', n_cuts)
    geoms = np.asarray(geometries, dtype=object)
    out = np.full((len(geoms), n_cuts), np.nan)
    polygonal = np.isin(shapely.get_type_id(geoms), (3, 6))
    polygonal[polygonal] = ~shapely.is_empty(geoms[polygonal])
    rectangles = np.full(len(geoms), None, dtype=object)
    rectangles[polygonal] = shapely.oriented_envelope(geoms[polygonal])
    # A rectangle that is a polygon has five coordinates (closed ring);
    # the envelope of a sliver is a line and has no width to cut.
    usable = polygonal.copy()
    usable[polygonal] = shapely.get_type_id(rectangles[polygonal]) == 3
    if not usable.any():
        return out
    corners = shapely.get_coordinates(rectangles[usable]).reshape(-1, 5, 2)
    side0 = corners[:, 1] - corners[:, 0]
    side1 = corners[:, 2] - corners[:, 1]
    first_is_long = np.hypot(*side0.T) >= np.hypot(*side1.T)
    # The rectangle as origin + a * axis + b * across, a and b in
    # [0, 1]; the opposite side of a rectangle is the same vector.
    origin = np.where(first_is_long[:, None], corners[:, 0], corners[:, 1])
    axis = np.where(first_is_long[:, None], side0, side1)
    across = np.where(first_is_long[:, None], side1, -side0)
    steps = (np.arange(n_cuts) + 0.5) / n_cuts
    starts = origin[:, None, :] + steps[None, :, None] * axis[:, None, :]
    # Each cut overshoots the rectangle by a thousandth of its width at
    # both ends, so an outline edge lying on the rectangle is crossed,
    # not grazed; what lies outside the polygon adds nothing.
    begin = starts - 0.001 * across[:, None, :]
    end = starts + 1.001 * across[:, None, :]
    lines = shapely.linestrings(np.stack([begin, end], axis=2).reshape(-1, 2, 2))
    shapes = geoms[usable]
    invalid = ~shapely.is_valid(shapes)
    if invalid.any():
        shapes = shapes.copy()
        shapes[invalid] = shapely.make_valid(shapes[invalid])
    inside = shapely.intersection(lines, np.repeat(shapes, n_cuts))
    out[usable] = shapely.length(inside).reshape(-1, n_cuts)
    return out


def measure_rectangle(rectangle) -> tuple[float, float, float]:
    """Return the bearing and the two sides of a rotated rectangle.

    Parameters
    ----------
    rectangle : shapely.Polygon or None
        A rectangle, as `shapely.oriented_envelope` returns it.

    Returns
    -------
    tuple of float
        `(angle, length, width)`: the long side's angle in degrees,
        counterclockwise from the x axis, modulo 180, then the long and
        the short side in the rectangle's units. All zeros where
        *rectangle* is missing, empty or not a polygon (the envelope of
        a point or a straight line), which has no corners to measure.
    """
    if rectangle is None or rectangle.is_empty or not hasattr(rectangle, 'exterior'):
        return 0.0, 0.0, 0.0
    coords = np.array(rectangle.exterior.coords)[:-1]  # 4 corners
    d0 = coords[1] - coords[0]
    d1 = coords[2] - coords[1]
    l0, l1 = float(np.linalg.norm(d0)), float(np.linalg.norm(d1))
    if l0 >= l1:
        return float(np.degrees(np.arctan2(d0[1], d0[0])) % 180), l0, l1
    return float(np.degrees(np.arctan2(d1[1], d1[0])) % 180), l1, l0


def measure_length_and_width(
    geometries,
    method: str = 'minimum_rotated_rectangle',
    n_cuts: int = DEFAULT_N_CUTS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the length and width of each polygon, by a named method.

    The length is never shorter than the width. Both are in the
    geometries' own units, so the caller projects them to a metric CRS
    first (`local_metric_crs`): on longitude and latitude the x axis is
    compressed by the cosine of the latitude.

    Methods (`LENGTH_WIDTH_METHODS`):

    - `minimum_rotated_rectangle`: the long and short side of the
      smallest rectangle, at any angle, that contains the polygon
      (`shapely.oriented_envelope`). On an L-shaped outline that is the
      rectangle around both wings, not either wing. It is the rectangle
      the curate's `aspect_ratio` and `long_axis_bearing` are measured
      on, so the three agree. It was chosen first because it is defined
      for every polygon and needs no parameter.
    - `median_cross_section`: the same length; the width is the median
      length inside the polygon of *n_cuts* cuts across the long axis
      (`measure_cross_sections`). A porch, a carport or a wing drawn
      into the outline widens the rectangle along its whole length but
      only the cuts that cross it, so the median is the width of the
      main body. Cuts are evenly spaced, not random, so the value is
      reproducible without a seed (maintainer's ruling, 2026-12-09,
      asked for a median of several widths that is cheap to compute).
      Never wider than the rectangle.

    The default of 11 cuts is odd, so the median is one cut's length:
    with an even number it is the mean of the two middle cuts, which on
    an outline half wing and half body lands between the two widths
    (10 cuts moved 7.3% to 9.4% of widths by more than 0.1 m against 51
    cuts). It was chosen on that share and the time: 21 cuts moved 0.8%
    to 1.6% at twice the time.

    Measured 2026-12-09 on US-TX-GAL: 11 cuts move 2.1% of 149,719 widths against 51
    Measured 2026-12-09 on US-FL-LA: 11 cuts move 1.3% of 183,500 widths against 51
    Measured 2026-12-09 on US-NC-CUR: 11 cuts move 1.6% of 23,800 widths against 51
    Measured 2026-12-09 on US-MA-SOM: 11 cuts move 1.2% of 15,379 widths against 51
    Measured 2026-12-09 on US-FL-LA: 11 cuts take 12.2 s per 100,000; rectangle 2.0 s
    Measured 2026-12-09 on US-TX-GAL: median of 11 is > 0.5 m below rectangle on 20.4%

    Parameters
    ----------
    geometries : array-like of shapely geometries
        The outlines, in a metric CRS. A missing or empty geometry, one
        that is not a polygon or multipolygon, and one whose rectangle
        has no area (a degenerate sliver) get missing values, and so
        does a median cut of zero length.
    method : str, default 'minimum_rotated_rectangle'
        A key of `LENGTH_WIDTH_METHODS`.
    n_cuts : int, default DEFAULT_N_CUTS
        Cuts per outline for `median_cross_section`, at least 1;
        checked, and unused, for the rectangle.

    Returns
    -------
    tuple of numpy.ndarray
        Lengths and widths, float, NaN where not measured.

    Raises
    ------
    ValueError
        If *method* is not a key of `LENGTH_WIDTH_METHODS`, or *n_cuts*
        is not a whole number of at least 1.
    """
    _check_width_method(method, n_cuts)
    geoms = np.asarray(geometries, dtype=object)
    length = np.full(len(geoms), np.nan)
    width = np.full(len(geoms), np.nan)
    # get_type_id is -1 for a missing geometry; 3 and 6 are Polygon
    # and MultiPolygon.
    polygonal = np.isin(shapely.get_type_id(geoms), (3, 6))
    polygonal[polygonal] = ~shapely.is_empty(geoms[polygonal])
    positions = np.flatnonzero(polygonal)
    # Every method takes its length from the rectangle, measured the
    # one way (measure_rectangle), so a method changes widths only.
    rectangles = shapely.oriented_envelope(geoms[positions])
    for position, rectangle in zip(positions, rectangles, strict=True):
        _, long_side, short_side = measure_rectangle(rectangle)
        if short_side > 0:
            length[position], width[position] = long_side, short_side
    if method == 'median_cross_section':
        measured = ~np.isnan(length)
        cuts = measure_cross_sections(geoms[measured], n_cuts)
        median = np.median(cuts, axis=1)
        width[measured] = np.where(median > 0, median, np.nan)
        length[measured] = np.where(median > 0, length[measured], np.nan)
    return length, width


def add_geometry_derivatives(gdf, timer=None, area_unit='ha', area_mask=None):
    """Add centroid lat/long and this entity's own area to the geodataframe, once.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        GeoDataFrame
    timer : openplaces.timing.Timer, optional
        Timer for data processing; steps are skipped (not required) when None.
    area_unit : str, optional
        Area unit for the output `area_{area_unit}` column (default 'ha').
    area_mask : array-like of bool, optional
        Restrict area computation to these rows (e.g. skip rows whose
        geometry is a placeholder/reference boundary -- see
        `core.schema.is_synthetic_geometry`); `None` (default) computes
        for every row. Centroid lat/long are always computed for every
        row -- position stays meaningful even where area doesn't.
    """

    # Get latitude and longitude of centroids (for fast plotting).
    # Assigned positionally, never joined on index: a spine index can
    # legitimately carry duplicate ids (identical source geometries share
    # a geo_id), and an index join would then multiply rows -- seen in
    # Fort Bend, TX, where 6 duplicated ids inflated the frame past its
    # own area mask and crashed the county's harmonize.
    centroids = get_lat_long_centroids(gdf)
    for column in centroids.columns:
        gdf[column] = centroids[column].to_numpy()
    if timer:
        timer.mark('Get latitude and longitude at WGS84 centroid')

    # This entity's own area.
    gdf[f'area_{area_unit}'] = get_areas(gdf, unit=area_unit, mask=area_mask)
    if timer:
        timer.mark('Get areas')

    return gdf


def find_corridors(
    gdf,
    max_elongation: float = 200.0,
    min_length: float = 250.0,
    crs=None,
):
    """Flag road/rail/water corridor polygons by shape alone.

    Cadastral layers routinely carry the public right-of-way as polygons:
    the street network, rail corridors, and river channels. They are not
    assessable land, they usually carry no value, and a whole
    municipality's streets are often a *single* branching polygon. Rendered
    on a map they collapse into hairlines criss-crossing the extent; joined
    to, they behave like one enormous parcel adjacent to everything.

    This identifies them from geometry only — no land-use code, no value
    column, no source-specific `polygon_type` field — so it works on any
    parcel source, including ones that publish no attribute distinguishing
    a right-of-way from a lot.

    Two conditions must both hold:

    - **Elongation** — `perimeter**2 / (4 * area)`, roughly a shape's
      length-to-width ratio and equal to `pi / polsby_popper`. It is
      dimensionless and rotation-invariant, so it does not care how a road
      happens to run. Reference values: circle `pi`, square `4`, a 1:10
      rectangle `~12`. A branching street network scores in the thousands,
      because every branch adds perimeter but almost no area.
    - **Length** — the bounding-box diagonal, in meters. Elongation alone
      also fires on degenerate slivers (a near-zero-area fragment scores
      arbitrarily high), which are a different problem with a different
      fix; requiring real extent restricts this to things that actually
      span distance.

    The `max_elongation` default was calibrated against MassGIS L3's own
    `POLY_TYPE` labels over three Massachusetts municipalities (~58,000
    parcels, urban and rural): ordinary FEE/TAX lots topped out at an
    elongation of 179, while every ROW, RAIL_ROW, and long WATER polygon
    that read as a hairline scored above 259. 200 sits in that gap. It held
    up unlabelled elsewhere — it flags the barrier-island road network in
    coastal North Carolina, and almost nothing in a Pennsylvania county
    whose parcel layer simply omits rights-of-way.

    Note this is deliberately a *shape* test and nothing more. Short road
    stubs and small ponds are compact and will not be flagged; they also do
    not produce the artifact this exists to remove.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame or geopandas.GeoSeries
        Polygon geometries to test. Not modified.
    max_elongation : float
        Flag polygons whose `perimeter**2 / (4 * area)` exceeds this.
        Defaults to 200 (see above). Lower it to catch more; values below
        roughly 100 start reaching ordinary irregular lots.
    min_length : float
        Minimum bounding-box diagonal in meters for a polygon to be
        eligible at all. Defaults to 250.
    crs : pyproj.CRS or str, optional
        Meter-based CRS to measure in. Defaults to `local_metric_crs(gdf)`,
        an AEQD projection centered on the data.

    Returns
    -------
    pandas.Series of bool
        True where the polygon looks like a corridor, indexed like `gdf`.

    See Also
    --------
    openplaces.viz.terrain.show_value_terrain_layer : `drop_corridors`.
    """
    geometry = gdf.geometry if isinstance(gdf, gpd.GeoDataFrame) else gdf
    if len(geometry) == 0:
        return pd.Series([], dtype=bool, index=geometry.index)

    metric = geometry.to_crs(crs if crs is not None else local_metric_crs(geometry))
    area = metric.area.to_numpy(dtype=float)
    perimeter = metric.length.to_numpy(dtype=float)
    bounds = metric.bounds
    diagonal = np.hypot(
        (bounds['maxx'] - bounds['minx']).to_numpy(),
        (bounds['maxy'] - bounds['miny']).to_numpy(),
    )

    # A zero-area polygon has no meaningful ratio; leave it unflagged
    # rather than dividing by zero -- it is degenerate geometry, not a
    # corridor, and callers drop those on their own terms.
    with np.errstate(divide='ignore', invalid='ignore'):
        elongation = np.where(area > 0, perimeter**2 / (4 * area), 0.0)

    flagged = (elongation > max_elongation) & (diagonal >= min_length)
    return pd.Series(flagged, index=geometry.index)


def points_from_coords(
    df: pd.DataFrame,
    x: str = 'long',
    y: str = 'lat',
    crs='epsg:4326',
    keep_columns: bool = False,
) -> gpd.GeoDataFrame:
    """Convert a DataFrame with coordinate columns to a GeoDataFrame of points.

    Parameters
    ----------
    df:
        DataFrame with x and y coordinate columns.
    x:
        Name of the x (longitude) column.
    y:
        Name of the y (latitude) column.
    crs:
        Coordinate reference system of the x/y coordinates.
    keep_columns:
        If False (default), drop the x and y columns after conversion.
    """

    # Try 'lon' if 'long' is asked for, but missing
    if x == 'long' and 'long' not in df and 'lon' in df:
        x = 'lon'

    if isinstance(df, gpd.GeoDataFrame):
        df = df.drop(columns='geometry')

    if 'geometry' in df.columns:
        raise ValueError("Column 'geometry' already exists in DataFrame.")

    df = df.copy()

    gdf = gpd.GeoDataFrame(
        df.drop(columns=[x, y]) if not keep_columns else df,
        geometry=gpd.points_from_xy(df[x], df[y], crs=crs),
        crs=crs,
    )
    return gdf


def get_simplified_geometries(gdf, tolerance):
    """Returns a GeoDataFrame with simplified polygon geometries

    Uses `.simplify_coverage()` from `geopandas` to preserve topology

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        GeoDataFrame
    tolerance : float
        Simplification tolerance in CRS units
    """
    gdf = gdf.copy()

    # Catching argument errors: enforce positive float for tolerance
    if not isinstance(tolerance, float):
        raise ValueError(f'`tolerance` is not a float: {str(tolerance)}')
    if not tolerance > 0:
        raise ValueError(f'`tolerance` is not positive: {str(tolerance)}')

    gdf['geometry'] = gdf['geometry'].simplify_coverage(tolerance)
    return gdf


def subdivide_polygons(
    geoms: gpd.GeoSeries,
    max_vertices: int = 256,
    max_extent: float | None = None,
    max_depth: int = 40,
) -> gpd.GeoSeries:
    """Cut large polygons into pieces of bounded size, for faster overlays.

    A polygon with more than *max_vertices* coordinates (or, when
    *max_extent* is given, a bounding box wider or taller than it) is
    cut in two across the longer side of its bounding box, and each
    half is cut again until every piece is within bounds or *max_depth*
    cuts were made. This is the recursive bisection of the "katana"
    function used in earlier code of this project and of PostGIS
    ST_Subdivide, run one level at a time over the whole array instead
    of one polygon at a time.

    Why: a GEOS overlay or distance between a small polygon (a parcel)
    and a large one (a lake with tens of thousands of vertices) scans
    the large one each time, so a county's parcels along one shore pay
    for that shore once per parcel. Against pieces of a few hundred
    vertices, each operation touches only the pieces nearby.

    Parameters
    ----------
    geoms : geopandas.GeoSeries
        Polygons or multipolygons, in a projected CRS when *max_extent*
        is used.
    max_vertices : int
        Largest number of coordinates a piece may keep.
    max_extent : float, optional
        Largest bounding-box width or height of a piece, in CRS units.
    max_depth : int
        Largest number of successive cuts of one polygon.

    Returns
    -------
    geopandas.GeoSeries
        Single-part polygon pieces, indexed by the index label of the
        polygon each came from (repeated). The pieces of one polygon
        cover it exactly; their boundaries include cut lines that are not
        boundaries of the original.
    """
    index = geoms.index.to_numpy()
    parts, part_idx = shapely.get_parts(geoms.values, return_index=True)
    labels = index[part_idx]
    done_geoms, done_labels = [], []
    for _ in range(max_depth):
        too_big = shapely.get_num_coordinates(parts) > max_vertices
        bounds = shapely.bounds(parts)
        width = bounds[:, 2] - bounds[:, 0]
        height = bounds[:, 3] - bounds[:, 1]
        if max_extent is not None:
            too_big |= np.maximum(width, height) > max_extent
        done_geoms.append(parts[~too_big])
        done_labels.append(labels[~too_big])
        if not too_big.any():
            break
        parts, labels = parts[too_big], labels[too_big]
        bounds, width, height = bounds[too_big], width[too_big], height[too_big]
        tall = height >= width
        mid_x = (bounds[:, 0] + bounds[:, 2]) / 2
        mid_y = (bounds[:, 1] + bounds[:, 3]) / 2
        x1 = np.where(tall, bounds[:, 2], mid_x)
        y1 = np.where(tall, mid_y, bounds[:, 3])
        x0 = np.where(tall, bounds[:, 0], mid_x)
        y0 = np.where(tall, mid_y, bounds[:, 1])
        box_a = shapely.box(bounds[:, 0], bounds[:, 1], x1, y1)
        box_b = shapely.box(x0, y0, bounds[:, 2], bounds[:, 3])
        halves = shapely.intersection(
            np.concatenate([parts, parts]), np.concatenate([box_a, box_b])
        )
        half_labels = np.concatenate([labels, labels])
        parts, k = shapely.get_parts(halves, return_index=True)
        labels = half_labels[k]
        # Cutting can leave lines or points on the cut; keep polygons.
        keep = (shapely.get_type_id(parts) == 3) & ~shapely.is_empty(parts)
        parts, labels = parts[keep], labels[keep]
    else:
        done_geoms.append(parts)
        done_labels.append(labels)
    return gpd.GeoSeries(
        np.concatenate(done_geoms),
        index=pd.Index(np.concatenate(done_labels), name=geoms.index.name),
        crs=geoms.crs,
    )


def get_proj4(proj, lat=0, lon=0, ellps='WGS84'):
    """Get proj4 string for a projection from lat/long.

    Parameters
    ----------
    proj: str
        Projection type. Currently: 'ortho' or 'nsper'.
    lat : numeric
        Latitude
    lon : numeric
        Longitude
    ellps : str
        Ellipsoid
    """
    proj4 = PROJ4[proj].replace('{LAT}', str(lat)).replace('{LON}', str(lon))
    if ellps != 'WGS84':
        proj4.replace('WGS84', ellps)
    return proj4


def find_overlaps(
    gdf: gpd.GeoDataFrame,
    min_overlap_m2: float = 1.0,
    area_crs: str = 'EPSG:6933',
    iou: bool = False,
) -> pd.DataFrame:
    """Return pairs of row indices whose polygons overlap by more than a sliver.

    Uses an STRtree spatial index for fast candidate detection, then computes
    exact intersection areas with vectorised Shapely only for candidate pairs.

    Slivers (shared edges, floating-point artefacts) are excluded via
    ``min_overlap_m2``. Both overlapping and fully-contained pairs are detected
    (i.e., the test is intersection area > threshold, not shapely 'overlaps').

    Parameters
    ----------
    gdf : GeoDataFrame
        Input GeoDataFrame with polygon geometries.
    min_overlap_m2 : float
        Minimum intersection area in m² to count as a real overlap.
        Default 1 m² filters boundary slivers.
    area_crs : str
        Equal-area CRS for area computation. Default: EPSG:6933.
    iou : bool
        If True, also return ``area_left_m2``, ``area_right_m2``, ``iou``
        (intersection-over-union), and ``overlap_ratio``
        (overlap as a fraction of the smaller polygon's area) columns.

    Returns
    -------
    pd.DataFrame
        One row per overlapping pair with columns
        ``{index_name}_left``, ``{index_name}_right``, and ``overlap_m2``.
        If ``iou=True``, also includes ``area_left_m2``, ``area_right_m2``,
        ``iou``, and ``overlap_ratio``.
        Returns an empty DataFrame if no overlaps exceed the threshold.
    """
    idx_name = gdf.index.name or 'index'
    left_col = f'{idx_name}_left'
    right_col = f'{idx_name}_right'
    base_cols = [left_col, right_col, 'overlap_m2']
    empty = pd.DataFrame(
        columns=base_cols
        + (['area_left_m2', 'area_right_m2', 'iou', 'overlap_ratio'] if iou else [])
    )

    geom = (
        gdf.geometry
        if gdf.crs and gdf.crs == pyproj.CRS(area_crs)
        else gdf.geometry.to_crs(area_crs)
    )
    geom_arr = geom.to_numpy()

    tree = shapely.STRtree(geom_arr)
    left_pos, right_pos = tree.query(geom_arr, predicate='intersects')

    # Upper triangle only: no self-matches, no duplicate pairs
    mask = left_pos < right_pos
    left_pos = left_pos[mask]
    right_pos = right_pos[mask]

    if len(left_pos) == 0:
        return empty

    areas = shapely.area(shapely.intersection(geom_arr[left_pos], geom_arr[right_pos]))
    real = areas >= min_overlap_m2

    if not real.any():
        return empty

    idx = gdf.index.to_numpy()
    result = pd.DataFrame(
        {
            left_col: idx[left_pos[real]],
            right_col: idx[right_pos[real]],
            'overlap_m2': areas[real],
        }
    )

    if iou:
        area_left = shapely.area(geom_arr[left_pos[real]])
        area_right = shapely.area(geom_arr[right_pos[real]])
        result['area_left_m2'] = area_left
        result['area_right_m2'] = area_right
        result['iou'] = areas[real] / (area_left + area_right - areas[real])
        result['overlap_ratio'] = areas[real] / np.minimum(area_left, area_right)

    return result.set_index([left_col, right_col])


def resolve_overlapping_polygons(
    df: gpd.GeoDataFrame,
    keep=None,
    overlap_ratio_threshold: float = 0.5,
    iou_threshold: float | None = None,
    compare_cols: list | None = None,
    snippet_cols: list | None = None,
) -> gpd.GeoDataFrame:
    """Resolve substantially overlapping polygon pairs in a GeoDataFrame.

    For each overlapping pair, non-ID and non-geometry columns are compared:

    - If identical: the smaller polygon is dropped (a duplicate, or a
      structure nested in a larger one).
    - If different: behaviour is controlled by `keep`:

      - None (default): warn and keep both polygons.
      - True: keep both polygons silently (suppresses warning).
      - False: drop the smaller polygon of each pair.
      - 'fewest_nulls': drop the polygon with more null values (None, NaN,
        '') per pair; fall back to area if tied.
      - {'prefer_higher': '<column>'}: drop the polygon with the lower value
        in the named column per pair; fall back to area if tied. Works with
        ordered categoricals, numerics, or any comparable type.

    Parameters
    ----------
    df : GeoDataFrame
        Input GeoDataFrame with polygon geometries.
    keep : bool or str or dict
        How to resolve overlapping pairs with differing attributes.
        See above.
    overlap_ratio_threshold : float or None
        A pair counts as a substantial overlap when the intersection area
        is at least this fraction of *either* polygon's area
        (i.e. ``overlap / min(area_left, area_right) >= threshold``).
        This ensures that a small polygon largely covered by a larger one
        is flagged as an overlap problem. Default 0.5.
        Set to None to disable.
    iou_threshold : float or None
        Minimum intersection-over-union to treat two polygons as overlapping
        (i.e. ``overlap / (area_left + area_right - overlap) >= threshold``).
        IoU is symmetric and size-agnostic, making it well suited for
        establishing identity between two polygon datasets (e.g. matching
        a predicted footprint to a reference). Not applied by default (None).
    compare_cols : list of str, optional
        Columns used to detect identical vs differing pairs. If None,
        all columns except geometry and columns containing '_id' are used.
    snippet_cols : list of str, optional
        Columns shown in the warning data snippet (first 5). If None,
        the first 5 of `compare_cols` are used.

    Returns
    -------
    GeoDataFrame
        DataFrame with overlapping duplicates removed (when applicable).
    """
    conditions = []
    if overlap_ratio_threshold is not None:
        conditions.append('overlap_ratio >= @overlap_ratio_threshold')
    if iou_threshold is not None:
        conditions.append('iou > @iou_threshold')
    if not conditions:
        raise ValueError(
            'At least one of overlap_ratio_threshold or iou_threshold must be set.'
        )
    # Unpack the dict form {'prefer_higher': col} into a flat
    # keep=False plus prefer_col. Validate it here, before the early
    # return below: recipes pass this straight through from
    # `keep_overlapping_polygons`, and a misspelled column used to fall
    # through to the area tiebreak, inverting the recipe's intent on a
    # run that reported success.
    prefer_col = None
    if isinstance(keep, dict):
        if set(keep) != {'prefer_higher'}:
            raise ValueError(
                "keep as a dict takes exactly one key, 'prefer_higher'. "
                f'Got {sorted(keep)}.'
            )
        prefer_col = keep['prefer_higher']
        if prefer_col not in df.columns:
            raise ValueError(
                f'prefer_higher column {prefer_col!r} is not in the data. '
                f'Available columns: {sorted(df.columns)}.'
            )
        keep = False

    # The pair comparison below reads each side with df.loc[label],
    # and a repeated label makes that a DataFrame rather than a row:
    # the equality test stops meaning anything, and the drop that
    # follows would remove every row sharing the label. Which copy a
    # pair refers to cannot be recovered here, so refuse to guess.
    require_unique_index(df, 'resolve_overlapping_polygons')

    overlaps = find_overlaps(df, iou=True).query(
        ' | '.join(f'({c})' for c in conditions)
    )
    if overlaps.empty:
        return df

    if compare_cols is None:
        # Exclude ID columns and geometry from comparison: we want to detect
        # polygons that are spatial duplicates but differ in attribute content.
        skip = {c for c in df.columns if '_id' in c} | {'geometry'}
        compare_cols = [c for c in df.columns if c not in skip]

    if snippet_cols is None:
        snippet_cols = compare_cols[:5]

    # Sort so that MultiIndex .loc lookups in the loop below don't trigger
    # PerformanceWarning about indexing past lexsort depth.
    if isinstance(df.index, pd.MultiIndex) and not df.index.is_monotonic_increasing:
        df = df.sort_index()

    # First pass: classify each overlapping pair as an exact duplicate
    # (identical non-ID attributes → safe to drop) or ambiguous (differing
    # attributes → requires a decision).
    dupes_to_drop = set()
    ambiguous = []
    for left_idx, right_idx in overlaps.index:
        # Skip if one side was already resolved in a prior iteration.
        if left_idx in dupes_to_drop or right_idx in dupes_to_drop:
            continue
        if compare_cols and df.loc[left_idx, compare_cols].equals(
            df.loc[right_idx, compare_cols]
        ):
            # Identical attributes say nothing about which polygon is
            # the real one, and the pair test (overlap of at least half
            # the smaller polygon) also catches a small polygon nested
            # in a large one. Dropping the right-hand side regardless
            # of size deleted the large one about half the time.
            # Measured 2026-10-15 on US-MA-BOS: 789 parcel-linked
            # footprints (285 over 500 m2) were missing from the
            # footprint geospine, among them a 3,395 m2 building whose
            # nested 14 m2 roof structure was kept.
            area_left = overlaps.at[(left_idx, right_idx), 'area_left_m2']
            area_right = overlaps.at[(left_idx, right_idx), 'area_right_m2']
            dupes_to_drop.add(right_idx if area_left >= area_right else left_idx)
        else:
            ambiguous.append((left_idx, right_idx))

    if dupes_to_drop:
        df = df.drop(index=list(dupes_to_drop))

    # Second pass: resolve ambiguous pairs according to `keep`.
    # Note: an index can appear in both `ambiguous` and `dupes_to_drop` if it
    # was the right side of a "differing" pair before being the right side of
    # an "identical" pair. Guard against accessing a dropped index with the
    # `dupes_to_drop` check below.
    if ambiguous and keep not in (True, None):
        to_drop = set()
        for left_idx, right_idx in ambiguous:
            if (
                left_idx in to_drop
                or right_idx in to_drop
                or left_idx in dupes_to_drop
                or right_idx in dupes_to_drop
            ):
                continue
            if prefer_col is not None:
                # Keep the polygon with the higher value in prefer_col.
                # Works with ordered categoricals, numerics, or any comparable
                # type. Falls through to area tiebreak if values are equal or
                # either is NA.
                left_val = df.loc[left_idx, prefer_col]
                right_val = df.loc[right_idx, prefer_col]
                try:
                    if (
                        pd.notna(left_val)
                        and pd.notna(right_val)
                        and left_val != right_val
                    ):
                        to_drop.add(right_idx if left_val > right_val else left_idx)
                        continue
                except TypeError:
                    pass
            elif keep == 'fewest_nulls':
                # Keep the polygon with fewer missing values (None, NaN, '').
                # Falls through to area tiebreak if counts are equal.
                def _null_count(idx):
                    row = df.loc[idx, compare_cols]
                    return row.isna().sum() + (row == '').sum()

                nulls_left, nulls_right = _null_count(left_idx), _null_count(right_idx)
                if nulls_left != nulls_right:
                    to_drop.add(left_idx if nulls_left > nulls_right else right_idx)
                    continue
            # Fallback for keep=False, tied fewest_nulls, or tied prefer_higher:
            # drop the smaller polygon.
            area_left = overlaps.at[(left_idx, right_idx), 'area_left_m2']
            area_right = overlaps.at[(left_idx, right_idx), 'area_right_m2']
            to_drop.add(right_idx if area_left >= area_right else left_idx)
        df = df.drop(index=list(to_drop))

    msg_parts = ['\n']
    if dupes_to_drop:
        msg_parts.append(
            f'Dropped {len(dupes_to_drop)} polygon(s) with identical '
            'non-ID, non-geometry attributes.'
        )
    if ambiguous and keep is None:
        pair_str = '\n'.join(f'  {left} and {right}' for left, right in ambiguous[:5])
        # Exclude any indices already dropped as exact duplicates to avoid
        # a KeyError when building the snippet.
        snippet_idx = [
            idx for pair in ambiguous[:2] for idx in pair if idx not in dupes_to_drop
        ]
        snippet = (
            '\n' + df.loc[snippet_idx, snippet_cols].to_string() if snippet_cols else ''
        )
        msg_parts.append(
            f'Found {len(ambiguous)} polygon pair(s) with \033[1mdiffering\033[0m '
            'non-ID, non-geometry attributes.\n'
            'Set argument `keep` in resolve_overlapping_polygons:\n'
            '- `True` keeps duplicates\n'
            '- `False` drops the smaller polygon\n'
            "- 'fewest_nulls' prefers the more complete attribute data\n"
            "- {'prefer_higher': '<column>'} keeps top value in specific column.\n\n"
            'In recipes, use the parameter `keep_overlapping_polygons: ...`.\n\n'
            'Indices of overlaps (first 5):\n\n' + pair_str + '\n' + snippet
        )
    if len(msg_parts) > 1:
        threshold_desc = ' | '.join(
            filter(
                None,
                [
                    f'overlap_ratio >= {overlap_ratio_threshold}'
                    if overlap_ratio_threshold is not None
                    else None,
                    f'IoU > {iou_threshold}' if iou_threshold is not None else None,
                ],
            )
        )
        warnings.warn(
            f'\n\nOverlapping polygons detected ({threshold_desc}):'
            + '\n'.join(msg_parts)
        )

    return df


# Shapely type ids for the geometry types an overlay result may keep.
_POLYGON_TYPE_IDS = (3, 6)  # Polygon, MultiPolygon
_GEOMETRY_COLLECTION_TYPE_ID = 7


def _polygonal_only(gdf):
    """Reduce each overlay row to the polygonal part of its geometry.

    `gpd.overlay(..., keep_geom_type=False)` returns a
    GeometryCollection whenever two polygons share an area *and* touch
    along an edge or at a point: the collection holds the overlap
    polygon next to a LineString or Point. Filtering the result down to
    Polygon/MultiPolygon rows would discard that pair entirely, losing a
    real overlap (and, in identity or union mode, re-emitting the left
    polygon as fully unmatched). Keep the polygon part instead, and drop
    only rows that carry no area at all.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        Overlay output, possibly holding mixed geometry types.

    Returns
    -------
    geopandas.GeoDataFrame
        Rows with a non-empty polygonal geometry, in input order.
    """
    geoms = np.asarray(gdf.geometry.values, dtype=object)
    type_ids = shapely.get_type_id(geoms)
    collections = type_ids == _GEOMETRY_COLLECTION_TYPE_ID
    if collections.any():
        geoms = geoms.copy()
        for position in np.flatnonzero(collections):
            parts = shapely.get_parts(geoms[position])
            polygons = parts[np.isin(shapely.get_type_id(parts), _POLYGON_TYPE_IDS)]
            geoms[position] = (
                shapely.union_all(polygons) if len(polygons) else Polygon()
            )
        type_ids = shapely.get_type_id(geoms)
    keep = np.isin(type_ids, _POLYGON_TYPE_IDS) & ~shapely.is_empty(geoms)
    out = gdf.loc[keep].copy()
    out.geometry = gpd.GeoSeries(geoms[keep], index=out.index, crs=gdf.crs)
    return out


def _coverage_fractions(piece_intersection, index_name, gdf):
    """Return fraction of each polygon in gdf covered by piece_intersection.

    Raises
    ------
    ValueError
        When *index_name* repeats in *gdf*. The numerator is one summed
        area per id while the denominator would carry one entry per row,
        so the division fans out and reports every copy of a fully
        covered polygon as partially covered, which then sends it into
        leftover-fragment handling and raises from there instead.
    """
    ids = pd.Index(gdf[index_name].values, name=index_name)
    require_unique_index(ids, f'identity overlay on {index_name}')
    frag_area = shapely.area(piece_intersection.geometry.values)
    covered = (
        pd.Series(frag_area, name='_fa')
        .groupby(piece_intersection[index_name].values)
        .sum()
    )
    native = pd.Series(shapely.area(gdf.geometry.values), index=ids, name='_na')
    return covered / native


def _leftover_fragments(
    gdf_self, self_idx, gdf_other, other_idx, partial_ids, piece_intersection
):
    """ST_Difference of partially-covered self polygons minus union of
    matching other geometries."""
    partial_self = gdf_self[gdf_self[self_idx].isin(partial_ids)].set_index(self_idx)
    other_geom = gdf_other.set_index(other_idx)[['geometry']]
    pairs = (
        piece_intersection[piece_intersection[self_idx].isin(partial_ids)][
            [self_idx, other_idx]
        ]
        .copy()
        .join(other_geom.rename(columns={'geometry': '_og'}), on=other_idx)
    )
    # The same union per polygon through the shared reducer: pandas'
    # Series per group cost half of an overlay of 150,000 polygons.
    # Handed as plain objects, the geometries are not cast back to a
    # geometry column; only the index and the values are read below.
    other_union = reduce_groups(
        pd.Series(np.asarray(pairs['_og'].to_numpy(), dtype=object)),
        pairs[self_idx],
        shapely.union_all,
    )
    leftover = shapely.difference(
        partial_self.geometry.reindex(other_union.index).values,
        other_union.values,
    )
    keep = ~shapely.is_empty(leftover)
    return other_union.index[keep], leftover[keep]


def _unmatched_piece(gdf_self, self_idx, other_idx, other_data_cols, ids):
    """Rows from gdf_self for ids, with other-side columns filled as NA/NaN."""
    mask = gdf_self[self_idx].isin(ids)
    piece = gdf_self[mask].copy()
    piece[other_idx] = pd.array([pd.NA] * mask.sum(), dtype=object)
    for col in other_data_cols:
        piece[col] = float('nan')
    return piece


def _identity_overlay(gdf_left, gdf_right, left_index_name, right_index_name):
    """Fast identity overlay: intersection, unmatched left, leftover left fragments."""
    piece_intersection = _polygonal_only(
        gpd.overlay(gdf_left, gdf_right, how='intersection', keep_geom_type=False)
    )

    frac = _coverage_fractions(piece_intersection, left_index_name, gdf_left)
    matched_ids = set(piece_intersection[left_index_name].unique())
    fully_unmatched_ids = set(gdf_left[left_index_name].values) - matched_ids
    _TOL = 1e-6
    partial_ids = set(frac.index[frac < 1 - _TOL])

    right_data_cols = [
        c for c in gdf_right.columns if c not in ('geometry', right_index_name)
    ]

    pieces = [piece_intersection]

    if fully_unmatched_ids:
        pieces.append(
            _unmatched_piece(
                gdf_left,
                left_index_name,
                right_index_name,
                right_data_cols,
                fully_unmatched_ids,
            )
        )

    if partial_ids:
        leftover_index, leftover_geoms = _leftover_fragments(
            gdf_left,
            left_index_name,
            gdf_right,
            right_index_name,
            partial_ids,
            piece_intersection,
        )
        left_data_cols = [
            c for c in gdf_left.columns if c not in ('geometry', left_index_name)
        ]
        partial_left = gdf_left[gdf_left[left_index_name].isin(partial_ids)].set_index(
            left_index_name
        )
        pieces.append(
            gpd.GeoDataFrame(
                {
                    left_index_name: leftover_index,
                    **{
                        col: partial_left[col].reindex(leftover_index).values
                        for col in left_data_cols
                    },
                    right_index_name: pd.array(
                        [pd.NA] * len(leftover_index), dtype=object
                    ),
                    **{col: float('nan') for col in right_data_cols},
                    'geometry': leftover_geoms,
                },
                geometry='geometry',
                crs=gdf_left.crs,
            )
        )

    result = pd.concat(pieces, ignore_index=True)
    return gpd.GeoDataFrame(result, geometry='geometry', crs=gdf_left.crs)


def _union_overlay(gdf_left, gdf_right, left_index_name, right_index_name):
    """Fast union overlay: intersection + unmatched both sides + leftover both sides."""
    piece_intersection = _polygonal_only(
        gpd.overlay(gdf_left, gdf_right, how='intersection', keep_geom_type=False)
    )

    _TOL = 1e-6

    frac_left = _coverage_fractions(piece_intersection, left_index_name, gdf_left)
    matched_left = set(piece_intersection[left_index_name].unique())
    unmatched_left_ids = set(gdf_left[left_index_name].values) - matched_left
    partial_left_ids = set(frac_left.index[frac_left < 1 - _TOL])

    frac_right = _coverage_fractions(piece_intersection, right_index_name, gdf_right)
    matched_right = set(piece_intersection[right_index_name].unique())
    unmatched_right_ids = set(gdf_right[right_index_name].values) - matched_right
    partial_right_ids = set(frac_right.index[frac_right < 1 - _TOL])

    left_data_cols = [
        c for c in gdf_left.columns if c not in ('geometry', left_index_name)
    ]
    right_data_cols = [
        c for c in gdf_right.columns if c not in ('geometry', right_index_name)
    ]

    pieces = [piece_intersection]

    if unmatched_left_ids:
        pieces.append(
            _unmatched_piece(
                gdf_left,
                left_index_name,
                right_index_name,
                right_data_cols,
                unmatched_left_ids,
            )
        )
    if partial_left_ids:
        leftover_index, leftover_geoms = _leftover_fragments(
            gdf_left,
            left_index_name,
            gdf_right,
            right_index_name,
            partial_left_ids,
            piece_intersection,
        )
        partial_left = gdf_left[
            gdf_left[left_index_name].isin(partial_left_ids)
        ].set_index(left_index_name)
        pieces.append(
            gpd.GeoDataFrame(
                {
                    left_index_name: leftover_index,
                    **{
                        col: partial_left[col].reindex(leftover_index).values
                        for col in left_data_cols
                    },
                    right_index_name: pd.array(
                        [pd.NA] * len(leftover_index), dtype=object
                    ),
                    **{col: float('nan') for col in right_data_cols},
                    'geometry': leftover_geoms,
                },
                geometry='geometry',
                crs=gdf_left.crs,
            )
        )

    if unmatched_right_ids:
        pieces.append(
            _unmatched_piece(
                gdf_right,
                right_index_name,
                left_index_name,
                left_data_cols,
                unmatched_right_ids,
            )
        )
    if partial_right_ids:
        leftover_index, leftover_geoms = _leftover_fragments(
            gdf_right,
            right_index_name,
            gdf_left,
            left_index_name,
            partial_right_ids,
            piece_intersection,
        )
        partial_right = gdf_right[
            gdf_right[right_index_name].isin(partial_right_ids)
        ].set_index(right_index_name)
        pieces.append(
            gpd.GeoDataFrame(
                {
                    right_index_name: leftover_index,
                    **{
                        col: partial_right[col].reindex(leftover_index).values
                        for col in right_data_cols
                    },
                    left_index_name: pd.array(
                        [pd.NA] * len(leftover_index), dtype=object
                    ),
                    **{col: float('nan') for col in left_data_cols},
                    'geometry': leftover_geoms,
                },
                geometry='geometry',
                crs=gdf_right.crs,
            )
        )

    result = pd.concat(pieces, ignore_index=True)
    return gpd.GeoDataFrame(result, geometry='geometry', crs=gdf_left.crs)


def overlay_polygons(
    layer1,
    layer2,
    columns: list[str] | None = None,
    geom: bool = False,
    iou: bool = False,
    area_intersection: bool = False,
    suffixes: tuple[str, str] | None = None,
    how: str = 'intersection',
) -> 'pd.DataFrame | gpd.GeoDataFrame':
    """Intersect two polygon datasets in memory using geopandas.

    Parameters
    ----------
    layer1, layer2 :
        GeoDataFrame or path to an attribute parquet file (read with
        ``openplaces.io.read_parquet``).
    columns :
        Extra columns to carry from the attribute tables into the result.
    geom :
        If True, return intersection geometry.
    iou :
        If True, compute intersection-over-union. Areas are in m²
        (EPSG:6933). Unmatched/leftover rows get NaN. Implies
        `area_intersection`.
    area_intersection :
        If True (and `iou` is False), compute only `area_intersection_m2`
        (m², EPSG:6933) without the per-side `area1_m2`/`area2_m2`/`iou`
        columns `iou=True` also computes. Unlike the DuckDB path
        (`overlay_polygons_with_duckdb`), this path already computes each
        side's own area once before the join rather than per matched pair,
        so this option mainly saves the caller from carrying/reading unused
        columns, not a large compute cost -- kept for API parity between
        the two implementations, since `overlay_polygons_with_duckdb` falls
        back to this function and must accept the same arguments.
    suffixes :
        Required when both tables share the same index name, or when a
        requested column exists in both tables.
    how : {'intersection', 'union', 'identity'}
        Overlay type.
    """
    from pathlib import Path

    from openplaces.io import read_parquet

    _SUPPORTED_HOW = {'intersection', 'union', 'identity'}
    if how not in _SUPPORTED_HOW:
        raise ValueError(
            f'how={how!r} not supported. Choose from {sorted(_SUPPORTED_HOW)}.'
        )

    if isinstance(layer1, Path):
        layer1 = read_parquet(layer1, geom=True)
    if isinstance(layer2, Path):
        layer2 = read_parquet(layer2, geom=True)

    # A source can carry a handful of degenerate non-polygon geometries
    # (digitizing artifacts, e.g. a 2-point LineString parcel boundary, or a
    # null geometry). gpd.overlay refuses mixed geometry types outright, so
    # drop them here rather than failing the whole overlay for one bad row.
    for _name, _layer in (('layer1', layer1), ('layer2', layer2)):
        _valid = _layer.geometry.notna() & _layer.geometry.geom_type.isin(
            ('Polygon', 'MultiPolygon')
        )
        if (~_valid).any():
            warnings.warn(
                f'overlay_polygons: dropping {(~_valid).sum()} non-polygon/null '
                f'geometries from {_name}.',
                stacklevel=2,
            )
            if _name == 'layer1':
                layer1 = layer1[_valid]
            else:
                layer2 = layer2[_valid]

    # Resolve index aliases
    idx1 = layer1.index.name or 'index'
    idx2 = layer2.index.name or 'index'
    if idx1 == idx2:
        if suffixes is None:
            raise ValueError(f'Both tables share index name {idx1!r}. Pass suffixes.')
        alias1 = f'{idx1}{suffixes[0]}'
        alias2 = f'{idx2}{suffixes[1]}'
    else:
        alias1, alias2 = idx1, idx2

    data1 = set(layer1.columns) - {'geometry'}
    data2 = set(layer2.columns) - {'geometry'}

    if columns is not None:
        ambiguous = [c for c in columns if c in data1 and c in data2]
        if ambiguous and suffixes is None:
            raise ValueError(
                f'Columns {ambiguous} exist in both tables. Pass suffixes.'
            )
        missing = [c for c in columns if c not in data1 and c not in data2]
        if missing:
            raise ValueError(f'Columns {missing} not found in either table.')
        if ambiguous:
            layer1 = layer1.rename(columns={c: f'{c}{suffixes[0]}' for c in ambiguous})
            layer2 = layer2.rename(columns={c: f'{c}{suffixes[1]}' for c in ambiguous})
        left_keep = [
            f'{c}{suffixes[0]}' if c in ambiguous else c for c in columns if c in data1
        ]
        right_keep = [
            f'{c}{suffixes[1]}' if c in ambiguous else c for c in columns if c in data2
        ]
    else:
        left_keep, right_keep = [], []

    # Internal area column names (prefixed to avoid user column conflicts)
    _A1, _A2 = '_area1', '_area2'

    def _slim(gdf, alias, orig_idx, area_col, extra):
        """Select columns, optionally add area, reset index."""
        keep = extra + ['geometry']
        if iou:
            if area_col not in gdf.columns:
                gdf = gdf.copy()
                gdf[area_col] = get_areas(gdf, 'm2')
            keep = extra + [area_col, 'geometry']
        out = gdf[keep].reset_index()
        if orig_idx != alias:
            out = out.rename(columns={orig_idx: alias})
        return out

    _gdf1 = _slim(layer1, alias1, idx1, _A1, left_keep)
    _gdf2 = _slim(layer2, alias2, idx2, _A2, right_keep)

    if how == 'intersection':
        result = _polygonal_only(
            gpd.overlay(_gdf1, _gdf2, how='intersection', keep_geom_type=False)
        )
    elif how == 'identity':
        result = _identity_overlay(_gdf1, _gdf2, alias1, alias2)
    else:
        result = _union_overlay(_gdf1, _gdf2, alias1, alias2)

    result = result.set_index([alias1, alias2])

    if iou or area_intersection:
        # Unmatched/leftover rows (how='union'/'identity') get NaN for the
        # index level on the side that didn't match -- use that, not _A1/_A2
        # (only present when iou=True), to mask them out of the area calc.
        has_both = (
            result.index.get_level_values(0).notna()
            & result.index.get_level_values(1).notna()
        )
        aint = get_areas(result, 'm2')
        aint_matched = aint.where(has_both)  # NaN for unmatched/leftover rows

        if iou:
            _sfx1 = suffixes[0] if suffixes is not None else '_left'
            _sfx2 = suffixes[1] if suffixes is not None else '_right'
            denom = result[_A1] + result[_A2] - aint_matched
            result = result.rename(
                columns={
                    _A1: f'area{_sfx1}_m2',
                    _A2: f'area{_sfx2}_m2',
                }
            )
            result['iou'] = aint_matched / denom.replace(0, float('nan'))

        result['area_intersection_m2'] = aint_matched

    if not geom:
        return result.drop(columns=['geometry'])

    cols = [c for c in result if c != 'geometry'] + ['geometry']
    return gpd.GeoDataFrame(result[cols], geometry='geometry', crs=layer1.crs)
