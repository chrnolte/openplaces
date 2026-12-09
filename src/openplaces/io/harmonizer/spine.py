"""
Pipeline steps for building and refining the primary entity spine:
  - resolve_spine: merge multiple source GeoDataFrames via IoU dedup
  - union_spine_sources: concatenate multiple source tables for a non-spatial entity
  - link_geographic_ids: assign each row's containing polygon id from one or
    more space-partitioning reference layers (admin units, Census geographies)
  - split_by_reference: split spine geometries at reference boundaries [stub]
"""

from __future__ import annotations

import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.strtree import STRtree

from openplaces.core.constants import ALL_VERSIONS_ENTITY_TYPES
from openplaces.core.held_recipes import is_undiscoverable
from openplaces.core.schema import AdminId, admin_scope_covers
from openplaces.diagnostics import find_recipes
from openplaces.geo.polygon import get_areas, overlay_polygons, points_from_coords
from openplaces.io.harmonizer import (
    HarmonizeState,
    _mark_source_label,
    _read_label_rules,
    _record_source,
    _register,
    _rename_right_index,
    restrict_to_admin_by_name,
    select_derived_rows,
)
from openplaces.io.harmonizer.source_outputs import (
    EMPTY_REASON_METADATA_KEY,
    SourceNotIngestedError,
    UnexplainedEmptySourceError,
    note_source_read,
    require_source_ingested,
)
from openplaces.io.ingester.scope import crosswalk_lists_unit
from openplaces.io.readers import get_admin, get_admin_ids, get_entities
from openplaces.io.stacked_units import STACKED_UNITS_LABEL_SUFFIX
from openplaces.io.transform import make_index_unique
from openplaces.recipe import (
    get_recipe_by_id,
    get_save_admin_level,
    is_switched_on,
    raise_if_coverage_complete,
    version_sort_key,
)

STRAY_MARGIN_DEG = 0.02


def _spine_entity_type(state) -> str:
    """The entity type the spine is built of, for a marker's detail."""
    entity = state.recipe.get('entity')
    return str(getattr(entity, 'entity_type', '') or 'entity')


def in_unit_extent(gdf, admin_id, margin_deg=STRAY_MARGIN_DEG) -> np.ndarray:
    """Which rows of *gdf* lie within the admin unit's extent.

    The one stray rule: a row is in the unit when its representative
    point falls inside the unit's bounding box plus *margin_deg*. The
    margin keeps genuine border-straddling buildings, matching the
    delivery gate's own bbox logic. Every input a spine turns into rows
    passes this test: the sources `resolve_spine` reads
    (`_drop_out_of_unit_rows`) and the parcels the footprint geospine
    turns into outlines (`infer_spine_additions`) or links a kept
    footprint to (`consolidate_condo_cluster_footprints`). A parcel the
    parcel geospine drops as a stray must not come back as an outline
    or a link.

    Every row counts as in the unit when the rows cannot be placed
    against it: no geometry, no CRS (synthetic fixtures, or a source
    whose CRS was never declared), or no polygon for *admin_id*.
    """
    n = 0 if gdf is None else len(gdf)
    everywhere = np.ones(n, dtype=bool)
    if n == 0 or 'geometry' not in getattr(gdf, 'columns', ()):
        return everywhere
    if getattr(gdf, 'crs', None) is None:
        return everywhere
    try:
        unit = get_admin([str(admin_id)], geom=True)
        bounds = unit.total_bounds
    except Exception:
        return everywhere
    pts = gdf.geometry.representative_point()
    if unit.crs is not None and gdf.crs != unit.crs:
        pts = pts.to_crs(unit.crs)
    return (
        (pts.x >= bounds[0] - margin_deg)
        & (pts.y >= bounds[1] - margin_deg)
        & (pts.x <= bounds[2] + margin_deg)
        & (pts.y <= bounds[3] + margin_deg)
    ).to_numpy()


def _drop_out_of_unit_rows(gdf, admin_id, label, margin_deg=STRAY_MARGIN_DEG):
    """Drop source rows far outside the admin unit being harmonized.

    A per-county source file is trusted to contain that county's rows,
    and mostly does - but real files carry strays (the NCDPS Cabarrus
    footprints include a 52-building block that sits in Buncombe,
    190 km away), which then fail the delivery bbox gate. Rows outside
    `in_unit_extent` are dropped with a warning.
    """
    inside = in_unit_extent(gdf, admin_id, margin_deg)
    n_out = int((~inside).sum())
    if n_out:
        warnings.warn(
            f'{label}: dropped {n_out:,d} row(s) outside {admin_id} '
            f'(plus {margin_deg} deg margin); a per-unit source file '
            'carried strays.'
        )
        return gdf[inside]
    return gdf


def _is_spine_product(recipe_id: str) -> bool:
    """Whether *recipe_id* is a harmonize recipe (another spine's output).

    Such a source is this unit's spine already, built under the stray
    rule from inputs that passed it. Testing its rows again is a second
    decision that can disagree with the first: the building geospine
    dropped 466 Winnebago (US-WI-WI) outlines its footprint geospine
    kept, and `load_geospine` then refused the pair.
    """
    try:
        return get_recipe_by_id(recipe_id).get('stage') == 'harmonize'
    except Exception:
        return False


def _reaching(geometries, polygon) -> np.ndarray:
    """Which of *geometries* intersect *polygon*, one large polygon.

    The polygon is prepared first. A unit polygon has thousands of
    vertices, and an unprepared test walks all of them for every row; a
    prepared one answers the same predicate from an index built once.
    Measured 2026-11-21 on US-TX-FOB: 67.3 s unprepared, 0.7 s prepared.
    """
    shapely.prepare(polygon)
    return shapely.intersects(polygon, np.asarray(geometries, dtype=object))


def _add_neighbor_rows(source_gdfs: dict, state) -> None:
    """Add each touching unit's outlines that reach into this unit.

    The rows join the same source at the same rank, so `resolve_spine`'s
    own rules choose one envelope per building across the line as they
    do inside a unit, and the unit on the other side, reading this
    unit's rows the same way, chooses the same one. Which inputs are
    read is `neighbors.neighbor_inputs`, the answer the orchestrator and
    the sidecar fingerprint use too; a missing input raises. Identical
    geometries within a source are kept once: MassGIS's per-town files
    both carry a building that crosses their line. So are copies that
    differ only by float noise (`_neighbor_copies`), and a neighbor row
    whose id this unit's source already holds for another outline takes
    a longer centroid code, so that ids stay unique within the source.
    """
    from openplaces.geo.ids import distinct_centroid_codes
    from openplaces.io.harmonizer.neighbors import neighbor_inputs, unit_polygons

    pairs = neighbor_inputs(state.recipe, state.admin_id)
    if not pairs:
        return
    own, touching = unit_polygons(state.admin_id)
    for recipe_id, neighbor in pairs:
        if recipe_id not in source_gdfs:
            continue
        gdf = get_entities(recipe_id, neighbor, geom=True, missing='raise')
        if gdf is None or len(gdf) == 0:
            continue
        area = gpd.GeoSeries([own], crs=touching.crs).to_crs(gdf.crs).iloc[0]
        rows = gdf[_reaching(gdf.geometry, area)]
        if rows.empty:
            continue
        rows = rows.to_crs(source_gdfs[recipe_id].crs)
        rows = rows[~_neighbor_copies(rows, source_gdfs[recipe_id])]
        clash = rows.index.isin(source_gdfs[recipe_id].index)
        if clash.any():
            taken = set(source_gdfs[recipe_id].index.astype(str)) | set(
                rows.index[~clash].astype(str)
            )
            index = rows.index.to_numpy(dtype=object).copy()
            index[clash] = distinct_centroid_codes(
                gpd.GeoDataFrame(geometry=rows.geometry[clash], crs=rows.crs), taken
            ).to_numpy()
            rows = rows.set_axis(pd.Index(index, name=rows.index.name))
        merged = pd.concat([source_gdfs[recipe_id], rows])
        merged = merged[~merged.geometry.to_wkb().duplicated().to_numpy()]
        source_gdfs[recipe_id] = merged
        if state.verbose:
            print(f'  Load {recipe_id} from {neighbor}: {len(rows):,d} outlines')


def _neighbor_copies(rows, own, min_iou=1 - 1e-6):
    """Which neighbor *rows* repeat an *own* row of the same source.

    A statewide layer split into county files carries a building on a
    county line in both, and the two copies can differ by float noise
    (2e-13 degrees between NC DPS's Rutherford and Buncombe files), so
    an exact geometry test misses them. A copy has the same id, the
    centroid code, and covers the same area; any other outline under
    the same id is a different building and is kept.
    """
    shared = rows.index.isin(own.index)
    copies = np.zeros(len(rows), dtype=bool)
    if not shared.any():
        return copies
    first = own.geometry[~own.index.duplicated()]
    a = rows.geometry[shared].to_numpy()
    b = first.reindex(rows.index[shared]).to_numpy()
    union = shapely.area(shapely.union(a, b))
    inter = shapely.area(shapely.intersection(a, b))
    with np.errstate(invalid='ignore', divide='ignore'):
        copies[shared] = inter / union >= min_iou
    return copies


def _without_neighbor_outlines(gdf, admin_id, min_m2=10.0, min_share=0.05):
    """Drop rows holding too little of this unit to become a piece here.

    Applied to every source before the merge, own rows and neighbor rows
    alike, with the cut's own threshold. A row lying almost wholly in a
    neighbor would be dropped by the cut anyway; left in the merge, it
    would still decide which of this unit's own outlines nearby enter
    (overlap and keep-out tests) and then leave nothing in their place.
    The neighbor unit, which holds most of such a building, still merges
    it. Returns the kept rows and the outlines left out, so that other
    sources' copies of those buildings can be left out too.
    """
    from openplaces.io.harmonizer.neighbors import unit_polygons

    if gdf is None or len(gdf) == 0:
        return gdf, gdf.geometry[:0] if gdf is not None else None
    try:
        _, touching = unit_polygons(admin_id)
    except (KeyError, ValueError, FileNotFoundError, OSError):
        return gdf, gdf.geometry[:0]
    if touching.empty:
        return gdf, gdf.geometry[:0]
    others = gpd.GeoSeries([touching.union_all()], crs=touching.crs).to_crs(gdf.crs)
    near = _reaching(gdf.geometry, others.iloc[0])
    if not near.any():
        return gdf, gdf.geometry[:0]
    metric = gdf.geometry[near].to_crs('epsg:6933')
    area = metric.area.to_numpy()
    outside = metric.intersection(others.to_crs('epsg:6933').iloc[0]).area.to_numpy()
    floor = np.maximum(min_m2, min_share * area)
    keep = np.ones(len(gdf), dtype=bool)
    keep[np.flatnonzero(near)[(area - outside) < floor]] = False
    return gdf[keep], gdf.geometry[~keep]


def _drop_copies_of(gdf, outlines, pair_share=0.5):
    """Drop rows that draw the same building as one of *outlines*.

    Same building: an overlap of at least *pair_share* of the smaller
    outline, the pair test the merge itself uses. A building left to the
    neighbor (see `_without_neighbor_outlines`) must not come back in
    this unit as another source's copy of it: the neighbor keeps it
    whole, and a copy here would be cut into a second, overlapping piece.
    """
    if gdf is None or len(gdf) == 0 or outlines is None or len(outlines) == 0:
        return gdf
    left = gpd.GeoDataFrame(geometry=gdf.geometry.to_crs('epsg:6933').to_numpy())
    right = gpd.GeoDataFrame(geometry=outlines.to_crs('epsg:6933').to_numpy())
    j = gpd.sjoin(left, right, predicate='intersects')
    if j.empty:
        return gdf
    ga = left.geometry.to_numpy()[j.index]
    gb = right.geometry.to_numpy()[j['index_right'].to_numpy()]
    inter = gpd.GeoSeries(ga).intersection(gpd.GeoSeries(gb)).area.to_numpy()
    small = np.minimum(
        gpd.GeoSeries(ga).area.to_numpy(), gpd.GeoSeries(gb).area.to_numpy()
    )
    copies = np.unique(j.index[inter >= pair_share * small])
    keep = np.ones(len(gdf), dtype=bool)
    keep[copies] = False
    return gdf[keep]


def _repeated_pieces(pieces, envelope_area, envelope_ids, min_iou=0.999):
    """Which cut *pieces* repeat a kept one (the same building).

    Two pieces are copies when their intersection over union reaches
    *min_iou*: the same building drawn twice need not match vertex for
    vertex. Measured 2026-11-20 on US-TX-COL: two pieces 782.42 and
    782.37 m2, one centroid and one extent to the centimeter, so no
    geometric code told them apart. Of a group, the piece of the
    largest envelope stays, then of the lowest envelope code.
    """
    geoms = pieces.to_numpy()
    repeat = np.zeros(len(geoms), dtype=bool)
    left, right = shapely.STRtree(geoms).query(geoms, predicate='intersects')
    ordered = left < right
    left, right = left[ordered], right[ordered]
    a, b = geoms[left], geoms[right]
    union = shapely.area(shapely.union(a, b))
    with np.errstate(invalid='ignore', divide='ignore'):
        iou = shapely.area(shapely.intersection(a, b)) / union
    pairs = iou >= min_iou
    if not pairs.any():
        return repeat
    codes = envelope_ids.to_numpy().astype(str)
    order = np.lexsort((codes, -np.asarray(envelope_area)))
    rank = np.empty(len(geoms), dtype=int)
    rank[order] = np.arange(len(geoms))
    for a, b in zip(left[pairs], right[pairs]):
        # The lower-ranked copy goes; a chain of copies keeps its best.
        repeat[b if rank[a] < rank[b] else a] = True
    return repeat


def _cut_at_unit_lines(spine, admin_id, min_m2=10.0, min_share=0.05):
    """Keep this unit's piece of every outline crossing into a neighbor.

    After the merge an outline crossing the line is the building's one
    envelope (see `_add_neighbor_rows`). Its part inside a touching
    unit's polygon is removed: what remains is this unit's piece, and
    the unit's parcels value it in curate as they value any outline
    (maintainer, 2026-10-18). Removing the neighbors' parts, rather
    than intersecting with this unit's polygon, keeps a part that lies
    in no unit at all (a generalized shoreline) with the building.

    Below *min_m2* or *min_share* of the envelope nothing is cut: a
    building that crosses the line by a sliver stays whole in the unit
    holding most of it, and the unit holding the sliver drops it. Both
    units apply the same test to the same envelope, so they agree.

    Two envelopes that differ only beyond the line can leave the same
    piece, or one within float noise of it (one building drawn by this
    unit's source and, longer, by a neighbor's). The piece is one
    building in this unit and is kept once, from the larger envelope
    (then the lower envelope code): a copy has no geometry to tell it
    apart, and a sequence number may not (design limit L3).
    Measured 2026-11-20 on US-TX-COL: 3 of 298 pieces repeated another.

    A cut piece takes its own centroid's code as its id, lengthened on
    a collision (`geo.ids.distinct_centroid_codes`, never a sequence
    number), and `envelope_id` the envelope's centroid code, which both
    units compute alike, so the two pieces of one building can be found
    again. They are never merged.

    Rows are selected by position, not by id: the merge may still hold
    two outlines with one id (they are made unique only after this
    step), and a selection by id would cut or drop both where one
    qualifies.
    """
    from openplaces.core.constants import ENVELOPE_ID_COLUMN
    from openplaces.geo.ids import distinct_centroid_codes, get_openlocationcodes
    from openplaces.io.harmonizer.neighbors import unit_polygons

    try:
        _, touching = unit_polygons(admin_id)
    except (KeyError, ValueError, FileNotFoundError, OSError):
        return spine
    if spine is None or spine.empty or touching.empty:
        return spine
    others = gpd.GeoSeries([touching.union_all()], crs=touching.crs).to_crs(spine.crs)
    near = _reaching(spine.geometry, others.iloc[0])
    if not near.any():
        return spine
    metric = spine.geometry[near].to_crs('epsg:6933')
    others_m = others.to_crs('epsg:6933').iloc[0]
    area = metric.area.to_numpy()
    outside = metric.intersection(others_m).area.to_numpy()
    floor = np.maximum(min_m2, min_share * area)
    inside = area - outside
    rows = np.flatnonzero(near)
    keep = np.ones(len(spine), dtype=bool)
    keep[rows[inside < floor]] = False
    crossing = (outside >= floor) & (inside >= floor)
    cut = rows[crossing]
    if len(cut) == 0:
        return spine[keep]
    envelopes = gpd.GeoDataFrame(geometry=spine.geometry.iloc[cut], crs=spine.crs)
    envelope_ids = get_openlocationcodes(envelopes, handle_duplicates=False)
    pieces = envelopes.geometry.difference(others.iloc[0])
    repeat = _repeated_pieces(pieces, area[crossing], envelope_ids)
    if repeat.any():
        keep[cut[repeat]] = False
        cut, pieces = cut[~repeat], pieces[~repeat]
        envelope_ids = envelope_ids[~repeat]
    is_cut = np.zeros(len(spine), dtype=bool)
    is_cut[cut] = True
    taken = set(spine.index[keep & ~is_cut].astype(str))
    new_ids = distinct_centroid_codes(gpd.GeoDataFrame(geometry=pieces), taken)
    spine = spine.copy()
    if ENVELOPE_ID_COLUMN not in spine.columns:
        spine[ENVELOPE_ID_COLUMN] = pd.Series(pd.NA, index=spine.index, dtype=object)
    spine.iloc[cut, spine.columns.get_loc(spine.geometry.name)] = pieces.to_numpy()
    spine.iloc[cut, spine.columns.get_loc(ENVELOPE_ID_COLUMN)] = envelope_ids.to_numpy()
    index = spine.index.to_numpy(dtype=object).copy()
    index[cut] = new_ids.to_numpy()
    spine.index = pd.Index(index, name=spine.index.name)
    return spine[keep]


def get_oriented_dims(geom) -> tuple[float, float, float]:
    """Return ``(angle_deg % 180, length, width)`` of the minimum bounding rectangle.

    A missing or empty geometry returns all zeros rather than raising.
    Blank geometry is a legitimate state here -- `fix_polygons` blanks a
    polygon whose coordinates are non-finite instead of handing it to
    `shapely.make_valid`, which would raise -- and every caller feeds the
    result into an aspect-ratio test. Zero width makes that ratio zero,
    so such a row simply fails the elongation test instead of aborting
    the whole geospine.
    """
    if geom is None or geom.is_empty:
        return 0.0, 0.0, 0.0
    return _rectangle_dims(geom.minimum_rotated_rectangle)


def get_oriented_dims_of(geoms) -> list[tuple[float, float, float]]:
    """`get_oriented_dims` of every geometry in *geoms*, in order.

    The rectangles come from one vectorized `shapely.oriented_envelope`
    call, the function `minimum_rotated_rectangle` calls per geometry;
    lengths and angles are then measured exactly as for one geometry,
    so every tuple equals `get_oriented_dims` of its geometry.
    """
    geoms = np.asarray(geoms, dtype=object)
    rectangles = shapely.oriented_envelope(geoms)
    return [
        (0.0, 0.0, 0.0) if geom is None or geom.is_empty else _rectangle_dims(rectangle)
        for geom, rectangle in zip(geoms, rectangles, strict=True)
    ]


def _rectangle_dims(obb) -> tuple[float, float, float]:
    """`(angle_deg % 180, length, width)` of a bounding rectangle."""
    if obb is None or obb.is_empty or not hasattr(obb, 'exterior'):
        # A degenerate polygon (a point, or a zero-area sliver) has a
        # rectangle that is not itself a polygon, so it has no corners
        # to measure.
        return 0.0, 0.0, 0.0
    coords = np.array(obb.exterior.coords)[:-1]  # 4 corners
    d0 = coords[1] - coords[0]
    d1 = coords[2] - coords[1]
    l0, l1 = float(np.linalg.norm(d0)), float(np.linalg.norm(d1))
    if l0 >= l1:
        return float(np.degrees(np.arctan2(d0[1], d0[0])) % 180), l0, l1
    return float(np.degrees(np.arctan2(d1[1], d1[0])) % 180), l1, l0


def project_onto_axis(geom, cos_a: float, sin_a: float) -> tuple[float, float]:
    """Return ``(min, max)`` projection of polygon coordinates onto ``(cos_a, sin_a)``.

    Works for both the long-axis direction (to compute projection interval)
    and the perpendicular direction (to compute lateral centroid offset).
    No rotation is applied — the projection is a direct dot product.
    """
    if hasattr(geom, 'exterior'):
        coords = np.array(geom.exterior.coords)
    else:
        # MultiPolygon — collect coordinates from all parts.
        coords = np.concatenate([np.array(g.exterior.coords) for g in geom.geoms])
    dots = coords[:, 0] * cos_a + coords[:, 1] * sin_a
    return float(dots.min()), float(dots.max())


def drop_elongated_duplicates(
    spine: gpd.GeoDataFrame,
    to_add: gpd.GeoDataFrame,
    aspect_ratio_min: float = 2.5,
    angle_tol_deg: float = 15.0,
    long_overlap_min: float = 0.5,
    lateral_sep_ratio_max: float = 2.0,
) -> gpd.GeoDataFrame:
    """Remove from *to_add* candidates that are elongated duplicates of *spine*.

    Catches displaced thin-rectangle buildings (manufactured homes, trailers) that
    escape IoU-based deduplication because the positional offset is perpendicular
    to the long axis rather than along it.  The two footprints do **not** need to
    overlap — a close lateral neighbour with a matching long axis is enough.

    Two polygons are declared duplicates when all of the following hold:

    * Both have minimum-bounding-rectangle aspect ratio ≥ *aspect_ratio_min*
    * Long-axis orientations agree to within *angle_tol_deg* degrees (mod 180°)
    * 1-D projections onto the shared long axis overlap by ≥ *long_overlap_min*
      (fraction of the shorter polygon's projected length)
    * Lateral (perpendicular) distance between centroid projections is
      < *lateral_sep_ratio_max* × average width

    Parameters
    ----------
    aspect_ratio_min : float
        Minimum OBB aspect ratio (length / width) to classify as elongated.
    angle_tol_deg : float
        Maximum long-axis angle difference (degrees, mod 180°) to be aligned.
    long_overlap_min : float
        Minimum fraction of the shorter polygon's length covered by the
        long-axis projection overlap.
    lateral_sep_ratio_max : float
        Maximum lateral separation as a multiple of the average polygon width.
    """
    if to_add.empty or spine.empty:
        return to_add

    # Compute OBB dimensions for all candidates.
    cand_dims = to_add.geometry.map(get_oriented_dims)
    cand_angle = cand_dims.map(lambda x: x[0])
    cand_width = cand_dims.map(lambda x: x[2])
    cand_aspect = cand_dims.map(lambda x: x[1]) / cand_width.clip(lower=1e-6)

    mask_elong_cand = cand_aspect >= aspect_ratio_min
    if not mask_elong_cand.any():
        return to_add

    # Compute OBB dimensions for spine and keep only elongated entries.
    spine_dims = spine.geometry.map(get_oriented_dims)
    spine_angle = spine_dims.map(lambda x: x[0])
    spine_width = spine_dims.map(lambda x: x[2])
    spine_aspect = spine_dims.map(lambda x: x[1]) / spine_width.clip(lower=1e-6)

    mask_elong_spine = spine_aspect >= aspect_ratio_min
    if not mask_elong_spine.any():
        return to_add

    spine_elong = spine[mask_elong_spine]
    spine_geoms_arr = np.array(spine_elong.geometry.values)
    spine_angles_arr = spine_angle[mask_elong_spine].values
    spine_widths_arr = spine_width[mask_elong_spine].values
    tree = STRtree(spine_geoms_arr)

    # By position, not id: two candidates may share an id, and each is
    # judged on its own outline.
    is_dup = np.zeros(len(to_add), dtype=bool)
    cand_geoms = to_add.geometry.to_numpy()
    cand_angles = cand_angle.to_numpy()
    cand_widths = cand_width.to_numpy()
    for pos in np.flatnonzero(mask_elong_cand.to_numpy()):
        cand_geom = cand_geoms[pos]
        angle = cand_angles[pos]
        width = cand_widths[pos]

        # Spatial proximity search via buffered candidate.
        hits = tree.query(
            cand_geom.buffer(width * lateral_sep_ratio_max),
            predicate='intersects',
        )
        if len(hits) == 0:
            continue

        # Long-axis unit vector and its perpendicular.
        rad = np.radians(angle)
        cos_l, sin_l = float(np.cos(rad)), float(np.sin(rad))
        cos_p, sin_p = -sin_l, cos_l  # perpendicular

        # Long-axis projection interval for the candidate.
        cmin_l, cmax_l = project_onto_axis(cand_geom, cos_l, sin_l)
        # Centroid lateral projection for the candidate.
        c_lat = (
            project_onto_axis(cand_geom, cos_p, sin_p)[0]
            + project_onto_axis(cand_geom, cos_p, sin_p)[1]
        ) / 2

        for i in hits:
            s_angle = spine_angles_arr[i]
            s_width = spine_widths_arr[i]

            # Angle alignment (mod 180°).
            diff = abs(angle - s_angle)
            if min(diff, 180.0 - diff) > angle_tol_deg:
                continue

            spine_geom = spine_geoms_arr[i]

            # Long-axis projection overlap.
            smin_l, smax_l = project_onto_axis(spine_geom, cos_l, sin_l)
            overlap_len = max(0.0, min(cmax_l, smax_l) - max(cmin_l, smin_l))
            min_long = min(cmax_l - cmin_l, smax_l - smin_l)
            if min_long <= 0 or overlap_len / min_long < long_overlap_min:
                continue

            # Lateral separation between centroid projections.
            smin_p, smax_p = project_onto_axis(spine_geom, cos_p, sin_p)
            s_lat = (smin_p + smax_p) / 2
            lateral = abs(c_lat - s_lat)
            if lateral < lateral_sep_ratio_max * (width + s_width) / 2:
                is_dup[pos] = True
                break

    if is_dup.any():
        to_add = to_add[~is_dup]
    return to_add


def _positional_pairs(left: gpd.GeoSeries, right: gpd.GeoSeries):
    """Intersecting (left, right) positions and their intersection areas."""
    a = gpd.GeoDataFrame(geometry=left.to_numpy(), crs=left.crs)
    b = gpd.GeoDataFrame(geometry=right.to_numpy(), crs=right.crs)
    j = gpd.sjoin(a, b, predicate='intersects')
    if j.empty:
        return np.array([], dtype=int), np.array([], dtype=int), np.array([])
    ia = j.index.to_numpy()
    ib = j['index_right'].to_numpy()
    inter = shapely.area(
        shapely.intersection(a.geometry.to_numpy()[ia], b.geometry.to_numpy()[ib])
    )
    return ia, ib, inter


def _overlap_share_reject_ids(spine, candidate, share_max: float) -> pd.Index:
    """Candidates overlapping accepted outlines by more than *share_max*.

    The share is the candidate's area inside accepted outlines over its own
    area. Unlike IoU it does not shrink when the accepted outline is large,
    so a sliver along a big building is caught; unlike a keep-out distance
    it leaves a separate building alone however close it stands.
    Measured 2026-10-18 on US-NC-NHA: lower-ranked outlines kept by the IoU test that
    touch an OBM outline overlap it by under 0.05 of their area at the 90th
    percentile, and 0.1 rejects 3 of 105 of them.
    """
    if spine.empty or candidate.empty:
        return candidate.index[:0]
    cand = candidate.geometry.to_crs('epsg:6933')
    ia, _, inter = _positional_pairs(cand, spine.geometry.to_crs('epsg:6933'))
    if not len(ia):
        return candidate.index[:0]
    covered = pd.Series(inter).groupby(ia).sum()
    share = covered / cand.area.to_numpy()[covered.index.to_numpy()]
    return candidate.index[covered.index.to_numpy()[(share > share_max).to_numpy()]]


def _buffer_reject_ids(
    spine: gpd.GeoDataFrame,
    candidate: gpd.GeoDataFrame,
    min_area_m2: float,
    base_m: float,
    area_scale: float,
) -> pd.Index:
    """Candidate ids that fall within a size-scaled keep-out zone of *spine*.

    Only spine footprints at least *min_area_m2* get a zone at all (also the
    main performance lever: it excludes the majority of ordinary footprints
    from ever being buffered). Reprojects once to an equal-area metric CRS for
    correct distance math, uses a coarse (few-vertex) buffer polygon — plenty
    accurate for a keep-out test — and a cheap ``intersects`` spatial join
    rather than exact-overlap/IoU computation.
    """
    if spine.empty or candidate.empty:
        return candidate.index[:0]

    spine_areas_m2 = get_areas(spine, unit='m2')
    protect = spine_areas_m2 >= min_area_m2
    if not protect.any():
        return candidate.index[:0]

    protected = spine.loc[protect, ['geometry']].to_crs('epsg:6933')
    buffer_m = base_m + area_scale * np.sqrt(spine_areas_m2.loc[protect].to_numpy())
    zones = gpd.GeoDataFrame(
        geometry=protected.geometry.buffer(buffer_m, resolution=2),
        crs='epsg:6933',
    )
    cand_m = candidate[['geometry']].to_crs('epsg:6933')
    near = gpd.sjoin(cand_m, zones, predicate='intersects', how='inner')
    return pd.Index(near.index.unique())


# A source layer's values are copied, not chosen, so nothing is
# declared under decides; which layer's row a polygon keeps is a
# geometry rule no column declaration can name.
@_register(
    'resolve_spine',
    phase='geometry',
    writes=[
        'geometry',
        'geometry_source',
        'spine_resolution',
        '{keep_columns}',
        '{track_provenance}_source',
    ],
)
def resolve_spine(
    state: HarmonizeState,
    sources: list[dict] | None = None,
    thresholds: dict | None = None,
    keep_columns: list[str] | None = None,
    track_provenance: list[str] | None = None,
    evidence_resolution: bool = False,
    neighbor_reads: bool = False,
) -> HarmonizeState:
    """Build the primary entity spine from multiple prioritized sources.

    Merges GeoDataFrames from each entry in *sources* in order.  A geometry
    from a lower-priority source is added to the spine only if its IoU with
    every existing spine geometry is below ``overlap_iou_max`` (default 0.02).

    A source's rows outside the unit's extent (`in_unit_extent`) are
    dropped as strays, except a harmonize recipe's: another spine of this
    unit, built under the same rule, whose rows this spine keeps as they
    are (the building geospine carries every footprint geospine row).

    Discovered ingest recipes of the same entity type, scoped to child
    admin_ids of the recipe's ``admin_id``, are added to the listed
    sources whether or not the list holds an ``auto_discover: true``
    sentinel; the sentinel only says where they rank, and an
    ``auto_discover: false`` entry turns discovery off. Excluded are
    recipes with ``exclude_from_auto_discover: true`` (a reference
    dataset meant to be consumed only via an explicit crosswalk, not
    folded into the canonical spine's geometry).

    Parameters
    ----------
    sources : list of dict
        Ordered source entries.  Each entry is either
        ``{'recipe_id': str, 'label': str}`` or ``{'auto_discover': True}``.
        The auto-discover entry may carry ``exclude_sources``, a list of
        source ids whose recipes are never discovered as spine sources
        (they stay available to every other step). An entry with
        ``fill_group: <name>`` is used only when every row loaded so far
        for the admin unit came from entries of the same group: older
        vintages of one cadastre (each a group, its urban and rural
        layers together) fill the municipalities newer sources lack,
        whole, instead of being merged geometry by geometry, where a
        parcel subdivided since would overlap each of its successors too
        little to count as a duplicate and be added on top of them.
    thresholds : dict, optional
        ``overlap_iou_max`` (float, default 0.02) — maximum IoU to treat two
        footprints as overlapping duplicates.
        ``min_area_m2`` (float, default 0.0) — drop footprints smaller than this
        area (in m²) before IoU deduplication.  0.0 disables the filter.
        ``elongated_aspect_min`` (float) — when set, enables the elongated-duplicate
        filter via :func:`drop_elongated_duplicates`.  Also accepts
        ``elongated_angle_tol``, ``elongated_long_overlap_min``,
        ``elongated_lateral_sep_ratio``.
        ``buffer_base_m`` / ``buffer_area_scale`` (float, default 0.0 — off) — a
        second, independent rejection alongside the IoU test: a lower-priority
        candidate is also dropped if it falls within
        ``buffer_base_m + buffer_area_scale * sqrt(area_m2)`` of an
        already-accepted spine footprint (its own area), so a large building
        gets a bigger keep-out zone than a small one and IoU's insensitivity to
        size mismatch (a sliver clipping a huge building can have a tiny IoU)
        no longer lets duplicates through.  ``buffer_min_area_m2`` (float,
        default 0.0) restricts which spine footprints get a keep-out zone at
        all — set it to the rough size of an ordinary house to protect only
        large/likely-multi-unit buildings (also the main performance lever,
        since it excludes most footprints from ever being buffered).
    keep_columns : list of str, optional
        Source columns carried onto the spine from each source's own row;
        a column a source lacks is skipped. Listing ``geometry_source``
        keeps the source's own provenance instead of stamping the
        source's label: a spine built from another entity's spine (the
        building geospine from the footprint geospine) then says where
        each outline came from (`obm`, `parcel.spine`), which the steps
        that read that token (`classify_footprint_priority`, the
        inferred-row attribution) need, rather than the one word
        `footprint` that names the intermediate.
    track_provenance : list of str, optional
        Subset of *keep_columns* to seed per-cell source provenance for: a
        ``{column}_source`` sidecar recording which resolved source's own
        row supplied that cell's value (its ``label``/``source_id``), via
        :func:`openplaces.io.harmonizer._record_source`. Unlike
        :func:`~openplaces.io.harmonizer.links.link_by_id`'s same-named
        parameter (which records provenance for values it joins later),
        this seeds provenance for the values *this* function writes
        directly here, so a later ``link_by_id(auto_discover=True,
        track_provenance=[...])`` step covering the same columns has a
        correct baseline to build on rather than a blank sidecar.
    evidence_resolution : bool, optional
        Before each later source is merged, let one of its outlines
        replace spine pieces that cover under a third of it, unless it
        crosses more lots than they do (lots from the unit's
        auto-discovered parcel ingest). Each replacing outline records
        why in `spine_resolution`. Default False, and no recipe sets
        it: independent layers sided with the dropped outlines in its
        test, see :mod:`openplaces.io.harmonizer.spine_resolution`.
    neighbor_reads : bool, optional
        Reconcile buildings crossing the unit line: read the touching
        units' outlines that reach into this unit into the same sources
        (`_add_neighbor_rows`), so one envelope is chosen per building,
        and keep this unit's piece of it (`_cut_at_unit_lines`). Default
        False; the footprint geospine sets it. Off for a run whose
        environment sets `OPENPLACES_NEIGHBOR_READS=0`.
    """
    if not sources:
        warnings.warn(f'resolve_spine: no sources configured for {state.admin_id}.')
        return state

    thresholds = thresholds or {}
    overlap_iou_max: float = thresholds.get('overlap_iou_max', 0.02)
    buffer_min_area_m2: float = thresholds.get('buffer_min_area_m2', 0.0)
    buffer_base_m: float = thresholds.get('buffer_base_m', 0.0)
    buffer_area_scale: float = thresholds.get('buffer_area_scale', 0.0)
    apply_buffer = buffer_base_m > 0 or buffer_area_scale > 0

    resolved = _expand_auto_discover(sources, state)
    if not resolved:
        warnings.warn(f'resolve_spine: no sources resolved for {state.admin_id}.')
        state.metadata[EMPTY_REASON_METADATA_KEY] = (
            'not_published',
            f'no {_spine_entity_type(state)} source covers {state.admin_id}',
        )
        return state

    # Load all sources, keyed by recipe_id: `label` (default the source_id)
    # is not guaranteed unique -- two recipes of the same entity_type can
    # share a source_id, e.g. a geometry recipe and a same-source
    # attribute-only roll distinguished only by version. Keying by label
    # would let the second silently alias the first in `source_gdfs`.
    source_gdfs: dict[str, gpd.GeoDataFrame] = {}
    loaded: list[dict] = []
    groups_with_rows: set = set()
    for src in resolved:
        recipe_id = src['recipe_id']
        label = src.get('label', recipe_id)
        group = src.get('fill_group')
        if group is not None and groups_with_rows - {group}:
            if state.verbose:
                print(f'  Skip {label}: fill_group {group}, unit already filled')
            continue
        try:
            # The read names no layer: a discovered bundled entry is
            # read through its host's primary table here, so that is the
            # table checked and noted.
            gdf = get_entities(recipe_id, state.admin_id, geom=True)
            if not len(gdf):
                # Nothing read: an empty table counts only when it
                # records why (UnexplainedEmptySourceError otherwise).
                # A bundled entry used to be exempt, and a missing host
                # file then built the spine without it, unseen.
                require_source_ingested(recipe_id, state.admin_id, 'resolve_spine')
            n_read = len(gdf)
            if not _is_spine_product(recipe_id):
                gdf = _drop_out_of_unit_rows(gdf, state.admin_id, label)
            note_source_read(
                state,
                recipe_id,
                len(gdf),
                outside_unit=bool(n_read) and not len(gdf),
            )
            source_gdfs[recipe_id] = gdf
            loaded.append(src)
            if len(gdf):
                groups_with_rows.add(group)
            if state.verbose:
                print(f'  Load {label}: {len(gdf):,d} footprints')
        except Exception as exc:
            if isinstance(exc, UnexplainedEmptySourceError | SourceNotIngestedError):
                raise
            if isinstance(exc, FileNotFoundError):
                # A covering source with no file was never ingested
                # for the unit; skipping it would build the spine
                # without it, unseen.
                require_source_ingested(recipe_id, state.admin_id, 'resolve_spine')
            raise_if_coverage_complete(recipe_id, state.admin_id, cause=exc)
            warnings.warn(f'Could not load {recipe_id} for {state.admin_id}: {exc}')

    if not source_gdfs:
        warnings.warn(f'resolve_spine: no footprints loaded for {state.admin_id}.')
        return state

    from openplaces.io.harmonizer.neighbors import neighbor_reads_enabled

    reconcile_lines = neighbor_reads and neighbor_reads_enabled()
    if reconcile_lines:
        _add_neighbor_rows(source_gdfs, state)
        left_out = []
        for recipe_id in list(source_gdfs):
            source_gdfs[recipe_id], gone = _without_neighbor_outlines(
                source_gdfs[recipe_id], state.admin_id
            )
            if gone is not None and len(gone):
                left_out.append(gone.to_crs(source_gdfs[recipe_id].crs))
        if left_out:
            neighbors_buildings = pd.concat(left_out)
            for recipe_id in list(source_gdfs):
                source_gdfs[recipe_id] = _drop_copies_of(
                    source_gdfs[recipe_id], neighbors_buildings
                )

    if state.timer:
        state.timer.mark('Load')

    min_area_m2: float = thresholds.get('min_area_m2', 0.0)
    if min_area_m2 > 0:
        for src in loaded:
            recipe_id = src['recipe_id']
            label = src.get('label', recipe_id)
            areas = get_areas(source_gdfs[recipe_id], unit='m2')
            before = len(source_gdfs[recipe_id])
            source_gdfs[recipe_id] = source_gdfs[recipe_id][areas >= min_area_m2].copy()
            dropped = before - len(source_gdfs[recipe_id])
            if dropped and state.verbose:
                print(
                    f'  Filter {label}: dropped {dropped:,d} footprints < '
                    f'{min_area_m2} m²'
                )

    # Build spine starting from the first source. ``keep_columns`` carries
    # source attributes (e.g. parcel_id_local) onto the spine for non-footprint
    # entities; absent columns are ignored.
    keep_columns = keep_columns or []
    # A list in the order *track_provenance* names them, never a set:
    # each `{col}_source` is appended to the frame as it is first
    # recorded, so iterating a set of names made the saved column order
    # follow the process's string hash seed.
    track_cols = list(
        dict.fromkeys(c for c in track_provenance or [] if c in keep_columns)
    )

    def _spine_cols(gdf):
        return ['geometry'] + [c for c in keep_columns if c in gdf.columns]

    def _tracked_in(gdf):
        return [c for c in track_cols if c in gdf.columns]

    # loaded[0] is the highest-priority source by admin specificity that
    # actually loaded (not necessarily resolved[0]: a geometry-less
    # attribute roll ingested as a parcel recipe loads nothing here, as
    # Craven County's did before it became a property recipe), keyed by
    # recipe_id since `label` (default the source_id) is not unique.
    first_recipe_id = loaded[0]['recipe_id']
    first_label = loaded[0].get('label', first_recipe_id)
    spine: gpd.GeoDataFrame = source_gdfs[first_recipe_id][
        _spine_cols(source_gdfs[first_recipe_id])
    ].copy()
    _stamp_geometry_source(spine, first_label, keep_columns)
    # A column the source recipe flags (`basis_inferred`,
    # `derived_columns`) says so in its label.
    first_rules = _read_label_rules(first_recipe_id)
    for col in _tracked_in(spine):
        first_col_label = _mark_source_label(
            first_rules, col, first_label, frame=source_gdfs[first_recipe_id]
        )
        _record_source(spine, col, spine[col].notna(), first_col_label)

    lots = _load_lots(state) if evidence_resolution else None
    for src in loaded[1:]:
        recipe_id = src['recipe_id']
        label = src.get('label', recipe_id)
        rules = _read_label_rules(recipe_id)
        candidate = source_gdfs[recipe_id]

        forced = None
        if evidence_resolution:
            from openplaces.io.harmonizer.spine_resolution import (
                choose_between_sources,
            )

            drop, taken = choose_between_sources(spine, candidate, lots)
            if len(taken):
                spine = spine.drop(index=drop)
                forced = candidate.loc[taken.index, _spine_cols(candidate)].copy()
                forced['spine_resolution'] = taken.to_numpy()
                _stamp_geometry_source(forced, label, keep_columns)
                for col in _tracked_in(forced):
                    col_label = _mark_source_label(rules, col, label, frame=candidate)
                    _record_source(forced, col, forced[col].notna(), col_label)
                candidate = candidate.drop(index=taken.index)
                if state.verbose:
                    counts = taken.value_counts().to_dict()
                    print(
                        f'  Resolve {label}: {len(drop):,d} spine outlines replaced '
                        f'by {len(taken):,d} ({counts})'
                    )

        overlap = overlay_polygons(
            spine,
            candidate,
            suffixes=('_spine', f'_{label}'),
            iou=True,
        ).sort_values('iou', ascending=False)

        overlap_ids = overlap[
            overlap['iou'].gt(overlap_iou_max)
        ].index.get_level_values(1)

        if apply_buffer:
            near_ids = _buffer_reject_ids(
                spine, candidate, buffer_min_area_m2, buffer_base_m, buffer_area_scale
            )
        else:
            near_ids = candidate.index[:0]
        if thresholds.get('overlap_share_max') is not None:
            near_ids = near_ids.union(
                _overlap_share_reject_ids(
                    spine, candidate, float(thresholds['overlap_share_max'])
                )
            )

        to_add = candidate[
            ~candidate.index.isin(overlap_ids) & ~candidate.index.isin(near_ids)
        ][_spine_cols(candidate)].copy()

        if thresholds.get('elongated_aspect_min'):
            n_before = len(to_add)
            to_add = drop_elongated_duplicates(
                spine,
                to_add,
                aspect_ratio_min=thresholds.get('elongated_aspect_min', 2.5),
                angle_tol_deg=thresholds.get('elongated_angle_tol', 15.0),
                long_overlap_min=thresholds.get('elongated_long_overlap_min', 0.5),
                lateral_sep_ratio_max=thresholds.get(
                    'elongated_lateral_sep_ratio', 2.0
                ),
            )
            n_elong_dropped = n_before - len(to_add)
        else:
            n_elong_dropped = 0

        _stamp_geometry_source(to_add, label, keep_columns)
        for col in _tracked_in(to_add):
            col_label = _mark_source_label(rules, col, label, frame=candidate)
            _record_source(to_add, col, to_add[col].notna(), col_label)
        if candidate.index.name != spine.index.name:
            warnings.warn(
                f'resolve_spine: index name mismatch — spine has '
                f'{spine.index.name!r} but {label!r} has {candidate.index.name!r}. '
                f'Data may need to be re-ingested.'
            )
            to_add.index.name = spine.index.name
        if forced is not None:
            forced.index.name = spine.index.name
            to_add = pd.concat([to_add, forced])
        spine = pd.concat([spine, to_add]).sort_index()

        if state.verbose:
            msg = (
                f'  Merge {label}: +{len(to_add):,d} ({len(overlap_ids):,d} overlapping'
            )
            if len(near_ids):
                msg += f', {len(near_ids):,d} sliver or stale'
            if n_elong_dropped:
                msg += f', {n_elong_dropped:,d} elongated duplicates'
            print(msg + ')')

    if state.timer:
        state.timer.mark('Merge')

    # Record which ingest recipes already contributed geometry, and which
    # columns came straight from each one's own row (keep_columns), so a
    # later `link_by_id(auto_discover=True)` can avoid re-deriving those
    # same columns by re-joining a source onto itself via its (non-unique)
    # local join key -- see that function's auto_discover branch for why.
    # Other columns (e.g. improvement_value_market) that keep_columns did not carry
    # still need that join, self-join or not.
    state.metadata['spine_source_recipe_ids'] = {s['recipe_id'] for s in resolved}
    state.metadata['spine_keep_columns'] = set(keep_columns)

    if reconcile_lines:
        n_before = len(spine)
        spine = _cut_at_unit_lines(spine, state.admin_id)
        if state.verbose:
            from openplaces.core.constants import ENVELOPE_ID_COLUMN

            n_cut = (
                int(spine[ENVELOPE_ID_COLUMN].notna().sum())
                if ENVELOPE_ID_COLUMN in spine.columns
                else 0
            )
            print(
                f'  Unit lines: {n_cut:,d} outlines cut, '
                f'{n_before - len(spine):,d} left to a neighbor'
            )

    # A source can ship rows whose geometries hash to the same geo_id
    # (seen: 6 duplicated parcel ids in Fort Bend, TX), and a duplicated
    # spine index breaks every downstream index-aligned operation in turn.
    # Uniquify here, at the spine's birth, with the same helper and
    # semantics infer_spine_additions already applies to its own additions.
    if spine.index.duplicated().any():
        n_dup = int(spine.index.duplicated().sum())
        if all(isinstance(value, str) for value in spine.index):
            warnings.warn(
                f'{n_dup} duplicate spine IDs for {state.admin_id}; making unique.'
            )
            spine = make_index_unique(spine, sort_duplicates_by_area=True)
        else:
            # make_index_unique suffixes string ids only. A non-string
            # index never occurs on a real spine (ids are geo_id/OLC
            # strings); leave it, with the warning, rather than failing.
            warnings.warn(
                f'{n_dup} duplicate spine IDs for {state.admin_id}; index is '
                'not string-typed, leaving duplicates in place.'
            )

    state.spine = spine

    # Spatial-overlay links name the reference-id index level 'parcel_id'. When
    # the spine is itself a parcel entity its index is also 'parcel_id', so the
    # two collide in the overlay MultiIndex (and every consumer that groups by
    # the reference level). Give the spine a distinct working index name for the
    # rest of the pipeline; the harmonizer's save step restores the original.
    if state.spine.index.name == 'parcel_id':
        state.metadata['spine_index_name'] = state.spine.index.name
        state.spine.index = state.spine.index.rename('spine_id')

    return state


# The source ids are written whole into a column the spine must not
# already carry, so the step decides it. The index rename is not a
# column.
@_register(
    'adopt_source_entity_id',
    phase='geometry',
    writes=['{source_id_column}'],
    decides=['{source_id_column}'],
)
def adopt_source_entity_id(
    state: HarmonizeState, source_id_column: str
) -> HarmonizeState:
    """Give a spine built from another entity's rows its own id, keeping the
    source's id as a column.

    An entity established from another entity's spine (the building spine
    from the footprint geospine, one building per outline while nothing
    says otherwise) arrives with the source's index: `resolve_spine` keeps
    the first source's ids and index name. This step writes those ids into
    *source_id_column* (`footprint_id`), so the relationship stays on the
    row and the link table can be built from it, and renames the index to
    this recipe's own `{entity_type}_id`. The values are unchanged: while
    the relation is one to one the building's id equals its footprint's,
    which is what makes the projection back onto footprints a join and
    not a lookup. A row that later has no source of its own is minted by
    the step that adds it, not here: a townhome row or duplex cut into
    one building per parcel piece takes its piece's centroid code
    (`split_outlines_at_parcel_lines`), keeping the outline's id in
    *source_id_column*, and a point building with no outline will take
    its own.

    Parameters
    ----------
    source_id_column : str
        Column the source's ids are written to. Refused if the spine
        already carries it, because a source id column that arrived
        with the rows and one written here would disagree silently.
    """
    spine = state.spine
    if spine is None or len(spine) == 0:
        return state
    entity = state.recipe.get('entity')
    entity_type = str(entity.entity_type) if entity is not None else 'entity'
    own_id = f'{entity_type}_id'
    if source_id_column in spine.columns:
        raise ValueError(
            f'adopt_source_entity_id: the spine already carries '
            f'{source_id_column!r}; the source id would be written twice.'
        )
    if spine.index.name == own_id:
        raise ValueError(
            f'adopt_source_entity_id: the spine is already indexed by {own_id!r}; '
            'the step belongs right after the source rows are loaded.'
        )
    spine = spine.copy()
    spine[source_id_column] = spine.index.to_numpy()
    spine.index = spine.index.rename(own_id)
    state.spine = spine
    if state.verbose:
        print(
            f'  adopt_source_entity_id: {len(spine):,d} rows indexed by {own_id}, '
            f'source ids kept in {source_id_column}'
        )
    return state


def _stamp_geometry_source(frame, label: str, keep_columns: list[str]) -> None:
    """Write a source's label into `geometry_source`, unless kept from the row.

    A source that is itself a spine arrives with a `geometry_source`
    column of its own. When the recipe lists that column under
    `keep_columns`, the value on the row is the finer provenance and
    stays; the label fills only rows where it is missing. Otherwise the
    label is the provenance, as for an ingested layer.
    """
    if 'geometry_source' in keep_columns and 'geometry_source' in frame.columns:
        frame['geometry_source'] = frame['geometry_source'].fillna(label)
        return
    frame['geometry_source'] = label


def _load_lots(state) -> gpd.GeoSeries | None:
    """Lot polygons for the evidence tests: the unit's parcel ingest.

    The most admin-specific auto-discovered parcel ingest that loads
    with geometry; bundled layers (a property table inside a parcel
    recipe) are skipped. None when the unit has no parcel layer, which
    disables the lot-line tests rather than the resolution.
    """
    found = _expand_auto_discover(
        [{'auto_discover': True, 'entity_type': 'parcel'}], state
    )
    for src in found:
        if src.get('layer'):
            continue
        try:
            gdf = get_entities(src['recipe_id'], state.admin_id, geom=True)
        except Exception:
            continue
        if gdf is not None and 'geometry' in gdf and len(gdf):
            if state.verbose:
                print(f'  Lots for evidence resolution: {src["recipe_id"]}')
            return gdf.geometry
    warnings.warn(
        f'resolve_spine: no parcel layer for {state.admin_id}; evidence '
        'resolution runs without its lot-line tests.'
    )
    return None


def _admin_specificity(recipe_id: str) -> int:
    """How finely a recipe's own admin scope is drawn (US 1, US-NC 2, ...)."""
    from openplaces.recipe import get_recipe_by_id

    try:
        admin_id = str(get_recipe_by_id(recipe_id).get('admin_id') or '')
    except Exception:
        return 0
    return len(admin_id.split('-')) if admin_id else 0


def _most_specific_units(unit_parts: list, state) -> list:
    """Keep the split's units from the most admin-specific parcel source.

    Two parcel sources covering one county each yield their own
    stacked-units layer, and the two describe the same units. Where both
    number their accounts alike, `assign_entity_ids` merges them into one
    row and nothing here needs to choose (every Texas county measured:
    a county roll and the statewide layer agree on the account number).
    Where they do not, the rows stay separate *and* the units of the
    source that lost geometry resolution carry a `lot_id_local` from
    their own key space, which names no parcel row: measured on Hertford
    County NC, 2026-09-21, 728 unit rows carrying $151.9M of improvement
    value reached no parcel, beside 638 rows of the county's own layer
    describing the same properties (451 of 538 address keys shared).

    So the more specific source's units win the county outright, the way
    every other source preference in the pipeline resolves. The cost is
    a unit the statewide layer sees and the county layer does not; the
    alternative, keeping only units whose lot is on the parcel spine,
    cannot run here, because the property spine is built before the
    parcel geospine that mints those rows.
    """
    if len(unit_parts) < 2:
        return [df for _, _, df in unit_parts]
    best = max(specificity for specificity, _, _ in unit_parts)
    kept = [(label, df) for specificity, label, df in unit_parts if specificity == best]
    dropped = [
        (label, len(df)) for specificity, label, df in unit_parts if specificity != best
    ]
    # Always reported, verbose or not: dropping a source's rows is a
    # decision a reader of the log should not have to ask about.
    if dropped:
        names = ', '.join(f'{label} ({rows:,d} rows)' for label, rows in dropped)
        print(
            f'  union_spine_sources: kept the units of '
            f'{", ".join(label for label, _ in kept)} and dropped {names}: '
            'a less specific parcel source describing the same units'
        )
    return [df for _, df in kept]


@_register('union_spine_sources', phase='geometry')
def union_spine_sources(
    state: HarmonizeState,
    sources: list[dict] | None = None,
    geom: bool = False,
) -> HarmonizeState:
    """Build a non-spatial primary entity spine by concatenating sources.

    Non-spatial peer of :func:`resolve_spine`, for entities with no geometry
    (e.g. a transaction spine). ``resolve_spine``'s IoU-overlap dedup exists
    because multiple sources genuinely *can* describe the same physical
    parcel; sources for an entity like ``transaction`` are always disjoint by
    admin scope instead (a sale recorded in one state's feed can't also
    appear in another's), so this is a straightforward concatenation, not a
    priority-merge -- no dedup logic beyond what ``pd.concat`` needs.

    The one exception is a parcel recipe's implicit stacked-units layer
    (``io.stacked_units``), which describes the same condominium units as
    the county's tax roll. Its rows are loaded last and labeled
    ``<source>:units``. Nothing is reconciled here: where the units carry
    the roll's account numbers, ``assign_entity_ids`` mints the same id
    for both and merges them into one row, the roll winning each cell;
    where they do not, both rows stay, each reaches the lot through the
    property-to-parcel link table, and the reader that sums over a lot
    lets a roll's rows displace the split's there
    (``io.curator.aggregation``).

    Parameters
    ----------
    sources : list of dict
        Ordered source entries, each either ``{'recipe_id': str, 'label':
        str}`` or the ``{'auto_discover': True, 'entity_type': str}``
        sentinel (see :func:`resolve_spine`).
    geom : bool, optional
        Load each source with its geometry and concatenate as a
        GeoDataFrame. For sources whose rows carry polygons that never
        describe the same physical unit twice (a compiled layer of land
        acquisitions, one polygon per purchase), so the plain union is
        still right and ``resolve_spine``'s overlap dedup is not wanted.
    """
    entity_type = _spine_entity_type(state)
    if not sources:
        warnings.warn(
            f'union_spine_sources: no sources configured for {state.admin_id}.'
        )
        state.metadata[EMPTY_REASON_METADATA_KEY] = (
            'not_published',
            f'the recipe names no {entity_type} source',
        )
        return state

    resolved = _expand_auto_discover(sources, state)
    if not resolved:
        warnings.warn(f'union_spine_sources: no sources resolved for {state.admin_id}.')
        state.metadata[EMPTY_REASON_METADATA_KEY] = (
            'not_published',
            f'no {entity_type} source covers {state.admin_id}',
        )
        return state

    parts = []
    unit_parts = []
    loaded_recipe_ids = set()
    for src in resolved:
        recipe_id = src['recipe_id']
        label = src.get('label', recipe_id)
        layer = src.get('layer')
        try:
            # missing='ignore': a file the source does not owe the unit
            # (a child unit outside its crosswalk) is absent by design;
            # one it owes is checked below when nothing was read. layer
            # selects a bundled additional_layers table (e.g. 'property')
            # on a recipe whose own primary entity is a different type.
            # unnarrowable='whole': a statewide file without a per-row
            # county id comes back whole, and restrict_to_admin_by_name
            # below narrows it by name or raises.
            df = get_entities(
                recipe_id,
                state.admin_id,
                layer=layer,
                missing='ignore',
                geom=geom,
                unnarrowable='whole',
            )
        except Exception as exc:
            if isinstance(exc, FileNotFoundError):
                require_source_ingested(
                    recipe_id, state.admin_id, 'union_spine_sources', layer=layer
                )
            warnings.warn(f'Could not load {recipe_id} for {state.admin_id}: {exc}')
            continue
        if df.empty:
            # Nothing read: a saved table without rows, or no file at
            # all. Only the second is unfinished, and only for a source
            # that covers the unit. A bundled layer is checked too: a
            # parcel output written before the lots and properties split
            # has no property layer, and the spine built without it
            # read as a unit without properties.
            require_source_ingested(
                recipe_id, state.admin_id, 'union_spine_sources', layer=layer
            )
        n_read = len(df)
        df = restrict_to_admin_by_name(df, recipe_id, state.admin_id)
        note_source_read(
            state,
            recipe_id,
            len(df),
            layer=layer,
            outside_unit=bool(n_read) and df.empty,
        )
        if df.empty:
            continue
        df = df.copy()
        source_label = label
        is_units = bool(src.get('stacked_units_layer'))
        if is_units:
            # A label that says what the rows are: units split off a
            # parcel table, which a reader ranks below any roll.
            label = f'{label}{STACKED_UNITS_LABEL_SUFFIX}'
        df['source'] = label
        # The spine's cells carry no `_source` where the row's `source`
        # supplied them; a column the source recipe flags
        # (`basis_inferred`, `derived_columns`) gets one, so its label
        # can say so. It names the source without the units suffix:
        # readers strip that suffix only at a label's end, and a
        # bracket after it would hide the source from a delivery.
        # A column derived on some rows only (a row condition under
        # `derived_columns`) is labeled on those rows; its other cells
        # are the source's own and carry no `_source`.
        rules = _read_label_rules(recipe_id)
        for col in rules.columns:
            if col in df.columns:
                col_label = _mark_source_label(rules, col, source_label, frame=df)
                stamp = df[col].notna()
                derived = select_derived_rows(rules, col, df)
                if derived is not None and col not in rules.basis_inferred:
                    stamp &= derived
                _record_source(df, col, stamp, col_label)
        if is_units:
            unit_parts.append((_admin_specificity(recipe_id), label, df))
        else:
            parts.append(df)
        loaded_recipe_ids.add(recipe_id)
        # Which table each label came from, for assign_entity_ids,
        # which reads the id column that table's recipe names.
        state.metadata.setdefault('spine_source_origins', {})[label] = (
            recipe_id,
            layer,
        )
        if state.verbose:
            print(f'  Load {label}: {len(df):,d} rows')

    # Last, so that a roll's row wins each cell where both describe a
    # unit (assign_entity_ids merges rows in load order).
    parts += _most_specific_units(unit_parts, state)

    if not parts:
        warnings.warn(f'union_spine_sources: no rows loaded for {state.admin_id}.')
        return state

    if state.timer:
        state.timer.mark('Load')

    spine = pd.concat(parts, ignore_index=True, sort=False)
    if geom:
        crs = next((p.crs for p in parts if getattr(p, 'crs', None)), None)
        spine = gpd.GeoDataFrame(spine, geometry='geometry', crs=crs)
    state.metadata['spine_source_recipe_ids'] = loaded_recipe_ids
    state.spine = spine
    if state.timer:
        state.timer.mark('Union')
    if state.verbose:
        print(f'  union_spine_sources: {len(spine):,d} total rows')
    return state


def _crosswalk_omits(recipe_id: str, admin_id) -> bool:
    """Whether a discovered recipe's crosswalk sidecar leaves the unit out.

    The same coverage `RecipeDAG` schedules ingests by
    (`ingester.scope.crosswalk_lists_unit`). A recipe that cannot be
    loaded is not judged here; its read reports it.
    """
    if admin_id is None:
        return False
    try:
        recipe = get_recipe_by_id(recipe_id)
    except (OSError, ValueError, KeyError):
        return False
    return not crosswalk_lists_unit(recipe, admin_id)


def _expand_auto_discover(
    sources: list[dict],
    state: HarmonizeState,
) -> list[dict]:
    """Replace any ``auto_discover: true`` sentinel with discovered recipes.

    Standalone ingest recipes of *entity_type* are found via ``find_recipes``
    as before, ordered most-specific-admin-id first (newest version breaking
    a tie within the same specificity) -- ``resolve_spine`` treats
    ``sources[0]`` as primary for an IoU-tie, so a county-scoped recipe
    should out-prioritize a statewide one covering the same admin unit,
    mirroring :func:`openplaces.io.harmonizer.discover._best_recipe_for`'s
    single-winner precedent. Additionally, entries bundled as an
    ``additional_layers`` entry inside a *different* host entity's recipe
    (e.g. MassGIS's ``property`` table, bundled inside its ``parcel`` recipe
    rather than registered on its own) are found via
    :func:`openplaces.recipe.find_additional_layer_recipes` -- necessary for
    entity types like ``property`` that, today, have no standalone ingest
    recipe anywhere and would otherwise never resolve. These are appended
    after the standalone recipes, in their own (unordered) discovery order.

    Of the standalone recipes, one per (admin id, source, filename suffix)
    is kept, the newest version, except for the entity types in
    `ALL_VERSIONS_ENTITY_TYPES`, whose versions are different records
    rather than vintages of the same ones.

    A recipe declaring ``supplements: <recipe_id>`` is skipped. It details
    another recipe's entities (an improvement-detail table beside its
    appraisal roll, one row per building component) and reaches them
    through ``link_by_id``; as a spine source every one of its rows would
    become an entity. Victoria County TX's property spine held 100,112
    rows, its roll's 53,405 plus 46,707 components, before this skip.

    A recipe whose `recipe_id`-form `process_by.admin_id_crosswalk`
    sidecar does not list the unit is skipped too, standalone or
    bundled: `RecipeDAG` schedules it no ingest for the unit
    (`ingester.scope.crosswalk_lists_unit`), so it never delivers rows
    there.
    """
    from openplaces.recipe import find_additional_layer_recipes

    # Discovery is on by default, sentinel or not (the sentinel only
    # says where the discovered sources rank). A recipe whose sources
    # must be exactly the ones it lists says so with
    # `- auto_discover: false`: the building geospine is built from the
    # footprint geospine alone, and without this the CHEER building
    # inventory, an ingest recipe of the same entity type, was merged in
    # (Currituck, 2026-09-29: 1,637 rows that no footprint drew).
    if any(s.get('auto_discover') is False for s in sources):
        return [s for s in sources if 'auto_discover' not in s]

    sentinel_idx = next(
        (i for i, s in enumerate(sources) if s.get('auto_discover')),
        None,
    )
    # Keyed by (recipe_id, layer): a bundled additional_layers table
    # and its host recipe are different tables under one recipe id, so
    # the layer is part of a source's identity. A bare recipe id
    # compared against the (recipe_id, layer) key the layer loop builds
    # could never match, so a source listed both explicitly and as a
    # layer was merged twice.
    existing_ids = {
        (s.get('recipe_id'), s.get('layer'))
        for s in sources
        if not s.get('auto_discover')
    }

    recipe = state.recipe
    recipe_admin_str = str(recipe['admin_id'])
    admin_str = str(state.admin_id) if state.admin_id is not None else ''
    entity_obj = recipe.get('entity')

    sentinel = next((s for s in sources if s.get('auto_discover')), {})
    sentinel_entity_type = sentinel.get('entity_type')
    # Sources (by source_id) that may still serve as references through
    # other steps but must never supply this spine's rows: FEMA's USA
    # Structures outlines are the lowest-quality footprints the project
    # reads, so they stay out of every footprint spine while their
    # occupancy attributes keep reaching footprints through the links
    # (maintainer, 2026-10-16). `exclude_from_auto_discover` on the
    # recipe would cut those links too.
    excluded_sources = {str(s) for s in sentinel.get('exclude_sources') or ()}
    entity_type = sentinel_entity_type or (
        str(entity_obj.entity_type) if entity_obj is not None else ''
    )

    df = find_recipes(entity_type, stage='ingest')
    # One recipe per (admin, source, filename suffix), the newest
    # version: a recipe's version names a vintage of the same table
    # (Florida's 2025 and 2026 parcel layers), and merging an older
    # vintage as a further spine source would add the outlines of
    # parcels since redrawn or retired. The dependency scan
    # (recipe.dependencies._scan_ingest_recipe_ids) keeps the same one,
    # so the DAG schedules exactly what is read here. A table that is
    # not a vintage of another names itself with a filename suffix.
    # Transactions are the exception: their versions are collection
    # windows of different sales (Wisconsin's historical files and its
    # current download), so every version is read.
    newest_only = entity_type not in ALL_VERSIONS_ENTITY_TYPES
    newest: dict[tuple[str, str, str], tuple] = {}
    ranked: list[tuple[int, str, dict]] = []
    for _, row in df.iterrows():
        if row['exclude_from_auto_discover']:
            continue
        if str(row['source_id']) in excluded_sources:
            continue
        if row.get('supplements'):
            # Adds columns to another recipe's entities, never rows to
            # a spine (see the docstring).
            continue
        # Held and run-excluded recipes never supply a spine's rows
        # (core.held_recipes); find_recipes already drops them, and
        # the check here keeps a substituted index from bypassing it.
        if row.get('held') == True or is_undiscoverable(  # noqa: E712
            row['recipe_id'], source_id=row.get('source_id')
        ):
            continue
        rid_str = row['admin_id']
        # Containment by level, not by string prefix: a recipe scoped to
        # the pre-2026 'US-NC-WA' (Wake) does not cover 'US-NC-WAR'
        # (Warren). The id is read, not rebuilt, so a recipe carrying a
        # filename suffix keeps it (CO_parcel-igac-2026_rural).
        if (
            rid_str
            and rid_str != recipe_admin_str
            and admin_scope_covers(rid_str, admin_str)
        ):
            child_id = row['recipe_id']
            if _crosswalk_omits(child_id, state.admin_id):
                # The source lists the units it carries, and not this
                # one: the DAG schedules it no ingest here, so it
                # never delivers rows for the unit.
                continue
            if (child_id, None) not in existing_ids:
                specificity = rid_str.count('-') + 1
                entry = (
                    specificity,
                    str(row['version']),
                    {'recipe_id': child_id, 'label': row['source_id']},
                )
                existing_ids.add((child_id, None))
                if not newest_only:
                    ranked.append(entry)
                    continue
                key = (
                    rid_str,
                    str(row['source_id']),
                    str(row.get('filename_suffix') or ''),
                )
                held = newest.get(key)
                if held is None or version_sort_key(entry[1]) > version_sort_key(
                    held[1]
                ):
                    newest[key] = entry
    ranked.extend(newest.values())
    ranked.sort(key=lambda t: (t[0], t[1]), reverse=True)
    discovered: list[dict] = [entry for _specificity, _version, entry in ranked]

    if state.admin_id is not None:
        for match in find_additional_layer_recipes(entity_type, state.admin_id):
            key = (match['recipe_id'], match['layer'])
            if key in existing_ids:
                continue
            if _crosswalk_omits(match['recipe_id'], state.admin_id):
                continue
            discovered.append(
                {
                    'recipe_id': match['recipe_id'],
                    'label': match['label'],
                    'layer': match['layer'],
                    'stacked_units_layer': match.get('stacked_units_layer', False),
                }
            )
            existing_ids.add(key)

    if sentinel_idx is not None:
        return sources[:sentinel_idx] + discovered + sources[sentinel_idx + 1 :]
    return sources + discovered


# All three are assigned whole (a synthetic outline's area left
# empty), so the step decides them.
@_register(
    'derive_geometry_attributes',
    phase='geometry',
    reads=['geometry'],
    writes=['lat', 'long', 'area_{area_unit}'],
    decides=['lat', 'long', 'area_{area_unit}'],
)
def derive_geometry_attributes(
    state: HarmonizeState, area_unit: str = 'ha'
) -> HarmonizeState:
    """Compute this entity's own centroid lat/long and area, once.

    Runs immediately after the spine's geometry is finalized (right after
    resolve_spine, including any synthetic fallback rows added by
    infer_spine_additions), so downstream harmonize and curate steps reuse
    the lat/long/area_{area_unit} columns instead of recomputing them. Thin
    wrapper around geo.polygon.add_geometry_derivatives -- the same
    function ingest recipes opt into via add_geometry_derivatives: true --
    so both entry points share one implementation.

    Parameters
    ----------
    area_unit : str, optional
        Area unit for the output area_{area_unit} column (default 'ha').
    """
    from openplaces.core.schema import is_synthetic_geometry
    from openplaces.geo.polygon import add_geometry_derivatives

    if state.spine is None:
        return state
    spine = state.spine
    area_mask = ~is_synthetic_geometry(spine, state.recipe.get('entity'))
    state.spine = add_geometry_derivatives(
        spine, state.timer, area_unit=area_unit, area_mask=area_mask
    )
    return state


def _reference_scope(recipe_id, admin_id):
    """The unit truncated to the reference recipe's save level.

    The bounding box already limits the read to the spine's extent, so
    narrowing the reference to the unit as well can only lose polygons.
    It does lose them in New England: a state or national layer carries
    no town id, so `get_entities` narrows it by each polygon's centroid,
    and a tract crossing a town line is handed to one town only.
    """
    if admin_id is None:
        return None
    unit = AdminId(str(admin_id))
    level = get_save_admin_level(get_recipe_by_id(recipe_id))
    if level >= unit.get_level():
        return unit
    return unit.truncate_to_level(level) if level > 0 else None


def _resolve_geographic_reference(state, link):
    """Load the reference layer for one `link_geographic_ids` entry.

    Returns a two-column GeoDataFrame (``geometry``, ``_ref_value``) or
    ``None`` when the reference has no coverage for this admin unit.
    """
    admin_level = link.get('admin_level')
    recipe_id = link.get('recipe_id')
    if (admin_level is None) == (recipe_id is None):
        raise ValueError(
            "link_geographic_ids: each link needs exactly one of 'admin_level' "
            "or 'recipe_id' "
            f'(output_column={link.get("output_column")!r}).'
        )
    id_column = link.get('id_column')

    if admin_level is not None:
        try:
            # `admin_recipe_id` names the harmonized layer explicitly, and
            # being a `*_recipe_id` key it is also what makes the workflow
            # build that layer before this job (recipe.dependencies). The
            # admin4 layer was never built for NC, and every western-nc
            # footprint geospine failed here on 2026-10-16.
            ref = get_admin(
                state.admin_id,
                admin_level,
                recipe=link.get('admin_recipe_id'),
                geom=True,
            )
        except ValueError:
            # No units at this level under this admin unit is absent
            # coverage, not an error: a New England town has no admin4
            # children (the census admin4 recipe excludes those states
            # by design), and the caller already leaves the column
            # null for a reference with no coverage.
            return None
        except FileNotFoundError:
            # The same absence reaches here when the per-unit geometry
            # file is looked up before the spine: a town with no admin4
            # children has no admin4 file either. Only that case is
            # absent coverage; a unit that has children whose layer was
            # never built must still fail, or its column would ship
            # empty without a word.
            if get_admin_ids(admin_level, state.admin_id, allow_empty=True):
                raise
            return None
    else:
        bbox = tuple(state.spine.total_bounds) if state.spine is not None else None
        ref = get_entities(
            recipe_id,
            _reference_scope(recipe_id, state.admin_id),
            geom=True,
            bbox=bbox,
            missing='warn',
        )
    if ref is None or len(ref) == 0 or 'geometry' not in ref.columns:
        # Also the missing-ingest case: get_entities(missing='warn')
        # hands back an attribute-only frame when the reference layer
        # was never built for this state; a reference that cannot be
        # joined spatially is absent coverage here, not a crash.
        return None

    values = ref[id_column] if id_column else pd.Series(ref.index, index=ref.index)
    out = ref[['geometry']].copy()
    out['_ref_value'] = values.to_numpy()
    return out


def _join_largest_overlap(
    spine_subset: gpd.GeoDataFrame,
    ref: gpd.GeoDataFrame,
    verbose: bool = False,
    label: str = '',
) -> pd.Series:
    """Pass-2 fallback: the reference polygon with the largest intersection area.

    Used only for rows whose centroid missed every reference polygon in Pass
    1 (typically a boundary/rounding sliver) -- an identity overlay of the
    row's *actual* geometry, keeping the dominant (largest-area) match.

    Parameters
    ----------
    spine_subset : gpd.GeoDataFrame
        Rows the centroid join left unresolved.
    ref : gpd.GeoDataFrame
        Reference layer carrying a '_ref_value' column.
    verbose : bool, default False
        Report how many rows had a non-dominant match discarded.
    label : str, default ''
        Output column the join fills, named in that report.
    """
    if spine_subset.empty:
        return pd.Series(pd.NA, index=spine_subset.index, dtype=object)

    spine_id_name = spine_subset.index.name or 'index'
    overlay = overlay_polygons(
        spine_subset[['geometry']],
        ref[['geometry', '_ref_value']],
        columns=['_ref_value'],
        how='identity',
        area_intersection=True,
        suffixes=('_spine', '_ref'),
    )
    overlay = overlay[overlay['_ref_value'].notna()]
    if overlay.empty:
        return pd.Series(pd.NA, index=spine_subset.index, dtype=object)

    # A tiling has no nested polygons, so the parcel tie rule
    # (dominant_parcel) does not apply; an exact tie goes to the lower
    # id so that row order never decides.
    overlay = overlay.sort_values(
        ['area_intersection_m2', '_ref_value'], ascending=[False, True]
    )
    keep = ~overlay.index.get_level_values(spine_id_name).duplicated()
    n_dropped = int((~keep).sum())
    if n_dropped and verbose:
        print(
            f'  link_geographic_ids ({label}): {n_dropped:,d} smaller overlap(s) '
            'discarded; kept the largest-area reference polygon per row.'
        )
    overlay = overlay[keep]
    return pd.Series(
        overlay['_ref_value'].to_numpy(),
        index=overlay.index.get_level_values(spine_id_name),
    ).reindex(spine_subset.index)


def _join_containing_polygon(
    spine_subset: gpd.GeoDataFrame,
    ref: gpd.GeoDataFrame,
    verbose: bool = False,
    label: str = '',
) -> pd.Series:
    """Two-pass containing-polygon join for *spine_subset* against *ref*.

    Pass 1: point-in-polygon on each row's own centroid (``lat``/``long``).
    Pass 2 (only for Pass-1 misses): dominant-overlap fallback, see
    :func:`_join_largest_overlap`.

    Parameters
    ----------
    spine_subset : gpd.GeoDataFrame
        Spine rows still missing the containing-polygon id.
    ref : gpd.GeoDataFrame
        Reference layer carrying a '_ref_value' column.
    verbose : bool, default False
        Report how many rows matched more than one reference polygon.
    label : str, default ''
        Output column the join fills, named in that report.
    """
    if spine_subset.empty:
        return pd.Series(pd.NA, index=spine_subset.index, dtype=object)

    points = points_from_coords(spine_subset[['lat', 'long']].copy(), x='long', y='lat')
    joined = gpd.sjoin(
        points, ref[['geometry', '_ref_value']], how='left', predicate='within'
    )
    n_repeated = int(joined.index.duplicated().sum())
    if n_repeated and verbose:
        # The reference is assumed to tile space without overlaps, so a
        # row matching twice says the reference itself overlaps there.
        print(
            f'  link_geographic_ids ({label}): {n_repeated:,d} centroid(s) fell '
            'in more than one reference polygon; kept the first.'
        )
    joined = joined[~joined.index.duplicated()]
    result = joined['_ref_value'].reindex(spine_subset.index)

    missing = result.index[result.isna()]
    if len(missing):
        result.update(
            _join_largest_overlap(
                spine_subset.loc[missing], ref, verbose=verbose, label=label
            )
        )
    return result


def _pick_unanimous(series: pd.Series):
    """Return the single distinct non-null value in *series*, else ``pd.NA``."""
    values = pd.unique(series.dropna())
    return values[0] if len(values) == 1 else pd.NA


def _representative_groups(picked: np.ndarray) -> list[int]:
    """Positions of groups whose picks show every kind of value in *picked*.

    One group per type of value (and the smallest and largest of an
    integer type), and one missing pick, are what pandas reads to infer
    the dtype of an aggregation.
    """
    missing = pd.isna(picked)
    chosen = [int(np.argmax(missing))] if missing.any() else []
    by_kind: dict[type, list[int]] = {}
    for position in np.flatnonzero(~missing):
        by_kind.setdefault(type(picked[position]), []).append(int(position))
    for kind, positions in by_kind.items():
        chosen.append(positions[0])
        if issubclass(kind, int | np.integer) and not issubclass(kind, bool):
            numbers = [int(picked[position]) for position in positions]
            chosen.append(positions[numbers.index(min(numbers))])
            chosen.append(positions[numbers.index(max(numbers))])
    return chosen


def _rolls_up_by_kind(dtype) -> bool:
    """Whether pandas' dtype for picks of *dtype* follows their kinds alone.

    True for the numpy object, number and bool dtypes, text, categories
    and the nullable numbers, the dtypes `_roll_up_unanimous` is
    checked against; other dtypes keep a call per group.
    """
    if isinstance(dtype, pd.StringDtype | pd.CategoricalDtype):
        return True
    if isinstance(dtype, pd.api.extensions.ExtensionDtype):
        return not isinstance(dtype, pd.ArrowDtype) and dtype.kind in 'iufb'
    return dtype.kind in 'Oiufb'


def _roll_up_unanimous(
    frame: pd.DataFrame, group_by: str, columns: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Per group, each column's single distinct non-null value, else missing.

    Returns the frame `frame.groupby(group_by)[columns].agg(_pick_unanimous)`
    returns, values and dtypes alike, together with each column's count
    of distinct non-null values per group and each row's group number.
    """
    grouped = frame.groupby(group_by)
    counts = grouped[columns].nunique(dropna=True)
    codes = grouped.ngroup().to_numpy()
    if grouped.ngroups == 0:
        return grouped[columns].agg(_pick_unanimous), counts, codes
    # A Python call per group and column cost minutes on a county's
    # parcels: the first non-null value where a group has exactly one
    # distinct value gives the same picks, and pandas' dtype for them
    # is read off an aggregation of a few representative groups.
    first = grouped[columns].first()
    rollup = {}
    for column in columns:
        if not _rolls_up_by_kind(frame[column].dtype):
            rollup[column] = grouped[column].agg(_pick_unanimous)
            continue
        values = first[column]
        if isinstance(values.dtype, pd.api.extensions.ExtensionDtype):
            picked = values.to_numpy(dtype=object, na_value=pd.NA)
        else:
            # Iterating keeps numpy scalars, as pd.unique hands them out.
            picked = np.fromiter(values.to_numpy(), dtype=object, count=len(values))
        picked[counts[column].to_numpy() != 1] = pd.NA
        groups = _representative_groups(picked)
        rows = np.isin(codes, groups)
        model = frame[column][rows].groupby(codes[rows]).agg(_pick_unanimous)
        rolled = pd.Series(picked, index=first.index, dtype=object, name=column)
        if model.dtype != object:
            rolled = rolled.astype(model.dtype)
        rollup[column] = rolled
    return pd.DataFrame(rollup, index=first.index), counts, codes


def _inherit_geographic_ids(
    state: HarmonizeState,
    output_columns: list[str],
    inherit_from: dict,
) -> tuple[dict[str, pd.Series], list[dict]]:
    """Roll up already-computed geographic ids from a linked recipe's output.

    Groups the linked recipe's rows by ``inherit_from['group_by']`` (default
    ``'parcel_id'``) when that column is present on the linked output, and
    joins the result onto this spine by value (the shared id's underlying
    values, regardless of this spine's own current index *name* -- see
    ``resolve_spine``'s ``parcel_id`` -> ``spine_id`` rename). Falls back to
    spatial containment of the linked entity's centroid within this spine's
    geometry when no shared column is present, mirroring
    :func:`~openplaces.io.harmonizer.attributes.summarize_footprint_morphology`'s
    identical id-or-spatial fallback for this same footprint/parcel
    relationship.

    A group's value is only inherited where every row in the group agrees
    (or there is exactly one); disagreeing groups are left null so the
    caller's own direct join resolves them instead.

    Returns
    -------
    tuple of (dict[str, pandas.Series], list of dict)
        Per-column inherited values (aligned to ``state.spine.index``, null
        where not inherited), and a list of disagreement records
        (``{'output_column', 'group_key', 'values'}``) for diagnostics.
    """
    recipe_id = inherit_from['recipe_id']
    group_by = inherit_from.get('group_by', 'parcel_id')
    spine = state.spine

    linked = get_entities(recipe_id, state.admin_id, geom=True, missing='ignore')
    empty = {
        col: pd.Series(pd.NA, index=spine.index, dtype=object) for col in output_columns
    }
    if linked is None or len(linked) == 0:
        return empty, []

    available = [c for c in output_columns if c in linked.columns]
    if not available:
        return empty, []

    if group_by in linked.columns:
        frame, key = linked, group_by
    elif {'lat', 'long'}.issubset(linked.columns):
        points = points_from_coords(
            linked[['lat', 'long'] + available].copy(), x='long', y='lat'
        )
        joined = gpd.sjoin(points, spine[['geometry']], how='inner', predicate='within')
        # geopandas names the right-index column three different ways
        # ('index_right' for an unnamed index, which 'index' misses),
        # so resolve it through the shared helper rather than by hand.
        joined = _rename_right_index(joined, spine.index.name, '_spine_id')
        frame, key = joined, '_spine_id'
    else:
        return empty, []

    rollup, counts, codes = _roll_up_unanimous(frame, key, available)

    # Conflicts in one pass per column over the conflicting groups'
    # rows, in the order of the groups.
    conflicts: list[dict] = []
    for col in available:
        many = counts[col].to_numpy() > 1
        if not many.any():
            continue
        numbers = np.flatnonzero(many)
        group_keys = dict(zip(numbers, counts.index[many]))
        rows = np.isin(codes, numbers)
        values = frame[col][rows]
        stated = values.notna().to_numpy()
        for number, group in values[stated].groupby(codes[rows][stated]):
            conflicts.append(
                {
                    'output_column': col,
                    'group_key': group_keys[number],
                    'values': list(pd.unique(group)),
                }
            )

    inherited = {
        col: (
            rollup[col].reindex(spine.index)
            if col in rollup.columns
            else pd.Series(pd.NA, index=spine.index, dtype=object)
        )
        for col in output_columns
    }
    return inherited, conflicts


# The keys a `link_geographic_ids` entry may carry. Anything else is
# refused rather than ignored, so a key meant to switch an optional
# entry on from the recipe fails loudly instead of reading as though
# it worked.
GEOGRAPHIC_LINK_KEYS = frozenset(
    {
        'output_column',
        'admin_level',
        'admin_recipe_id',
        'recipe_id',
        'id_column',
        'optional',
    }
)


def _refuse_recipe_switch(recipe, links) -> None:
    """Refuse a recipe that tries to switch an optional link on.

    Which optional geographies a build assigns is the choice of the
    person running it, recorded in their own config
    (`config.get_optional_geographies`); a recipe may only mark a link
    optional.
    """
    if recipe is not None and 'optional_geographies' in recipe:
        raise ValueError(
            'optional_geographies is a setting of the person running the '
            'build (python -m openplaces.config --optional-geographies), '
            'never a recipe key.'
        )
    for link in links or []:
        unknown = sorted(set(link) - GEOGRAPHIC_LINK_KEYS)
        if unknown:
            raise ValueError(
                f'link_geographic_ids: unknown key(s) {unknown} in the link '
                f'for {link.get("output_column")!r}; allowed: '
                f'{sorted(GEOGRAPHIC_LINK_KEYS)}.'
            )


@_register('link_geographic_ids', phase='geometry')
def link_geographic_ids(
    state: HarmonizeState,
    links: list[dict] | None = None,
    inherit_from: dict | None = None,
) -> HarmonizeState:
    """Assign each spine row the id of the reference polygon containing it.

    For each entry in *links*, joins against a reference layer that
    partitions space without overlaps (an admin level, or a tile-type
    reference entity such as a Census statistical geography) and writes the
    matching reference id as a new/overwritten spine column.

    Pass 1 is a point-in-polygon join on each row's own centroid (``lat``/
    ``long``, from :func:`derive_geometry_attributes`, which must run
    first). Any row whose centroid misses every reference polygon falls
    back to Pass 2: an identity overlay of the row's *actual* geometry
    against the reference layer, keeping the reference polygon with the
    largest intersection area. Rows unmatched by both passes are left null
    -- a visible coverage gap, not a masked one.

    Parameters
    ----------
    links : list of dict
        Each entry configures one output column:

        ``output_column`` (str, required)
            Name for the new/overwritten spine column.
        ``admin_level`` (int, optional)
            Join against ``get_admin(state.admin_id, admin_level, geom=True)``;
            the joined value is that reference's own index. Mutually
            exclusive with ``recipe_id``.
        ``recipe_id`` (str, optional)
            Join against the recipe's polygons within the spine's bounding
            box, read at the recipe's own save scope (the state or the
            country holding the unit), never narrowed to the unit itself.
            Mutually exclusive with ``admin_level``.
        ``id_column`` (str, optional)
            Reference column to copy as the output value; defaults to the
            reference's own index.
        ``optional`` (bool, optional)
            When true, the entry runs only where the person running the
            build listed its ``output_column`` in their own config
            (`python -m openplaces.config --optional-geographies`, see
            :func:`openplaces.recipe.is_switched_on`); otherwise it is
            skipped and the column is absent. For a layer not everyone
            needs (ruling M41: the land-value regions). No recipe key
            switches an entry on. Any other key raises ``ValueError``.

        A ``recipe_id`` may name any polygon recipe whose polygons do
        not overlap, a tile or a dataset (theme) recipe alike.
    inherit_from : dict, optional
        ``{'recipe_id': str, 'group_by': str}`` (``group_by`` defaults to
        ``'parcel_id'``). When set, every output column is first filled by
        rolling up *recipe_id*'s already-harmonized output via
        :func:`_inherit_geographic_ids`; only rows left null run the direct
        two-pass join above. Avoids recomputing the same join twice for a
        parcel spine whose footprint spine already resolved it (see
        ``US_parcel-spine-2026``'s wiring).

    If an output column already exists on the spine with non-null values
    (e.g. a source-native ``admin4_id`` carried through ``resolve_spine``'s
    ``keep_columns``), rows where the pre-existing value disagrees with the
    freshly computed one are reported via ``warnings.warn`` (a bounded
    sample) before the column is overwritten.
    """
    _refuse_recipe_switch(getattr(state, 'recipe', None), links)
    # Skipped before anything is read: the workflow did not build the
    # reference of an optional entry that is off (recipe dependencies
    # apply the same test), and its column must not appear even empty.
    links = [link for link in links or [] if is_switched_on(link)]
    if state.spine is None or not links:
        return state
    spine = state.spine
    if not {'lat', 'long'}.issubset(spine.columns):
        warnings.warn(
            'link_geographic_ids: spine has no lat/long columns -- run '
            'derive_geometry_attributes first. Skipping.'
        )
        return state

    output_columns = [link['output_column'] for link in links]
    inherited: dict[str, pd.Series] = {}
    inherit_conflicts: list[dict] = []
    if inherit_from:
        inherited, inherit_conflicts = _inherit_geographic_ids(
            state, output_columns, inherit_from
        )
        if inherit_conflicts:
            state.metadata.setdefault('geographic_id_inheritance_conflicts', []).extend(
                inherit_conflicts
            )

    for link in links:
        output_column = link['output_column']
        inherited_col = inherited.get(output_column)
        computed = (
            inherited_col.copy()
            if inherited_col is not None
            else pd.Series(pd.NA, index=spine.index, dtype=object)
        )

        # Only resolves (loads) the reference layer if inheritance left a
        # residual to fill -- the whole point of `inherit_from` is to avoid
        # this load/join entirely when it isn't needed.
        missing = computed.index[computed.isna()]
        if len(missing):
            ref = _resolve_geographic_reference(state, link)
            if ref is None:
                if state.verbose:
                    print(
                        f'  link_geographic_ids: no reference for '
                        f"'{output_column}'; leaving {len(missing):,} row(s) null."
                    )
            else:
                computed.update(
                    _join_containing_polygon(
                        spine.loc[missing],
                        ref,
                        verbose=state.verbose,
                        label=output_column,
                    )
                )

        if output_column in spine.columns:
            existing = spine[output_column]
            disagree = existing.notna() & computed.notna() & existing.ne(computed)
            if disagree.any():
                sample = pd.DataFrame(
                    {'existing': existing[disagree], 'computed': computed[disagree]}
                ).head(10)
                warnings.warn(
                    f'link_geographic_ids: {int(disagree.sum()):,} row(s) disagree '
                    f"on '{output_column}' between the existing value and the "
                    f'freshly computed spatial join; overwriting with the '
                    f'spatial join. Examples:\n{sample}'
                )

        spine[output_column] = computed
        if state.verbose:
            n = int(computed.notna().sum())
            print(
                f'  link_geographic_ids: {output_column} resolved '
                f'{n:,} of {len(spine):,}.'
            )

    from openplaces.io.harmonizer.diagnostics import (
        save_geographic_id_inheritance_conflicts,
    )

    save_geographic_id_inheritance_conflicts(state)

    state.spine = spine
    return state


@_register('split_by_reference', phase='geometry')
def split_by_reference(
    state: HarmonizeState,
    entity_type: str | None = None,
    recipe_id: str | None = None,
    thresholds: dict | None = None,
) -> HarmonizeState:
    """Split spine geometries at reference polygon boundaries [stub].

    Splits contiguous spine geometries (e.g., large building footprints that
    span multiple parcels) at reference polygon boundaries to reflect
    differences in age, ownership, or use across the merged footprint.

    Intended use: urban rowhouses / townhouses where a single contiguous
    footprint covers multiple independently owned units that differ in
    renovation history, assessed value, etc.

    Parameters
    ----------
    entity_type : str, optional
        Entity type of the reference dataset (e.g. ``'parcel'``).
    recipe_id : str, optional
        Explicit reference recipe ID (takes precedence over entity_type).
    thresholds : dict, optional
        Step-specific thresholds (e.g. ``min_area_m2``).

    Raises
    ------
    NotImplementedError
        Always — this step is not yet implemented.
    """
    raise NotImplementedError(
        "The 'split_by_reference' harmonization step is not yet implemented. "
        'Remove it from the recipe pipeline or implement it in '
        'openplaces/io/harmonizer/spine.py.'
    )
