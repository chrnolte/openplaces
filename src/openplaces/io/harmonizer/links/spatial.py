"""Load a reference and build the spine-to-reference crosswalk by
overlay, then persist it as the link sidecar (link_to_reference).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from openplaces.core.attribute_registry import (
    load_registry,
)
from openplaces.core.schema import (
    AdminId,
    SourceGeometryType,
)
from openplaces.core.tax_class import (
    TAX_CLASS_PARTS,
    TAX_SUBCLASS_PARTS,
    coalesce_tax_class,
)
from openplaces.core.value_basis import name_basis
from openplaces.diagnostics import find_recipes
from openplaces.geo.ids import (
    get_geo_ids,
)
from openplaces.geo.link import get_entity_link_path
from openplaces.geo.polygon import (
    get_areas,
    overlay_polygons,
)
from openplaces.io.aggregate import aggregate_rows
from openplaces.io.harmonizer import (
    HarmonizeState,
    _register,
)
from openplaces.io.harmonizer.links._shared import (
    _CROSSWALK_COLS,
)
from openplaces.io.harmonizer.links.points import (
    _link_spatial_point,
)
from openplaces.io.harmonizer.links.sidecars import (
    _link_fingerprint,
    _load_link_sidecar,
    _write_link_sidecar,
    empty_overlay,
)
from openplaces.io.harmonizer.source_outputs import refuse_stale_value_columns
from openplaces.io.readers import entity_outputs_exist, get_entities
from openplaces.recipe import (
    find_reference_recipe_id,
    get_recipe_id,
    raise_if_coverage_complete,
)
from openplaces.table import require_unique_index


# Writes no spine column: its products are the crosswalk, the overlay
# and the link sidecar, which add_source_evidence and curate read.
@_register(
    'link_to_reference',
    phase='geometry',
    reads=['geometry', 'geometry_source'],
    writes=[],
)
def link_to_reference(
    state: HarmonizeState,
    join: str = 'spatial_overlay',
    entity_type: str | None = None,
    recipe_id: str | None = None,
    thresholds: dict | None = None,
    remap_id: str | None = None,
    source_geometry_type: str | None = None,
    aggregation_function=None,
    sort_by: str | None = None,
    list_columns: list[str] | None = None,
    save_link: bool = True,
    kept_by: str | None = None,
) -> HarmonizeState:
    """Load a reference dataset and build a spine ↔ reference crosswalk.

    Populates ``state.references[recipe_id]``,
    ``state.crosswalks[recipe_id]``, ``state.overlays[recipe_id]`` (for
    ``spatial_overlay`` joins), ``state.reference_types[recipe_id]``, and
    ``state.source_geometry_types[recipe_id]`` (when *source_geometry_type*
    is provided).

    Parameters
    ----------
    join : str
        How to join the reference to the spine:

        ``'spatial_overlay'``
            Polygon-on-polygon identity overlay.  Produces a crosswalk table
            with IoU and area-intersection columns.  Populates
            ``state.overlays[recipe_id]`` with the full geometry-bearing
            overlay result for use by later steps.
        ``'spatial_point'``
            Point-in-polygon sjoin.  Joins reference points to the spine
            entities, and unlinked points to any polygon reference already
            in ``state.references`` matching the reference's entity type.

    entity_type : str, optional
        Auto-discover the best ingest recipe of this entity type for the
        current ``admin_id``.  Ignored when ``recipe_id`` is given.
    recipe_id : str, optional
        Explicit reference recipe ID.  Takes precedence over ``entity_type``.
    thresholds : dict, optional
        For ``spatial_overlay``:
        ``min_fraction_of_largest`` (float, default 1/6) — minimum fraction
        of the largest spine-reference intersection to keep a secondary link.
        ``area_intersection_m2_min`` (float, default 10) — minimum intersection
        area in m² to keep a link.
        For ``spatial_point``:
        ``proximity_m`` (float, default 10) — radius for inner proximity pass.
        ``far_proximity_m`` (float, default 100) — radius for outer proximity
        pass (same-parcel constraint applied).  Set to 0 to disable.
    remap_id : str, optional
        Recipe ID for a column-remap table applied to the reference after
        loading (see :func:`openplaces.io.transform.remap`).
    source_geometry_type : str, optional
        :class:`~openplaces.core.schema.SourceGeometryType` value describing
        what this source represents spatially (e.g. ``'single_building_point'``).
        Stored in ``state.source_geometry_types`` for use by downstream steps
        such as ``classify_footprint_priority``.
    aggregation_function : None, callable, or dict, optional
        Controls how duplicate ``geo_id`` rows in the reference are reduced to
        one row before joining.  ``None`` (default) applies the aggregation
        function from the attribute registry.  A dict maps column names to
        callables; columns absent from the dict fall back to the registry
        default.  Only used for ``spatial_overlay`` joins.
    sort_by : str, optional
        Column to sort reference rows by descending before aggregation.
        Falls back to geometry area when the column is absent and the
        reference is a GeoDataFrame.  Only used for ``spatial_overlay`` joins.
    list_columns : list of str, optional
        Column names for which an extra ``{col}_list`` column is added to the
        aggregated reference, collecting all values per ``geo_id`` into a list.
        Normal scalar aggregation for each column still applies alongside.
        Only used for ``spatial_overlay`` joins.
    save_link : bool, optional
        Persist the join product as a sidecar parquet at the canonical
        entity-link path (default True; every link product is a
        first-class table of the normalized store, so a recipe opts
        *out*, not in). For ``spatial_overlay``: the full many-to-many
        identity overlay (geometry-free, every spine-reference pair
        including sub-threshold slivers, with the crosswalk's link label
        joined on). For ``spatial_point``: the final flat crosswalk (all
        reference columns plus the matched spine id, pass provenance,
        and duplicate flags), geometry-free. On later runs the sidecar
        is reloaded instead of recomputing the join — the overlay is the
        single most expensive harmonize step — iff its footer
        fingerprint (step config, the configs of every prior
        geometry-phase pipeline step, plus size/mtime of the ingest
        inputs) still matches; a deleted input with a tombstone receipt
        stays verifiable. After an overlay reload,
        ``state.overlays[recipe_id]`` carries no geometry column (only
        the area/IoU columns are consumed downstream).
    kept_by : str, optional
        A harmonize recipe whose ``resolve_spine`` decides which rows
        of the unit's reference layers form the reference (for
        ``spatial_overlay``): the rows that recipe keeps, from every
        source it ranks, as :func:`reference_rows_kept_by` describes.
        The footprint geospine names the parcel geospine here, so its
        parcel link reaches the lots the parcel spine keeps rather than
        one ingest of several. The link keeps the name of the
        reference resolved from *recipe_id* or *entity_type*. Where the
        recipe keeps the rows of that one reference alone, nothing
        changes, not even the sidecar's fingerprint. Never a
        ``*recipe_id`` key: the footprint geospine is built before the
        parcel geospine, so it depends on that recipe's ingests, not on
        its output.
    """
    if state.spine is None:
        warnings.warn('link_to_reference: spine is None; skipping.')
        return state

    resolved_recipe_id, resolved_entity_type = _resolve_reference_recipe(
        recipe_id, entity_type, state.admin_id
    )
    if resolved_recipe_id is None:
        if state.verbose:
            print(
                f'  Link ({join}): no reference recipe found for '
                f'entity_type={entity_type!r} and {state.admin_id}. '
                'Skipping.'
            )
        return state

    if source_geometry_type is not None:
        state.source_geometry_types[resolved_recipe_id] = SourceGeometryType(
            source_geometry_type
        )

    if join == 'spatial_overlay':
        return _link_spatial_overlay(
            state,
            resolved_recipe_id,
            resolved_entity_type,
            thresholds or {},
            aggregation_function,
            sort_by,
            list_columns,
            save_link,
            kept_by=kept_by,
        )
    elif join == 'spatial_point':
        return _link_spatial_point(
            state,
            resolved_recipe_id,
            resolved_entity_type,
            remap_id,
            thresholds or {},
            save_link,
        )
    else:
        raise ValueError(
            f"Unknown join mode: '{join}'. "
            "Expected 'spatial_overlay' or 'spatial_point'."
        )


def _resolve_reference_recipe(
    recipe_id: str | None,
    entity_type: str | None,
    admin_id: AdminId | None,
) -> tuple[str | None, str | None]:
    """Return (resolved_recipe_id, entity_type) for a reference step."""
    if recipe_id is not None:
        derived_type = entity_type
        if derived_type is None:
            base = recipe_id.split('_')[-1]
            derived_type = base.split('-')[0]
        return recipe_id, derived_type
    if entity_type is not None and admin_id is not None:
        found_id = _find_reference_recipe(entity_type, admin_id)
        return found_id, entity_type
    return None, None


def _find_reference_recipe(entity_type: str, admin_id: AdminId) -> str | None:
    """Auto-discover the reference ingest recipe for *entity_type*.

    See :func:`openplaces.recipe.find_reference_recipe_id` for the
    rule. The choice reads recipes only: the DAG calls this before the
    run's ingests have written anything, to declare the sidecar this
    step will write, so it must not depend on which outputs exist yet.
    The recipe index is read here, in this module's namespace, so a
    test can substitute it.
    """
    return find_reference_recipe_id(
        entity_type, admin_id, recipes=find_recipes(entity_type, stage='ingest')
    )


def overlay_step_config(
    min_fraction: float,
    area_min_m2: float,
    sort_by: str | None,
    list_columns: list[str] | None,
    aggregation_function,
    kept_config: dict | None = None,
) -> dict:
    """The step configuration an overlay link's fingerprint records.

    One function for the linking step and the geospine loader, so the two
    compute the same fingerprint. *kept_config* (from
    :func:`reference_rows`) enters only when a ``kept_by`` reference
    differs from the plain one, so every other sidecar keeps the
    fingerprint it was written with.
    """
    config = {
        'min_fraction_of_largest': min_fraction,
        'area_intersection_m2_min': area_min_m2,
        'sort_by': sort_by,
        'list_columns': list_columns,
        'aggregation_function': (
            None if aggregation_function is None else str(aggregation_function)
        ),
    }
    if kept_config is not None:
        config['kept_by'] = kept_config
    return config


def reference_rows(
    recipe_id: str,
    admin_id: AdminId | None,
    kept_by: str | None = None,
    verbose: bool = False,
):
    """Rows of an overlay link's reference, and the config that chose them.

    Without *kept_by*, the reference recipe's own rows for the unit, as
    always. With it, the rows :func:`reference_rows_kept_by` returns,
    unless that recipe keeps the rows of *recipe_id* alone, in which
    case the plain rows are returned, so a unit with one parcel layer
    reads and fingerprints exactly what it did before.

    Returns
    -------
    tuple
        The reference rows (None or empty when the unit has none) and the
        ``kept_by`` configuration to fingerprint, None when the plain
        reference was read.
    """
    if kept_by:
        kept = reference_rows_kept_by(kept_by, admin_id, verbose=verbose)
        if kept is not None:
            rows, config = kept
            if set(config['sources']) != {recipe_id}:
                return rows, config
    refuse_stale_value_columns(recipe_id, admin_id, 'link_to_reference')
    return get_entities(recipe_id, admin_id, geom=True, missing='warn'), None


def reference_rows_kept_by(
    spine_recipe_id: str, admin_id: AdminId | None, verbose: bool = False
):
    """The rows of a spine's own sources that its ``resolve_spine`` keeps.

    Runs the first ``resolve_spine`` step of *spine_recipe_id*, with the
    unit's patches applied, exactly as that recipe's run would, and
    returns, for every source it kept rows of, that source's full rows
    (every column the ingest wrote) for the kept ids. Each kept row is
    taken from the source its ``geometry_source`` label names, so an
    outline two layers draw identically comes from the layer the spine
    ranked first. This is how the footprint geospine, built before the
    parcel geospine, links to the lots the parcel spine will keep:
    resolving the spine again is cheap next to the overlay, and reading
    its output instead would make the two geospines depend on each other.

    Returns
    -------
    tuple or None
        ``(rows, config)``, where *config* records the recipe, the
        fingerprint-relevant ``resolve_spine`` step and the source recipe
        ids that supplied rows, sorted. None when the recipe has no
        ``resolve_spine`` step or keeps no rows for the unit.
    """
    import geopandas as gpd

    from openplaces.io.harmonizer.links.sidecars import _fingerprint_safe_step
    from openplaces.io.harmonizer.spine import _expand_auto_discover, resolve_spine
    from openplaces.recipe import apply_recipe_patches, get_recipe_by_id

    recipe = get_recipe_by_id(spine_recipe_id)
    recipe, _ = apply_recipe_patches(recipe, admin_id)
    step = next(
        (
            s
            for s in recipe.get('pipeline') or []
            if isinstance(s, dict) and s.get('step') == 'resolve_spine'
        ),
        None,
    )
    if step is None:
        return None
    params = {k: v for k, v in step.items() if k not in ('step', 'checkpoint')}
    shim = HarmonizeState(recipe=recipe, admin_id=admin_id, verbose=False, timer=None)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        shim = resolve_spine(shim, **params)
    spine = shim.spine
    if spine is None or len(spine) == 0 or 'geometry_source' not in spine.columns:
        return None

    # Labels name sources as resolve_spine stamped them; a bundled
    # additional_layers table carries no outline of its own.
    label_to_recipe: dict[str, str] = {}
    for src in _expand_auto_discover(params.get('sources') or [], shim):
        if src.get('layer') or not src.get('recipe_id'):
            continue
        label_to_recipe.setdefault(src.get('label', src['recipe_id']), src['recipe_id'])

    parts = []
    used = []
    kept_by_label = spine.groupby('geometry_source', observed=True).groups
    for label, kept_ids in kept_by_label.items():
        source_id = label_to_recipe.get(label)
        if source_id is None:
            continue
        rows = get_entities(source_id, admin_id, geom=True, missing='warn')
        if rows is None or len(rows) == 0:
            continue
        rows = rows[rows.index.isin(set(kept_ids))]
        if len(rows):
            parts.append(rows)
            used.append(source_id)
    if not parts:
        return None
    if verbose:
        counts = ', '.join(
            f'{rid}: {len(p):,d}' for rid, p in zip(used, parts, strict=True)
        )
        print(f'  Link (overlay): reference rows kept by {spine_recipe_id} ({counts})')
    crs = next(p.crs for p in parts if getattr(p, 'crs', None) is not None)
    rows = gpd.GeoDataFrame(
        pd.concat([p.to_crs(crs) for p in parts], sort=False),
        geometry='geometry',
        crs=crs,
    )
    config = {
        'recipe_id': spine_recipe_id,
        'resolve_spine': _fingerprint_safe_step(step),
        'sources': sorted(used),
    }
    return rows, config


def _prepare_reference(
    ref_raw,
    recipe_id: str,
    entity_type: str | None,
    state: HarmonizeState,
    aggregation_function=None,
    sort_by: str | None = None,
    list_columns: list[str] | None = None,
):
    """Prepare a raw polygon reference for overlaying or attribution.

    Shared by :func:`_link_spatial_overlay` and the geospine loader step,
    so an attribute-only recipe reloading a persisted overlay reproduces
    exactly the reference table the overlay was computed against: geo_id
    deduplication, numeric coercion, combined land-use labels, areas,
    per-geo_id aggregation with collision renames, and the derived
    improvement value per hectare.

    The density is derived per basis, each from its own column
    (`improvement_value_market_per_ha`, `improvement_value_assessed_per_ha`);
    a reader of it chooses the basis per row
    (:func:`openplaces.core.value_basis.read_value_parts_on_one_basis`).

    Returns the aggregated reference indexed by ``parcel_id`` (the geo_id
    under the crosswalk's reference-level name).
    """
    ref = ref_raw.copy()

    # A source can carry a handful of degenerate non-polygon geometries
    # (digitizing artifacts, e.g. a 2-point LineString parcel boundary, or a
    # null geometry) that would otherwise crash geopandas.overlay's
    # mixed-geometry-type check for the entire admin unit. The consumer
    # is a polygon-on-polygon identity overlay, so drop them here instead.
    valid_polygon = ref.geometry.notna() & ref.geometry.geom_type.isin(
        ('Polygon', 'MultiPolygon')
    )
    if (~valid_polygon).any():
        if state.verbose:
            print(
                f'  Link (overlay): dropped {(~valid_polygon).sum()} '
                f'non-polygon/null {entity_type or "ref"} geometries'
            )
        ref = ref[valid_polygon]

    # geo_id is generated at ingest only for parcels; footprint/building
    # references (e.g. FEMA) arrive without it, so derive the same stable
    # geometry-hash id here to dedup identical geometries below.
    if 'geo_id' not in ref.columns:
        ref['geo_id'] = get_geo_ids(ref, handle_duplicates=False)

    registry = load_registry()
    numeric_attrs = set(registry.index[registry['data_type'].isin(['float', 'int'])])
    for numeric_col in numeric_attrs:
        if numeric_col in ref.columns:
            ref[numeric_col] = pd.to_numeric(ref[numeric_col], errors='coerce')

    # Build the combined group label for whichever vocabulary the
    # reference carries: parcels the assessor's class (its words, else a
    # crosswalk's translation), buildings/footprints NSI's damage
    # category.
    for _parts, _sub_parts, _combined in (
        (TAX_CLASS_PARTS, TAX_SUBCLASS_PARTS, 'tax_class_label'),
        (('damage_category',), ('damage_subcategory',), 'damage_category_combined'),
    ):
        _base = coalesce_tax_class(ref, _parts)
        if _base is not None:
            _label = _base.astype(str).fillna('n/a')
            _sub = coalesce_tax_class(ref, _sub_parts)
            if _sub is not None:
                _label = _label + ' | ' + _sub.astype(str).fillna('n/a')
            ref[_combined] = pd.Categorical(_label)
    ref['has_duplicate_geometry'] = ref['geo_id'].duplicated(keep=False)
    if entity_type in ('footprint', 'building'):
        metric_unit, imperial_unit = 'm2', 'sqft'
    elif entity_type == 'admin':
        metric_unit, imperial_unit = 'km2', 'sqmi'
    else:
        metric_unit, imperial_unit = 'ha', 'ac'

    metric_col = f'area_{metric_unit}'
    imperial_col = f'area_{imperial_unit}'
    ref[metric_col] = get_areas(ref, metric_unit)
    ref[imperial_col] = get_areas(ref, imperial_unit)

    ref_polys = ref[~ref['geo_id'].duplicated()][
        [
            c
            for c in [
                'geometry',
                'geo_id',
                metric_col,
                imperial_col,
                'has_duplicate_geometry',
            ]
            if c in ref.columns
        ]
    ].copy()
    if 'geo_id' in ref_polys.columns:
        ref_polys.index = ref_polys['geo_id'].rename('parcel_id')

    ref_agg = aggregate_rows(
        ref,
        by='geo_id',
        aggregation_function=aggregation_function,
        sort_by=sort_by,
        list_columns=list_columns,
    )
    if ref_agg is not None:
        # A summed value no row of the group states is missing, not 0:
        # a unit whose roll states only assessed values would otherwise
        # read 0 on the market basis, and an evidence reader takes a
        # stated market value before any assessed one (rule 1 of the
        # round-3 ruling, plan vacancy-evidence-and-value-units 10.8).
        valued = [c for c in ref_agg.columns if name_basis(c) is not None and c in ref]
        if valued:
            stated = ref[['geo_id', *valued]].groupby('geo_id').count()
            for column in valued:
                ref_agg[column] = ref_agg[column].where(
                    stated[column].reindex(ref_agg.index).gt(0)
                )
        ref_agg['n_parcels'] = ref.groupby('geo_id').size()
        collision_cols = [
            c for c in ref_polys.columns if c in ref_agg.columns and c != 'geo_id'
        ]
        if collision_cols:
            from openplaces.io.harmonizer.attributes import _resolve_suffix

            ref_suffix = _resolve_suffix(recipe_id, entity_type, state, default='_ref')
            ref_polys = ref_polys.rename(
                columns={c: f'{c}_geometry' for c in collision_cols}
            )
            ref_agg = ref_agg.rename(
                columns={c: f'{c}{ref_suffix}' for c in collision_cols}
            )
        ref_polys = ref_polys.join(ref_agg)
    area_ha_col = next(
        (c for c in ('area_ha', 'area_ha_geometry') if c in ref_polys.columns), None
    )
    # One density per basis, each from its own column; a reader picks
    # the basis per row (core.value_basis).
    for column in ('improvement_value_market', 'improvement_value_assessed'):
        if column in ref_polys.columns and area_ha_col is not None:
            ref_polys[f'{column}_per_ha'] = ref_polys[column] / ref_polys[area_ha_col]
    return ref_polys


def _link_spatial_overlay(
    state: HarmonizeState,
    recipe_id: str,
    entity_type: str | None,
    thresholds: dict,
    aggregation_function=None,
    sort_by: str | None = None,
    list_columns: list[str] | None = None,
    save_link: bool = False,
    kept_by: str | None = None,
) -> HarmonizeState:
    """Polygon-on-polygon identity overlay; builds spine-reference crosswalk."""
    min_fraction = thresholds.get('min_fraction_of_largest', 1 / 6)
    area_min_m2 = thresholds.get('area_intersection_m2_min', 10)
    spine_id_col = state.spine.index.name

    # missing='warn': a reference recipe can genuinely have zero coverage for
    # this admin unit (see _link_spatial_point's identical handling) -- an
    # expected admin-scoped gap, not an error.
    ref_raw, kept_config = reference_rows(
        recipe_id, state.admin_id, kept_by, verbose=state.verbose
    )
    if ref_raw is None or len(ref_raw) == 0:
        # Built for the unit without rows, or never built: the read
        # returns both alike, and the error names which one it was.
        raise_if_coverage_complete(
            recipe_id,
            state.admin_id,
            saved_empty=lambda: entity_outputs_exist(recipe_id, state.admin_id),
        )
        if (
            save_link
            and state.spine is not None
            and entity_outputs_exist(recipe_id, state.admin_id)
        ):
            # The reference was built for the unit and has no rows:
            # the sidecar is written without rows, since the link was
            # looked for and none found. An unbuilt reference writes
            # none, so the curate readers refuse the missing file
            # until the link is computed against it.
            sidecar_path = get_entity_link_path(
                get_recipe_id(state.recipe), recipe_id, state.admin_id
            )
            fingerprint = _link_fingerprint(
                state,
                recipe_id,
                overlay_step_config(
                    min_fraction,
                    area_min_m2,
                    sort_by,
                    list_columns,
                    aggregation_function,
                    kept_config,
                ),
            )
            empty = empty_overlay(state.spine.index)
            _write_link_sidecar(
                sidecar_path,
                empty,
                empty[[]].assign(link=pd.Series(dtype='str', index=empty.index)),
                fingerprint,
                snapped=empty[[]] if thresholds.get('snap_chains') else None,
                verbose=state.verbose,
            )
        if state.verbose:
            print(f'  Link (overlay): no {recipe_id} for {state.admin_id}; skipping.')
        return state
    if state.verbose:
        print(
            f'  Link (overlay): {len(ref_raw):,d} {entity_type or "ref"} ({recipe_id})'
        )

    ref_polys = _prepare_reference(
        ref_raw,
        recipe_id,
        entity_type,
        state,
        aggregation_function=aggregation_function,
        sort_by=sort_by,
        list_columns=list_columns,
    )

    sidecar_path = None
    fingerprint = None
    footprints_on_ref = None
    if save_link:
        sidecar_path = get_entity_link_path(
            get_recipe_id(state.recipe), recipe_id, state.admin_id
        )
        fingerprint = _link_fingerprint(
            state,
            recipe_id,
            overlay_step_config(
                min_fraction,
                area_min_m2,
                sort_by,
                list_columns,
                aggregation_function,
                kept_config,
            ),
        )
        if not state.reprocess:
            footprints_on_ref = _load_link_sidecar(
                sidecar_path, fingerprint, spine_id_col, verbose=state.verbose
            )
    computed_fresh = footprints_on_ref is None

    if computed_fresh:
        footprints_on_ref = overlay_polygons(
            state.spine,
            ref_polys,
            suffixes=('_spine', '_ref'),
            how='identity',
            iou=True,
            geom=True,
        )
    if state.verbose:
        print(
            f'  Link (overlay): {len(footprints_on_ref):,d} '
            f'spine-{entity_type or "ref"} overlaps'
        )
    if state.timer:
        state.timer.mark('Link')

    crosswalk = _build_crosswalk(
        footprints_on_ref, spine_id_col, min_fraction, area_min_m2
    )

    snapped_links = None
    if thresholds.get('snap_chains'):
        crosswalk, snapped_links = snap_chained_links(
            crosswalk,
            spine_id_col,
            fraction_max=float(thresholds.get('chain_fraction_max', 0.75)),
        )
        if state.verbose and len(snapped_links):
            n_snapped = snapped_links.index.get_level_values(spine_id_col).nunique()
            print(
                f'  Link (overlay): snapped {n_snapped:,d} chain-displaced '
                'footprints to their dominant parcel'
            )

    # Written on the reload path too (not just computed_fresh): the link and
    # chain labels are rebuilt from the current crosswalk every run, so the
    # sidecar must be rewritten to keep its stored labels in sync (the raw
    # overlay rows and the fingerprint are carried over unchanged).
    if save_link:
        _write_link_sidecar(
            sidecar_path,
            footprints_on_ref,
            crosswalk,
            fingerprint,
            snapped=snapped_links,
            verbose=state.verbose,
        )

    state.references[recipe_id] = ref_polys
    state.crosswalks[recipe_id] = crosswalk
    state.overlays[recipe_id] = footprints_on_ref
    if entity_type:
        state.reference_types[recipe_id] = entity_type
    return state


def _build_crosswalk(
    footprints_on_ref,
    spine_id_col: str,
    min_fraction: float,
    area_min_m2: float,
) -> pd.DataFrame:
    """Build the trimmed spine-reference crosswalk from the identity overlay.

    Pure function shared by the fresh-overlay and sidecar-reload paths, so
    the sliver trimming and link labeling can never diverge between them.
    Tolerates a geometry-free overlay (the reloaded sidecar).
    """
    # A repeated (spine id, reference id) pair is not a real overlap: a
    # genuine multi-overlap pairs one spine id with several *distinct*
    # reference ids, never twice with the same one. Left alone, the
    # copies go down the multi branch, compete on area, and one is
    # trimmed as a neighbor.
    #
    # Measured over the 2026-09-08 rebuild, every such pair was an exact
    # duplicate row, identical in every column including the
    # intersection area, in 2 to 32 copies (Wake NC: 386 pairs over
    # 1,886 rows; Harris TX: 3 over 6). Dropping exact copies is
    # therefore lossless, and it has to happen before the guard, which
    # otherwise fails a third of the counties on rows that carry no
    # information. Anything that survives this is a pair whose rows
    # actually disagree, which is the case worth refusing.
    footprints_on_ref = footprints_on_ref[~footprints_on_ref.duplicated(keep='first')]
    require_unique_index(
        footprints_on_ref.index, f'link_to_reference crosswalk on {spine_id_col}'
    )

    crosswalk_cols = [v for v in _CROSSWALK_COLS if v in footprints_on_ref.columns]
    mask_multi = footprints_on_ref.index.get_level_values(spine_id_col).duplicated(
        keep=False
    )

    footprints_single = (
        footprints_on_ref[~mask_multi]
        .reset_index()
        .set_index(spine_id_col)[['parcel_id'] + crosswalk_cols]
    )
    footprints_single.insert(
        1,
        'link',
        np.where(
            footprints_single['parcel_id'].notnull(),
            'unique parcel',
            'no parcel',
        ),
    )

    footprints_multi = footprints_on_ref[mask_multi].copy()
    footprints_multi['fraction_of_largest'] = (
        footprints_multi['area_intersection_m2']
        / footprints_multi.groupby(spine_id_col)['area_intersection_m2'].transform(
            'max'
        )
    ).round(3)

    mask_identified = footprints_multi.index.get_level_values('parcel_id').notnull()
    footprints_multi_identified = footprints_multi[mask_identified]
    footprints_multi_unidentified = footprints_multi[~mask_identified]

    footprints_multi_identified_trimmed = footprints_multi_identified.query(
        f'fraction_of_largest >= {min_fraction} '
        f'and area_intersection_m2 >= {area_min_m2}'
    )
    footprints_multi_trimmed = pd.concat(
        [footprints_multi_identified_trimmed, footprints_multi_unidentified]
    )
    mask_still_multi = footprints_multi_trimmed.index.get_level_values(
        spine_id_col
    ).duplicated(keep=False)

    multi_crosswalk_cols = [v for v in _CROSSWALK_COLS if v in footprints_multi.columns]
    footprints_single_from_multi = (
        footprints_multi_trimmed[~mask_still_multi]
        .reset_index()
        .set_index(spine_id_col)[['parcel_id'] + multi_crosswalk_cols]
    )
    footprints_single_from_multi.insert(
        1,
        'link',
        np.where(
            footprints_single_from_multi['parcel_id'].notnull(),
            'unique parcel (dropping small neighbor)',
            'no parcel',
        ),
    )

    footprints_single = pd.concat(
        [
            footprints_single.drop(
                set(footprints_single.index) & set(footprints_single_from_multi.index)
            ),
            footprints_single_from_multi,
        ]
    ).sort_index()

    split_cols = [v for v in _CROSSWALK_COLS if v in footprints_multi_trimmed.columns]
    footprints_to_split = footprints_multi_trimmed[mask_still_multi][
        split_cols + (['geometry'] if 'geometry' in footprints_multi_trimmed else [])
    ].copy()
    footprints_to_split.insert(0, 'link', 'multi-parcel footprint')

    return pd.concat(
        [
            footprints_single.reset_index().set_index([spine_id_col, 'parcel_id']),
            footprints_to_split.drop(columns='geometry', errors='ignore'),
        ]
    ).sort_index()


def snap_chained_links(
    crosswalk: pd.DataFrame,
    spine_id_col: str,
    fraction_max: float = 0.75,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Snap chain-displaced multi-parcel links to their dominant parcel.

    A footprint layer displaced relative to the parcel layer makes each
    footprint straddle its own parcel and the next one over, chaining
    footprint-parcel-footprint-parcel down the block and inflating
    n_parcels_per_footprint for every home on it. Such a footprint is snapped
    to its dominant (largest-intersection) parcel when

    - every minor link's parcel is a *different* footprint's dominant or
      unique parcel — the neighbor demonstrably has its own building. A
      genuine shared row-house footprint never satisfies this: the
      neighboring parcels' only building is the shared footprint itself, so
      real multi-parcel buildings keep their multi links; and
    - every minor link's fraction_of_largest is at most *fraction_max* —
      a near-equal split leaves the dominant side genuinely ambiguous, so it
      is left alone.

    Ownership is computed from the pre-snap crosswalk (dominants never move),
    so one pass resolves whole chains deterministically regardless of row
    order. Uses no geometry, so it works identically on a reloaded
    geometry-free link sidecar.

    Returns
    -------
    tuple of (pandas.DataFrame, pandas.DataFrame)
        The adjusted crosswalk — each snapped footprint collapses to a single
        link relabeled ``'unique parcel (snapped from chain)'`` — and the
        removed minor rows (empty when nothing was snapped).
    """
    multi = crosswalk[crosswalk['link'] == 'multi-parcel footprint']
    if multi.empty:
        return crosswalk, crosswalk.iloc[0:0]

    flat = multi.reset_index().sort_values(
        'area_intersection_m2', ascending=False, kind='stable'
    )
    is_dominant = ~flat.duplicated(subset=spine_id_col).to_numpy()

    single_links = crosswalk['link'].astype('string').str.startswith('unique parcel')
    owned = set(
        crosswalk.index.get_level_values('parcel_id')[
            single_links.fillna(False).to_numpy()
        ].dropna()
    )
    owned |= set(flat.loc[is_dominant, 'parcel_id'].dropna())

    if 'fraction_of_largest' in flat.columns:
        fraction = pd.to_numeric(flat['fraction_of_largest'], errors='coerce')
    else:
        fraction = flat['area_intersection_m2'] / flat.groupby(spine_id_col)[
            'area_intersection_m2'
        ].transform('max')

    # A minor link's parcel in `owned` is necessarily another footprint's home:
    # a footprint is either a multi or a single link (never both), and within
    # one footprint the dominant and minor parcels are distinct index entries.
    # The dominant side must be a real parcel — a footprint whose largest
    # overlap is the unmatched (null-parcel) identity remainder has nothing to
    # snap to.
    minor_ok = flat['parcel_id'].isin(owned) & (fraction <= fraction_max)
    row_ok = pd.Series(
        np.where(is_dominant, flat['parcel_id'].notna(), minor_ok),
        index=flat.index,
    )
    snap_fp = row_ok.groupby(flat[spine_id_col]).transform('all').to_numpy()

    minor_pairs = pd.MultiIndex.from_frame(
        flat.loc[snap_fp & ~is_dominant, [spine_id_col, 'parcel_id']]
    )
    dominant_pairs = pd.MultiIndex.from_frame(
        flat.loc[snap_fp & is_dominant, [spine_id_col, 'parcel_id']]
    )
    snapped = crosswalk.loc[crosswalk.index.isin(minor_pairs)]
    out = crosswalk.drop(index=snapped.index)
    out.loc[out.index.isin(dominant_pairs), 'link'] = (
        'unique parcel (snapped from chain)'
    )
    return out, snapped
