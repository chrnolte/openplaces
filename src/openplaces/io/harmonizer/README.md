<!-- Reference for `openplaces.io.harmonizer`. AGENTS.md points
contributors and coding agents here before changes to this package. -->

# openplaces.io.harmonizer — Reference

## Overview

Recipe-driven composable pipeline: each step is a registered function
`(state: HarmonizeState, **params) -> HarmonizeState`.  Steps are listed in
the recipe's `pipeline:` key and dispatched via `_STEP_REGISTRY`. Each
registration carries a `phase` tag (`_STEP_PHASES`): `'geometry'` for steps
that mutate spine rows/geometry or run spatial joins, `'attributes'`
(default) for steps that only read or annotate. The tag feeds the
link-sidecar fingerprint (a changed prior geometry step invalidates a
persisted overlay) and defines which recipe hosts a step under the
geospine split: a *geospine* recipe runs the geometry phase and persists
every link product (`save_link` default-on), and an *attribute* recipe
(`entity_recipe:` the geospine, `save_to: geometry: false`) starts with
`load_geospine` (load.py) to restore the spine, crosswalks, overlays, and
prepared references from those persisted tables -- never from a new
spatial computation. A stale or missing sidecar raises with instructions
to rerun the geospine (fail closed).

**Scope: the core structure, with minimal redundancy.** Harmonize builds
each entity's spine and the keys between entities. An attribute lands
once, on the entity it describes (`core/schema.ENTITY_DEFINITIONS`):
a property's room counts on the property spine, not also on parcels.
A preliminary derived column (an early `occupancy_type`) is allowed
only where an enrich step needs it to choose its rows; none does yet.
Enrichment adds external evidence to an entity; curation assembles one
dataset per entity type and does the cross-entity aggregation. See
AGENTS.md, "Entity model and stage roles", for the full rule and the one
known exception still to migrate (the parcel geospine's property join).

Entry points: `harmonize(recipe, admin_ids, ...)` in `__init__.py`.

---

## HarmonizeState (\_\_init\_\_.py)

Central mutable container passed through all steps.

| Field | Type | Purpose |
|-------|------|---------|
| `recipe` | dict | Loaded harmonization recipe |
| `admin_id` | AdminId \| None | Current admin unit being processed |
| `verbose` | bool | Per-step print output |
| `timer` | object \| None | Timing helper |
| **`spine`** | GeoDataFrame \| None | Primary entity being built (index name = spine_id_col, e.g. `footprint_id`) |
| **`references`** | dict[str, GDF] | Reference datasets keyed by resolved recipe_id |
| **`crosswalks`** | dict[str, GDF] | Spine ↔ reference join tables (MultiIndex for polygon overlays, flat for point joins) |
| **`overlays`** | dict[str, GDF] | Full geometry-bearing polygon overlay results |
| `reference_types` | dict[str, str] | recipe_id → entity_type string |
| `source_geometry_types` | dict[str, SGT] | recipe_id → SourceGeometryType (used to detect dwelling/building evidence) |
| `simplified_geometry` | GeoSeries \| None | Set by simplify_geometries step |
| `metadata` | dict | Arbitrary intermediates (inferred footprints, source assignments, …) |

Helper methods: `get_crosswalks_by_type(entity_type)`, `get_references_by_type(entity_type)`.

---

## Crosswalk Data Structures

### Polygon reference crosswalk (spatial_overlay)
- **Index**: MultiIndex `[spine_id_col, reference_id_col]` (e.g. `footprint_id`, `parcel_id`)
- **Columns**: `link` (quality label), `area_intersection_m2`, `iou`,
  `area_intersection_m2_inner`, `fraction_of_largest`

### Point reference crosswalk (spatial_point)
- **Index**: Point reference's native index
- **Columns**: All reference columns + `spine_id_col` showing which spine entity each point was matched to (null = unmatched)

---

## Suffix Naming

Each evidence column carries a provenance suffix. The suffix includes exactly the
components that disambiguate, which is **intentional, not an inconsistency**:

- **Point / building-level refs** include **entity-level + source**:
  `_point_suffix()` → `_{entity_type}_{source_id}` (e.g. `_building_nsi`,
  `_dwelling_overture`). The entity level is kept because the three building entities
  (footprint / building / dwelling) are routinely conflated; the source is kept
  because point sources differ in meaning.
- **Polygon / parcel refs** include **entity-level only**:
  `_resolve_suffix()` → `_{entity_type}` (e.g. `_parcel`). Parcel layers are
  interchangeable, so the source is deliberately omitted. (If the reference entity
  type equals the spine entity type it falls back to source_id.)

So the same feature from two sources yields distinct columns:
`occupancy_type_building_nsi`, `damage_subcategory_parcel`.

**Relational counts** use `n_{counted}s_per_{grouping}` (totals, include self):
`n_parcels_per_building`, `n_buildings_per_parcel`. **Source counts** keep the
entity stem + source: `n_buildings_nsi`, `n_dwellings_overture`.

**Output ordering** is rule-based (no explicit list): the curate `order_columns`
step derives the order from the provenance suffix + the attribute registry `sort`
rank. Phases: identity → source-evidence (by source: count → id → attribute) →
canonical → metrics → inferred → occupancy finals.

---

## Pipeline Steps

### A. PREPROCESS

#### `resolve_spine` (spine.py)
Build the spine from prioritized sources via IoU deduplication.

**Recipe params** — `sources` list (each: `recipe_id`/`label` or `auto_discover: true` +
`entity_type`), `thresholds`:
- `min_area_m2` — drop geometries below this before merging
- `overlap_iou_max` — two footprints with IoU > this are considered duplicates
- `elongated_aspect_min/angle_tol/long_overlap_min/lateral_sep_ratio` — elongated-duplicate
  filter (catches sideways-displaced trailers)

**State**: writes `spine` (`geometry`, `source` columns).

---

### B. ATTRIBUTE SOURCES TO SPINE

#### `link_to_reference` (links/spatial.py, points.py, sidecars.py)
Load a reference dataset and build a spine ↔ reference crosswalk.

A step naming an `entity_type` instead of a `recipe_id` resolves its
reference with `recipe.find_reference_recipe_id`: the covering ingest
recipe with the most specific admin scope, then the newest version, then
the alphabetically first id, skipping supplements, patches, and recipes
declared without geometry (a flat source file, `save_to: geometry:
false`). The choice reads recipes only, never the outputs on disk: the
DAG makes it while planning, before the run's ingests exist, to declare
the sidecar the job will write.

**A unit with several parcel layers links footprints to one of them**
unless the step names `kept_by: US_parcel-geospine-2026`. The reference
is then the rows that recipe's `resolve_spine` keeps for the unit, from
every layer it ranks (`reference_rows_kept_by`), resolved again in
memory because the footprint geospine is built before the parcel
geospine. The link keeps the name of the reference resolved above, so
the curate steps find it unchanged, and a unit whose parcel spine keeps
one layer reads and fingerprints exactly what it did without the key.
DC sets it in a patch (`US-DC_footprint-geospine-2026`), where the
record lots the plain rule chose lie under the tax lots the parcel
spine keeps. `load_geospine` applies the unit's patches to the geospine
recipe it restores, so a patched geometry step does not read as stale.

**join modes**:

**`spatial_overlay`** (polygon-on-polygon):
1. Load reference, aggregate by `geo_id` using attribute registry functions
2. Run `overlay_polygons(how='identity', iou=True)` — or, with `save_link`
   (default **on**; opt out with `save_link: false`), reload the persisted
   link sidecar instead when its footer fingerprint (format 2: step config
   + the ordered configs of every prior geometry-phase pipeline step +
   size/mtime of the recipe's ingest inputs; tombstone receipts stand in
   for deliberately deleted inputs) still matches and `state.reprocess` is
   False. A reloaded overlay is geometry-free (only area/IoU columns are
   consumed downstream).
3. Build the trimmed crosswalk via `_build_crosswalk` (shared by fresh and
   reload paths); thresholds:
   - `min_fraction_of_largest` (default 1/6): drop secondary links below this fraction
   - `area_intersection_m2_min` (default 10 m²): minimum intersection to keep
   - `snap_chains` (default false) + `chain_fraction_max` (default 0.75):
     apply `snap_chained_links` after the trim — a multi-parcel footprint
     collapses to its dominant parcel (link label
     `'unique parcel (snapped from chain)'`) when every minor link's parcel
     is a *different* footprint's dominant/unique parcel (chain-displaced
     footprint layers; a genuine shared row-house footprint never qualifies)
     and each minor `fraction_of_largest <= chain_fraction_max`. Geometry-free,
     so it runs identically on the reload path; deliberately NOT part of the
     sidecar fingerprint (toggling it never forces an overlay recompute).
4. With `save_link` (default on): write the geometry-free FULL n:m overlay (every
   pair incl. sub-threshold slivers, crosswalk `link` label left-joined,
   null = trimmed-out) to the canonical entity-link path
   (`get_entity_link_path`, beside the finer entity's output). Consumed by
   the curate stage's `collect_link_ids` (parcel_id_all) and
   `split_curated_values` (both filter `link.notna()`). Rewritten on the
   reload path too, so stored labels always match the current crosswalk.
   With snapping enabled, a `link_chain` column records the adjustment:
   `'snapped minor'` on removed pairs (their `link` is null, excluded from
   attribution/apportionment like slivers) and `'snapped dominant'` on the
   promoted 1-1 link.
5. Writes: `references`, `crosswalks` (MultiIndex), `overlays`, `reference_types`, `source_geometry_types`

**`spatial_point`** (point-in-polygon, Lochhead Table 3 four-pass; with
`save_link`, default on, the final flat crosswalk is persisted
geometry-free at the entity-link path and reloaded on later runs while
its fingerprint matches, skipping every pass below):
0. Optional pre-link duplicate resolution: `thresholds.resolve_duplicates`
   (`key`: any ref column, default `building_id_ubid`; `'olc'` = the computed
   ~3 m `_olc` location cell; `ignore_sources`: labels from the linked
   recipe's source-labels sidecar, `[]` for NSI 2026; the post-link
   duplicate drop and the `exclude_from_upward_correction` flag read the
   same list)
   runs `flag_duplicate_points` — within groups sharing the key, low-rank
   sources colocated with a higher-level record get
   `duplicate_resolution = 'colocated low-rank source'`. Rows are flagged,
   never dropped; the label rides through every pass onto the crosswalk, and
   `_attribute_point_reference` excludes flagged rows from ALL aggregates at
   the merge (occupancy/group picks, value sums, counts, collected ids).
1. Pass 1 — `sjoin(predicate='within')`
2. Pass 2 — `sjoin_nearest()` up to `proximity_m` (default 10 m)
3. Pass 3 — `sjoin_nearest()` up to `far_proximity_m` (default 100 m), constrained to same parcel
4. Pass 4 — `sjoin_nearest()` up to `unbounded_proximity_m` (default 0 = disabled)
5. Optional: size-limit filter (drop area outliers by occupancy class)
6. Optional: `aggregate_multipoint` — collapse multiple points per footprint into one row
7. Writes: `references`, `crosswalks` (flat), `reference_types`, `source_geometry_types`

---

#### `infer_spine_additions` (links/additions.py)
Add spine entries from parcel-only coverage (no linked footprint, high improvement value).

Thresholds: `n_per_group_min` (mean footprints/parcel ≥ this), `value_per_ha_quantile`
(improvement_value_market_per_ha ≥ this quantile). A candidate's density counts an
account value its layer repeats on several polygons of one key once, over the
key's summed area (`account_value_density`), so a plat of lots sharing one
account's improvement gets no stand-in on each lot; the calibration still reads
each polygon's own density. With `skip_beside_drawn_account` (on in the
footprint geospine) a lot of an account whose building is drawn on another of
its lots gets no stand-in; an account with no drawn building keeps one stand-in
per lot that passes, each valued in curate with its own lot's share.

Writes: `spine` (appended inferred footprints with `source = '{entity_type}.{source_id}'`),
`metadata['inferred_from_{recipe_id}']`.

---

#### `resolve_overlaps` (links/overlaps.py)
`clean_polygons()` then `resolve_overlapping_polygons()`, which drops the smaller
polygon of each pair overlapping by at least half of the smaller one, including a
structure nested in a larger building. Runs after `link_to_reference` has written the
parcel link sidecar, so the sidecar still lists the dropped ids;
`split_curated_values` skips them. Writes: `spine`.

---

#### `classify_footprint_priority` (attributes/priority.py)
Assign `priority_on_parcel` (primary / secondary / unknown) per parcel.

**Seed**: all parcel-linked footprints → `'primary'`; unlinked → `'unknown'`.

**Multi-footprint parcels** (Lochhead Table 4):
- If parcel has dwelling-linked footprints → those are `'primary'`, others `'secondary'`
- Else if parcel has building-linked footprints (NSI) → those are `'primary'`, others `'secondary'`
- Else → all `'secondary'`
- Unlinked footprints with dwelling evidence → promoted to `'primary'`

Writes: `spine['priority_on_parcel']` (Categorical).

---

### C. ATTRIBUTE EVIDENCE (no value selection)

#### `add_source_evidence` (attributes/reconcile.py)
Add each linked source's source-suffixed evidence columns to the spine,
changing no existing column (renamed from `reconcile_attributes` on 2026-11-27; see
"Renamed steps" in `io/curator/README.md`).
Attribution only — between-source value selection moved to the curate stage
(`pick_first_value` in `openplaces.io.curator.reconcilers`).

**Recipe params**:
- `sources` — list of `{recipe_id or entity_type, columns}` dicts

Dispatches to `_attribute_polygon_reference` (MultiIndex crosswalk) or
`_attribute_point_reference` (flat crosswalk).

**Declared columns always appear.** A point reference writes every column
the source entry declares, null where the reference carried nothing for a
row or lacks the column entirely; a reference with zero rows for the admin
unit (no crosswalk at all) still gets its columns and a 0 match count, via
`_attribute_absent_point_reference`. This follows the enricher's contract:
a missing declared column reads as a recipe error, not as a coverage gap,
so one county's spine cannot ship a narrower schema than its neighbors'.
An absent *polygon* reference warns instead, since its evidence is derived
from the reference geometry and cannot be named without loading it.

**Its column declaration reads the recipe.** The names depend on the
source entries, on whether the recipe (or the geospine whose links it
restores) links each reference as points or as an overlay, and on the
spine's entity type. Its declaration callables read the last two off
the recipe that `flow.lineage` passes (`io.steps.RECIPE_ARGUMENT`). An
`entity_type` source is resolved per unit, so its names carry `*` for
the source id. The step decides the two relational counts of each
overlay (`n_parcels_per_building`, `n_buildings_per_parcel`), which it
rebuilds on every row, and only writes the suffixed evidence.

---

##### `_attribute_polygon_reference` (attributes/polygon.py)

Key computed columns (suffix = e.g. `_parcel`; the counts take the
spine's entity name, `building` on the building spine):

| Column | Formula |
|--------|---------|
| `overlap_fraction{suffix}` | identified_area / footprint_area |
| `n_parcels_per_building` | count of parcels under the building (total) |
| `n_buildings_per_parcel` | count of buildings on the parcel (total, incl. self) |
| `address{suffix}` | from the largest-intersection row |
| `land_value_market{suffix}` | from the largest-intersection row, but **only for primary footprints** (`priority_on_parcel == 'primary'` if available, else `n_other == 0`) |
| `improvement_value_market{suffix}` | parcel value × area_fraction (sum) |
| `n_dwelling_units{suffix}` | parcel units × area_fraction (sum) |
| `year_built{suffix}` | mean across intersections |

The value rows above (`address`, `land_value_market`, `improvement_value_market`,
`n_dwellings`, `year_built`) are computed by the **shared apportionment**
`apportion_reference_values` in `apportion.py` (`area_fraction` =
intersection_m2 / sum per parcel, or volume-weighted when
`use_volume_weight=True` and an `n_stories*` column exists). The curate stage
(`split_curated_values` in `io/curator/evidence.py`) calls the same
function on the persisted link sidecar with *curated* reference values, so the
two stages cannot drift. The building spine recipe requests no parcel value
columns at harmonize (they would be empty before the roll merge); the building
curate attributes them instead. The apportionment, the dominant-parcel tie
rule, `infer_spine_additions` and the parcel-piece rule read the market basis
only (the `_market` columns, ruling M40b). The apportionment splits each
value column from the reference column of the same name, so the values as
taxed (`improvement_value_assessed`, `land_value_assessed`,
`total_value_assessed`) are split as their market siblings are, into
`_assessed` columns of their own: a parcel whose roll states only values as
taxed gives its buildings assessed shares and no market value, and an
assessed value never stands in for a market one.

**Lochhead Table 4 (dwelling suppression)**: when a parcel has ≥1 dwelling-linked
footprint, zero out `area_fraction` for footprints **without** dwelling evidence so they
receive no `improvement_value_market`/`n_dwelling_units`. Also suppresses `land_value_market` for those
IDs. A footprint whose `priority_on_parcel` is `primary` is exempt: the priority step's
`dwelling_override_ratio` keeps a large building primary beside a small dwelling-point
footprint so that the value splits between them by area. (Implemented in
`apportion_reference_values`.)

The curate step adds two rules on top (both recipe options of
`split_curated_values`): `readmit_trimmed_links` lets a trimmed overlap rejoin a
parcel's split when it is larger than all of the parcel's linked overlaps together (a
building on several lots), and `floor_area_columns`/`stories_column` scale the shares
down where the mapped footprints cover under a fifth of the ground area the roll
states (`ref_built_area`); the rest stays on the parcel, unallocated to any
footprint.

**Inferred footprints**: attributed separately from `metadata['inferred_from_{rid}']`
with direct column assignment (no area weighting).

---

##### `_attribute_point_reference` (attributes/point.py)

Key columns (suffix = e.g. `_building_nsi`):
`n_{entity_type}s_{source_id}` (e.g. `n_buildings_nsi`; for dwelling/overture the
units column is `n_dwellings_overture`), `damage_subcategory`, `damage_subcategory_all`,
`group`, `group_all`, `structure_value`, `year_built`, `n_dwelling_units`,
`building_id` (when `collect_ids: true`).

Polygon-point bridge: when both polygon and point refs exist, infer `group{poly}`
(e.g. `occupancy_group_tax`) from parcel's `damage_category_combined` using a majority-vote
lookup per purpose group.

---

### D. (moved to curation)

Gap-filling, derived metrics, and occupancy inference no longer run in harmonize.
They are curate steps now (`openplaces.io.curator`): `derive_metrics` (m2,
`*_per_area`), `infer_group_combined` (→ `group_parcel_building_nsi_inferred`),
`impute_n_dwelling_units`, `infer_occupancy_type`. `_OCC_UNITS`/`reverse_occ_units`
remain in `attributes/_shared.py` (still used by `links/points.py` `_aggregate_multipoint`); the
curate `impute_n_dwelling_units` imports `_OCC_UNITS` from there.

---

## CHEER Recipe Walkthrough

Harmonize spine (`US_footprint-spine-2026.yaml`) — evidence only:
```
A. resolve_spine             OBM → Microsoft → state-specific → FEMA (IoU dedup, min 10 m²)
B. link_to_reference         parcel, spatial_overlay (min_fraction=1/6, min_area=10 m²)
   infer_spine_additions     parcel-only → footprint geometry (n_per_group≥0.2, q5 value)
   resolve_overlaps          clean geometry overlaps
   link_to_reference         NSI, spatial_point, 3-pass (10 m / 100 m parcel-constrained)
   link_to_reference         Overture dwellings, spatial_point, aggregate_multipoint=True
   classify_footprint_priority  primary/secondary/unknown via dwelling > building evidence
C. add_source_evidence       attribution only → *_parcel / *_building_nsi / *_overture cols
```

Curate (`US_footprint-cheer-2026.yaml`):
```
pick_first_value         priority pick (n_dwelling_units, year_built, improvement_value_market)
derive_metrics           m2, *_per_area
infer_group_combined     occupancy_group_tax + occupancy_group_building_nsi → *_inferred
impute_n_dwelling_units  fill nulls from occupancy via _OCC_UNITS
infer_occupancy_type     occupancy_type cascade (NSI → occupancy_group_tax → geometry → units → role)
merge_enrichments        roof_shape, n_stories (BRAILS evidence)
override_occupancy_by_keywords  parcel keyword ruleset overrides NSI (reviewed only)
refine_occupancy_height  occupancy_type_cheer HAZUS bands
order_columns            final output schema/order
```

---

## State Mutation Summary

| Step | Writes |
|------|--------|
| resolve_spine | `spine` |
| link_to_reference (overlay) | `references`, `crosswalks` (MultiIndex), `overlays`, `reference_types`, `source_geometry_types` |
| link_to_reference (point) | `references`, `crosswalks` (flat), `reference_types`, `source_geometry_types` |
| infer_spine_additions | `spine` (appended), `metadata['inferred_from_{rid}']` |
| resolve_overlaps | `spine` |
| classify_footprint_priority | `spine['priority_on_parcel']` |
| add_source_evidence | `spine[*_suffixed evidence columns]` |

---

## Key Design Patterns

1. **IoU deduplication** — footprints from lower-priority sources added only if no IoU overlap with the current spine.
2. **MultiIndex crosswalk** — supports 1:N spine-to-reference relationships for value distribution.
3. **Dwelling > building evidence hierarchy** (Lochhead Table 4) — dwelling points suppress parcel values for non-dwelling-linked siblings.
4. **Area-weighted distribution** — `improvement_value_market` and `n_dwelling_units` split proportionally; `land_value_market` and `address` assigned to the primary footprint only.
5. **Priority-based column selection** — `.bfill(axis=1)` on suffixed columns selects first non-null across sources (now the curate `pick_first_value` step).
6. **Inferred footprints** — parcel-only coverage creates synthetic spine entries, attributed directly (no area weighting) in `add_source_evidence`.

---

## Stage overview, property ids and link tables

<!-- Moved verbatim from AGENTS.md on 2026-09-28. Parts overlap
the sections above; deduplicate when next editing either. -->

**Stage 2 — Harmonize** (`io/harmonizer/`):

`Harmonizer` runs a composable step pipeline, executing steps declared in the recipe's
`pipeline` list. Each step is a function registered via `@_register('step_name')` in one
of the sub-modules. Registrations carry a `phase` tag (`'geometry'` for steps that
mutate spine rows/geometry or run spatial joins; `'attributes'`, the default, for
steps that only read or annotate) — the tag drives the link-sidecar fingerprint and
defines the geometry/attribute recipe split below.

**The geospine split.** Each expensive spine is two recipes. A *geospine* recipe
(`US_footprint-geospine-2026`, `US_parcel-geospine-2026`) runs the geometry phase —
spine resolution, spatial overlays and point joins, group detections, morphology —
and persists its spine plus one n:m link sidecar per `link_to_reference` join
(`save_link` is default-on; a step opts *out* with `save_link: false`).
An overlay or point join whose reference was saved for the unit
without rows still gets its sidecar, with no rows (the building
geospine's cut overlay too), so an empty file means no links were
found. A reference never saved for the unit gets none, and the curate
readers refuse the missing file. A reference declaring `coverage:
complete` (FEMA, NSI) raises in either case
(`recipe.raise_if_coverage_complete`), and the error says which: a
table saved without rows asks for the unit's ingest to be rerun with
`--reprocess` (an ingest skips a unit whose file exists), a missing
file for the unit to be ingested. The
*attribute* recipe keeps the established id (`US_footprint-spine-2026`,
`US_parcel-spine-2026`), declares the geospine as its `entity_recipe`, starts with
`load_geospine`, and writes an attribute-only table (`save_to: geometry: false`);
its geometry lives with the geospine and is resolved by `get_entities` through the
`entity_recipe` chain — by declaration, never by probing for a `_geo` sidecar, so a
stale pre-split sidecar is ignored. Enricher and curator load their entity spine
through `get_entities` for the same reason. Rerunning an attribute recipe involves
no spatial computation (`--reprocess attributes` in the driver). Each sidecar's
footer fingerprint (format 2) covers the step config, the configs of every *prior
geometry-phase* pipeline step, and size/mtime of the ingest inputs, plus a
per-source content sha256 stamped at write time: an input whose mtime moved but
whose bytes did not (a sync-tool touch; Dropbox re-hydration bumped every cache
mtime on 2026-08-24) revalidates through the hash instead of forcing a geometry
rerun (`_fingerprints_match`). Anything else fails closed — a stale sidecar raises with instructions
to rerun the geospine, never silently recomputing geometry. Curate readers resolve
the sidecar's owner through `geo/link.get_link_owner_recipe_id` (the geospine when
split, the recipe itself when not). Geospine recipes declare
`save_to: retention: keep`: their outputs and link tables are the normalized
geometry store, exempt even from aggressive cleanup (an explicit retention wins
over the aggressive core-bucket demotion). Bucket policy: `core` holds the
normalized store and intermediate evidence; terminal curate outputs ship
self-contained (attributes + geometry) in `share`.

**The building spine** (`US_building-geospine-2026`, `US_building-spine-2026`,
slices b1 and b2 of `plans/core-schema-and-stage-contracts-review.md`,
2026-09-29). The building is the structure entity; the footprint is one
geometry source for it and today the only one. The building geospine is
`resolve_spine` over the footprint geospine alone (`- auto_discover: false`,
`geometry_source` kept from the row rather than stamped), `adopt_source_entity_id`
(the footprint's id kept in `footprint_id`, the index renamed `building_id`,
equal values while one outline is one building) and the geometry attributes.
Since slice b3 step 1 the building geospine also restores the footprint
geospine's parcel overlay under building ids (`load_links`) and runs the NSI
and dwelling point joins itself. Since b3 step 2 it cuts an outline over
several lots into one building per parcel piece where the evidence shows a
structure of its own on the other pieces (`split_outlines_at_parcel_lines`,
`links/parcel_pieces.py`, whose docstring states the rule): a point inside
the piece, a lot improvement value of at least the recipe's floor (or no
value and a structure flag), and a piece that is not round; a refused piece
folds into the dominant one. The lot values come from running the parcel
geospine's own `link_by_id` passes on the overlay's lots, because that
recipe runs later. Pieces take centroid codes as ids, keep the outline in
`footprint_id`, and say `parcel_piece` in `building_geometry`; the overlay
is re-keyed at the (outline, parcel) pair and written beside the building
geospine, which owns it from then on. The building spine loads the
building geospine with that overlay and its point links (`load_geospine`),
writes the footprint-to-building link table (`link_entities_by_id`
against the footprint geospine, method `footprint_outline`, one row per
building and so several per cut outline), and runs the
parcel priority, evidence, address, postal and permit steps that ran on the
footprint spine until b2; the relational counts take the building's name
(`n_parcels_per_building`). Its consumers read it directly: the parcel
geospine's morphology and geographic-id inheritance, the parcel spine's
dwelling address, street view, the building curate and the validation
references. The footprint spine is its geospine alone (`load_geospine`), and
the footprint curate CHEER ships carries the building curate onto the
outlines (`aggregate_from_entities`), renaming the counts back. Order per
unit: footprint geospine, building geospine, building spine, parcel geospine;
the footprint spine needs only the footprint geospine and is not ordered
against the building chain. Later b3 slices (condo-tower merges, NSI
points with no outline as rows) are where a building stops being one
footprint in other ways; the plain re-keying of `load_geospine` and
`load_links` refuses rows that share a source id, so those slices have to
decide the fan-out explicitly, as the split does at the pair.
A merge is not caught that way: a building made of several outlines names
one `footprint_id`, so the others' links would stay unattributed, and b3
needs the footprint-to-building link table as its key. Both steps also
refuse a spine built from another version of its source (the building
geospine's distinct `footprint_id`s must be the footprint geospine's ids,
the cut overlay's fingerprint records the hash of the overlay it cut, and
the projection refuses building rows naming a footprint it lacks), and the
building spine's checkpoint is stamped with the footprint geospine's
output (the recipe its `link_entities_by_id` reads) as well as its own
geospine's.

**A checkpoint restores only while what it skips still stands.** Any
attribute checkpoint's footer also stamps the package's Python source
and every side file the steps before it wrote (the footprint-to-building
link table, here), and a restore
is refused when the code changed or one of those files is missing or
changed. Snakemake deletes a forced job's declared outputs before the
job runs, so a restore that skipped the step writing one of them left
it missing (`harmonizer.written`).

<!-- The next two paragraphs moved verbatim from AGENTS.md on
2026-10-17; AGENTS.md keeps the build-order trap. -->

**Build order, and why it is fixed.** A source that holds parcels and
properties together is separated at ingest (an `additional_layers` entry
writes its own property table), so by harmonize every property table exists
independently of any parcel spine. Per admin unit the order is: every
ingest; `US_property-spine-2026`; the footprint geospine; the building
geospine (one building per outline, or per parcel piece where it cuts an
outline), which restores the footprint geospine's parcel overlay under
building ids (`load_links`), cuts and re-keys it, and links the NSI and
dwelling points to the buildings itself; the building spine,
which runs the evidence, address and permit steps against those links;
the footprint spine (its geospine alone); the parcel geospine, which reads
the building spine for its morphology and geographic ids, the
ingest-level property tables for parcel-level values and the property
spine for a count; the parcel spine; enrichment; parcel curation;
building curation (`US_building-openplaces-2026`, the occupancy vote and
the imputations); the footprint curate CHEER ships
(`US_footprint-cheer-2026`), which carries the building curate onto the
outlines. That is one order the
DAG allows: `RecipeDAG` derives the edges the recipes declare, so the
property spine and the footprint chain are not ordered against each other,
and footprint enrichments wait for the footprint spine only. Tests pin the
property-to-parcel edge
(`test_property_parcel_link_is_written_after_both_of_its_sides`) and the
building chain
(`test_the_building_spine_sits_between_the_footprint_geospine_and_spine`),
on one North Carolina county, through the jobs' input paths; a script
that calls stages by hand has to follow it.

**A spine source that covers the unit and has no ingest file raises**
(`source_outputs.require_source_ingested`, `SourceNotIngestedError`).
An ingest that ran for a unit always leaves a file, rows or an empty
table, so a missing one is an unfinished build: a parcel geospine built
before one of its county's rolls was ingested used to lack that roll's
values without a word. `resolve_spine`, `union_spine_sources` and the
auto-discovered `link_by_id` passes check a source when its read
returns nothing or finds no file. A source covers the unit when its
admin scope contains it and its `recipe_id`-form crosswalk sidecar, if
any, lists it (`ingester.scope.crosswalk_lists_unit`, the test
`RecipeDAG` schedules ingests by). A bundled layer is checked like a
primary table: a parcel output written before the lots and properties
split has no `property` layer, and a property spine built without it
read as a unit without properties. A unit whose lots each carry one
record has the layer as a table without rows (`nothing_stacked`). A
saved table without rows passes when its footer records why it is
empty (`readers.empty_reason`, see the ingester README), as do held and run-excluded recipes and a
`link_by_id` naming its `recipe_id` explicitly. **An ingest table with
no rows and no recorded reason raises `UnexplainedEmptySourceError`**
(recipe, unit, file, "rerun this unit's ingest"): an older or
interrupted ingest wrote it, and it is not an observed none. A `marker`
reason (a partitioned recipe's base file, whose rows are in `_all` or
the per-partition files) is never read as data and counts as missing.
A coarser unit read across several files is checked only when none of
them yields a row. **`link_transactions` raises
`SourceNotIngestedError` for a parcel or property spine that covers the
unit and was not built** (`source_outputs.require_spine_built`); it
used to write an empty link table, and every sale read as unmatched.

**A spine without rows leaves a marker that says why.** The marker is
a parquet file at the output's path with no column and no row; its
footer holds the reason (`readers.empty_reason`), a short detail and
the run record (`ingester.empty_outputs.write_empty_marker`). The spine
steps note every source they read (`source_outputs.note_source_read`),
and `source_outputs.choose_empty_reason` picks the reason: one a step
set (`not_published` where no source covers the unit or no admin unit
lies at the level within the parent; `not_covered` where admin units
are listed and no source holds a polygon for them), else the reason
the sources' own files give (`aggregate.inherit_empty_reason`), with
`not_covered` for a source that held rows, none inside the unit. A
source without rows that records no reason, a missing one, or a run
whose steps noted nothing raises `UnexplainedEmptySpineError` instead
of writing a marker. A spine that had rows until a later step removed
them all is saved as a table without rows, with the run record naming
the step; no reason describes it yet. A spine restored from a
checkpoint has no record of its reads and is saved the same way.
**A source saved coarser than the unit has to name the unit in its
rows**, or the read raises (`readers.UnnarrowableSourceError`). A
county read of a statewide file keeps the rows whose `admin3_id` is the
county, or, reading geometry, the rows inside its boundary, or the
whole file where the county is its state's only one (`US-DC-DC`).
Returning the whole state instead gave every Indiana county's
transaction spine the state's parcel-sale rows (Ohio County: 1,017,881
rows for 847 sales). `union_spine_sources`, `link_by_id`,
`record_link_method`, `link_address_ranges` and `append_last_sales`
read with `unnarrowable='whole'` and narrow by an `admin3_name` column
(`restrict_to_admin_by_name`), which raises when there is none.
**Discovery lists only sources that cover the unit**: `_expand_auto_discover`
skips a recipe whose crosswalk sidecar leaves the unit out, since the
DAG never schedules its ingest there.

The parcel geospine copies one explicit list of parcel-level columns
(values, `tax_year`, use labels and codes, `building_style`,
`n_dwellings`, address, city, postal code) from every table whose rows
are properties: the standalone rolls of its
`link_by_id(auto_discover: true, entity_type: property, mode: aggregate)`
pass, and the property layers bundled in a parcel recipe (MassGIS's
`L3_ASSESS`, the stacked-units layer every parcel ingest recipe gets),
which the three `entity_type: parcel` passes reach and limit through
`layer_columns: {property: [...]}`. A parcel table's own rows keep the
registry default, since some counties state building attributes only
there (Maryland, Pennsylvania and Florida parcel layers). What a
property states about itself (year built, stories, rooms, bedrooms,
floor area) reaches curated parcels through `aggregate_from_entities`
(curate, `aggregation.py`), with the rule the parcel curate declares
per column. That step fills only empty cells, so a geospine built
before 2026-11-15 still decides those cells on multi-property lots
with the registry's mean until its next geometry rerun.

**A lot keeps the values of the parcel layer that draws it**
(maintainer, 2026-11-18; `links/own_layer.py`). Where two parcel layers
cover a unit (a county's own layer under a statewide one), the
`entity_type: parcel` pass on the standardized key writes every column
a layer states onto the lots that layer draws (its label in
`geometry_source`), and another parcel layer only fills their empty
cells, whatever its coverage. The two lossier passes after it only
fill. The value columns go together (maintainer, 2026-11-19): the
passes name them in `value_group` (land, improvement and total value,
with `tax_year` following them), and on a lot a parcel layer draws
the group comes from one layer. The layer that overwrites there takes
the whole group where it states any of the values, leaving empty what
it does not state; a layer that only fills takes the whole group where
the lot states none of the values, none of it where another source
states one, and fills the gaps where the lot holds only its own values
(a lossier pass never empties what a precise one wrote). Other columns
fill cell by cell. One lot therefore never takes
improvement from one layer and land or total from the other. A roll
and a bundled property layer keep the coverage rule: they
describe properties, and a roll covering half the lots replaces a
statewide layer's values (US-TX-HAR). A county whose own layer is older
declares `values_outdated: true` in its parcel ingest recipe; on its
lots another parcel layer's stated values then replace its own. In every
write an empty or whitespace-only string counts as missing.

**A property's values do not stay on the lot.** The passes write a
roll's or a property layer's land, improvement and total value and
dwelling count onto the lots in memory, where the shared-land groups,
the common-area contiguity links and the building geospine's cut
(which replays the passes) read them. The geospine's last step,
`withhold_property_values` (`links/property_values.py`), returns every
cell whose last write came from rows that are properties to what it
held before the first such write: the parcel layer's own statement,
or missing. `link_by_id` notes those writes as it makes them
(`note_write`). A later parcel table's write is replayed on what such
a cell returns to (`replay_on_held`), so a layer that may only fill
there still decides it once the copy leaves. A parcel layer's own value stays, and so does a value
`not_on_roll` emptied. The parcel curate's `divide_account_values`
then gives each lot its share of every account from the property
spine and the link table, the only step that does
(plans/account-values-one-deciding-step.md, V4). The dwelling count
before the step stays as `n_dwellings_preliminary`, which
`estimate_property_counts` reads and the parcel curate drops. Use
labels and codes, `building_style`, `tax_year` and the address parts
are still copied (a separate package). A geospine written before the
step still holds the copies; the parcel curate replaces them on every
lot an account links to, so it curates the same values.

The step sub-modules:
- `spine.py` — build/merge the primary entity GeoDataFrame (`resolve_spine`),
  and assign each row's containing polygon id from a space-partitioning
  reference layer such as an admin level or a Census statistical geography
  (`link_geographic_ids`; unlike `link_to_reference` below, every configured
  reference is assumed to tile space without overlaps, so the relationship
  is always exactly one containing polygon, not a many-to-many crosswalk).
  An `inherit_from` option rolls up an already-linked recipe's own output
  (e.g. a parcel spine inheriting from its footprint spine, which runs
  first) wherever every row in the group agrees, so the direct spatial join
  only runs on the residual.
  **A link marked `optional: true` runs only where the person running the
  build switched it on** in their own config (`python -m openplaces.config
  --optional-geographies <output_column>`; ruling M41, 2026-12-03). Off,
  the link is skipped before anything is read, its column is absent, and
  the recipe dependencies (so the DAG) leave out its reference layer
  (`recipe.is_switched_on`, one test for both). No recipe key switches a
  link on, and a link key outside `GEOGRAPHIC_LINK_KEYS` raises. The
  parcel geospine's land-value region link (`land_value_region_id`, from
  the `land-regions` dataset recipe: a `recipe_id` may name any
  non-overlapping polygon recipe, tile or dataset) is the one optional
  link; every bundle withholds its column (`io/delivery/README.md`).
  A lower-ranked outline enters only where it overlaps accepted outlines by
  at most a tenth of its own area (`overlap_share_max`, which catches the
  slivers IoU misses beside a large building, without a keep-out distance
  that also removed separate buildings nearby). An outline clear of every
  accepted one enters as it is: where a higher-ranked layer draws nothing
  nearby, the block lies in a gap of its coverage (a missing tile, cloud)
  as often as it is empty, and the lower-ranked outline is the only
  observation (plans/source-coverage-and-absence-rules.md).
  Measured 2026-10-18 on US-NC-NHA: 1,172 of
  the 1,246 separate outlines the old keep-out distance removed came back;
  plans/footprint-keep-out-zone.md.
  **A building crossing a unit line is reconciled across both units**
  (`resolve_spine(neighbor_reads: true)`, set by the footprint geospine;
  maintainer, 2026-10-18). The unit also reads the outlines its touching
  units' footprint ingests carry into it (`neighbors.py`: neighbors from
  the admin polygons, inputs from the recipes, one answer for the run, the
  link-sidecar fingerprint and the DAG), so the merge chooses one envelope
  per building on both sides of the line, and the unit keeps its piece:
  the envelope less the neighbors' polygons. Under 10 m2 or 5% nothing is
  cut, the building staying whole on the side holding most of it. A piece
  takes its centroid's code as its id (`geo.ids.distinct_centroid_codes`;
  a piece sharing its centroid with another takes a bounding-box corner's
  code) and `envelope_id` names the envelope, which both units compute
  alike. Two envelopes that leave the same piece (they differ only
  beyond the line, or by float noise: intersection over union 0.999)
  keep it once, from the larger envelope.
  Each unit's parcels then value their own piece in curate, as any
  outline. Measured 2026-10-18 on boston-inner-core: outline pairs drawn
  in two towns 48 to 0, outlines crossing into a neighbor 178 to 0, 232
  pieces (CAM, SOM, BEL, ARL, in memory). **Reads stop at the state
  line** (maintainer, 2026-11-03), so that building one state never
  downloads another's footprints: across it, the outline is still cut at
  the line, and each side keeps its piece of the envelope its own sources
  draw. `OPENPLACES_NEIGHBOR_READS=0` turns the reads off for a debug
  run, in the DAG and the jobs alike.
- `links/` — join to reference datasets, one module per concern since
  2026-09-29 (until then one 4,259-line `links.py`): `spatial.py`
  (`link_to_reference`, the overlay crosswalk), `points.py` (the point
  join), `sidecars.py` (fingerprints and sidecar files), `by_id.py`
  (`link_by_id`), `discovery.py` (auto-discovered sources and remap
  sidecars), `combine.py` (prioritized writes onto the spine),
  `own_layer.py` (a lot keeps its drawing layer's values),
  `roll_values.py` (an assessment roll's values, tax year and label kept
  together; prior-year fill; a coarser source's values emptied where a
  covering roll omits the account), `property_values.py` (a property's
  values taken back off the lots, `withhold_property_values`),
  `parcel_pieces.py`
  (`split_outlines_at_parcel_lines`), `address_ranges.py`, `additions.py` (`infer_spine_additions`),
  `condo_clusters.py`, `overlaps.py` (`resolve_overlaps`) and `_shared.py`
  (constants). The package file re-exports every name, private ones
  included, and is a plain package: a test patches the submodule a step
  lives in, or every submodule binding the name through
  `tests/links_patching.patch_links` (the forwarding class that stood in
  for that between 2026-09-29 and 2026-09-30 is gone). The step loader
  imports the package explicitly, because the shared loader skips
  sub-packages.
- `load.py` — restore a geospine recipe's spine, crosswalks, overlays, and
  prepared references from its persisted output and link sidecars
  (`load_geospine`); which links to restore is read from the geospine
  recipe's own pipeline, so the two YAMLs cannot drift. It reads that
  pipeline with the unit's patches applied, as the geospine ran it, and
  so do the DAG's declared sidecars (`RecipeDAG.extra_outputs`) and the
  harmonizer's owed-sidecar check: a link step a county's patch removed
  owes no sidecar. Harmonize outputs record their applied patches in the
  footer (`openplaces:recipe_patches`), as curate outputs do. A spine built
  from another entity's geospine has no links of its own:
  `links_recipe_id` names the geospine whose sidecars apply, and they
  are restored keyed by that entity's id and re-keyed to this spine
  through `links_key` (a rename while the relation is one to one,
  refused where rows share a source id). `load_links` does the same
  inside a geospine, for the link steps after it (the building
  geospine reads the footprint geospine's parcel overlay through
  `footprint_id`). A geospine whose `split_outlines_at_parcel_lines`
  cut its outlines owns the cut overlay, and `load_geospine` restores it
  at the split's position like any of its own links.
  `adopt_entity_attributes`, deprecated since b3 step 7 and named by no
  recipe, copies every column of another spine's output onto this one
  through a one-to-one key.
- `attributes/` — attribute source columns to the spine as suffixed evidence
  columns (`add_source_evidence`, in `reconcile.py` with the polygon and
  point attribution in `polygon.py` and `point.py`), assign each
  footprint's parcel priority (`classify_footprint_priority`,
  `priority.py`), build the combined land-use label the parcel classifier
  votes on (`derive_use_classes`, `use_classes.py`), summarize footprint
  morphology (`morphology.py`), detect shared-land and condo clusters
  (`shared_land.py`, `condo_clusters.py`), estimate property counts and
  attribute dwelling addresses; one package since 2026-09-29 (until then
  a 2,615-line module), every name re-exported by the package file, the
  step loader importing it explicitly. `add_source_evidence`'s `columns` list is
  ordered, and each entry is either a column or a list of alternatives
  **coalesced per row** — the default is
  `[[tax_class_description, tax_class_group], tax_class_code]` then the
  same for the subclass (the nested list is the part's text, the source's
  words before a crosswalk's translation; ruling M38, 2026-11-30), so a
  source whose raw code has no
  crosswalk still contributes that code as grouping and voting evidence,
  while a source whose crosswalk did fire contributes only the vocabulary
  and adds no new label values (so cohort statistics keyed on
  `tax_class_label` are not fragmented). This matters more than it
  looks: 20 recipes map a `use_*_code` but only 5 ship a crosswalk for it.
  The parcel spine appends `building_style` last so a county whose
  land-use text carries no occupancy signal can contribute one from its
  structure description.
  Value selection, gap-filling, and occupancy inference now run in the
  curation stage, not here; the harmonized spine (`US_footprint-spine-2026`)
  is an evidence-only table.
- `addresses.py` — reconcile a canonical street address from any number of
  source inputs (`reconcile_addresses`); coalesce ZIP-code evidence from
  multiple columns by priority (`reconcile_postal_code` — e.g. an
  address-parsed ZIP, then the spatially-derived `zcta5_id`, so a state with
  no address-parsed coverage at all still gets a ZIP-like value); and derive
  the USPS-preferred city for a ZIP code (`impute_postal_city`).
  - These are a deliberate exception to the "gap-filling belongs in curate" rule: the
    dividing line is whether there is dispute about how to derive its output. A ZIP code
    has exactly one USPS-preferred city — nothing parameter-sensitive to defer — so it's
    resolved once, in harmonize, where it's available early for downstream linking.
- `diagnostics.py` — conflict-inspection reports (agreement rates, a
  crosstab of disagreeing value-pairs, a bounded sample of conflicting rows)
  written to the cache when `save_statistics` is set, mirroring
  `io.curator.diagnostics`'s established convention. Never raises, never
  changes the harmonized spine.
- `filter.py` — subset rows (`filter_entities`)
- `discover.py` — admin spine geometry: `discover_sources` ranks every
  ingest recipe covering a unit (restricted ones such as GADM left out
  unless `include_restricted: true`), `merge_global` takes each unit's
  polygon from the first that has one, so a names-only national recipe
  (INSEE, Soumu) falls through to geoBoundaries, and
  `carve_lumped_territories` (level 1) gives a territory from a finer
  source the area its sovereign's polygon lumped in. The sources come
  from `recipe.find_admin_source_recipes`, which the dependency scan
  also reads, so each source's ingest is scheduled before the unit's
  harmonize; a unit whose candidates could not be read and which got
  no polygon raises `AdminSourcesNotIngestedError` instead of saving
  an empty table. Not
  `resolve_overlaps`, which is the footprint step in `links/overlaps.py`;
  the step registry refuses a second function under a taken name
- `admin_names.py` — `assign_admin_id_from_name`: the admin unit a record
  only *names*, as an id, matched exactly and uniquely against the units of
  its county or not at all. It exists because an address key is scoped by
  `admin4_id`: a source with an empty scope matches no parcel by address,
  silently (0 of Vilas County WI's keyed returns, 0.759 with the scope
  ignored). The source's spelling is a recipe-side regex; a no-op where the
  level does not exist (New England).
- `link_methods.py` — `record_link_method`: after a `link_by_id` pass,
  writes `parcel_link_method`, the name of the first rule that reached the
  row. A fixed label, written once, never a score and never revised; every
  tier compares exact keys and none falls through to a fuzzy comparison.
  The transaction spine no longer uses it (its `link_transactions` writes
  the labels into the link table and the same summary column); kept for a
  recipe that still joins by `link_by_id` passes.
- `parcel_link_keys.py` — `derive_parcel_link_key`: the one column
  (`parcel_link_key`) the transaction link's parcel pass uses. A
  deed for a condo unit states the unit's number, which after the
  ingest-time split is on a property row, not a parcel row; the step looks
  it up in the split's own (unit, lot) pairs and joins on the lot
  (`lot_id_local`), never rewriting the stated number. A unit seen on
  several lots keeps its own number: picking one would assert which parcel
  the sale conveyed, which the record does not say.
  Without the step a re-ingested county loses its condo sales silently
  (Vilas County WI: 1.1% of returns).
- `transactions.py` — the steps that make the transaction spine's rows the
  entity (one recorded sale), mint their ids and write what each sale
  conveyed as link tables, at the end of `US_transaction-spine-2026`, in
  this order: `derive_sale_period`, `dedup_transactions` (exact repeats of
  one document from overlapping source windows; 15.4% of Lake County FL's
  rows, all deeds, measured 2026-09-29; `normalize_columns` compares named
  key columns without punctuation, because Florida's DOR respelled every
  parcel number between two adjacent files in 23 counties, and the two
  copies of each deed then folded as a deed whose parcels disagree and lost
  their parcel number), `derive_document_id`,
  `count_parcels_per_document`, `aggregate_multi_parcel_sales` (one row per
  deed, keeping only what every member states alike: price, dates,
  document, kind; a parcel number, address or key the members state for
  their own parcel is left missing, and the member rows are kept in
  `state.metadata['deed_members']`), `assign_transaction_ids` (the document
  scoped by the admin unit, `US-FL-LA_<document>`, a content fingerprint
  where no document is named, a suffix only where two rows are still named
  alike; the members take their deed's id) and **`link_transactions`**, which
  writes the transaction-to-parcel and transaction-to-property link tables
  beside the spine's output (`transaction` is the finest entity in
  `ENTITY_LINK_ORDER`). Its passes are exact key matches, tried in order and
  each only for rows no earlier pass reached: the parcel key
  (`parcel_id_local`; `stacked_units` where the record named a unit and
  reached the lot; `assessor_last_sale` for a roll's last-sale row, whose
  key is the parcel's own), the town- and county-scoped address keys
  (`address_id_local_city`, `address_id_local`), the address range
  (`address_range`, `links.address_ranges.match_address_ranges`). A deed of
  several parcels gets one link row per parcel with each parcel's area
  `share` of the deed (`apportion_shares`); the property link is the
  record's own number against the property spine's. `parcel_link_method` on
  the spine summarizes the parcel table (`+`-joined where several rules
  linked one sale). Last, **`check_parcel_links_by_address_points`** adds
  `address_points_check` to each parcel link row: whether the sale's
  address key is that of an address point inside the parcel's own polygon
  (`agree`, `other_parcel`, `no_point_match`, `no_points`,
  `no_sale_address`), from the first listed dwelling recipe with points
  for the unit. A fact on the pair, never a score; it adds and removes no
  link, and a step that rewrites the table after it drops the column.
  Between the two, **`link_duplicate_sales`** writes the one
  transaction-to-transaction table
  (`<unit>_transaction-spine-2026_US_transaction-spine-2026.parquet`,
  columns `transaction_id`, `other_transaction_id`, `link_method`,
  `link_source` and nothing else): pairs of rows describing one sale,
  each with the fixed label of the exact rule that found it
  (`io/sale_records.duplicate_sale_pairs`: `deed_echo_document`,
  `deed_echo_period_price`, `roll_restated`, `double_closing`,
  `restates_document`, and `resale_within_window`, which is two sales,
  not a duplicate). `transaction_id` is the row in question,
  `other_transaction_id` the one a consumer keeps. "The same thing
  sold" is a shared linked property, else a shared parcel, never a lot
  reached through `stacked_units`, so two units of one lot are never
  paired. A price enters only by equality between two rows or against
  the unit's one nominal floor (`sale_records.nominal_price_floor`, the
  same the curate publishes): no index, ratio or assessed value
  (plans/design-limits L7, L29), and no name. It drops no row. The
  Wisconsin patch reads the RETR's `Previous Document Number` on
  "correct prior" returns only; the land-contract and transfer-on-death
  exemptions state it too, for an earlier, different transfer.
  Until 2026-10-01 five `link_by_id` passes stamped use
  group, values and area onto every sale row and the fold took them from
  the largest parcel; the curate's `aggregate_from_entities` gathers them
  through the links now (slice b4 of the review plan). The curate stage
  loads the spine's index and never re-mints; the curate steps of the same
  names remain as wrappers over the shared frame functions in
  `io/sale_records.py`.
- `last_sales.py` — `append_last_sales`: turn the last-sale fields an
  assessment roll carries into transaction rows
  (`sale_record_kind = assessor_last_sale`; rows already on the spine read
  `deed`), so a state with no recorder's feed still has prices. It is a
  reshape, not a match: the row keeps the roll row's own `parcel_id_local`.
  **A sale comes from one source** (maintainer's rule, 2026-11-11): a
  last sale is added only for a month the unit's deed feed does not
  cover. Coverage (`deed_coverage`) is the union of the closed spans of
  sale months each file of each feed lists, never where deeds are
  dense: a covered month with few deeds still drops the roll's sales,
  and a deed missing from the feed stays missing. Florida's patch makes
  each SDF roll year its own file (`coverage_partition_column:
  tax_year`), so a county missing from one year's file has a gap the
  roll fills; Massachusetts' clips coverage to the LA3's documented
  complete years (`coverage_limits`). A last sale stating only a year is
  covered only if all twelve months are. No deed is compared with the
  last sale: the choice reads two periods, no price, name or value.
  Three things are not what the name suggests. **"Has a last sale" is never
  "non-null"**: Florida's parcel layer fills every last-sale column on every
  row and 0 is the placeholder, in the year as well as the price, so a row
  needs a price and a real date or year. **A roll that records the month
  only arrives as first-of-month dates** (all 73,253 of Pitt County NC's);
  the step keeps year and month and writes no day, so a deed and its
  last-sale echo compare at month precision. **A roll ingested for several
  years repeats each last sale once per year** (Florida's DOR roll holds 24);
  the same ids, date and price are one row, while different last sales of
  one property across years are kept, which is history a single roll year
  lacks. **A sale the roll restated under a later book and page is one
  sale too** (`restated_last_sales`): rows of one account, sale year,
  month and price whose stated references each hold a range of roll
  years (`tax_year`) disjoint from the others' keep the latest
  reference only; overlapping ranges keep both. Orange County FL's DOR
  roll re-spelled about 260,000 last sales this way, mostly in roll
  year 2003, and each spelling became a sale that also read as a double
  closing. It changes the fingerprinted ids of the county's unnamed
  sales, since fingerprint tiers widen over the whole unit. Property tables are read before parcel tables, and a later source
  adds a sale only for a `parcel_id_local` no earlier one supplied. Only an
  allow-list of columns is read, so owner fields cannot enter. A last-sale
  field is the most recent sale only: these rows support cross-sectional
  work, not a repeat-sales index.

All steps share a `HarmonizeState` dataclass (spine, references, crosswalks, overlays,
metadata). Each step receives state and returns the updated state.

Public entrypoint: `harmonize(recipe, admin_ids, reprocess, verbose)`.

**A property's id is the account number its assessor issued**, prefixed with
the admin unit that scopes it: `US-TX-VIC_000123`
(`io/harmonizer/entity_ids.py`, step `assign_entity_ids` in
`US_property-spine-2026`). The number comes from the column a source's
recipe names in `entity_id`, else whichever of `property_id_assessor`,
`property_id_admin2`, `parcel_id_assessor` repeats on the fewest rows: the
*account*, never the lot (New Hanover County NC's account number repeats on
no row, its PIN on 19,519). Nothing raises: a source whose best column still
repeats on most rows issues no account number and is named by content, with
a warning. A source holding several `tax_year` values keeps only its latest
roll before ids are minted, where it is a panel: at least half of the keys
of the year just before the latest recur in the latest
(`select_latest_vintage`; adjacent years only, because a county that
reformatted its numbers mid-panel repeats none of its older keys).
Florida's DOR roll is 24 yearly rolls per county, kept at ingest as a
panel (Lake County's 3,952,270 rows are 210,057 properties). The spine
keeps the unit's latest year and not the latest row per account,
which would revive every account retired since. An auto-discovered roll
joined onto another spine by `link_by_id` keeps the same latest year, so
the parcel geospine does not sum one account over its years. Case is folded and runs of separators become one hyphen, but their
positions are kept, because in a map-block-lot number they carry meaning
(dropping them made 426 Somerville MA accounts collide). Two sources
publishing the same accounts therefore mint the same ids, and **rows sharing
an id merge into one**, the first-loaded (most specific) source winning each
cell and `source` becoming `a+b`: Boston's city table and MassGIS's layer are
364,997 rows and 185,132 properties. The few differing rows under one number
get `_2`, `_3` ordered by content, and a source with no issued number is
named `{admin}_{source}:{content hash}`. A spatial entity's id comes from its
geometry; this is the equivalent for an entity that has none.

**A property spine cell names its source by one convention**: an empty
`{column}_source` means the row's `source` supplied it, and a filled one
names the source that did. The supplements join (`link_by_id`,
`supplements_only: true`, `track_provenance: all`) labels every cell a
supplement fills or overwrites with the supplement's source id, since the
row keeps its roll's `source`. A column the join fills in no row gets
no `{column}_source` (a key the spine already holds, such as
`admin3_id`, which every supplement read carries). A merged row's cell keeps the label of the
row it was taken from (`merge_on_id`), left empty only where that label
is the merged row's whole `source`. Curate reads the convention
(`aggregate_from_entities`), and a delivery withholds by these labels.
Measured 2026-11-15 on US-MA-BOS: 21 sidecars added, parquet size +2.5%.
Measured 2026-11-15 on US-FL-LA: 99 sidecars added (1,206 merged rows), +0.7%.

**Relationships between entities are link tables** (`geo/link.py`,
`io/harmonizer/entity_links.py`), one row per pair, stored beside the finer
entity's output (`get_entity_link_path`, finer by `ENTITY_LINK_ORDER`). The
spatial joins write theirs from an overlay; `link_entities_by_id` writes the
property-to-parcel table from an exact match on the first key of
`[parcel_id_local, parcel_id_admin2]` both tables carry (the list the parcel
curate's key join uses; a roll bundled with MassGIS's layer has only the
state id), with
columns `property_id`, `parcel_id`, `link_method`, `link_source` and `share`
(a test pins that a link table holds nothing else, so it can never carry a
person). It runs in `US_parcel-spine-2026` because that is the first recipe
in which both sides exist. `link_method` is a fixed label naming the rule
that found the pair, never a score, and no link is removed once written;
a row no exact match reaches stays unlinked, with no fuzzy fallback. A
key on more rows than `link_by_id`'s placeholder cutoff
keeps its pairs under `parcel_id_local_shared_key`, because a link table,
unlike a sum, need not decide whether it is a placeholder or a large stack:
a reader that sums values leaves that method out. The footer
(`openplaces:entity_link`) records both input files, so a reader can tell a
link that predates a rebuilt spine. The step sits **after** the parcel
spine's checkpointed step: a restored checkpoint skips every step before
it and validates against the geospine only, so anything placed earlier
that reads another recipe's output goes stale unnoticed (the transaction
`link_by_id` sat near the top of that recipe with this weakness until
2026-09-23; it now follows the link table, and
`tests/recipe/test_parcel_spine_step_order.py` pins both). Curate's
`aggregate_from_entities` reads the table; see the stacked-units paragraph
in `src/openplaces/io/ingester/README.md` for the passes the ingest-time split adds.
The transaction spine writes two more tables the same way
(`link_transactions`, above): transaction-to-parcel and
transaction-to-property, one row per pair, the deed's parcels each with an
area `share`. Curate's `aggregate_from_entities` reads them from the
finer side (`key: null`), so a curated sale takes its parcels' sums, scaled
by share, and a use class only where its parcels agree.

**One link table relates parcels to parcels**: `link_common_areas_by_plat`
(`entity_links.py`, inserted by a county's patch of the parcel spine,
Prince George's MD so far) pairs each lot of a townhouse or condominium
plat with the plat's common areas, by exact equality of
`subdivision_code` and `plat_id_local` as the roll states them,
`link_method` `plat key`. Its id columns are `parcel_id` (the lot) and
`common_area_parcel_id`, and it is stored beside the parcel geospine
under the geospine's own id (`get_plat_link_path`). A common area is a
row the roll's legal text names one (`is_common_area`) with no land or
improvement value; a lot is a valued row; a plat qualifies where more
than half its lots carry one of the patch's use codes. The parcel
curate's `apportion_common_land` divides each common area among its
lots by area and writes no value.
