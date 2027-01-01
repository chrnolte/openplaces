<!-- Reference for `openplaces.io.enricher`, moved verbatim from AGENTS.md on
2026-09-28. AGENTS.md's "Maintaining this file" rules apply
here too: depth proportional to surprise, verified against the
current code. -->

# openplaces.io.enricher: reference

**Stage 3 — Enrich** (`io/enricher/`):

`Enricher` reads a harmonized entity recipe and writes entity-keyed evidence
tables. Enrichment adds observations or model outputs without selecting a
canonical value, reconciling disagreements, or filling unrelated gaps.

- `attributes.py` — registered evidence-producing steps (`classify_roof_shape`,
  `classify_occupancy`, `detect_n_stories`); image-based steps fetch the
  recipe's `image_recipe` imagery **in memory, per run**
  (`io.ingester.image_ingester.fetch_images_in_memory`) and keep only the
  predictions. There is no image ingest stage and no image cache: Google's
  Static API policy prohibits pre-fetching, indexing, storing, or caching
  its content, so an image recipe declares no `save_to` and carries camera
  configuration only. The cost is that every enrichment pass re-fetches, and
  for Street View re-pays; a step whose scraper cannot initialize warns and
  leaves its evidence columns empty rather than aborting the batch.
- `buildings.py` — `enrich_footprints_from_reference_buildings`: attach an
  already-built reference *building* entity's attributes onto footprints,
  each footprint taking the single reference building it overlaps most by
  IoU (not raw intersection area — a large reference building clipping a
  small footprint's corner shares more area with it than the correct small
  building does). Source-agnostic: any building recipe with polygon
  geometry works, so a precomputed inventory can substitute for re-running
  imagery inference. An admin unit the reference does not cover still gets
  the declared columns written as all-null, because curate treats a present
  evidence file missing a declared column as a recipe error.
- `parcels.py` — attach a reference *parcel* dataset's attributes to current
  parcels through a fractional area-weighted crosswalk, driven by a sidecar
  `{recipe_id}_column-notes.csv` beside the reference recipe. Where the
  reference ships no geometry, a crosswalk its source delivered
  (`delivered_crosswalk_table`) is read instead of built. It names the
  parcels of the bundle it was built against, so it is refused unless
  99 percent of its own ids are in the spine; at least 90 percent of the
  spine's ids must appear in it, and a share between 90 and 99 percent
  warns, since parcels newer than the reference have no reference
  parcel to name them.
- `overlay.py` — `overlay_reference_polygons`: per entity, the share of
  its area inside a reference polygon dataset (a thematic layer whose
  polygons do not overlap, e.g. MassGIS protected open space) and the
  attributes and id of the polygon covering most of it. The reference
  is read at its own save level (a state file for a town's run); a unit
  outside its scope gets the declared columns all-missing. `withhold`
  leaves a label empty on polygons a recipe names (site names on
  privately owned land). The share is a sum of overlaps unless the
  recipe sets `dissolve: true`, which counts land under two overlapping
  records once (PAD-US easements recorded by two sources); summing such
  a layer overstates the share. `where` restricts the reference to
  rows with given codes, and `flag_column` with `min_share` writes a
  boolean at a threshold the recipe states and justifies.
  `year_column` with `year_range` and `year_share_column` also writes,
  per year, the share covered by the polygons in effect by then, one
  column per year. `measure_share_in_effect` is that share for a
  series recipe: one column without a year, one call per period, and
  the same values; the intersections are computed once per unit and
  kept in `EnrichState.grid_cache`. It writes no static column (share,
  dominant polygon, attributes), which stays with a wide recipe.
  `measure_polygon_class_shares` is for a classified layer that covers
  the ground without gaps (SSURGO soil map units): one overlay, then
  one share column per group of class values the recipe lists under
  `shares`. An entity with no polygon of the layer under it gets
  missing, one on other classes gets 0, which `where` on
  `overlay_reference_polygons` cannot tell apart. `share_of` picks the
  denominator: the entity's area (`entity`, default) or the part of it
  the layer covers (`covered`). `no_share_classes` lists the values
  that count toward no column and closes the lists: a value of the
  unit's layer in none of them raises, so a class the source adds
  cannot count as 0 unnoticed.
- `zonal.py` — `zonal_stats`: per-entity raster statistics over polygon
  geometry, dispatching to one of three backends in `geo/raster.py`
  (`exactextract` for fractional pixel-area weighting, `rasterstats`, or
  `rasterized` for a burn-and-groupby). Requires `spine_geom: true`.
  With `rasterized`, the spine burned onto a raster window is kept in
  `EnrichState.grid_cache` and reused by every later raster on the same
  window, CRS and pixel grid (each year of an annual layer), so a further
  year costs one read and one pass over the burned pixels. The cache
  belongs to one admin unit's run and is emptied when its pipeline ends;
  a raster on another grid simply burns its own.
  `measure_class_shares` is the categorical counterpart: one
  exactextract pass (`unique` and `frac`) writes, per entity, the
  covered-area share of every class a recipe maps to a column, plus
  sums of classes. Shares are of the area covered by cells with a
  value, so an entity entirely on nodata gets missing, never 0, and a
  class it does not touch gets 0. It is a step of its own because it
  writes a column per class where `zonal_stats` writes one per `stat`.
  One pass per class through `zonal_stats` (a `mean` over a 0/1 layer)
  gives the same numbers 22 times slower.
  `combine_raster_means` writes one column from several rasters, each
  a download partition of one raster recipe (`partitions`, e.g. three
  monthly climate normals): the fraction-weighted mean of each over
  the entity, then their plain mean or their sum (`combine`). An
  entity without a value in one partition gets none. It exists
  because a seasonal value is defined over several files and a column
  per file would fill the registry with columns nobody reads.
- `terrain.py` — `measure_slope`: per-entity slope in degrees from an
  elevation raster. The DEM under the unit is warped onto a square grid
  in a metric CRS (30 m in the unit's UTM zone by default, since 3DEP
  is stored in latitude and longitude and has no slope until its cells
  have meters), the slope of each cell computed from its neighbors
  (`geo/terrain.py`: four edge neighbors as Earth Engine's
  `ee.Terrain.slope`, or Horn's 3 by 3), and the cells summarized over
  the polygon as `zonal_stats` does. The slope raster is written to a
  temporary file and deleted after sampling, never cached. A cell on
  the edge of the DEM's clip has no slope, so a parcel on a county
  line gets the slope of its inner part.
- `vicinity.py` — `vicinity_coverage`: derives a neighborhood-percentage
  raster from a boolean source raster by FFT convolution, windowed to one
  admin unit and padded so neighboring units still count, then samples it
  through `zonal.py`. The derived raster is cached per admin unit and reused.
- `derived.py` — `derive_from_spine`: per-entity metrics from spine geometry
  and existing spine columns alone, no raster involved. Overlaps the
  harmonize step `derive_geometry_attributes` and shares its area
  measurement (`geo.polygon.get_areas`); it exists for spines that do not
  run that step.
- `detectors/` — attribute-specific detectors and shared inference runtimes
  (EfficientDet/EfficientNet ports; torch is conda-only)
- `models.py` — pretrained-model download and cache handling

**An enrich of a spine without rows leaves a marker with the spine's
reason**: a parquet file at the evidence path with no column and no
row, whose footer holds the reason the spine's own marker gives
(`ingester.empty_outputs.write_empty_marker`). A spine without rows
that records no reason stops the run (`UnexplainedEmptySpineError`).
A run restricted to sub-units that match no row still writes nothing,
with a warning.

**A recipe with `series: true` writes a long table, and only what its
requests ask for** (`series.py`). One row per entity and period
(index `{entity id}`, `period`; `period_start` too where a step sets
`period_length_years` above 1), one column per variable. Every enabled
step carries `years`, and its `column` has no `{year}`: the year is the
row. The `requests` block names where requests come from: a recipe's
output (`recipe_id`, whose key gives the DAG its edge; another entity's
rows reach this one through their harmonize link table) or the spine
(`from: spine`), each with a `date` column or `now`, and
`offsets_years`. Each step's `period_rule` (default `before`, the
latest period that ended before the date: a sale in 2016 takes 2015;
`at_or_before`; `now`) maps a request to a period; a date before the
first period gets no row, and two requests one period answers cost one.
A series recipe without `requests` refuses to run; `requests: all`
asks for every entity at every period and prints the row count.

- **The rows are the record of done.** A rerun computes the pairs the
  file lacks and appends them; with none missing it writes nothing.
  `reprocess` recomputes everything. The footer
  (`openplaces:series`) records the request sources with their row
  counts, the periods present and each column's periods and rule, which
  `join_temporal_snapshot` reads. A stored wide file is refused, not
  appended to. A unit whose requests name no pair is saved without rows
  and with the empty reason `nothing_requested`.
- **Each period is sampled on the whole spine**, not on the requested
  entities: the rasterized back end gives a pixel under two overlapping
  polygons to one of them, so a frame without the other gives it to the
  first, and a pair's value would depend on what else was requested.
  Measured 2026-11-24 on CO-AN-CV: the long table of `requests: all` pivoted equals the wide output in all 1,872,584 cells.
  Measured 2026-11-24 on CO-AN-CV: transaction requests plus every parcel at now give 9,619 rows in 8.4 s and 0.43 MB against the wide 9,554 by 190 in 14.7 s and 3.23 MB.
  The exception is a step registered with `measures_each_entity_alone`
  (`measure_class_shares`): exactextract measures each polygon on its
  own, so a period hands it only the requested entities
  (`EnrichState.entities`), and its cost follows the requests.
  Measured 2026-11-27 on US-FL-LA: sales plus every parcel at now, 41 periods, give 745,026 rows of 13 columns in 108 s and 14 MB.
- **A series step may write several columns**: without `column`, its
  columns are the ones its registration declares under `writes`,
  resolved from its arguments (one per class of a land-cover raster).
- `merge_enrichments` refuses a series recipe; curate joins it by date.

Raster-consuming steps name their raster by a path relative to the configured
`external` directory, resolved by `path.resolve_raster_path()`, so a recipe
stays portable across machines. An absolute path passes through unchanged.

Examples include roof-shape, occupancy, and story-count evidence from imagery,
and the same attributes read off a precomputed inventory
(`US-NC_footprint_building-cheer-v0`). Evidence columns retain
provenance-oriented names such as `roof_shape_brails`, `n_stories_brails`, and
`foundation_type_building_cheer`.

Public entrypoint: `enrich(recipe, admin_ids, entity_recipe_id, reprocess, verbose)`.
