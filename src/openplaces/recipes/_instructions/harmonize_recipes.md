# Writing a harmonize recipe

`stage: harmonize` builds a **spine**: one row per entity, with evidence from
every source attached under provenance-suffixed names. A harmonized entity is
deliberately *evidence-only* — it does not pick winners. Selecting a canonical
value, filling a gap, or inferring an attribute all belong in curate.

Read [`../README.md`](../README.md) for naming and style. When changing
`src/openplaces/io/harmonizer/` itself rather than a recipe, also read the
harmonizer pipeline reference noted in `AGENTS.md`.

## Shape

A harmonize recipe is an ordered list of registered steps sharing a
`HarmonizeState`:

```yaml
stage: harmonize
admin_id: US
entity:
  entity_type: parcel
  source: {source_id: spine}
  version: 2026

spine_geom: true            # keep geometry for spatial steps and the sidecar
process_by: {admin_level: 3}
save_to: {data_dir: core}

pipeline:
  - step: resolve_spine
    sources:
      - auto_discover: true
        entity_type: parcel
    # each value basis is its own column (ruling M40b)
    keep_columns: [parcel_id_local, tax_class_description, land_value_market,
                   land_value_assessed, ...]
    track_provenance: [tax_class_description, land_value_market,
                       land_value_assessed, ...]

  - step: link_by_id
    auto_discover: true
    entity_type: transaction
    mode: aggregate
    columns: {price: last_sale_price, recorded_date: last_sale_date}
    count_as: n_transactions
    ref_sort_by: recorded_date
    ref_sort_ascending: false
```

## The rules that matter

**`keep_columns` is a whitelist, and forgetting it is the classic bug.**
`resolve_spine` retains only the columns you list from the winning geometry
row. Everything else must arrive via a later `link_by_id`. This is exactly why
`last_sale_price` disappears when `parcel_id_local` is null: the value is not
in `keep_columns`, so the join is its only route, and a broken key drops the
whole roll with no error.

**Auto-discovery is by admin scope and entity type.** `auto_discover: true`
picks up every ingest recipe of that entity type scoped to a child admin unit
of the recipe's `admin_id`. Adding a county recipe therefore changes the spine
for that county automatically — and invalidates everything downstream. Mark a
reference-only source `exclude_from_auto_discover: true`.

**A table that details another recipe's entities declares
`supplements: <that recipe's id>`.** An improvement-detail table beside
its appraisal roll is the case: one row per building component, keyed
to the roll's property. Spine discovery (`resolve_spine`,
`union_spine_sources`) and single-recipe resolution skip it, so its rows
never become entities; `link_by_id`'s auto-discovery still joins it,
reduced per key by its own `aggregation_function`. Without the key, the
property spine unioned Victoria County TX's roll and its components
into 100,112 "properties" where the roll has 53,405. The roll's scope
may contain the supplement's (a city table detailing a statewide roll),
and the roll may be a host's `additional_layers` table, which has no
recipe id of its own: name the host and the layer's entity type,
`supplements: US-MA_parcel-massgis-2025` with `supplements_layer:
property`, as the Massachusetts city tables do for the MassGIS assessing
layer. `get_supplemented_table` checks the layer, the entity type and
the scope (containment by level, never a string prefix) and raises on
any mismatch, both in `tests/recipe/test_supplements.py` and when the
join discovers the table. Unlike
`exclude_from_auto_discover`, the key keeps the table in the parcel
join. The property spine joins it onto the properties of the roll it
names (`link_by_id` with `supplements_only: true`, `count_as: false`),
which is where its attributes belong. Parcels get them in curate, reduced
from the property spine by `aggregate_from_entities`
(`US_parcel-openplaces-2026`); the parcel geospine's property link lists
only parcel-level columns (values, use codes, address), so a supplement
still matches there but contributes nothing (AGENTS.md, "Entity model
and stage roles").

**A supplement joins its roll on `parcel_id_local` unless it declares
`supplements_key: <column>`.** Declare it when the roll's
`parcel_id_local` is built from an id the detail table does not carry.
Travis County TX is the case: TxGIO's parcels key on TCAD's `geo_id`, so
the roll builds `parcel_id_local` from `geo_id`, but the improvement
detail carries only `prop_id`. Both tables then produce a second key
(`parcel_id_assessor`, the zero-stripped `prop_id`, by the same
transformation), and each supplement names it. The rules:

- Both the supplement and its roll must produce the column, as a
  `columns` key or a transformation `output`. `get_supplements_key`
  checks this and raises; a recipe with `keep_unnamed_columns` cannot be
  checked statically, and the join raises instead if the column is
  missing from the data.
- The key is matched as is, with no id conversion, so both recipes must
  build it the same way.
- The join takes part only in the property spine's `supplements_only`
  pass, and only onto rows whose `source` is the roll's. Any other
  auto-discovered `link_by_id` (the parcel geospine's property join)
  skips the supplement, and `get_recipe_dependencies` leaves it out of
  that job's inputs: the key relates the table to its roll, not to
  parcels.
- A keyed supplement needs no `parcel_id_local` directive of its own.

**Order is a dependency, not a preference.** The property spine depends only on
property ingests; the footprint geospine on parcel *ingests*; the building
geospine and spine on the footprint geospine; the parcel chain on the property
spine and the building spine. Derive the order from
`RecipeDAG`, do not guess.

**Evidence keeps its provenance suffix.** Point/building-level refs carry
entity-level + source (`occupancy_group_building_nsi`, `address_street_dwelling_overture`)
because footprint/building/dwelling are easily confused; parcel refs carry the
entity level only (`_parcel`). Relational counts use
`n_{counted}s_per_{grouping}` (`n_parcels_per_footprint`).

**Do not gap-fill here.** Two documented exceptions exist, and the dividing
line is whether there is any dispute about how to derive the output:
`reconcile_addresses` and `impute_postal_city` — a ZIP has exactly one
USPS-preferred city, so there is nothing parameter-sensitive to defer.
Anything with a threshold, a priority order or a vote belongs in curate.

## Common steps

| step | purpose |
|---|---|
| `resolve_spine` | build the primary geometry, merging sources with IoU dedup |
| `link_by_id` | join a source by a shared key (`attributes`, `aggregate`, `count` modes) |
| `link_to_reference` | spatial join to a reference dataset (points, overlay) |
| `add_source_evidence` | add each linked source's suffixed evidence columns |
| `derive_geometry_attributes` | centroid lat/long and area, computed once |
| `link_geographic_ids` | id of the containing polygon (admin unit, census area, region) |
| `rename_columns` | preserve a raw value before a later step overwrites it |
| `summarize_footprint_morphology` | per-parcel footprint shape counts |
| `filter_entities` | subset rows |

`track_provenance:` on `resolve_spine` and `link_by_id` records which source
supplied each cell in a `{column}_source` sidecar. Set it on both when the same
column can arrive from either, or the sidecar starts from a blank baseline.

`roll_values:` on an aggregate `link_by_id` keeps a roll's value columns,
their tax year and their label together: the year is written only where the
roll wrote a value, a record with no current value takes its own
`*_prior_year` figures where the roll maps them, and `not_on_roll: true`
empties a coarser source's values on parcels a covering roll does not carry
(`io/harmonizer/links/roll_values.py`). A county roll takes part by mapping
its prior-year columns in its ingest recipe, not by a rule of its own.

A `link_geographic_ids` link not everyone needs is marked `optional:
true`: it runs only where the person running the build lists its
`output_column` under `optional_geographies` in their own config (`python
-m openplaces.config --optional-geographies <column>`). A recipe can mark
a link optional, never switch it on.

## After changing one

A new or changed source invalidates the spines that auto-discover it, then
everything downstream of those. Re-run in dependency order and verify the
output against the ingest figures — a spine that silently lost a join looks
identical to one that never had the source.
