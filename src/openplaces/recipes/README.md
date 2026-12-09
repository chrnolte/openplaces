# Recipe authoring guide

Conventions every recipe in this tree follows, and an index of the
stage-specific guides. Read this before adding or editing a recipe.

For the *architecture* — what each stage does, how the spines relate, what
the registry is for — see `AGENTS.md`. This guide is about how to write the
YAML, and about the traps that have actually cost time.

## Guides

| Guide | When to read it |
|---|---|
| [`_instructions/acquiring_sources.md`](_instructions/acquiring_sources.md) | Adding a county or state the repo does not cover yet: finding a source, validating it is the right one, choosing bulk vs REST |
| [`_instructions/ingest_recipes.md`](_instructions/ingest_recipes.md) | Writing a `stage: ingest` recipe (parcel, property, transaction, footprint) |
| [`_instructions/harmonize_recipes.md`](_instructions/harmonize_recipes.md) | Writing or extending a `stage: harmonize` pipeline |
| [`_instructions/enrich_recipes.md`](_instructions/enrich_recipes.md) | Writing a `stage: enrich` recipe that produces evidence |
| [`_instructions/curate_recipes.md`](_instructions/curate_recipes.md) | Writing a `stage: curate` recipe that produces a canonical entity |

`_instructions/` holds Markdown only. Recipe discovery globs `*.yaml`
exclusively (`rglob('*.yaml')` and `**/{entity_type}/*/*/*.yaml`), so nothing
here is visible to `get_recipe_by_id` or the DAG.

## Where a recipe lives

```
{admin_id_path}/{entity_type_or_theme}/{source}/{version}/{recipe_id}.yaml
```

The recipe id encodes its own path:
`{admin_id}_{entity_type_or_theme}-{source}-{version}[_{filename}]`.

```
US/NC/PI/_all/parcel/pittcounty/2026/US-NC-PI_parcel-pittcounty-2026.yaml
US/NC/_all/parcel/nconemap/2025/US-NC_parcel-nconemap-2025.yaml
US/_all/parcel/spine/2026/US_parcel-spine-2026.yaml
```

Sidecar CSVs (crosswalks, keyword tables, id overrides) sit beside their
recipe and are named for it, e.g.
`US_parcel-openplaces-2026_land-use-keywords.csv`.

## A county's rules live in a patch recipe, not in the national recipe

A national harmonize or curate recipe is the generic pipeline. A rule
that holds for one county or state (a placeholder id to drop, a
threshold a county's roll needs, a step that county must skip) goes in a
**patch recipe** at that scope: the same entity, source and version as
the recipe it amends, so it sits where the county's other recipes sit,
with `patches:` naming the recipe and `pipeline_patch:` listing the
operations. It has no `pipeline` of its own.

```yaml
# US/XX/YY/_all/parcel/openplaces/2026/US-XX-YY_parcel-openplaces-2026.yaml
admin_id: US-XX-YY
stage: curate
entity: {entity_type: parcel, source: {source_id: openplaces}, version: "2026"}
patches: US_parcel-openplaces-2026
pipeline_patch:
  - extend: exclude_by_value          # append to a list parameter
    key: values
    values: [CALO]
  - discard: merge_enrichments         # drop entries from a list parameter
    key: recipes                       # (a mapping is named by recipe_id)
    values: [US_parcel_parcel-placeslab-fmv2026]
  - set: impute_land_value             # override parameters
    params: {min_rows: 50}
  - insert_after: derive_indicators    # add a step (insert_before too)
    step: {step: exclude_by_value, column: tax_class_code, values: ["000"]}
  - replace: order_columns             # swap a step's whole config
    step: {step: order_columns}
  - remove: derive_group_count         # drop a step
    occurrence: 2                      # when the name repeats, say which
```

`recipe.apply_recipe_patches` applies the patches whose scope covers the
unit, coarse to fine (a state's before a county's), once per unit inside
the harmonizer and the curator; the output's parquet footer records
them under `openplaces:recipe_patches`. Auto-discovery never picks a
patch recipe as an entity's recipe, and the DAG keeps one recipe id per
job. Say in the patch file's header comment what was measured that
makes the rule the county's and not everyone's: the WATER and ROW
placeholder ids once thought to be Carteret's turned out to occur in
nine counties, Vilas WI among them (measured 2026-09-29), so they stay
in the national recipe.

## A county layer older than the statewide one: `values_outdated`

Where a county's own parcel layer and a statewide one cover the same
lots, each lot keeps the values of the layer that draws its outline,
and the other layer only fills empty cells (`io/harmonizer/README.md`);
the value columns (land, improvement, total and their tax year) it
fills only together, on a lot where the drawing layer states none of
them.
When the county's layer states older values than the statewide one,
say so in the county's own parcel ingest recipe:

```yaml
values_outdated: true
```

On the lots that layer draws, the other parcel layer's stated values
then replace its own, and its own values fill what the other leaves
empty. The key is accepted on a parcel recipe only. Write the evidence
in the recipe's `notes` as schema and aggregates (which column dates
the rows, which tax year it states, how the two layers' totals
compare, and the file vintages compared), never record values, and
recheck it when either layer is re-ingested.

## `source_id`

Name the **publisher**, not the geography, and default to `{county}county`
(`pendercounty`, `lenoircounty`, `carteretcounty`). Deviate when the
publisher genuinely differs, and say why in the header comment:

- `rockymountnc` — the City of Rocky Mount publishes Nash County's parcels
- `nhcgov`, `bladenco` — the county's own domain differs from its name

## Two geometries for a US admin unit: joining and drawing

The spine's polygons (Census TIGER/Line, `US_admin-census-2025_admin{2,3,4}`)
run out over water to the state water boundaries, so Michigan includes the
Great Lakes. Every spatial join, clip and assignment uses them. For maps,
`get_admin(..., geom='land')` returns the same units from the Census
cartographic boundary files (`census-carto500k2025`, 1:500,000), clipped
to the shoreline; `'land_coarse'` (`census-carto5m2025`) and
`'land_coarsest'` (`census-carto20m2025`) are lighter, for quick plots.
The resolution leads the version so that TIGER's bare `2025` sorts last
and stays the census recipe a lookup without a version picks. Levels 2 to 4 exist; towns
(New England level 3) and subdivisions (level 4) have 500k only and come
back at 500k at any setting. These recipes carry
`exclude_from_auto_discover: true` and must keep it: a generalized,
shoreline-clipped polygon moves boundaries by up to a few hundred meters
and drops shoreline and island points out of their unit, which is fine
for a picture and wrong for a join. Never read them for anything but
drawing. The Census Bureau says the same of its own files: they are
"specifically designed for small scale thematic mapping" and should not
be used for geographic analysis including area or perimeter calculation,
for geocoding addresses, or for determining precise geographic area
relationships (Cartographic Boundary File description page, read
2026-10-26). The Michigan areas quoted in `get_admin` compare the two
layers for documentation and are not an analysis.

## Column names come from the registry

Every key under `columns:` (and every `output:` of a transformation) must
exist in `core/attribute_registry.csv`. The registry is the canonical
vocabulary; a recipe never invents a name. A new registry row states its
`time_class` (constant, series, single vintage) and `scope`, or the
registry fails to load; its `need` lists the needs-register ids it
serves, and stays blank when none names it.

`scope` is `global`, or the places (admin ids of a country or a state:
`US`, `CO`, `US-FL`, several joined by `;`) where the column has so far
been imported or analyzed and its definition confirmed. A place does not
say the concept is limited to it. The aim is globally comparable
indicators wherever possible, so a scope is expected to widen, up to
`global`. A recipe that writes a column outside its scope is reported by
`tests/recipe/test_registry_scope.py` as an invitation: check that the
registry's definition holds there, then widen the scope.

If a source has something genuinely useful with no registry equivalent,
**leave it unmapped and say so loudly in the header**, then raise the
registry question. Do not force it into a nearby field — a mis-homed value
is worse than an absent one because nothing downstream can tell it is wrong.
Real examples currently parked this way:

- Pitt's `SALE_TYPE` (`SLTYLND`/`SLTYPKG`) describes what a sale conveyed,
  not a document type, so it is not `doc_type`.
- Bedroom / bathroom / room counts, heating, basement and garage flags are
  common in NC assessor layers and have no registry home yet.

Check a field's **values**, not its name, before mapping it. Sampson's
`USE_DESC` reads like land use and is actually building style (`RANCH`,
`DOUBLE WIDE MOHO|STORAGE`); its land use lives in `SEG_TYPE_D`.

A value field maps to the column of its basis, `{part}_value_{basis}`
(rulings M40b and M42, `core.value_basis`): `_market` for the
assessor's estimate of fair market value, `_assessed` for the value as
taxed before exemptions, `_taxable` and `_exempt` for the parts after
and of exemptions, and `land_value_use` for land under a use-value
program that the roll states separately. A field that is market on
some rows and use value on others is the value as taxed (`_assessed`);
a `_market` cell is written only where the source states market for
that row. Where neither the documentation nor the data settles the
basis, map the likeliest one and mark the line `# basis inferred`. The
loader refuses a value column without a basis.

## Schema, never records

A recipe describes a source's **schema** — column names, field codes,
category vocabularies. It must never carry the source's **records**. See the
privacy section of `AGENTS.md`; this is the recipe-side application of it.

Fine to quote, because they are schema:

- column names (`NAD83_PIN`, `SALE_PRICE`)
- field-code vocabularies (`RES`, `FRM`, `MAN-HOU`, `SLTYLND`/`SLTYPKG`)
- sentinel placeholders (`0` for "no year recorded", `1901-01-02` for
  "date not recorded")
- aggregate statistics (`968/1000 sampled records`, `17,086 distinct keys`)

Not fine, because they are records — **fabricate these**, preserving the
format, which is the only thing the example is for:

- parcel ids, account numbers, deed book/page references
- house numbers, addresses, owner names
- a sale date or price attached to a particular parcel

```
# bad  — copied from a live record
# Join key: NC_PIN ('3578-31-2699'), 98.4% populated.

# good — same format, fabricated
# Join key: NC_PIN ('9999-99-9999'), 98.4% populated.
```

The population figure is the informative part and is an aggregate; the id is
only there to show the shape.

## Check the source's terms before you write the recipe

Every recipe's `source:` block should set `license`, `terms_url`, and
`redistribution_restricted` once you have looked. "I didn't check" is not the
same as "no restriction exists" — if a reasonable search turns up no explicit
terms or license page, set `license: 'unknown'` and
`redistribution_restricted: null`, not `false`. Most U.S. government
open-data portals genuinely have no formal terms page, and recording that is
a real answer, not an empty field.

A clause that forbids *selling* the data but not sharing it (a "not to be
resold" condition, common on county assessor downloads) is not a
redistribution restriction. Record it as `resale_restricted: true`, keep
`redistribution_restricted` for what the terms say about sharing, and quote
the clause in `license`. A delivery bundle's terms notice reports the two
in separate sections.

```yaml
source:
  source_id: examplepa
  license: "free download; 'not to be resold without prior consent'"
  redistribution_restricted: false
  resale_restricted: true
```

A source with unusually restrictive terms (non-commercial only, no
redistribution without permission, no bulk caching) is not a reason to skip
the recipe. It is a reason to write the restriction down, so the next person
or agent does not have to rediscover it and does not build something
downstream that assumes the data is unrestricted.

```yaml
# bad — silently assumes the data is free to use however
source:
  source_id: gadm
  portal_url: "https://gadm.org/"

# good — same source, restriction recorded
source:
  source_id: gadm
  portal_url: "https://gadm.org/"
  license: "non-commercial, no redistribution without permission"
  terms_url: "https://gadm.org/license.html"
  redistribution_restricted: true
```

## Style

- `description:` — 25 words maximum. It is a label, not documentation.
  Everything else goes in the header comment or `notes`.
- Comments wrap at 72 characters; content at 88. Long URLs are the accepted
  exception.
- Use `|` unions in any Python you touch (`isinstance(x, Foo | Bar)`), and
  run `ruff format` / `ruff check` on it.
- No `─`/`===` divider lines in comments.

## Write down what you measured

The header comment is the only place a future reader learns that a field was
checked and rejected. State numbers, not adjectives:

> `NOTE: no year_built field in this layer's schema (verified). Land and
> building value are populated (968/1000 and 667/1000 sampled records
> respectively), so land/building value is included as a bonus.`

Record every alternative you rejected and why — the sibling layer that was a
subset, the field that was 0% populated, the bulk export that was missing its
CAMA join. That is what stops the next agent re-litigating it.

Measured facts are counts, rates and distinct-value totals. They are
aggregates, so they are safe to record — unlike the record values they were
computed from (see *Schema, never records* above).

## Before you call it done

1. The recipe loads: `get_recipe_by_id(rid)`.
2. Every mapped column is in the registry.
3. `description` ≤ 25 words; comments ≤ 72 chars.
4. The source's terms were checked and recorded (`license` at minimum).
5. The ingested output reconciles against the source (see
   `_instructions/ingest_recipes.md`).
6. Downstream stages that consume it have been re-run — a new parcel source
   invalidates both spines and both curated outputs.
