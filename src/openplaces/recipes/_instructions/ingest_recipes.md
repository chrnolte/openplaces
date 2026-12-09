# Writing an ingest recipe

`stage: ingest` (the default — the key is usually omitted). One recipe reads
one source and writes one entity or dataset per admin unit, applying column
mappings, type casts and the registry's checks. No cross-source logic happens
here; that is harmonize's job.

Read [`../README.md`](../README.md) for naming and style. If the source is new
to the repo, read [`acquiring_sources.md`](acquiring_sources.md) first.

## Shape

```yaml
# Header comment: the source and its endpoint, why this layer rather than
# the alternatives, every measured fact relied on, and every field
# deliberately left unmapped with the reason.

description: >-                    # 25 words max
  Pitt County, NC parcel roll (land/building values, year built, heated area,
  owner, situs, most recent sale) from the county's ArcGIS parcel layer.

admin_id: US-NC-PI

entity:                            # or `dataset:` for a non-entity theme
  entity_type: parcel              # parcel | property | transaction | footprint | ...
  source:
    source_id: pittcounty
    portal_url: "https://..."      # human landing page
    download_url: "https://..."    # preferred: one bulk file
  version: "2026"

uncompressed_file_name: "pitt_parcels.geojson"

columns:                           # registry name: SOURCE_FIELD
  parcel_id_assessor: PARCELNUMBER
  last_sale_price: SalesPrice

parcel_id_local:                   # the join key; see below
  source: parcel_id_assessor
  kind: parcel

save_to:
  data_dir: core
```

## Getting the file

Three mutually exclusive routes, in order of preference:

| key | use when |
|---|---|
| `download_url` | a single bulk file exists (zip, gdb, geojson, csv) |
| `download_url_source` + `download_url_source_regex` | the real link must be scraped from a landing page (per-year files with unpredictable ids) |
| `download_url_scraper: arcgis_rest_scraper` + `scraper_options.layer_url` | only when no bulk file exists |

A source that publishes one current file per unit can replace a unit's
file with a worse release while the older file stays on the server. To
hold that unit to the older file, list it under
`download_by.pinned_download_urls` (`{US-DC: <url>}`): the unit downloads
that URL, skips the scrape, and reads the file under the URL's own name,
so a newer file on disk that matches a wildcard `compressed_file_name`
is not picked. Say in the header what was measured that makes the older
release better.

`compressed_file_name` / `uncompressed_file_name` name what lands on disk;
when `uncompressed_file_name` is set, the download is saved under that name
regardless of the URL's shape, so a query-string URL is fine.

A zip inside the download (a roll shipped as one zip per table, or a file
host wrapping the download in a zip of its own) is extracted in turn, into
the same heap directory, so `uncompressed_file_name` names the file inside
it, never the inner `.zip`. When the archive also holds large members the
recipe does not read, list what it reads under `extract_members` (names or
glob patterns, matched case-insensitively on the file name); nothing else
is unpacked into the heap. List every file a reader needs: a shapefile's
`*.dbf`, `*.shx` and `*.prj` too.

Prefer bulk — REST paging costs the county's server hundreds of sequential
requests. But **verify the bulk export carries the same attributes as the REST
layer** before committing to it; see the equivalence test in
[`acquiring_sources.md`](acquiring_sources.md). One NC county's export had
every CAMA field null with a perfectly plausible feature count.

A download holding no rows stops the ingest (`EmptyDownloadError`), and
the empty file is deleted so the next run fetches it again: a service
answering a unit's filter with zero features is not evidence that the
unit has none. Where the source legitimately ships nothing for a unit,
declare it, and say in the header why:

```yaml
empty_download_ok: [US-XX-AAA, US-XX-BBB]   # or true, for every unit
```

The ingest then reads the empty file as before and prints one line.
Where only one partition of one unit is empty (a panel whose source
ships one release of one town without rows), declare that pair alone,
so every other partition of the unit is still checked:

```yaml
empty_partitions_ok:
  US-XX-AAA: [CY21_FY21]                    # admin id: partition ids
```

The partition is saved without rows and with its reason, and the
roll-up into `_all` keeps that reason in its footer
(`openplaces:empty_partitions`).

The check covers every format the ingester reads except tiles and
rasters: where the row count is not cheap before the read (a
spreadsheet, an Access table, a large GeoJSON), it is taken from the
table's first full read. With `process_by.file_pattern` or
`layer_pattern`, each unit's own file or layer is checked, and the
list may name that unit. With `read_members` or `join_members`, one
blank member is fine; the members together must hold rows.
Additional layers are not checked.

## Reading the file

- `layer:` — which layer of a multi-layer gdb/gpkg.
- `gdb_domain_labels: false` — a File Geodatabase's coded fields are
  read as their domain labels by default ('Federal'); this keeps the
  stored codes ('FED'), for a source documented by code or with some
  coded fields that carry no domain (PAD-US `EHoldTyp`).
- `encoding:` — set `utf-8-sig` for files with a byte-order mark, or the first
  column name arrives as `﻿OBJECTID`. A file declared `utf-16` without its
  byte-order mark is read as UTF-16LE or BE where its zero bytes show which,
  and raises, naming the file, where they do not. `encoding_fallback: cp1252`
  reads such a non-UTF-16 file instead: as UTF-8 when all of it is valid
  UTF-8, as the named encoding otherwise (one vintage of a multi-file source
  exported as 8-bit text).
- `all_fields_quoted: true`: for a delimited export that encloses every
  field in double quotes but never doubles a quote inside one (Indiana's
  sales disclosure files). pandas otherwise ends such a field at the inner
  quote and either raises on the field count or shifts the row's later
  values into other columns without a word. The reader splits on
  quote-delimiter-quote instead and prints how many lines held a quote or
  delimiter inside a field. Every line must start and end with a quote.
- `on_bad_lines: warn`: drops a malformed line and says so; the default
  raises. Prefer a setting that reads the line correctly, and say in the
  header how many lines it drops.
- `csv_dtype:` — `str` for everything, or a `{FIELD: str}` map. **Always set
  this for all-digit id columns**, or pandas infers an integer, breaks the
  registry's string type and destroys leading zeros.
- `sheet_name` / `header: none` / `names:` — for spreadsheets without a header
  row, name columns positionally using canonical registry names directly; no
  `columns:` block is then needed.
- `query:` — a pandas query applied before parsing, e.g. to drop a leaked
  header row.
- `read_members:` — a glob (partition placeholders allowed) naming every
  extracted file that together makes up the partition's table, read in
  name order and stacked; for an archive that ships a year as monthly
  and weekly extracts (Vermont's transfer returns). Pair it with a
  `drop_duplicates` key where the members overlap.
- `join_members:` — `key` plus a list of `members`, each a `file`
  (partition placeholders allowed) and a `fields` map from 0-based
  column position to name: headerless delimited files read side by
  side and joined on `key`, for a source that splits each record across
  files (the Census Bureau's P.L. 94-171 geo header and data segments,
  related by `LOGRECNO`). The key is read as text; other columns follow
  `csv_dtype`. A key repeated in a member, or missing from one, raises.
- `drop_duplicates:` — an explicit column subset. A bare full-row dedupe keeps
  rows that differ only in a column you do not care about.
- `dissolve_by:` names the column naming the record a row belongs to, for a
  layer that draws one record as several polygon rows and repeats its
  values on each (Florida DEP's acquisitions repeat one price on every
  polygon of a deal). The rows become one row with the union of their
  polygons; a column keeps its value only where every row states the
  same one, and is left missing otherwise. Runs before the admin
  overlay, so a record is placed whole. Group by the source's own key
  only, never by location or by values rows happen to share.
- `case_insensitive_headers: true` (default off): a header named under
  `columns` that the file lacks as written is taken from the one header
  equal to it ignoring letter case, renamed to the recipe's spelling
  before anything else reads it. For a source whose releases write the
  same fields in different case (one NC OneMap Pitt snapshot is all upper
  case). Two headers of one file differing only by case raise.
- `drop_columns:` — scratch columns a transformation produced and the output
  must not carry. Per table: an `additional_layers` entry declares its own
  list and inherits none from the host, like `columns` and `query`.

## Transformations

Run after column mapping, on the mapped names (or raw names, for `concat`
inputs). Common patterns:

```yaml
transformations:
  - type: string                   # assemble book/page from two fields
    operation: concat
    inputs: [DEED_BOOK, DEED_PAGE]
    args: {sep: "-"}
    output: last_sale_book_page

  - type: unary                    # null a sentinel BEFORE parsing
    operation: null_if_equal
    input: last_sale_date
    args: {value: "1901/01/02"}
    output: last_sale_date

  - type: unary
    operation: to_datetime
    input: last_sale_date
    output: last_sale_date
```

Useful ops: `null_if_equal`, `set_null` (empty a whole column, keeping its
dtype), `to_numeric`, `to_datetime` (optional `args: {format, latest_year}`:
a strptime format, and the last year a two-digit `%y` may mean, later
ones moving back a century), `epoch_ms_to_datetime` (an Esri date
read through `f=geojson`), `parse_currency`, `resolve_century` (2-digit
years), `split_take`, `concat`, `zfill`.

### Values whose basis depends on the row: `copy_where`, `scale_by_ratio`

One column holds one value basis (ruling M40b). A source value that is
market on most rows and a use value on program land maps to
`_assessed`; a `_market` cell is written only on rows where the source
states market. Two transformation types write it:

```yaml
transformations:
  - type: copy_where               # copy only where the condition holds
    input: land_value_assessed
    where: {column: market_value_classified_use, equals: 0}
    output: land_value_market
  - type: copy_where
    input: total_value_assessed
    where: {column: tax_class_code, not_startswith: ["6", "7", "8"]}
    output: total_value_market
  - type: scale_by_ratio           # input * numerator / denominator
    input: land_value_assessed
    numerator: total_value_market
    denominator: total_value_assessed
    output: land_value_market
```

- `copy_where` takes `where: {column, <test>}` with exactly one test:
  `equals` or `not_equals` (a number compares numerically, so `0`
  matches a column read as the text `'0'`), `at_least` (a number),
  `missing: true` (the cell is missing or blank; an absent column
  qualifies no row), `in` (a list, each item matched against the
  whole cell as stripped text), `startswith` or
  `not_startswith` (a string or a list, compared with the column as
  stripped text). A row whose condition column is missing never
  qualifies, under a negated test too (`missing` aside); every other
  row is left missing. `where` may also be a list of such conditions,
  all of which must hold.
- `scale_by_ratio` writes only where the numerator is stated and the
  denominator is above 0, and reads all three columns as numbers. Order
  matters: a step that later changes the numerator or denominator
  column (an addend added to the assessed total) must come after it.
- A value the transformations compute rather than copy is listed under
  the top-level key `derived_columns`, column to method (`sum_of_parts`,
  `assessment_ratio`, `total_minus_land`), so its `_source` label says
  so. A row-conditioned copy is a stated value and is not listed.

### One county's defect in a statewide source: `admin_ids`

Any `transformations` or `transformation_patterns` entry may list
`admin_ids`. It then runs only on a chunk whose admin unit is a listed id or
a descendant of one, and is skipped everywhere else. Use it where a statewide
layer is wrong in one county: the correction stays in the recipe, scoped to
that county, and no code learns any geography.

```yaml
transformations:
  - type: unary                    # this county's field is not a land use
    operation: set_null
    input: tax_subclass_description
    output: tax_subclass_description
    admin_ids: [US-NC-HAR]
```

The unit checked is the process chunk's (`process_by`), falling back to the
download partition's. The decision is per chunk, never per row, so the
recipe must be processed at the listed level or finer: a chunk coarser than a
listed id (the whole state, when a county is listed) mixes rows inside and
outside the scope, and the entry is skipped with a warning. Entries run in
order, and `transformations` run before `transformation_patterns`, so a
scoped step doing arithmetic on text columns must cast them itself.

Blank a wrong value with `set_null` rather than overwriting it from
another source here: curate's `aggregate_from_entities` fills only cells the
parcel layer left empty, and a sparse `link_by_id` source only fills gaps,
so a correct roll value does not reliably replace a wrong one still present.

### Dates are the most common silent corruption

- **Esri `f=geojson` returns date fields as epoch milliseconds**, and nothing
  casts them at ingest — `last_sale_date` lands as `1345161600000.0`. Prefer a
  string-formatted date field if the source has one; otherwise document the
  units.
- **Integer `YYYYMMDD`** read as a datetime becomes nanoseconds since 1970.
  Map a clean year field instead.
- **Sentinel dates** (`1901-01-02`, `1900-01-01`, `01/1900`) are common. Spot
  them by how sharply they spike against neighbouring dates, and null them
  before parsing. Keep the rows — usually only the date is a placeholder.

## `parcel_id_local`

The join key everything downstream depends on. Value fields and
`last_sale_price` are **not** in the parcel spine's `keep_columns`; they reach
it only through the `link_by_id` join on this key. A null or degenerate key
drops the whole table silently.

```yaml
parcel_id_local:
  source: parcel_id_assessor       # which mapped column feeds it
  kind: parcel                     # parcel | tax (selects the bundled conv)
```

Per-county conversions come from `geo/parcel_id_links.csv`. When that default
does not fit a source, add a row to
`US/_all/parcel/_all/US_parcel_id-overrides.csv` rather than editing the
bundled table (or the `property` / `transaction` table beside it). A row's
`partitions` column (`2024-`, `-2023`, `2019-2021`) limits it to those
download partitions and wins over the county's row without one: Orange
County FL's DOR roll and sales files reordered the id with the 2024 roll,
so each era keeps its own conversion. An earlier era's row reproduces
today's key from the old spelling, never the reverse, because today's
key is what the parcel layer carries: a raw `^...$` regex with fixed
widths reads a bare old id into today's groups, and `strip_separators: 1`
lets today's rule read a punctuated old id (seven Florida counties,
2026-10-24). Where the source reordered or shortened the number itself,
`pick_chars: 4 5 2 3 0 1 6-18` takes the old id's characters by position
into today's order; accept such a row only where a key the source states
in both eras (Florida's `STATE_PAR_ID`) pairs old and new ids one to one
and the row reproduces the new id on those pairs. Full treatment of the three failure modes — misfitting pattern,
degenerate source column, empty column — is in
[`acquiring_sources.md`](acquiring_sources.md#phase-5--the-join-key-parcel_id_local).

## Partitioning and output

- `download_by:` — `admin_level`, or `partition: year | year_month | table |
  tile_id | latlon_tile`.
- `process_by:` — chunking granularity: `admin_level` plus either
  `admin_id_column` (filter rows by an in-data column), `file_pattern` (one
  pre-split file per admin unit inside a shared download) or `layer_pattern`
  (one layer per admin unit inside one geodatabase or GeoPackage, e.g.
  `"Parcels{co_name_file}"`; a missing layer raises and lists the file's
  layers). `layer_pattern` may be a list, tried in order: each pattern may
  hold glob wildcards and is taken only where it matches exactly one layer
  (one matching several raises), for a source whose per-unit file names
  its layer otherwise in some releases (MassGIS:
  `["M{town_code}Assess", "M*Assess"]`). `admin_id_transformation` derives the code from the column
  first (a `substring` of a parcel number whose leading digits are the
  county); a row matching no crosswalk code is saved in no unit's file,
  and the ingest warns with the count.
- **A statewide table consumed by a county spine needs the county per
  row.** Either `process_by` it by county, or map a column to
  `admin3_id` (or `admin3_name`, which the spine steps match by name).
  A county read of a statewide file whose rows name no county raises
  `UnnarrowableSourceError` rather than handing the county the state.
- `save_to:` — `data_dir` (`core` for entities you keep, `cache` for
  intermediates such as transactions, `share` for deliverables),
  `admin_level`, optional `retention`.
- `partition_id_column:` names a column that receives the download
  partition's id on every row, before the transformations. Use it where
  each release of a source is a file of its own and the rows do not
  state the release (MassGIS's past assessor tables, NC OneMap's dated
  county snapshots), and name the same column under `aggregate_by:
  partition_column` so a release can be replaced exactly.
- `join_partitions_by:` — left-join per-table partitions into one file per
  admin unit. `sidecar_tables:` names tables that are downloaded but
  copied as received and never joined (a many-to-many crosswalk); a unit
  with a sidecar and no base table is joined without geometry.
- **Stacked units are split at ingest, by default, for every parcel table.**
  A source that stacks several ownership records on one lot polygon
  (every condo unit carrying its building's outline; every account on a
  lot repeating the lot) is regrouped: one parcel row per lot, and every
  source record kept, unchanged, in an implicit `property` layer of the
  same recipe (`property-<source>-<version>`, joined on `parcel_id_local`,
  read like MassGIS's bundled property table). The lot is the set of rows
  sharing a `geo_id`; `lot_key: <column>` names a source lot id instead
  (a column present after column mapping). A stack's parcel row keeps
  only the values its members agree on, and never an additive column
  (values, floor areas, counts), which the property rows supply as a sum
  in curate; exact duplicate rows collapse to one; singletons are
  untouched; the ingest log prints the counts.
  - **Name a `lot_key` only after measuring three things** on the source,
    and write them beside it: it is constant within every stack, it is
    filled (a row without one becomes a lot of its own), and how many of
    its values are drawn as more than one polygon. Under a source lot id
    those polygons are unioned into the lot's outline, which the `geo_id`
    default cannot do.
  - **Map the unit's own id** where the source has one
    (`property_id_assessor`, `property_id_admin2`), and name it with
    `unit_key: <column>` if it sits under another name. It drops nothing;
    the log counts the rows that repeat it inside a lot. A source that
    gives units no id of their own (NC OneMap) leaves them identified by
    row order alone.
  - Each property row keeps the key it arrived with in
    `property_id_local`, because `parcel_id_local` on it now names the
    lot. The property spine reads that pair to move a tax roll's rows for
    the same units onto the lot, and keeps the split's rows only on lots
    no roll describes, so nothing is counted twice.
  - A singleton lot yields no property row: its parcel row is the only
    record of it until a tax roll supplies one.

  `stacked_units: false` opts a table out; a recipe that declares its own
  `property` layer gets no implicit one. See `io/stacked_units.py` for
  the mechanism and its design rationale.
- `additional_layers:` — secondary entities extracted from the same source
  file (a property table alongside a parcel table).

## Verify before calling it done

Reconcile **exactly** against the source, not by eyeball:

| check | how |
|---|---|
| rows | parquet rows vs `returnCountOnly` on the server |
| the attribute you came for | count `> 0` in parquet vs `where FIELD > 0` on the server |
| key quality | `parcel_id_local` population, distinct count, overlap with the county roll / statewide layer (expect >95%) |
| dtypes | ids are strings; dates are dates, not epoch integers |

A deficit of tens of rows is usually export-snapshot lag — report it. A large
one means the wrong layer, a subset, or a bulk export missing its join.
