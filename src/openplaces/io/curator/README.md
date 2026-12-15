<!-- Reference for `openplaces.io.curator`, moved verbatim from AGENTS.md on
2026-09-28. AGENTS.md's "Maintaining this file" rules apply
here too: depth proportional to surprise, verified against the
current code. -->

# openplaces.io.curator: reference

**Stage 4 — Curate** (`io/curator/`):

`Curator` creates the canonical entity dataset. It starts from a harmonized
(evidence-only) entity, incorporates enrichment evidence, and applies explicit
recipe steps that select values, fill gaps, infer canonical attributes, format
the output, and remove records. Each step is a registered function operating on
a shared `CurateState` (canonical GeoDataFrame in `state.curated`).

**Every step declares a phase, and a recipe runs its phases in order.**
`_register('name', phase=...)` takes one of `core.constants.CURATE_PHASES`
(gather, reconcile, standardize, infer, format) and refuses a step without
one, so a curate recipe reads top to bottom as: bring every source's value
onto the entity (gather: reductions over links, apportionments, evidence
tables, admin attributes); choose one where sources disagree and gate
invalid evidence (reconcile); put the source's vocabularies, ids and row
definitions into the schema's by reviewed rules (standardize: translation
tables, placeholder-row filters, one sale per deed); vote, impute and
estimate what remains, marking every cell openplaces filled (infer); shape
the output (format). `phase_order_violations(recipe)` lists steps that run
after a later phase, and `tests/recipe/test_curate_phase_order.py` runs it
over every curate recipe. A step that has to run out of order for a
dependency reason declares `phase_override: <reason>` in the recipe (a
control key like `enabled`, never passed to the step): the building
recipe's roof, foundation and construction reconcile stays after the
first votes until moving it is measured, and the transaction recipe's
temporal joins need `sale_year` and the folded deed rows. The
building's `year_built` is decided once, by the reconcile-phase
`pick_first_value` (roll, then NCDPS). A separate assemble stage for the gather phase was measured and
rejected on 2026-09-29: gathering is 7% to 35% of a county's curate time
(Galveston footprints 21 of 99 s, Lake transactions 8 of 111 s).

**One value column holds one basis, and its name says which** (rulings
M40b and M42, 2026-12-03; `core.value_basis`). A roll value is
`{part}_value_{basis}`: `_market` is the assessor's estimate of fair
market value, `_assessed` the value as taxed before exemptions,
`_taxable` that value net of exemptions, `_exempt` the exempt amount,
and `land_value_use` land under a use-value program. A step that adds,
divides or compares values (`impute_land_value`,
`divide_account_values`, `split_curated_values`, `derive_metrics`, the
sale-price ratio of `derive_indicators`) reads `_market` only, so a
unit whose roll states no market value gets no ratio, residual or
apportioned structure value from it. Sums over linked rows keep each
basis in its own column, and the parcel recipe divides the assessed
columns in a `divide_account_values` call of their own; no step
combines two bases into one column, with one exception:
`impute_market_values_from_assessed` fills a missing market value from
the row's assessed value times a ratio measured for the state, labeled
`imputed from assessed value (<source>)`. Only a state's curate patch
runs it, late (North Carolina's parcel patch, before
`impute_land_value`; maintainer's ruling "YB2 method ok", 2026-12-15),
and it never copies an assessed 0.

**A step decides a column only where it rebuilds every row of it.**
A registered step may declare the columns it reads, writes and decides
(`io/steps`, read by `python -m openplaces.flow.lineage`), and no recipe
may declare two deciders of one column (`tests/flow/test_lineage.py`).
`pick_first_value`, `split_curated_values`, `divide_account_values`,
`impute_from_group_statistic`, `classify_occupancy_by_source_vote`,
`classify_land_use`, `flag_manufactured_home_communities`,
`flag_attached_buildings`, `decide_dwellings`,
`decide_dwellings_at_sale` and a `resolve_by_vote`
with `preserve_base: false` or a `base_column` (its target and `flag_column`) decide. A step that
keeps rows it does not claim only writes: a vote that keeps the base
class, a fill (`impute_n_dwellings`), a translation table
(`translate_descriptions`), a gate (`empty_selected_cells`) and a
reviewed correction (`apply_reviewed_corrections`, which declares the
columns its sidecar names). So the building class is
decided once, by the main `resolve_by_vote`: it starts from the
evidence column `occupancy_type_prevote` (`base_column`), which
`classify_occupancy_by_source_vote` writes and
`override_occupancy_by_keywords` corrects from reviewed roll keywords,
then votes, then applies its `guards` (Manufactured Home only where a
source states it) and its
`refine` decisions (the height bands), all in one step. The only later
writers are the named second pass and a unit's reviewed corrections
(US-MA-CAM); `tests/flow/test_lineage.py` pins that list.
Where a state patch puts a translation table in place of the cohort
statistic (`occupancy_group_tax` in MA, WI and NC), that column has no
declared decider in the patched recipe. A translation table's stop row
(a row with an empty class) leaves the cell empty and writes
`<source ids>+names no class` in its `_source`, so an empty cell whose
label was read and names no class is told apart from one whose label
no row reads (empty `_source`). The NC table matches whole labels in
every county, so it holds text only; a county's codes go in a county
table that its own patch runs after the state's, and only where the
county publishes what its codes mean.
A building no evidence classes keeps an empty `occupancy_type` (ruling
M44, 2026-12-04), and `record_classless_reasons` writes why into its
`occupancy_type_source`, read from the lot: `label not read` (a label
no table row read, or whose statistic found no group in a state
without a table), `label names no class` (the lot's group carries the
stop row's marker) or `no label`. The phrases are
`core.provenance.EMPTY_CLASS_PHRASES`, which the delivery's source
counts skip. `report_classless_buildings` counts them on every unit,
prints one line and writes `classless-buildings.csv` to the unit's
building cache, as `report_lot_value_sharing` does; it flags a unit
(`fails`) where `label not read` is above 1% of its buildings
(`classless.MAX_LABEL_NOT_READ_SHARE`) and, like that check, never
stops the run. The steps that build a column of their
own on every row decide it too: `collect_link_ids`,
`derive_admin_attribute`, `apportion_common_land`, `derive_group_count`,
`derive_group_rank`, `flag_unconfirmed_height`,
`measure_outline_length_and_width` (`length`, `width`, `width_median`),
`classify_manufactured_homes` (`p_manufactured_home`),
`derive_duplicate_columns`, `classify_party_type` (`owner_type`,
`buyer_type`, `seller_type`), a `derive_indicators` spec without
`fill_only`, and `flag_sales_matching_other_kind` and
`collapse_double_closings` where they write a flag column. The format
steps write what they change: `round_to_integers` its `columns`. A
step that removes columns
declares them under `drops`, which is no write: `order_columns` its
`drop` list, `drop_personal_columns` the personal columns by the
installation's setting, and `drop_unregistered_columns` a rule
(`io.steps.DropRule`) that holds for every column the registry does
not know, since no list of names can state that set. `flow.lineage.droppers` names where a column leaves
the table, and the audit counts such a removal as declared.
`merge_enrichments` declares
the columns it fills but not the enrichment columns it reads, since
those recipes are named inside its list of specs.

**An outline's length and width are measured, and the method is in
the data.** `measure_outline_length_and_width` (the CHEER footprint
curate) writes `length` and `width`, the long and short sides of the
minimum rotated rectangle, and `width_median`, the median length
inside the outline of `n_cuts` cuts across the long axis (default
`geo.polygon.DEFAULT_N_CUTS`, 11), which a porch or wing does not
widen. One column holds one kind of value (ruling M38), so the
median has a column of its own. Each `_source` names the
method in plain words (`obm (minimum rotated rectangle)`, `obm (median
of 11 cross sections)`), and the delivery measures a piece it cuts at
a unit line by the method the label names. A geometry made from
parcels (`parcel.<source>`, also behind `condo_cluster.`) gets none.
The CHEER footprint bundle ships all three (`width_median` by ruling
W3, 2026-12-10).

**A lot is a manufactured-home park by one rule, on the building
side.** `flag_manufactured_home_communities`, after the class votes,
calls `is_manufactured_home_park` (`estimators/manufactured_homes.py`):
the national building recipe makes a lot a park where it holds 8 or
more manufactured homes, or where 3 or more of its homes with an
`aspect_ratio` of 2.5 or more have `long_axis_bearing`s inside one
15-degree window, modulo 180 (`aligned_homes`; a window across 0 and
180 counts). Both columns come from one `shape_metric` rectangle in
`derive_indicators`, which the recipe drops before output. The
aligned-homes arm raises where its columns are absent rather than
calling every small park a family lot. The delivery's building
imputation reads this flag as its park (`io/delivery/README.md`). The
parcel vote's Manufactured Home Park class still decides the lot side
from the geospine's elongated-outline count, a proxy run before the
buildings have classes; a second parcel pass after the building
curate is to replace it.

**A building's dwelling count is decided after its class.** The
building curate's lanes (`pick_first_value`: the roll's apportioned
share, Overture's address points, NSI; then `impute_n_dwellings`'s
class lookup) write `n_dwellings_preliminary`, which no vote reads, so
the votes see what they saw when the lanes wrote `n_dwellings`.
`decide_dwellings` (`estimators/dwellings.py`), after the last writer
of the class, is the one step that sets `n_dwellings`: the roll's 0
holds on a lot whose own count (`n_dwellings_parcel_whole`) is 0 and
whose class is listed in the recipe's `stated_zero_classes`, credited
to `parcel` (empty in the national recipe, so off; a unit's patch
recipe lists the classes once the rule is measured there, because a
curated lot's 0 is not always the roll's statement); a Secondary
building that is not its lot's largest has 0; a Single-Family building
whose roll share ships as 2 or more has 1, the share kept in
`n_dwellings_parcel`. The two class rules mark their cells imputed.
The largest building of a lot keeps its count whatever its class:
which building is the house there is open
(`plans/occupancy-and-dwellings-one-decider.md`, question 5). The
exception is a lot whose class is one of the recipe's `guard_classes`
(Vacant, Retail, Commercial, Office, Industrial,
Institutional, Recreation): no building there is the house, so its
largest Secondary building stays Secondary and has 0 dwellings, labeled
`imputed from occupancy type` as the other class rules are. A lot
without a class is not guarded. One home per lot where the two point
sources disagree (ruling M24 a, 2026-11-28; the recipe's
`address_column`, `n_dwellings_overture` in the national recipe): a
Secondary building that keeps a count, holds no address point and
stands on a lot where another building holds one has 0, unless its
count is the roll's share, labeled `imputed from n dwellings overture
(address point on another building of the lot)`. The home stays on the
address-point building; which building is the house is left to labels
(`plans/dwellings-on-secondary-buildings.md`, section 8). No size or
total is compared.
Measured 2026-11-28 on US: on 12 stored units the rule sets 6,184 Secondary buildings to 0 and removes 6,664 dwellings.
Measured 2026-11-22 on US-TX-LAV: simulated on the stored curate, the guard reaches 119 lots, changes 43 buildings and removes 13 dwellings.
Measured 2026-11-22 on US-MA-SOM: simulated on the stored curate of 2026-10-31 with the stated-zero rule off, 2,292 secondary buildings changed to 0 (225 dwellings), 1 house set to 1, 39,113 dwellings to 38,887.

Steps are organized by the nature of the transformation:

- `evidence.py` — incorporate enrichment evidence (`merge_enrichments`).
  An enrichment's output is found under the spine it ran on, which is
  the curated entity's own unless an entry names `entity_recipe`: the
  building curate reads the outline enrichments (roof shape, CHEER v0,
  NCDPS years, Overture and FEMA heights) under
  `US_footprint-spine-2026` and joins them on its `key`, the building's
  `footprint_id`. Without it the output is looked for under the
  building spine and skipped as if the enrichment had not run.
- `indicators.py` — the shared voting vocabulary and scoring cores
  (`evaluate_indicator` predicates; `score_decisions` enumerated votes;
  `vote_dynamic_values` open-vocabulary votes). Pure functions over a
  DataFrame — no thresholds, class names, or geography of their own.
  Both report provenance, and both report *evidence* rather than the class:
  `vote_dynamic_values` joins the labels that agreed (`nsi/fema/parcel`),
  and `score_decisions` joins the `label` of each indicator that fired for
  the winning decision (`no_improvement_value+block_context`), falling back
  to the decision's declared `source` only where it labeled nothing. Labels
  are opt-in per recipe; unlabeled decisions keep their old behavior, which
  is why a `{col}_source` can still read as a synonym of the value beside
  it until its indicators are labeled. A decision's `insufficient_alone`
  names labeled indicators that may support it but not carry it alone
  where a context indicator holds; it may be a list of guards, each
  with its own labels and context, all applied. The building recipe
  uses none: its Manufactured Home class stands only where a source
  states it (the roll's group or keyword, NSI, FEMA, a park or
  community lot), through the deciding vote's `guards`, in every state
  (ruling OC2, 2026-12-09). Shape, `p_manufactured_home` and a missing
  improvement value add score there and never decide alone.
- `reconcilers.py` — resolve conflicts between competing source columns
  (`pick_first_value` priority selection; `override_occupancy_by_keywords`
  reviewed keyword corrections;
  `resolve_by_vote`, the single voting seam every curate classification
  resolves through)
- `imputers.py` — fill missing canonical values (`impute_n_dwellings`,
  `impute_from_group_statistic`, `classify_occupancy_by_source_vote`)
- `aggregation.py` — reduce another entity's rows onto the curated rows
  they belong to (`aggregate_from_entities`), on either side of a link
  table: a curated parcel takes its properties' rows through the
  property-to-parcel table, a curated sale its parcels' rows through the
  transaction-to-parcel table (`key: null`, link only, each parcel
  counted whole so that sums are totals, a class kept only where the deed's
  parcels agree), and the footprint curate CHEER ships
  (`US_footprint-cheer-2026`) takes every column of the building curate
  through the footprint-to-building link (`columns: all`): sums add, a
  class the buildings disagree on keeps each value joined by " | "
  (`distinct`), a number they disagree on stays missing (`agree`),
  a value's tokens are those of the rows it came from (an `imputed`
  marker on any of them survives), and
  `n_buildings_per_footprint` counts them. One building per outline is
  a copy. Measured 2026-10-26 on US-MA-SOM: the fold equals the
  footprint curate it replaced in all 113 columns. A parcel's `year_built` is
  the earliest of its properties', its `living_area_sqft` and
  `gross_floor_area_sqft` their sums, read from
  `US_property-spine-2026` by `parcel_id_local` with the registry's rule
  or a per-column override, filling only what the parcel's own layer
  left empty. It is the only route for property-level attributes: the
  parcel geospine copies from a roll, and from a property layer bundled
  in a parcel recipe, one explicit list that stops at parcel-level
  values, use codes and address, because a copy made in the geometry
  phase was a second, lossy home for them (a mean of a lot's units'
  stories) and tied every fix to a geometry rerun. On a lot that a roll
  and the units split off the parcel layer both describe, the units'
  rows are left out of a column wherever the roll's rows state it, so
  nothing is summed twice, and give the lot its value where only they
  state it.
  Measured 2026-09-12 on US-TX-VIC: the curate-side reduction reproduces the old copy's
  coverage exactly (63.9% `year_built` and floor area, the PACS segment
  sum now named `gross_floor_area_sqft`), so a county
  whose geospine predates the change loses nothing. An all-missing group
  reduces to missing, not to pandas' zero sum. A column named under
  `recover` (the parcel recipe names `improvement_value_market` and
  `improvement_value_assessed`, each read on its own) is the one
  departure from fill-only: a stacked lot keeps only what its units
  agree on, so its improvement is missing or zero while the units
  record it, and the units' positive sum replaces that. Nothing is
  written where no unit records a positive figure: a lot the roll does
  not value stays as it is, because estimating it would be an
  imputation step, which openplaces does not do for structure values
  (maintainer, 2026-09-22). Measured 2026-09-22 on cheer-eastern-nc:
  179 of 503 such lots hold a recorded figure ($44.1M); on
  cheer-coastal-tx 447 of 15,555 ($64.8M). Three options narrow a
  reduction: `where` keeps only the reference rows whose code matches
  a pattern, `row_minimum` counts a row stating less (or nothing) as
  the minimum, and `prefer` writes the reduction ahead of the curated
  value wherever it states one. The Massachusetts parcel patch uses
  all three to count a condominium lot's dwellings from its 102 unit
  accounts, each at least one, ahead of the master record's count.
  `blocked_by` names, per column, curated columns that block its write
  on any row where one of them already states a value: the
  transaction curate's parcel pass writes a part's `_market` value
  only where the property pass stated that part on no basis, so one
  sale's land never mixes the property's assessed figure with the
  parcel's market one (ruling M40b).
  Each written cell's `{column}_source` names the rows its value came
  from: for `max`, `min`, `first` and `last` the row holding it (rows of
  several sources tied on it are joined by `+`), for every other rule
  each row stating the column. On the property spine a row's token is
  its cell's own `{column}_source` where one is set (a supplement, a
  merged row's other source) and its `source` otherwise, reduced to
  source ids. A written cell no row labels loses the label it held.
- `account_values.py` — `divide_account_values` (gather), **the one
  step that decides a lot's account values** (land, improvement,
  other, total, dwellings) in the parcel curate. Each roll account is
  divided over the lots its links reach, shared-key links included:
  land and other value by lot area (the link `share` renormalized over
  the curated lots), improvement and dwellings by the floor area of the
  building pieces standing on each lot (overlay pairs, each piece
  counted for the lot it stands on, area times stories, pieces under
  10 m2 ignored; a condominium cluster outline only where no other
  drawn piece stands on the account's lots; a parcel-shaped stand-in
  never weighs), by lot area where no lot has any; a stated total in
  proportion to each lot's parts,
  the sum of the parts where none is stated (labeled
  `imputed from account total (<parts' sources>)`). A value
  the account does not state, which the parcel layer repeats on each
  of its lots, is taken once and divided over the lots where the
  layer states it (`layer_columns`). It replaces every cell a stating
  account reaches, so the parcel geospine's whole copies do not
  survive; `aggregate_from_entities` still fills these columns on a
  unit without a link table. Story counts are `decide_stories`'
  evidence without its roll fill, which reads this curate. Writes a
  conservation report per unit (`account-values-conservation.csv`).
  **A 0 is an observation only where an account states it**: a lot
  whose accounts all leave a column of `unstated_zero_missing` blank
  (the parcel curate names `n_dwellings`) loses the 0 it holds from
  the parcel layer, whose numeric field has no missing value; a lot
  without accounts, and a positive layer value, keep theirs.
  Measured 2026-11-22 on US-FL-LA: step re-run on the stored curate, 70,441 lot zeros became missing, 802 stated zeros stay.
- `common_land.py` — `apportion_common_land` (gather), the plat's
  common land as an area: it reads the parcel spine's `plat key` link
  table and writes `common_land_share_ha` on each lot (the common area
  divided among the plat's lots in proportion to lot area),
  `n_lots_per_plat` and `common_land_lots_area_ha` on each common area,
  and `common_land_plat_id` on both. **It writes no value**: the lots keep
  their recorded land values and the common area none, because the roll
  counts the common land's worth in the lots (maintainer, 2026-10-24); a
  reader divides a lot's land by its area plus its share.
- `inferers.py` — derive new canonical features (`derive_metrics`,
  `derive_indicators` — named indicator columns holding values, never
  pre-thresholded booleans; every cutoff lives in the vote decisions).
  Until 2026-09-29 it also held the group-context steps, the
  manufactured-home classifier, the occupancy and story estimators and
  `derive_admin_attribute` (1,707 lines); those now live in
  `group_context.py`, `estimators/` (one module per attribute:
  `manufactured_homes.py`, `occupancy.py`, `stories.py`, whose
  `decide_stories` is the one step that sets a building's `n_stories`:
  ordered evidence, a lidar height at 3.5 m per story, rounded half up
  once, and a roll gap fill per unit, as the roll states it (a 1.5
  stays 1.5); the package
  file imports them because the shared step loader skips sub-packages)
  and `evidence.py`. `inferers.py` still re-exports every moved step
  name, so `from openplaces.io.curator.inferers import ...` keeps
  working in the tests and the docs.
- `group_context.py` —
  `derive_group_class_share` adds the context an entity cannot supply about
  itself: the share of its group (any id column it already carries, e.g.
  `census_block_id`) whose evidence reads as a given class, excluding the
  row itself. It is a **groupby, deliberately not a spatial operation** — no
  buffering, no boundary union, no nearest-neighbor search — because
  geometric neighbor or "community" detection is kept out of this
  repository by design (see "Design limits" in AGENTS.md) and because
  aggregating within a published administrative unit is older, plainer
  practice. It exists
  because `flag_manufactured_home_communities` counts per *parcel* and so
  cannot see a subdivided community where every home has its own lot. Feed
  it only evidence a downstream vote has not written, or the class
  reinforces itself. **No shipping recipe votes on it**: measured
  2026-08-21, a block share computed from the assessor's own text
  correlates +0.577 with the keyword rule that reads the same column, and
  the points it uniquely moves are 0.294 precise against a 0.425 base rate.
  It is kept as evidence, and as the mechanism
  `notebooks/05_curate/mmh_separability.py` measures with.
  `derive_group_count` and `derive_group_rank` are the same kind of
  groupby, counting or ranking (largest first, ties by id) the rows of
  a group that satisfy voting indicators. **The building recipe votes
  twice on `occupancy_type`**: they read the first vote's classes of a
  parcel's primaries, and a second `resolve_by_vote` (`base_output:
  occupancy_type_pass1`) turns small secondary Manufactured Home
  buildings into Secondary. It is safe only because the second pass
  writes secondaries and reads primaries; it reads which labels carried
  the first pass through the `has_token` predicate, which matches whole
  `+`-separated parts of `occupancy_type_source`.
- `land_use.py` — `classify_land_use` (infer), the lot's
  `land_use_class` and its one decider: the use the assessor states,
  read through one ordered table (a state's code table where its patch
  names one, then the national keyword table on `tax_class_text`).
  The first row that reads the label decides; a row with an empty
  class is a stop row. A class where the label names a building type,
  else the group it names (`Residential`). Nothing else is read: no
  modeled occupancy, footprint, value or count, and no step writes the
  class after it; a county rule that keeps a label from being read is
  its `unread_where` parameter (the US-MA patch's road, water and open
  space polygons without a roll record). A lot's label joins its
  properties' labels with ` + `, and the lot takes a class only where
  every part a row reads agrees. A state's code table lies beside the
  state's patch recipe (`codes: [{column, table, recipe}]`), never
  beside the national recipe. A lot whose class is Single-Family or
  Residential takes Townhome where a building on it is attached, read
  from the building spine's links by the rules of `attached.py`
  (`building_recipe_id`, ruling TH1), or where its own roll texts
  (label in words, structure description) state an attached house,
  read through the same word tables with or without a building spine
  (ruling LU1: a roll states townhouses on lots with no building of
  their own); the sidecar then ends in `+attached`, one token for both
  routes. A lot of any other class, or none, is never turned.
- `attached.py` — `flag_attached_buildings` (infer), the building's
  `is_attached` and its one decider (ruling TH1): true where the roll
  states an attached house (the lot's label in words or its structure
  description, read through the `attached-house-keywords` word table
  and any patch's own table listed before it), else true where the
  building's outline lies on two or more lots (its own
  `n_parcels_per_building`, or the pieces the geospine cut from its
  outline standing on two or more lots); missing otherwise, never
  false. It adds no threshold: the lot links it reads keep their own
  (10 m2 and 1/6 of the outline's largest overlap, chain snapping).
  `attached_lots` is the same reading from the lot's side, for
  `classify_land_use`, which runs before the building curate and also
  reads the lot's own texts through `roll_states_attached`.
- `party_type.py` — `classify_party_type` (infer), a party's category
  and never its name: the current owner of a parcel or property
  (`owner_type`), the buyer and seller of a sale (`buyer_type`,
  `seller_type`), in `core.attribute_registry.PARTY_TYPES`. **It runs
  before `drop_personal_columns`**, so it reads the names on any
  installation and only the category leaves. The first
  line that holds decides: a state's code table (Florida's DOR use codes and
  PUBLIC_LND, in the US-FL patches), protected land on parcels (a
  state layer first where it covers half the lot: MassGIS OpenSpace
  in the US-MA patch, CPAD fee holdings in US-CA, NJDEP Green Acres
  open space in US-NJ, each read from `protected_open_space_owner_type`;
  then PAD-US public fee land where `has_public_land` is set and NGO
  fee land where `has_nonprofit_land` is, both at half the lot; a
  layer type mapped to `public_level_not_stated`, such as a special
  district, lets the later lines decide first, as a code does;
  `public_regional` is kept for a body below the state and above the
  county, so PAD-US DIST, NJDEP Regional and CPAD special districts,
  which may serve less than a county, map to
  `public_level_not_stated`), then
  the row's own name against an exact organization list, the
  registered non-profit list and fixed patterns, each scoped to a
  country or a state;
  `public_level_not_stated` for a public code or layer type that
  states no level and nothing else placed, `other` for a name nothing placed,
  `not_classified` for neither. A sale's party is read from that sale's own
  grantee or grantor only, never from the parcel's owner or another
  row (design limit L25), so every Florida sale reads
  `not_classified`. The tables are the sidecars
  `US_parcel-openplaces-2026_party-type-name-rules`,
  `_party-type-organizations` (hand-written) and
  `_party-type-registered-nonprofits` (generated, names the IRS
  exempt-organizations register holds only: its public charities with
  NTEE C34 or a land-trust word, plus the PAD-US non-profit fee owners
  it knows, private foundations and PAD-US placeholders left out; each
  row is scoped to the state that lists it and yields
  `nonprofit_conservation` for NTEE C30, C32, C34 or C36, or for a PAD-US fee
  owner with NTEE group C or D or a conservation word, else
  `nonprofit_other`; it holds the normalized name, the state, the
  category and a source phrase only, and `registered_nonprofits.py`
  rebuilds it); `owner_type` is exempt from the personal-column rule by
  exact name (`NON_PERSONAL_OWNER_ATTRIBUTES`).
- `registered_nonprofits.py` builds that list from the register's
  files and the downloaded PAD-US 4.1 geodatabase (`python -m
  openplaces.io.curator.registered_nonprofits <folder> <posted>`).
  Nothing in the pipeline runs it.
- `formatters.py` — output shaping (`drop_personal_columns`,
  `drop_unregistered_columns`, `round_to_integers`, `order_columns`).
  **Every curate recipe starts its format phase with
  `drop_personal_columns` then `drop_unregistered_columns`**, whatever
  its entity (ruling M33, 2026-11-29); a test over every curate recipe
  pins it, and `Curator` refuses to save a table that still holds a
  personal column (unless the installation keeps them) or an
  unregistered one (`refuse_unpermitted_columns`). Both read columns
  through `openplaces.recipe.attribute_of`. A registered column a
  recipe does not ship leaves through `order_columns`' `drop`.
- `filters.py` — remove records that do not belong in the canonical
  dataset, by value or by numeric threshold (`exclude_by_value`,
  `keep_by_value`, `filter_numeric_at_least`, `exclude_numeric_above`),
  and `normalize_id_column`. A threshold drops rows whose value is
  missing too, because a missing value is never at least the minimum;
  the parcel recipe's 1 m2 floor on `area_ha` relies on every curated
  parcel carrying an area. Links that name a dropped parcel stay in
  their tables (`split_curated_values` warns with a count).
- `transactions.py` — steps for the transaction entity, which **grade and
  flag and never drop**. Since 2026-09-29 the rows arrive from
  `US_transaction-spine-2026` already as the entity: one row per recorded
  sale, indexed by `transaction_id`, with the sale period, the document id
  (the deed behind a row, spelled per source; a part that is empty or all
  zeros names no document, since Florida's roll writes a single space for
  book and page and that once folded 1,333 sales of one county into a single
  "deed"; scoped by record kind, so a deed and the last-sale row citing its
  book and page are never aggregated as one sale of two parcels) and the
  parcel count on every row. `derive_sale_period`, `dedup_transactions`,
  `derive_document_id`, `count_parcels_per_document`,
  `aggregate_multi_parcel_sales` and `assign_transaction_ids` stay
  registered here as wrappers over `io/sale_records.py` for a recipe that
  still lists them; the national recipe does not, and never re-mints an id.
  What a sale conveyed arrives through the spine's link tables, gathered
  by `aggregate_from_entities` at the top of the recipe (the property's
  own values first, since a property is what a sale conveys, then the
  parcel's sums, agreed classes and area filling what no property
  supplied), not through spine columns: since 2026-10-01 a multi-parcel deed's
  row carries no parcel number of its own, so the key-based steps below
  (`collapse_double_closings`, the deed-echo flag, the temporal joins,
  which mark such a row `no_key`) see only single-parcel sales; reaching
  the panel per linked parcel is the next step for the temporal join.
  What runs here: `collapse_double_closings` (compared within
  one record kind) and `flag_sales_matching_other_kind`
  (`sale_matches_deed`: exact equality of parcel, year, month and price, no
  tolerance and no score), and `derive_duplicate_columns`, which
  summarizes the spine's duplicate-sale pair table per row
  (`sale_duplicate_of`, the kept partner; `sale_duplicate_reason`, the
  label by a fixed precedence; `sale_resale_within_window`, a second
  market sale within a month, kept apart so dropping duplicates never
  drops a resale). It reads the pair table and the index only, never a
  gathered value. The two older flags stay unchanged until
  `openplaces-valuation` reads the new columns, then are re-derived from
  the pair table (plans/transaction-sale-deduplication.md, phase 2). `sale_arms_length_confidence` and
  `sale_qualification_group` are graded per state, each in a patch recipe at
  the state's scope inserted right after the national recipe's first
  `derive_indicators` step: Florida from the state's qualification codes
  (labels and the raw two-digit codes alike, because last-sale rows read
  from the parcel layer are undecoded), Wisconsin as the lower of two
  grades, the conveyance type and the relationship the parties themselves
  state on the RETR form (`sale_party_relationship`; about 20% of transfers
  are `Family`), through the `minimum` indicator type and `fill_only`,
  Illinois from the PTAX-203 conditions. A state with no patch leaves both
  columns unwritten.
  `join_temporal_snapshot` is the one as-of join in the repo (the only
  `pd.merge_asof`), attaching **the property as it was when it sold**: a
  hedonic model wants the sale-date values, and where a county renumbered
  its parcels the panel is the only thing that reaches its older sales at
  all (Pasco and Volusia FL went from 0.03 to 0.998 of pre-2017 sales
  carrying a land value). Florida's patch joins on `parcel_id_local` with
  `normalize_key: false`: both sides mint it by one rule per county and era
  (the ranged rows of the id-overrides tables), which is what carries a
  renumbering or a respelling across roll years, and comparing it stripped
  would merge `1|23` with `12|3`. `require_panel` makes it a no-op where a county
  has no roll or **only one vintage**, which is nearly everywhere: Florida's
  DOR roll keeps 24 yearly vintages and the other 104 assessor sources are
  one each. One vintage is deliberately not a panel, since joining a sale to
  the only year on file reads as a temporal match while adding nothing the
  cross-sectional spine did not have. Its `match_type_column` is written on
  **every** row, not only matched ones (`exact`, `backward_fallback`,
  `forward_fallback`, `not_in_panel`, `single_vintage`, `no_panel`,
  `no_sale_date`): a missing value cannot separate "no panel in this county"
  from "the panel does not know this sale", and the two mean different
  things to anyone modeling with it. It tolerates what varies between
  counties rather than failing the curate, since one nationwide recipe names
  one column list and one restriction: a column the roll lacks is skipped
  (Lake FL has no `land_area_sqft`), a `restrict_to` on an absent column
  selects nothing (`sale_vacant` is Florida's word), and a sale with no year
  is set aside as `no_sale_date` because `merge_asof` refuses null keys.
  Its reference may also be a series enrichment (`io/enricher/README.md`),
  read from its long table: the period each row needs is computed by the
  rule the enrichment declared (or `period_rule`) and joined exactly, so
  a pair the enrichment was not asked for stays unmatched instead of
  taking an earlier period some other request asked for; a date before
  the series is `no_period`.
- `roll_changes.py` — `add_roll_changes_after_sale` writes what a roll
  panel and a permit source state around each sale, never a verdict:
  the roll year before the sale, the number of roll years in a window
  after it, and per named roll column its value before the sale and its
  lowest and highest value in the window; with a permit dataset (theme
  `built-permit`), the date and source kind of the first permit after
  the sale. Missing roll years leave cells missing, never 0. A roll is
  dated by `vintage_offset_years` (a Massachusetts fiscal year values
  the property a year before it); a roll year delivered twice keeps the
  release that sorts last (`release_column`). The teardown rule, the
  window a consumer reads and the size of a change that counts belong
  to the consumer (ruling M27b, 2026-11-29).
- `estimators/dwellings_at_sale.py` — `decide_dwellings_at_sale`
  (infer), **the one step that decides a sale's
  `at_sale_n_dwellings`** (ruling D1, 2026-12-10), after the state
  patches' roll joins and before `drop_personal_columns`. First rule
  that holds: stated at the sale (a cell a join stated, kept; the
  roll of the sale's own year, read from the panel at the year the
  joins used; a count on the sale's own record above 0, Wisconsin's
  RETR `n_units`), nothing stood (the sale states vacant land, or its
  year's roll states no count, building or living area on a sale not
  marked improved; 0), built after the sale (today's year built after
  the sale year; empty), changed after the sale (a later roll of the
  panel states another count than today's; empty), no change stated
  (the nearest later roll's count, else today's, marked imputed; the
  Massachusetts patch switches it off until its counts are audited),
  no count. `at_sale_n_dwellings_reason` names the rule on every row.
  Florida's three roll passes no longer carry `n_dwellings`, so no
  cell is written twice. Rule 5 reads only the sale's own property by
  exact key (design limit L25: never another property's count).

Alongside the step modules sit support modules that register no steps of their
own: `occupancy.py` (shared, vocabulary-neutral occupancy helpers),
`provenance.py` (`{col}_source` sidecars), `land_value.py` (land-value
estimation, split out because it is expected to grow), `diagnostics.py`
(cache-written conflict reports), and `validation/` — scoring a curated
classification against hand-labelled points (a package since 2026-09-29:
`linking`, `accuracy`, `reports`, `references`, `context`; every name
re-exported from `openplaces.io.curator.validation`). `validation/linking.py`'s
`link_points_to_entities` links by address first and distance only as a
fallback; because a house and its shed share one address, callers break the
resulting ties with `prefer_column`/`prefer_values` (e.g. rank
`priority_on_parcel == 'primary'` first) rather than letting row order decide.

**Every validation step writes a confusion matrix.** `confusion_matrix` keeps
reference classes as rows and predictions as columns, then `Secondary`,
`Non-residential` (any other asserted class; `(other class)` for a recipe
declaring no residential classes) and `No class`, so no row is dropped and
"said nothing" stays apart from "said something else". NSI and FEMA derived
sources set `keep_unmapped: true`, keeping a raw class their residential-only
class map does not cover instead of scoring it as no prediction;
`accuracy_from_matrix` derives producer's (recall) and consumer's (precision)
accuracy, kappa and the abstention rate, and `score_classification` is
computed from the same matrix. `write_confusion_report` (and
`write_year_agreement_report`, whose "matrix" is one reference row of
exact/within 1/within 5/more than 5 years bins) writes
`{name}_confusion.csv` (long form, pooled plus strata),
`{name}_accuracy.csv` and a JSON sidecar into the delivery's `accuracies/`
folder, refusing any stratum under 10 rows so no cell points at one building.
`ValidationContext.score_sources(linked, out_dir)` writes them for every
survey source; the permit notebooks call the writer directly. Only these
aggregates may leave memory: permit modes per footprint are restricted
row-level data.

`provenance.py` carries one invariant worth knowing before writing any step
that produces a value: **a cell openplaces itself filled must say so, and
how**, in its `{col}_source`, in plain words (maintainer, 2026-11-27):
`imputed from <phrase>` or `imputed from <phrase> (<source>, <detail>, via
<lane>, open values only)`. The phrase names the method; the bracket names
the source where there is one, the peer group a rate was learned on, the
entity the value was carried through, and whether it was learned from open
values only. A source the phrase already says is left out (`imputed from
zip`, not `(zipcodes)`). Every method, its phrase and its one-line
definition are one list, `core.provenance.IMPUTATION_METHODS`
(`describe_imputation_methods` returns label and definition for pages).
`mark_imputed(route, method)` is the only writer of the word: it refuses a
method outside the list and never writes the word alone. A bracket item
that is not a source is a phrase of `core.bracket_phrases.BRACKET_PHRASES`
(`peers by <columns>`, `via <entity>`, `open values only`, ...), each with
its meaning (ruling M35, 2026-11-30): `mark_imputed` refuses any other
`detail`, and `tests/core/test_bracket_phrases.py` checks every phrase the
code and recipes write. Add a phrase there before a step writes it. `is_imputed`,
`read_label` (methods, sources, lanes, open) and `is_carried_through`
(`startswith('parcel')` for both forms) are the readers; never parse a
label yourself. Labels of observed values are unchanged (`fldor`,
`parcel.massgis`, `nsi/fema/parcel`), and `+` still joins whole labels in a
union of rows. Files curated or exported before 2026-11-27 carry the
earlier form (`fldor+imputed`, `<version>+open+imputed`); the readers take
both. The delivery's building imputation writes `imputed from model
(<version>, open values only)`. `record_source(...,
method=)` and `record_sources(..., method=)` write a label; `record_sources`
writes a per-row series, which is what a step carrying an upstream sidecar
forward needs rather than `record_source`'s one-label-per-mask.

| label | method | written by |
|---|---|---|
| `imputed from class` | `class_lookup` | `impute_n_dwellings` |
| `imputed from group value`, `imputed from manual correction` | `group_statistic`, `override` | `impute_from_group_statistic` |
| `imputed from area rate (peers by ...)`, `imputed from value share (peers by ...)`, `imputed from total minus improvement`, `imputed from total minus land` | `area_rate`, `value_share`, `total_minus_*` | `impute_land_value` |
| `imputed from assessed value (<source>)` | `assessed_value` | `impute_market_values_from_assessed` |
| `imputed from account total (<sources>)` | `sum_of_parts` | `divide_account_values` |
| `imputed from different year (fldor)` | `other_year` | `join_temporal_snapshot` |
| `imputed from next year (fldor)` | `next_year` | `take_next_roll_when_built` |
| `imputed from zip` | `place_lookup` | `impute_postal_city` (harmonize) |
| `imputed from <column>`: `imputed from occupancy type` for all three class rules (Secondary below the lot's largest, largest Secondary on a guarded lot, Single-Family share of 2 or more); `imputed from n dwellings overture (address point on another building of the lot)` for a Secondary building beside another building's address points | `column_rule` (with the column read) | `decide_dwellings` |
| `imputed from sale vacant`, `imputed from property type`, `imputed from conveyance type`, `imputed from at sale n buildings` (nothing stood); `imputed from different year (fldor)` (a later roll); `imputed from current value (<source>)` (today's count) | `column_rule`, `other_year`, `current_value` | `decide_dwellings_at_sale` |
| `imputed from model (<version>, open values only)` | `model` | delivery imputation (`io/building_imputation.py`); open to connectors |

A value apportioned from a parcel to its buildings carries the methods of
every estimated lot it drew on (`imputed from area rate (massgis, via
parcel)`). `pick_first_value` carries an `_imputed` column's own sidecar
and raises where it has none.

**The marker means openplaces filled the cell, not that the number is
modeled.** A value read from a dataset keeps that dataset's name even when the
dataset is a model: `nsi` is a FEMA-modeled structure value and stays plain
`nsi`, because the token already names what produced it. So classification
votes are not marked (`nsi`/`keyword`/`classifier` each name the winning
evidence), and neither is apportioning a reference's value across the entities
on it — the parcel's total is a real assessed figure being divided, not a value
invented where none existed. Only estimation of a genuinely missing value
counts.

The hard part is propagation, not the decision: `impute_land_value` knows which
rows it estimated, and the marker has to survive `split_curated_values`
(which crosses parcel → building) to reach the delivered
`structure_value_source`. Both dropped or flattened it before 2026-08-21.

These concern-based modules mirror the processor categories used by related
inventory systems, while remaining native to the openplaces recipe and state
architecture. Value selection, gap-filling, and occupancy inference were
migrated here from the harmonize stage; the harmonized spines are
evidence-only tables (`US_building-spine-2026` holds the structure's
evidence; `US_footprint-spine-2026` is the outline geometry alone, see the
harmonizer README). Curation outputs are
full entity recipes, not sidecar evidence tables.

**Building values are pieces of the parcel's.** `split_curated_values`,
in the building curate, splits a parcel's improvement value among the
footprints of its buildings (one outline per building today) by overlap
area,
or by floor area (outline times measured floors, `floor_weight`) where
every outline on the lot has a height or is under `unmeasured_max_m2`;
a secondary structure's share passes to the lot's other footprints. Land
and total value go to the principal footprints, divided by overlap area.
A parcel that is no principal footprint's largest overlap (a lot of a
townhome row drawn as one outline, a unit lot under a condominium
cluster) divides its land and total among the footprints linked to it
that are neither secondary nor dwelling-suppressed. The values as taxed
are split the same way into columns of their own
(`improvement_value_assessed_parcel`, `land_value_assessed_parcel`,
`total_value_assessed_parcel`, ruling M40b); the step refuses a mapping
that writes one basis into a column named for another, and
`structure_value` stays market only. The footprint curate
carries these values onto the outlines (`aggregate_from_entities`). Building
and footprint sums still fall short of parcel sums, by the parcels with no
footprint or only secondary ones; read regional totals from curated parcels.

**A curate never saves an id column empty that its entity filled.**
`require_filled_ids_kept` notes which `*_id` columns of the harmonized
entity hold a value when the curate loads it, and raises
`EmptiedIdColumnError` before saving if one of them is empty on every
curated row. An all-empty column is written with the Arrow null type and
every downstream curate inherits it silently (the census tract and
block-group ids of 70 Massachusetts towns, 2026-11-05). Dropping the
column is not refused; that is a recipe's explicit choice.

**A unit built with none of an entity reads as having none of it.**
Harmonize leaves a marker for a unit with nothing to build from: a
parquet file at the output's path with no column and no row, whose
footer holds the reason (`ingester.empty_outputs.write_empty_marker`,
read with `io.readers.empty_reason` or, as one sentence,
`io.readers.describe_empty_output`). The curate of it runs no step and
leaves a marker with the entity's reason; an entity table without rows
that records no reason (written before markers) stops the curate with
`UnexplainedEmptySpineError`, naming the harmonize to rerun. Both count
as placeholders (`io.readers.is_placeholder_output`), as the older
tables without rows still do. A later curate
reading it as a reference (`read_curated_reference`, behind
`copy_from_curated_entity`, `split_curated_values` and
`empty_unknown_ids`) gets a frame without rows whose one column is the
id, so every join matches nothing; `get_entities` returns it without
rows, with an empty geometry column when geometry was asked for, and
`export_delivery` pools the region without it. A reference with rows
but no id column still raises, and so does a missing file: the unit
was then not built, which is a different fault from having no rows.

Public entrypoint: `curate(recipe, admin_ids, reprocess, verbose)`.

## Step names

The naming rules are in AGENTS.md ("Step and function names"). This
section serves all three stages that dispatch steps (harmonize, enrich,
curate), since their registry code is shared (`io/steps.py`).

### Renamed steps

A renamed step keeps its old name registered as deprecated
(`_register(..., deprecated=('old_name',))`, recorded in
`io.steps.DEPRECATED_STEP_NAMES`). A recipe that still writes the old
name runs the same function, with one `DeprecatedStepNameWarning` per
name per process, and timers, audit reports and column checks show the
new name. A `pipeline_patch` must spell a step the way its pipeline
does: a patch that names the old step against a pipeline that uses the
new one (or the reverse) stops with a `ValueError`. Logs and plans
written before a rename carry the old name; look it up here.

| old | new | stage | renamed |
|---|---|---|---|
| `reconcile_attributes` | `add_source_evidence` | harmonize | 2026-11-27 |
| `declare_columns` | `add_empty_columns` | curate | 2026-11-27 |
| `suppress_where` | `empty_selected_cells` | curate | 2026-11-27 |
| `reconcile_values` | `pick_first_value` | curate | 2026-11-27 |
| `impute_occupancy_type` | `classify_occupancy_by_source_vote` | curate | 2026-11-27 |
| `link_curated_entity` | `copy_from_curated_entity` | curate | 2026-11-27 |
| `apportion_curated_values` | `split_curated_values` | curate | 2026-11-27 |
| `keep_curated_ids` | `empty_unknown_ids` | curate | 2026-11-27 |
| `cast_integers` | `round_to_integers` | curate | 2026-11-27 |
| `resolve_occupancy` | `override_occupancy_by_keywords` | curate | 2026-11-27 |
| `detect_nfloors` | `detect_n_stories` | enrich | earlier alias, deprecated 2026-11-27 |
| `keep_registered_columns` | `drop_unregistered_columns` | curate | 2026-11-29; lost its personal test (now `drop_personal_columns`) and its `exclude` and `keep` parameters |

### Removed steps

A removed step has no replacement, so its name is not kept: a recipe
that still lists it stops with `Unknown curate step`. Delete the
entry; the table says what it did.

| step | stage | removed | why |
|---|---|---|---|
| `classify_parcel_land_use` | curate | 2026-08-15 | a wrapper over `resolve_by_vote`, which recipes call directly |
| `cast_categoricals` | curate | 2026-11-28 | cast registry categoricals and sidecars to Categorical; changed no value, peak memory, time or file size, since the writer casts them back to text (`plans/cast-categoricals-changes-no-file.md`) |
| `reconcile_land_use` | curate | 2026-12-09 | filled the lot's `land_use_class` by a vote of the cohort's NSI group, NSI and FEMA, and wrote `land_use_class_conflict`; the class is now the assessor's stated use alone, decided by `classify_land_use` (ruling L1, `plans/land-use-class-one-deciding-step.md`) |

### Verbs in use

Leading verbs of current step names and the effect each one names. The
list describes use, it does not close it: a new kind of effect takes a
new verb, and a verb already here is reused for the same effect.

- **add**: create columns or rows that did not exist.
- **copy**: write a value unchanged from one row of another table or
  entity.
- **split**: divide one row's value over several rows, the shares
  adding up to the whole.
- **pick**: choose one of several present values in a row, by a stated
  order.
- **fill**: write only into missing cells.
- **impute**: fill missing cells with an estimate marked `imputed`.
- **empty**: set cells to missing, with their `_source` label.
- **classify**: write a class on every row from evidence, by stated
  rules or votes.
- **decide**: write the final value of a registry column by ordered
  rules; the column's one deciding step (`decide_dwellings`,
  `decide_dwellings_at_sale`).
- **override**: replace a decided value where a reviewed rule or a
  person says otherwise, and label it.
- **measure**: write a measurement of each row's own geometry, with
  the method in its `_source` (`measure_outline_length_and_width`).
- **round**: round values (a value change).
- **cast**: change a column's type, never its values.
- **drop**: remove whole columns by a stated rule
  (`drop_personal_columns`, `drop_unregistered_columns`).
- **record**: write only a cell's `_source` label, never its value
  (`record_classless_reasons`).
- **report**: count and write a unit's report, changing no column
  (`report_lot_value_sharing`, `report_classless_buildings`).

