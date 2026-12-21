<!-- Reference for `openplaces.flow`, moved verbatim from AGENTS.md on
2026-09-28. AGENTS.md's "Maintaining this file" rules apply
here too: depth proportional to surprise, verified against the
current code. -->

# openplaces.flow: reference

## Orchestration (`flow/dag.py`, `workflow/Snakefile`)

`RecipeDAG` derives one job per (stage, recipe, admin unit) from the recipe tree,
plus one terminal **`deliver`** job per delivery region the target recipe
declares (`dag.delivery_nodes`; the older `dag.delivery_node` still returns the
single node when there is exactly one, and raises when there are several).
`deliver` is not a recipe stage -- recipe stages are ranked
(`ingest < harmonize < enrich < curate`) and drive `find_entity_recipe_id`, so a
fifth would ripple into recipe resolution for nothing. It is a node kind this
graph derives, the way `extra_outputs` derives link sidecars from `save_link`.
An image recipe is the opposite case: it is configuration only (its imagery
is fetched in memory during enrichment and never written), so
`dag.writes_nothing` keeps it out of the graph's jobs and out of every
enrich job's inputs, while `exclude_recipe_ids` still prunes it through the
`image_recipe` edge. Until 2026-09-23 it got an ingest job whose output no
run could produce.

**The graph depends on the user's own config in one place.** A recipe
entry marked `optional: true` (the parcel geospine's land-value region
link, ruling M41) adds no edge unless its `output_column` is in the
installation's `optional_geographies` (`recipe.is_switched_on`, the
test the harmonizer step applies too). So two installations can derive
different graphs from one recipe tree, and switching the column on makes
the geospine jobs depend on the region layer, which reads as their
staleness until they rerun. A step with `enabled: false` adds no edge
either.

Scope decides whether each runs: an unscoped run builds and ships every declared
region, a run naming a region (or covering every member of it) ships that one,
and a narrower debug run stops at curate so a one-county rebuild cannot
overwrite a shipped regional file. `--config deliver=true|false` overrides
either way, `true` still limited to the regions the run touches.

A delivery's inputs are its members' curated files and, for a region the
recipe imputes building attributes for (`share: delivery: impute:`), the
inputs the imputation reads and no curate step names: the price index, the
`census_recipe` and `gazetteer_recipe` tables and each member's
`location_recipe` enrichment. These are added to the
graph before its closure, so their own upstreams get jobs too. A team twin
reuses its public region's imputation, so its delivery depends on the
public delivery instead.

A **`validate`** job follows each delivery, one per shipped region whose
recipe lists notebooks for it (`validation: notebooks:`, each naming the
reference it scores; `ground_truth` or a sidecar `references:` key resolves to
a region). It shares the delivery's recipe, unit and region, so `node_key`
adds the stage as a fourth part. `run_stage validate <recipe> <region>`
executes the notebooks with `jupyter nbconvert --execute`, passing arguments
through `OPENPLACES_NOTEBOOK_ARGS` (read in each notebook's test-arguments
cell), writes executed copies to the cache `_logs/validate/` tree, runs
`docs/_ext/generate_validation_tables.py`, and records a
`{recipe}_validation-run.json` manifest as its output. It follows `deliver`'s
scope; `--config validate=false|true` overrides it.

**A new source reaches built spines only through `stale_inputs`.** The
profiles rerun on mtime only, and Snakemake then reruns a job whose output
exists only when an input is newer; an input that does not exist yet is not
looked at, so its producer is never scheduled. Adding a source recipe for
units whose spines were built planned none of its ingests until the spines
were deleted by hand (2026-10-19, Cundinamarca's cadastre over the Andes).
`rule all` therefore lists `dag.stale_inputs()` beside `dag.target_paths()`:
every input of a built job that another job produces and that is not on disk.
The producers run, their outputs are newer than the consumers', and exactly
those consumers rerun. A consumed intermediate (absent, with a cleanup
receipt) is not returned, since `input_paths` already drops it for a job
whose output exists.

**A delivery refuses curated files older than their inputs**
(`io/delivery/freshness.py`, with this package's `flow/freshness.py` as
its command line). A spine rebuilt in one run leaves the
consumers another run built from it in place, older than the spine,
and an export that did not look shipped them: transaction curates
linked to a property spine that had since been fixed reached the
valuation lane this way (2026-10). The check sits below the
orchestrator so that `export_delivery` runs it itself; `run_stage
deliver` and `region_verify` pass it the region's graph
(`freshness.delivery_graph`), and `--allow-stale` overrides it in both.
**The check honors the run's excluded and held recipes**: the graph is
built with the run's `exclude_recipe_ids` (a job's own, else the local
profile's `defaults.yaml`; `--exclude-recipe-ids` names them).

**An enrich job whose source is excluded or held is no job at all**
(`dag.adds_left_out_source`, listed in `dag.left_out`), even though
the curation names the enrich recipe directly, and its output is no
consumer's declared input. An enrich recipe adds one source's evidence;
without the source it has nothing to refresh. Before this the graph
kept the job with only the excluded edge dropped, so the placeslab
lane's evidence (`US_parcel_parcel-placeslab-fmv2026`, its ingest
excluded by the local profile) reran on every parcel spine rebuild and
marked Fairfax, Arlington and Alexandria stale in washington-dc
(2026-10-24). The curate step still runs: `merge_enrichments` merges
the evidence file if one is on disk and skips the recipe otherwise,
as it does for an excluded ingest. The rule covers enrich jobs only; a
harmonize job reading an excluded source among others is kept.
**A source that lists the units it covers gets no job for any other.** A
recipe with a `recipe_id`-form `process_by.admin_id_crosswalk` (a sidecar
of the units the source carries, such as PASDA's 38 Pennsylvania
counties) is scheduled only for a unit that sidecar names
(`RecipeDAG._crosswalk_covers`, reading the same list the ingester does
through `crosswalk_coverage`). US-PA-HU, which has county recipes of its
own, used to get a PASDA ingest that raised and stopped the run, so it
needed a hand exclusion. A property spine or a dwelling ingest with no
rows for a unit needs no rule: the harmonizer leaves a marker at the
output's path (no column, no row, the reason in its footer; see the
harmonizer README), which counts as built like any output file, and
whose digest a job record compares like any other.
`out_of_date(dag)` lists every job whose existing
output is older than an existing input, then every job built from such
an output. It differs from `plan()` in one way: a missing output does
not mark its consumers, because an absent file may be a held recipe, an
opt-in lane or a consumed intermediate, and `plan()` reports Lake
County, FL's whole transaction graph as "upstream scheduled" behind the
held Shovels ingest. `region_verify` fails a region with any such job
unless `--allow-stale` is passed, and fails a unit whose
`--input-layer` does not load, naming the layer and the error;
`python -m openplaces.flow.freshness RECIPE --region REGION` (or admin
ids) runs the check alone, before fitting on a bundle.
Measured 2026-10-24 on US-MA-SOM: 5 of 50 built footprint jobs out of
date, the parcel spine older than the new MA DOR sales ingest.

**A staging recipe's ingest is one job for all its units**
(`ingest_<recipe>_batch` in the Snakefile, for recipes that stage a
shared archive), and **the profiles keep a failed job's outputs**
(`keep-incomplete`, `rerun-incomplete`; `flow/submit.py` passes both
flags when it runs without a profile). Snakemake otherwise deletes every
output of a failed job, so one failing unit removed the whole recipe's
good files. What a failed batch leaves is whole, because
`io.tables.to_parquet` writes under a temporary name
(`<name>.parquet.tmp-<pid>`, which no `*.parquet` glob matches) and moves
the file into place, retrying for about 10 s while Dropbox or a reader
holds the target. Snakemake does not mark those kept files as
incomplete: a downstream job that needs only a good unit runs on it, and
the batch reruns when something needs a missing unit (tested 2026-10-17
on a two-unit batch). An attribute file and its `_geo` sidecar are moved
one after the other, so the pair is close to, not exactly, atomic. A
script that calls `snakemake` directly, without a profile, should pass
`--keep-incomplete --rerun-incomplete` too.

**A batch's outputs are flagged `update()`, `_geo` sidecars included.**
`keep-incomplete` acts only after a failure; before any job runs,
Snakemake deletes the job's existing outputs. The batch owns every
unit's file, so one missing unit deleted every other unit's attribute
file, and a batch that then failed left the sidecars without them (685
OBM and Microsoft units on 2026-10-27). An `update()` output is kept,
backed up under `.snakemake`, and restored, together with its sidecar,
when the job fails (tested with Snakemake 9.23.1 on a three-unit batch
failing after its first unit).

**A batch holds only the units that need ingesting.** When the plan is
built, `flow.dag.needs_rerun` checks each unit's own files the way the
mtime trigger would (an output or input missing, an input newer than the
oldest output), and only those units become the batch's outputs and
arguments. Snakemake decides per job, so a batch of every unit, rerun
for one of them, rewrote all of them and reran every consumer of every
unit. An up-to-date unit is declared by no rule, and Snakemake reads its
files as it reads any source's. A unit whose input another job of the
same run rewrites is ingested by the next run.

**A job's memory reservation is its own measured peak**
(`flow/memory.py`), not a flat value per stage. `mem_mb` comes from the
first that applies, times 1.2 plus 512 MB:

1. the peak this machine measured for the job, scaled up if its inputs
   have grown since;
2. this machine's envelope for its family (same stage and recipe, at
   least 5 measured units): a line of peak against input bytes (`_geo`
   sidecars counted) that covers every measured unit;
3. the seed envelope for the family in `workflow/profiles/mem_seed.csv`,
   in git, fitted on the maintainer's Windows machine (US-FL waves of
   2026-10-19/20);
4. the flat `profiles/scc/mem_lookup.csv` value (a recipe or unit row
   there is a floor under any of the above).

Under 2 and 3, a job whose input is larger than any unit the envelope
was fitted on gets the whole `--resources mem_mb` cap, so it runs alone.
Snakemake evaluates the callable when the job is ready, so its inputs
are on disk, and lowers a request above the cap to the cap.

**Peaks are platform-specific, so the measured table is per machine.**
On Windows the benchmark's `max_vms` is committed memory (what the
low-memory kill counts, about 10% above the resident set); on Linux
`max_rss` is the resident set and `max_vms` an address space that can
be far larger. The table lives outside git at
`<logs>/mem/mem_measured.csv` (`--config mem_table=<csv>` points a run
elsewhere), and each machine refreshes its own after a wave with
`python -m openplaces.flow.memory refresh`; a row only grows, so delete
it to forget a peak. The input size it pairs with a peak is the
`<rule>.input_mb` file the Snakefile writes beside the benchmark, also
in a dry run (it is used only when the benchmark is newer). `python -m
openplaces.flow.memory seed --scope <admin id>` refits the seed from a
local table. The cluster starts from the seed. A job within 3 GB per
thread runs on any node with one slot per thread; a larger one requests
its memory as omp slots of 8 GB on nodes with at least 8 GB per core
(`profiles/scc/qsub_submit.sh`), because the SCC reads `mem_per_core` as
a node selector, not a reservation. With no run cap
there, a job above its family's range keeps the envelope, up to
`OPENPLACES_SCC_MAX_SLOTS` slots (default 16), and is retried with twice
the memory if it fails. `flow.submit` runs its dry-run gate with the same
profile as the run. Under `--yes` it reuses a successful dry run stored
in the last 12 hours for the same profile contents, config and targets
(`--dry-run-only` produces one), because building a wave's job graph
takes minutes and an unattended run would otherwise build it twice.

**On the SCC, short jobs of one family share a cluster job.** Each
per-unit rule carries `group: <stage>_<recipe id>` (`dag.group_name`;
deliver, validate, global and batched ingest jobs carry none), and
`profiles/scc/config.yaml` sets `group-components` per family, sized to
about 10 to 15 minutes of median wall time (measured 2026-11-02 on the
267-unit rerun: most jobs ran under a minute, and queue wait dominated).
A family the profile does not list is submitted one job per unit, and a
local run ignores groups: Snakemake drops `group:` under local
execution (a dry run still lists each job as a group of one).
**The profile's `cores: 1` is what keeps a group's request
near one job's.** Snakemake packs a group's jobs into layers that fit
`--cores` (`GroupResources.basic_layered` in `snakemake/resources.py`);
with no `--cores` all of them form one layer, so the group requested
the sum of their `mem_mb` and threads, and ran them at once under
`--cores all`. With 1 each job is a layer: the group requests its
largest job's `mem_mb`, one thread and the sum of the runtimes, and its
jobs run one after another (`--cores 1` is passed to the group job; the
submitting process ignores `--cores` on a cluster). The summed runtime
is a sum of stage ceilings, so `qsub_submit.sh` caps a group's h_rt at
12 hours (`OPENPLACES_SCC_MAX_GROUP_RUNTIME_MIN`); it recognizes a
group by `{rule}`, which Snakemake gives as `GROUP`. A group starts
when all its jobs are ready and fails as a whole: its retry reruns
every job in it (with `--force`), each at twice its memory. Its
jobfinished/jobfailed markers are per group job, while metadata and
kept outputs stay per job, since the submitting process postprocesses
each job of a group as it would an ungrouped one.

**Snakemake does not see a change to openplaces code.** Every rule runs
the same `python -m openplaces.flow.run_stage ...` command, and the
profiles rerun on mtime only, so a job whose code a merge changed keeps
its old output unless the run forces it. When a run starts (in
`onstart`, where Snakemake's force settings are known; not in a dry
run), the Snakefile prints a summary of `flow/code_staleness.py`'s report: the jobs the run
keeps whose output footer records a commit (`path.git_commit`, the
checkout's HEAD at write time) that differs from the working tree in a
file the job depends on. That is its stage's import closure (static,
function-level imports and step modules loaded by name included), data
files beside those modules, and its recipe, patch recipes and their
sidecars. A registry (`core/attribute_registry.csv`) change counts
only when a changed row names a column of the job's output or inputs;
for an ingest, whose raw source no table records, any change counts.
The registry's needs-register columns (`time_class`, `scope`, `need`)
are read by no step and never count.
`python -m openplaces.flow.code_staleness RECIPE [units]` prints the
full list (`--jobs` one rule per line); `--config code_report=false`
skips it at launch. It reports and never reruns: the person running
the wave decides what to force.

**A code change is cleared by a sample rerun, never assumed
harmless.** `--verify N` reruns N units of each listed (stage, recipe)
group, spread over output size, in place, through `run_stage
--reprocess --keep-if-equal`: every parquet write that produces the
same table as the file in place keeps that file and its mtime. The
same table means the same columns, values and footer, apart from the
footer keys that describe the run: a link sidecar whose rows match
but whose fingerprint of its inputs is new replaces the file. A group
whose samples all write the same tables again is recorded in
`<logs>/code_cleared.csv`, and its other units built by the same code
leave the report, unless a dependency changed after the verified
commit or the change is a recipe the samples do not share (a county
patch). A sample that came out different has been rebuilt; force the
rest of its group. Groups with uncommitted changes and enrich recipes
that run an image model are not sampled. `--reprocess` matters here:
without it, a harmonize job restores its attribute checkpoint, whose
fingerprint covers step configs and inputs but not code, and a
geospine reloads its own link sidecars on the same terms, so a rerun
after a code change can reproduce what the old code computed. For the
same reason the Snakefile runs every harmonize job with `--reprocess`.

**A branch is checked by rerunning a panel of units, not by reading
its diff** (`flow/panel.py`, `python -m openplaces.flow.panel`).
`workflow/panel.yaml` names the units, in a `fast` tier (the merge
condition) and a `full` tier (before a delivery, fast units included),
the curate recipes whose graphs are rerun, and a closed list of
traits, each written down with the count that showed it on a stored
build; a test requires a fast unit for every trait. `plan` runs
nothing: per unit, the jobs a check would rerun and which of their
outputs are missing here or were not built by the base's code
(`--pretend-changed PATH` adds files to the changed set, to try the
selection), how many jobs `baseline` would run, and each ingest file
those jobs read that is not on this machine: the panel never ingests,
so such a unit has to be ingested first. An ingest that exists but was
written under an older schema is found only by the job that reads it. `baseline`, on main, reruns in place every harmonize,
enrich and curate job of the tier whose output is missing, older than
an input or built by code that changed since (the staleness report's
test), and every job downstream of one; `--all` reruns every job. Each
job's wall time, the peak resident memory of its process tree (psutil,
sampled every half second) and its rows replace its earlier row in
`<logs>/panel/baseline.csv`. `check`, on the branch, takes the files
changed between the merge base of `--base` (default main) and the
working tree, uncommitted and untracked ones under `src/` included,
and per unit picks the jobs whose dependencies meet them, as the
staleness report computes them but with no sample-rerun clearing, and
everything downstream of those. An affected ingest is listed, not rerun
(it may download), unless `--ingest`; an image-model enrich job never
reruns. The jobs run in build order through `run_stage --reprocess
--keep-if-equal`, with `PYTHONPATH` set to the checkout's `src/`, so
the branch's code runs whatever is installed.
**A unit whose baseline is stale is not checked.** When a job to rerun
has no commit in its output's footer, or one that differs from
the merge base in a file the job depends on (a registry row only where
it names a column of the job's tables), the counts would mix the
branch's change with older ones: the check skips the unit, says so,
and exits 1. Run `panel baseline` on main first. A baseline job whose
table came out the same keeps its file, and with it the footer's older
commit and its mtime, so `baseline.csv` records each output's stamp
after the run: while the file still has that stamp, the row's commit
and the time the run ended stand for the footer's commit and the
file's mtime, in `check` and in the next `baseline`. A job whose output
does not exist on this machine (a transaction curate in a unit with no
transaction source) is left out with its consumers and named in the
summary, and the unit's other jobs are checked; a `baseline` job that
fails holds back only the jobs downstream of it.
**The baseline is brought up to date after every push to main, before
any branch is checked.** A merge that changes code a job depends on
leaves that job's baseline stale for every later check. After a push,
run `panel plan --tier fast` on main; where it lists jobs, run `panel
baseline --tier fast` (without `--all`) on main. `check` never builds
the baseline: it runs the branch's code, so its outputs are not main's.
A branch cut before a fix to the panel itself is checked on a local
merge: merge it into main without pushing, run `panel check --tier
fast --base origin/main` in that checkout, and push only when the
check and the test suite pass. A check's summary names the main commit
it ran against.
**Every file a rerun may rewrite is copied first and copied back with
its mtime.** Before a unit runs, each declared output and every file
beside it whose name starts with the output's stem and an underscore
(geometry sidecars, the link sidecars a geospine reloads, the
harmonizer's `_checkpoint.parquet`, an enrich step's `_crosswalk`, and
the enrich outputs filed beside a spine) goes to
`<logs>/panel/<run>/backup/<unit>/`, with a `manifest.json` of the
originals. After the jobs, failed or not, each rewritten file is
compared with its copy: column digests first (`io.tables.file_digests`),
then, for each column whose digest differs, the changed cells
(`io.steps._compare`), rows aligned on the column pandas stored as the
index where it is unique (every column is compared when that key
changed), by position otherwise; added and removed columns and rows
are counted. The copies then go back, unless `--keep`, so the data
root holds main's outputs and no downstream job reads as stale. A
file in those folders that changed and had no copy is listed in the
report and left as it is. `changes.csv` (unit, stage, recipe, table,
column, change, n_rows, n_total) and `timing.csv` (per job, with the
baseline's time) go to `<logs>/panel/<run>/`; the printed summary
gives the changed columns per unit and, per stage, the total time
against the baseline's for the same jobs, flagged above 5% (flagged,
never failed). `check` exits 1 when a job failed, a unit's baseline
was stale, or, with `--expect PATTERN ...` (shell patterns on the
column, or `recipe:column`), a changed column matches no pattern.
**One `baseline` or `check` at a time per logs folder**: both hold
`<logs>/panel/panel.lock`, taken over only from a process that no
longer runs, because two checks would restore over each other. Each
unit is rerun on its own, so a job two units share runs once for each.
A heavy local run takes a machine slot first (the coordination
`slots.py`); the panel does not take one itself.
**`baseline --audit` takes the census of what steps do outside their
declarations.** Each job runs through `run_stage --audit`, which runs
the harmonize, enrich or curate pipeline in audit mode
(`audit_steps=True`, `io.steps.StepAudit`; an enrich recipe with
`series` runs without it, with a note) and leaves its step report in
the unit's logs folder. The panel takes the reports each job wrote
(told from older ones by their stamps) and writes
`<logs>/panel/<run>/audit.csv`: per unit, job, step and column, the
kind, `undeclared_change` (the step added, changed, removed or retyped
a column its `writes` and `drops` do not cover; `step_declares` false
marks a step that declares nothing) or `missing_declared_input` (a
column in the step's `reads` that none of the stage's tables held when
the step started, and the step ran on), with `count` (times reported,
once per run of a step a pipeline repeats per year) and `n_rows`
(cells changed). Reads are not checked before any table exists (the
first harmonize steps read their source), and `reads_from` columns,
which live in another recipe's table, are not checked. The printed
summary ranks the steps per kind. Audit mode hashes every column after
each step, so its times go to the run folder's `timing.csv` and
`baseline.csv` is left as it was; with outputs that are current, only
`--all` runs any job. Off, audit mode costs nothing: no audit object
exists and run_stage passes the stage no argument.

**A job whose inputs and code are unchanged exits without running.**
The mtime trigger reruns every consumer of a rewritten file, though
most read none of the columns that changed. A harmonize, enrich or
curate job run by the Snakefile therefore records, when it succeeds,
the commit it ran at, the content digest of each column it read from
each file, and its outputs' digests (`flow/job_record.py`, in
`<logs>/job_records/`). Next time, it exits at once, and Snakemake
touches its outputs, when the run does not force it, its outputs still
hold what it wrote, every column it read holds the same values, and no
file its code depends on changed since that commit (the report's test,
sample-rerun clearings included). Digests come from the table footers
(`io.tables` records one per column on every write, and those of a
`_geo` sidecar in its attribute file's footer); a file without them is
digested when compared. Reads through `io.tables` are logged by
column. A read that goes straight to pyarrow counts as reading the
whole file, as does a declared input never seen read, and a file that
is not parquet is compared by its bytes. Each errs toward running.
Their outputs are therefore `update()`: Snakemake keeps them for the
job to judge, backs them up, and restores them if the job fails. The
Snakefile writes each unit's declared files, and which jobs the run
forces, to `<logs>/job_io/<unit>.json` in `onstart`: the force
settings are attached to the workflow only after the Snakefile is
parsed, and a job on a cluster node parses it again without them.
Ingests always run.

**The record is the only skip of a job it runs.** Curate and enrich
stop on an existing output unless told otherwise, and an `update()`
output is no longer deleted before the job, so `run_stage` passes
curate `reprocess` and enrich `rerun_covered` (`RERUN_EXISTING`). A
job that the record ran and that rewrote none of its existing outputs
fails (`require_outputs_written`, compared by file mtime and size)
rather than being recorded as current. Without both, every rerun of an
existing curate or enrich output from 2026-11-01 was a no-op recorded
as current: 70 Massachusetts towns kept parcels curated on 2026-11-02,
with empty census tract and block-group ids, through the 2026-11-05
wave, though their spines had since been rebuilt with the ids filled.

**Each output says how its stage ran, and that never counts as a
change.** Ingest, harmonize, enrich and curate pass a run record to
`save_parquet` (`io.steps.RowTrail`): stage, recipe, unit, version and
commit, a digest of the resolved recipe, and the rows the main table
held after each step, rows read first. It sits in the footer under
`openplaces:run_record` (read with `readers.run_record`, printed with
`python -m openplaces.flow.run_record <path>`), and is one of the
footer keys `file_digests` leaves out of `METADATA`, so a job record
compares a rewritten table by what it holds, not by the run that
wrote it. A step that changes the row count prints one line, at every
verbosity.

**A footprint geospine depends on its neighbors' footprint ingests.** It
reconciles buildings crossing the unit line (harmonizer README,
`spine.py`), so the graph adds, for each touching unit, the ingest jobs
`io.harmonizer.neighbors.neighbor_inputs` names: the sources both the unit
and the neighbor read, each with its own patches, less the step's
`exclude_sources`, from recipes and admin polygons only. A one-unit run therefore plans more jobs; measured 2026-10-18 on
US-MA-SOM: 15 more (OBM, Microsoft and MassGIS for 5 neighbors).
`OPENPLACES_NEIGHBOR_READS=0` in the environment of the `snakemake` call
drops the edges and the reads together for a debug run, and the geospine's
sidecar fingerprints record it, so a later full run rebuilds it.
