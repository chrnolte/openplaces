"""Rerun a panel of units on a branch and count the cells that changed.

A branch that changes openplaces code or a recipe is rerun on a small
set of units before it is merged. `workflow/panel.yaml` names the units,
the curate recipes whose graphs are rerun (the targets), and the traits
each unit is in the panel for, in two tiers: `fast` (the merge
condition) and `full` (before a delivery; the fast units included).

Three commands:

- `plan` runs nothing. Per unit, it lists the jobs a check would rerun
  and which of their stored outputs were not built by the base's code
  (a stale baseline) or do not exist on this machine.
- `baseline` runs on main. It reruns in place every harmonize, enrich
  and curate job of the tier whose output is missing, older than an
  input, or built by code that has changed since (`--all`: every job),
  and records wall time, peak memory and rows per job in
  `<logs>/panel/baseline.csv`. With `--audit`, each job runs in audit
  mode (`run_stage --audit`), and every step that changed a column
  outside its declared `writes`, or ran without a column it declares in
  `reads`, is written to `<logs>/panel/<run>/audit.csv`; the times then
  go to that folder's `timing.csv`, not to `baseline.csv`.
- `check` runs on the branch. The changed files are those between the
  merge base of `--base` and HEAD and the working tree, uncommitted and
  untracked files under src/ included. Per unit, the jobs whose
  dependencies meet them (`code_staleness`'s import closure, recipe,
  patches and sidecars; a registry edit counts only where a changed row
  names a column the job touches) and every job downstream of them
  rerun in build order through `run_stage --reprocess --keep-if-equal`.
  Every file beside an output that shares its name (attribute file,
  geometry and link sidecars, the attribute checkpoint, an enrich
  step's crosswalk) is copied first, and copied back with its mtime
  afterwards, unless `--keep`. Each rewritten file is compared with its
  copy, column by column.

A check stops a unit whose rerun jobs have an output that was not built
by the base's code in the files the job depends on: the counts would
then mix the branch's change with older ones. Run `baseline` on main
first. A job whose output does not exist on this machine is left out
with its consumers and named in the summary; the unit's other jobs are
checked. An affected ingest is reported and not rerun
(it may download) unless `--ingest`; an enrich recipe that runs an
image model is never rerun. Each unit is rerun on its own: a job two
units share runs once for each.

One `baseline` or `check` at a time per logs folder: both take a lock
file in `<logs>/panel/`, since two checks would restore over each
other.

Usage::

    python -m openplaces.flow.panel plan [--tier fast] [--base main]
        [--ingest] [--pretend-changed PATH ...]
    python -m openplaces.flow.panel baseline [--tier fast] [--all] [--audit]
    python -m openplaces.flow.panel check [--tier fast] [--base main]
        [--expect PATTERN ...] [--keep] [--ingest]

The exit status of `check` is 1 when a job failed, a unit had a stale
baseline, or (with `--expect`) a changed column matches no pattern;
`baseline` exits 1 when a job failed; `plan` exits 0.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import yaml

from openplaces.core.constants import RECIPE_STAGES
from openplaces.core.schema import AdminId
from openplaces.flow import code_staleness as cs
from openplaces.flow.dag import STAGES, StageNode, node_key, rule_name

PANEL_FILE = 'workflow/panel.yaml'
TIERS = ('fast', 'full')
RERUN_STAGES = ('harmonize', 'enrich', 'curate')
# A stage whose total time on the tier exceeds the baseline's by more
# than this share is flagged in the summary (never failed).
SLOWER = 0.05
LOCK_NAME = 'panel.lock'
BASELINE_NAME = 'baseline.csv'
CHANGE_COLUMNS = (
    'unit',
    'stage',
    'recipe',
    'table',
    'column',
    'change',
    'n_rows',
    'n_total',
)
TIMING_COLUMNS = (
    'unit',
    'stage',
    'recipe',
    'admin_id',
    'wall_s',
    'peak_mb',
    'rows',
    'returncode',
    'baseline_wall_s',
    'baseline_peak_mb',
)
BASELINE_COLUMNS = (
    'unit',
    'stage',
    'recipe',
    'admin_id',
    'wall_s',
    'peak_mb',
    'rows',
    'returncode',
    'commit',
    'date',
    # The output's stamp after the run and the time the run ended:
    # while the stamp holds, `commit` built or confirmed the file
    # (`find_verified_run`).
    'output_mtime_ns',
    'output_size',
    'verified_ns',
)
AUDIT_NAME = 'audit.csv'
AUDIT_COLUMNS = (
    'unit',
    'stage',
    'recipe',
    'admin_id',
    'step',
    'column',
    'kind',
    'count',
    'n_rows',
    'step_declares',
)
# The two kinds of audit.csv rows: a step changed a column outside its
# declared writes, or ran on without a column it declares in reads.
UNDECLARED_CHANGE = 'undeclared_change'
MISSING_DECLARED_INPUT = 'missing_declared_input'
# The timer name each stage's StepAudit gives its report file.
AUDIT_STAGE_NAMES = {
    'harmonize': 'Harmonizer',
    'enrich': 'Enricher',
    'curate': 'Curator',
}
# Pseudo column names in changes.csv for a change to the row set and
# to a file that is not parquet.
ROWS = '(rows)'
BYTES = '(bytes)'
# find_baseline_problem's answer for an output that does not exist.
MISSING = 'missing here'


def panel_path() -> Path:
    """The panel definition in this checkout."""
    return cs.repo_root() / PANEL_FILE


def load_panel(path=None) -> dict:
    """Read and check the panel definition.

    Parameters
    ----------
    path : path-like, optional
        The YAML file; default `panel_path()`.

    Returns
    -------
    dict
        Keys `targets` (curate recipe ids), `traits` (name to
        description) and `units` (each with `admin_id`, `tier` and
        `traits`).

    Raises
    ------
    ValueError
        When a key is missing, a tier is not 'fast' or 'full', a unit
        names a trait the list does not hold, a unit id does not parse
        as an admin id, or a unit is listed twice.
    """
    path = Path(path or panel_path())
    panel = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    targets = panel.get('targets') or []
    traits = panel.get('traits') or {}
    units = panel.get('units') or []
    if not targets or not units:
        raise ValueError(f'{path}: needs targets and units')
    seen = set()
    for unit in units:
        admin_id = str(unit.get('admin_id', ''))
        if str(AdminId(admin_id)) != admin_id:
            raise ValueError(f'{path}: {admin_id!r} is not an admin id')
        if admin_id in seen:
            raise ValueError(f'{path}: {admin_id} is listed twice')
        seen.add(admin_id)
        if unit.get('tier') not in TIERS:
            raise ValueError(f'{path}: {admin_id} has tier {unit.get("tier")!r}')
        unknown = set(unit.get('traits') or ()) - set(traits)
        if unknown:
            raise ValueError(f'{path}: {admin_id} names unknown traits {unknown}')
        unit['traits'] = list(unit.get('traits') or ())
    return {'targets': list(targets), 'traits': dict(traits), 'units': units}


def select_units(panel: dict, tier: str) -> list[str]:
    """Admin ids of a tier: the fast units, or every unit for 'full'."""
    if tier not in TIERS:
        raise ValueError(f'unknown tier {tier!r}')
    return [
        u['admin_id'] for u in panel['units'] if tier == 'full' or u['tier'] == tier
    ]


@dataclass
class UnitGraph:
    """The recipe-stage jobs of one unit's target graphs, in build order.

    Parameters
    ----------
    admin_id : str
        The unit.
    jobs : list of StageNode
        Ingest, harmonize, enrich and curate jobs, each once, upstream
        before downstream.
    edges : set of tuple
        (upstream key, consumer key) pairs among *jobs* (`node_key`).
    dags : dict
        Node key to the `RecipeDAG` that holds the job, which resolves
        its paths.
    errors : list of str
        Targets whose graph could not be built for the unit.
    """

    admin_id: str
    jobs: list[StageNode]
    edges: set[tuple]
    dags: dict
    errors: list[str] = field(default_factory=list)

    def _dag(self, node):
        return self.dags[node_key(node)]

    def output(self, node) -> Path:
        """A job's primary output."""
        return Path(
            self._dag(node).output_path(node.stage, node.recipe_id, node.admin_id)
        )

    def outputs(self, node) -> list[Path]:
        """A job's declared outputs and the geometry sidecars beside them."""
        row = {
            'stage': node.stage,
            'recipe_id': node.recipe_id,
            'admin_id': node.admin_id,
        }
        return cs._job_outputs(self._dag(node), row)

    def inputs(self, node) -> list[Path]:
        """A job's declared inputs."""
        dag = self._dag(node)
        return [
            Path(p) for p in dag.input_paths(node.stage, node.recipe_id, node.admin_id)
        ]

    def runs_image_model(self, node) -> bool:
        """Whether a job is an enrich recipe that runs an image model."""
        recipe = self._dag(node)._recipe(node.recipe_id)
        return 'image_recipe' in json.dumps(recipe, default=str)


def build_unit_graph(targets, admin_id, exclude_recipe_ids=(), make_dag=None):
    """Combine the target recipes' graphs for one unit.

    Parameters
    ----------
    targets : iterable of str
        Curate recipe ids.
    admin_id : str
        The unit.
    exclude_recipe_ids : iterable of str
        Passed to each graph, as a run excludes them.
    make_dag : callable, optional
        `RecipeDAG`, replaceable in tests.

    Returns
    -------
    UnitGraph
    """
    if make_dag is None:
        from openplaces.flow.dag import RecipeDAG as make_dag
    nodes, dags, edges, errors = {}, {}, set(), []
    for target in targets:
        try:
            dag = make_dag(
                target,
                admin_ids=[admin_id],
                exclude_recipe_ids=set(exclude_recipe_ids) or None,
                deliver=False,
                validate=False,
            )
        except Exception as exc:  # noqa: BLE001 - reported, other targets go on
            errors.append(f'{target}: {type(exc).__name__}: {exc}')
            continue
        for node in dag.nodes():
            if node.stage in RECIPE_STAGES and node_key(node) not in nodes:
                nodes[node_key(node)] = node
                dags[node_key(node)] = dag
        edges.update(dag._edges)
    edges = {(a, b) for a, b in edges if a in nodes and b in nodes}
    return UnitGraph(admin_id, _build_order(nodes, edges), edges, dags, errors)


def _build_order(nodes: dict, edges: set) -> list[StageNode]:
    """Jobs upstream first; ties by stage, then recipe and unit."""
    rank = {stage: i for i, stage in enumerate(STAGES)}

    def order(key):
        node = nodes[key]
        return (rank[node.stage], node.recipe_id, node.admin_id or '')

    upstream = defaultdict(set)
    consumers = defaultdict(set)
    for a, b in edges:
        upstream[b].add(a)
        consumers[a].add(b)
    ready = sorted((k for k in nodes if not upstream[k]), key=order)
    done, result = set(), []
    while ready:
        key = ready.pop(0)
        done.add(key)
        result.append(nodes[key])
        for consumer in consumers[key]:
            if consumer not in done and upstream[consumer] <= done:
                if consumer not in ready:
                    ready.append(consumer)
        ready.sort(key=order)
    # A cycle would leave jobs behind; keep them, by stage.
    result += sorted(
        (nodes[k] for k in nodes if k not in done), key=lambda n: order(node_key(n))
    )
    return result


def _git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(
        ['git', '-C', str(cs.repo_root()), *args],
        capture_output=True,
        text=True,
        encoding='utf-8',
        check=False,
    )


def find_changed_files(base: str, pretend=()) -> tuple[str, frozenset[str]]:
    """The merge base with *base*, and the files under src/ changed since.

    Parameters
    ----------
    base : str
        The branch the check compares against.
    pretend : iterable of str
        Repository-relative paths to count as changed as well
        (`plan --pretend-changed`, for trying the selection out).

    Returns
    -------
    tuple
        The merge-base commit and the changed paths (posix, relative to
        the repository), uncommitted and untracked files included.

    Raises
    ------
    SystemExit
        When git cannot find the merge base.
    """
    result = _git('merge-base', base, 'HEAD')
    if result.returncode != 0:
        raise SystemExit(f'git merge-base {base} HEAD failed: {result.stderr.strip()}')
    merge_base = result.stdout.strip()
    changed = set(cs.changed_since(merge_base) or ())
    untracked = _git('ls-files', '--others', '--exclude-standard', '--', 'src')
    if untracked.returncode == 0:
        changed.update(line for line in untracked.stdout.splitlines() if line)
    changed.update(Path(p).as_posix() for p in pretend)
    return merge_base, frozenset(changed)


def find_job_hits(node, changed, base_commit, tables) -> tuple[str, ...]:
    """Changed files that a job's output depends on.

    The registry counts only when a row changed since *base_commit*
    names a column of *tables* (for an ingest, always), as in
    `code_staleness.job_changes`. Unlike that function, no sample-rerun
    clearing applies: the panel reruns what the branch touches.

    Parameters
    ----------
    node : StageNode
        The job.
    changed : frozenset of str
        Changed repository-relative paths.
    base_commit : str
        The merge base.
    tables : iterable of path-like
        The job's output and inputs.

    Returns
    -------
    tuple of str
        Sorted paths; empty when the job is not affected.
    """
    code, recipes = cs._dependencies(node.stage, node.recipe_id, node.admin_id)
    hits = set(changed & (code | recipes))
    if cs.REGISTRY in hits and node.stage != 'ingest':
        names = cs.registry_changes(base_commit)
        if names is not None and not cs._tables_touch(tables, names):
            hits.discard(cs.REGISTRY)
    return tuple(sorted(hits))


def select_jobs(graph: UnitGraph, hits: dict, ingest=False) -> dict:
    """The jobs a check reruns for one unit, and those it leaves out.

    Parameters
    ----------
    graph : UnitGraph
        The unit's jobs.
    hits : dict
        Node key to the changed files the job depends on.
    ingest : bool
        Rerun an affected ingest too.

    Returns
    -------
    dict
        `run`: jobs in build order (the affected ones and everything
        downstream of them); `ingest`: ingests not rerun, the affected
        ones and those downstream of an affected job; `image`:
        image-model enrich jobs not rerun.
    """
    skipped_ingest, image = [], []
    seeds = set()
    for node in graph.jobs:
        key = node_key(node)
        if not hits.get(key):
            continue
        if node.stage == 'ingest' and not ingest:
            skipped_ingest.append(node)
        elif node.stage == 'enrich' and graph.runs_image_model(node):
            image.append(node)
        else:
            seeds.add(key)
    closure = set(seeds)
    grew = True
    while grew:
        grew = False
        for upstream, consumer in graph.edges:
            if upstream in closure and consumer not in closure:
                closure.add(consumer)
                grew = True
    run = []
    for node in graph.jobs:
        if node_key(node) not in closure:
            continue
        if node.stage == 'enrich' and graph.runs_image_model(node):
            if node not in image:
                image.append(node)
            continue
        if node.stage == 'ingest' and not ingest:
            # An ingest that reads a rerun job's output (one cut to the
            # unit's boundary, say). A baseline never builds an ingest,
            # so there is nothing to compare it with: it is reported,
            # and its consumers still run, on the ingest as it stands.
            if node not in skipped_ingest:
                skipped_ingest.append(node)
            continue
        run.append(node)
    return {'run': run, 'ingest': skipped_ingest, 'image': image}


def _close_downstream(graph: UnitGraph, keys) -> set:
    """*keys* and the key of every job downstream of one of them."""
    closure = set(keys)
    grew = True
    while grew:
        grew = False
        for upstream, consumer in graph.edges:
            if upstream in closure and consumer not in closure:
                closure.add(consumer)
                grew = True
    return closure


def _same_commit(a: str, b: str) -> bool:
    return a.startswith(b) or b.startswith(a)


def _registry_names(a: str, b: str) -> frozenset[str] | None:
    """Registry attributes that differ between two commits, or None."""
    texts = []
    for commit in (a, b):
        result = _git('show', f'{commit}:{cs.REGISTRY}')
        if result.returncode != 0:
            return None
        texts.append(result.stdout)
    old, new = cs._registry_rows(texts[0]), cs._registry_rows(texts[1])
    if old is None or new is None or old[0] != new[0]:
        return None
    return frozenset(
        n for n in old[1].keys() | new[1].keys() if old[1].get(n) != new[1].get(n)
    )


def find_verified_run(graph: UnitGraph, node, baseline_rows) -> tuple[str, int] | None:
    """The `baseline` run that last built or confirmed a job's output.

    A job reruns under keep-if-equal, so an output the newer code
    writes again unchanged keeps its file, and with it the footer's
    older commit and its older mtime. Read alone, both would call the
    output out of date after every baseline. The baseline row records
    the output's stamp after the run: while the file still has that
    stamp, the row's commit stands for the footer's, and the time the
    run ended for the file's mtime.

    Parameters
    ----------
    graph : UnitGraph
        The unit's jobs.
    node : StageNode
        The job.
    baseline_rows : dict or None
        `read_baseline`'s rows.

    Returns
    -------
    tuple or None
        (commit, time the run ended in ns); None without a row, for a
        failed run, a row without a stamp, or a file changed since.
    """
    key = (node.stage, node.recipe_id, node.admin_id or '')
    row = (baseline_rows or {}).get(key)
    if not row or str(row.get('returncode')) != '0' or not row.get('commit'):
        return None
    try:
        recorded = (int(row['output_mtime_ns']), int(row['output_size']))
        verified = int(row['verified_ns'])
    except (KeyError, TypeError, ValueError):
        return None
    if _stamp(graph.output(node)) != recorded:
        return None
    return str(row['commit']), verified


def find_baseline_problem(
    graph: UnitGraph, node, base_commit: str, baseline_rows=None
) -> str | None:
    """Why a job's stored output is no baseline for the check, or None.

    The output must exist and have been built by code that agrees with
    *base_commit* in every file the job depends on (a registry row
    counts only where it names a column of the job's tables). The
    commit is the footer's, or that of the `baseline` run that
    confirmed the file since (`find_verified_run`).

    Parameters
    ----------
    graph : UnitGraph
        The unit's jobs.
    node : StageNode
        The job.
    base_commit : str
        The merge base the check compares against.
    baseline_rows : dict, optional
        `read_baseline`'s rows.

    Returns
    -------
    str or None
        'missing here', 'no commit recorded', 'commit unknown to git' or
        'built by other code: <files>'; None for a usable baseline.
    """
    output = graph.output(node)
    if not output.exists():
        return MISSING
    verified = find_verified_run(graph, node, baseline_rows)
    commit = verified[0] if verified else cs.built_commit(output)
    if commit is None:
        return 'no commit recorded'
    if _same_commit(commit, base_commit):
        return None
    diff = cs._diff(commit, base_commit)
    if diff is None:
        return 'commit unknown to git'
    stale = set(diff & cs.job_dependencies(node.stage, node.recipe_id, node.admin_id))
    if cs.REGISTRY in stale and node.stage != 'ingest':
        names = _registry_names(commit, base_commit)
        tables = [output, *graph.inputs(node)]
        if names is not None and not cs._tables_touch(tables, names):
            stale.discard(cs.REGISTRY)
    if not stale:
        return None
    shown = ', '.join(sorted(p.removeprefix('src/openplaces/') for p in stale)[:3])
    more = f' and {len(stale) - 3} more' if len(stale) > 3 else ''
    return f'built by other code ({commit}): {shown}{more}'


def _stamp(path) -> tuple[int, int] | None:
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


def find_watched_files(graph: UnitGraph, jobs) -> list[Path]:
    """Every existing file a rerun of *jobs* may rewrite.

    That is each declared output and every file beside it whose name
    starts with its stem: geometry sidecars, link sidecars a geospine
    reuses (`<stem>_<recipe>.parquet`), the harmonizer's attribute
    checkpoint (`<stem>_checkpoint.parquet`) and an enrich step's
    crosswalk (`<stem>_crosswalk.parquet`). The stem also matches the
    enrich outputs filed beside a spine; copying them costs only disk.
    """
    found = {}
    for node in jobs:
        for output in graph.outputs(node):
            output = Path(output)
            if not output.parent.is_dir():
                continue
            for path in output.parent.iterdir():
                if (
                    path.is_file()
                    and path.name.startswith((output.stem + '_', output.stem + '.'))
                    and '.tmp-' not in path.name
                    and not path.name.endswith('.panel-restore')
                ):
                    found[path] = None
    return sorted(found)


def _stamp_dirs(paths) -> dict[Path, tuple]:
    """Stamps of every file in the folders of *paths*."""
    stamps = {}
    for folder in {Path(p).parent for p in paths}:
        if folder.is_dir():
            for path in folder.iterdir():
                if path.is_file() and '.tmp-' not in path.name:
                    stamps[path] = _stamp(path)
    return stamps


def back_up_files(paths, backup_dir: Path) -> list[dict]:
    """Copy each file, with its mtime, under *backup_dir*.

    Files of one folder are copied into one numbered subfolder, so a
    geometry sidecar's copy sits beside its attribute file's copy and
    its footer digests stay readable. A `manifest.json` lists the
    originals, for a restore by hand after a crash.

    Returns
    -------
    list of dict
        One per file: path, backup, mtime_ns, size.
    """
    backup_dir = Path(backup_dir)
    folders: dict[Path, Path] = {}
    entries = []
    for path in paths:
        path = Path(path)
        stamp = _stamp(path)
        if stamp is None:
            continue
        folder = folders.setdefault(path.parent, backup_dir / str(len(folders)))
        folder.mkdir(parents=True, exist_ok=True)
        copy = folder / path.name
        shutil.copy2(path, copy)
        os.utime(copy, ns=(stamp[0], stamp[0]))
        entries.append(
            {'path': path, 'backup': copy, 'mtime_ns': stamp[0], 'size': stamp[1]}
        )
    manifest = [
        {k: str(v) if isinstance(v, Path) else v for k, v in entry.items()}
        for entry in entries
    ]
    backup_dir.mkdir(parents=True, exist_ok=True)
    (backup_dir / 'manifest.json').write_text(
        json.dumps(manifest, indent=1), encoding='utf-8'
    )
    return entries


def is_rewritten(entry: dict) -> bool:
    """Whether a backed-up file was rewritten or removed since its copy."""
    return _stamp(entry['path']) != (entry['mtime_ns'], entry['size'])


def restore_files(entries) -> list[Path]:
    """Copy back every rewritten file and set its mtime as it was.

    Returns
    -------
    list of Path
        The files restored.
    """
    restored = []
    for entry in entries:
        if not is_rewritten(entry):
            continue
        path = Path(entry['path'])
        temp = path.with_name(f'{path.name}.panel-restore')
        shutil.copy2(entry['backup'], temp)
        os.replace(temp, path)
        os.utime(path, ns=(entry['mtime_ns'], entry['mtime_ns']))
        restored.append(path)
    return restored


def _row_key(path: Path) -> str | None:
    """The column pandas stored as a table's index, if exactly one."""
    import pyarrow.parquet as pq

    try:
        pandas_meta = pq.read_schema(path).pandas_metadata or {}
    except Exception:  # noqa: BLE001 - no key, rows align by position
        return None
    index = [c for c in pandas_meta.get('index_columns', []) if isinstance(c, str)]
    return index[0] if len(index) == 1 else None


def _read_columns(path: Path, columns, key):
    import pyarrow.parquet as pq

    names = set(pq.read_schema(path).names)
    wanted = [
        c for c in dict.fromkeys([*([key] if key else []), *columns]) if c in names
    ]
    frame = pq.read_table(path, columns=wanted).to_pandas(ignore_metadata=True)
    if key and key in frame.columns and frame[key].is_unique:
        frame = frame.set_index(key)
    return frame


def count_changes(before: Path, after: Path) -> tuple[list[tuple], int]:
    """Changed columns and cells between a backup and its rewrite.

    Column digests are compared first (`io.tables.file_digests`, read
    from the footer where the write recorded them); only the columns
    whose digest differs, and added and removed ones, are read. Rows are
    aligned on the column pandas stored as the table's index where it is
    unique in both, else by position (`io.steps._compare`).

    Parameters
    ----------
    before, after : Path
        The backup and the rewritten file.

    Returns
    -------
    tuple
        (column, change, n_rows) entries, `change` one of 'changed',
        'added', 'removed', 'dtype', 'rows' (column `(rows)`), 'order'
        (same values, other row order) or 'bytes' (a file that is not
        parquet, column `(bytes)`); and the rewritten table's row count.
    """
    from openplaces.io.steps import _compare, _snapshot
    from openplaces.io.tables import METADATA, SCHEMA, file_digests

    before, after = Path(before), Path(after)
    if after.suffix != '.parquet':
        same = before.read_bytes() == after.read_bytes()
        return ([] if same else [(BYTES, 'bytes', 0)]), 0
    import pyarrow.parquet as pq

    n_total = pq.read_metadata(after).num_rows
    old = {k: v for k, v in file_digests(before).items() if k not in (SCHEMA, METADATA)}
    new = {k: v for k, v in file_digests(after).items() if k not in (SCHEMA, METADATA)}
    columns = [c for c in new if c not in old or old[c] != new[c]]
    columns += [c for c in old if c not in new]
    if not columns:
        return [], n_total
    differing = set(columns)
    key = _row_key(after) or _row_key(before)
    if key in columns and key in old and key in new:
        # A changed key is a change of the row set, which the
        # alignment reports. Rows then pair up differently than by
        # position, so a column whose digest agrees can still differ
        # on a row: every column is compared.
        columns = [c for c in dict.fromkeys([*new, *old]) if c != key]
    frames = [_read_columns(p, columns, key) for p in (before, after)]
    if not columns:
        # Only the key differed: compare the row sets alone.
        frames = [f.iloc[:, :0] for f in frames]
    changes = []
    for column, change, n_rows in _compare(_snapshot(frames[0]), _snapshot(frames[1])):
        changes.append((column or ROWS, change, int(n_rows)))
    reported = {c for c, _, _ in changes}
    changes += [(c, 'order', 0) for c in differing if c not in reported and c != key]
    return changes, n_total


def match_expected(column: str, recipe: str, patterns) -> bool:
    """Whether a changed column matches one of the `--expect` patterns.

    A pattern (shell-style, as `fnmatch`) matches the column name, or
    `<recipe>:<column>` to name one recipe's column only.
    """
    return any(
        fnmatch.fnmatchcase(column, p) or fnmatch.fnmatchcase(f'{recipe}:{column}', p)
        for p in patterns
    )


def _tree_rss(process) -> int:
    import psutil

    total = 0
    for proc in [process, *process.children(recursive=True)]:
        try:
            total += proc.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return total


def run_measured(cmd, env=None):
    """Run *cmd* and sample the resident memory of its process tree.

    The tree is sampled every half second, so a peak shorter than that
    can be missed.

    Returns
    -------
    SimpleNamespace
        `returncode`, and `peak_mb`, the largest sum of resident set
        sizes seen.
    """
    import psutil

    process = subprocess.Popen(cmd, env=env)
    peak = 0
    try:
        root = psutil.Process(process.pid)
    except psutil.NoSuchProcess:
        root = None
    while True:
        if root is not None:
            try:
                peak = max(peak, _tree_rss(root))
            except psutil.NoSuchProcess:
                pass
        try:
            process.wait(timeout=0.5)
            break
        except subprocess.TimeoutExpired:
            continue
    return SimpleNamespace(returncode=process.returncode, peak_mb=peak / 2**20)


def job_command(node, exclude_recipe_ids=(), audit=False) -> list[str]:
    """The `run_stage` call that reruns a job in place.

    With *audit*, the job runs in audit mode (`run_stage --audit`).
    """
    exclude = ','.join(sorted(exclude_recipe_ids))
    return [
        sys.executable,
        '-m',
        'openplaces.flow.run_stage',
        node.stage,
        node.recipe_id,
        *([node.admin_id] if node.admin_id else []),
        '--reprocess',
        '--keep-if-equal',
        *(['--exclude-recipe-ids', exclude] if exclude else []),
        *(['--audit'] if audit else []),
    ]


def stamp_audit_reports(node) -> dict[Path, tuple]:
    """Stamps of the step audit reports in a job's logs folder.

    A job in audit mode writes `<admin id>_<Stage>_audit_<timestamp>.csv`
    into its unit's logs folder (`io.steps.StepAudit.finish`). Taken before
    the job runs, these stamps tell its own reports from older ones
    (`find_audit_reports`); a stamp, not the clock, so a file system
    whose times are coarser than `time.time_ns` cannot hide a report
    or pass an old one.

    Parameters
    ----------
    node : StageNode
        The job.

    Returns
    -------
    dict
        Path to (mtime_ns, size); empty for a stage without audit mode.
    """
    from openplaces.path import logs_path

    stage_name = AUDIT_STAGE_NAMES.get(node.stage)
    if stage_name is None:
        return {}
    # The pattern is built by the call that names the report
    # (StepAudit.finish), with a wildcard for its timestamp: logs_path
    # puts the admin id in front of the file name, so a pattern written
    # here by hand matched no report.
    pattern = Path(
        logs_path(node.admin_id or None, filename=f'{stage_name}_audit_*.csv')
    )
    if not pattern.parent.is_dir():
        return {}
    return {
        path: stamp
        for path in pattern.parent.glob(pattern.name)
        if (stamp := _stamp(path)) is not None
    }


def find_audit_reports(node, before: dict) -> list[Path]:
    """The step audit reports a job wrote, oldest first.

    Those whose stamp is new or differs from *before*
    (`stamp_audit_reports` before the job ran). A report another
    process writes there for the same stage meanwhile would be taken
    too: audit runs belong to the panel, which holds its lock.

    Parameters
    ----------
    node : StageNode
        The job.
    before : dict
        The stamps taken before the job ran.

    Returns
    -------
    list of Path
    """
    after = stamp_audit_reports(node)
    found = [(s, p) for p, s in after.items() if before.get(p) != s]
    return [path for _, path in sorted(found)]


def summarize_audit(reports, unit: str, node) -> list[dict]:
    """A job's audit reports as `audit.csv` rows.

    A report row counts as an undeclared change where the step added,
    changed, removed or retyped a column its declaration does not
    cover (`declared` 'no'); a step that declares nothing reports
    every change so, and `step_declares` tells those apart. A report
    row with change `io.steps.MISSING_READ` counts as a missing
    declared input. Rows are summed per step, column and kind: `count`
    is how many times the step reported it (a step a pipeline runs
    once per year reports once per run), `n_rows` the cells changed.

    Parameters
    ----------
    reports : iterable of DataFrame
        The job's step audit reports (`io.steps.AUDIT_COLUMNS`).
    unit : str
        The panel unit the job ran for.
    node : StageNode
        The job.

    Returns
    -------
    list of dict
        Keyed by `AUDIT_COLUMNS`, sorted by kind, step and column.
    """
    from openplaces.io.steps import MISSING_READ

    totals: dict[tuple, list] = {}
    for report in reports:
        for row in report.to_dict('records'):
            if row.get('recipe') not in (None, node.recipe_id):
                continue
            change = row.get('change')
            if change == MISSING_READ:
                kind = MISSING_DECLARED_INPUT
            elif change != 'rows' and row.get('declared') == 'no':
                kind = UNDECLARED_CHANGE
            else:
                continue
            declares = str(row.get('step_declares')).lower() == 'true'
            column = '' if _is_empty(row.get('column')) else str(row['column'])
            key = (kind, str(row.get('step')), column, declares)
            held = totals.setdefault(key, [0, 0])
            held[0] += 1
            n_rows = row.get('n_rows')
            held[1] += 0 if _is_empty(n_rows) else int(n_rows)
    return [
        {
            'unit': unit,
            'stage': node.stage,
            'recipe': node.recipe_id,
            'admin_id': node.admin_id or '',
            'step': step,
            'column': column,
            'kind': kind,
            'count': count,
            'n_rows': n_rows,
            'step_declares': declares,
        }
        for (kind, step, column, declares), (count, n_rows) in sorted(totals.items())
    ]


def _is_empty(value) -> bool:
    """Whether a value read from a CSV report is empty (None or NaN)."""
    return value is None or (isinstance(value, float) and value != value)


def _job_env() -> dict:
    # The job runs this checkout's code, whatever the environment has
    # installed: the branch is what is being checked.
    paths = [str(cs.SOURCE_ROOT), os.environ.get('PYTHONPATH', '')]
    return {**os.environ, 'PYTHONPATH': os.pathsep.join(p for p in paths if p)}


def run_job(graph, node, run, exclude_recipe_ids=(), audit=False) -> dict:
    """Rerun one job and time it.

    Returns
    -------
    dict
        stage, recipe, admin_id, wall_s, peak_mb (None when *run* does
        not measure it), rows (of the primary output after the run) and
        returncode; with *audit*, also `audit_reports`, the step audit
        reports the job wrote (`find_audit_reports`).
    """
    import pyarrow.parquet as pq

    reports_before = stamp_audit_reports(node) if audit else {}
    started = time.perf_counter()
    result = run(job_command(node, exclude_recipe_ids, audit), env=_job_env())
    wall = time.perf_counter() - started
    peak = getattr(result, 'peak_mb', None)
    try:
        rows = pq.read_metadata(graph.output(node)).num_rows
    except Exception:  # noqa: BLE001 - not parquet, or not written
        rows = None
    stamp = _stamp(graph.output(node))
    row = {
        'output_mtime_ns': stamp[0] if stamp else '',
        'output_size': stamp[1] if stamp else '',
        'verified_ns': time.time_ns(),
        'stage': node.stage,
        'recipe': node.recipe_id,
        'admin_id': node.admin_id or '',
        'wall_s': round(wall, 2),
        'peak_mb': round(peak) if peak is not None else None,
        'rows': rows,
        'returncode': result.returncode,
    }
    if audit:
        row['audit_reports'] = find_audit_reports(node, reports_before)
    return row


def panel_dir() -> Path:
    """`<logs>/panel`, where the panel writes its lock and reports."""
    from openplaces.config import cfg

    return Path(cfg.get_dir('logs')) / 'panel'


@contextmanager
def hold_lock(directory: Path):
    """Hold the panel's lock file for the duration of the block.

    A lock left by a process that no longer runs is taken over.

    Raises
    ------
    SystemExit
        When another running process holds it.
    """
    import psutil

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / LOCK_NAME
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                holder = json.loads(path.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                holder = {}
            pid = holder.get('pid')
            if isinstance(pid, int) and psutil.pid_exists(pid):
                raise SystemExit(
                    f'Another panel run holds {path} (pid {pid}, '
                    f'{holder.get("command")}, since {holder.get("started")}).'
                ) from None
            path.unlink(missing_ok=True)
    else:
        raise SystemExit(f'Could not take {path}.')
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        json.dump(
            {
                'pid': os.getpid(),
                'command': ' '.join(sys.argv[1:2]),
                'started': datetime.now().isoformat(timespec='seconds'),
            },
            f,
        )
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def read_baseline(path: Path) -> dict[tuple, dict]:
    """Baseline rows by (stage, recipe, admin_id)."""
    if not path.exists():
        return {}
    with open(path, newline='', encoding='utf-8') as f:
        return {(r['stage'], r['recipe'], r['admin_id']): r for r in csv.DictReader(f)}


def _write_csv(path: Path, columns, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def _hits_by_key(graph, changed, base_commit) -> dict:
    hits = {}
    for node in graph.jobs:
        code, recipes = cs._dependencies(node.stage, node.recipe_id, node.admin_id)
        if not changed & (code | recipes):
            continue
        tables = [graph.output(node), *graph.inputs(node)]
        hits[node_key(node)] = find_job_hits(node, changed, base_commit, tables)
    return hits


def _unit_graphs(targets, units, make_dag=None):
    from openplaces.flow.freshness import default_exclude_recipe_ids

    exclude = default_exclude_recipe_ids()
    for admin_id in units:
        yield build_unit_graph(targets, admin_id, exclude, make_dag), exclude


def plan(tier='fast', base='main', pretend=(), ingest=False, make_dag=None) -> dict:
    """What a check would rerun per unit, without running anything.

    Returns
    -------
    dict
        `merge_base`, `changed` (the changed files) and `units`, one
        dict per unit: admin_id, built (any target output exists here),
        jobs (the graph's size), run, ingest and image (from
        `select_jobs`), problems (job rule to `find_baseline_problem`'s
        answer), errors (targets whose graph failed), baseline_jobs
        (how many jobs `baseline` would run) and missing_ingests
        (`find_missing_ingests` for those jobs).
    """
    panel = load_panel()
    merge_base, changed = find_changed_files(base, pretend)
    units = select_units(panel, tier)
    baseline_rows = read_baseline(panel_dir() / BASELINE_NAME)
    rows = []
    for graph, _ in _unit_graphs(panel['targets'], units, make_dag):
        hits = _hits_by_key(graph, changed, merge_base)
        chosen = select_jobs(graph, hits, ingest=ingest)
        targets = [n for n in graph.jobs if n.recipe_id in panel['targets']]
        problems = {}
        for node in chosen['run']:
            problem = find_baseline_problem(graph, node, merge_base, baseline_rows)
            if problem:
                problems[rule_name(node)] = problem
        baseline_jobs = _baseline_jobs(graph, False, baseline_rows)
        rows.append(
            {
                'admin_id': graph.admin_id,
                'built': any(graph.output(n).exists() for n in targets),
                'jobs': len(graph.jobs),
                'errors': graph.errors,
                'problems': problems,
                'baseline_jobs': len(baseline_jobs),
                'missing_ingests': find_missing_ingests(graph, baseline_jobs),
                **chosen,
            }
        )
    return {'merge_base': merge_base, 'changed': changed, 'units': rows}


def find_missing_ingests(graph: UnitGraph, jobs) -> list[tuple[str, Path]]:
    """Ingest files *jobs* read that are not on this machine.

    `baseline` and `check` never ingest (an ingest may download), so a
    job reading such a file fails. Only files an ingest job of the
    unit's graph writes are listed: another missing input may be a held
    recipe or an opt-in lane, which the reading job handles. An ingest
    that exists but was written by an older schema is not detected
    here; the job that reads it says so when it runs.

    Returns
    -------
    list of tuple
        (ingest rule, missing path), each path once, sorted.
    """
    produced = {}
    for node in graph.jobs:
        if node.stage == 'ingest':
            for output in graph.outputs(node):
                produced[Path(output)] = rule_name(node)
    missing = {}
    for node in jobs:
        for path in graph.inputs(node):
            if path in produced and not path.exists():
                missing[path] = produced[path]
    return sorted((rule, path) for path, rule in missing.items())


def format_plan(result: dict) -> str:
    """The plan as text."""
    units = result['units']
    changed = sorted(result['changed'])
    lines = [f'Merge base {result["merge_base"][:12]}; {len(changed)} changed files.']
    lines += [f'  {p}' for p in changed[:10]]
    if len(changed) > 10:
        lines.append(f'  and {len(changed) - 10} more')
    for unit in units:
        built = 'built here' if unit['built'] else 'not built here'
        lines.append(
            f'{unit["admin_id"]}: {built}; {unit["jobs"]} jobs, '
            f'{len(unit["run"])} to rerun'
        )
        for error in unit['errors']:
            lines.append(f'  graph failed: {error}')
        for node in unit['run']:
            problem = unit['problems'].get(rule_name(node))
            lines.append(f'  {rule_name(node)}' + (f'  [{problem}]' if problem else ''))
        for node in unit['ingest']:
            lines.append(f'  affected ingest, not rerun: {rule_name(node)}')
        for node in unit['image']:
            lines.append(f'  image model, not rerun: {rule_name(node)}')
        if unit['problems']:
            lines.append(
                f'  {len(unit["problems"])} baseline problems: run `panel '
                'baseline` on main'
            )
        if unit.get('baseline_jobs'):
            lines.append(f'  `panel baseline` would run {unit["baseline_jobs"]} jobs')
        for rule, path in unit.get('missing_ingests', ()):
            lines.append(f'  ingest missing here ({rule}): {path}')
        if unit.get('missing_ingests'):
            lines.append('  ingest these first: the panel never ingests')
    return '\n'.join(lines)


def baseline(
    tier='fast', everything=False, run=run_measured, make_dag=None, audit=False
) -> int:
    """Rerun the tier's out-of-date jobs on this checkout and time them.

    A harmonize, enrich or curate job reruns when its output is missing,
    older than an input, or built by code that changed since in a file
    it depends on (`code_staleness.job_changes`), and so does every job
    downstream of one that reruns; *everything* reruns every job.
    Image-model enrich jobs never rerun. Each job's row replaces its
    earlier one in `<logs>/panel/baseline.csv`.

    With *audit*, every job runs in audit mode (`run_stage --audit`),
    and the steps' undeclared changes and missing declared inputs are
    written to `<logs>/panel/<run>/audit.csv` (`summarize_audit`) and
    summed up in the printout. Audit mode hashes every column after
    each step, so its times are no speed baseline: they go to
    `<run>/timing.csv`, and `baseline.csv` is left as it was. Use it
    with *everything*, or a current tier runs no job.

    Returns
    -------
    int
        1 when a job failed, else 0.
    """
    from openplaces.config import cfg
    from openplaces.path import git_commit

    branch = _git('rev-parse', '--abbrev-ref', 'HEAD').stdout.strip()
    if branch != 'main':
        print(f'Warning: the baseline is meant for main; this checkout is on {branch}.')
    panel = load_panel()
    directory = panel_dir()
    path = directory / BASELINE_NAME
    commit = git_commit(cfg.code_root) or ''
    failed = False
    run_dir = directory / f'{datetime.now():%Y%m%d-%H%M%S}-baseline-audit'
    audit_rows, audit_timing = [], []
    with hold_lock(directory):
        rows = read_baseline(path)
        for graph, exclude in _unit_graphs(
            panel['targets'], select_units(panel, tier), make_dag
        ):
            for error in graph.errors:
                print(f'{graph.admin_id}: graph failed: {error}')
            jobs = _baseline_jobs(graph, everything, rows)
            print(f'{graph.admin_id}: {len(jobs)} jobs to run')
            blocked: set = set()
            for node in jobs:
                if node_key(node) in blocked:
                    print(f'  {rule_name(node)}: not run, an upstream job failed')
                    continue
                row = run_job(graph, node, run, exclude, audit=audit)
                row.update(
                    unit=graph.admin_id, commit=commit, date=datetime.now().date()
                )
                if audit:
                    reports = [_read_report(p) for p in row.pop('audit_reports')]
                    found = summarize_audit(reports, graph.admin_id, node)
                    audit_rows += found
                    audit_timing.append(row)
                    print(
                        f'  {rule_name(node)}: {row["wall_s"]} s, '
                        f'rc {row["returncode"]}, {len(reports)} audit reports, '
                        f'{len(found)} findings'
                    )
                else:
                    rows[(row['stage'], row['recipe'], row['admin_id'])] = row
                    print(
                        f'  {rule_name(node)}: {row["wall_s"]} s, '
                        f'rc {row["returncode"]}'
                    )
                if row['returncode'] != 0:
                    # The unit's other jobs still run: one target that
                    # cannot be built must not hold the others back.
                    failed = True
                    blocked |= _close_downstream(graph, {node_key(node)})
            if not audit:
                _write_csv(path, BASELINE_COLUMNS, rows.values())
    if audit:
        _write_csv(run_dir / 'timing.csv', TIMING_COLUMNS, audit_timing)
        _write_csv(run_dir / AUDIT_NAME, AUDIT_COLUMNS, audit_rows)
        print(format_audit_summary(audit_rows, run_dir / AUDIT_NAME))
        print(f'{BASELINE_NAME} not updated: audit-mode times are no baseline.')
    else:
        print(f'Baseline: {path}')
    return 1 if failed else 0


def _read_report(path: Path):
    import pandas as pd

    return pd.read_csv(path, keep_default_na=False, na_values=[''])


def format_audit_summary(rows, path, top=10) -> str:
    """The printed summary of an audit run.

    Per kind, the number of findings and of (step, column) pairs, then
    the *top* steps by findings, each with its stage, how many units
    report it and whether it declares its columns at all.
    """
    lines = [f'Panel audit: {path}']
    if not rows:
        lines.append('No undeclared change and no missing declared input.')
        return '\n'.join(lines)
    for kind in (UNDECLARED_CHANGE, MISSING_DECLARED_INPUT):
        found = [r for r in rows if r['kind'] == kind]
        pairs = {(r['step'], r['column']) for r in found}
        lines.append(f'{kind}: {len(found)} rows, {len(pairs)} step and column pairs')
        by_step = defaultdict(list)
        for r in found:
            by_step[(r['stage'], r['step'], r['step_declares'])].append(r)
        ranked = sorted(by_step.items(), key=lambda kv: (-len(kv[1]), kv[0][1]))
        for (stage, step, declares), hits in ranked[:top]:
            units = len({r['unit'] for r in hits})
            columns = sorted({r['column'] for r in hits})
            shown = ', '.join(columns[:4]) + (' ...' if len(columns) > 4 else '')
            note = '' if declares else ', declares nothing'
            lines.append(
                f'  {stage} {step}: {len(hits)} rows in {units} units{note}: {shown}'
            )
        if len(ranked) > top:
            lines.append(f'  and {len(ranked) - top} more steps')
    return '\n'.join(lines)


def _baseline_jobs(
    graph: UnitGraph, everything: bool, baseline_rows=None
) -> list[StageNode]:
    chosen = set()
    for node in graph.jobs:
        if node.stage not in RERUN_STAGES:
            continue
        if everything:
            chosen.add(node_key(node))
            continue
        output = graph.output(node)
        built = _stamp(output)
        inputs = graph.inputs(node)
        # A baseline run that confirmed the file stands for its mtime
        # and its footer's commit (`find_verified_run`).
        verified = find_verified_run(graph, node, baseline_rows)
        built_ns = None if built is None else built[0]
        if built_ns is not None and verified:
            built_ns = max(built_ns, verified[1])
        if built_ns is None or any(
            (s := _stamp(p)) is not None and s[0] > built_ns for p in inputs
        ):
            chosen.add(node_key(node))
            continue
        commit = verified[0] if verified else cs.built_commit(output)
        if commit is None:
            chosen.add(node_key(node))
            continue
        changes = cs.job_changes(
            node.stage, node.recipe_id, node.admin_id, commit, [output, *inputs]
        )
        if changes is None or changes:
            chosen.add(node_key(node))
    grew = True
    while grew:
        grew = False
        for upstream, consumer in graph.edges:
            if upstream in chosen and consumer not in chosen:
                chosen.add(consumer)
                grew = True
    return [
        n
        for n in graph.jobs
        if node_key(n) in chosen
        and n.stage in RERUN_STAGES
        and not (n.stage == 'enrich' and graph.runs_image_model(n))
    ]


def check_unit(graph, jobs, backup_dir, run, exclude_recipe_ids=(), keep=False) -> dict:
    """Back up, rerun, compare and restore one unit's jobs.

    Parameters
    ----------
    graph : UnitGraph
        The unit's jobs.
    jobs : list of StageNode
        The jobs to rerun, in build order.
    backup_dir : Path
        Where the unit's copies go.
    run : callable
        Takes the command and `env=`, returns an object with
        `returncode` (and `peak_mb` if it measures memory).
    exclude_recipe_ids : iterable of str
        Passed to each job.
    keep : bool
        Leave the rewritten files in place.

    Returns
    -------
    dict
        `timing` and `changes` rows, `failed` (a job's rule or None),
        `unbacked` (files rewritten or added that had no copy) and
        `restored` (files copied back).
    """
    watched = find_watched_files(graph, jobs)
    outputs = [p for n in jobs for p in graph.outputs(n)]
    folders_before = _stamp_dirs([*watched, *outputs])
    entries = back_up_files(watched, backup_dir)
    owner = {}
    for node in jobs:
        for output in graph.outputs(node):
            owner[Path(output).stem] = node
    timing, changes, failed, restored = [], [], None, []
    try:
        for node in jobs:
            row = run_job(graph, node, run, exclude_recipe_ids)
            row['unit'] = graph.admin_id
            timing.append(row)
            if row['returncode'] != 0:
                failed = rule_name(node)
                break
        for entry in entries:
            if not is_rewritten(entry):
                continue
            path = Path(entry['path'])
            node = _owner_of(path, owner)
            base = {
                'unit': graph.admin_id,
                'stage': node.stage if node else '',
                'recipe': node.recipe_id if node else '',
                'table': path.name,
            }
            if not path.exists():
                changes.append({**base, 'column': '', 'change': 'deleted'})
                continue
            try:
                found, n_total = count_changes(entry['backup'], path)
            except Exception as exc:  # noqa: BLE001 - reported as a row
                changes.append(
                    {**base, 'column': '', 'change': f'unreadable: {exc}'[:200]}
                )
                continue
            for column, change, n_rows in found:
                changes.append(
                    {
                        **base,
                        'column': column,
                        'change': change,
                        'n_rows': n_rows,
                        'n_total': n_total,
                    }
                )
        backed = {Path(e['path']) for e in entries}
        folders_after = _stamp_dirs(folders_before)
        unbacked = sorted(
            p
            for p, s in folders_after.items()
            if p not in backed and folders_before.get(p) != s
        )
    finally:
        if not keep:
            restored = restore_files(entries)
    return {
        'timing': timing,
        'changes': changes,
        'failed': failed,
        'unbacked': unbacked,
        'restored': restored,
    }


def _owner_of(path: Path, owner: dict):
    """The job whose output stem is the longest prefix of *path*'s name."""
    best = None
    for stem, node in owner.items():
        if path.name.startswith(stem) and (best is None or len(stem) > len(best)):
            best = stem
    return owner.get(best) if best else None


def check(
    tier='fast',
    base='main',
    expect=(),
    keep=False,
    ingest=False,
    run=run_measured,
    make_dag=None,
) -> int:
    """Rerun the jobs the branch touches on the tier's units and compare.

    Writes `changes.csv` and `timing.csv` into `<logs>/panel/<run>/`,
    with the copies under `backup/`, and prints a summary.

    Returns
    -------
    int
        1 when a job failed, a unit's baseline was stale, or a changed
        column matches no *expect* pattern (only when some are given);
        else 0.
    """
    panel = load_panel()
    merge_base, changed = find_changed_files(base)
    directory = panel_dir()
    branch = _git('rev-parse', '--abbrev-ref', 'HEAD').stdout.strip() or 'head'
    run_id = f'{datetime.now():%Y%m%d-%H%M%S}-{branch.replace("/", "_")}'
    run_dir = directory / run_id
    baseline_rows = read_baseline(directory / BASELINE_NAME)
    all_changes, all_timing, notes = [], [], []
    status = 0
    with hold_lock(directory):
        for graph, exclude in _unit_graphs(
            panel['targets'], select_units(panel, tier), make_dag
        ):
            unit = graph.admin_id
            for error in graph.errors:
                notes.append(f'{unit}: graph failed: {error}')
            chosen = select_jobs(
                graph, _hits_by_key(graph, changed, merge_base), ingest
            )
            for node in chosen['ingest']:
                notes.append(f'{unit}: affected ingest not rerun: {rule_name(node)}')
            for node in chosen['image']:
                notes.append(f'{unit}: image model not rerun: {rule_name(node)}')
            if not chosen['run']:
                notes.append(f'{unit}: no job affected')
                continue
            problems = {
                rule_name(n): p
                for n in chosen['run']
                if (p := find_baseline_problem(graph, n, merge_base, baseline_rows))
            }
            # An output this machine never built (a unit without a
            # transaction source, say) has nothing to compare: the job
            # and its consumers are left out, the rest is checked.
            missing = {
                node_key(n)
                for n in chosen['run']
                if problems.get(rule_name(n)) == MISSING
            }
            if missing:
                left_out = _close_downstream(graph, missing)
                for node in chosen['run']:
                    if node_key(node) in left_out:
                        notes.append(
                            f'{unit}: not built here, not checked: {rule_name(node)}'
                        )
                        problems.pop(rule_name(node), None)
                chosen['run'] = [
                    n for n in chosen['run'] if node_key(n) not in left_out
                ]
                if not chosen['run']:
                    continue
            if problems:
                status = 1
                notes.append(
                    f'{unit}: stale baseline on {len(problems)} jobs, not checked; '
                    f'run `panel baseline` on main (first: '
                    f'{next(iter(problems))}: {next(iter(problems.values()))})'
                )
                continue
            print(f'{unit}: rerunning {len(chosen["run"])} jobs')
            result = check_unit(
                graph, chosen['run'], run_dir / 'backup' / unit, run, exclude, keep
            )
            all_changes += result['changes']
            for row in result['timing']:
                held = baseline_rows.get((row['stage'], row['recipe'], row['admin_id']))
                row['baseline_wall_s'] = held['wall_s'] if held else None
                row['baseline_peak_mb'] = held['peak_mb'] if held else None
                all_timing.append(row)
            if result['failed']:
                status = 1
                notes.append(f'{unit}: job failed: {result["failed"]}')
            for path in result['unbacked']:
                notes.append(f'{unit}: rewritten, not backed up: {path}')
    _write_csv(run_dir / 'changes.csv', CHANGE_COLUMNS, all_changes)
    _write_csv(run_dir / 'timing.csv', TIMING_COLUMNS, all_timing)
    unexpected = [
        c
        for c in all_changes
        if expect and not match_expected(c['column'], c['recipe'], expect)
    ]
    if unexpected:
        status = 1
    print(format_summary(all_changes, all_timing, notes, unexpected, run_dir, keep))
    return status


def format_summary(changes, timing, notes, unexpected, run_dir, keep=False) -> str:
    """The check's printed summary.

    Changed columns per unit, then per stage the tier's total wall time
    against the baseline's for the same jobs, flagged when more than 5%
    slower, then the notes (stale baselines, failures, files without a
    copy).
    """
    lines = [f'Panel check: {run_dir}']
    by_unit = defaultdict(list)
    for c in changes:
        by_unit[c['unit']].append(c)
    if not changes:
        lines.append('No rewritten table differs from main.')
    for unit, rows in by_unit.items():
        lines.append(f'{unit}:')
        for c in rows:
            count = f' {c["n_rows"]} of {c["n_total"]}' if c.get('n_total') else ''
            flag = '  UNEXPECTED' if c in unexpected else ''
            lines.append(
                f'  {c["table"]} {c["column"]}: {c["change"]}{count}{flag}'.rstrip()
            )
    totals = defaultdict(lambda: [0.0, 0.0, 0])
    for row in timing:
        if row.get('baseline_wall_s') in (None, ''):
            continue
        total = totals[row['stage']]
        total[0] += float(row['wall_s'])
        total[1] += float(row['baseline_wall_s'])
        total[2] += 1
    order = {stage: i for i, stage in enumerate(STAGES)}
    for stage, (now, then, n) in sorted(totals.items(), key=lambda kv: order[kv[0]]):
        ratio = now / then - 1 if then else 0.0
        flag = '  SLOWER' if ratio > SLOWER else ''
        lines.append(
            f'{stage}: {now:.0f} s against {then:.0f} s on main ({n} jobs, '
            f'{ratio:+.0%}){flag}'
        )
    unmatched = len(timing) - sum(t[2] for t in totals.values())
    if unmatched:
        lines.append(f'{unmatched} jobs have no baseline time.')
    lines += notes
    if keep:
        lines.append("--keep: the branch's outputs were left in place.")
    return '\n'.join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog='python -m openplaces.flow.panel', description=__doc__.split('\n\n')[0]
    )
    commands = parser.add_subparsers(dest='command', required=True)
    plan_parser = commands.add_parser('plan', help='list what a check would rerun')
    baseline_parser = commands.add_parser('baseline', help='time the tier on main')
    check_parser = commands.add_parser('check', help='rerun and compare a branch')
    for sub in (plan_parser, baseline_parser, check_parser):
        sub.add_argument('--tier', choices=TIERS, default='fast')
    for sub in (plan_parser, check_parser):
        sub.add_argument('--base', default='main')
        sub.add_argument(
            '--ingest', action='store_true', help='rerun affected ingests too'
        )
    plan_parser.add_argument(
        '--pretend-changed',
        nargs='*',
        default=(),
        metavar='PATH',
        help='count these repository-relative paths as changed',
    )
    baseline_parser.add_argument(
        '--all', action='store_true', help='rerun every job, current or not'
    )
    baseline_parser.add_argument(
        '--audit',
        action='store_true',
        help=(
            'run the jobs in audit mode and write audit.csv; baseline.csv '
            'is not updated (use with --all)'
        ),
    )
    check_parser.add_argument(
        '--expect',
        nargs='*',
        default=(),
        metavar='PATTERN',
        help='columns the branch means to change (column or recipe:column)',
    )
    check_parser.add_argument(
        '--keep', action='store_true', help="leave the branch's outputs in place"
    )
    args = parser.parse_args(argv)
    if args.command == 'plan':
        result = plan(args.tier, args.base, args.pretend_changed, args.ingest)
        print(format_plan(result))
        return 0
    if args.command == 'baseline':
        return baseline(args.tier, everything=args.all, audit=args.audit)
    return check(args.tier, args.base, args.expect, args.keep, args.ingest)


if __name__ == '__main__':
    sys.exit(main())
