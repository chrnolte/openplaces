"""Tests for the regression panel (openplaces.flow.panel)."""

import csv
import os
import time
from types import SimpleNamespace

import pandas as pd
import pytest

from openplaces.core.schema import AdminId
from openplaces.flow import code_staleness as cs
from openplaces.flow import panel
from openplaces.flow.dag import StageNode, node_key
from openplaces.io.tables import to_parquet

UNIT = 'XX-AA'
CHANGED = 'src/openplaces/io/x.py'


class FakeDag:
    """ingest src-a feeds spine-a and spine-b; both feed cur-a."""

    def __init__(self, root):
        self.root = root
        self._nodes = [
            StageNode('ingest', 'src-a', UNIT),
            StageNode('harmonize', 'spine-a', UNIT),
            StageNode('harmonize', 'spine-b', UNIT),
            StageNode('enrich', 'img-a', UNIT),
            StageNode('curate', 'cur-a', UNIT),
        ]
        key = {n.recipe_id: node_key(n) for n in self._nodes}
        self._edges = [
            (key['src-a'], key['spine-a']),
            (key['src-a'], key['spine-b']),
            (key['spine-a'], key['img-a']),
            (key['spine-a'], key['cur-a']),
            (key['spine-b'], key['cur-a']),
        ]
        self.upstream = {
            'spine-a': ['src-a'],
            'spine-b': ['src-a'],
            'img-a': ['spine-a'],
            'cur-a': ['spine-a', 'spine-b'],
        }

    def nodes(self):
        return list(self._nodes)

    def output_path(self, stage, recipe_id, admin_id=None, region=None):
        return self.root / f'{recipe_id}.parquet'

    def input_paths(self, stage, recipe_id, admin_id=None, region=None):
        return [self.output_path('', r) for r in self.upstream.get(recipe_id, [])]

    def extra_outputs(self, stage, recipe_id, admin_id=None, region=None):
        return []

    def _recipe(self, recipe_id):
        if recipe_id == 'img-a':
            return {'recipe_id': recipe_id, 'image_recipe': 'imagery-x'}
        return {'recipe_id': recipe_id}


def _table(values, ids=(1, 2, 3)):
    frame = pd.DataFrame(
        {'a': list(values), 'b': ['p', 'q', 'r'][: len(values)]},
        index=pd.Index(list(ids), name='thing_id'),
    )
    return frame


def _write(path, frame, age=None):
    to_parquet(frame, path)
    if age is not None:
        stamp = time.time() - age
        os.utime(path, (stamp, stamp))


@pytest.fixture
def root(tmp_path, monkeypatch):
    data = tmp_path / 'data'
    data.mkdir()
    for age, name in ((500, 'src-a'), (400, 'spine-a'), (400, 'spine-b')):
        _write(data / f'{name}.parquet', _table([1, 2, 3]), age)
    _write(data / 'img-a.parquet', _table([1, 2, 3]), 300)
    _write(data / 'cur-a.parquet', _table([10, 20, 30]), 200)
    _write(data / 'spine-a_checkpoint.parquet', _table([1, 2, 3]), 400)
    deps = {
        'src-a': frozenset({'src/openplaces/io/ingester/y.py'}),
        'spine-a': frozenset({CHANGED}),
        'spine-b': frozenset({'src/openplaces/io/harmonizer/z.py'}),
        'img-a': frozenset({CHANGED}),
        'cur-a': frozenset({'src/openplaces/io/curator/w.py'}),
    }
    monkeypatch.setattr(cs, '_dependencies', lambda stage, r, a: (deps[r], frozenset()))
    monkeypatch.setattr(cs, 'job_dependencies', lambda stage, r, a: deps[r])
    return data


def _graph(root):
    return panel.build_unit_graph(
        ['cur-a'], UNIT, make_dag=lambda target, **kwargs: FakeDag(root)
    )


def _names(nodes):
    return [n.recipe_id for n in nodes]


def _hits(graph, changed=frozenset({CHANGED})):
    return panel._hits_by_key(graph, changed, 'base')


def test_jobs_come_in_build_order(root):
    assert _names(_graph(root).jobs) == [
        'src-a',
        'spine-a',
        'spine-b',
        'img-a',
        'cur-a',
    ]


def test_affected_jobs_and_their_downstream_are_chosen_and_earlier_stages_not(root):
    graph = _graph(root)
    chosen = panel.select_jobs(graph, _hits(graph))
    # spine-b and the ingest feed cur-a but are not affected.
    assert _names(chosen['run']) == ['spine-a', 'cur-a']
    assert _names(chosen['image']) == ['img-a']
    assert chosen['ingest'] == []


def test_an_ingest_file_missing_here_is_named(root):
    graph = _graph(root)
    spines = [n for n in graph.jobs if n.stage == 'harmonize']
    assert panel.find_missing_ingests(graph, spines) == []
    (root / 'src-a.parquet').unlink()
    # Read by both spines, listed once; a missing spine is no ingest.
    (root / 'spine-b.parquet').unlink()
    curate = [n for n in graph.jobs if n.stage == 'curate']
    assert panel.find_missing_ingests(graph, [*spines, *curate]) == [
        ('ingest_src-a_XX-AA', root / 'src-a.parquet')
    ]


def test_an_affected_ingest_is_reported_and_runs_only_when_asked(root):
    graph = _graph(root)
    changed = frozenset({'src/openplaces/io/ingester/y.py'})
    chosen = panel.select_jobs(graph, _hits(graph, changed))
    assert chosen['run'] == []
    assert _names(chosen['ingest']) == ['src-a']
    chosen = panel.select_jobs(graph, _hits(graph, changed), ingest=True)
    assert _names(chosen['run']) == ['src-a', 'spine-a', 'spine-b', 'cur-a']


def test_an_ingest_downstream_of_an_affected_job_is_reported_not_run():
    # admin-a (harmonize) feeds the ingest src-c, which feeds cur-c.
    nodes = [
        StageNode('harmonize', 'admin-a', UNIT),
        StageNode('ingest', 'src-c', UNIT),
        StageNode('curate', 'cur-c', UNIT),
    ]
    keys = [node_key(n) for n in nodes]
    graph = SimpleNamespace(
        jobs=nodes,
        edges=[(keys[0], keys[1]), (keys[1], keys[2])],
        runs_image_model=lambda node: False,
    )
    chosen = panel.select_jobs(graph, {keys[0]: (CHANGED,)})
    assert _names(chosen['run']) == ['admin-a', 'cur-c']
    assert _names(chosen['ingest']) == ['src-c']
    chosen = panel.select_jobs(graph, {keys[0]: (CHANGED,)}, ingest=True)
    assert _names(chosen['run']) == ['admin-a', 'src-c', 'cur-c']
    assert chosen['ingest'] == []


def test_watched_files_include_the_checkpoint_and_not_a_lookalike(root):
    _write(root / 'spine-ab.parquet', _table([1, 2, 3]))
    watched = panel.find_watched_files(
        _graph(root), [StageNode('harmonize', 'spine-a', UNIT)]
    )
    assert [p.name for p in watched] == [
        'spine-a.parquet',
        'spine-a_checkpoint.parquet',
    ]


def _runner(writes=None, fail=()):
    """A fake run: rewrites the named files, fails the named recipes."""
    calls = []

    def run(cmd, env=None):
        recipe_id = cmd[4]
        calls.append(recipe_id)
        for path, frame in (writes or {}).get(recipe_id, []):
            _write(path, frame)
        return SimpleNamespace(returncode=1 if recipe_id in fail else 0, peak_mb=5.0)

    run.calls = calls
    return run


def _stamps(root):
    return {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in root.iterdir()}


def test_a_changed_column_is_counted_and_an_unchanged_table_is_kept(root, tmp_path):
    graph = _graph(root)
    jobs = panel.select_jobs(graph, _hits(graph))['run']
    before = _stamps(root)
    run = _runner(
        writes={
            'spine-a': [(root / 'spine-a_checkpoint.parquet', _table([1, 2, 4]))],
            'cur-a': [(root / 'cur-a.parquet', _table([10, 20, 99]))],
        }
    )
    result = panel.check_unit(graph, jobs, tmp_path / 'backup', run)
    assert run.calls == ['spine-a', 'cur-a']
    found = {
        (c['table'], c['column'], c['change'], c.get('n_rows'))
        for c in result['changes']
    }
    assert found == {
        ('cur-a.parquet', 'a', 'changed', 1),
        ('spine-a_checkpoint.parquet', 'a', 'changed', 1),
    }
    assert all(c['n_total'] == 3 for c in result['changes'])
    # Restored with their mtimes; spine-a itself was never rewritten.
    assert sorted(p.name for p in result['restored']) == [
        'cur-a.parquet',
        'spine-a_checkpoint.parquet',
    ]
    assert _stamps(root) == before
    assert [t['peak_mb'] for t in result['timing']] == [5, 5]


def test_rows_are_aligned_on_the_stored_index(tmp_path):
    before, after = tmp_path / 'before.parquet', tmp_path / 'after.parquet'
    _write(before, _table([1, 2, 3], ids=(1, 2, 3)))
    # Row 1 dropped, row 4 added, row 3 changed, order reversed.
    _write(after, _table([7, 2, 5], ids=(3, 2, 4)))
    changes, n_total = panel.count_changes(before, after)
    assert n_total == 3
    assert set(changes) == {
        ('(rows)', 'rows', 2),
        ('a', 'changed', 1),
        ('b', 'changed', 1),
    }


def test_backups_are_restored_after_a_failed_job(root, tmp_path):
    graph = _graph(root)
    jobs = panel.select_jobs(graph, _hits(graph))['run']
    before = _stamps(root)
    run = _runner(
        writes={'spine-a': [(root / 'spine-a.parquet', _table([5, 5, 5]))]},
        fail={'spine-a'},
    )
    result = panel.check_unit(graph, jobs, tmp_path / 'backup', run)
    assert result['failed'] == 'harmonize_spine-a_XX-AA'
    assert run.calls == ['spine-a']
    assert _stamps(root) == before


def test_keep_leaves_the_branch_outputs(root, tmp_path):
    graph = _graph(root)
    jobs = panel.select_jobs(graph, _hits(graph))['run']
    run = _runner(writes={'cur-a': [(root / 'cur-a.parquet', _table([1, 1, 1]))]})
    result = panel.check_unit(graph, jobs, tmp_path / 'backup', run, keep=True)
    assert result['restored'] == []
    assert pd.read_parquet(root / 'cur-a.parquet')['a'].tolist() == [1, 1, 1]


def test_a_file_rewritten_without_a_backup_is_listed(root, tmp_path):
    graph = _graph(root)
    jobs = panel.select_jobs(graph, _hits(graph))['run']
    run = _runner(writes={'cur-a': [(root / 'other-cache.parquet', _table([1, 2, 3]))]})
    result = panel.check_unit(graph, jobs, tmp_path / 'backup', run)
    assert [p.name for p in result['unbacked']] == ['other-cache.parquet']


@pytest.fixture
def checked(root, tmp_path, monkeypatch):
    """`check` on the fake graph, its reports in tmp_path/logs/panel."""
    logs = tmp_path / 'logs' / 'panel'
    monkeypatch.setattr(
        panel,
        'load_panel',
        lambda path=None: {
            'targets': ['cur-a'],
            'traits': {},
            'units': [{'admin_id': UNIT, 'tier': 'fast', 'traits': []}],
        },
    )
    monkeypatch.setattr(
        panel,
        'find_changed_files',
        lambda base, pretend=(): ('base', frozenset({CHANGED})),
    )
    monkeypatch.setattr(panel, 'panel_dir', lambda: logs)
    monkeypatch.setattr(
        panel, '_git', lambda *a: SimpleNamespace(stdout='topic', returncode=0)
    )
    monkeypatch.setattr(cs, 'built_commit', lambda path: 'base')

    def check(**kwargs):
        run = _runner(
            writes={'cur-a': [(root / 'cur-a.parquet', _table([10, 20, 99]))]}
        )
        status = panel.check(
            make_dag=lambda target, **kw: FakeDag(root), run=run, **kwargs
        )
        return status, run

    check.logs = logs
    return check


def test_expect_decides_the_exit_code(checked):
    assert checked(expect=['a'])[0] == 0
    assert checked(expect=['cur-a:a'])[0] == 0
    assert checked(expect=['b'])[0] == 1
    # Without --expect a change alone does not fail.
    assert checked()[0] == 0
    run_dir = next(p for p in checked.logs.iterdir() if p.is_dir())
    with open(run_dir / 'changes.csv', newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    assert [(r['recipe'], r['column'], r['n_rows']) for r in rows] == [
        ('cur-a', 'a', '1')
    ]
    assert not (checked.logs / panel.LOCK_NAME).exists()


def test_a_stale_baseline_stops_the_unit(checked, monkeypatch):
    monkeypatch.setattr(cs, 'built_commit', lambda path: 'older')
    monkeypatch.setattr(cs, '_diff', lambda a, b: frozenset({CHANGED}))
    status, run = checked(expect=['a'])
    assert status == 1
    assert run.calls == []


def test_an_output_never_built_here_is_left_out_not_stale(checked, root):
    (root / 'cur-a.parquet').unlink()
    status, run = checked()
    # The curate has nothing to compare with; the spines above it are
    # rerun and nothing fails.
    assert status == 0
    assert 'cur-a' not in run.calls
    assert run.calls


def test_baseline_all_times_every_rerunnable_job(checked, root):
    run = _runner()
    status = panel.baseline(
        everything=True, run=run, make_dag=lambda target, **kw: FakeDag(root)
    )
    assert status == 0
    # No ingest, no image model.
    assert run.calls == ['spine-a', 'spine-b', 'cur-a']
    rows = panel.read_baseline(checked.logs / panel.BASELINE_NAME)
    assert sorted(rows) == [
        ('curate', 'cur-a', UNIT),
        ('harmonize', 'spine-a', UNIT),
        ('harmonize', 'spine-b', UNIT),
    ]
    assert rows[('curate', 'cur-a', UNIT)]['rows'] == '3'


def test_an_output_a_baseline_confirmed_unchanged_is_current(
    checked, root, monkeypatch
):
    # The runner writes nothing, as a rerun under keep-if-equal whose
    # tables came out the same: every file keeps its older footer
    # commit and its mtime.
    import openplaces.path

    monkeypatch.setattr(openplaces.path, 'git_commit', lambda root=None: 'base')
    monkeypatch.setattr(cs, 'built_commit', lambda path: 'older')
    monkeypatch.setattr(
        cs,
        '_diff',
        lambda a, b: frozenset() if a == b else frozenset({CHANGED}),
    )
    monkeypatch.setattr(
        cs, 'job_changes', lambda s, r, a, commit, t: () if commit == 'base' else ('x',)
    )
    graph = _graph(root)
    node = StageNode('harmonize', 'spine-a', UNIT)
    assert panel.find_baseline_problem(graph, node, 'base').startswith('built by')

    panel.baseline(
        everything=True, run=_runner(), make_dag=lambda target, **kw: FakeDag(root)
    )
    rows = panel.read_baseline(checked.logs / panel.BASELINE_NAME)

    assert panel.find_baseline_problem(graph, node, 'base', rows) is None
    assert panel._baseline_jobs(graph, False, rows) == []
    # Without the rows the footer alone speaks, and it is older.
    assert panel._baseline_jobs(graph, False) != []
    # A file rewritten since is no longer what the baseline confirmed.
    _write(root / 'spine-a.parquet', _table([1, 2, 4]))
    assert panel.find_baseline_problem(graph, node, 'base', rows) is not None
    assert _names(panel._baseline_jobs(graph, False, rows)) == ['spine-a', 'cur-a']


def _audited_runner(logs):
    """A fake run that, in audit mode, writes a real step audit report.

    Each audited job's one step changes column `a` outside its declared
    writes and declares a read of `c`, which no table holds.
    """
    from openplaces.io.steps import StepAudit, make_register

    @make_register({})('touch_a', reads=['a', 'c'], writes=['b'])
    def touch_a(state):
        return state

    calls = []

    def run(cmd, env=None):
        stage, recipe_id, admin_id = cmd[3], cmd[4], cmd[5]
        calls.append((recipe_id, '--audit' in cmd))
        if '--audit' in cmd:
            table = _table([1, 2, 3])
            audit = StepAudit(
                panel.AUDIT_STAGE_NAMES[stage], recipe_id, admin_id, {'t': table}
            )
            changed = table.assign(a=[1, 2, 9])
            audit.after_step(0, 'touch_a', touch_a, {}, {'t': changed})
            # Named as logs_path names a report: the admin id in front.
            stage_name = panel.AUDIT_STAGE_NAMES[stage]
            name = f'{admin_id}_{stage_name}_audit_{recipe_id}.csv'
            audit.finish(logs / admin_id / name)
        return SimpleNamespace(returncode=0, peak_mb=5.0)

    run.calls = calls
    return run


def test_baseline_audit_writes_the_census_and_leaves_the_baseline(
    checked, root, tmp_path, monkeypatch, capsys
):
    from openplaces import path as path_module

    unit_logs = tmp_path / 'unit-logs'
    # As the real logs_path does, the stand-in puts the admin id in
    # front of the file name; a panel that looks for the bare name
    # finds no report and writes an empty census.
    monkeypatch.setattr(
        path_module,
        'logs_path',
        lambda admin_id=None, filename='', **k: (
            unit_logs / str(admin_id) / f'{admin_id}_{filename}'
        ),
    )
    # A report an earlier run left is not this run's.
    old = unit_logs / UNIT / f'{UNIT}_Curator_audit_old.csv'
    old.parent.mkdir(parents=True)
    old.write_text('recipe,step,column,change,declared\ncur-a,x,y,added,no\n')
    run = _audited_runner(unit_logs)
    status = panel.baseline(
        everything=True,
        run=run,
        make_dag=lambda target, **kw: FakeDag(root),
        audit=True,
    )
    assert status == 0
    assert run.calls == [('spine-a', True), ('spine-b', True), ('cur-a', True)]
    assert not (checked.logs / panel.BASELINE_NAME).exists()
    run_dir = next(p for p in checked.logs.iterdir() if p.is_dir())
    with open(run_dir / panel.AUDIT_NAME, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    found = {
        (r['recipe'], r['step'], r['column'], r['kind'], r['n_rows']) for r in rows
    }
    assert found == {
        (recipe, 'touch_a', column, kind, n_rows)
        for recipe in ('spine-a', 'spine-b', 'cur-a')
        for column, kind, n_rows in (
            ('a', panel.UNDECLARED_CHANGE, '1'),
            ('c', panel.MISSING_DECLARED_INPUT, '0'),
        )
    }
    assert {r['count'] for r in rows} == {'1'}
    assert {r['step_declares'] for r in rows} == {'True'}
    with open(run_dir / 'timing.csv', newline='', encoding='utf-8') as f:
        assert len(list(csv.DictReader(f))) == 3
    printed = capsys.readouterr().out
    assert f'{panel.UNDECLARED_CHANGE}: 3 rows, 1 step and column pairs' in printed
    assert f'{panel.MISSING_DECLARED_INPUT}: 3 rows' in printed
    assert not (checked.logs / panel.LOCK_NAME).exists()


def test_job_command_passes_audit_only_when_asked():
    node = StageNode('curate', 'cur-a', UNIT)
    assert '--audit' not in panel.job_command(node)
    assert panel.job_command(node, audit=True)[-1] == '--audit'


def test_summarize_audit_counts_repeats_and_skips_declared_changes():
    from openplaces.io.steps import AUDIT_COLUMNS, MISSING_READ

    node = StageNode('enrich', 'ev-a', UNIT)

    def row(step, column, change, n_rows, declared, declares=True):
        return dict(
            zip(
                AUDIT_COLUMNS,
                (
                    'ev-a',
                    UNIT,
                    0,
                    step,
                    't',
                    column,
                    change,
                    n_rows,
                    declared,
                    declares,
                ),
                strict=True,
            )
        )

    report = pd.DataFrame(
        [
            row('by_year', 'x', 'changed', 4, 'no'),
            row('by_year', 'x', 'changed', 2, 'no'),
            row('by_year', 'y', 'added', 3, 'yes'),
            row('by_year', '', 'rows', 1, 'n/a'),
            row('by_year', 'z', MISSING_READ, 0, 'yes'),
            row('plain', 'w', 'dtype', 0, 'no', declares=False),
        ]
    )
    rows = panel.summarize_audit([report], UNIT, node)
    assert [
        (r['step'], r['column'], r['kind'], r['count'], r['n_rows'], r['step_declares'])
        for r in rows
    ] == [
        ('by_year', 'z', panel.MISSING_DECLARED_INPUT, 1, 0, True),
        ('by_year', 'x', panel.UNDECLARED_CHANGE, 2, 6, True),
        ('plain', 'w', panel.UNDECLARED_CHANGE, 1, 0, False),
    ]


def test_baseline_staleness_ignores_files_the_job_does_not_read(root, monkeypatch):
    graph = _graph(root)
    node = StageNode('harmonize', 'spine-a', UNIT)
    monkeypatch.setattr(cs, 'built_commit', lambda path: 'older')
    monkeypatch.setattr(
        cs, '_diff', lambda a, b: frozenset({'src/openplaces/other.py'})
    )
    assert panel.find_baseline_problem(graph, node, 'base') is None
    monkeypatch.setattr(cs, 'built_commit', lambda path: None)
    assert panel.find_baseline_problem(graph, node, 'base') == 'no commit recorded'
    (root / 'spine-a.parquet').unlink()
    assert panel.find_baseline_problem(graph, node, 'base') == 'missing here'


def test_a_held_lock_refuses_a_second_run(tmp_path):
    with panel.hold_lock(tmp_path):
        with pytest.raises(SystemExit):
            with panel.hold_lock(tmp_path):
                pass
    assert not (tmp_path / panel.LOCK_NAME).exists()


def test_a_lock_left_by_a_dead_process_is_taken_over(tmp_path):
    (tmp_path / panel.LOCK_NAME).write_text('{"pid": -1}', encoding='utf-8')
    with panel.hold_lock(tmp_path):
        pass


def test_the_panel_file_loads_and_every_trait_has_a_fast_unit():
    loaded = panel.load_panel()
    fast = [u for u in loaded['units'] if u['tier'] == 'fast']
    for trait in loaded['traits']:
        assert any(trait in u['traits'] for u in fast), trait
    for unit in loaded['units']:
        assert str(AdminId(unit['admin_id'])) == unit['admin_id']
    assert set(panel.select_units(loaded, 'fast')) < set(
        panel.select_units(loaded, 'full')
    )


def test_a_unit_naming_an_unknown_trait_is_refused(tmp_path):
    path = tmp_path / 'panel.yaml'
    path.write_text(
        'targets: [t]\ntraits: {a: x}\n'
        'units: [{admin_id: US-NC-TYR, tier: fast, traits: [b]}]\n',
        encoding='utf-8',
    )
    with pytest.raises(ValueError, match='unknown traits'):
        panel.load_panel(path)
