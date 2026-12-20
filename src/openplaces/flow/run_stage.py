"""
Run one (stage, recipe, admin unit) pipeline job in a fresh process.

The thin CLI behind each Snakemake rule::

    python -m openplaces.flow.run_stage <stage> <recipe_id> [<admin_id>]

Dispatches to the stage entrypoint with reprocess=False by default, so
a re-dispatched already-complete job no-ops in seconds; pass
--reprocess to force a rebuild of exactly this job (the orchestrator
decides which jobs to re-dispatch, so the flag stays per-job). Sets
OPENPLACES_ORCHESTRATED so receipt-based skips are voided and the
physical output file the orchestrator expects is always produced.
--exclude-recipe-ids carries the run's `exclude_recipe_ids` into the
job, so its auto-discovery skips the recipes the graph pruned.
--job-io and --rule, which the Snakefile passes to harmonize, enrich
and curate jobs, make the job record what it read and exit early when
nothing it read and none of its code changed (flow.job_record). The
record is then the only skip: a job it runs ignores its existing output
(RERUN_EXISTING), and one that rewrites none of its outputs fails
instead of being recorded (require_outputs_written). --audit runs a
harmonize, enrich or curate job in audit mode (io.steps.StepAudit),
which writes `<Stage>_audit_<timestamp>.csv` into the unit's logs
folder; `flow.panel baseline --audit` collects those reports.

'deliver' is the exception. It is not a recipe stage but the terminal
bundling job (openplaces.io.delivery), it takes the region as a single
admin unit rather than a list, and it has no reprocess of its own: the
bundle is always rewritten from whatever the member files currently
hold.

'validate' is the other exception, and takes the region the same way. It
executes, headless, every validation notebook the recipe declares for
that region (`jupyter nbconvert --execute`), passing the recipe and
region through the OPENPLACES_NOTEBOOK_ARGS environment variable that
each notebook's test-arguments cell reads. It then regenerates the docs
validation tables and writes a manifest of what ran into the region's
accuracies/ folder. Executed copies of the notebooks go to the cache's
_logs tree, never beside the notebooks: their outputs can show
row-level reference data.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path

STAGE_MODULES = {
    'ingest': 'openplaces.io.ingester',
    'harmonize': 'openplaces.io.harmonizer',
    'enrich': 'openplaces.io.enricher',
    'curate': 'openplaces.io.curator',
}

# Handled by their own branches in main(), not the STAGE_MODULES
# dispatch.
DELIVER = 'deliver'
VALIDATE = 'validate'

# Read by each validation notebook's test-arguments cell in place of its
# interactive test string.
NOTEBOOK_ARGS_VARIABLE = 'OPENPLACES_NOTEBOOK_ARGS'

# What a job run with --job-io passes its stage so that an existing
# output does not stop it (see main). A harmonize job gets --reprocess
# from the Snakefile already.
RERUN_EXISTING = {
    'curate': {'reprocess': True},
    'enrich': {'rerun_covered': True},
}


#: The stages a job can run in audit mode (`--audit`).
AUDITED_STAGES = ('harmonize', 'enrich', 'curate')


def can_audit(stage: str, recipe_id: str) -> bool:
    """Whether a job of *stage* and *recipe_id* can run in audit mode.

    Audit mode covers the harmonize, enrich and curate pipelines; an
    enrich recipe with `series` builds its table outside the step
    loop and is refused by `Enricher` in audit mode, so such a job
    runs without it, with a printed note, rather than failing.

    Parameters
    ----------
    stage : str
        The job's stage.
    recipe_id : str
        The job's recipe.

    Returns
    -------
    bool
    """
    if stage not in AUDITED_STAGES:
        return False
    if stage == 'enrich':
        from openplaces.recipe import get_recipe_by_id

        recipe = get_recipe_by_id(recipe_id) or {}
        if recipe.get('series'):
            print(f'[audit] {recipe_id}: a series recipe, run without audit mode')
            return False
    return True


class OutputsNotWrittenError(RuntimeError):
    """A job that ran left every one of its existing outputs untouched."""


def _file_stamp(path) -> tuple[int, int] | None:
    """A file's modification time and size, None when it does not exist."""
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


def require_outputs_written(rule: str, before: dict) -> None:
    """Refuse to record a job that ran but rewrote none of its outputs.

    A job that the record decided to run and that then returns without
    writing anything has skipped itself somewhere below, and recording
    it would make every later run skip it too, keeping a stale output
    for good. The stamps are compared with the file's own, not with the
    clock, so a file server whose clock differs from the node's cannot
    pass a stale file or fail a fresh one.

    Parameters
    ----------
    rule : str
        The Snakemake rule, named in the error.
    before : dict
        Each declared output's `_file_stamp` taken before the job ran.

    Raises
    ------
    OutputsNotWrittenError
        When every output existed before and none of them changed. A job
        with an output it newly wrote, or with no declared outputs,
        passes.
    """
    if not before or any(stamp is None for stamp in before.values()):
        return
    if all(_file_stamp(path) == stamp for path, stamp in before.items()):
        names = ', '.join(Path(path).name for path in before)
        raise OutputsNotWrittenError(
            f'{rule}: the job ran but rewrote none of its outputs ({names}); '
            'a stage skipped itself on an existing output. Not recording it, '
            'so the next run does not trust the old files.'
        )


def notebook_arguments(recipe_id: str, region: str, verbose: bool = False) -> str:
    """The argument string a validation notebook is executed with.

    Parameters
    ----------
    recipe_id : str
        Curate recipe being validated.
    region : str
        Delivery region being scored.
    verbose : bool, optional
        Append --verbose.

    Returns
    -------
    str
        Space-separated arguments, as the notebooks split them.
    """
    arguments = f'--recipe_id {recipe_id} --region {region}'
    return f'{arguments} --verbose' if verbose else arguments


def run_validation(
    recipe_id: str,
    region: str,
    verbose: bool = False,
    *,
    log_dir=None,
    manifest_path=None,
) -> Path:
    """Execute a region's validation notebooks, then regenerate the docs tables.

    Every notebook runs even when an earlier one fails, so one broken
    reference cannot hide the others' results; the docs generator runs
    after all of them.

    Parameters
    ----------
    recipe_id : str
        Curate recipe being validated.
    region : str
        Delivery region being scored.
    verbose : bool, optional
        Pass --verbose to the notebooks.
    log_dir : str or pathlib.Path, optional
        Where executed notebook copies go. Default: the cache's
        `_logs/validate/{recipe_id}/{region}`.
    manifest_path : str or pathlib.Path, optional
        Where the manifest goes. Default:
        `flow.dag.validation_manifest_path`, the job's declared output.

    Returns
    -------
    pathlib.Path
        The manifest written into the region's accuracies/ folder.

    Raises
    ------
    SystemExit
        After the manifest is written, when a notebook or the generator
        failed, so the orchestrator records the job as failed.
    """
    from openplaces.config import cfg
    from openplaces.flow.dag import validation_manifest_path
    from openplaces.io.curator.validation import validation_notebooks
    from openplaces.recipe import get_recipe_by_id

    started = datetime.now(UTC).isoformat(timespec='seconds')
    repo_root = Path(cfg.code_root)
    if log_dir is None:
        log_dir = Path(cfg.get_dir('logs')) / 'validate' / recipe_id / region
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        NOTEBOOK_ARGS_VARIABLE: notebook_arguments(recipe_id, region, verbose),
    }

    runs = []
    for notebook in validation_notebooks(get_recipe_by_id(recipe_id), region):
        path = repo_root / notebook
        command = [
            sys.executable,
            '-m',
            'jupyter',
            'nbconvert',
            '--to',
            'notebook',
            '--execute',
            str(path),
            '--output-dir',
            str(log_dir),
            '--ExecutePreprocessor.timeout=-1',
        ]
        print(f'validate: executing {notebook}', flush=True)
        result = subprocess.run(command, cwd=path.parent, env=env, check=False)
        runs.append({'notebook': notebook, 'returncode': result.returncode})

    generator = repo_root / 'docs' / '_ext' / 'generate_validation_tables.py'
    generated = None
    if generator.exists():
        generated = subprocess.run(
            [sys.executable, str(generator)], cwd=repo_root, check=False
        ).returncode

    manifest = Path(manifest_path or validation_manifest_path(recipe_id, region))
    manifest.parent.mkdir(parents=True, exist_ok=True)
    record = {
        'recipe_id': recipe_id,
        'region': region,
        'started_at': started,
        'finished_at': datetime.now(UTC).isoformat(timespec='seconds'),
        'notebooks': runs,
        'docs_generator_returncode': generated,
    }
    manifest.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')

    failed = [run['notebook'] for run in runs if run['returncode']]
    if failed or generated:
        raise SystemExit(
            f'validate {recipe_id} {region}: failed notebooks {failed}, '
            f'docs generator exit {generated}; see {log_dir}'
        )
    return manifest


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog='python -m openplaces.flow.run_stage',
        description='Run one (stage, recipe, admin unit) pipeline job.',
    )
    parser.add_argument('stage', choices=sorted([*STAGE_MODULES, DELIVER, VALIDATE]))
    parser.add_argument('recipe_id')
    parser.add_argument(
        'admin_id',
        nargs='?',
        default=None,
        help=(
            'Admin unit to process; for deliver and validate, the region '
            'the bundle covers; for ingest, a comma-separated list runs '
            'them in one pass'
        ),
    )
    parser.add_argument(
        '--entity-recipe-id',
        default=None,
        help='Explicit harmonized entity recipe for enrich jobs',
    )
    parser.add_argument(
        '--reprocess',
        action='store_true',
        help='Re-run this job even if its output already exists',
    )
    parser.add_argument(
        '--keep-if-equal',
        action='store_true',
        help=(
            'Keep an existing output file (and its mtime) when the job '
            'writes the same table again'
        ),
    )
    parser.add_argument(
        '--job-io',
        default=None,
        help=(
            "File holding the job's declared inputs and outputs "
            '(flow.job_record.write_job_io); with it, a harmonize, enrich '
            'or curate job records what it read and skips a rerun whose '
            'inputs and code are unchanged'
        ),
    )
    parser.add_argument('--rule', default=None, help='The Snakemake rule (--job-io)')
    parser.add_argument(
        '--no-skip',
        action='store_true',
        help='Run even when the job record says nothing changed',
    )
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument(
        '--no-orchestrated',
        action='store_true',
        help='Do not set OPENPLACES_ORCHESTRATED (honor receipt skips)',
    )
    parser.add_argument(
        '--exclude-recipe-ids',
        default=None,
        help=(
            "Comma-separated recipe ids the run excluded; the job's "
            'auto-discovery skips them as the graph did'
        ),
    )
    parser.add_argument(
        '--allow-stale',
        action='store_true',
        help=(
            'deliver: export even when a pooled curated file is older than '
            'an input it was built from'
        ),
    )
    parser.add_argument(
        '--audit',
        action='store_true',
        help=(
            'harmonize, enrich, curate: run in audit mode (io.steps.StepAudit) '
            "and write the step report into the unit's logs folder"
        ),
    )
    args = parser.parse_args(argv)
    if args.audit and args.stage not in AUDITED_STAGES:
        parser.error(f'--audit applies to {", ".join(AUDITED_STAGES)} jobs only')

    if not args.no_orchestrated:
        os.environ['OPENPLACES_ORCHESTRATED'] = '1'
    if args.keep_if_equal:
        from openplaces.io.tables import KEEP_EQUAL_ENV

        os.environ[KEEP_EQUAL_ENV] = '1'
    if args.exclude_recipe_ids is not None:
        # The graph pruned these ids (`exclude_recipe_ids`), but
        # discovery inside the job reads the recipe tree and the files
        # on disk, so without this it still joined an excluded
        # recipe's output left by an earlier run. Set before any
        # recipe is resolved: the discovery scans are cached per
        # process (core.held_recipes).
        from openplaces.core.held_recipes import EXCLUDE_ENV, format_exclude_env

        os.environ[EXCLUDE_ENV] = format_exclude_env(args.exclude_recipe_ids.split(','))

    if args.stage == DELIVER:
        from openplaces.io.delivery import export_delivery

        # `region=`, not the second positional. This argument is the
        # region id (see the module docstring and --admin-id's help), and
        # `export_delivery`'s second positional is `admin_id`, so passing
        # it through positionally left `region` unset -- which a recipe
        # declaring more than one region refuses to guess at, failing
        # every multi-region delivery at job time.
        graph = None
        if not args.allow_stale:
            from openplaces.flow.freshness import delivery_graph

            # Exactly the run's exclusions, none when it named none:
            # the workflow passes every id it pruned.
            exclude = args.exclude_recipe_ids
            graph = delivery_graph(
                args.recipe_id,
                region=args.admin_id,
                exclude_recipe_ids={r for r in (exclude or '').split(',') if r},
            )
        export_delivery(
            args.recipe_id,
            region=args.admin_id,
            verbose=args.verbose,
            allow_stale=args.allow_stale,
            graph=graph,
        )
        return

    if args.stage == VALIDATE:
        run_validation(args.recipe_id, args.admin_id, verbose=args.verbose)
        return

    admin_ids = [args.admin_id] if args.admin_id else None
    if args.stage == 'ingest' and args.admin_id and ',' in args.admin_id:
        # A batched ingest (see the Snakefile): one call for every unit
        # of the run, so a tile or state file shared by them is read
        # once and each unit's file written in the same pass.
        admin_ids = [a for a in args.admin_id.split(',') if a]
    module = import_module(STAGE_MODULES[args.stage])
    stage_fn = getattr(module, args.stage)

    kwargs = {
        'admin_ids': admin_ids,
        'reprocess': args.reprocess,
        'verbose': args.verbose,
    }
    if args.stage == 'enrich' and args.entity_recipe_id:
        kwargs['entity_recipe_id'] = args.entity_recipe_id
    if args.audit and can_audit(args.stage, args.recipe_id):
        kwargs['audit_steps'] = True

    job_io = None
    if args.job_io and args.rule and args.stage in ('harmonize', 'enrich', 'curate'):
        from openplaces.flow import job_record

        job_io = job_record.load_job_io(args.job_io, args.rule)
    if job_io is None:
        stage_fn(args.recipe_id, **kwargs)
        return

    from openplaces.config import cfg
    from openplaces.io.tables import KEEP_EQUAL_ENV, start_read_log, stop_read_log
    from openplaces.path import git_commit

    if not args.no_skip:
        skip, reason = job_record.can_skip(
            args.stage, args.recipe_id, args.admin_id, args.rule, job_io
        )
        print(f'[{"skip" if skip else "run"}] {args.rule}: {reason}', flush=True)
        if skip:
            return
    # The job record is the only skip here. The Snakefile declares these
    # outputs update(), so Snakemake no longer deletes them before the
    # job, and a stage's own "output exists" skip would turn the run
    # into a no-op that is then recorded as current (70 MA towns kept
    # parcels curated on 2026-11-02, census ids empty, through the
    # 11-05 wave). Curate's reprocess does nothing else; enrich's also
    # rebuilds step caches, so it gets the narrower rerun_covered.
    kwargs.update(RERUN_EXISTING.get(args.stage, {}))
    before = {path: _file_stamp(path) for path in job_io['outputs']}
    # A failed run leaves no record, so the next one runs in full.
    job_record.discard_record(args.rule)
    commit = git_commit(cfg.code_root)
    read_log = start_read_log()
    try:
        stage_fn(args.recipe_id, **kwargs)
    finally:
        stop_read_log()
    if not os.environ.get(KEEP_EQUAL_ENV):
        require_outputs_written(args.rule, before)
    job_record.write_record(
        args.stage, args.recipe_id, args.admin_id, args.rule, job_io, read_log, commit
    )


if __name__ == '__main__':
    main()
