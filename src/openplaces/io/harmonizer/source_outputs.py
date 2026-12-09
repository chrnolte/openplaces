"""A spine source the unit is owed must have been ingested for it.

An empty ingest table counts as ingested only when it records why it is
empty (`readers.empty_reason`).

A spine step reads each of its sources with a tolerant read, because a
source can legitimately have no rows for a unit. That tolerance also let
a source that was never ingested for the unit pass as one without rows:
a parcel geospine built before one of its county's rolls was ingested
lacked that roll's values, and nothing said so. An ingest that ran for a
unit always leaves a file (rows, or an empty table for a unit the source
does not publish), so a missing file of a source that covers the unit is
an unfinished build, not an observation.

The same record decides what a spine without rows says. The spine steps
note every source they read (`note_source_read`), and the harmonizer
writes a marker carrying the reason those sources gave, or
`not_published` where there was nothing to read (`choose_empty_reason`).
"""

from __future__ import annotations

from openplaces.core.held_recipes import is_undiscoverable
from openplaces.io.aggregate import inherit_empty_reason
from openplaces.io.ingester.empty_outputs import (  # noqa: F401
    UnexplainedEmptySourceError,
)
from openplaces.io.ingester.scope import unbuilt_outputs
from openplaces.io.readers import EMPTY_DETAIL_KEY, EMPTY_REASON_KEY

#: HarmonizeState.metadata key: the sources a spine step read, as
#: dicts of recipe_id, layer and the rows read.
SOURCES_READ_KEY = 'spine_sources_read'

#: HarmonizeState.metadata key a step sets to (reason, detail) when it
#: knows why the unit has no spine (no source covers it, no unit at
#: the level).
EMPTY_REASON_METADATA_KEY = 'empty_spine_reason'


class SourceNotIngestedError(RuntimeError):
    """A spine source covering the unit has no ingest output for it."""


class UnexplainedEmptySpineError(RuntimeError):
    """A spine without rows whose inputs do not all say why they are empty."""


class StaleValueColumnsError(SourceNotIngestedError):
    """An ingest output stores value columns under names without a basis."""


def require_source_ingested(recipe_id: str, admin_id, step: str, layer=None) -> None:
    """Raise when a source covering *admin_id* has no output file for it.

    A source covers the unit when its admin scope contains the unit and
    its scoped crosswalk sidecar, if it has one, lists the unit: the
    test `RecipeDAG` applies before it schedules the unit's ingest. A
    source outside the unit, a held or run-excluded recipe and a recipe
    that cannot be loaded are not checked (the read that follows skips
    or reports them as before). A saved table without rows that records
    why (`readers.empty_reason`) passes: the unit was ingested and has
    none. One that records no reason raises, and a `marker` (which
    only says where the rows are) counts as missing.

    Parameters
    ----------
    recipe_id : str
        The ingest recipe the step is about to read.
    admin_id : str or AdminId
        The unit being built.
    step : str
        The step reading the source, named in the error.
    layer : str, optional
        A bundled `additional_layers` table of the recipe (the
        stacked-units `property` layer a parcel ingest writes beside its
        lots). Checked the same way: a parcel output written before the
        lots and properties split has none, and is not built.

    Raises
    ------
    SourceNotIngestedError
        Naming the unit, the recipe, the step and the first missing file.
    UnexplainedEmptySourceError
        Naming the recipe, the unit and the file, for an output with no
        rows and no recorded reason.
    StaleValueColumnsError
        Naming the file and its columns, for an output that stores a
        value column without a basis (`land_value`, `market_value`):
        it was ingested before value columns named their basis (ruling
        M40b) and has to be ingested again.
    """
    if admin_id is None or is_undiscoverable(recipe_id):
        return
    # Imported at call time: tests patch `openplaces.recipe.get_recipe_by_id`
    # with fabricated recipes, which a module-level binding would not see.
    from openplaces.recipe import get_recipe_by_id

    try:
        recipe = get_recipe_by_id(recipe_id)
    except (OSError, ValueError, KeyError):
        return
    if (recipe.get('stage') or 'ingest') != 'ingest':
        # Later-stage outputs are checked where they are read.
        return
    try:
        missing = unbuilt_outputs(recipe, admin_id, layer=layer)
    except UnexplainedEmptySourceError as err:
        raise UnexplainedEmptySourceError(f'{step}: {err}') from err
    if missing:
        table = f'{recipe_id} (layer {layer})' if layer else recipe_id
        raise SourceNotIngestedError(
            f'{step}: {table} covers {admin_id} but has no ingest output '
            f'for it ({len(missing)} file(s) missing, first: {missing[0]}). '
            'A missing file is not an observed "none": ingest the source for '
            'this unit (with --reprocess where a file exists) before building '
            'its spine, or hold or exclude the recipe for the run.'
        )
    _refuse_stale_value_columns(recipe, admin_id, step, layer)


def refuse_stale_value_columns(recipe_id: str, admin_id, step: str, layer=None) -> None:
    """Raise when an ingest output stores value columns without a basis.

    For a step that reads an ingest output directly rather than through
    `require_source_ingested` (a link reference, a roll panel, a sales
    file). A recipe of another stage, a held or run-excluded recipe, one
    that cannot be loaded and a file that does not exist are not
    checked.

    Parameters
    ----------
    recipe_id : str
        The recipe the step is about to read.
    admin_id : str or AdminId
        The unit being built.
    step : str
        The step reading it, named in the error.
    layer : str, optional
        A bundled `additional_layers` table of the recipe.

    Raises
    ------
    StaleValueColumnsError
        Naming the file and its columns.
    """
    if admin_id is None or is_undiscoverable(recipe_id):
        return
    from openplaces.recipe import get_recipe_by_id

    try:
        recipe = get_recipe_by_id(recipe_id)
    except (OSError, ValueError, KeyError):
        return
    if not isinstance(recipe, dict):
        return
    if (recipe.get('stage') or 'ingest') != 'ingest':
        return
    _refuse_stale_value_columns(recipe, admin_id, step, layer)


def _refuse_stale_value_columns(recipe, admin_id, step: str, layer) -> None:
    # A renamed column whose meaning changed (land_value, now
    # land_value_market) has no read alias, so an ingest stored under
    # the old name would read as one with no values at all, and every
    # table built on it would lose them without a word. One schema
    # read per file, no rows; a file without columns (an empty marker)
    # passes.
    from openplaces.core.value_basis import is_basisless_value_column
    from openplaces.io.readers import list_entity_output_paths
    from openplaces.io.tables import parquet_columns

    try:
        paths = list_entity_output_paths(recipe, admin_id, layer=layer)
    except (OSError, ValueError, KeyError, TypeError):
        return
    for path in paths:
        if not path.exists():
            continue
        stale = [c for c in parquet_columns(path) if is_basisless_value_column(c)]
        if stale:
            raise StaleValueColumnsError(
                f'{step}: {path} stores value columns without a basis '
                f'({", ".join(stale)}): ingested before value columns named '
                'their basis; re-ingest this source (python -m '
                f'openplaces.flow.run_stage ingest {recipe.get("recipe_id")} '
                f'{admin_id} --reprocess).'
            )


def require_spine_built(recipe_id: str, admin_id, step: str) -> None:
    """Raise when a spine covering *admin_id* has not been built for it.

    For a step that reads another harmonize output (a transaction
    spine's link to the parcel and property spines). A spine saved
    without rows (a marker, or an older table without rows) is built.
    A recipe outside the unit's scope, held, run-excluded or not
    loadable is not checked.

    Parameters
    ----------
    recipe_id : str
        The harmonize recipe about to be read.
    admin_id : str or AdminId
        The unit being built.
    step : str
        The step reading it, named in the error.

    Raises
    ------
    SourceNotIngestedError
        Naming the step, the spine, the unit and the command that
        builds it.
    """
    if admin_id is None or is_undiscoverable(recipe_id):
        return
    from openplaces.core.schema import admin_scope_covers
    from openplaces.io.readers import entity_outputs_exist
    from openplaces.recipe import get_recipe_by_id

    try:
        recipe = get_recipe_by_id(recipe_id)
    except (OSError, ValueError, KeyError):
        return
    scope = recipe.get('admin_id')
    if (
        scope is not None
        and str(scope)
        and not admin_scope_covers(str(scope), str(admin_id))
    ):
        return
    if not entity_outputs_exist(recipe, admin_id):
        raise SourceNotIngestedError(
            f'{step}: {recipe_id} covers {admin_id} but has not been built for '
            'it. A missing spine is not an observed "none": build it first '
            f'(python -m openplaces.flow.run_stage harmonize {recipe_id} '
            f'{admin_id}), or hold or exclude the recipe for the run.'
        )


def note_source_read(
    state, recipe_id: str, rows: int, layer=None, outside_unit=False
) -> None:
    """Record that a spine step read *rows* rows of a source.

    Parameters
    ----------
    state : HarmonizeState
        The run's state; the note goes to its metadata.
    recipe_id : str
        The source read.
    rows : int
        Rows it held for the unit (0 for a table saved without rows, or
        a source whose rows lie outside the unit).
    layer : str, optional
        The bundled layer read, if any.
    outside_unit : bool, optional
        The source held rows, and none of them lie inside the unit (a
        statewide file narrowed to the county, a layer cut to the unit's
        extent).
    """
    state.metadata.setdefault(SOURCES_READ_KEY, []).append(
        {
            'recipe_id': recipe_id,
            'layer': layer,
            'rows': int(rows),
            'outside_unit': bool(outside_unit),
        }
    )


def choose_empty_reason(state, nothing_to_build_from=None) -> tuple[str, str] | None:
    """Choose the reason a spine without rows is saved with, or raise.

    In this order:

    1. a reason a step set (`EMPTY_REASON_METADATA_KEY`: no source
       covers the unit, no unit lies at the level);
    2. *nothing_to_build_from*, a geospine `load_geospine` found without
       rows: its own reason;
    3. the sources the steps read (`note_source_read`): when none held
       a row for the unit, the reason their files give
       (`aggregate.inherit_empty_reason`), with `not_covered` for a
       source that held rows, none of them inside the unit.

    Parameters
    ----------
    state : HarmonizeState
        The run's state.
    nothing_to_build_from : str, optional
        The geospine recipe id `load_geospine` read without rows.

    Returns
    -------
    tuple of (str, str) or None
        The reason and a detail; None when a source held rows for the
        unit and a later step removed every one, which no reason
        describes (the run record names the step).

    Raises
    ------
    UnexplainedEmptySpineError
        When an input has no rows and records no reason, or no step
        recorded what it read.
    """
    from openplaces.io.readers import list_entity_output_paths

    admin_id = state.admin_id
    explicit = state.metadata.get(EMPTY_REASON_METADATA_KEY)
    if explicit:
        return tuple(explicit)
    if nothing_to_build_from:
        paths = list_entity_output_paths(nothing_to_build_from, admin_id)
        return _inherited_or_raise(paths, nothing_to_build_from, admin_id)
    reads = state.metadata.get(SOURCES_READ_KEY) or []
    if not reads:
        raise UnexplainedEmptySpineError(
            f'{admin_id}: the pipeline built no spine and no step recorded what '
            'it read, so no marker can say why. A spine step has to note its '
            'sources (harmonizer.source_outputs.note_source_read).'
        )
    if any(read['rows'] for read in reads):
        return None
    outside = sorted({r['recipe_id'] for r in reads if r.get('outside_unit')})
    paths = []
    for read in reads:
        if read.get('outside_unit'):
            continue
        paths.extend(
            list_entity_output_paths(read['recipe_id'], admin_id, layer=read['layer'])
        )
    inside = sorted({r['recipe_id'] for r in reads if not r.get('outside_unit')})
    if paths:
        reason, detail = _inherited_or_raise(paths, ', '.join(inside), admin_id)
    if outside:
        # "Read, holds rows, none for the unit" ranks first among the
        # reasons (aggregate's precedence), as for an ingest aggregate.
        return 'not_covered', (
            f'{", ".join(outside)} hold rows, none inside {admin_id}'
            + (f'; {reason}: {detail}' if paths else '')
        )
    return reason, detail


def _inherited_or_raise(paths, labels, admin_id) -> tuple[str, str]:
    inherited = inherit_empty_reason(paths)
    if inherited is None:
        raise UnexplainedEmptySpineError(
            f'{admin_id}: no row was read from {labels}, and not every file read '
            f'({", ".join(p.name for p in paths[:3])}) records why it is empty. '
            'No marker is written for a reason nothing recorded; rebuild those '
            'inputs for this unit first.'
        )
    return inherited[EMPTY_REASON_KEY], inherited[EMPTY_DETAIL_KEY]
