"""
Recipe-driven creation of canonical entity datasets.

Curation starts from a harmonized entity, incorporates enrichment evidence,
and applies registered reconciliation, imputation, inference, and filtering
steps before saving a canonical entity dataset.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd

from openplaces.core.constants import CURATE_PHASES
from openplaces.core.schema import AdminId
from openplaces.io import release_unused_memory, save_parquet
from openplaces.io.readers import get_admin_ids, get_entities
from openplaces.io.steps import (
    RowTrail,
    StepAudit,
    current_step_name,
    find_step,
    make_loader,
    make_register,
    warn_undeclared_columns,
)
from openplaces.recipe import (
    RECIPE_PATCHES_METADATA_KEY,
    apply_recipe_patches,
    get_output_path,
    get_recipe_by_id,
    get_save_admin_level,
)
from openplaces.table import require_unique_index
from openplaces.timing import get_timer

# Entity types with no geometry of their own.
_NON_SPATIAL_ENTITY_TYPES = frozenset({'transaction', 'property', 'person'})


@dataclass
class CurateState:
    """Mutable container passed through every curation pipeline step."""

    recipe: dict
    entity_recipe: dict
    admin_id: AdminId
    verbose: bool
    timer: object | None
    curated: pd.DataFrame
    metadata: dict = field(default_factory=dict)
    save_statistics: bool = False


#: Maps step name strings (as used in recipe ``pipeline`` sections) to the
#: callable that implements that step. Filled by ``@_register``; the step
#: submodules are imported by ``_load_steps`` when a step is first
#: dispatched (see ``io.steps``).
_STEP_REGISTRY: dict[str, Callable] = {}
#: Each step's phase (core.constants.CURATE_PHASES): the contract
#: sentence it answers to and its place in a recipe's order. Every step
#: declares one; the recipe order test reads this dict.
_STEP_PHASES: dict[str, str] = {}
_register = make_register(
    _STEP_REGISTRY, _STEP_PHASES, vocabulary=CURATE_PHASES, default_phase=None
)
_load_top_level_steps = make_loader(__name__, __path__)


def _load_steps() -> None:
    """Import every step module once: the top-level modules and the
    `estimators` sub-package, which the shared loader skips by design
    (it keeps the enricher's detectors out of the import) and whose
    package file imports its own modules."""
    _load_top_level_steps()
    from openplaces.io.curator import estimators  # noqa: F401


def step_phase(step_name: str) -> str:
    """The phase a registered curate step declares (CURATE_PHASES)."""
    if step_name not in _STEP_PHASES:
        _load_steps()
    return _STEP_PHASES[step_name]


def phase_order_violations(recipe: dict) -> list[str]:
    """Steps of *recipe* that run before a step of an earlier phase.

    A pipeline reads as gather, reconcile, standardize, infer, format
    when its phases never decrease. A step may declare
    ``phase_override: <reason>`` in the recipe to run out of order for a
    dependency reason (the footprint recipe's second occupancy pass
    reads the first); it is then not reported, and the reason stays
    visible in the YAML rather than in a test's allowlist.
    """
    violations = []
    highest = -1
    for step_cfg in recipe.get('pipeline') or []:
        name = step_cfg.get('step')
        if not name or step_cfg.get('enabled', True) is False:
            continue
        rank = CURATE_PHASES.index(step_phase(name))
        if rank < highest and not step_cfg.get('phase_override'):
            violations.append(
                f'{name} ({step_phase(name)}) runs after {CURATE_PHASES[highest]} steps'
            )
        highest = max(highest, rank)
    return violations


def _coerce_registry_numerics(curated):
    """Coerce registry-declared numeric columns that arrived non-numeric.

    The attribute registry is the dtype contract and the ingester is meant
    to enforce it, but a source can still slip a text-typed number through
    (seen: TX txgio ships improvement_value_market as '0' strings), and a single
    such column poisons every downstream arithmetic step -- ratios, value
    apportionment, vote thresholds -- with str/float TypeErrors mid-county.
    Coerce once at the curate boundary and warn, naming the ingest recipe
    as the owing fix. Exact registry names only, matching the harmonizer's
    reference-side coercion in links._prepare_reference.
    """
    from openplaces.core.attribute_registry import load_registry

    registry = load_registry()
    numeric = registry.index[registry['data_type'].isin(['float', 'int'])]
    for column in numeric.intersection(curated.columns):
        if pd.api.types.is_numeric_dtype(curated[column]):
            continue
        warnings.warn(
            f'curate: {column!r} is {curated[column].dtype}, not the '
            'registry-declared numeric dtype; coercing. Fix the ingest '
            "recipe's cast."
        )
        curated[column] = pd.to_numeric(curated[column], errors='coerce')
    return curated


class EmptiedIdColumnError(ValueError):
    """A curate would save an id column empty that its entity filled."""


def _filled_id_columns(frame: pd.DataFrame) -> list[str]:
    """The id columns (named `*_id`) holding at least one value."""
    return [
        column
        for column in frame.columns
        if str(column).endswith('_id') and frame[column].notna().any()
    ]


def require_filled_ids_kept(filled: list[str], curated: pd.DataFrame, label: str):
    """Refuse a curated table that empties an id column its entity filled.

    An id column the harmonized entity carries with values (the census
    tract and block-group ids a parcel geospine joins, an admin unit id)
    cannot become empty on every row of a curated table without
    something having gone wrong: a step that overwrote it with a join
    that matched nothing, or a curate that ran on another table than
    the spine it names. An all-empty column is also written with the
    Arrow null type, which every downstream curate and delivery then
    inherits without a word, so this fails at the step that produced it.

    Parameters
    ----------
    filled : list of str
        Id columns that held a value in the entity the curate started
        from (`_filled_id_columns` of it).
    curated : pandas.DataFrame
        The table about to be saved.
    label : str
        The recipe and admin unit, named in the error.

    Raises
    ------
    EmptiedIdColumnError
        When *curated* has rows and one of *filled* is present in it
        with no value on any row. A column dropped altogether is not
        refused here; dropping is a recipe's explicit choice.
    """
    if curated.empty:
        return
    emptied = [
        column
        for column in filled
        if column in curated.columns and curated[column].isna().all()
    ]
    if emptied:
        raise EmptiedIdColumnError(
            f'{label}: id column(s) {emptied} are empty on all '
            f'{len(curated):,} curated rows, but the entity the curate read '
            'filled them. A step overwrote them with nothing; refusing to '
            'save a table whose ids would ship empty.'
        )


class UnpermittedColumnError(ValueError):
    """A curate would save a personal or an unregistered column."""


def refuse_unpermitted_columns(curated: pd.DataFrame, label: str) -> None:
    """Refuse to save a curated table with a personal or unregistered column.

    Every curate recipe runs `drop_personal_columns` and
    `drop_unregistered_columns`, but a recipe test cannot see a county
    patch that sets `enabled: false` on one, a run that names it in
    `skip_steps`, or a later step that copies a column back. This check
    transforms nothing, so the recipe stays the full statement of what
    runs; it only stops a table that would leave the build with a column
    the two steps exist to remove.

    Parameters
    ----------
    curated : pandas.DataFrame
        The table about to be saved.
    label : str
        The recipe and admin unit, named in the error.

    Raises
    ------
    UnpermittedColumnError
        Naming every unregistered column (`openplaces.recipe.is_known_column`
        false) and, unless this installation keeps personal columns
        (`python -m openplaces.config --keep-personal-columns true`),
        every personal one.
    """
    from openplaces.io.curator.formatters import (
        personal_columns,
        unregistered_columns,
    )

    personal = personal_columns(curated.columns)
    unregistered = [
        c for c in unregistered_columns(curated.columns) if c not in personal
    ]
    if not personal and not unregistered:
        return
    parts = []
    if personal:
        parts.append(f'personal column(s) {personal}')
    if unregistered:
        parts.append(f'unregistered column(s) {unregistered}')
    raise UnpermittedColumnError(
        f'{label}: refusing to save a table with {" and ".join(parts)}. '
        'Every curate recipe runs drop_personal_columns and '
        'drop_unregistered_columns; check that neither was disabled or '
        'skipped, and that no step after them writes such a column. A '
        'column the build needs gets a row in core/attribute_registry.csv.'
    )


class Curator:
    """Create a canonical entity dataset from harmonized and enriched inputs."""

    # Class defaults, so an instance built without __init__ runs as
    # before: audit mode off, no report.
    audit_steps = False
    step_audit = None

    def __init__(
        self,
        recipe: str | dict,
        admin_ids: str | list | None = None,
        verbose: bool = False,
        save_statistics: bool = False,
        skip_steps: str | list | set | None = None,
        audit_steps: bool = False,
    ):
        """Set up curation of one recipe.

        Parameters
        ----------
        recipe : str or dict
            A curate recipe, by id or loaded. Its `entity_recipe` must
            name a harmonize recipe.
        admin_ids : str, list, or None
            Units to curate; coarser ids expand to the process level.
        verbose : bool
            Print progress messages.
        save_statistics : bool
            Save step statistics (also set by the recipe).
        skip_steps : str, list, set, or None
            Step names to skip in this run.
        audit_steps : bool
            Hash every column after each step and report what a step
            changed outside its declared writes
            (`io.steps.StepAudit`). The report is kept on `step_audit`
            and written beside the unit's timer file. Off by default,
            and then free.
        """
        if isinstance(recipe, str):
            recipe = get_recipe_by_id(recipe)
        if recipe is None:
            raise ValueError(
                '`recipe` must be a recipe dict or a valid recipe ID string.'
            )
        stage = recipe.get('stage', 'ingest')
        if stage != 'curate':
            raise ValueError(
                f"Recipe stage is '{stage}', expected 'curate'. Pass a curation recipe."
            )

        entity_recipe_id = recipe.get('entity_recipe')
        if not entity_recipe_id:
            raise ValueError("Curate recipes require 'entity_recipe'.")

        self.recipe = recipe
        self.entity_recipe = get_recipe_by_id(entity_recipe_id)
        if self.entity_recipe.get('stage') != 'harmonize':
            raise ValueError(
                "Curate recipe 'entity_recipe' must reference a harmonization recipe."
            )
        self.verbose = verbose
        self.save_statistics = save_statistics or bool(
            recipe.get('save_statistics', False)
        )
        if skip_steps is None:
            self.skip_steps: set[str] = set()
        elif isinstance(skip_steps, str):
            self.skip_steps = {skip_steps}
        else:
            self.skip_steps = set(skip_steps)
        if self.skip_steps:
            # A retired name is known once the step modules have
            # loaded; the loop compares current names.
            _load_steps()
            self.skip_steps = {current_step_name(s) for s in self.skip_steps}
        self._timer = None
        self.audit_steps = audit_steps
        self.step_audit = None
        self.admin_ids = self._resolve_admin_ids(admin_ids)

    @property
    def _process_level(self) -> int:
        process_by = self.recipe.get('process_by') or {}
        if 'admin_level' in process_by:
            return process_by['admin_level']
        return get_save_admin_level(self.entity_recipe)

    def _resolve_admin_ids(self, admin_ids: str | list | None) -> list[str]:
        process_level = self._process_level
        recipe_admin_id = self.recipe['admin_id']

        if admin_ids is None:
            return get_admin_ids(process_level, admin_id=recipe_admin_id)
        if isinstance(admin_ids, str | AdminId):
            admin_ids = [admin_ids]

        expanded: list[str] = []
        for admin_id in admin_ids:
            admin_id = (
                AdminId(admin_id) if not isinstance(admin_id, AdminId) else admin_id
            )
            if admin_id.get_level() < process_level:
                expanded += get_admin_ids(process_level, admin_id=admin_id)
            elif admin_id.get_level() == process_level:
                expanded.append(str(admin_id))
            else:
                raise ValueError(
                    f'admin_id {admin_id} is at level {admin_id.get_level()}, '
                    f'which is deeper than process_level {process_level}.'
                )

        invalid = [
            admin_id
            for admin_id in expanded
            if not recipe_admin_id.is_parent_or_equal_of(AdminId(admin_id))
        ]
        if invalid:
            raise ValueError(
                f'Admin IDs are not children of recipe admin_id '
                f'({recipe_admin_id}): {invalid}'
            )
        return expanded

    def curate(self, reprocess: bool = False, cleanup: str | None = None) -> None:
        """Run curation for all configured administrative units.

        ``cleanup='consumed'`` deletes this recipe's direct inputs after
        each admin unit finishes, iff every consumer in the recipe tree is
        complete (see
        :func:`~openplaces.io.cleanup.cleanup_consumed_inputs`).
        """
        if cleanup not in (None, 'consumed'):
            raise ValueError(f"Unknown cleanup mode: {cleanup!r} (use 'consumed').")
        for admin_id_str in self.admin_ids:
            admin_id = AdminId(admin_id_str)
            out_path = get_output_path(self.recipe, admin_id)
            if not reprocess and out_path.exists():
                if self.verbose:
                    print(f'[skip] {admin_id}: curation output exists.')
                continue
            if self.verbose:
                print(f'[curate] {admin_id}')
            self._timer = get_timer(
                'Curator',
                admin_id=str(admin_id),
                verbose=self.verbose,
                overwrite=True,
            )
            self._curate_one(admin_id)
            self._timer.finish()
            if cleanup == 'consumed':
                from openplaces.io.cleanup import cleanup_consumed_inputs

                cleanup_consumed_inputs(self.recipe, admin_id, verbose=self.verbose)
            release_unused_memory()

    def _curate_one(self, admin_id: AdminId) -> None:
        # The recipe as this unit runs it: a county's or state's patch
        # recipe amends the national pipeline here, once per unit, and
        # the output footer records which patches applied.
        recipe, applied_patches = apply_recipe_patches(self.recipe, admin_id)
        pipeline = recipe.get('pipeline')
        if not pipeline:
            warnings.warn(
                f"Recipe has no 'pipeline' section; nothing to do for {admin_id}."
            )
            return

        # Through get_entities, not a raw read_parquet of the output path:
        # a split (attribute-only) spine declares save_to: geometry: false
        # and its geometry is resolved via the entity_recipe chain -- a raw
        # read would find no `_geo` sidecar (or a stale pre-split one).
        #
        # geom=True only for spatial entity types; transaction/property
        # spines have no geometry to load.
        entity_type = str(getattr(self.entity_recipe.get('entity'), 'entity_type', ''))
        wants_geom = entity_type not in _NON_SPATIAL_ENTITY_TYPES
        curated = get_entities(self.entity_recipe, admin_id, geom=wants_geom)
        # Curate steps merge evidence, vote and impute by entity id,
        # so a repeated label would fan those joins out. Refuse here,
        # where the recipe and the admin unit can still be named,
        # rather than deep inside a step's reindex.
        recipe_id = self.recipe.get('recipe_id', 'recipe')
        label = f'curate {recipe_id} for {admin_id}'
        require_unique_index(curated, label)
        filled_ids = _filled_id_columns(curated)
        curated = _coerce_registry_numerics(curated)
        if len(curated) == 0:
            # The harmonize stage left a marker for a unit with nothing
            # to build from. The curate leaves one too, with the
            # entity's reason, and runs no step: none has an entity to
            # work on. An entity table without rows that records no
            # reason (written before markers) raises: rebuild it first.
            self._save_empty_marker(admin_id, recipe, label)
            return
        state = CurateState(
            recipe=recipe,
            entity_recipe=self.entity_recipe,
            admin_id=admin_id,
            verbose=self.verbose,
            timer=self._timer,
            curated=curated,
            save_statistics=self.save_statistics,
        )
        audit = None
        if self.audit_steps:
            audit = StepAudit('Curator', recipe_id, admin_id, {'curated': curated})
        trail = RowTrail('curate', rows_read=len(curated))

        for step_index, step_cfg in enumerate(pipeline):
            step_name = step_cfg.get('step')
            if not step_name:
                raise ValueError(
                    f"Pipeline entry is missing the 'step' key: {step_cfg!r}"
                )
            # A retired name runs its replacement, with a warning, and
            # the timer and audit carry the current name.
            step_name, fn = find_step(_STEP_REGISTRY, _load_steps, step_name)
            # Skip when disabled in the recipe (`enabled: false`) or named at the
            # call site (`skip_steps=[...]`). `enabled` is a control key, never a
            # step argument.
            if step_cfg.get('enabled', True) is False or step_name in self.skip_steps:
                if self.verbose:
                    print(f'  [skip] {step_name}')
                continue
            if fn is None:
                raise ValueError(
                    f"Unknown curate step: '{step_name}'. "
                    f'Registered steps: {", ".join(sorted(_STEP_REGISTRY))}.'
                )
            # `phase_override` is a control key like `enabled`: it tells
            # the phase-order check why this step runs out of order and
            # is never a step argument.
            params = {
                key: value
                for key, value in step_cfg.items()
                if key not in ('step', 'enabled', 'phase_override')
            }
            columns_before = frozenset(state.curated.columns)
            state = fn(state, **params)
            # A set difference on names: a declared step that adds a
            # column outside its `writes` is reported (io.steps).
            warn_undeclared_columns(
                step_name, fn, params, columns_before, state.curated.columns
            )
            if audit is not None:
                audit.after_step(
                    step_index, step_name, fn, params, {'curated': state.curated}
                )
            # One mark per recipe step (see the harmonizer's loop),
            # with the rows the step left (io.steps.RowTrail).
            step_label = f'step {step_index:02d} {step_name}'
            rows = trail.after(step_label, state.curated)
            if state.timer:
                state.timer.mark(step_label, rows=rows)

        if audit is not None:
            self.step_audit = audit.finish()
        require_filled_ids_kept(filled_ids, state.curated, label)
        refuse_unpermitted_columns(state.curated, label)
        combined = bool((self.recipe.get('save_to') or {}).get('combined', False))
        save_kwargs = {
            'combined': combined,
            'run_record': trail.record(recipe_id, admin_id, recipe),
        }
        if applied_patches:
            save_kwargs['file_metadata'] = {
                RECIPE_PATCHES_METADATA_KEY: json.dumps(applied_patches)
            }
        save_parquet(
            state.curated, get_output_path(self.recipe, admin_id), **save_kwargs
        )

    def _save_empty_marker(self, admin_id, recipe, label):
        """Leave a marker with the entity's reason, or raise.

        Parameters
        ----------
        admin_id : AdminId
            The unit curated.
        recipe : dict
            The recipe as the unit runs it (patches applied).
        label : str
            The recipe and unit, named in messages.

        Raises
        ------
        UnexplainedEmptySpineError
            When a file of the entity table has no rows and records no
            reason.
        """
        from openplaces.io.aggregate import inherit_empty_reason
        from openplaces.io.harmonizer.source_outputs import UnexplainedEmptySpineError
        from openplaces.io.ingester.empty_outputs import write_empty_marker
        from openplaces.io.readers import (
            EMPTY_DETAIL_KEY,
            EMPTY_REASON_KEY,
            list_entity_output_paths,
        )

        entity_id = self.entity_recipe.get('recipe_id', 'entity recipe')
        paths = list_entity_output_paths(self.entity_recipe, admin_id)
        inherited = inherit_empty_reason(paths)
        if inherited is None:
            raise UnexplainedEmptySpineError(
                f'{label}: {entity_id} has no rows for the unit and does not '
                'record why (a table written before markers existed). Rebuild '
                f'it first (python -m openplaces.flow.run_stage harmonize '
                f'{entity_id} {admin_id} --reprocess).'
            )
        warnings.warn(
            f'{label}: the entity table has no rows '
            f'({inherited[EMPTY_REASON_KEY]}); left a marker.'
        )
        trail = RowTrail('curate', rows_read=0)
        recipe_id = self.recipe.get('recipe_id', 'recipe')
        write_empty_marker(
            get_output_path(self.recipe, admin_id),
            inherited[EMPTY_REASON_KEY],
            inherited[EMPTY_DETAIL_KEY],
            run_record=trail.record(recipe_id, admin_id, recipe),
        )

    def show_random_entity(self):
        """Plot a random entity from the first configured admin unit.

        Delegates to :func:`openplaces.viz.maps.show_random_entity`.
        """
        from openplaces.viz.maps import show_random_entity

        admin_id = self.admin_ids[0] if self.admin_ids else None
        return show_random_entity(self.recipe, admin_id)


def curate(
    recipe: str | dict,
    admin_ids: str | list | None = None,
    reprocess: bool = False,
    verbose: bool = False,
    save_statistics: bool = False,
    skip_steps: str | list | set | None = None,
    cleanup: str | None = None,
    audit_steps: bool = False,
) -> None:
    """Instantiate and run curation for *recipe*.

    When ``save_statistics`` is True (or the recipe sets ``save_statistics:
    true``), curation steps write diagnostic tables to the cache (e.g.
    geometry-indicator quantiles and use-group separability) without changing
    the curated output.

    Pass ``skip_steps`` (a step name or a collection of names) to skip
    computation-intensive pipeline steps for this run without editing the recipe;
    a recipe step may also be disabled persistently with ``enabled: false``.

    ``cleanup='consumed'`` deletes the recipe's direct inputs after each
    admin unit finishes, iff every consumer in the recipe tree is complete.

    ``audit_steps`` runs in audit mode (see `Curator`): each unit's
    report is written beside its timer file.
    """
    Curator(
        recipe,
        admin_ids=admin_ids,
        verbose=verbose,
        save_statistics=save_statistics,
        skip_steps=skip_steps,
        audit_steps=audit_steps,
    ).curate(reprocess=reprocess, cleanup=cleanup)


__all__ = [
    'CurateState',
    'Curator',
    'EmptiedIdColumnError',
    'UnpermittedColumnError',
    'curate',
    'refuse_unpermitted_columns',
    'require_filled_ids_kept',
    'phase_order_violations',
    'step_phase',
    '_STEP_REGISTRY',
    '_STEP_PHASES',
    '_register',
]
