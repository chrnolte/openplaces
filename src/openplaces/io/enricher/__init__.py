"""
Recipe-driven entity enrichment.

Enrichment reads a harmonized entity spine plus one or more input recipes and
writes entity-keyed evidence tables beside the selected spine output.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd

from openplaces.core.schema import AdminId
from openplaces.io import read_parquet, release_unused_memory, save_parquet
from openplaces.io.aggregate import COVERAGE_ALL, read_partition_coverage
from openplaces.io.readers import get_admin_ids, get_entities
from openplaces.io.steps import (
    RowTrail,
    StepAudit,
    current_step_name,
    find_step,
    make_loader,
    make_register,
)
from openplaces.recipe import (
    find_entity_recipe_id,
    get_output_path,
    get_recipe_by_id,
    get_save_admin_level,
)
from openplaces.table import require_unique_index
from openplaces.timing import get_timer


@dataclass
class EnrichState:
    """Mutable container passed through every enrich pipeline step.

    Parameters
    ----------
    recipe
        Loaded enrichment recipe.
    entity_recipe
        Loaded concrete entity recipe being enriched.
    admin_id
        Current admin unit being processed.
    verbose
        Print per-step progress messages.
    timer
        Timing helper.
    spine
        Harmonized entity spine.
    evidence
        Entity-keyed evidence table being built.
    metadata
        Step-specific intermediate data.
    reprocess
        Whether this run was invoked with `reprocess=True`. Lets a step
        decide whether to reuse a cached artifact it saved on a prior run
        (e.g. `enrich_parcels_from_reference_crosswalk`'s crosswalk sidecar)
        instead of always recomputing.
    grid_cache
        Work a raster step may reuse across the steps of this unit: the
        spine reprojected to a raster's CRS and the spine burned onto a
        raster window (`zonal.sample_raster` with `method='rasterized'`).
        Lives as long as the state, one admin unit, and is cleared when
        the unit's pipeline ends.
    entities
        The entities a step is asked to measure, or None for the whole
        spine. Set by the series loop for one period, and only for a
        step that measures each entity on its own
        (`measures_each_entity_alone`), whose value then cannot depend
        on which other entities share the run; other steps never see
        it set.
    """

    recipe: dict
    entity_recipe: dict
    admin_id: AdminId
    verbose: bool
    timer: object | None
    spine: pd.DataFrame
    evidence: pd.DataFrame
    metadata: dict = field(default_factory=dict)
    reprocess: bool = False
    grid_cache: dict = field(default_factory=dict)
    entities: pd.Index | None = None


#: Maps step name strings (as used in recipe ``pipeline`` sections) to the
#: callable that implements that step. Filled by ``@_register``; the step
#: submodules are imported by ``_load_steps`` when a step is first
#: dispatched, subpackages skipped so the heavy ``detectors`` stay out of
#: the import (see ``io.steps``).
_STEP_REGISTRY: dict[str, Callable] = {}
_register = make_register(_STEP_REGISTRY)
_load_steps = make_loader(__name__, __path__)

# Footer-coverage sentinel: the evidence file covers all admin units.
# Defined in io.aggregate so lower-layer lifecycle checks share it.
_COVERAGE_ALL = COVERAGE_ALL


def _recipe_entity_type(recipe: dict) -> str:
    """Return the entity type targeted by an enrichment recipe."""
    entity = recipe.get('entity')
    if entity is None:
        raise ValueError("Enrich recipes require 'entity'.")
    return str(entity.entity_type)


def _resolve_entity_recipe(
    recipe: dict,
    entity_recipe_id: str | dict | None = None,
) -> dict:
    """Resolve the concrete entity recipe for an enrichment run."""
    if isinstance(entity_recipe_id, dict):
        return entity_recipe_id
    if isinstance(entity_recipe_id, str):
        return get_recipe_by_id(entity_recipe_id)

    recipe_id = find_entity_recipe_id(
        recipe.get('admin_id'),
        _recipe_entity_type(recipe),
        stage='harmonize',
        source_id='spine',
        silent=True,
    )
    if recipe_id is None:
        raise ValueError(
            f'No entity recipe found for enrichment recipe {recipe.get("dataset")}.'
        )
    return get_recipe_by_id(recipe_id)


def lookup_step(step_name: str) -> Callable:
    """The registered enrich step named *step_name*.

    Raises
    ------
    ValueError
        For a name no step module registers.
    """
    # A retired name finds its replacement, with a warning.
    _, fn = find_step(_STEP_REGISTRY, _load_steps, step_name)
    if fn is None:
        raise ValueError(
            f"Unknown enrich step: '{step_name}'. "
            f'Registered steps: {", ".join(sorted(_STEP_REGISTRY))}.'
        )
    return fn


def expand_year_steps(pipeline: list[dict]) -> list[dict]:
    """Unroll pipeline steps that declare ``years: [first, last]``.

    An annual product wants the same step once per year, and a recipe
    that spells out 28 years of three layers is 300 lines nobody reads.
    A step carrying ``years`` is repeated for every year in the inclusive
    range, with the literal ``{year}`` substituted in every string value
    (``raster_key``, ``column``, ``layer``, ...) and the ``year`` key set
    to the integer. A step without ``years`` passes through unchanged, and
    the order of the pipeline is preserved.
    """
    expanded: list[dict] = []
    for step_cfg in pipeline:
        if 'years' not in step_cfg:
            expanded.append(step_cfg)
            continue
        first, last = step_cfg['years']
        template = {k: v for k, v in step_cfg.items() if k != 'years'}
        for year in range(int(first), int(last) + 1):
            unrolled = {
                k: v.replace('{year}', str(year)) if isinstance(v, str) else v
                for k, v in template.items()
            }
            unrolled['year'] = year
            expanded.append(unrolled)
    return expanded


class Enricher:
    """Run an enrichment recipe for one or more admin units."""

    # Class defaults, so an instance built without __init__ runs as
    # before: audit mode off, no report.
    audit_steps = False
    step_audit = None

    def __init__(
        self,
        recipe: str | dict,
        admin_ids: str | list | None = None,
        entity_recipe_id: str | dict | None = None,
        verbose: bool = False,
        audit_steps: bool = False,
    ):
        """Set up enrichment of one recipe.

        Parameters
        ----------
        recipe : str or dict
            An enrich recipe, by id or loaded.
        admin_ids : str, list, or None
            Units to enrich; deeper ids restrict a unit to those parts.
        entity_recipe_id : str, dict, or None
            The harmonize recipe to enrich, when the recipe's own
            `entity_recipe` is to be replaced.
        verbose : bool
            Print progress messages.
        audit_steps : bool
            Hash every evidence and spine column after each step and
            report what a step changed outside its declared writes
            (`io.steps.StepAudit`). The report is kept on `step_audit`
            and written beside the unit's timer file. Off by default,
            and then free.
        """
        self.audit_steps = audit_steps
        self.step_audit = None
        if isinstance(recipe, str):
            recipe = get_recipe_by_id(recipe)
        if recipe is None:
            raise ValueError(
                '`recipe` must be a recipe dict or a valid recipe ID string.'
            )
        stage = recipe.get('stage', 'ingest')
        if stage != 'enrich':
            raise ValueError(
                f"Recipe stage is '{stage}', expected 'enrich'. "
                'Pass an enrichment recipe, not an ingest or harmonize recipe.'
            )

        self.recipe = recipe
        if recipe.get('series'):
            # Refuse a malformed series recipe (above all one without
            # requests) before any spine is read.
            from openplaces.io.enricher.series import request_sources, series_layers

            series_layers(recipe)
            request_sources(recipe)
            if audit_steps:
                raise ValueError('audit_steps covers the wide mode only.')
        self.entity_recipe = _resolve_entity_recipe(recipe, entity_recipe_id)
        if self.entity_recipe.get('stage') != 'harmonize':
            raise ValueError(
                "Enrich 'entity_recipe_id' must reference a harmonization recipe."
            )
        self.verbose = verbose
        self._timer = None
        self.admin_ids = self._resolve_admin_ids(admin_ids)

    @property
    def _process_level(self) -> int:
        process_by = self.recipe.get('process_by') or {}
        if 'admin_level' in process_by:
            return process_by['admin_level']
        return get_save_admin_level(self.entity_recipe)

    def _resolve_admin_ids(self, admin_ids: str | list | None) -> list[str]:
        """Resolve requested admin IDs to process-level IDs.

        Admin IDs deeper than the process level (e.g. a town within a
        county-level recipe) are grouped under their process-level
        ancestor in `self.sub_admin_ids`, which restricts both the spine
        rows processed and the coverage-aware skip checks to those units.
        """
        process_level = self._process_level
        recipe_admin_id = self.entity_recipe['admin_id']
        self.sub_admin_ids: dict[str, list[str]] = {}

        if admin_ids is None:
            return get_admin_ids(process_level, admin_id=recipe_admin_id)

        if isinstance(admin_ids, str | AdminId):
            admin_ids = [admin_ids]

        admin_ids = [
            aid if isinstance(aid, AdminId) else AdminId(aid) for aid in admin_ids
        ]
        expanded: list[str] = []
        for aid in admin_ids:
            if aid.get_level() < process_level:
                expanded += get_admin_ids(process_level, admin_id=aid)
            elif aid.get_level() == process_level:
                expanded.append(str(aid))
            else:
                parent = str(AdminId(*aid.levels[:process_level]))
                self.sub_admin_ids.setdefault(parent, []).append(str(aid))
                expanded.append(parent)

        expanded = list(dict.fromkeys(expanded))

        # A full process-level request supersedes sub-level subsets.
        full = [aid for aid in admin_ids if aid.get_level() <= process_level]
        for parent in list(self.sub_admin_ids):
            if any(full_id.is_parent_or_equal_of(AdminId(parent)) for full_id in full):
                del self.sub_admin_ids[parent]

        invalid = [
            aid
            for aid in expanded
            if not recipe_admin_id.is_parent_or_equal_of(AdminId(aid))
        ]
        if invalid:
            raise ValueError(
                f'Admin IDs are not children of entity_recipe admin_id '
                f'({recipe_admin_id}): {invalid}'
            )

        return expanded

    def enrich(
        self,
        reprocess: bool = False,
        cleanup: str | None = None,
        include_images: bool = False,
        rerun_covered: bool = False,
    ) -> None:
        """Run enrichment for all configured admin IDs.

        Parameters
        ----------
        reprocess : bool
            If True, re-run even when existing evidence covers the request,
            and tell the steps so (a step may then rebuild a cache it would
            otherwise reuse, such as the parcel crosswalk).
        rerun_covered : bool
            If True, run a unit whose existing evidence covers the request,
            without the rest of what *reprocess* does. The workflow passes
            it: its outputs are kept for the job to judge (`update()`), and
            the job record (`flow.job_record`) has already decided the job
            must run, so an existing output is no reason to stop.
        cleanup : str, optional
            ``'consumed'`` reclaims this recipe's direct inputs after each
            admin unit finishes. The image cache is deleted only when
            *include_images* opts in AND every enrich recipe sharing the
            ``image_recipe`` has complete evidence for the unit (standard
            consumer refcounting — a partial coverage footer blocks it).
        include_images : bool
            Opt-in for image-cache deletion (paid re-fetch); falls back to
            retention.cleanup.include_images.
        """
        if cleanup not in (None, 'consumed'):
            raise ValueError(f"Unknown cleanup mode: {cleanup!r} (use 'consumed').")
        for admin_id_str in self.admin_ids:
            admin_id = AdminId(admin_id_str)
            sub_admin_ids = self.sub_admin_ids.get(admin_id_str)
            out_path = get_output_path(
                self.recipe,
                admin_id,
                entity_recipe_id=self.entity_recipe,
            )
            # A series table is never "covered" as a whole: its rows are
            # the record of done, and the run itself finds the missing
            # pairs (io.enricher.series).
            if (
                not reprocess
                and not rerun_covered
                and not self.recipe.get('series')
                and self._is_covered(out_path, sub_admin_ids)
            ):
                if self.verbose:
                    print(f'[skip] {admin_id}: enrichment output exists.')
                continue
            if self.verbose:
                print(f'[enrich] {admin_id}')
                if sub_admin_ids:
                    print(f'  restricted to: {", ".join(sub_admin_ids)}')
            self._timer = get_timer(
                'Enricher',
                admin_id=str(admin_id),
                verbose=self.verbose,
                overwrite=True,
            )
            self._enrich_one(admin_id, sub_admin_ids, reprocess=reprocess)
            self._timer.finish()
            if cleanup == 'consumed':
                from openplaces.io.cleanup import cleanup_consumed_inputs

                cleanup_consumed_inputs(
                    self.recipe,
                    admin_id,
                    include_images=include_images,
                    verbose=self.verbose,
                )
            release_unused_memory()

    @staticmethod
    def _read_coverage(out_path) -> set[str] | None:
        """Return the admin units covered by existing output.

        None means complete coverage: either the file records the
        `_COVERAGE_ALL` sentinel, or it predates coverage tracking.
        """
        coverage = read_partition_coverage(out_path)
        if not coverage or _COVERAGE_ALL in coverage:
            return None
        return coverage

    def _is_covered(self, out_path, sub_admin_ids: list[str] | None) -> bool:
        """Check whether existing output already covers the request."""
        if not out_path.exists():
            return False
        coverage = self._read_coverage(out_path)
        if coverage is None:
            return True
        return sub_admin_ids is not None and set(sub_admin_ids) <= coverage

    @staticmethod
    def _restrict_to_sub_admins(spine, sub_admin_ids: list[str] | None):
        """Subset a process-level spine to the requested sub-admin units.

        A run naming units deeper than the process level (e.g. two towns of
        a county-level recipe) writes a coverage footer listing exactly
        those units, so the evidence it writes has to match: enriching the
        whole county but recording two towns would overstate what a later
        skip check may rely on.

        The restriction is by the spine's own containing-unit column
        (`admin{level}_id`, assigned by the harmonize step
        `link_geographic_ids`). A spine that carries no such column cannot
        be split, so the full unit is processed and the caller's coverage
        footer stays honest by covering it.
        """
        if not sub_admin_ids:
            return spine
        levels = {AdminId(aid).get_level() for aid in sub_admin_ids}
        if len(levels) != 1:
            return spine
        column = f'admin{levels.pop()}_id'
        if column not in spine.columns:
            return spine
        return spine[spine[column].isin(set(sub_admin_ids))]

    def _enrich_one(
        self,
        admin_id: AdminId,
        sub_admin_ids: list[str] | None = None,
        reprocess: bool = False,
    ) -> None:
        pipeline = self.recipe.get('pipeline')
        if not pipeline:
            warnings.warn(
                f"Recipe has no 'pipeline' section; nothing to do for {admin_id}."
            )
            return

        # Through get_entities, not a raw read_parquet of the output path:
        # a split (attribute-only) spine declares save_to: geometry: false
        # and its geometry is resolved via the entity_recipe chain -- a raw
        # read would find no `_geo` sidecar (or a stale pre-split one).
        spine = get_entities(
            self.entity_recipe,
            admin_id,
            geom=bool(self.recipe.get('spine_geom')),
        )
        if spine.empty and sub_admin_ids is None:
            # The unit has none of the entity: the evidence file is a
            # marker carrying the spine's reason, so the job's output
            # exists and says why it holds nothing.
            self._save_empty_marker(admin_id)
            return
        spine = self._restrict_to_sub_admins(spine, sub_admin_ids)
        if spine.empty:
            # Either the sub-units really hold no entities, or their ids do
            # not match the spine's column. Both produce no evidence, so say
            # so rather than letting a silent no-op read as a finished run.
            warnings.warn(
                f'No {admin_id} entities matched '
                f'{", ".join(sub_admin_ids or [])}; nothing to enrich.',
                stacklevel=2,
            )
            return
        # Evidence is written back onto the spine index, so a repeated
        # label would attach one step's prediction to the wrong row.
        recipe_id = self.recipe.get('recipe_id', 'recipe')
        require_unique_index(spine, f'enrich {recipe_id} for {admin_id}')
        evidence = pd.DataFrame(index=spine.index)

        state = EnrichState(
            recipe=self.recipe,
            entity_recipe=self.entity_recipe,
            admin_id=admin_id,
            verbose=self.verbose,
            timer=self._timer,
            spine=spine,
            evidence=evidence,
            reprocess=reprocess,
        )

        if self.recipe.get('series'):
            from openplaces.io.enricher.series import run_series

            try:
                run_series(self, state, sub_admin_ids, reprocess)
            finally:
                state.grid_cache.clear()
            return

        # The evidence table is indexed on the spine, so its rows start
        # as the spine's (io.steps.RowTrail).
        trail = RowTrail('enrich', rows_read=len(evidence))
        try:
            state = self._run_steps(state, pipeline, trail)
        finally:
            # Burned grids are worth keeping across the years of one
            # unit only; release them before the save and the next unit.
            state.grid_cache.clear()

        out_path = get_output_path(
            self.recipe,
            admin_id,
            entity_recipe_id=self.entity_recipe,
        )
        evidence = state.evidence
        coverage = [_COVERAGE_ALL]
        if sub_admin_ids is not None:
            coverage = self._merged_coverage(out_path, sub_admin_ids)
            if out_path.exists():
                evidence = self._merge_evidence(
                    read_parquet(out_path),
                    evidence,
                    state.metadata.get('attempted_keys'),
                )
                trail.after('merged with the saved evidence', evidence)
        save_parquet(
            evidence,
            out_path,
            file_metadata={'openplaces:partitions': json.dumps(sorted(coverage))},
            run_record=trail.record(recipe_id, admin_id, self.recipe),
        )
        # Resume checkpoints are superseded by the saved evidence.
        for checkpoint in state.metadata.get('checkpoints', []):
            checkpoint.delete()

    def _save_empty_marker(self, admin_id) -> None:
        """Leave a marker with the entity spine's reason, or raise.

        Parameters
        ----------
        admin_id : AdminId
            The unit enriched.

        Raises
        ------
        UnexplainedEmptySpineError
            When the spine has no rows for the unit and does not record
            why.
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
        inherited = inherit_empty_reason(
            list_entity_output_paths(self.entity_recipe, admin_id)
        )
        if inherited is None:
            raise UnexplainedEmptySpineError(
                f'enrich {self.recipe.get("recipe_id")} for {admin_id}: '
                f'{entity_id} has no rows for the unit and does not record why. '
                'Rebuild it first.'
            )
        out_path = get_output_path(
            self.recipe, admin_id, entity_recipe_id=self.entity_recipe
        )
        trail = RowTrail('enrich', rows_read=0)
        write_empty_marker(
            out_path,
            inherited[EMPTY_REASON_KEY],
            inherited[EMPTY_DETAIL_KEY],
            run_record=trail.record(
                self.recipe.get('recipe_id', 'recipe'), admin_id, self.recipe
            ),
        )

    def _run_steps(
        self, state: EnrichState, pipeline: list[dict], trail: RowTrail | None = None
    ) -> EnrichState:
        """Run the unrolled *pipeline* on *state*, one step after another.

        *trail* records the evidence rows after each step; a new one is
        used when none is given.
        """
        if trail is None:
            trail = RowTrail('enrich', rows_read=len(state.evidence))
        audit = None
        if self.audit_steps:
            audit = StepAudit(
                'Enricher',
                self.recipe.get('recipe_id', 'recipe'),
                state.admin_id,
                {'evidence': state.evidence, 'spine': state.spine},
            )
        for step_index, step_cfg in enumerate(expand_year_steps(pipeline)):
            step_name = step_cfg.get('step')
            if not step_name:
                raise ValueError(
                    f"Pipeline entry is missing the 'step' key: {step_cfg!r}"
                )
            # `enabled` is a control key, never a step argument: the same
            # convention the Curator applies, so a recipe can document a
            # step whose inputs are not ingested yet without running it.
            if step_cfg.get('enabled', True) is False:
                if self.verbose:
                    print(f'  [skip] {step_name}')
                continue
            fn = lookup_step(step_name)
            # The steps are loaded now, so a retired name translates;
            # the timer and audit carry the current name.
            step_name = current_step_name(step_name)
            params = {k: v for k, v in step_cfg.items() if k not in ('step', 'enabled')}
            state = fn(state, **params)
            if audit is not None:
                audit.after_step(
                    step_index,
                    step_name,
                    fn,
                    params,
                    {'evidence': state.evidence, 'spine': state.spine},
                )
            # One mark per recipe step (see the harmonizer's loop).
            step_label = f'step {step_index:02d} {step_name}'
            rows = trail.after(step_label, state.evidence)
            if state.timer:
                state.timer.mark(step_label, rows=rows)
        if audit is not None:
            self.step_audit = audit.finish()
        return state

    def _merged_coverage(self, out_path, sub_admin_ids: list[str]) -> list[str]:
        """Union the run's admin units with existing footer coverage."""
        if not out_path.exists():
            return list(sub_admin_ids)
        existing = self._read_coverage(out_path)
        if existing is None:
            # Complete before this run; updating units keeps it complete.
            return [_COVERAGE_ALL]
        return sorted(existing | set(sub_admin_ids))

    @staticmethod
    def _merge_evidence(
        existing: pd.DataFrame,
        new: pd.DataFrame,
        attempted_keys: set | None,
    ) -> pd.DataFrame:
        """Update existing evidence with rows attempted in this run.

        Rows whose keys were attempted (images processed, even when the
        result is missing) take the new values; all other rows keep the
        existing evidence.

        The result spans the union of both indexes. A sub-admin run hands
        in only its own towns (`_restrict_to_sub_admins`), while the file
        on disk may hold every town enriched before it, and the coverage
        footer written beside the result claims all of them. Building the
        result on the new frame's index alone dropped the earlier towns'
        rows while the footer still reported them covered, so they were
        never regenerated.
        """
        index = existing.index.union(new.index, sort=False)
        new = new.reindex(index)
        existing = existing.reindex(index)
        if attempted_keys is None:
            return new.combine_first(existing)
        merged = new.copy()
        keep = ~merged.index.isin(attempted_keys)
        for column in merged.columns.intersection(existing.columns):
            merged.loc[keep, column] = existing.loc[keep, column]
        return merged


def enrich(
    recipe: str | dict,
    admin_ids: str | list | None = None,
    entity_recipe_id: str | dict | None = None,
    reprocess: bool = False,
    verbose: bool = False,
    cleanup: str | None = None,
    include_images: bool = False,
    rerun_covered: bool = False,
    audit_steps: bool = False,
) -> None:
    """Instantiate and run enrichment for *recipe*.

    ``cleanup='consumed'`` reclaims direct inputs after each admin unit;
    image caches additionally require ``include_images`` (or the
    retention.cleanup.include_images config) and complete evidence from
    every enrich recipe sharing the ``image_recipe``. ``rerun_covered``
    runs a unit whose evidence exists without forcing ``reprocess``
    (see `Enricher.enrich`). ``audit_steps`` runs in audit mode (see
    `Enricher`; wide recipes only): each unit's report is written beside
    its timer file.
    """
    Enricher(
        recipe,
        admin_ids=admin_ids,
        entity_recipe_id=entity_recipe_id,
        verbose=verbose,
        audit_steps=audit_steps,
    ).enrich(
        reprocess=reprocess,
        cleanup=cleanup,
        include_images=include_images,
        rerun_covered=rerun_covered,
    )


__all__ = [
    'EnrichState',
    'Enricher',
    'enrich',
    'lookup_step',
    '_STEP_REGISTRY',
    '_register',
]
