"""
RecipeDAG: the recipe dependency graph behind orchestration.

Wraps get_recipe_dependencies and get_output_path so the recipes stay the
single source of truth: adding an enrichment recipe to a curation pipeline
automatically adds its jobs. An image recipe it names is configuration
only (the imagery is fetched in memory and never written), so it is a
dependency edge, never a job (see writes_nothing); so is a held recipe
another one names (see is_upstream_job), and an enrich recipe adding
the evidence of a source the run excluded or holds (see
adds_left_out_source). Consumed by
workflow/Snakefile; imports nothing from snakemake, so the library works
without it.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from openplaces.core.constants import RECIPE_STAGES
from openplaces.core.held_recipes import is_held
from openplaces.core.schema import AdminId
from openplaces.geo.link import get_entity_link_path
from openplaces.io.cleanup import _relative_posix, _walk_dag
from openplaces.io.ingester.scope import crosswalk_coverage
from openplaces.io.readers import is_unexplained_empty
from openplaces.recipe import (
    NATIONAL_RECIPE,
    apply_recipe_patches,
    get_output_path,
    get_process_admin_level,
    get_recipe_by_id,
    get_recipe_dependencies,
    get_recipe_retention,
    get_save_admin_level,
)

# 'deliver' is not a recipe stage (recipes rank ingest < harmonize <
# enrich < curate, core.constants.RECIPE_STAGES). It is a job this
# graph derives from the target recipe's own `share: delivery:` block:
# pool the region's curated files into the shareable bundle, once,
# after every county is built. 'validate' follows it the same way: it
# re-scores a shipped region by executing the validation notebooks the
# recipe's `validation:` block declares for that region, then
# regenerates the docs tables.
STAGES = (*RECIPE_STAGES, 'deliver', 'validate')

# Node fill colors per stage in to_mermaid() (pastel, dark text)
_STAGE_COLORS = {
    'ingest': '#cfe2f3',
    'harmonize': '#d9ead3',
    'enrich': '#fff2cc',
    'curate': '#f4cccc',
    'deliver': '#e6d0f0',
    'validate': '#d0e0e3',
}

# File the validate job writes into the region's accuracies/ folder
# once every notebook has run: its declared output, and the record of
# which notebooks ran and how each ended.
VALIDATION_MANIFEST_SUFFIX = 'validation-run.json'


@dataclass(frozen=True)
class StageNode:
    """One orchestrated job: a (stage, recipe, admin unit, region) tuple.

    `region` is set on 'deliver' and 'validate' jobs only. It is part of
    a delivery job's identity because two declared regions can roll up
    to the same admin unit (the footprint recipe ships both an eastern
    and a western North Carolina bundle, and two Boston ones): keyed on
    the unit alone the two nodes are indistinguishable, so the second
    never shipped.
    """

    stage: str
    recipe_id: str
    admin_id: str | None
    region: str | None = None


def rule_name(node: StageNode) -> str:
    """Snakemake rule name of one job (used by the Snakefile and --forcerun).

    Hyphens are kept, so a rule reads `ingest_US_parcel-nconemap-2025_US-NC-CM`
    rather than flattening every id into underscores. Snakemake's `name:`
    directive accepts them -- a rule name is not required to be a Python
    identifier -- and the flattened form was actively harmful: an admin id
    rendered as `US_NC_BS` matches no search for `US-NC-BS`, which is how a
    stale identifier survived a repository-wide sweep of the real ones.
    """
    raw = f'{node.stage}_{node.recipe_id}_{node.admin_id or "global"}'
    # Sibling regions on one admin unit would otherwise share a rule
    # name, and Snakemake keeps only the last rule of a given name.
    if node.region:
        raw += f'_{node.region}'
    return re.sub(r'[^0-9a-zA-Z_-]', '_', raw)


def group_name(node: StageNode) -> str | None:
    """Snakemake group of one job: its family, the stage and recipe.

    Every admin unit of a family shares the name, so a profile that sets
    `group-components` for it bundles that many of the family's jobs
    into one cluster job (`harmonize_US_parcel-spine-2026`; the SCC
    profile lists the families it bundles). A run without a
    `group-components` entry for the family submits one job per unit,
    as an ungrouped rule would, and a local run ignores groups.

    Jobs without an admin unit (a global ingest, the deliver and
    validate jobs, which run once per region and for long) have no
    group: bundling them would only delay them.

    Parameters
    ----------
    node : StageNode
        The job.

    Returns
    -------
    str or None
        The group name, or None for a job that is never grouped.
    """
    if node.stage not in RECIPE_STAGES or not node.admin_id:
        return None
    return re.sub(r'[^0-9a-zA-Z_-]', '_', f'{node.stage}_{node.recipe_id}')


def needs_rerun(outputs, inputs) -> bool:
    """Whether a job's files on disk call for running it, by mtime.

    The Snakefile asks this of each unit of a batched ingest, so the
    batch declares and ingests only those units. Snakemake decides per
    job, and a batch is one job: rerun for one unit, it rewrote every
    unit and marked every consumer of every unit for a rerun. The test
    mirrors the mtime rerun trigger, per unit: an output missing, an
    input missing (another job of the run will write it), or an input
    newer than the oldest output. An output with no rows and no recorded
    reason (`readers.is_unexplained_empty`, a footer read) is not a
    build either, so its unit is ingested again.

    Parameters
    ----------
    outputs, inputs : iterable of path-like
        The unit's own ingest files, sidecars included.

    Returns
    -------
    bool
    """
    out_times = []
    for path in outputs:
        try:
            out_times.append(os.stat(path).st_mtime)
        except FileNotFoundError:
            return True
        # A `_geo` sidecar carries no reason of its own; its attribute
        # file is the one that says.
        if not Path(path).stem.endswith(('_geo', '_geo_simplified')) and (
            is_unexplained_empty(path)
        ):
            return True
    if not out_times:
        return True
    oldest = min(out_times)
    for path in inputs:
        try:
            if os.stat(path).st_mtime > oldest:
                return True
        except FileNotFoundError:
            return True
    return False


def primary_output_path(recipe, admin_id=None):
    """The file a recipe's job writes for one admin unit.

    A recipe whose `aggregate_by: single_file` folds its partitions into
    one `_all` file per unit writes that file and nothing else, so the
    graph must name it the way `get_entities` reads it. Without this the
    job was scheduled against a file no run produces, and "completed"
    with its output missing.
    """
    partition_id = None
    if (recipe.get('aggregate_by') or {}).get('single_file'):
        partition_id = 'all'
    return get_output_path(recipe, admin_id=admin_id, partition_id=partition_id)


def writes_nothing(recipe) -> bool:
    """True for a recipe that is configuration only and has no job.

    An image recipe (entity type `image`) declares camera settings for
    the enrichment steps that name it in `image_recipe`; the imagery is
    fetched in memory during enrichment and never written, because the
    provider's terms forbid caching it. It therefore has no ingest job
    and no output file: scheduling one would run a stage that writes
    nothing and fail on the missing output, or worse, spend the billed
    requests first. The graph keeps the recipe as a dependency edge (so
    excluding an enrich recipe still prunes its image recipe) and
    nothing else.
    """
    entity = recipe.get('entity')
    if isinstance(entity, dict):
        entity_type = entity.get('entity_type')
    else:
        # A loaded recipe carries a core.schema.Entity here, whose
        # entity_type is an EntityType wrapping the string.
        entity_type = getattr(entity, 'entity_type', None)
        entity_type = getattr(entity_type, 'entity_type', entity_type)
    return entity_type == 'image'


def is_upstream_job(recipe_id: str, recipe) -> bool:
    """True when a recipe another recipe names gets a job of its own.

    False for a recipe that writes nothing (`writes_nothing`) and for a
    held one (`openplaces.core.held_recipes`). A held recipe may still
    be named by an explicit `recipe_id:`, and the step reading it uses
    whatever output a person ingested by hand (or skips the unit when
    there is none), but the graph never schedules its ingest or
    declares its output as an input. Before this check the building
    spine's explicit permit join made the Shovels ingest a job for
    every unit in scope, Lake County FL included, and through it marked
    the unit's spines and curated transactions for a rerun.

    Parameters
    ----------
    recipe_id : str
        The named recipe's id.
    recipe : dict
        The named recipe, loaded.

    Returns
    -------
    bool
    """
    return not (writes_nothing(recipe) or is_held(recipe_id, recipe))


def adds_left_out_source(recipe, admin_id, exclude_recipe_ids, load_recipe) -> bool:
    """True for an enrich recipe whose source the run excluded or holds.

    An enrich recipe adds one source's evidence to a spine, so without
    that source it has nothing to add or refresh. Excluding or holding
    the source gives the source no job (`is_upstream_job`), but the
    enrich recipe is named by the curation directly and kept its own,
    with only the excluded edge dropped. Its output, older than the
    spine it also reads, then reran on every spine rebuild: the
    placeslab lane (`US_parcel_parcel-placeslab-fmv2026`, whose ingest
    the local profile excludes) did so for every washington-dc county
    (2026-10-24). A consumer reading such an output still runs, on
    whatever file exists, exactly as it does for an excluded ingest.

    Only enrich recipes are tested: a harmonize recipe reading an
    excluded source among others still has the others to build from.

    Parameters
    ----------
    recipe : dict
        The enrich recipe, loaded.
    admin_id : AdminId or None
        The job's admin unit, at the recipe's save level.
    exclude_recipe_ids : set of str
        The run's excluded recipe ids.
    load_recipe : callable
        Loads a recipe by id; may raise for a held recipe whose file
        is absent.

    Returns
    -------
    bool
    """
    if not isinstance(recipe, dict) or recipe.get('stage') != 'enrich':
        return False
    try:
        # Unpruned, so that the excluded edge is still there to see
        edges = get_recipe_dependencies(recipe, admin_id=admin_id)
    except Exception:  # noqa: BLE001 - unresolvable, keep the job
        return False
    for edge in edges:
        upstream_id = edge.upstream_recipe_id
        if not upstream_id:
            continue
        if upstream_id in exclude_recipe_ids:
            return True
        try:
            upstream = load_recipe(upstream_id)
        except Exception:  # noqa: BLE001 - a held file may be absent
            upstream = None
        if is_held(upstream_id, upstream if isinstance(upstream, dict) else None):
            return True
    return False


def node_key(node: StageNode) -> tuple:
    """Identity of one job: (recipe, admin unit, region).

    The stage is not part of it, because a recipe has exactly one, and
    the region is None everywhere except a delivery or validation job.
    A validation job shares its recipe, unit and region with the
    delivery it scores, so its key carries the stage as a fourth part.

    Parameters
    ----------
    node : StageNode
        The job.

    Returns
    -------
    tuple
    """
    if node.stage == 'validate':
        return (node.recipe_id, node.admin_id, node.region, node.stage)
    return (node.recipe_id, node.admin_id, node.region)


def validation_manifest_path(recipe, region: str) -> Path:
    """The file a validate job writes once every notebook has run.

    It sits in the region's accuracies/ folder, beside the tables the
    notebooks write, and records which notebooks ran and how each ended.

    Parameters
    ----------
    recipe : str or dict
        Curate recipe id or dict.
    region : str
        Delivery region id.

    Returns
    -------
    pathlib.Path
    """
    from openplaces.io.delivery import delivery_accuracy_dir
    from openplaces.recipe import get_recipe_id

    if isinstance(recipe, str):
        recipe = get_recipe_by_id(recipe)
    accuracies = delivery_accuracy_dir(recipe, region=region)
    return accuracies / f'{get_recipe_id(recipe)}_{VALIDATION_MANIFEST_SUFFIX}'


def parse_deliver_config(value) -> bool | None:
    """Read a `--config deliver=...` value as the DAG's tri-state flag.

    None (the key absent) lets `RecipeDAG` decide from the run's scope;
    anything else is an explicit override.

    Snakemake types a config value by its literal form, so
    `deliver=false` arrives as the string 'false' but `deliver=0` arrives
    as the integer 0. A string-only test skipped the integer form, which
    then read as None and let an unscoped run ship and overwrite every
    declared bundle. Everything that is not already a bool is normalized
    through its string form instead.

    The same reading applies to `--config validate=...`.

    Parameters
    ----------
    value : bool, str, int or None
        The raw config value.

    Returns
    -------
    bool or None
        True/False for an explicit override, None when *value* is None.
    """
    if value is None or isinstance(value, bool):
        return value
    return str(value).strip().lower() in ('1', 'true', 'yes')


class RecipeDAG:
    """Dependency graph of every job needed to build a terminal recipe.

    Parameters
    ----------
    target_recipe_id : str
        Terminal recipe (e.g. 'US_footprint-cheer-2026').
    admin_ids : list of str, optional
        Admin units in scope. Coarser IDs are used as-is; each node's
        admin unit is truncated to its recipe's save level. None builds a
        DAG of admin-independent nodes only (auto-discovered references
        stay unresolved).
    exclude_recipe_ids : set of str, optional
        Recipe IDs to prune from the graph, along with everything only
        reachable through them (e.g. an opt-in enrichment lane and its own
        upstream ingest recipe). Composes with 'reference_parcel_recipe_id'/
        'image_recipe'/etc. edges automatically -- nothing further needs to
        be excluded by name. See `openplaces.recipe.get_recipe_dependencies`.
        An enrich recipe adding an excluded or held source's evidence
        gets no job and is no job's declared input either, even when
        the curation names it directly (`adds_left_out_source`); the
        jobs dropped that way are listed in `left_out`.
    deliver : bool, optional
        Force the delivery job on or off. None (default) decides from scope:
        the bundle is built when the run covers the region the target recipe
        declares, and skipped when it does not, so a scoped debug run leaves
        the shipped files alone. See `_delivery_in_scope`.
    validate : bool, optional
        Force the validation jobs on or off. None (default) follows
        *deliver*: a region that ships is re-scored, under the same
        scope rules. A region is validated only when its recipe declares
        notebooks for it (`validation: notebooks:`).
    """

    def __init__(
        self,
        target_recipe_id: str,
        admin_ids: list[str] | None = None,
        exclude_recipe_ids: set[str] | None = None,
        deliver: bool | None = None,
        validate: bool | None = None,
    ):
        self.target_recipe_id = target_recipe_id
        self.exclude_recipe_ids = set(exclude_recipe_ids or ())
        self._produced_paths_cache: set[str] | None = None
        # Kept untruncated: the scope test below compares what was asked for,
        # not what it was narrowed to.
        self.requested_admin_ids = [str(a) for a in (admin_ids or [])]
        self._recipes: dict[str, dict] = {}
        self._left_out_cache: dict[tuple, bool] = {}
        self._coverage_cache: dict[str, set[str] | None] = {}
        # (stage, recipe_id, admin_id, region) of each enrich job left
        # out because its source is excluded or held
        self.left_out: set[tuple] = set()
        # Node key of each job dropped because a more admin-specific
        # recipe writes the same file, mapped to the kept job's key
        self._shadowed: dict[tuple, tuple] = {}
        target = self._recipe(target_recipe_id)
        target_level = get_save_admin_level(target)
        if not admin_ids and deliver is not False:
            # A recipe that declares a delivery region already says what
            # "everything" means for it, so an unscoped run builds that
            # region rather than a single admin-independent node it has no
            # rule to produce.
            admin_ids = self._delivery_members()
        self.admin_ids = [
            str(AdminId(*AdminId(str(a)).levels[:target_level]))
            for a in (admin_ids or [])
        ] or [None]

        self._nodes: list[StageNode] = []
        seen: set[tuple] = set()

        def _add(recipe_id, recipe, walk_admin, upstream=True):
            # A dependency that loads as a table rather than a recipe (the
            # committed admin spine CSV an `admin_id_crosswalk` names) is
            # read in place: there is no job to derive for it.
            if not isinstance(recipe, dict) or writes_nothing(recipe):
                return
            for node_admin in self._node_admins(recipe_id, walk_admin):
                admin_str = str(node_admin) if node_admin is not None else None
                key = (recipe_id, admin_str, None)
                if key in seen:
                    continue
                # The target is asked for by name and keeps its job
                if upstream and self._is_left_out(recipe_id, node_admin):
                    continue
                seen.add(key)
                self._nodes.append(
                    StageNode(recipe.get('stage', 'ingest'), recipe_id, admin_str)
                )

        for admin_id in self.admin_ids:
            target_admin = AdminId(admin_id) if admin_id else None
            _add(target_recipe_id, target, target_admin, upstream=False)
            for node_id, node_recipe, node_admin in _walk_dag(
                target,
                target_admin,
                exclude_recipe_ids=self.exclude_recipe_ids,
            ):
                # A held upstream gets no job; the target itself is
                # asked for by name and keeps its own.
                if isinstance(node_recipe, dict) and not is_upstream_job(
                    node_id, node_recipe
                ):
                    continue
                # _walk_dag keeps a finer-saving recipe at the walk
                # admin (expand_finer is off, so no disk is read);
                # _node_admins re-expands it to its save level here
                _add(node_id, node_recipe, target_admin)

        # A delivery that imputes building attributes reads two inputs
        # no curate step names: the price index and the land-value
        # region enrichment of each member county. Added here, before
        # the closure below, so that their own upstreams join the graph.
        # A member's enrichment is added only where its curate job is in
        # the graph, the same rule the member edges below follow.
        for spec, bundle_admin in self._regions_in_scope(deliver):
            for upstream_id, walk_admin, member in self._imputation_upstreams(
                spec, bundle_admin
            ):
                if not member or (target_recipe_id, walk_admin, None) in seen:
                    _add(upstream_id, self._recipe(upstream_id), AdminId(walk_admin))
        # A state fork of a national ingest recipe writes to the same
        # entity-keyed path, so that consumers naming the national id
        # find its files (US-MA_footprint-fema-2023 beside
        # US_footprint-fema-2023). The walk reaches both, and two rules
        # producing one file is an AmbiguousRuleException before any job
        # runs. Keep the most admin-specific recipe per output file.
        # Massachusetts could not be planned at all until 2026-10-16, so
        # its towns were built by hand-run stages, which never ran the
        # OBM ingest Snakemake would have required.
        self._drop_shadowed_producers(seen)

        # Close the graph over its own declared inputs.
        #
        # `input_paths` expands an upstream to every admin unit the
        # consumer will actually read, using `_node_admins` against the
        # *consumer's* admin unit. The walk above only ever passed the
        # target's own unit, so a job that consumes a coarser sibling --
        # `US_tile-census-2025_tract` sits at level 1 and reads the
        # harmonized admin layer for every state under it -- declared
        # fifty inputs while the graph contained one producer. Snakemake
        # then aborts the whole run with MissingInputException, which is
        # what a from-scratch install hits first.
        #
        # Iterating to a fixed point because a newly added producer has
        # upstreams of its own.
        # Deduplicate on the output file, not just the (recipe, admin)
        # key. A global consumer resolves an upstream to admin None while
        # a national one resolves the same recipe to 'US'; both write the
        # same parquet, and two rules producing one file is an
        # AmbiguousRuleException that stops the workflow dead.
        def _produces(node) -> str | None:
            try:
                return str(self.output_path(node.stage, node.recipe_id, node.admin_id))
            except Exception:  # noqa: BLE001 - unresolvable, fall back to the key
                return None

        produced = set()
        for existing in self._nodes:
            path = _produces(existing)
            if path is not None:
                produced.add(path)

        pending = list(self._nodes)
        while pending:
            consumer = pending.pop()
            consumer_admin = self._node_admin(
                consumer.recipe_id,
                AdminId(consumer.admin_id) if consumer.admin_id else None,
            )
            try:
                edges = get_recipe_dependencies(
                    self._recipe(consumer.recipe_id),
                    admin_id=consumer_admin,
                    exclude_recipe_ids=self.exclude_recipe_ids,
                )
            except Exception:  # noqa: BLE001 - an unresolvable edge adds nothing
                continue
            # A spine reconciling buildings across unit lines also reads
            # its touching units' inputs (io/harmonizer/neighbors.py), so
            # their jobs join the graph exactly as the run reads them.
            requests = [(edge.upstream_recipe_id, consumer_admin) for edge in edges]
            requests += [
                (upstream_id, AdminId(neighbor))
                for upstream_id, neighbor in self._neighbor_pairs(
                    consumer.recipe_id, consumer_admin
                )
            ]
            for upstream_id, request_admin in requests:
                if not upstream_id or upstream_id in self.exclude_recipe_ids:
                    continue
                try:
                    upstream = self._recipe(upstream_id)
                    upstream_admins = self._node_admins(upstream_id, request_admin)
                except Exception:  # noqa: BLE001
                    continue
                if not is_upstream_job(upstream_id, upstream):
                    continue
                for upstream_admin in upstream_admins:
                    admin_str = (
                        str(upstream_admin) if upstream_admin is not None else None
                    )
                    key = (upstream_id, admin_str, None)
                    if key in seen:
                        continue
                    if self._is_left_out(upstream_id, upstream_admin):
                        continue
                    added = StageNode(
                        upstream.get('stage', 'ingest'), upstream_id, admin_str
                    )
                    path = _produces(added)
                    if path is not None and path in produced:
                        continue
                    seen.add(key)
                    if path is not None:
                        produced.add(path)
                    self._nodes.append(added)
                    pending.append(added)

        # Node-level edges (upstream -> consumer), for plan() and to_mermaid()
        self._edges: list[tuple[tuple, tuple]] = []
        edge_seen: set[tuple] = set()
        for node in self._nodes:
            consumer_key = node_key(node)
            for upstream_key in self._upstream_keys(node, seen):
                edge = (upstream_key, consumer_key)
                if edge not in edge_seen:
                    edge_seen.add(edge)
                    self._edges.append(edge)

        # Appended after the walk, not through _add: the delivery job shares
        # its recipe id with the curate jobs and is told apart only by its
        # coarser admin unit, which _add's (recipe_id, admin) dedup would
        # handle correctly but its admin expansion would not.
        self.delivery_nodes = self._build_delivery_nodes(deliver)
        for node, spec in self.delivery_nodes:
            self._nodes.append(node)
            consumer_key = node_key(node)
            for member in spec['admin_ids']:
                # Only members this run actually built have a node. A
                # scoped run that still ships (deliver=true on a few
                # counties) declares the whole region as members, and
                # an edge to a job not in the graph is a KeyError in
                # `to_mermaid`, which indexes its node ids directly.
                member_key = (target_recipe_id, str(member), None)
                if member_key in seen:
                    self._edges.append((member_key, consumer_key))
            for upstream_id, walk_admin, _ in self._imputation_upstreams(
                spec, node.admin_id
            ):
                upstream_admin = self._node_admin(upstream_id, walk_admin)
                key = (
                    upstream_id,
                    str(upstream_admin) if upstream_admin is not None else None,
                    None,
                )
                if key in seen:
                    self._edges.append((key, consumer_key))
        # A team bundle reuses its public twin's imputation (written to
        # the cache when the public bundle is exported), so it ships
        # after that twin.
        delivered_keys = {node_key(node) for node, _ in self.delivery_nodes}
        for node, spec in self.delivery_nodes:
            twin = self._public_twin_key(node, spec)
            if twin is not None and twin in delivered_keys:
                self._edges.append((twin, node_key(node)))

        self.validation_nodes = self._build_validation_nodes(
            deliver if validate is None else validate
        )
        delivered = {node_key(node) for node, _ in self.delivery_nodes}
        for node, _ in self.validation_nodes:
            self._nodes.append(node)
            shipped = (node.recipe_id, node.admin_id, node.region)
            if shipped in delivered:
                self._edges.append((shipped, node_key(node)))

    @property
    def delivery_node(self):
        """The single delivery job, for recipes that ship exactly one region.

        Kept so callers written against the one-region model still work;
        a recipe shipping several regions has no single node, and reading
        this raises rather than silently returning one of them. A region's
        team twin (see `io.delivery.delivery_regions`) is not counted: it
        is only ever reached by naming it.
        """
        public = [
            node for node, spec in self.delivery_nodes if spec.get('audience') != 'team'
        ]
        if len(public) > 1:
            raise ValueError(
                f'{self.target_recipe_id!r} builds {len(public)} '
                f'delivery nodes; use .delivery_nodes.'
            )
        return public[0] if public else None

    def _delivery_members(self) -> list[str]:
        """Process-level admin units the target recipe's bundles pool.

        Pooled across every declared region: an unscoped run builds all of
        them, so "everything this recipe means" is the union, not one
        region's members.
        """
        from openplaces.io.delivery import delivery_regions

        members: list[str] = []
        for spec in delivery_regions(self._recipe(self.target_recipe_id)):
            members.extend(spec['admin_ids'])
        return list(dict.fromkeys(members))

    def _delivery_in_scope(self, spec: dict, bundle_admin_id) -> bool:
        """Whether this run covers one region the target recipe delivers.

        True when nothing was requested (the whole recipe), when something
        was requested at or above *bundle_admin_id* on its own branch of the
        hierarchy (``US`` or ``US-TX`` for a Texas bundle), or when the
        requested units include every declared member. False for a narrower
        run -- rebuilding one county must not overwrite a shipped regional
        file with a one-county one.

        The containment test is what keeps sibling regions apart: a recipe
        shipping both a Carolina and a Texas bundle must not ship Texas
        because someone asked for ``US-NC``, which a bare level comparison
        (both bundles sit at level 2) would do.
        """
        if not self.requested_admin_ids:
            return True
        bundle_levels = tuple(AdminId(str(bundle_admin_id)).levels)
        for requested in self.requested_admin_ids:
            levels = tuple(AdminId(requested).levels)
            if levels == bundle_levels[: len(levels)]:
                return True
        members = {str(a) for a in spec.get('admin_ids') or []}
        return bool(members) and members <= set(self.admin_ids)

    def _regions_in_scope(self, flag: bool | None) -> list[tuple[dict, str]]:
        """(region spec, bundle admin unit) for each region this run covers.

        The scope rule shared by delivery and validation: *flag* None
        decides from the requested units, True also forces regions the
        run touches, False selects nothing.
        """
        from openplaces.io.delivery import delivery_admin_id, delivery_regions

        if flag is False:
            return []
        recipe = self._recipe(self.target_recipe_id)
        selected = []
        for spec in delivery_regions(recipe):
            admin_id = delivery_admin_id(recipe, region=spec['region_id'])
            ship = self._delivery_in_scope(spec, admin_id)
            # deliver=True overrides the narrow-run veto, but only for a
            # region this run actually touches: forcing a ship from a
            # handful of Texas counties must not also rebuild the
            # Carolina bundle, which those counties contribute nothing to.
            if not ship and flag is True:
                ship = not self.requested_admin_ids or bool(
                    set(self.admin_ids) & {str(a) for a in spec['admin_ids']}
                )
            if ship:
                selected.append((spec, str(admin_id)))
        return selected

    def _build_delivery_nodes(
        self, deliver: bool | None
    ) -> list[tuple[StageNode, dict]]:
        """One (node, region spec) per declared region this run covers.

        A curation recipe ships as many regions as it declares -- the CHEER
        footprint recipe ships Eastern NC and coastal Texas from identical
        curation logic -- so this is a list, not a single node.
        """
        return [
            (
                StageNode(
                    'deliver', self.target_recipe_id, admin_id, spec['region_id']
                ),
                spec,
            )
            for spec, admin_id in self._regions_in_scope(deliver)
        ]

    def _imputation_upstreams(
        self, spec: dict, bundle_admin, recipe_id: str | None = None
    ) -> list[tuple[str, str, bool]]:
        """(recipe, walk admin unit, is a member) a region's imputation reads.

        Empty when the delivering recipe (the target unless *recipe_id*
        names another) does not impute for the region. A team twin reads
        its public twin's imputation, not these inputs.
        """
        from openplaces.io.delivery import imputation_spec

        if spec.get('audience') == 'team':
            return []
        recipe = self._recipe(recipe_id or self.target_recipe_id)
        impute = imputation_spec(recipe, spec['region_id'])
        if not impute:
            return []
        upstreams = []
        keys = ('price_index', 'state_price_index', 'census_recipe', 'gazetteer_recipe')
        for key in keys:
            if impute.get(key):
                upstreams.append((impute[key], str(bundle_admin), False))
        if impute.get('location_recipe'):
            upstreams.extend(
                (impute['location_recipe'], str(member), True)
                for member in spec['admin_ids']
            )
        return [u for u in upstreams if u[0] not in self.exclude_recipe_ids]

    def _public_twin_key(self, node: StageNode, spec: dict) -> tuple | None:
        """Node key of the public delivery a team delivery builds on."""
        base = spec.get('base_region_id')
        if spec.get('audience') != 'team' or not base:
            return None
        return (node.recipe_id, node.admin_id, base)

    def _build_validation_nodes(
        self, validate: bool | None
    ) -> list[tuple[StageNode, list[str]]]:
        """One (node, notebooks) per in-scope region that declares any.

        Scoped exactly like delivery, so a one-county debug run neither
        ships nor re-scores a region. A team twin is never validated on
        its own: it holds the rows of its public region, whose accuracies
        are the published ones.
        """
        nodes = []
        for spec, admin_id in self._regions_in_scope(validate):
            if spec.get('audience') == 'team':
                continue
            notebooks = self.notebooks_for(self.target_recipe_id, spec['region_id'])
            if notebooks:
                node = StageNode(
                    'validate', self.target_recipe_id, admin_id, spec['region_id']
                )
                nodes.append((node, notebooks))
        return nodes

    def notebooks_for(self, recipe_id: str, region: str) -> list[str]:
        """Notebooks a validate job runs, relative to the repository root."""
        from openplaces.io.curator.validation import validation_notebooks

        return validation_notebooks(self._recipe(recipe_id), region)

    def validation_manifest_path(self, recipe_id: str, region: str) -> Path:
        """The declared output of one validate job; see the module function."""
        return validation_manifest_path(self._recipe(recipe_id), region)

    def _recipe(self, recipe_id: str) -> dict:
        if recipe_id not in self._recipes:
            self._recipes[recipe_id] = get_recipe_by_id(recipe_id)
        return self._recipes[recipe_id]

    def _is_left_out(self, recipe_id: str, admin_id) -> bool:
        """Whether one upstream job is an enrich of a left-out source.

        Records the job in `left_out` when it is; see
        `adds_left_out_source`.
        """
        admin_str = str(admin_id) if admin_id is not None else None
        key = (recipe_id, admin_str)
        if key not in self._left_out_cache:
            try:
                recipe = self._recipe(recipe_id)
            except Exception:  # noqa: BLE001 - unresolvable, keep the job
                recipe = None
            left_out = adds_left_out_source(
                recipe,
                AdminId(admin_str) if admin_str else None,
                self.exclude_recipe_ids,
                self._recipe,
            )
            self._left_out_cache[key] = left_out
            if left_out:
                self.left_out.add((recipe['stage'], recipe_id, admin_str, None))
        return self._left_out_cache[key]

    def _node_admin(self, recipe_id: str, admin_id) -> AdminId | None:
        """Truncate an admin unit to a recipe's save level."""
        if admin_id is None:
            return None
        admin_id = AdminId(str(admin_id))
        level = min(get_save_admin_level(self._recipe(recipe_id)), admin_id.get_level())
        if level <= 0:
            return None
        return AdminId(*admin_id.levels[:level])

    def _crosswalk_covers(self, recipe_id: str, recipe: dict, admin_id) -> bool:
        """Whether a recipe's scoped crosswalk sidecar lists this unit.

        A statewide source that only some counties carry (Pennsylvania's
        PASDA layer lists 38 of 67) declares them in its `recipe_id`-form
        `process_by.admin_id_crosswalk`. Its ingester raises on a unit
        named outside that list, so a job derived for one would fail the
        whole run; the unit has no job instead, as with a recipe scoped
        to another region. Only a unit at or below the process level is
        judged: a coarser walk unit expands to its children, which the
        ingester filters itself. A sidecar keyed to another level, or an
        unreadable one, claims nothing.
        """
        if recipe_id not in self._coverage_cache:
            self._coverage_cache[recipe_id] = crosswalk_coverage(recipe)
        covered = self._coverage_cache[recipe_id]
        if not covered:
            return True
        level = get_process_admin_level(recipe)
        if admin_id.get_level() < level:
            return True
        if not any(AdminId(unit).get_level() == level for unit in covered):
            return True
        return str(AdminId(*admin_id.levels[:level])) in covered

    def _node_admins(self, recipe_id: str, admin_id) -> list[AdminId | None]:
        """Admin units of a recipe's jobs within one walk admin unit.

        Coarser-saving recipes truncate the walk admin; finer-saving ones
        (e.g. per-town image caches under a county walk) expand into the
        child units at the recipe's save level. Expansion needs the admin
        boundaries on disk; when they are not ingested yet, the recipe's
        jobs are omitted with a warning (ingest admin data first).
        """
        recipe = self._recipe(recipe_id)
        if admin_id is None:
            # A global consumer reads every file a per-unit-saving
            # upstream writes, so its jobs are one per unit at the
            # upstream's save level. Resolving it to a single global
            # job derived an output (`_all/.../admin2.parquet`) that no
            # recipe ever writes: the job "completed" with its output
            # missing, and every county chain behind the tile grid that
            # consumes the world admin layers was blocked.
            save_level = get_save_admin_level(recipe)
            if save_level <= 0:
                return [None]
            scope = recipe.get('admin_id')
            scope_str = str(scope) if scope and str(scope) not in ('', 'None') else None
            try:
                from openplaces.io.readers import get_admin_ids

                return [
                    AdminId(unit)
                    for unit in get_admin_ids(
                        save_level, admin_id=scope_str, allow_empty=True
                    )
                ]
            except Exception:
                import warnings

                warnings.warn(
                    f'Cannot expand {recipe_id} to admin level {save_level} '
                    'for a global consumer (admin boundaries not ingested '
                    'yet); its jobs are omitted from the DAG.'
                )
                return []
        admin_id = AdminId(str(admin_id))

        # A recipe scoped to one region has no jobs outside it. Named
        # explicitly by a national recipe -- `US_building-openplaces-2026`
        # names `US-NC_footprint_building-cheer-v0`, and
        # `US_footprint-spine-2026` names the North Carolina permit
        # connector -- it would otherwise be scheduled for every Texas
        # county too, where its own ingester rejects the admin unit as
        # out of scope. The curate step already tolerates the missing
        # evidence; the job should never have been derived.
        scope = recipe.get('admin_id')
        scope_levels = tuple(getattr(scope, 'levels', ()) or ())
        if not scope_levels and scope:
            # A string scope; a blank or NULL one means global, which
            # covers every unit and must not be treated as a prefix.
            scope_levels = tuple(x for x in str(scope).split('-') if x)
        if scope_levels and admin_id.levels[: len(scope_levels)] != scope_levels:
            return []
        if not self._crosswalk_covers(recipe_id, recipe, admin_id):
            return []

        save_level = get_save_admin_level(recipe)
        if save_level <= admin_id.get_level():
            return [self._node_admin(recipe_id, admin_id)]
        try:
            from openplaces.io.readers import get_admin_ids

            return [
                AdminId(child) for child in get_admin_ids(save_level, admin_id=admin_id)
            ]
        except Exception:
            import warnings

            warnings.warn(
                f'Cannot expand {recipe_id} to admin level {save_level} '
                f'under {admin_id} (admin boundaries not ingested yet); '
                'its jobs are omitted from the DAG.'
            )
            return []

    def _drop_shadowed_producers(self, seen: set[tuple]) -> None:
        """Keep one job per output file: the most admin-specific recipe.

        Removes the other jobs from the graph and from *seen*. A consumer
        still names the shared file as input, and Snakemake resolves it to
        the kept job by its output; `_upstream_keys` maps a consumer's
        edge to a dropped job onto the kept one (`_shadowed`), so
        `plan` and `to_mermaid` show the edge too.

        Raises
        ------
        ValueError
            When two recipes equally specific (the same number of
            admin levels in their ``admin_id``) write one file: which one
            runs would otherwise depend on the walk's order.
        """

        def specificity(node):
            scope = self._recipe(node.recipe_id).get('admin_id')
            return len(str(scope).split('-')) if scope else 0

        by_path: dict[str, list[StageNode]] = {}
        for node in self._nodes:
            try:
                path = str(self.output_path(node.stage, node.recipe_id, node.admin_id))
            except Exception:  # noqa: BLE001 - unresolvable, cannot collide
                continue
            by_path.setdefault(path, []).append(node)
        dropped: set[tuple] = set()
        for path, nodes in by_path.items():
            if len({n.recipe_id for n in nodes}) < 2:
                continue
            top = max(specificity(n) for n in nodes)
            tied = sorted({n.recipe_id for n in nodes if specificity(n) == top})
            if len(tied) > 1:
                raise ValueError(
                    f'Recipes {tied} are equally admin-specific and all write '
                    f'{path}; give one of them a narrower admin_id or a '
                    'distinct output.'
                )
            keep = next(n for n in nodes if specificity(n) == top)
            for node in nodes:
                if node.recipe_id != keep.recipe_id:
                    dropped.add(node_key(node))
                    self._shadowed[node_key(node)] = node_key(keep)
        if dropped:
            self._nodes = [n for n in self._nodes if node_key(n) not in dropped]
            seen.difference_update(dropped)

    def _upstream_keys(self, node: StageNode, node_keys: set[tuple]):
        """Yield the node keys of one job's in-DAG upstreams."""
        node_admin = AdminId(node.admin_id) if node.admin_id else None
        try:
            edges = get_recipe_dependencies(
                self._recipe(node.recipe_id),
                admin_id=node_admin,
                exclude_recipe_ids=self.exclude_recipe_ids,
            )
        except Exception:
            return
        seen: set[str] = set()
        for edge in edges:
            upstream_id = edge.upstream_recipe_id
            if not upstream_id or upstream_id in seen:
                continue
            seen.add(upstream_id)
            if node_admin is None:
                # A global job (no admin split) consumes every in-scope job
                # of the upstream recipe (e.g. the tile grid links to the
                # country-level admin job)
                for key in node_keys:
                    if key[0] == upstream_id:
                        yield key
                for dropped, kept in self._shadowed.items():
                    if dropped[0] == upstream_id and kept in node_keys:
                        yield kept
                continue
            try:
                upstream_admins = self._node_admins(upstream_id, node_admin)
            except Exception:
                continue
            for upstream_admin in upstream_admins:
                key = (
                    upstream_id,
                    str(upstream_admin) if upstream_admin is not None else None,
                    None,
                )
                # A dropped producer's file comes from the job kept for it
                key = self._shadowed.get(key, key)
                if key in node_keys:
                    yield key
        for upstream_id, neighbor in self._neighbor_pairs(node.recipe_id, node_admin):
            try:
                upstream_admins = self._node_admins(upstream_id, AdminId(neighbor))
            except Exception:
                continue
            for upstream_admin in upstream_admins:
                key = (
                    upstream_id,
                    str(upstream_admin) if upstream_admin is not None else None,
                    None,
                )
                key = self._shadowed.get(key, key)
                if key in node_keys:
                    yield key

    def _neighbor_pairs(self, recipe_id: str, admin_id) -> list[tuple[str, str]]:
        """(ingest recipe, neighbor unit) inputs read across unit lines.

        The same answer the run reads and the link sidecars fingerprint
        (`io.harmonizer.neighbors.neighbor_inputs`), less the run's
        excluded recipes. Empty for every recipe that does not reconcile
        buildings across unit lines.
        """
        from openplaces.io.harmonizer.neighbors import (
            neighbor_inputs,
            recipe_reads_neighbors,
        )

        if admin_id is None:
            return []
        recipe = self._recipe(recipe_id)
        if not recipe_reads_neighbors(recipe):
            return []
        return [
            (upstream_id, neighbor)
            for upstream_id, neighbor in neighbor_inputs(recipe, admin_id)
            if upstream_id not in self.exclude_recipe_ids
        ]

    def nodes(self) -> list[StageNode]:
        """Every job in the DAG (target included), deduplicated."""
        return list(self._nodes)

    def stage_nodes(self, stage: str) -> list[StageNode]:
        """The jobs of one pipeline stage."""
        return [node for node in self._nodes if node.stage == stage]

    def output_path(
        self, stage: str, recipe_id: str, admin_id=None, region=None
    ) -> Path:
        """The primary output parquet of one job.

        Pass *region* for a delivery job whose recipe declares several
        regions rolling up to the same admin unit; without it they
        cannot be told apart.
        """
        if stage == 'deliver':
            return self._delivery_paths(recipe_id, admin_id, region)['canonical']
        if stage == 'validate':
            return self.validation_manifest_path(
                recipe_id, self._delivery_region(recipe_id, admin_id, region)
            )
        return primary_output_path(
            self._recipe(recipe_id), admin_id=self._node_admin(recipe_id, admin_id)
        )

    def _delivery_region(
        self, recipe_id: str, admin_id=None, region=None
    ) -> str | None:
        """The declared region a deliver job ships.

        *region* is the answer when given: a deliver node carries its own
        region id, because several declared regions can roll up to one
        admin unit and the unit alone then names no single bundle. When
        it is not given, this graph's own delivery nodes disambiguate,
        and the declared regions are scanned only as a last resort.
        """
        from openplaces.io.delivery import delivery_admin_id, delivery_regions

        if region is not None:
            return region
        recipe = self._recipe(recipe_id)
        regions = delivery_regions(recipe)
        if len(regions) <= 1:
            return regions[0]['region_id'] if regions else None
        # A team twin shares its region's admin unit, but is only ever
        # shipped by name: asked by unit alone, the public bundle is meant.
        team_ids = {
            spec['region_id'] for spec in regions if spec.get('audience') == 'team'
        }
        in_graph = {
            node.region
            for node, _ in getattr(self, 'delivery_nodes', [])
            if node.recipe_id == recipe_id and str(node.admin_id) == str(admin_id)
        }
        if len(in_graph) > 1 and len(in_graph - team_ids) == 1:
            in_graph -= team_ids
        if len(in_graph) == 1:
            return next(iter(in_graph))
        if len(in_graph) > 1:
            raise ValueError(
                f'{recipe_id!r} ships {len(in_graph)} regions on {admin_id!r} '
                f'({", ".join(sorted(in_graph))}); name the one you mean.'
            )
        matches = [
            spec['region_id']
            for spec in regions
            if str(delivery_admin_id(recipe, region=spec['region_id'])) == str(admin_id)
        ]
        if len(matches) > 1 and len(set(matches) - team_ids) == 1:
            matches = [match for match in matches if match not in team_ids]
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise ValueError(
                f'{recipe_id!r} declares {len(matches)} regions on {admin_id!r} '
                f'({", ".join(sorted(matches))}); name the one you mean.'
            )
        raise KeyError(f'No delivery region of {recipe_id!r} covers {admin_id!r}.')

    def delivery_region(self, recipe_id: str, admin_id=None, region=None) -> str | None:
        """The region a deliver node ships, for callers outside this class.

        An orchestrator has to name the region for anything it does to a
        bundle before running the job -- `delivery.unlock_delivery` most
        of all, which otherwise asks a multi-region recipe for "the"
        region and gets the deliberate refusal to guess.
        """
        return self._delivery_region(recipe_id, admin_id, region)

    def _delivery_paths(self, recipe_id: str, admin_id=None, region=None) -> dict:
        """The four bundle files, straight from the writer's own resolver.

        Declaring the orchestrator's expected outputs and writing the actual
        files from one function is what keeps the two from drifting apart.
        """
        from openplaces.io.delivery import delivery_paths

        return delivery_paths(
            self._recipe(recipe_id),
            region=self._delivery_region(recipe_id, admin_id, region),
        )

    def _produced_paths(self) -> set[str]:
        """Every primary output file some job in this graph writes."""
        if self._produced_paths_cache is None:
            produced: set[str] = set()
            for node in self._nodes:
                if node.stage in ('deliver', 'validate'):
                    continue
                try:
                    produced.add(
                        str(self.output_path(node.stage, node.recipe_id, node.admin_id))
                    )
                except Exception:  # noqa: BLE001 - unresolvable, not produced
                    continue
            self._produced_paths_cache = produced
        return self._produced_paths_cache

    def _graph_produces(self, recipe_id: str, admin_id) -> bool:
        """Whether a job in this graph writes *recipe_id* for *admin_id*.

        Compared on the output file rather than the (recipe, admin) key,
        because two resolutions of one recipe (admin None and 'US') write
        the same parquet and only one of them is kept as a node.

        Parameters
        ----------
        recipe_id : str
            The recipe to look for.
        admin_id : AdminId or str or None
            The consumer's admin unit; resolved to the producer's own save
            level the same way the graph did when it was built.

        Returns
        -------
        bool
        """
        if recipe_id in self.exclude_recipe_ids:
            return False
        try:
            recipe = self._recipe(recipe_id)
            admins = self._node_admins(recipe_id, admin_id)
        except Exception:  # noqa: BLE001 - unresolvable, not produced
            return False
        produced = self._produced_paths()
        for unit in admins:
            try:
                path = str(primary_output_path(recipe, admin_id=unit))
            except Exception:  # noqa: BLE001
                continue
            if path in produced:
                return True
        return False

    def extra_outputs(
        self, stage: str, recipe_id: str, admin_id=None, region=None
    ) -> list[Path]:
        """Secondary declared outputs of one job.

        Every harmonize `link_to_reference` step persists an n:m link
        sidecar at the canonical get_entity_link_path location unless it
        opts out with `save_link: false` (persistence is default-on: link
        products are first-class tables of the normalized store). Other
        steps declaring a truthy `save_link`, and ingest-level
        `entity_links` entries, persist one the same way.
        """
        if stage == 'deliver':
            # Every role except 'canonical', which is the primary output.
            # 'terms' belongs here: `export_delivery` always writes the
            # LICENSE notice, and `target_paths` asks for the whole
            # bundle -- so omitting it made `rule all` demand a file no
            # rule declared, and every delivery run died at planning with
            # "Missing input files for rule all".
            # A non-spatial bundle (`share: geometry: false`) writes no
            # point or boundary file and `delivery_paths` omits those
            # keys, so the roles are filtered rather than indexed: this
            # is called for every node at planning time, and a KeyError
            # here kills the whole plan rather than one job.
            bundle = self._delivery_paths(recipe_id, admin_id, region)
            return [
                bundle[role]
                for role in ('point', 'geo', 'evidence', 'terms')
                if role in bundle
            ]
        if stage == 'validate':
            # What each notebook writes depends on the data it finds (a
            # reference without rows writes nothing), so only the
            # manifest is declared.
            return []
        recipe = self._recipe(recipe_id)
        paths: list[Path] = []
        node_admin = self._node_admin(recipe_id, admin_id)
        # The pipeline the job runs, patches included, as the edges are
        # derived (get_recipe_dependencies): a link step a patch removed
        # writes no sidecar, and declaring one would fail the job.
        if node_admin is not None:
            recipe, _ = apply_recipe_patches(recipe, node_admin)
        for step in recipe.get('pipeline') or []:
            if not isinstance(step, dict):
                continue
            if step.get('step') == 'link_entities_by_id':
                # An id-based link is named after the recipe that mints
                # this entity's rows (the geospine under the split), and
                # sits beside the finer entity's output, which may be
                # the other recipe's. The step always writes it, empty
                # where the other entity has no rows.
                from openplaces.geo.link import get_link_owner_recipe_id

                other_id = step.get('recipe_id')
                if other_id and self._graph_produces(other_id, node_admin):
                    paths.append(
                        get_entity_link_path(
                            other_id, get_link_owner_recipe_id(recipe), node_admin
                        )
                    )
                continue
            if step.get('step') == 'link_transactions':
                # The transaction spine writes one link table per side it
                # names (parcels, properties), beside its own output.
                # A side the step leaves at its default is the
                # national spine of the unit's country, resolved as
                # the step resolves it.
                from openplaces.geo.link import get_link_owner_recipe_id
                from openplaces.io.harmonizer.transactions import (
                    national_link_spines,
                )

                unit = node_admin or recipe.get('admin_id')
                for side, key in enumerate(('parcel_recipe_id', 'property_recipe_id')):
                    arguments = [None, None]
                    arguments[side] = step.get(key, NATIONAL_RECIPE)
                    try:
                        other_id = national_link_spines(unit, *arguments)[side]
                    except ValueError:
                        # No such national spine: the job raises
                        # the same error when it runs, so nothing
                        # is declared.
                        continue
                    if other_id and self._graph_produces(other_id, node_admin):
                        paths.append(
                            get_entity_link_path(
                                get_link_owner_recipe_id(recipe), other_id, node_admin
                            )
                        )
                continue
            if step.get('step') == 'link_duplicate_sales':
                # The transaction spine's pairs of its own rows, beside
                # its output; always written, empty where none pair.
                from openplaces.geo.link import get_link_owner_recipe_id

                owner = get_link_owner_recipe_id(recipe)
                paths.append(get_entity_link_path(owner, owner, node_admin))
                continue
            if step.get('step') == 'link_to_reference':
                if step.get('save_link') is False:
                    continue
            elif not step.get('save_link'):
                continue
            from openplaces.io.harmonizer.links import _resolve_reference_recipe

            ref_id, _ = _resolve_reference_recipe(
                step.get('recipe_id'), step.get('entity_type'), node_admin
            )
            # A reference no job in this graph produces is not relied on
            # for a sidecar: an overlay link writes one without rows
            # only for a reference saved for the unit without rows, and
            # none for a reference never saved, so declaring one could
            # make Snakemake discard a finished spine as incomplete
            # (observed 2026-08-28 for a county Overture does not
            # cover). Pruning (exclude_recipe_ids) is
            # one way that happens; a reference scoped to another
            # region, named by a national spine, is the other, and
            # testing the graph rather than the list covers both.
            if ref_id is not None and self._graph_produces(ref_id, node_admin):
                paths.append(get_entity_link_path(recipe_id, ref_id, node_admin))
        for entry in recipe.get('entity_links') or []:
            paths.append(
                get_entity_link_path(recipe_id, entry['recipe_id'], node_admin)
            )
        return paths

    def input_paths(
        self, stage: str, recipe_id: str, admin_id=None, region=None
    ) -> list[Path]:
        """The input files of one job: upstream outputs plus link sidecars."""
        recipe = self._recipe(recipe_id)
        if stage == 'validate':
            # The shipped bundle it scores, so a reship re-scores. The
            # notebooks are deliberately not inputs: editing one should
            # not re-score every region on the next unrelated run.
            return [self._delivery_paths(recipe_id, admin_id, region)['canonical']]
        if stage == 'deliver':
            # Every member county's curated file, so the bundle rebuilds
            # whenever any one of them does. Scoped to this bundle's own
            # region: a Texas bundle must not wait on Carolina counties.
            from openplaces.io.delivery import delivery_members, delivery_spec

            region = self._delivery_region(recipe_id, admin_id, region)
            paths = [
                get_output_path(recipe, admin_id=member)
                for member in delivery_members(recipe, region=region)
            ]
            spec = delivery_spec(recipe, region)
            for upstream_id, walk_admin, _ in self._imputation_upstreams(
                spec, admin_id, recipe_id
            ):
                paths.append(
                    primary_output_path(
                        self._recipe(upstream_id),
                        admin_id=self._node_admin(upstream_id, walk_admin),
                    )
                )
            node = StageNode('deliver', recipe_id, admin_id, region)
            twin = self._public_twin_key(node, spec)
            if twin is not None:
                paths.append(self._delivery_paths(*twin)['canonical'])
            return paths
        node_admin = self._node_admin(recipe_id, admin_id)
        paths: list[Path] = []
        try:
            edges = get_recipe_dependencies(
                recipe, admin_id=node_admin, exclude_recipe_ids=self.exclude_recipe_ids
            )
        except Exception:
            edges = []
        seen: set[str] = set()
        for edge in edges:
            upstream_id = edge.upstream_recipe_id
            if not upstream_id or upstream_id in seen:
                continue
            seen.add(upstream_id)
            try:
                upstream = self._recipe(upstream_id)
                if not is_upstream_job(upstream_id, upstream):
                    continue
                upstream_admins = self._node_admins(upstream_id, node_admin)
                kept = [
                    u for u in upstream_admins if not self._is_left_out(upstream_id, u)
                ]
                if upstream_admins and not kept:
                    # An enrich of an excluded or held source: no job
                    # writes it, so it is no declared input either
                    continue
                upstream_admins = kept
                for upstream_admin in upstream_admins:
                    paths.append(primary_output_path(upstream, admin_id=upstream_admin))
                if upstream.get('stage') == 'harmonize' or upstream.get('entity_links'):
                    upstream_stage = upstream.get('stage', 'ingest')
                    paths.extend(
                        self.extra_outputs(upstream_stage, upstream_id, node_admin)
                    )
                    # Under the geometry/attribute split, the link sidecars
                    # this job actually opens are keyed by the *geospine*
                    # (the upstream spine's own entity_recipe), which is not
                    # a direct edge of this node -- resolve the owner the
                    # same way the curate readers do, so the declared inputs
                    # match the files read.
                    from openplaces.geo.link import get_link_owner_recipe_id

                    owner_id = get_link_owner_recipe_id(upstream)
                    if owner_id != upstream_id and owner_id not in seen:
                        seen.add(owner_id)
                        owner = self._recipe(owner_id)
                        paths.extend(
                            self.extra_outputs(
                                owner.get('stage', 'harmonize'), owner_id, node_admin
                            )
                        )
            except Exception:
                continue
        for upstream_id, neighbor in self._neighbor_pairs(recipe_id, node_admin):
            upstream = self._recipe(upstream_id)
            for upstream_admin in self._node_admins(upstream_id, AdminId(neighbor)):
                paths.append(primary_output_path(upstream, admin_id=upstream_admin))
        return self._without_consumed_intermediates(
            paths, stage, recipe_id, admin_id, region
        )

    def _without_consumed_intermediates(
        self, paths: list[Path], stage: str, recipe_id: str, admin_id, region
    ) -> list[Path]:
        """Drop inputs the data lifecycle has already consumed and deleted.

        An `until_consumed` output is deleted once every consumer has
        run, and a tombstone receipt beside it records that. To the
        orchestrator the file is then simply missing, so it schedules the
        producer and, behind it, every consumer again: a county rebuild
        wanted the world admin layers back because the census block tile
        grid had been consumed. A receipted, absent input of a job whose
        own output exists is not a dependency the graph has to satisfy;
        it is a dependency that was satisfied. A job whose output is
        missing keeps every input, receipt or not, so a real rebuild
        still regenerates what it needs.
        """
        try:
            own_output = self.output_path(stage, recipe_id, admin_id, region)
        except Exception:  # noqa: BLE001 - unresolvable, keep every input
            return paths
        if not own_output.exists():
            return paths
        from openplaces.io.cleanup import read_receipt

        kept = []
        for path in paths:
            if not path.exists() and read_receipt(path) is not None:
                continue
            kept.append(path)
        return kept

    def retention(self, stage: str, recipe_id: str, admin_id=None) -> str:
        """The retention class of one job's output (drives temp()/protected())."""
        return get_recipe_retention(self._recipe(recipe_id))

    def bucket(self, recipe_id: str) -> str:
        """The output bucket a recipe writes into ('cache', 'share', ...)."""
        save_to = self._recipe(recipe_id).get('save_to') or {}
        return save_to.get('data_dir', 'cache')

    def target_paths(self) -> list[Path]:
        """The terminal outputs the workflow must produce (rule all inputs).

        Every bundle this run delivers -- each depends on its own member
        counties, so targeting them still builds those -- otherwise the
        target recipe's own jobs.

        The non-delivery branch reads the target's jobs out of the graph
        rather than re-deriving them from the requested scope. A scope
        coarser than the target's save level (a state id for a
        county-level curation) is expanded into child nodes when the graph
        is built, so asking for its output directly raised instead of
        listing the 121 files the run actually produces.
        """
        if self.delivery_nodes or self.validation_nodes:
            paths: list[Path] = []
            for node, _ in self.delivery_nodes:
                paths.extend(
                    self._delivery_paths(
                        node.recipe_id, node.admin_id, node.region
                    ).values()
                )
            for node, _ in self.validation_nodes:
                paths.append(
                    self.output_path(
                        node.stage, node.recipe_id, node.admin_id, node.region
                    )
                )
            return paths
        paths = []
        seen: set[Path] = set()
        for node in self._nodes:
            if node.recipe_id != self.target_recipe_id or node.stage in (
                'deliver',
                'validate',
            ):
                continue
            path = self.output_path(node.stage, node.recipe_id, node.admin_id)
            if path not in seen:
                seen.add(path)
                paths.append(path)
        return paths

    def stale_inputs(self) -> list[Path]:
        """Inputs a built job lacks that another job of the graph produces.

        Under mtime rerun triggers, Snakemake reruns a job whose output
        exists only when an input is newer; an input that does not exist
        yet is not looked at, so its producer is never scheduled. A new
        source recipe for units whose spines are built therefore changed
        nothing: adding Cundinamarca's cadastre to an Andes run of 768
        municipalities planned none of its ingests until the 114 spines
        were deleted by hand (measured 2026-10-19 on co-andes). Listing
        these paths as targets beside `target_paths` schedules the
        producers; their new outputs are then newer than the consumers'
        outputs, so exactly those consumers rerun.

        Inputs the data lifecycle consumed (absent, with a receipt) are
        not returned: `input_paths` already drops them for a job whose
        output exists.
        """
        produced: set[Path] = set()
        jobs = []
        for node in self._nodes:
            if node.stage in ('deliver', 'validate'):
                continue
            job = (node.stage, node.recipe_id, node.admin_id, node.region)
            try:
                out = self.output_path(*job)
            except Exception:  # noqa: BLE001 - unresolvable, not a producer
                continue
            produced.add(out)
            jobs.append((job, out))
        stale: list[Path] = []
        seen: set[Path] = set()
        for job, out in jobs:
            if not out.exists():
                continue
            for path in self.input_paths(*job):
                if path in produced and path not in seen and not path.exists():
                    seen.add(path)
                    stale.append(path)
        return stale

    def plan(self) -> pd.DataFrame:
        """Preview which jobs would run and why (library-side, stat-only).

        The fast overview for interactive review; the authoritative
        scheduling decision is Snakemake's dry run. Reasons, in priority
        order: 'output missing', 'inputs newer than output' (mirrors the
        mtime rerun trigger), 'upstream scheduled (...)' (propagated along
        the DAG edges), or '' for an up-to-date job. One stat per file, no
        data reads.

        Returns
        -------
        pd.DataFrame
            One row per job: stage, recipe_id, admin_id, output, exists,
            size_mb, will_run, reason.
        """
        rows: dict[tuple, dict] = {}
        for node in self._nodes:
            key = node_key(node)
            try:
                out_path = self.output_path(
                    node.stage, node.recipe_id, node.admin_id, node.region
                )
            except Exception:
                out_path = None
            exists = out_path is not None and out_path.exists()
            size_mb = (
                round(out_path.stat().st_size / 2**20, 1)
                if exists and out_path.is_file()
                else None
            )
            will_run, reason = False, ''
            if not exists:
                will_run, reason = True, 'output missing'
            else:
                out_mtime = out_path.stat().st_mtime
                try:
                    inputs = self.input_paths(
                        node.stage, node.recipe_id, node.admin_id, node.region
                    )
                except Exception:
                    inputs = []
                if any(p.exists() and p.stat().st_mtime > out_mtime for p in inputs):
                    will_run, reason = True, 'inputs newer than output'
            rows[key] = {
                'stage': node.stage,
                'recipe_id': node.recipe_id,
                'admin_id': node.admin_id,
                'region': node.region,
                'output': _relative_posix(out_path) if out_path else None,
                'exists': exists,
                'size_mb': size_mb,
                'will_run': will_run,
                'reason': reason,
            }

        # Propagate scheduling downstream: a job re-runs when any of its
        # upstream jobs will run (fixpoint over the edge list)
        changed = True
        while changed:
            changed = False
            for upstream_key, consumer_key in self._edges:
                upstream, consumer = rows.get(upstream_key), rows.get(consumer_key)
                if upstream is None or consumer is None:
                    continue
                if upstream['will_run'] and not consumer['will_run']:
                    consumer['will_run'] = True
                    consumer['reason'] = f'upstream scheduled ({upstream_key[0]})'
                    changed = True

        stage_rank = {stage: rank for rank, stage in enumerate(STAGES)}
        report = pd.DataFrame(list(rows.values()))
        report['_rank'] = report['stage'].map(stage_rank)
        return (
            report.sort_values(['_rank', 'recipe_id', 'admin_id'])
            .drop(columns='_rank')
            .reset_index(drop=True)
        )

    def to_mermaid(
        self,
        collapse_admin: bool | None = None,
        direction: str = 'LR',
        font_size: int = 24,
        node_spacing: int = 20,
        rank_spacing: int = 35,
        width: int | None = None,
        height: int | None = None,
    ) -> str:
        """Mermaid flowchart source of the job DAG, styled by stage.

        Render with `IPython.display.Markdown` in a mermaid-capable
        frontend (VS Code notebooks), or paste into mermaid.live.

        Parameters
        ----------
        collapse_admin : bool, optional
            Collapse per-admin jobs into one node per recipe (labeled with
            the admin-unit count). None (default) auto-collapses when the
            full graph exceeds 30 nodes.
        direction : str, default 'LR'
            Mermaid flowchart direction: 'LR' (left-to-right), 'TB'
            (top-to-bottom, useful for wide graphs in a narrow notebook),
            'RL', or 'BT'.
        font_size : int, default 24
            Base font size in px (Mermaid `themeVariables.fontSize`).
            Mermaid's own default is 16px; 24 is ~1.5x larger. Also sets
            `flowchart.useMaxWidth: false`, so the diagram renders at its
            natural size instead of being scaled down to fit a narrow
            notebook cell (which would shrink the text back down along with
            everything else) -- the notebook scrolls instead.
        node_spacing : int, default 20
            Horizontal gap between nodes on the same rank (Mermaid
            `flowchart.nodeSpacing`, default 50) -- smaller packs the
            layout tighter.
        rank_spacing : int, default 35
            Gap between ranks along the flow direction (Mermaid
            `flowchart.rankSpacing`, default 50).
        width, height : int, optional
            Force the rendered SVG to a fixed pixel size via an injected
            `themeCSS` rule. Mermaid's flowchart renderer has no
            first-class width/height config, so this is a best-effort CSS
            override -- omit one to let that dimension size itself from
            content (typically: set only `width`, e.g. ~850 for a
            portrait-rotated US-letter-wide screen, and leave `height` to
            preserve the diagram's natural aspect ratio).
        """
        if direction not in ('LR', 'TB', 'RL', 'BT'):
            raise ValueError(f'direction must be one of LR/TB/RL/BT, got {direction!r}')

        if collapse_admin is None:
            collapse_admin = len(self._nodes) > 30

        def _group(key: tuple) -> tuple:
            return (key[0], None) if collapse_admin else key

        groups: dict[tuple, dict] = {}
        for node in self._nodes:
            info = groups.setdefault(
                _group(node_key(node)),
                {'stage': node.stage, 'admins': set()},
            )
            if node.admin_id:
                info['admins'].add(node.admin_id)

        ids: dict[tuple, str] = {}
        used: set[str] = set()
        for group in groups:
            raw = f'{group[0]}_{group[1] or "all"}'
            if len(group) > 2 and group[2]:
                raw += f'_{group[2]}'
            gid = re.sub(r'[^0-9a-zA-Z_]', '_', raw)
            while gid in used:
                gid += '_'
            used.add(gid)
            ids[group] = gid

        init_config = {
            'theme': 'default',
            'themeVariables': {'fontSize': f'{font_size}px'},
            'flowchart': {
                'useMaxWidth': False,
                'nodeSpacing': node_spacing,
                'rankSpacing': rank_spacing,
            },
        }
        if width is not None or height is not None:
            css = ' '.join(
                f'{prop}: {value}px;'
                for prop, value in (('width', width), ('height', height))
                if value is not None
            )
            init_config['themeCSS'] = f'svg {{ {css} }}'

        lines = [f'%%{{init: {json.dumps(init_config)}}}%%', f'flowchart {direction}']
        for group, info in groups.items():
            label = group[0]
            if not collapse_admin and group[1]:
                label += f'<br/>{group[1]}'
                if len(group) > 2 and group[2]:
                    label += f'<br/>{group[2]}'
                if len(group) > 3:
                    label += f'<br/>{group[3]}'
            elif collapse_admin and len(info['admins']) > 1:
                label += f'<br/>({len(info["admins"])} admin units)'
            lines.append(f'    {ids[group]}["{label}"]')

        edge_seen: set[tuple] = set()
        for upstream_key, consumer_key in self._edges:
            pair = (ids[_group(upstream_key)], ids[_group(consumer_key)])
            if pair[0] != pair[1] and pair not in edge_seen:
                edge_seen.add(pair)
                lines.append(f'    {pair[0]} --> {pair[1]}')

        for stage, color in _STAGE_COLORS.items():
            members = [
                ids[group] for group, info in groups.items() if info['stage'] == stage
            ]
            if members:
                lines.append(f'    classDef {stage} fill:{color},stroke:#333;')
                lines.append(f'    class {",".join(members)} {stage};')
        return '\n'.join(lines)
