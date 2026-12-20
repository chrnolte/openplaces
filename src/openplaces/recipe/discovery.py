"""Find recipes for an admin unit: find_entity_recipe_id,
find_additional_layer_recipes, layers, supplemented tables, and the
admin source recipes a discover_sources step reads.
"""

import glob
from functools import cache
from pathlib import Path

import pandas as pd
import yaml

# Looked up through the package at call time, not bound here: the tests
# patch these three names on `openplaces.recipe`, and a function that
# had imported them would keep the originals.
from openplaces import recipe as _recipe
from openplaces.core.constants import (
    RECIPE_STAGES,
)
from openplaces.core.held_recipes import is_undiscoverable
from openplaces.core.schema import (
    AdminId,
    admin_scope_covers,
)
from openplaces.path import recipe_path, recipe_roots
from openplaces.recipe.loading import (
    STACKED_UNITS_LAYER_KEY,
    get_recipe_id,
)
from openplaces.recipe.naming import (
    version_sort_key,
)
from openplaces.recipe.tables import (
    get_recipe_output_columns,
    get_table_recipe,
)


@cache
def _recipe_yaml(filepath: str) -> dict:
    """Parse one recipe file, cached for the life of the process.

    The tree is static while a process runs, and the resolvers here read
    the same files repeatedly: measured on a 3-county graph, this pattern
    cost 8,173 parses of 182 distinct files. Same caveat as
    `openplaces.diagnostics._recipe_index`: a session that edits a recipe
    on disk has to call `_recipe_yaml.cache_clear()` to see it. The
    returned dict is shared, so callers read it and never mutate it.

    Parameters
    ----------
    filepath : str
        Path to the recipe .yaml file.

    Returns
    -------
    dict
        The parsed recipe, or an empty dict for an empty file.
    """
    with open(filepath, encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def find_entity_recipe_id(
    admin_id,
    entity_type,
    stage: str | None = None,
    source_id: str | None = None,
    filename: str | None = None,
    silent: bool = False,
):
    """Find the most suitable entity recipe.

    Recipes follow the pipeline order ingest, harmonize, enrich, curate unless
    *stage* is specified. Within a stage, prefer the most specific applicable
    administrative scope, then the latest version.

    *source_id* filters rather than ranks. It used to be a preference, so a
    caller asking for a source with no recipe silently received a different
    source's: the enricher's request for the harmonized spine
    (`source_id='spine'`) would fall through to the geospine, which is the
    same entity type at the same stage. Every caller tests only for None, so
    the substitution reached the data instead of the error.

    Parameters
    ----------
    admin_id : str or AdminId
        Admin unit the recipe must cover.
    entity_type : str
        Entity type the recipe must produce.
    stage : str, optional
        Restrict to one pipeline stage; without it the latest stage wins.
    source_id : str, optional
        Restrict to recipes of this source. Returns None when none matches.
    filename : str, optional
        Filename stem to match within the recipe directory.
    silent : bool
        Suppress the message printed when several recipes qualify.
    """
    admin_id = AdminId(admin_id) if not isinstance(admin_id, AdminId) else admin_id
    recipe_paths_found = []
    for level in range(admin_id.get_level(), -1, -1):
        scope_admin_id = AdminId(*admin_id.levels[:level])
        glob_recipe_path = recipe_path(
            scope_admin_id,
            f'{entity_type}-*-*',
            filename=filename,
        )
        recipe_paths_found.extend(glob.glob(str(glob_recipe_path)))
        evidence_recipe_path = recipe_path(
            scope_admin_id,
            entity_type,
            filename=filename or '*',
        )
        recipe_paths_found.extend(glob.glob(str(evidence_recipe_path)))

    candidates = []
    stage_rank = {stage: rank for rank, stage in enumerate(RECIPE_STAGES)}

    for filepath in sorted(set(recipe_paths_found)):
        recipe_data = _recipe_yaml(str(filepath))
        recipe_stage = recipe_data.get('stage') or 'ingest'
        if stage is not None and recipe_stage != stage:
            continue
        # A supplement details another recipe's entities and is never
        # "the" recipe for them. Without this skip it won the final
        # tie-break on its longer filename: Victoria TX's property
        # ingest resolved to its improvement-detail table, not its roll.
        # Asking for it by filename still finds it.
        if filename is None and recipe_data.get('supplements'):
            continue
        # A patch recipe amends another recipe's pipeline for its own
        # scope (apply_recipe_patches). It ranks finer than the recipe
        # it patches, so without this skip a county's two-line patch
        # would be picked as the county's curate recipe.
        if filename is None and recipe_data.get('patches'):
            continue
        # A held or run-excluded recipe is never chosen for a unit
        # (core.held_recipes). This resolver globs the tree itself
        # rather than reading find_recipes, so it needs its own check.
        # Asking for it by filename is an explicit reference and still
        # finds it, like a supplement.
        if filename is None and is_undiscoverable(Path(filepath).stem, recipe_data):
            continue
        entity = recipe_data.get('entity') or {}
        if entity.get('entity_type') != entity_type:
            continue
        recipe_admin_id = AdminId(recipe_data.get('admin_id'))
        if not recipe_admin_id.is_parent_or_equal_of(admin_id):
            continue
        source = entity.get('source') or {}
        recipe_source_id = source.get('source_id', '')
        if source_id is not None and recipe_source_id != source_id:
            continue
        candidates.append(
            (
                stage_rank.get(recipe_stage, -1),
                recipe_admin_id.get_level(),
                version_sort_key(entity.get('version', '')),
                Path(filepath).stem,
            )
        )

    if not candidates:
        return None
    candidates.sort()
    recipe_id = candidates[-1][3]
    if len(candidates) > 1 and not silent:
        print(f'Picked {recipe_id} for {admin_id} ({entity_type}).')
    return recipe_id


#: The default of a step or function parameter that names the national
#: recipe of the unit's country (`resolve_national_recipe_id`). Python
#: under src/ names no country's recipe id as a default
#: (tests/recipe/test_no_country_recipe_ids.py). A recipe names its
#: recipes by id: the dependency scan reads a `*recipe_id` value as
#: one.
NATIONAL_RECIPE = 'national'


def find_national_recipe_id(
    admin_id, entity_type: str, stage: str, source_id: str | None = None
) -> str | None:
    """Find the recipe of an entity at the country scope of a unit.

    The lookup of :func:`find_entity_recipe_id` run for the unit's
    country rather than for the unit, so a state's or county's own
    recipe of the same entity, stage and source is never chosen: a
    function that defaults to "the national spine" keeps reading the
    national one for every unit. A recipe at global scope still
    qualifies where the country has none.

    Parameters
    ----------
    admin_id : str or AdminId
        Any unit of the country.
    entity_type : str
        Entity type the recipe produces.
    stage : str
        Pipeline stage of the recipe (`harmonize`, `curate`).
    source_id : str, optional
        Source of the recipe (`spine`, `geospine`, `openplaces`).

    Returns
    -------
    str or None
        The recipe id, or None when *admin_id* names no country or the
        country has no such recipe.
    """
    if admin_id is None:
        return None
    admin_id = AdminId(admin_id) if not isinstance(admin_id, AdminId) else admin_id
    if admin_id.get_level() < 1:
        return None
    return find_entity_recipe_id(
        AdminId(*admin_id.levels[:1]),
        entity_type,
        stage=stage,
        source_id=source_id,
        silent=True,
    )


def resolve_national_recipe_id(
    recipe_id,
    admin_id,
    entity_type: str,
    stage: str,
    source_id: str | None = None,
) -> str | None:
    """A recipe-id argument, with `NATIONAL_RECIPE` resolved for a unit.

    Any other value, None included, is returned as given, so a caller
    that names a recipe, or None for "no such recipe", behaves as it
    did when the parameter's default was a recipe id.

    Parameters
    ----------
    recipe_id : str or None
        The argument as the caller or the recipe gave it.
    admin_id : str or AdminId
        The unit being processed; its country decides.
    entity_type, stage, source_id : str
        As for :func:`find_national_recipe_id`.

    Returns
    -------
    str or None
        The recipe id, or None where *recipe_id* is None.

    Raises
    ------
    ValueError
        If *recipe_id* is `NATIONAL_RECIPE` and the unit's country has
        no such recipe.
    """
    if recipe_id != NATIONAL_RECIPE:
        return recipe_id
    found = find_national_recipe_id(admin_id, entity_type, stage, source_id)
    if found is None:
        raise ValueError(
            f'No national {stage} recipe of {entity_type!r}'
            + (f' from source {source_id!r}' if source_id else '')
            + f' for {admin_id}: name the recipe id.'
        )
    return found


def find_reference_recipe_id(
    entity_type: str,
    admin_id,
    recipes: pd.DataFrame | None = None,
) -> str | None:
    """Choose the ingest recipe a ``link_to_reference`` step joins to.

    The reference a spine links to when its step names an
    ``entity_type`` rather than a ``recipe_id``. Candidates are the
    ingest recipes of *entity_type* whose admin scope covers *admin_id*
    (by level, never by string prefix), less those that cannot serve as
    a spatial reference: a ``supplements`` table (it details another
    recipe's rows), a ``patches`` recipe, and a recipe whose
    declaration shows it writes no geometry (Dauphin County PA's parcel
    characteristics CSV beside its parcel layer). Of those, the most
    specific admin scope wins, then the newest version
    (:func:`version_sort_key`), then the alphabetically first recipe
    id. ``exclude_from_auto_discover`` is not consulted: it keeps a
    recipe out of spines, and this resolver has always offered such a
    recipe as a reference.

    The choice reads recipes only, never which outputs exist on disk.
    The workflow DAG calls this while planning, before any ingest of
    the run has written its output, to declare the link sidecar the
    harmonize job will write; the job calls it again at run time. A
    choice that depended on the files present would differ between
    the two calls whenever an ingest of the same run sits between
    them: New Hanover NC's footprint geospine was declared against
    the state parcel layer and wrote the county one, and Snakemake
    failed with a MissingOutputException. A chosen recipe with no
    output for the unit is the linking step's to handle, not a reason
    to fall back to another recipe here.

    Parameters
    ----------
    entity_type : str
        Entity type of the reference (e.g. ``'parcel'``).
    admin_id : str or AdminId
        Admin unit the reference must cover.
    recipes : pandas.DataFrame, optional
        The ingest recipes of *entity_type*, in the shape
        :func:`openplaces.diagnostics.find_recipes` returns. Read from
        the recipe index when omitted. Columns other than
        ``admin_id``, ``version`` and ``recipe_id`` default to a
        recipe that qualifies.

    Returns
    -------
    str or None
        The chosen recipe id, or None when no recipe qualifies.
    """
    if recipes is None:
        from openplaces.diagnostics import find_recipes

        recipes = find_recipes(entity_type, stage='ingest')
    if recipes.empty:
        return None

    def _flag(row, key, default):
        # A frame assembled from rows of differing keys holds NaN for
        # an absent one, and NaN is truthy.
        value = row.get(key, default)
        return default if pd.isna(value) else value

    admin_str = str(admin_id)
    candidates = []
    for _, row in recipes.iterrows():
        if _flag(row, 'supplements', '') or _flag(row, 'patches', ''):
            continue
        if not _flag(row, 'writes_geometry', True):
            continue
        # find_recipes already leaves held recipes out; a caller passing
        # its own frame gets the same rule (core.held_recipes).
        if _flag(row, 'held', False) == True or is_undiscoverable(  # noqa: E712
            row['recipe_id'], source_id=_flag(row, 'source_id', None)
        ):
            continue
        scope = str(row['admin_id'] or '')
        if not admin_scope_covers(scope, admin_str):
            continue
        level = scope.count('-') + 1 if scope else 0
        candidates.append((level, version_sort_key(row['version']), row['recipe_id']))
    if not candidates:
        return None
    # Most specific scope, then newest version; among equals the
    # alphabetically first id, which keeps the base layer of a
    # same-scope pair (DC's record lots over its tax lots, Utah's
    # statewide layer over its per-county LIR rows).
    best_level, best_version, _ = max(candidates, key=lambda c: (c[0], c[1]))
    return min(
        recipe_id
        for level, version, recipe_id in candidates
        if (level, version) == (best_level, best_version)
    )


#: Parquet footer key naming the patch recipes a table was built with.
def get_layers(recipe: str | dict) -> list[str]:
    """Return the layer names available for a recipe's 'additional_layers'.

    These are the values accepted by the `layer` argument of 'get_entities'
    and 'get_output_path'.

    Parameters
    ----------
    recipe : str or dict
        Recipe dict or recipe ID string.

    Returns
    -------
    list of str
        Entity type strings (e.g. 'property', 'transaction') for each entry
        in 'additional_layers'.
    """
    if isinstance(recipe, str):
        recipe = _recipe.get_recipe_by_id(recipe)
    return [
        str(layer_spec['entity'].entity_type)
        for layer_spec in recipe.get('additional_layers', [])
        if 'entity' in layer_spec
    ]


def _declared_entity_type(recipe: dict) -> str | None:
    """Return a recipe's entity type as a string, or None if it has none."""
    entity = recipe.get('entity')
    entity_type = getattr(entity, 'entity_type', None)
    return str(entity_type) if entity_type is not None else None


def get_supplemented_table(recipe: dict) -> dict | None:
    """Return the table a supplement details, validated against it.

    A supplement (a recipe declaring ``supplements: <recipe id>``) adds
    columns to the entities of another ingest table, its roll, and never
    rows of its own. The roll is usually a recipe in its own right. It
    can also be an ``additional_layers`` entry of a host recipe, which
    has no recipe id: MassGIS's statewide assessing table (L3_ASSESS)
    is the ``property`` layer of ``US-MA_parcel-massgis-2025``. A
    supplement of such a layer names the host and the layer's entity
    type::

        supplements: US-MA_parcel-massgis-2025
        supplements_layer: property

    The host id is what the property spine records for a layer source
    (``union_spine_sources`` adds the host's recipe id to
    ``spine_source_recipe_ids``), so the supplements join matches the
    declaration with no id form of its own for the layer.

    The roll's admin scope must contain the supplement's, tested by
    level with :func:`~openplaces.core.schema.admin_scope_covers`, never
    by string prefix: a city's assessing table may detail a statewide
    roll, as Boston's detailing the MassGIS layer does, and a table
    scoped outside its roll could never match one of its rows.

    Parameters
    ----------
    recipe : dict
        A loaded ingest recipe.

    Returns
    -------
    dict or None
        The roll's table recipe (for a layer, the host merged with its
        layer spec, see :func:`build_table_recipe`), or None when the
        recipe declares no ``supplements``.

    Raises
    ------
    ValueError
        If ``supplements_layer`` is set without ``supplements`` or is
        not a non-empty string; if the host has no additional layer of
        that entity type; if the roll is itself a supplement; if the
        roll's entity type differs from the supplement's (a supplement
        of a host whose own entity type differs must name the layer); or
        if the roll's scope does not contain the supplement's. Entity
        types and scopes are compared only where both recipes declare
        them.
    """
    recipe_id = get_recipe_id(recipe)
    roll_id = recipe.get('supplements')
    layer = recipe.get('supplements_layer')
    if not roll_id:
        if layer is not None:
            raise ValueError(
                f'{recipe_id} declares supplements_layer but no supplements; '
                'the layer names a table of the recipe it supplements.'
            )
        return None
    if layer is not None and (not isinstance(layer, str) or not layer):
        raise ValueError(
            f'{recipe_id}: supplements_layer must be an entity type, got {layer!r}.'
        )

    roll = _recipe.get_recipe_by_id(roll_id)
    if roll.get('supplements'):
        raise ValueError(
            f'{recipe_id} supplements {roll_id}, which is itself a supplement '
            f'(of {roll["supplements"]}); name the roll it details instead.'
        )
    available = get_layers(roll)
    if layer is None:
        table = roll
    elif layer in available:
        table = get_table_recipe(roll, layer)
    else:
        raise ValueError(
            f'{recipe_id} supplements the {layer!r} layer of {roll_id}, which '
            f'has no such additional layer (it has: {available or "none"}).'
        )

    own_type = _declared_entity_type(recipe)
    table_type = _declared_entity_type(table)
    if own_type and table_type and own_type != table_type:
        hint = (
            f' {roll_id} has a {own_type!r} layer: name it with '
            f'supplements_layer: {own_type}.'
            if layer is None and own_type in available
            else ''
        )
        raise ValueError(
            f'{recipe_id} is a {own_type} table but supplements a {table_type} '
            f'table ({roll_id}{f", layer {layer}" if layer else ""}); a '
            f'supplement adds columns to entities of its own type.{hint}'
        )

    own_scope, roll_scope = recipe.get('admin_id'), roll.get('admin_id')
    if (
        own_scope is not None
        and roll_scope is not None
        and not admin_scope_covers(roll_scope, own_scope)
    ):
        raise ValueError(
            f'{recipe_id} (scope {own_scope}) supplements {roll_id} (scope '
            f'{roll_scope}), whose scope does not contain it.'
        )
    return table


def find_additional_layer_recipes(
    layer_entity_type: str,
    admin_id: AdminId | str,
    host_entity_type: str = 'parcel',
) -> list[dict]:
    """Find additional_layers-bundled recipes of *layer_entity_type*.

    Walks every ingest recipe of *host_entity_type* (default ``'parcel'``)
    whose admin scope covers *admin_id* and returns each one that bundles a
    matching *layer_entity_type* entry in its ``additional_layers`` list --
    e.g. MassGIS's L3_ASSESS ``property`` table, bundled inside its
    ``US-MA_parcel-massgis-2025`` parcel recipe rather than registered as its
    own standalone ingest recipe. Neither ``find_recipes`` nor a plain
    ``entity_type`` search ever surfaces a bundled layer this way, since its
    entity type never appears as a directory path component of the host
    recipe's own YAML file. Used by
    :func:`openplaces.io.harmonizer.spine._expand_auto_discover` so
    ``union_spine_sources``/``resolve_spine`` auto-discovery can see a
    bundled layer whose host is a different entity type (e.g. a
    ``property`` table bundled inside a ``parcel`` recipe) -- the same
    additional_layers walk :func:`openplaces.io.harmonizer.links._discover_link_sources`
    already does inline for the *same*-entity-type case (host and layer both
    ``'parcel'``), which that function keeps doing itself rather than calling
    this one.

    Recipes with ``exclude_from_auto_discover: true`` are skipped, and only
    the newest version per (admin_id, source_id, filename_suffix) is kept,
    mirroring :func:`find_entity_recipe_id`'s specificity/version
    precedence and
    :func:`openplaces.io.harmonizer.links._find_admin_scoped_recipe_ids`'s
    dedup key. The suffix belongs in that key: two files sharing a source
    (`CO_parcel-igac-2026_rural` and `_urban`) are different tables
    meant to coexist, not competing versions of one.

    Parameters
    ----------
    layer_entity_type : str
        The bundled entity type to look for (e.g. ``'property'``).
    admin_id : AdminId or str
        Admin unit the host recipe must cover.
    host_entity_type : str, optional
        Entity type of the recipes to search for bundled layers on (default
        ``'parcel'``, the only host type in use today).

    Returns
    -------
    list of dict
        Each entry: ``{'recipe_id': host recipe id, 'layer':
        layer_entity_type, 'label': host source_id, 'layer_key': the join
        key declared on the layer, falling back to ``'parcel_id_local'``}``.
        Ordered oldest-version-first, mirroring
        :func:`find_entity_recipe_id`'s "most recent applied last"
        precedence for callers that fold matches together.
    """
    from openplaces.diagnostics import find_recipes

    admin_id = admin_id if isinstance(admin_id, AdminId) else AdminId(admin_id)
    best: dict[tuple[str, str, str], tuple[str, str, str]] = {}
    for _, row in find_recipes(host_entity_type, stage='ingest').iterrows():
        if row['exclude_from_auto_discover']:
            continue
        admin_id_str = row['admin_id']
        if not admin_id_str or not AdminId(admin_id_str).is_parent_or_equal_of(
            admin_id
        ):
            continue
        # Keyed on the filename suffix as well, and reading the recipe
        # id the index already carries rather than rebuilding it: a
        # rebuilt id drops the suffix, so sibling files such as
        # `CO_parcel-igac-2026_rural` and `_urban` collapsed onto one
        # another and then named a `CO_parcel-igac-2026` file that does
        # not exist, raising OSError in every Colombia spine run.
        key = (admin_id_str, row['source_id'], row['filename_suffix'])
        recipe_id = row['recipe_id']
        version = version_sort_key(row['version'])
        if key not in best or version > best[key][0]:
            best[key] = (version, recipe_id, row['source_id'])

    matches = []
    for _version, recipe_id, source_id in sorted(best.values(), key=lambda vrs: vrs[0]):
        recipe = _recipe.get_recipe_by_id(recipe_id)
        for layer_spec in recipe.get('additional_layers') or []:
            entity = layer_spec.get('entity')
            if entity is None or str(entity.entity_type) != layer_entity_type:
                continue
            matches.append(
                {
                    'recipe_id': recipe_id,
                    'layer': layer_entity_type,
                    'label': source_id,
                    'layer_key': layer_spec.get('layer_key', 'parcel_id_local'),
                    # The implicit layer of units split off a parcel
                    # table: a fallback wherever a tax roll describes
                    # the same lots (spine.union_spine_sources).
                    'stacked_units_layer': bool(
                        layer_spec.get(STACKED_UNITS_LAYER_KEY)
                    ),
                }
            )
    return matches


def get_supplements_key(recipe: dict) -> str | None:
    """Return a supplement's declared join key, validated against its roll.

    A supplement (a recipe declaring ``supplements: <roll id>``) joins
    its roll's entities on ``parcel_id_local`` by default. That fails
    where the roll's ``parcel_id_local`` is built from an id the detail
    table does not carry: Travis County TX's roll links to parcels on
    ``geo_id``, while its improvement detail carries only ``prop_id``.
    ``supplements_key: <column>`` names another column both tables carry,
    and the supplement then joins its roll on that column instead,
    leaving the roll's ``parcel_id_local`` free to serve the parcel link.

    Parameters
    ----------
    recipe : dict
        A loaded ingest recipe.

    Returns
    -------
    str or None
        The key column, or None when the recipe declares no
        ``supplements_key``.

    Raises
    ------
    ValueError
        If ``supplements_key`` is set on a recipe that declares no
        ``supplements``, is not a non-empty string, or names a column
        that the supplement or the roll it supplements does not produce
        (see :func:`get_recipe_output_columns`). A recipe that passes
        source columns through unnamed (*keep_unnamed_columns*) cannot be
        checked here; the join itself then raises if the column is
        missing from the data.
    """
    key = recipe.get('supplements_key')
    if key is None:
        return None
    recipe_id = get_recipe_id(recipe)
    roll_id = recipe.get('supplements')
    if not roll_id:
        raise ValueError(
            f'{recipe_id} declares supplements_key but no supplements; the '
            'key names the column it joins its roll on, so it needs a roll.'
        )
    if not isinstance(key, str) or not key:
        raise ValueError(
            f'{recipe_id}: supplements_key must be a column name, got {key!r}.'
        )
    # The table joined may be the roll itself or one of its additional
    # layers (supplements_layer), so the check reads the table the
    # supplement details, not the host recipe.
    supplemented = get_supplemented_table(recipe)
    for name, table in ((recipe_id, recipe), (roll_id, supplemented)):
        produced = get_recipe_output_columns(table)
        if produced is not None and key not in produced:
            raise ValueError(
                f'{recipe_id} joins {roll_id} on supplements_key {key!r}, '
                f'but {name} does not produce that column (neither a '
                '`columns` key nor a transformation output). Both tables '
                'must carry it.'
            )
    return key


@cache
def _ingest_recipe_files(
    entity_type: str, filename_glob: str, roots: tuple[Path, ...]
) -> tuple[str, ...]:
    """Glob the recipe roots for one entity type's recipe files, sorted.

    Cached for the life of the process, keyed by the roots, under the
    same caveat as `_recipe_yaml`: the dependency scan asks this for
    every admin job of a graph, and a recursive glob of the tree on
    each call would cost more than the rest of the scan.
    """
    pattern = Path('**') / entity_type / '*' / '*' / f'{filename_glob}.yaml'
    return tuple(
        sorted(
            match
            for root in roots
            for match in glob.glob(str(root / pattern), recursive=True)
        )
    )


def scan_ingest_recipes(entity_type: str, filename_glob: str = '*') -> list[dict]:
    """List the auto-discoverable ingest recipes of an entity type.

    Searches every recipe root for
    {entity_type}/*/*/{filename_glob}.yaml (recursively), keeps the
    recipes whose stage is ingest, and leaves out a recipe that
    declares exclude_from_auto_discover or supplements, and one that
    is held or excluded from the run (`core.held_recipes`). Every
    version of a source is kept.

    Parameters
    ----------
    entity_type : str
        Entity type directory name (e.g. 'admin', 'parcel', 'footprint').
    filename_glob : str, optional
        Glob pattern matched against the recipe filename stem. Defaults to
        '*' (all files). A .yaml extension is appended automatically.

    Returns
    -------
    list of dict
        One dict per recipe with recipe_id, admin_id (an empty string
        for a global recipe), specificity (the number of levels in
        admin_id), version and restricted (whether the source declares
        redistribution_restricted: true), sorted by (specificity,
        version) descending: most specific admin_id and newest version
        first.
    """
    found = _ingest_recipe_files(entity_type, filename_glob, tuple(recipe_roots()))
    sources: list[dict] = []
    for rp in found:
        try:
            data = _recipe_yaml(rp)
        except Exception:  # noqa: BLE001 - an unreadable file is no source
            continue
        if not isinstance(data, dict) or not data:
            continue
        if (data.get('stage') or 'ingest') != 'ingest':
            continue
        # A recipe can withdraw itself from auto-discovery, so a
        # superseded layer never fills a gap the current vintage
        # leaves.
        if data.get('exclude_from_auto_discover'):
            continue
        # A supplement details another recipe's entities (see
        # spine._expand_auto_discover) and is never the source to pick.
        if data.get('supplements'):
            continue
        # A held or run-excluded recipe is never a source
        # (core.held_recipes). This scan globs the tree itself rather
        # than reading find_recipes, so it needs its own check.
        if is_undiscoverable(Path(rp).stem, data):
            continue
        entity = data.get('entity') or {}
        raw_admin_id = data.get('admin_id')
        admin_id_str = (
            str(raw_admin_id)
            if raw_admin_id is not None and str(raw_admin_id) != 'None'
            else ''
        )
        specificity = len(admin_id_str.split('-')) if admin_id_str else 0
        version = str(entity.get('version') or '')
        source = entity.get('source') or {}
        sources.append(
            {
                'recipe_id': Path(rp).stem,
                'admin_id': admin_id_str,
                'specificity': specificity,
                'version': version,
                'restricted': source.get('redistribution_restricted') is True,
            }
        )

    sources.sort(key=lambda s: (s['specificity'], s['version']), reverse=True)
    return sources


def _scan_admin_ingest_recipes(admin_level: int) -> list[dict]:
    """The ingest admin recipes at one level, named *_admin{level}."""
    return scan_ingest_recipes('admin', filename_glob=f'*_admin{admin_level}')


def find_admin_source_recipes(
    admin_level: int,
    admin_id: str | AdminId | None = None,
    include_restricted: bool = False,
) -> list[dict]:
    """List the admin source recipes a discover_sources step reads.

    The one listing behind both the harmonizer's discover_sources step
    and the dependency scan, so that the graph schedules exactly the
    ingests the run reads. A source is listed when its admin scope
    covers admin_id (a global source covers every unit) or lies within
    it: the step ranks, for each unit at admin_level within admin_id,
    the sources whose scope covers that unit, and each of those is one
    of the two. Which units exist is not consulted, so a source scoped
    to a unit with no children at admin_level is still listed.

    Parameters
    ----------
    admin_level : int
        The level the step harmonizes (the recipe's admin_level).
    admin_id : str or AdminId, optional
        The unit the step runs for. None is the whole world, and lists
        every source.
    include_restricted : bool, optional
        Keep sources whose recipe declares redistribution_restricted:
        true (the step's own parameter of the same name).

    Returns
    -------
    list of dict
        The `scan_ingest_recipes` entries, in its priority order.
    """
    sources = _scan_admin_ingest_recipes(admin_level)
    if not include_restricted:
        sources = [s for s in sources if not s.get('restricted')]
    if admin_id is None or str(admin_id) in ('', 'None'):
        return sources
    unit = str(admin_id)
    return [
        s
        for s in sources
        if admin_scope_covers(s['admin_id'], unit)
        or admin_scope_covers(unit, s['admin_id'])
    ]


def admin_sources_covering(unit: str, sources: list[dict]) -> list[str]:
    """Return the recipe ids of every source covering a unit, in order.

    Parameters
    ----------
    unit : str
        The admin unit.
    sources : list of dict
        Sources as `find_admin_source_recipes` lists them.

    Returns
    -------
    list of str
        Recipe ids, highest priority first.
    """
    # Containment by level, not by string prefix: leaf codes mix two and
    # three characters, so a source scoped to the pre-2026 'US-NC-WA'
    # (Wake) would otherwise be picked for 'US-NC-WAR' (Warren).
    return [
        src['recipe_id'] for src in sources if admin_scope_covers(src['admin_id'], unit)
    ]
