"""Recipes that write a column where its scope has not reached yet.

A registry scope names where a column has so far been imported or
analyzed and its definition confirmed (global when it holds
everywhere). It does not say the concept is limited to those places:
the aim is globally comparable indicators, so a scope widens as
recipes confirm the definition elsewhere. This test reports a recipe
that writes a column outside its scope, as an invitation to check the
definition there and widen the scope.

What is read, statically and without data:

- ingest recipes (a YAML with an entity or dataset and no pipeline):
  the keys of every `columns` mapping and the `output` or `outputs`
  of every transformation;
- harmonize, enrich and curate pipelines: the columns each step
  declares it writes (`flow.lineage`), unpatched under the recipe's
  own admin unit and patched under each patch recipe's unit.

Not read: ingest recipes git does not track, columns a step writes
without declaring them (the steps on test_lineage's undeclared
allowlist), columns ingest code derives
(parcel_id_local, lat, long, ...), wildcard declarations, and the
steps in _PASS_THROUGH_STEPS, which declare every column they could
pass on rather than the ones a recipe fills.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import yaml

from openplaces.core.attribute_registry import (
    PROVENANCE_SOURCE_SUFFIX,
    describe_scope_gap,
    find_columns_outside_scope,
    load_registry,
)
from openplaces.core.schema import AdminId
from openplaces.flow import lineage
from openplaces.path import recipe_roots
from openplaces.recipe import get_recipe_by_id, resolve_attribute_name


def _place(recipe_id: str, data: dict | None = None) -> str:
    """The admin unit a recipe runs for, '' for one without a unit."""
    text = (data or {}).get('admin_id') or recipe_id.split('_')[0]
    try:
        return str(AdminId(str(text)))
    except ValueError:
        return ''


def _base(column: str) -> str | None:
    """The registry row a written column resolves to, or None."""
    registry = load_registry().index
    base = resolve_attribute_name(column)
    if base in registry:
        return base
    if column.endswith(PROVENANCE_SOURCE_SUFFIX):
        base = column[: -len(PROVENANCE_SOURCE_SUFFIX)]
        if base in registry:
            return base
        base = resolve_attribute_name(base)
        return base if base in registry else None
    return None


def _ingest_outputs(node) -> set[str]:
    """Column names an ingest recipe maps or transforms into."""
    found = set()
    if isinstance(node, dict):
        for key, value in node.items():
            if key == 'columns' and isinstance(value, dict):
                found |= {str(k) for k in value}
            elif key in ('output', 'outputs'):
                values = value if isinstance(value, list) else [value]
                found |= {v for v in values if isinstance(v, str)}
            else:
                found |= _ingest_outputs(value)
    elif isinstance(node, list):
        for item in node:
            found |= _ingest_outputs(item)
    return found


def _tracked_files(root: Path) -> set[Path] | None:
    """Files under a recipe root that git tracks, None outside a checkout.

    A recipe git does not track (a held recipe kept out of the
    repository, a local draft) exists on one machine only, so it must
    not fail a test that every other machine passes.
    """
    try:
        listing = subprocess.run(
            ['git', '-C', str(root), 'ls-files', '-z', '--full-name', '.'],
            capture_output=True,
            check=True,
        ).stdout.decode('utf-8')
        top = subprocess.run(
            ['git', '-C', str(root), 'rev-parse', '--show-toplevel'],
            capture_output=True,
            check=True,
        ).stdout.decode('utf-8')
    except (OSError, subprocess.CalledProcessError):
        return None
    base = Path(top.strip())
    return {(base / name).resolve() for name in listing.split('\0') if name}


def _ingest_writes() -> list[tuple[str, str, str]]:
    writes = []
    for root in recipe_roots():
        tracked = _tracked_files(root)
        for path in sorted(root.rglob('*.yaml')):
            if tracked is not None and path.resolve() not in tracked:
                continue
            try:
                data = yaml.safe_load(path.read_text(encoding='utf-8'))
            except yaml.YAMLError:
                continue
            if not isinstance(data, dict) or data.get('pipeline'):
                continue
            if data.get('pipeline_patch') or not (
                'entity' in data or 'dataset' in data
            ):
                continue
            place = _place(path.stem, data)
            writes += [(path.stem, place, c) for c in _ingest_outputs(data)]
    return writes


#: Steps whose declaration names every registry column they could pass
#: on (every attribute of the entity), not columns the recipe fills:
#: they rewrite a column only where an input already carries it, so
#: the input's own recipe is the writer that counts.
_PASS_THROUGH_STEPS = frozenset({'link_by_id'})


def _pipeline_writes() -> list[tuple[str, str, str]]:
    writes = [
        (use.recipe_id, _place(use.recipe_id), column)
        for use in lineage.all_steps()
        if use.step not in _PASS_THROUGH_STEPS
        for column in use.writes
    ]
    for patch_id, patch in lineage.patch_recipes().items():
        admin_id = patch.get('admin_id')
        try:
            uses = lineage.recipe_steps(
                get_recipe_by_id(patch.get('patches')), admin_id
            )
        except (ValueError, KeyError, FileNotFoundError):
            continue
        place = _place(patch_id, patch)
        writes += [
            (patch_id, place, c)
            for use in uses
            if use.step not in _PASS_THROUGH_STEPS
            for c in use.writes
        ]
    return writes


def recipe_writes() -> list[tuple[str, str, str]]:
    """(recipe id, place, registry column) for every write read statically."""
    rows = set()
    for recipe_id, place, column in _ingest_writes() + _pipeline_writes():
        if '*' in column:
            continue
        base = _base(column)
        if base is not None:
            rows.add((recipe_id, place, base))
    return sorted(rows)


def find_scope_gaps() -> dict[tuple[str, str], str]:
    """(recipe id, column) to the invitation for each write outside scope."""
    by_recipe = {}
    for recipe_id, place, column in recipe_writes():
        by_recipe.setdefault((recipe_id, place), set()).add(column)
    gaps = {}
    for (recipe_id, place), columns in by_recipe.items():
        for column, scope in find_columns_outside_scope(columns, place).items():
            gaps[(recipe_id, column)] = describe_scope_gap(
                column, scope, recipe_id, place
            )
    return gaps


#: Recipes of one country that fill a column whose definition has so
#: far been confirmed elsewhere, left for the column's owner to check
#: (plans/needs-register.md, ruling of 2026-11-27). Only shrinks: once
#: a scope is widened, or the recipe stops writing the column, the
#: entry fails the test until it is removed.
_SCOPE_GAP_ALLOWLIST: frozenset[tuple[str, str]] = frozenset()


def test_recipes_write_columns_inside_their_confirmed_scope():
    gaps = find_scope_gaps()
    new = {key: text for key, text in gaps.items() if key not in _SCOPE_GAP_ALLOWLIST}
    resolved = sorted(_SCOPE_GAP_ALLOWLIST - gaps.keys())
    assert not new, '\n'.join(new.values())
    assert not resolved, f'scope confirmed now, remove from the allowlist: {resolved}'


def test_the_reading_sees_ingest_and_pipeline_writes():
    writes = recipe_writes()
    assert ('US-NC_parcel-nconemap-2025', 'US-NC', 'land_value_market') in writes
    assert any(recipe.startswith('US_') for recipe, _, _ in writes)
    assert any(place == 'CO' for _, place, _ in writes)
