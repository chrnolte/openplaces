"""Every recipe names the basis of every value it maps (rulings M40b, M42).

Walks every recipe file, so a new recipe, or a merge that brings back
a bare `land_value`, fails here as well as at load.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

import openplaces
from openplaces.core.value_basis import (
    BASIS_INFERRED,
    find_basisless_value_columns,
    is_basisless_value_column,
    name_basis,
)

RECIPES = Path(openplaces.__file__).parent / 'recipes'
_KEY = re.compile(r'^\s*(?:-\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*:')
_LAYOUT = re.compile(r'^\s*-\s*\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*,')


def _recipe_files():
    return sorted(RECIPES.rglob('*.yaml'))


def _load(path):
    recipe = yaml.safe_load(path.read_text(encoding='utf-8'))
    return recipe if isinstance(recipe, dict) else {}


def test_no_recipe_maps_a_value_without_its_basis():
    offending = {
        path.relative_to(RECIPES).as_posix(): bad
        for path in _recipe_files()
        if (bad := find_basisless_value_columns(_load(path)))
    }

    assert offending == {}


def _inferred_lines(path):
    """The columns on lines that carry the M42 phrase."""
    names = []
    for line in path.read_text(encoding='utf-8').splitlines():
        code, _, comment = line.partition('#')
        if BASIS_INFERRED not in comment:
            continue
        match = _KEY.match(code) or _LAYOUT.match(code)
        if match:
            names.append(match.group(1))
    return names


@pytest.mark.parametrize(
    'path',
    [p for p in _recipe_files() if BASIS_INFERRED in p.read_text(encoding='utf-8')],
    ids=lambda p: p.stem,
)
def test_an_inferred_line_maps_a_value_with_its_basis(path):
    """The phrase sits on the line that maps the value, never elsewhere."""
    names = _inferred_lines(path)

    assert names, 'the phrase appears, but on no mapping line'
    for name in names:
        # A value column, or a working column a later transformation
        # adds into one (Nebraska's agricultural land).
        assert name_basis(name) is not None or not is_basisless_value_column(name)
