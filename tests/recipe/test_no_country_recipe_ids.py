"""Python under src/ names no country's recipe id.

Stage G1a of plans/global-recipe-layer.md: a default that means "the
national recipe" resolves it from the unit's country
(`recipe.NATIONAL_RECIPE`, `recipe.resolve_national_recipe_id`), so a
second country's chain does not read a US recipe because a parameter
was left out. This test fails on a string literal in `src/openplaces`
that is a recipe id scoped to a country or a unit below one
(`US_parcel-spine-2026`, `US-NC_building-spine-2026`), outside
docstrings and comments, unless the allowlist below names it with the
reason it stays. The allowlist may only shrink: an entry that no longer
matches fails the test too.

What stays is where the recipe is the identity of a source or a product
rather than a country's default: a step that reads one source's schema,
a builder of one source's sidecar, a page or map built for US data.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

import openplaces

SRC = Path(openplaces.__file__).resolve().parent

#: A recipe id scoped to a country or a unit below it, as a whole
#: string: admin id, underscore, then an entity or theme and a source.
RECIPE_ID = re.compile(r'^[A-Z]{2}(?:-[A-Z0-9]{1,4}){0,3}_[a-z][a-z0-9_]*-[\w.-]+$')

_CHEER_PAGE = (
    'the value page and its local preview are built for the US CHEER '
    'and parcel products; a layer is a module constant with no unit at '
    'hand, so resolving it per place is a design choice for the page'
)

#: (file relative to src/openplaces, literal) -> why it stays.
_ALLOWLIST = {
    (
        'flow/measured_claims.py',
        'US_footprint-cheer-2026',
    ): 'a region scope names no country; its bundle is the CHEER one',
    (
        'geo/import_parcel_id_links.py',
        'US_admin-census-2016_admin4',
    ): 'the Census 2016 subdivision vintage the grid search was keyed on',
    (
        'io/curator/registered_nonprofits.py',
        'US_parcel-openplaces-2026_party-type-registered-nonprofits',
    ): 'builds the sidecar of one US source (the IRS exempt list)',
    (
        'io/enricher/water.py',
        'US_water-waterbody-usgs-nhdhr2023',
    ): 'the step reads the NHD schema; its source is the method',
    (
        'io/enricher/water.py',
        'US_water-waterbody-usgs-nhdhr2023_area',
    ): 'the step reads the NHD schema; its source is the method',
    (
        'viz/qgis_map/__init__.py',
        'US_admin-census-2025_admin4',
    ): 'the region map draws US county subdivisions; no unit lookup yet',
    **{
        ('qgis/templates/build_template_from_reference.py', literal): (
            'layer names inside the reference QGIS project file'
        )
        for literal in (
            'US-NC-AR_footprint-cheer-2026',
            'US-NC-AR_parcel-openplaces-2026',
            'US-NC-AR_parcel-openplaces-2026_attr',
            'US-NC-AR_footprint-obm-2025',
            'US-NC-AR_footprint-obm-2025_attr',
            'US-NC-AR_footprint-fema-2023',
            'US-NC-AR_footprint-fema-2023_attr',
            'US-NC-AR_footprint-microsoft-v2',
            'US-NC-AR_footprint-microsoft-v2_attr',
            'US-NC-AR_footprint-ncdps-2023',
            'US-NC-AR_footprint-ncdps-2023_attr',
            'US-NC-AR_dwelling-overture-2025',
            'US-NC-AR_dwelling-overture-2025_attr',
            'US-NC-AR_building-nsi-2022',
            'US-NC-AR_building-nsi-2022_attr',
            'US-NC-AR_parcel-nconemap-2025',
            'US-NC-AR_parcel-nconemap-2025_attr',
        )
    },
    **{
        ('viz/web_scene/__init__.py', literal): _CHEER_PAGE
        for literal in (
            'US_economy-price-house-fhfa-2026',
            'US_economy-price-house-fhfa-2026_state',
            'US_economy-price-consumer-bls-2026',
            'US_parcel-openplaces-2026',
            'US_footprint-cheer-2026',
            'US_water-waterbody-usgs-nhdhr2023',
            'US_water-waterbody-usgs-nhdhr2023_area',
            'US_population-census-2020pl',
            'US_tile-census-2025_block',
        )
    },
    **{
        ('viz/web_scene/local.py', literal): _CHEER_PAGE
        for literal in (
            'US_parcel-openplaces-2026',
            'US_footprint-cheer-2026',
            'US_land-elevation-usgs-3dep',
        )
    },
}


def _documentation(tree: ast.AST) -> set[int]:
    """Ids of the string constants that are docstrings or bare strings."""
    ids = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            ids.add(id(node.value))
    return ids


def recipe_id_literals(source: str) -> set[str]:
    """The country-scoped recipe ids a module's code names as strings."""
    tree = ast.parse(source)
    skip = _documentation(tree)
    return {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in skip
        and RECIPE_ID.match(node.value)
    }


def _findings() -> set[tuple[str, str]]:
    found = set()
    for path in sorted(SRC.rglob('*.py')):
        relative = path.relative_to(SRC).as_posix()
        if relative.startswith('recipes/'):
            continue
        for literal in recipe_id_literals(path.read_text(encoding='utf-8')):
            found.add((relative, literal))
    return found


def test_src_names_no_country_recipe_id():
    found = _findings()
    new = sorted(found - _ALLOWLIST.keys())
    resolved = sorted(_ALLOWLIST.keys() - found)
    assert not new, (
        'Python names a country-scoped recipe id; resolve it from the '
        'unit (recipe.NATIONAL_RECIPE) or, where the recipe is the '
        f'identity of a source, allowlist it with a reason: {new}'
    )
    assert not resolved, f'resolved, remove from the allowlist: {resolved}'


def test_national_recipe_resolves_at_the_country_of_the_unit():
    from openplaces.recipe import (
        NATIONAL_RECIPE,
        find_national_recipe_id,
        resolve_national_recipe_id,
    )

    # A county with a spine recipe of its own still gets the national
    # one: the default never meant the unit's own recipe.
    spine = ('parcel', 'harmonize', 'spine')
    assert find_national_recipe_id('US-MD-PG', *spine) == 'US_parcel-spine-2026'
    assert find_national_recipe_id('CO-05', *spine) == 'CO_parcel-spine-2026'
    assert find_national_recipe_id(None, *spine) is None
    assert find_national_recipe_id('CO-05', 'property', 'harmonize', 'spine') is None
    # A named id and None pass through unchanged.
    assert resolve_national_recipe_id('XX_a-b-1', 'US', *spine) == 'XX_a-b-1'
    assert resolve_national_recipe_id(None, 'US', *spine) is None
    assert resolve_national_recipe_id(NATIONAL_RECIPE, 'US-NC-CUR', *spine) == (
        'US_parcel-spine-2026'
    )
    with pytest.raises(ValueError, match='No national'):
        resolve_national_recipe_id(
            NATIONAL_RECIPE, 'CO-05', 'property', 'harmonize', 'spine'
        )


def test_transaction_steps_default_to_the_national_spines():
    from openplaces.io.harmonizer.transactions import national_link_spines

    assert national_link_spines('US-NC-CUR') == (
        'US_parcel-spine-2026',
        'US_property-spine-2026',
    )
    assert national_link_spines('CO-05', property_recipe_id=None) == (
        'CO_parcel-spine-2026',
        None,
    )


def test_a_default_naming_a_country_recipe_is_found():
    source = '''
"""Module docstring naming US_parcel-spine-2026 is prose."""


def link(state, parcel_recipe_id='US_parcel-spine-2026', other='CO-05_x-y-1'):
    """Docstring: `US_property-spine-2026`."""
    # A comment naming US_building-spine-2026 is not read.
    return f'US_{parcel_recipe_id}', 'national', 'admin-openplaces-2026'
'''
    assert recipe_id_literals(source) == {'US_parcel-spine-2026', 'CO-05_x-y-1'}
