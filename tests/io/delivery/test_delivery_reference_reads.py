"""Reference tables a delivery reads come from the recipe that names them.

The imputation's census, gazetteer and price-index tables are named by
recipe id in the delivery spec. Each is read at its own recipe's admin
unit; the delivery code names no unit of its own.
"""

from __future__ import annotations

import ast
import inspect

import pytest

import openplaces.io.delivery as delivery
from openplaces.io import building_imputation
from openplaces.recipe import get_output_path, get_recipe_by_id


def test_census_tables_are_read_at_the_unit_of_their_recipe(monkeypatch):
    calls = []

    def fake_get_dataset(recipe, admin_id=None, partition_id=None, geom=False):
        calls.append((recipe, admin_id, partition_id))
        return f'{recipe}:{partition_id}'

    monkeypatch.setattr(delivery, 'get_dataset', fake_get_dataset)
    monkeypatch.setattr(
        building_imputation, 'census_levels', lambda acs, gazetteer: (acs, gazetteer)
    )
    spec = {'census_recipe': 'AA_people-x-1', 'gazetteer_recipe': 'AA_places-x-1'}
    acs, gazetteer = delivery._census_inputs(spec)

    tables = [table for table, _ in building_imputation.ACS_TABLES.values()]
    assert calls == [('AA_people-x-1', None, table) for table in tables] + [
        ('AA_places-x-1', None, 'tracts'),
        ('AA_places-x-1', None, 'place'),
    ]
    assert set(acs) == set(tables)
    assert set(gazetteer) == {'tracts', 'place'}


def test_no_census_recipe_means_no_read(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError('nothing to read without a census recipe')

    monkeypatch.setattr(delivery, 'get_dataset', refuse)
    assert delivery._census_inputs({}) is None


def test_delivery_names_no_admin_unit_for_a_reference_table():
    """Every `get_dataset` call in the module leaves the unit to the recipe."""
    tree = ast.parse(inspect.getsource(delivery))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == 'get_dataset'
    ]
    # The census, gazetteer, county index and state index reads.
    assert len(calls) == 4
    for call in calls:
        assert len(call.args) == 1, ast.unparse(call)
        assert {k.arg for k in call.keywords} <= {'partition_id'}, ast.unparse(call)


@pytest.mark.parametrize(
    ('recipe_id', 'partition_id'),
    [
        ('US_population-acs-2024', 'b25077'),
        ('US_population-gazetteer-2024', 'tracts'),
        ('US_built-prices-fhfa-2025', None),
        ('US_economy-price-house-fhfa-2026_state', None),
    ],
)
def test_the_recipes_named_today_resolve_to_the_same_file(recipe_id, partition_id):
    """Leaving the unit to the recipe reads the file that 'US' read."""
    recipe = get_recipe_by_id(recipe_id)
    assert str(recipe['admin_id']) == 'US'
    # `get_dataset` passes the recipe's own admin id when given none.
    assert get_output_path(
        recipe, recipe['admin_id'], partition_id=partition_id
    ) == get_output_path(recipe, 'US', partition_id=partition_id)
