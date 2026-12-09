"""Every curate recipe runs the same two column steps, and the curator
refuses a table that would leave the build without them.

plans/same-column-steps-for-every-entity.md, ruling M33 (2026-11-29):
`drop_personal_columns` then `drop_unregistered_columns` open the format
phase of every curate recipe, whatever its entity, and each patch
recipe leaves them in place for the unit it covers. Every column name
in the save-time tests is fabricated.
"""

from __future__ import annotations

import pandas as pd
import pytest

from openplaces.core.schema import ENTITY_TYPES
from openplaces.diagnostics import find_recipes
from openplaces.io import curator
from openplaces.io.curator import UnpermittedColumnError, refuse_unpermitted_columns
from openplaces.recipe import apply_recipe_patches, get_recipe_by_id

COLUMN_STEPS = ['drop_personal_columns', 'drop_unregistered_columns']

#: Format steps that may follow the two: they write no new column.
LATER_STEPS = {'round_to_integers', 'order_columns', 'sort_rows'}


def _curate_recipes() -> list[tuple[str, str | None]]:
    """(recipe id, patch admin id or None) for every curate recipe.

    Every entity type, the building included (the phase-order test
    lists four and so never saw it), and every patch recipe applied
    for the unit it covers.
    """
    found = []
    for entity_type in ENTITY_TYPES:
        recipes = find_recipes(entity_type, stage='curate')
        if recipes.empty:
            continue
        patches = recipes.get('patches', pd.Series('', index=recipes.index))
        for row, patched in zip(recipes.itertuples(), patches, strict=True):
            if patched:
                admin_id = get_recipe_by_id(row.recipe_id).get('admin_id')
                found.append((patched, str(admin_id)))
            else:
                found.append((row.recipe_id, None))
    return sorted(set(found), key=lambda pair: (pair[0], pair[1] or ''))


CURATE_RECIPES = _curate_recipes()


def test_the_list_covers_every_entity_the_tree_curates():
    national = {recipe_id for recipe_id, admin_id in CURATE_RECIPES if not admin_id}
    for recipe_id in (
        'US_parcel-openplaces-2026',
        'US_building-openplaces-2026',
        'US_footprint-cheer-2026',
        'US_property-openplaces-2026',
        'US_transaction-openplaces-2026',
        'CO_transaction-openplaces-2026',
    ):
        assert recipe_id in national, recipe_id
    assert any(admin_id for _, admin_id in CURATE_RECIPES)


@pytest.mark.parametrize(('recipe_id', 'admin_id'), CURATE_RECIPES)
def test_both_column_steps_open_the_format_phase(recipe_id, admin_id):
    recipe = get_recipe_by_id(recipe_id)
    if admin_id is not None:
        recipe, _ = apply_recipe_patches(recipe, admin_id)
    pipeline = recipe['pipeline']
    names = [step['step'] for step in pipeline]
    for name in COLUMN_STEPS:
        assert names.count(name) == 1, (recipe_id, admin_id, name)
    start = names.index(COLUMN_STEPS[0])
    assert names[start : start + 2] == COLUMN_STEPS, (recipe_id, admin_id)
    for step in pipeline[start : start + 2]:
        assert set(step) == {'step'}, step
    before = [curator.step_phase(name) for name in names[:start]]
    assert 'format' not in before, (recipe_id, admin_id, names[:start])
    assert set(names[start + 2 :]) <= LATER_STEPS, (recipe_id, admin_id)


def _set_keep_personal(monkeypatch, keep: bool) -> None:
    import openplaces.config as config

    monkeypatch.setattr(config, 'get_keep_personal_columns', lambda: keep)


def _table(*columns) -> pd.DataFrame:
    return pd.DataFrame({c: ['fabricated'] for c in ['land_value_market', *columns]})


def test_a_table_without_such_columns_is_saved(monkeypatch):
    _set_keep_personal(monkeypatch, False)
    refuse_unpermitted_columns(_table('_join_id', 'year_built_source'), 'label')


def test_an_unregistered_column_is_refused_and_named(monkeypatch):
    _set_keep_personal(monkeypatch, True)
    with pytest.raises(UnpermittedColumnError, match='fabricated_raw_header'):
        refuse_unpermitted_columns(_table('fabricated_raw_header'), 'label')


def test_a_personal_column_is_refused_unless_the_installation_keeps_them(
    monkeypatch,
):
    frame = _table('owner_name', 'grantee_fabricated_field')
    _set_keep_personal(monkeypatch, False)
    with pytest.raises(UnpermittedColumnError) as raised:
        refuse_unpermitted_columns(frame, 'label')
    assert "personal column(s) ['owner_name', 'grantee_fabricated_field']" in str(
        raised.value
    )
    # Kept by the setting: a registered personal column is saved, an
    # unregistered one is still refused, as an unregistered column.
    _set_keep_personal(monkeypatch, True)
    with pytest.raises(UnpermittedColumnError) as raised:
        refuse_unpermitted_columns(frame, 'label')
    message = str(raised.value)
    assert 'personal column(s)' not in message
    assert "unregistered column(s) ['grantee_fabricated_field']" in message


def test_the_refusal_reads_the_one_personal_test(monkeypatch):
    # Ruling M39 (2026-11-30): the two provenance labels pass by their
    # exact names; another companion of an exempt category is personal.
    _set_keep_personal(monkeypatch, False)
    labels = ('owner_type', 'owner_type_source', 'owner_public_code_source')
    refuse_unpermitted_columns(_table(*labels), 'label')
    with pytest.raises(UnpermittedColumnError) as raised:
        refuse_unpermitted_columns(_table(*labels, 'owner_type_parcel'), 'label')
    assert "personal column(s) ['owner_type_parcel']" in str(raised.value)
