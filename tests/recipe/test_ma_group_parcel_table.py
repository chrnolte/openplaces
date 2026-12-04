"""The MA and NC occupancy-group tables replace the cohort fill there."""

from pathlib import Path

import pytest

from openplaces.core.schema import AdminId
from openplaces.io.curator.translation import first_match, load_translation_table
from openplaces.path import recipe_path
from openplaces.recipe import apply_recipe_patches, get_recipe_by_id

RID = 'US_parcel-openplaces-2026'


def _step(admin):
    recipe, _ = apply_recipe_patches(get_recipe_by_id(RID), AdminId(admin))
    names = [s['step'] for s in recipe['pipeline']]
    assert 'impute_from_group_statistic' not in names
    return next(
        s
        for s in recipe['pipeline']
        if s['step'] == 'translate_descriptions'
        and s['output'] == 'occupancy_group_tax'
    )


def _table(suffix):
    recipe = get_recipe_by_id(RID)
    path = Path(
        recipe_path(recipe['admin_id'], recipe['entity'], filename=f'{suffix}.csv')
    )
    return load_translation_table(str(path), 'occupancy_group_tax')


def _group(table, code):
    rule = first_match(code, table)
    return None if rule is None else rule.target


@pytest.mark.parametrize(
    ('admin', 'suffix'),
    [
        ('US-MA-SOM', 'occupancy-group-tax-ma'),
        ('US-MA-BOS', 'occupancy-group-tax-ma-bos'),
        ('US-NC-NHA', 'occupancy-group-tax-nc'),
    ],
)
def test_states_with_a_table_read_their_own(admin, suffix):
    assert _step(admin)['keywords'] == suffix


def test_other_states_keep_the_cohort_fill():
    recipe, _ = apply_recipe_patches(get_recipe_by_id(RID), AdminId('US-TX-GAL'))
    assert 'impute_from_group_statistic' in [s['step'] for s in recipe['pipeline']]


def test_codes_translate_from_their_definitions():
    state = _table('occupancy-group-tax-ma')
    assert _group(state, '970C') == 'Multi Family'  # housing authority
    assert _group(state, '1124') == 'Multi Family'  # apartments
    assert _group(state, '330') == 'Retail'  # auto sales, not an office
    assert _group(state, '931') == 'Government Services'  # improved municipal
    assert _group(state, '922') == 'Government Services'  # state police etc.
    assert _group(state, '930') is None  # vacant municipal land
    boston = _table('occupancy-group-tax-ma-bos')
    assert _group(boston, '970') == 'Church'
    assert _group(boston, '908') == 'Multi Family'


def test_nc_labels_name_a_group_only_where_they_state_one():
    table = _table('occupancy-group-tax-nc')
    assert all(rule.match_type == 'exact' for rule in table)
    assert _group(table, 'single family residential') == 'Single Family'
    assert _group(table, 'TOWNHOUSE') == 'Single Family'
    assert _group(table, 'R | MOBILE') == 'Manufactured Home'
    assert _group(table, 'Duplex') == 'Multi Family'
    # A bare class names no building type, and a label no row reads
    # stays silent.
    assert _group(table, 'Residential') is None
    assert _group(table, 'COMMERCIAL') is None
    # An abbreviation the label does not expand fixes no group.
    assert _group(table, 'SFR CA') is None
    # A second part naming the structure decides.
    assert _group(table, 'COMMERCIAL | SINGLE FAMILY RESIDENTIAL') == 'Single Family'
    assert first_match('a label no row reads', table) is None
