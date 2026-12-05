"""Wake County's land class codes are read by its own table only."""

from pathlib import Path

from openplaces.core.schema import AdminId
from openplaces.io.curator.translation import first_match, load_translation_table
from openplaces.path import recipe_path
from openplaces.recipe import apply_recipe_patches, get_recipe_by_id

RID = 'US_parcel-openplaces-2026'


def _translations(admin):
    recipe, _ = apply_recipe_patches(get_recipe_by_id(RID), AdminId(admin))
    return [
        s
        for s in recipe['pipeline']
        if s['step'] == 'translate_descriptions'
        and s['output'] == 'occupancy_group_tax'
    ]


def _table(suffix):
    recipe = get_recipe_by_id(RID)
    path = Path(
        recipe_path(recipe['admin_id'], recipe['entity'], filename=f'{suffix}.csv')
    )
    return load_translation_table(str(path), 'occupancy_group_tax')


def test_wake_reads_its_codes_after_the_state_labels():
    steps = _translations('US-NC-WAK')
    assert [s['keywords'] for s in steps] == [
        'occupancy-group-tax-nc',
        'occupancy-group-tax-nc-wak',
    ]
    # The county table only fills what the state table left empty.
    assert steps[1]['fill_only'] is True


def test_other_nc_counties_do_not_read_wake_codes():
    steps = _translations('US-NC-ROB')
    assert [s['keywords'] for s in steps] == ['occupancy-group-tax-nc']


def test_wake_codes_translate_from_the_county_list():
    table = _table('occupancy-group-tax-nc-wak')
    assert first_match('M', table).target == 'Manufactured Home'
    assert first_match('F', table).target == 'Agricultural'
    assert first_match('N', table).target == 'Multi Family'
    # Vacant and owner classes are stop rows: read, no group.
    assert first_match('V', table).target is None
    assert first_match('I', table).target is None
    assert first_match('X', table) is None
