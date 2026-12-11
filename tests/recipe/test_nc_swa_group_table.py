"""Swain County's building improvement codes are read by its own table.

The table sits beside the county's patch and is read after the state
table, for cells the state table left empty. Every row below is
fabricated; the codes are the county's published codes.
"""

import pandas as pd

from openplaces.core.provenance import LABEL_NAMES_NO_CLASS, LABEL_NOT_READ
from openplaces.core.schema import AdminId
from openplaces.io.curator import CurateState, translation
from openplaces.io.curator.classless import record_classless_reasons
from openplaces.io.curator.translation import (
    first_match,
    load_translation_table,
    source_override_path,
)
from openplaces.recipe import apply_recipe_patches, get_recipe_by_id

RID = 'US_parcel-openplaces-2026'
PATCH = 'US-NC-SWA_parcel-openplaces-2026'


def _translations(admin):
    recipe, _ = apply_recipe_patches(get_recipe_by_id(RID), AdminId(admin))
    return recipe, [
        s
        for s in recipe['pipeline']
        if s['step'] == 'translate_descriptions'
        and s['output'] == 'occupancy_group_tax'
    ]


def _table():
    path = source_override_path(PATCH, 'occupancy-group-tax')
    assert path is not None
    return load_translation_table(str(path), 'occupancy_group_tax')


def test_swain_reads_its_codes_after_the_state_labels():
    _, steps = _translations('US-NC-SWA')
    assert [s['keywords'] for s in steps] == [
        'occupancy-group-tax-nc',
        'occupancy-group-tax',
    ]
    assert steps[1]['recipe'] == PATCH
    # The county table only fills what the state table left empty.
    assert steps[1]['fill_only'] is True


def test_other_nc_counties_do_not_read_swain_codes():
    for admin in ('US-NC-ROB', 'US-NC-WAK'):
        _, steps = _translations(admin)
        assert all(s.get('recipe') != PATCH for s in steps)


def test_swain_codes_translate_as_the_county_states():
    table = _table()
    for code in ('01', '01R', '01T', '01M'):
        assert first_match(code, table).target == 'Single Family'
    for code in ('02', '03'):
        assert first_match(code, table).target == 'Manufactured Home'
    # Vacant Land is read and names no building: a stop row.
    vacant = first_match('97V', table)
    assert vacant.target is None and vacant.reviewed
    # Tree House Resort is not decided, and codes are matched whole.
    assert first_match('07', table) is None
    assert first_match('011', table) is None
    assert first_match('1', table) is None


def test_fabricated_lots_take_the_county_group_and_reason():
    recipe, steps = _translations('US-NC-SWA')
    curated = pd.DataFrame(
        {
            'tax_class_label': ['01R', '03', '97V', '07', 'Single Family'],
            'source': ['nconemap'] * 5,
        }
    )
    state = CurateState(
        recipe=recipe,
        entity_recipe={},
        admin_id=AdminId('US-NC-SWA'),
        verbose=False,
        timer=None,
        curated=curated,
    )
    for step in steps:
        params = {k: v for k, v in step.items() if k != 'step'}
        state = translation.translate_descriptions(state, **params)
    out = state.curated
    assert out['occupancy_group_tax'].tolist()[:2] == [
        'Single Family',
        'Manufactured Home',
    ]
    assert out['occupancy_group_tax'].iloc[2:4].isna().all()
    # The state table's own row still decides its text label.
    assert out['occupancy_group_tax'].iloc[4] == 'Single Family'

    # On the building, the stop row reads as a label naming no class,
    # the code without a row as a label not read.
    buildings = pd.DataFrame(
        {
            'occupancy_type': [pd.NA, pd.NA],
            'tax_class_label_parcel': ['97V', '07'],
            'occupancy_group_tax_source': out['occupancy_group_tax_source']
            .iloc[2:4]
            .tolist(),
        }
    )
    state.curated = buildings
    reasons = record_classless_reasons(state).curated['occupancy_type_source']
    assert reasons.tolist() == [LABEL_NAMES_NO_CLASS, LABEL_NOT_READ]
