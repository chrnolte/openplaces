"""The shipped tables and recipes of the party category step.

Every name here is fabricated: invented places and bodies, no person.
"""

from __future__ import annotations

import pandas as pd
import pytest

from openplaces.core.attribute_registry import PARTY_TYPES
from openplaces.io.curator import party_type as pt
from openplaces.recipe import apply_recipe_patches, get_recipe_by_id

RULES = 'US_parcel-openplaces-2026_party-type-name-rules'
ORGANIZATIONS = 'US_parcel-openplaces-2026_party-type-organizations'
FL_CODES = 'US-FL_property-openplaces-2026_owner-type-codes'


def test_shipped_tables_load_inside_the_vocabulary():
    rules = pt.load_name_rules(RULES)
    assert rules and all(r.party_type in PARTY_TYPES for r in rules)
    assert all(len(r.scope.levels) in (1, 2) for r in rules)
    organizations = pt.load_organizations(ORGANIZATIONS)
    assert all(kind.startswith('nonprofit_') for _, kind, _ in organizations)
    codes = dict(pt.load_code_table(FL_CODES))
    assert list(codes) == ['use_group_code', 'owner_public_code']


def test_florida_public_owner_code_decides_no_level():
    # Architect's decision, 2026-11-28: the counties code PUBLIC_LND
    # differently (Lake files nearly all public land under C since
    # 2022; Polk files water management districts under S).
    codes = dict(pt.load_code_table(FL_CODES))['owner_public_code']
    assert set(codes.values()) == {pt.LEVEL_NOT_STATED}
    assert 'R' not in codes and 'Railroad Owned (locally assessed)' not in codes


def test_no_rule_is_scoped_to_arkansas_officials():
    # The places table listed two Arkansas officials by name; that row
    # was left out. The one Arkansas row kept names a board.
    arkansas = [r for r in pt.load_name_rules(RULES) if str(r.scope) == 'US-AR']
    assert [r.pattern.pattern for r in arkansas] == ['INDUSTRIAL DEVELOPMENT BOARD']


@pytest.mark.parametrize(
    ('name', 'admin_id', 'expected'),
    [
        ('BLUEFIN HOLLOW CDD', 'US-FL-LA', 'public_local'),
        ('BLUEFIN HOLLOW CDD', 'US-WI-DA', None),
        ('MARROWSTONE WATER MANAGEMENT DISTRICT', 'US-FL-LA', 'public_regional'),
        # Outside Florida the old national row reads it as local.
        ('MARROWSTONE WATER MANAGEMENT DISTRICT', 'US-WI-DA', 'public_local'),
        ('TIITF/FABRICATED AGENCY', 'US-FL-PO', 'public_state'),
        ('STATE OF QUILLBOROUGH', 'US-WI-DA', 'public_state'),
        ('QUILLBOROUGH COUNTY', 'US-WI-DA', 'public_local'),
        ('QUILLBOROUGH COUNTY HOLDINGS LLC', 'US-WI-DA', 'other'),
        ('USAFABRICATED PANTRY', 'US-WI-DA', None),
        ('THE NATURE CONSERVANCY', 'US-WI-DA', 'nonprofit_conservation'),
        ('BLUEFIN HOLLOW LAND TRUST', 'US-FL-LA', None),
        # Ruling M32 item 4: a county rule skips land-trust and
        # conservancy names, which fall through (no name rule decides
        # them; `other` in the step).
        ('QUILLBOROUGH COUNTY LAND TRUST', 'US-WI-DA', None),
        ('LAND TRUST OF QUILLBOROUGH COUNTY', 'US-WI-DA', None),
        ('MARROWSTONE COUNTY CONSERVANCY', 'US-WI-DA', None),
        ('CONSERVANCY OF MARROWSTONE COUNTY', 'US-WI-DA', None),
        ('QUILLBOROUGH COUNTY LAND TRUST LLC', 'US-WI-DA', 'other'),
    ],
)
def test_shipped_rules_on_fabricated_names(name, admin_id, expected):
    out = pt.classify_names(pd.Series([name]), admin_id, RULES, ORGANIZATIONS)
    got = out['party_type'].iloc[0]
    assert (None if pd.isna(got) else got) == expected


def _steps(recipe_id, admin_id=None):
    recipe = get_recipe_by_id(recipe_id)
    if admin_id is not None:
        recipe, _ = apply_recipe_patches(recipe, admin_id)
    return recipe['pipeline']


def _position(steps, name, column=None):
    return [
        i
        for i, s in enumerate(steps)
        if s['step'] == name and (column is None or s.get('column') == column)
    ]


@pytest.mark.parametrize(
    ('recipe_id', 'columns'),
    [
        ('US_property-openplaces-2026', ['owner_type']),
        ('US_transaction-openplaces-2026', ['buyer_type', 'seller_type']),
    ],
)
def test_categories_are_written_while_names_are_still_there(recipe_id, columns):
    steps = _steps(recipe_id)
    keep = _position(steps, 'keep_registered_columns')
    assert len(keep) == 1
    for column in columns:
        (at,) = _position(steps, 'classify_party_type', column)
        assert at < keep[0]


def test_transactions_read_only_their_own_parties():
    steps = _steps('US_transaction-openplaces-2026')
    named = {
        s['column']: s['name_columns']
        for s in steps
        if s['step'] == 'classify_party_type'
    }
    assert named == {'buyer_type': ['grantee'], 'seller_type': ['grantor']}
    assert not any(
        s.get('codes') or s.get('protected_area')
        for s in steps
        if s['step'] == 'classify_party_type'
    )


@pytest.mark.parametrize(
    'recipe_id', ['US_parcel-openplaces-2026', 'US_property-openplaces-2026']
)
def test_florida_patches_name_the_code_table(recipe_id):
    (step,) = [
        s for s in _steps(recipe_id, 'US-FL-LA') if s['step'] == 'classify_party_type'
    ]
    assert step['codes'] == FL_CODES
    (step,) = [
        s for s in _steps(recipe_id, 'US-WI-DA') if s['step'] == 'classify_party_type'
    ]
    assert 'codes' not in step


def _parcel_area_specs(admin_id):
    (step,) = [
        s
        for s in _steps('US_parcel-openplaces-2026', admin_id)
        if s['step'] == 'classify_party_type'
    ]
    return step['protected_area']


def test_padus_ngo_land_is_read_like_public_land():
    # Ruling M32 item 2: the same place in the order and the same share.
    gov, ngo = _parcel_area_specs('US-WI-DA')
    assert gov['flag_column'] == 'has_public_land'
    assert ngo == {
        'flag_column': 'has_nonprofit_land',
        'owner_type_column': 'protected_area_owner_type',
        'mapping': {'NGO': 'nonprofit_conservation'},
    }
    enrich = get_recipe_by_id('US_parcel_rules-protectedarea-usgs-padus41')
    flags = {
        s.get('flag_column'): s.get('min_share')
        for s in enrich['pipeline']
        if s.get('flag_column')
    }
    assert flags['has_nonprofit_land'] == flags['has_public_land'] == 0.5


def test_padus_special_districts_state_no_regional_level():
    # Ruling M34 states (2026-11-30): regional is below the state and
    # above the county; PAD-US's DIST may be a sub-county district.
    gov, _ = _parcel_area_specs('US-WI-DA')
    assert gov['mapping']['DIST'] == pt.LEVEL_NOT_STATED
    for admin_id in ('US-MA-SOM', 'US-CA-SU', 'US-NJ-CU'):
        assert _parcel_area_specs(admin_id)[1] == gov


def test_massachusetts_reads_open_space_first_and_leaves_public_nonprofit():
    specs = _parcel_area_specs('US-MA-SOM')
    massgis = specs[0]
    assert massgis['share_column'] == 'protected_open_space_share'
    assert massgis['min_share'] == 0.5
    assert massgis['label'] == 'MassGIS open space (owner type)'
    mapping = massgis['mapping']
    for kind in ('Land Trust', 'L', 'Conservation Organization', 'G'):
        assert mapping[kind] == 'nonprofit_conservation'
    assert mapping['Private Non-Profit'] == mapping['N'] == 'nonprofit_other'
    # Public Non-Profit (B) is the maintainer's to place.
    assert 'Public Non-Profit' not in mapping and 'B' not in mapping
    assert set(mapping.values()) <= set(PARTY_TYPES)
    assert specs[1:] == _parcel_area_specs('US-WI-DA')


# Ruling M34 "states" (2026-11-29): a state layer's owner type first,
# then the national PAD-US lines.
_STATE_LAYERS = {
    'US-CA-SU': (
        'CPAD protected areas (owner type)',
        'US-CA_parcel_rules-openspace-greeninfo-2026',
    ),
    'US-NJ-CU': (
        'NJDEP open space (owner type)',
        'US-NJ_parcel_rules-openspace-njdep-2026',
    ),
}


@pytest.mark.parametrize('admin_id', sorted(_STATE_LAYERS))
def test_state_layers_are_read_first_on_the_canonical_columns(admin_id):
    label, enrich_id = _STATE_LAYERS[admin_id]
    specs = _parcel_area_specs(admin_id)
    first = specs[0]
    assert first['label'] == label
    assert first['share_column'] == 'protected_open_space_share'
    assert first['owner_type_column'] == 'protected_open_space_owner_type'
    assert first['min_share'] == 0.5
    assert set(first['mapping'].values()) <= set(PARTY_TYPES)
    assert specs[1:] == _parcel_area_specs('US-WI-DA')
    (merge,) = [
        s
        for s in _steps('US_parcel-openplaces-2026', admin_id)
        if s['step'] == 'merge_enrichments'
    ]
    (entry,) = [r for r in merge['recipes'] if r['recipe_id'] == enrich_id]
    assert set(entry['columns'].values()) == {
        'protected_open_space_share',
        'protected_open_space_id',
        'protected_open_space_owner_type',
    }
    enrich = get_recipe_by_id(enrich_id)
    (overlay,) = enrich['pipeline']
    assert overlay['share_column'] == 'protected_open_space_share'
    assert overlay['columns'] == {
        'protected_open_space_owner_type': 'protected_open_space_owner_type'
    }
    reference = get_recipe_by_id(overlay['reference_recipe_id'])
    source = reference['dataset'].source
    assert source.license and source.terms_url
    assert source.redistribution_restricted is False


def _classify_on_layer(admin_id, values, share=0.9):
    """owner_type of nameless fabricated lots, each on one owner type."""
    from openplaces.core.schema import AdminId
    from openplaces.io.curator import CurateState

    frame = pd.DataFrame(
        {
            'protected_open_space_share': [share] * len(values),
            'protected_open_space_owner_type': values,
            'owner_name': [None] * len(values),
        }
    )
    state = CurateState(
        recipe={},
        entity_recipe={},
        admin_id=AdminId(admin_id),
        verbose=False,
        timer=None,
        curated=frame,
    )
    out = pt.classify_party_type(
        state,
        column='owner_type',
        name_columns=['owner_name'],
        name_rules=RULES,
        protected_area=_parcel_area_specs(admin_id),
    ).curated
    return out['owner_type'].tolist()


@pytest.mark.parametrize(
    ('value', 'expected'),
    [
        ('Federal / Federal Agency', 'public_federal'),
        ('State / State Agency', 'public_state'),
        ('County / County Agency', 'public_local'),
        ('County / County Agency - Parks', 'public_local'),
        ('City / City Agency', 'public_local'),
        ('Special District / Water District', 'public_level_not_stated'),
        ('Special District / Recreation/Parks District', 'public_level_not_stated'),
        ('Joint / Joint Powers Authority', 'public_level_not_stated'),
        ('Non Profit / Non Profit - Land Trust', 'nonprofit_conservation'),
        ('Non Profit / Non Profit - Conservation', 'nonprofit_conservation'),
        ('Non Profit / Non Profit - Education', 'nonprofit_other'),
        ('Non Profit / Non Profit - Other', 'nonprofit_other'),
        # For the maintainer: level and type disagree.
        ('Non Profit / Non Profit - Cemetery District', 'not_classified'),
        ('Private / Non Profit - Other', 'not_classified'),
        ('Home Owners Association / Home Owners Association', 'not_classified'),
        ('Tribal / Other', 'not_classified'),
        ('Private / Commercial', 'not_classified'),
    ],
)
def test_california_cpad_codes(value, expected):
    assert _classify_on_layer('US-CA-SU', [value]) == [expected]


@pytest.mark.parametrize(
    ('value', 'expected'),
    [
        ('Federal', 'public_federal'),
        ('State', 'public_state'),
        ('County', 'public_local'),
        ('Municipal', 'public_local'),
        # No definition states it is above the county (ruling M34
        # states): public, level not stated.
        ('Regional', 'public_level_not_stated'),
        ('Nonprofit', 'nonprofit_conservation'),
        ('Private', 'not_classified'),
    ],
)
def test_new_jersey_green_acres_codes(value, expected):
    assert _classify_on_layer('US-NJ-CU', [value]) == [expected]


@pytest.mark.parametrize('admin_id', sorted(_STATE_LAYERS))
def test_state_layers_decide_nothing_below_half_the_lot(admin_id):
    value = 'State / State Agency' if admin_id.startswith('US-CA') else 'State'
    assert _classify_on_layer(admin_id, [value], share=0.4) == ['not_classified']


def test_a_state_layer_is_not_read_in_another_state():
    # Rhode Island and Pennsylvania layers were not built (terms).
    for admin_id in ('US-RI-PR', 'US-PA-CU', 'US-WI-DA'):
        specs = _parcel_area_specs(admin_id)
        assert specs == _parcel_area_specs('US-WI-DA')
        assert all(s.get('share_column') is None for s in specs)
