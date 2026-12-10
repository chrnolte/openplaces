"""A party's category goes wherever the names it was read from go.

`owner_type`, `buyer_type` and `seller_type` are no personal columns,
so the evidence supplement carries them. Read from a restricted roll's
owner names or a restricted recorder's parties, they are withheld as
those inputs are (`share: derived_from:`, redaction rule 7), in the
canonical pass and the supplement alike, while an open source's ship.
Sources, units and values are fabricated.
"""

from __future__ import annotations

import pandas as pd

from openplaces.io.delivery import share_derived_from
from openplaces.io.delivery.redaction import WITHHELD, withhold
from openplaces.recipe import get_recipe_by_id

RESTRICTED_UNIT = 'US-NC-AL'
OPEN_UNIT = 'US-NC-BB'
KNOWN = {'closedroll', 'openroll', 'closedrecorder'}


def _source(source_id, entity_type, attributes):
    return {
        'source_id': source_id,
        'recipe_id': f'{RESTRICTED_UNIT}_{entity_type}-{source_id}-2026',
        'license': 'fabricated: no redistribution',
        'terms_url': 'https://example.org/terms',
        'reasons': ['redistribution restricted'],
        'entity_type': entity_type,
        'admin_id': RESTRICTED_UNIT,
        'attributes': attributes,
        'layer_source': False,
        'via_entities': [],
    }


def _parcels():
    # As a delivery pass reads them: the category and its label, never
    # the owner name (personal columns are not read).
    return pd.DataFrame(
        {
            'admin3_id': [RESTRICTED_UNIT, RESTRICTED_UNIT, OPEN_UNIT],
            'owner_type': ['public_local', 'other', 'public_state'],
            'owner_type_source': ['name_rule', 'name_without_rule', 'name_rule'],
        },
        index=pd.Index(['a', 'b', 'c'], name='parcel_id'),
    )


def test_the_recipes_declare_what_the_categories_are_read_from():
    parcel = share_derived_from(get_recipe_by_id('US_parcel-openplaces-2026'))
    assert 'owner_name' in parcel['owner_type']
    assert {'tax_class_code', 'protected_area_owner_type'} <= set(parcel['owner_type'])
    sales = share_derived_from(get_recipe_by_id('US_transaction-openplaces-2026'))
    assert sales['buyer_type'] == ['grantee']
    assert sales['seller_type'] == ['grantor']


def test_a_restricted_rolls_owner_category_is_withheld_an_open_one_ships():
    derived = share_derived_from(get_recipe_by_id('US_parcel-openplaces-2026'))
    roll = _source('closedroll', 'property', ['owner_name', 'land_value_market'])
    # The same call serves the canonical pass and the supplement.
    for frame in (_parcels(), _parcels()[['admin3_id', 'owner_type']]):
        out, counts = withhold(
            frame, [roll], 'admin3_id', KNOWN, supplied={}, derived_from=derived
        )
        assert out['owner_type'].isna().tolist() == [True, True, False]
        assert counts['closedroll']['cells'] == 2
        if 'owner_type_source' in out:
            assert out['owner_type_source'].tolist()[:2] == [WITHHELD, WITHHELD]


def test_a_restricted_roll_without_owner_names_leaves_the_category():
    derived = share_derived_from(get_recipe_by_id('US_parcel-openplaces-2026'))
    roll = _source('closedroll', 'property', ['land_value_market'])
    out, counts = withhold(
        _parcels(), [roll], 'admin3_id', KNOWN, supplied={}, derived_from=derived
    )
    assert out['owner_type'].notna().all()


def test_a_restricted_recorders_party_categories_are_withheld():
    derived = share_derived_from(get_recipe_by_id('US_transaction-openplaces-2026'))
    recorder = _source('closedrecorder', 'transaction', ['grantor', 'grantee', 'price'])
    sales = pd.DataFrame(
        {
            'admin3_id': [RESTRICTED_UNIT, OPEN_UNIT],
            'buyer_type': ['public_local', 'other'],
            'seller_type': ['other', 'public_state'],
        },
        index=pd.Index(['t1', 't2'], name='transaction_id'),
    )
    out, _ = withhold(
        sales, [recorder], 'admin3_id', KNOWN, supplied={}, derived_from=derived
    )
    assert out['buyer_type'].isna().tolist() == [True, False]
    assert out['seller_type'].isna().tolist() == [True, False]
