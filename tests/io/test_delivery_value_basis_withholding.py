"""A withholding keyed on one basis of a roll value withholds its part.

Before ruling M40b a source mapping the bare `land_value` withheld every
column starting with it (`land_value_preferential`, `land_value_parcel`,
`land_value_imputed`) by prefix. With the bases split, a source that
maps `land_value_market` must still withhold `land_value_assessed`,
`land_value_use` and every other basis of its land, in every form.
Fabricated values throughout.
"""

import pandas as pd
import pytest

from openplaces.core.attribute_registry import load_registry
from openplaces.core.value_basis import (
    AT_SALE_PREFIX,
    BASIS_ENDINGS,
    USE_VALUE_COLUMN,
    VALUE_PARTS,
    find_value_part,
    list_basis_siblings,
)
from openplaces.io.delivery.redaction import (
    _names_attribute,
    withheld_value_columns,
    withhold,
)

FORMS = (
    '',
    '_parcel',
    '_parcel_whole',
    '_imputed',
    '_imputed_parcel_whole',
    '_prior_year',
    '_per_area',
    '_source',
)


def _value_names() -> list[str]:
    """Every value column built from core.value_basis."""
    names = [f'{part}_{basis}' for part in VALUE_PARTS for basis in BASIS_ENDINGS]
    return [*names, USE_VALUE_COLUMN]


def _names_of_part(part: str) -> set[str]:
    """Every name of *part*: each basis in each form, at sale too, and
    every registered column of the part."""
    names = set()
    for base in list_basis_siblings(part):
        for form in FORMS:
            names.add(f'{base}{form}')
            names.add(f'{AT_SALE_PREFIX}{base}{form}')
    registered = [c for c in load_registry().index if find_value_part(c) == part]
    assert registered or part in ('special_feature_value', 'other_value')
    names.update(registered)
    names.update(f'{c}_source' for c in registered)
    return names


@pytest.mark.parametrize('attribute', _value_names())
def test_a_withholding_on_one_basis_covers_every_name_of_its_part(attribute):
    part = find_value_part(attribute)
    for name in sorted(_names_of_part(part)):
        assert _names_attribute(name, attribute, 'parcel'), (attribute, name)


@pytest.mark.parametrize('attribute', _value_names())
def test_a_withholding_covers_no_other_part(attribute):
    part = find_value_part(attribute)
    for other in VALUE_PARTS:
        if other == part:
            continue
        for name in sorted(_names_of_part(other)):
            assert not _names_attribute(name, attribute, 'parcel'), (attribute, name)


@pytest.mark.parametrize('attribute', _value_names())
def test_the_withholding_list_names_every_basis_of_the_part(attribute):
    part = find_value_part(attribute)
    expected = {f'{part}_{basis}' for basis in BASIS_ENDINGS}
    if part == 'land_value':
        expected.add(USE_VALUE_COLUMN)
    assert set(withheld_value_columns(attribute)) == expected
    assert attribute in withheld_value_columns(attribute)


def test_former_value_names_are_covered():
    # Stored columns from before ruling M40b, and the retired names.
    for name in ('land_value', 'land_value_parcel', 'land_value_preferential'):
        assert _names_attribute(name, 'land_value_assessed', 'parcel'), name
    assert _names_attribute('market_value', 'total_value_exempt', 'parcel')
    assert _names_attribute('current_use_value', 'land_value_market', 'parcel')


def test_the_entity_and_source_tests_still_hold():
    # Another entity's value, or another source's, is not this one's.
    assert not _names_attribute(
        'land_value_assessed_building_nsi', 'land_value_market', 'parcel'
    )
    assert not _names_attribute(
        'land_value_assessed_otherroll',
        'land_value_market',
        'parcel',
        frozenset({'otherroll'}),
    )
    # A property source's values reach no parcel column by name.
    assert not _names_attribute(
        'land_value_assessed_parcel', 'land_value_market', 'property'
    )


def test_columns_that_hold_no_roll_value_are_not_covered():
    for name in (
        'land_value_region_id',
        'land_value_per_ha_log_county',
        'land_value_2010',
        'tax_amount_net',
    ):
        assert not _names_attribute(name, 'land_value_market', 'parcel'), name
    assert withheld_value_columns('year_built') == ()


def test_withhold_empties_every_basis_of_a_mapped_part():
    """A restricted roll that maps only market land: inside its scope
    the assessed, use and exempt land and their forms go too; the
    improvement it does not map stays."""
    roll = {
        'source_id': 'closedroll',
        'entity_type': 'parcel',
        'admin_id': 'US-XX-AAA',
        'attributes': ['land_value_market'],
        'reasons': ['redistribution restricted'],
    }
    frame = pd.DataFrame(
        {
            'admin3_id': ['US-XX-AAA', 'US-XX-BBB'],
            'land_value_market': [100.0, 200.0],
            'land_value_assessed': [40.0, 80.0],
            'land_value_use': [10.0, 20.0],
            'land_value_exempt': [5.0, 6.0],
            'land_value_assessed_parcel_whole': [41.0, 81.0],
            'at_sale_land_value_assessed': [39.0, 79.0],
            'improvement_value_assessed': [300.0, 400.0],
        },
        index=pd.Index(['a', 'b'], name='parcel_id'),
    )
    shipped, counts = withhold(frame, [roll], 'admin3_id', {'closedroll'})
    land = [c for c in frame.columns if c.startswith(('land_', 'at_sale_'))]
    assert shipped.loc['a', land].isna().all()
    # Outside the scope, and a part the roll does not map, ship.
    assert shipped.loc['b', land].notna().all()
    assert shipped['improvement_value_assessed'].tolist() == [300.0, 400.0]
    assert counts['closedroll']['cells'] == len(land)
