"""The sale-window forms of `add_roll_changes_after_sale` need no rows.

`{attribute}_before_sale`, `{attribute}_min_after_sale` and
`{attribute}_max_after_sale` are forms of a registered roll attribute
(`recipe.naming.SALE_WINDOW_FORMS`), read by `attribute_of` like the
other modifiers.
"""

import pytest

from openplaces.core.attribute_registry import load_registry
from openplaces.recipe import attribute_of, is_known_column

BASES = (
    'improvement_value_market',
    'living_area_sqft',
    'year_built',
    'n_buildings',
    'deletion_value',
)
FORMS = ('_before_sale', '_min_after_sale', '_max_after_sale')
NAMES = {f'{base}{form}': base for base in BASES for form in FORMS}


def test_the_fifteen_names_are_forms_not_rows():
    assert len(NAMES) == 15
    registered = load_registry().index
    for column in NAMES:
        assert column not in registered, column


@pytest.mark.parametrize(('column', 'attribute'), sorted(NAMES.items()))
def test_each_form_resolves_to_its_roll_attribute(column, attribute):
    assert attribute in load_registry().index
    assert attribute_of(column) == attribute
    assert is_known_column(column)


@pytest.mark.parametrize(
    'column',
    [
        'improvement_value_market_mean_after_sale',
        'improvement_value_market_after_sale',
        'year_built_min_before_sale',
        'fabricated_nonsense_column_before_sale',
        'fabricated_nonsense_column_max_after_sale',
    ],
)
def test_a_near_miss_is_not_known(column):
    assert attribute_of(column) not in load_registry().index
    assert not is_known_column(column)


def test_the_step_columns_without_a_form_keep_their_rows():
    registered = load_registry().index
    for column in (
        'roll_year_before_sale',
        'n_roll_years_after_sale',
        'n_roll_years_without_living_area_sqft_after_sale',
        'permit_date_after_sale',
        'permit_kind_after_sale',
    ):
        assert column in registered
        assert attribute_of(column) == column
