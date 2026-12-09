"""Every personal-column guard reads one test, and an exemption is granted
name by name.

`core.attribute_registry.is_personal_attribute('owner_type_source')` is
true, but the curate drop and `export_delivery` read the column as its
attribute (`owner_type`, exempt by ruling M26) and so kept it, in the
curated parcels and in a bundle's evidence file. The guards now read
`openplaces.recipe.is_personal_column`, which calls a column personal
where its own name or its attribute is: a companion of an exempt
category stays only where its exact name is listed in
`NON_PERSONAL_OWNER_ATTRIBUTES`. The maintainer listed the two labels
the curates write (ruling M39, 2026-11-30: "m39 exempt"), so output
stays as it was. Every name here is a column name; no cell value is
read or written.
"""

from __future__ import annotations

import inspect

import pytest

from openplaces.core.attribute_registry import NON_PERSONAL_OWNER_ATTRIBUTES
from openplaces.io import delivery
from openplaces.recipe import is_personal_column

PERSONAL = [
    'owner_name',
    'owner_name_parcel',
    'owner_name_source',
    'owner_address',
    'grantor',
    'grantor_source',
    'grantee_address',
    'owner_fabricated_field',
    # Companions of an exempt category that are not listed by name.
    'owner_type_parcel',
    'owner_type_all',
    'owner_type_conflict',
    'owner_public_code_parcel',
    'owner_type_source_source',
]
NOT_PERSONAL = [
    # The four exact names of NON_PERSONAL_OWNER_ATTRIBUTES.
    'owner_type',
    'owner_public_code',
    'owner_type_source',
    'owner_public_code_source',
    'buyer_type',
    'buyer_type_source',
    'seller_type_source',
    'protected_area_owner_type',
    'address',
    'address_source',
    'land_value_market_parcel',
]


@pytest.mark.parametrize('column', PERSONAL)
def test_personal_names_and_their_forms_are_personal(column):
    assert is_personal_column(column)


@pytest.mark.parametrize('column', NOT_PERSONAL)
def test_categories_labels_and_places_are_not(column):
    assert not is_personal_column(column)


def test_the_four_exact_names_are_the_exemptions():
    assert set(NON_PERSONAL_OWNER_ATTRIBUTES) == {
        'owner_type',
        'owner_public_code',
        'owner_type_source',
        'owner_public_code_source',
    }


@pytest.mark.parametrize('column', PERSONAL + NOT_PERSONAL)
def test_the_curate_drop_and_the_delivery_agree(monkeypatch, column):
    import openplaces.config as config
    from openplaces.io.curator.formatters import personal_columns

    monkeypatch.setattr(config, 'get_keep_personal_columns', lambda: False)
    expected = is_personal_column(column)
    assert bool(personal_columns([column])) is expected
    assert delivery._is_personal_column(column) is expected


def test_the_delivery_reads_no_second_personal_test():
    # Every file kind (canonical, sidecars, evidence) filters through
    # _is_personal_column; nothing in the module tests a name by itself.
    source = inspect.getsource(delivery)
    assert 'is_personal_attribute(' not in source
    body = inspect.getsource(delivery._is_personal_column)
    assert body.count('is_personal_column(column)') == 1
