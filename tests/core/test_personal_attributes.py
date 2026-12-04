"""The personal-column rule and its one exception list.

`is_personal_attribute` is the one definition of a personal column.
Its exceptions are exact names of columns that hold a category about
the owner and never a name (maintainer's ruling M26, 2026-11-28), and
the provenance labels of those two (ruling M39, 2026-11-30).
These tests pin the list, so that adding a name to it is a visible
decision, and pin that nothing else moved.
"""

from __future__ import annotations

import re

import pytest

from openplaces.core.attribute_registry import (
    NON_PERSONAL_OWNER_ATTRIBUTES,
    PARTY_TYPES,
    PERSONAL_ATTRIBUTE_PREFIXES,
    is_personal_attribute,
    load_registry,
)

#: The two owner categories (ruling M26, 2026-11-28) and their
#: provenance labels (ruling M39, 2026-11-30).
CATEGORIES = {'owner_type', 'owner_public_code'}
LABELS = {'owner_type_source', 'owner_public_code_source'}


def test_the_exception_list_is_exactly_the_two_categories_and_their_labels():
    # Adding a name here is a maintainer's decision: change this test
    # with it, and say in the registry row why the column holds no name.
    assert set(NON_PERSONAL_OWNER_ATTRIBUTES) == CATEGORIES | LABELS


@pytest.mark.parametrize('name', sorted(NON_PERSONAL_OWNER_ATTRIBUTES))
def test_each_exception_is_a_plain_name_not_a_pattern(name):
    assert re.fullmatch(r'[a-z][a-z0-9_]*', name), name
    # An exception only makes sense for a name the prefix rule catches.
    assert name.startswith(PERSONAL_ATTRIBUTE_PREFIXES)


@pytest.mark.parametrize('name', sorted(CATEGORIES))
def test_each_category_is_a_registered_categorical(name):
    registry = load_registry()
    assert name in registry.index, name
    assert registry.at[name, 'data_type'] == 'categorical', name


@pytest.mark.parametrize('name', sorted(LABELS))
def test_each_label_is_the_provenance_sidecar_of_a_category(name):
    assert name.removesuffix('_source') in CATEGORIES
    assert NON_PERSONAL_OWNER_ATTRIBUTES[name] is None


@pytest.mark.parametrize(
    ('name', 'vocabulary'),
    [(n, v) for n, v in NON_PERSONAL_OWNER_ATTRIBUTES.items() if v is not None],
)
def test_a_stated_vocabulary_is_named_in_the_registry_row(name, vocabulary):
    description = load_registry().at[name, 'description']
    missing = [value for value in vocabulary if value not in description]
    assert not missing, f'{name} does not describe {missing}'


def test_owner_type_vocabulary_is_the_party_types():
    assert NON_PERSONAL_OWNER_ATTRIBUTES['owner_type'] == PARTY_TYPES
    assert len(set(PARTY_TYPES)) == len(PARTY_TYPES) == 9
    # The public values a consumer reads as public (ruling M26 a).
    assert [t for t in PARTY_TYPES if t.startswith('public_')] == [
        'public_federal',
        'public_state',
        'public_regional',
        'public_local',
        'public_level_not_stated',
    ]


def test_every_other_owner_grantor_grantee_column_stays_personal():
    registry = load_registry()
    prefixed = [
        name
        for name in registry.index
        if name.startswith(PERSONAL_ATTRIBUTE_PREFIXES)
        and name not in NON_PERSONAL_OWNER_ATTRIBUTES
    ]
    assert {'owner_name', 'owner_address', 'grantor', 'grantee'} <= set(prefixed)
    assert all(is_personal_attribute(name) for name in prefixed)


@pytest.mark.parametrize(
    'name',
    [
        'owner_name',
        'owner_name_2',
        'owner_relationship',
        'grantor',
        'grantee_address',
        # Near misses of an exception are not exceptions.
        'owner_types',
        'owner_type2',
        'owner_type_name',
        'owner_type_text',
        'owner_public_code_name',
        'owner_type_parcel',
        'owner_type_source_parcel',
        'owner_name_source',
    ],
)
def test_names_near_an_exception_stay_personal(name):
    assert is_personal_attribute(name), name


@pytest.mark.parametrize(
    'name',
    [
        'owner_type',
        'owner_public_code',
        'owner_type_source',
        'owner_public_code_source',
        'buyer_type',
        'seller_type',
    ],
)
def test_categories_are_not_personal(name):
    assert not is_personal_attribute(name)


def test_buyer_and_seller_columns_are_registered_categoricals():
    registry = load_registry()
    for name in ('buyer_type', 'seller_type'):
        assert registry.at[name, 'data_type'] == 'categorical'
        assert registry.at[name, 'entity_type'] == 'transaction'
        for value in PARTY_TYPES:
            assert value in registry.at['buyer_type', 'description'], value
