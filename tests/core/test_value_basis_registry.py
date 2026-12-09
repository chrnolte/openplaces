"""The registry and the read-time mapping after the value-basis rename.

Rulings M40b and M42 (2026-12-03): every value column names its basis,
and the bare names retire. The registry carries a row for each basis
column, none for a retired name; the read-time mapping
(`renamed_attributes.csv`) maps only the former names whose stored
column held one basis on every row. A stored table holding a former
name of mixed bases is rebuilt, never renamed at read.
"""

from __future__ import annotations

import pytest

from openplaces.core.attribute_registry import (
    get_attribute_order,
    load_registry,
    load_renamed_attributes,
    rename_stored_columns,
)
from openplaces.core.value_basis import (
    RETIRED_VALUE_COLUMNS,
    is_basisless_value_column,
    name_basis,
)

#: Former names whose stored columns held more than one basis (plan
#: vacancy-evidence-and-value-units, sections 9.1 and 10.1).
MIXED_FORMER_NAMES = (
    'land_value',  # basis: keep
    'improvement_value',  # basis: keep
    'total_value',  # basis: keep
    'market_value',  # basis: keep
    'current_use_value',  # basis: keep
    'special_feature_value',  # basis: keep
    'land_value_imputed',  # basis: keep
    'improvement_value_imputed',  # basis: keep
    'land_value_parcel',  # basis: keep
    'improvement_value_parcel',  # basis: keep
    'total_value_parcel',  # basis: keep
    'land_value_parcel_whole',  # basis: keep
    'improvement_value_parcel_whole',  # basis: keep
    'land_value_imputed_parcel_whole',  # basis: keep
    'improvement_value_imputed_parcel_whole',  # basis: keep
    'land_value_prior_year',  # basis: keep
    'improvement_value_prior_year',  # basis: keep
    'total_value_prior_year',  # basis: keep
    'at_sale_market_value',  # basis: keep
    'at_sale_land_value',  # basis: keep
    'sale_price_to_assessed_ratio',  # basis: keep
)

#: Former names that held one basis on every row, and their new names.
SINGLE_BASIS_RENAMES = {
    'land_value_preferential': 'land_value_use',  # basis: keep
    'tax_value_net': 'tax_amount_net',  # basis: keep
    'tax_value_gross': 'tax_amount_gross',  # basis: keep
    'other_value': 'other_value_market',  # basis: keep
}

NEW_VALUE_ROWS = (
    'land_value_market',
    'land_value_assessed',
    'land_value_taxable',
    'land_value_exempt',
    'land_value_use',
    'improvement_value_market',
    'improvement_value_assessed',
    'improvement_value_taxable',
    'improvement_value_exempt',
    'total_value_market',
    'total_value_assessed',
    'total_value_taxable',
    'total_value_exempt',
    'special_feature_value_market',
    'special_feature_value_assessed',
    'other_value_market',
    'tax_amount_net',
    'tax_amount_gross',
    'land_value_market_imputed',
    'improvement_value_market_imputed',
    'land_value_market_parcel_whole',
    'improvement_value_market_parcel_whole',
    'land_value_assessed_parcel_whole',
    'improvement_value_assessed_parcel_whole',
    'land_value_market_imputed_parcel_whole',
    'improvement_value_market_imputed_parcel_whole',
    'land_value_market_prior_year',
    'improvement_value_market_prior_year',
    'total_value_market_prior_year',
    'at_sale_total_value_market',
    'at_sale_land_value_market',
    'at_sale_land_value_assessed',
    'sale_price_to_total_value_market_ratio',
)


@pytest.mark.parametrize('name', NEW_VALUE_ROWS)
def test_every_basis_column_has_a_row(name):
    reg = load_registry()
    assert name in reg.index, name
    row = reg.loc[name]
    assert isinstance(row['description'], str) and row['description']
    if name.startswith(('land_value', 'improvement_value', 'total_value')):
        assert row['unit'] == 'USD'
        assert row['data_type'] == 'float'


def test_no_retired_name_has_a_row():
    reg = load_registry()
    retired = {*MIXED_FORMER_NAMES, *SINGLE_BASIS_RENAMES, *RETIRED_VALUE_COLUMNS}
    assert not retired & set(reg.index)


def test_every_registered_value_column_states_its_basis():
    reg = load_registry()
    basisless = [name for name in reg.index if is_basisless_value_column(name)]
    assert not basisless, basisless


def test_each_description_states_its_own_basis():
    reg = load_registry()
    for name in NEW_VALUE_ROWS:
        basis = name_basis(name)
        text = reg.at[name, 'description'].lower()
        if basis == 'market':
            assert 'market' in text, name
        elif basis == 'assessed':
            assert 'as taxed' in text, name
        elif basis in ('taxable', 'exempt'):
            assert 'as taxed' in text or 'taxation' in text, name
        elif basis == 'use':
            assert 'use-value' in text or 'use value' in text, name


def test_assessed_sorts_beside_market():
    for part in ('land_value', 'improvement_value', 'total_value'):
        market = get_attribute_order(f'{part}_market')
        assessed = get_attribute_order(f'{part}_assessed')
        assert market < assessed < market + 0.1, part
    ranks = [
        get_attribute_order(name)
        for name in NEW_VALUE_ROWS
        if get_attribute_order(name) is not None
    ]
    assert len(set(ranks)) == len(ranks)


def test_mixed_former_names_are_never_renamed_at_read():
    """A stored column of mixed bases is rebuilt, not mapped (10.1)."""
    renamed = load_renamed_attributes()
    for name in MIXED_FORMER_NAMES:
        assert name not in renamed, name
        for form in ('_source', '_parcel', '_all', '_per_area'):
            assert f'{name}{form}' not in renamed, name + form
    assert rename_stored_columns(MIXED_FORMER_NAMES) == {}


def test_single_basis_former_names_read_under_their_new_names():
    renamed = load_renamed_attributes()
    for old, new in SINGLE_BASIS_RENAMES.items():
        assert renamed[old] == new
        assert renamed[f'{old}_source'] == f'{new}_source'
    stored = ['other_value', 'other_value_source']  # basis: keep
    assert rename_stored_columns(stored) == {
        'other_value': 'other_value_market',  # basis: keep
        'other_value_source': 'other_value_market_source',  # basis: keep
    }
