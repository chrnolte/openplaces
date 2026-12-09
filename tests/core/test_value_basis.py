"""Tests for the value-basis naming rule (rulings M40b and M42).

One column holds one value basis, and its name says which; a recipe
that maps a value column without its basis fails to load.
"""

from __future__ import annotations

import pandas as pd
import pytest

from openplaces.core.value_basis import (
    BASIS_ENDINGS,
    BASIS_INFERRED,
    ValueBasisError,
    check_value_basis,
    find_basisless_value_columns,
    is_basisless_value_column,
    name_basis,
    read_value_parts_on_one_basis,
    swap_value_basis,
)
from openplaces.recipe.loading import get_recipe_dict


@pytest.mark.parametrize(
    ('column', 'basis'),
    [
        ('land_value_market', 'market'),
        ('improvement_value_assessed', 'assessed'),
        ('total_value_taxable', 'taxable'),
        ('land_value_exempt', 'exempt'),
        ('land_value_use', 'use'),
        ('land_value_market_parcel_whole', 'market'),
        ('total_value_market_prior_year', 'market'),
        ('special_feature_value_assessed', 'assessed'),
        ('land_value', None),
        ('land_value_region_id', None),
    ],
)
def test_name_states_its_basis(column, basis):
    assert name_basis(column) == basis


@pytest.mark.parametrize(
    'column',
    [
        'land_value',
        'improvement_value',
        'total_value',
        'special_feature_value',
        'other_value',
        'land_value_parcel',
        'market_value',
        'current_use_value',
        'land_value_preferential',
        'tax_value_net',
    ],
)
def test_bare_and_retired_names_have_no_basis(column):
    assert is_basisless_value_column(column)


@pytest.mark.parametrize(
    'column',
    [
        'land_value_market',
        'total_value_assessed',
        'land_value_use',
        'land_value_region_id',
        'land_value_per_ha_log_region_nb',
        'land_value_2010',
        'tax_amount_net',
        'market_value_homestead',
        'year_built',
    ],
)
def test_named_and_unrelated_columns_pass(column):
    assert not is_basisless_value_column(column)


def test_check_reads_keys_outputs_layers_and_layouts():
    recipe = {
        'recipe_id': 'XX_parcel-fabricated-2026',
        'columns': {'land_value': 'LANDVAL', 'total_value_market': 'TOTVAL'},
        'transformations': [{'type': 'binary', 'output': 'improvement_value'}],
        'additional_layers': [{'columns': {'market_value': 'JV'}}],
        'fixed_width': [['total_value', 8], ['source_field', 4]],
    }

    assert find_basisless_value_columns(recipe) == [
        'land_value',
        'total_value',
        'improvement_value',
        'market_value',
    ]


def test_a_layout_field_the_recipe_maps_further_is_a_source_name():
    recipe = {
        'columns': {'total_value_market': 'market_value'},
        'fixed_width': [['market_value', 14]],
    }

    assert find_basisless_value_columns(recipe) == []


def test_refusal_names_the_field_and_the_four_endings():
    recipe = {'recipe_id': 'XX_parcel-fabricated-2026', 'columns': {'land_value': 'L'}}

    with pytest.raises(ValueBasisError) as raised:
        check_value_basis(recipe)

    message = str(raised.value)
    assert 'land_value' in message
    for ending in BASIS_ENDINGS:
        assert f'_{ending}' in message
    assert BASIS_INFERRED in message


def test_refusal_names_what_replaced_a_retired_name():
    recipe = {
        'recipe_id': 'XX_parcel-fabricated-2026',
        'columns': {'market_value': 'JV'},
    }

    with pytest.raises(ValueBasisError, match='total_value_market'):
        check_value_basis(recipe)


def test_the_loader_refuses_a_value_column_without_basis(tmp_path):
    path = tmp_path / 'XX_parcel-fabricated-2026.yaml'
    path.write_text(
        'admin_id: XX\n'
        'entity: parcel-fabricated-2026\n'
        'stage: ingest\n'
        'columns:\n'
        '  total_value: TOTVAL\n',
        encoding='utf-8',
    )

    with pytest.raises(ValueBasisError, match='total_value'):
        get_recipe_dict(path, 'XX')


def test_the_loader_accepts_a_value_column_with_its_basis(tmp_path):
    path = tmp_path / 'XX_parcel-fabricated-2026.yaml'
    path.write_text(
        'admin_id: XX\n'
        'entity:\n'
        '  entity_type: parcel\n'
        '  source: {source_id: fabricated}\n'
        '  version: 2026\n'
        'stage: ingest\n'
        'columns:\n'
        '  total_value_assessed: TOTVAL  # basis inferred\n',
        encoding='utf-8',
    )

    assert get_recipe_dict(path, 'XX')['columns'] == {'total_value_assessed': 'TOTVAL'}


@pytest.mark.parametrize(
    ('column', 'basis', 'swapped'),
    [
        ('improvement_value_market', 'assessed', 'improvement_value_assessed'),
        (
            'improvement_value_market_parcel_whole',
            'assessed',
            'improvement_value_assessed_parcel_whole',
        ),
        ('at_sale_land_value_assessed', 'market', 'at_sale_land_value_market'),
        (
            'improvement_value_market_per_ha',
            'assessed',
            'improvement_value_assessed_per_ha',
        ),
        ('structure_value', 'assessed', None),
        ('land_value_use', 'market', None),
    ],
)
def test_a_swap_keeps_the_part_and_its_form(column, basis, swapped):
    assert swap_value_basis(column, basis) == swapped


def _evidence_frame():
    # Rows: both bases; market only; assessed only; neither; land
    # assessed beside improvement market (the NC-GAT case).
    nan = float('nan')
    return pd.DataFrame(
        {
            'land_value_market': [10.0, 20.0, nan, nan, nan],
            'improvement_value_market': [90.0, 0.0, nan, nan, 50.0],
            'land_value_assessed': [1.0, nan, 30.0, nan, 40.0],
            'improvement_value_assessed': [9.0, nan, 70.0, nan, nan],
        }
    )


def test_a_presence_test_reads_market_else_assessed():
    frame = _evidence_frame()
    read, basis = read_value_parts_on_one_basis(frame, ['improvement_value_market'])
    values = read['improvement_value_market']
    assert values.iloc[:3].tolist() == [90.0, 0.0, 70.0]
    assert values.iloc[3:4].isna().all()
    assert values.iloc[4] == 50.0
    assert basis.iloc[:3].tolist() == ['market', 'market', 'assessed']
    assert pd.isna(basis.iloc[3])


def test_a_share_test_never_reads_one_part_of_each_basis():
    frame = _evidence_frame()
    parts = ['improvement_value_market', 'land_value_market']
    read, basis = read_value_parts_on_one_basis(frame, parts)
    assert read.iloc[0].tolist() == [90.0, 10.0]
    assert read.iloc[2].tolist() == [70.0, 30.0]
    # Land assessed, improvement market: the test does not speak.
    assert read.iloc[4].isna().all()
    assert pd.isna(basis.iloc[4])


def test_a_basis_without_the_column_is_skipped():
    frame = _evidence_frame().drop(columns='improvement_value_market')
    read, basis = read_value_parts_on_one_basis(frame, ['improvement_value_market'])
    assert basis.iloc[0] == 'assessed'
    assert read['improvement_value_market'].iloc[0] == 9.0


def test_any_reads_the_first_basis_stating_one_part():
    frame = _evidence_frame()
    parts = ['improvement_value_market', 'land_value_market']
    read, basis = read_value_parts_on_one_basis(frame, parts, stated='any')
    # Improvement market only: read on market, land left missing.
    assert basis.iloc[4] == 'market'
    assert read.iloc[4, 0] == 50.0 and pd.isna(read.iloc[4, 1])
    with pytest.raises(ValueError, match='stated'):
        read_value_parts_on_one_basis(frame, parts, stated='some')
