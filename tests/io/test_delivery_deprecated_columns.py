"""Tests that a bundle ships a renamed column under its new name only.

Ruling M38 (2026-11-30) renamed the assessor's class columns and several
evidence columns. Ruling M38b (2026-12-04): a bundle carries no copy
under a former name, in the canonical file or the evidence file.
"""

from __future__ import annotations

import pandas as pd
import pytest

from openplaces.core.attribute_registry import load_renamed_attributes
from openplaces.core.schema import AdminId, Entity
from openplaces.io import save_parquet
from openplaces.io.delivery import export_delivery
from openplaces.recipe import get_output_path, get_recipe_by_id

CANONICAL = [
    'admin3_id',
    'price',
    'tax_class_description',
    'tax_class_group',
    'tax_class_code',
    'tax_subclass_description',
    'tax_subclass_group',
]

# Renamed columns an evidence file carries.
EVIDENCE = [
    'tax_class_label_parcel',
    'tax_class_text_parcel',
    'occupancy_group_building_nsi',
    'occupancy_group_footprint_fema',
]


def _recipe():
    return {
        'recipe_id': 'US_transaction-test-2026',
        'admin_id': AdminId('US'),
        'stage': 'curate',
        'entity': Entity('transaction', 'test', '2026'),
        'process_by': {'admin_level': 3},
        'save_to': {'data_dir': 'core'},
        'share': {
            'columns': CANONICAL,
            'geometry': False,
            'delivery': {'admin_level': 2, 'admin_ids': ['US-NC-AL']},
        },
    }


def _frame():
    """Fabricated rows: words only, a translation only, both, neither."""
    frame = pd.DataFrame(
        {
            'admin3_id': ['US-NC-AL'] * 4,
            'price': [1.0, 2.0, 3.0, 4.0],
            'tax_class_description': ['RES SINGLE', None, 'COMM STORE', None],
            'tax_class_group': [None, 'residential', 'commercial', None],
            'tax_class_code': ['A1', 'B', None, None],
            'tax_subclass_description': [None, None, 'store', None],
            'tax_subclass_group': ['single family', None, 'retail', None],
            'tax_class_description_source': ['roll', None, 'roll', None],
            'tax_class_group_source': [None, 'crosswalk', 'crosswalk', None],
        },
        index=pd.Index(['a', 'b', 'c', 'd'], name='transaction_id'),
    )
    for number, column in enumerate(EVIDENCE):
        frame[column] = [f'v{number}', None, f'w{number}', None]
    return frame


def _starts_with_former_name(column, former):
    return any(column == old or column.startswith(f'{old}_') for old in former)


@pytest.fixture
def one_county(mock_data_root):
    save_parquet(_frame(), get_output_path(_recipe(), 'US-NC-AL'))


def test_bundle_files_carry_no_former_name(one_county):
    """End to end through export_delivery: new names, no former ones."""
    paths = export_delivery(
        _recipe(), 'US-NC', admin_ids=['US-NC-AL'], allow_stale=True
    )
    # `group` became `occupancy_group`; as a bare word it also opens
    # unrelated names, so it is tested by the other former names.
    former = set(load_renamed_attributes()) - {'group'}

    # Read without the read-time rename, as a user of the file would.
    canonical = pd.read_parquet(paths['canonical'])
    evidence = pd.read_parquet(paths['evidence'])
    assert set(CANONICAL) <= set(canonical.columns)
    assert set(EVIDENCE) <= set(evidence.columns)
    for column in [*canonical.columns, *evidence.columns]:
        assert not _starts_with_former_name(column, former), column


@pytest.mark.parametrize(
    'recipe_id', ['US_parcel-openplaces-2026', 'US_transaction-openplaces-2026']
)
def test_shipping_recipes_declare_the_new_names(recipe_id):
    """The share lists name the new columns, never a former one."""
    columns = get_recipe_by_id(recipe_id)['share']['columns']

    assert 'tax_class_description' in columns
    assert 'tax_class_group' in columns
    assert not set(load_renamed_attributes()) & set(columns)
