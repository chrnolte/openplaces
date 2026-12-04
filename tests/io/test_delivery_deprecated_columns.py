"""Tests for the renamed columns a bundle also ships under former names.

Ruling M38 (2026-11-30) renamed the assessor's class columns; three of
them shipped. For one release a bundle carries each under its former
name as well, holding what that column held: the new parts coalesced,
the source's words first. The evidence file carries the six renamed
columns it shipped under their former names too, as copies.
"""

from __future__ import annotations

import pandas as pd
import pytest

from openplaces.core.schema import AdminId, Entity
from openplaces.io import read_parquet, save_parquet
from openplaces.io.delivery import export_delivery
from openplaces.io.delivery.deprecated import (
    DEPRECATED_BUNDLE_COLUMNS,
    DEPRECATED_EVIDENCE_COLUMNS,
    add_deprecated_columns,
    add_deprecated_evidence_columns,
)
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
    return pd.DataFrame(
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


def test_former_columns_hold_the_parts_coalesced():
    frame, added = add_deprecated_columns(_frame(), CANONICAL)

    def values(column):
        return frame[column].where(frame[column].notna(), None).tolist()

    assert added == list(DEPRECATED_BUNDLE_COLUMNS)
    assert values('use_group') == [  # rename: keep
        'RES SINGLE',
        'residential',
        'COMM STORE',
        None,
    ]
    assert values('use_group_code') == ['A1', 'B', None, None]
    assert values('use_subgroup') == [  # rename: keep
        'single family',
        None,
        'store',
        None,
    ]
    # The sidecar follows the part the value came from.
    assert values('use_group_source') == [
        'roll',
        'crosswalk',
        'roll',
        None,
    ]


def test_no_former_column_without_its_parts():
    frame, added = add_deprecated_columns(_frame(), ['admin3_id', 'price'])

    assert added == []
    assert not set(DEPRECATED_BUNDLE_COLUMNS) & set(frame.columns)


@pytest.fixture
def one_county(mock_data_root):
    save_parquet(_frame(), get_output_path(_recipe(), 'US-NC-AL'))


def test_bundle_carries_both_names_and_they_agree(one_county):
    """End to end through export_delivery: old and new, equal values."""
    paths = export_delivery(
        _recipe(), 'US-NC', admin_ids=['US-NC-AL'], allow_stale=True
    )

    canonical = read_parquet(paths['canonical'])
    for old, parts in DEPRECATED_BUNDLE_COLUMNS.items():
        assert old in canonical.columns
        for part in parts:
            assert part in canonical.columns
        expected = canonical[list(parts)].bfill(axis=1).iloc[:, 0]
        assert (
            canonical[old]
            .astype(object)
            .where(canonical[old].notna())
            .equals(expected.astype(object).where(expected.notna()))
        )


def _evidence_frame():
    """Fabricated rows carrying the renamed evidence columns."""
    frame = _frame()
    for number, new in enumerate(DEPRECATED_EVIDENCE_COLUMNS.values()):
        frame[new] = [f'v{number}', None, f'w{number}', None]
    return frame


def test_former_evidence_columns_are_copies():
    evidence = add_deprecated_evidence_columns(_evidence_frame())

    for old, new in DEPRECATED_EVIDENCE_COLUMNS.items():
        assert evidence[old].equals(evidence[new].rename(old))
        # Placed beside the column it copies.
        position = evidence.columns.get_loc(new)
        assert evidence.columns[position + 1] == old


def test_no_former_evidence_column_without_its_new_one():
    evidence = add_deprecated_evidence_columns(_frame())

    assert not set(DEPRECATED_EVIDENCE_COLUMNS) & set(evidence.columns)


@pytest.fixture
def one_county_with_evidence(mock_data_root):
    save_parquet(_evidence_frame(), get_output_path(_recipe(), 'US-NC-AL'))


def test_evidence_file_carries_both_names_and_they_agree(one_county_with_evidence):
    """End to end through export_delivery: the evidence file, old and new."""
    paths = export_delivery(
        _recipe(), 'US-NC', admin_ids=['US-NC-AL'], allow_stale=True
    )

    # Read without the read-time rename, as a reader of the former
    # schema would.
    evidence = pd.read_parquet(paths['evidence'])
    for old, new in DEPRECATED_EVIDENCE_COLUMNS.items():
        assert new in evidence.columns
        assert old in evidence.columns
        assert evidence[old].equals(evidence[new].rename(old))


@pytest.mark.parametrize(
    'recipe_id', ['US_parcel-openplaces-2026', 'US_transaction-openplaces-2026']
)
def test_shipping_recipes_declare_the_new_names(recipe_id):
    """The share lists name the new columns, never a former one."""
    columns = get_recipe_by_id(recipe_id)['share']['columns']

    assert 'tax_class_description' in columns
    assert 'tax_class_group' in columns
    assert not set(DEPRECATED_BUNDLE_COLUMNS) & set(columns)
