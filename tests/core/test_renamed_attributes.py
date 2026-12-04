"""Tests for deprecated column names and how stored tables read them.

A rename keeps the former name in `renamed_attributes.csv`; a table
stored before the rename reads under the new name, and is not
rewritten (ruling M38, 2026-11-30).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from openplaces.core import attribute_registry
from openplaces.core.attribute_registry import (
    load_registry,
    load_renamed_attributes,
    rename_stored_columns,
)
from openplaces.core.tax_class import TAX_CLASS_PARTS, coalesce_tax_class
from openplaces.io.tables import parquet_columns, read_parquet


def test_a_former_name_is_no_registry_row():
    registered = set(load_registry().index)

    assert not set(load_renamed_attributes()) & registered


def test_every_new_base_name_is_registered():
    """Each renamed base attribute has its row under the new name.

    Evidence forms (`_building_nsi`, `_parcel`, ...) are not rows of
    their own, so only the names without a form are checked.
    """
    path = Path(attribute_registry.__file__).parent / 'renamed_attributes.csv'
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    registered = set(load_registry().index)
    for new in table['new_name']:
        if new.startswith('occupancy_group_') or new == 'occupancy_category':
            continue
        assert new in registered, new


def test_stored_names_map_exactly_and_never_by_prefix():
    renames = rename_stored_columns(
        ['use_group', 'use_group_code', 'group', 'group_rank', 'use_group_parcel']
    )

    # `group_rank` starts with a former name and is no form of it.
    assert renames == {
        'use_group': 'tax_class_description',  # rename: keep
        'use_group_code': 'tax_class_code',  # rename: keep
        'group': 'occupancy_group',
        'use_group_parcel': 'tax_class_description_parcel',  # rename: keep
    }


def test_a_table_holding_the_new_name_keeps_both():
    assert rename_stored_columns(['use_group', 'tax_class_description']) == {}


def test_read_parquet_reads_a_stored_table_under_current_names(tmp_path):
    path = tmp_path / 'stored.parquet'
    pd.DataFrame(
        {
            'use_group': ['RES', 'COM'],  # rename: keep
            'use_group_code': ['101', '300'],  # rename: keep
            'land_use_class': ['Single-Family', None],
        },
        index=pd.Index(['p1', 'p2'], name='parcel_id'),
    ).to_parquet(path)

    assert parquet_columns(path) == [
        'tax_class_description',
        'tax_class_code',
        'land_use_class',
        'parcel_id',
    ]
    whole = read_parquet(path)
    assert list(whole.columns) == [
        'tax_class_description',
        'tax_class_code',
        'land_use_class',
    ]
    part = read_parquet(
        path,
        columns=['tax_class_code'],
        filters=[('tax_class_description', '==', 'RES')],
    )
    assert part['tax_class_code'].tolist() == ['101']


def test_coalesce_puts_the_source_words_first():
    frame = pd.DataFrame(
        {
            'tax_class_description': ['RES', None, None],
            'tax_class_group': ['residential', 'commercial', None],
        }
    )

    values = coalesce_tax_class(frame, TAX_CLASS_PARTS)
    assert values.where(values.notna(), None).tolist() == [
        'RES',
        'commercial',
        None,
    ]
    assert coalesce_tax_class(frame[[]], TAX_CLASS_PARTS) is None
