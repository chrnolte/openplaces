"""`empty_partitions_ok` accepts one empty partition of one unit.

A panel source can ship one release of one unit without rows (MassGIS:
one town's CY21_FY21 assessor table). Declared per unit and partition,
that partition is accepted and its reason survives the roll-up into
the unit's `_all` file; any other empty partition of the unit, and any
other unit, still raises. Fabricated rows only.
"""

from pathlib import Path

import pandas as pd
import pytest

from openplaces import cfg
from openplaces.io import read_parquet, save_parquet
from openplaces.io.aggregate import (
    aggregate_partitions,
    read_empty_partitions,
    read_partition_coverage,
)
from openplaces.io.ingester.download import (
    EmptyDownloadError,
    empty_download_allowed,
    refuse_empty_source,
)
from openplaces.io.ingester.empty_outputs import save_empty_table
from openplaces.recipe import get_output_path, get_recipe_by_id

DECLARED = {'empty_partitions_ok': {'US-XX-AAA': ['CY21_FY21']}}


def test_the_declared_partition_of_the_declared_unit_is_allowed():
    assert (
        empty_download_allowed(DECLARED, ['US-XX-AAA', 'US-XX'], 'CY21_FY21')
        == 'empty_partitions_ok'
    )


@pytest.mark.parametrize(
    ('units', 'partition_id'),
    [
        (['US-XX-AAA', 'US-XX'], 'CY22_FY22'),
        (['US-XX-BBB', 'US-XX'], 'CY21_FY21'),
        (['US-XX-AAA', 'US-XX'], None),
    ],
)
def test_another_partition_or_unit_is_not(units, partition_id):
    assert empty_download_allowed(DECLARED, units, partition_id) is None


def test_empty_download_ok_still_answers_as_before():
    assert empty_download_allowed({'empty_download_ok': True}, [None]) == (
        'empty_download_ok'
    )
    assert empty_download_allowed({'empty_download_ok': ['US-XX-AAA']}, ['US-XX-AAA'])
    assert empty_download_allowed({}, ['US-XX-AAA'], 'CY21_FY21') is None


def _refuse(partition_id, unit='US-XX-AAA'):
    partition = {'partition_id_to_download': partition_id}
    refuse_empty_source(
        DECLARED,
        'US-XX_property-fabricated-panel',
        partition,
        Path('town.gdb'),
        [unit, 'US-XX'],
        detail='layer M000Assess',
        keep_files=True,
    )
    return partition


def test_the_declared_partition_is_accepted_and_names_its_key():
    partition = _refuse('CY21_FY21')
    assert partition['empty_declared_by'] == {'US-XX-AAA': 'empty_partitions_ok'}


def test_another_partition_of_the_unit_still_raises():
    with pytest.raises(EmptyDownloadError, match='CY22_FY22'):
        _refuse('CY22_FY22')


def test_another_unit_still_raises():
    with pytest.raises(EmptyDownloadError, match='US-XX-BBB'):
        _refuse('CY21_FY21', unit='US-XX-BBB')


# The roll-up keeps the empty partition's reason. A real panel recipe
# gives the paths; the data directory is a temporary one.
RECIPE_ID = 'US-FL_property-fldor-2026'
ADMIN_ID = 'US-FL-UN'


@pytest.fixture
def cache_to_tmp(tmp_path, monkeypatch):
    monkeypatch.setitem(cfg.config['directories'], 'cache', tmp_path)
    return tmp_path


def _frame(year, n):
    return pd.DataFrame(
        {
            'parcel_id_assessor': [f'P-{i:04d}' for i in range(n)],
            'tax_year': [year] * n,
            'total_value_market': [100.0 + i for i in range(n)],
        }
    )


def test_the_roll_up_keeps_the_empty_partitions_reason(cache_to_tmp):
    recipe = get_recipe_by_id(RECIPE_ID)
    save_parquet(
        _frame(2010, 3), get_output_path(recipe, ADMIN_ID, partition_id='2010')
    )
    save_empty_table(
        get_output_path(recipe, ADMIN_ID, partition_id='2011'),
        'source_has_none',
        'fabricated: the source holds no rows in partition 2011; allowed by '
        'empty_partitions_ok',
        frame=_frame(2011, 0),
    )
    save_parquet(
        _frame(2012, 2), get_output_path(recipe, ADMIN_ID, partition_id='2012')
    )

    aggregate_partitions(
        recipe, single_file=True, admin_ids=ADMIN_ID, partition_column='tax_year'
    )
    final = get_output_path(recipe, ADMIN_ID, partition_id='all')
    assert read_parquet(final)['tax_year'].tolist() == [2010] * 3 + [2012] * 2
    assert read_partition_coverage(final) == {'2010', '2011', '2012'}
    empties = read_empty_partitions(final)
    assert list(empties) == ['2011']
    assert empties['2011'].startswith('source_has_none: ')
    assert 'empty_partitions_ok' in empties['2011']

    # A later run of another partition keeps the record.
    save_parquet(
        _frame(2012, 4), get_output_path(recipe, ADMIN_ID, partition_id='2012')
    )
    aggregate_partitions(
        recipe,
        single_file=True,
        admin_ids=ADMIN_ID,
        partition_column='tax_year',
        partition_ids=['2012'],
    )
    assert list(read_empty_partitions(final)) == ['2011']
    assert len(read_parquet(final)) == 7
