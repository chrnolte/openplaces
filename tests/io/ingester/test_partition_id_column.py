"""`partition_id_column` writes the download partition's id on every row.

A source that ships each release as a file of its own (MassGIS's past
assessor tables, one geodatabase per town and release) states no
release in its rows. The column keeps it through the roll-up, so
`aggregate_by: partition_column` can name it. Fabricated rows only.
"""

from pathlib import Path

import pandas as pd

from openplaces.core.schema import Entity
from openplaces.io.ingester.table_ingester import TableIngester


class _Timer:
    def mark(self, *args, **kwargs):
        pass


def _recipe(**extra):
    return {
        'admin_id': 'US-XX',
        'entity': Entity('property', 'fabricated', 'panel'),
        'columns': {'property_id_assessor': 'ACCT', 'year_built': 'YB'},
        **extra,
    }


def _raw():
    return pd.DataFrame({'ACCT': ['A1', 'A2'], 'YB': [1950, 2001]})


def _run(recipe, partition_id):
    ingester = TableIngester(
        recipe,
        {'partition_id_to_download': partition_id},
        {'admin_id_to_process': 'US-XX'},
        Path('.'),
        _Timer(),
    )
    return ingester._preprocess_recipe_data(_raw())


def test_every_row_carries_the_partition_id():
    out = _run(_recipe(partition_id_column='source_release'), 'CY20_FY21')
    assert out['source_release'].tolist() == ['CY20_FY21', 'CY20_FY21']
    assert str(out['source_release'].dtype) == 'string'


def test_a_transformation_can_read_it():
    recipe = _recipe(
        partition_id_column='source_release',
        transformations=[
            {
                'type': 'string',
                'operation': 'split_take',
                'input': 'source_release',
                'args': {'sep': '-', 'index': 2},
                'output': 'source_year',
            }
        ],
    )
    out = _run(recipe, '03-09-2021')
    assert out['source_year'].tolist() == ['2021', '2021']
    assert out['source_release'].tolist() == ['03-09-2021', '03-09-2021']


def test_without_the_key_no_column_is_added():
    out = _run(_recipe(), 'CY20_FY21')
    assert 'source_release' not in out.columns


def test_a_run_without_partitions_writes_a_missing_value():
    out = _run(_recipe(partition_id_column='source_release'), None)
    assert out['source_release'].isna().all()
