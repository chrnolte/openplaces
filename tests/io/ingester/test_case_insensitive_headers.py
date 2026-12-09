"""`case_insensitive_headers` reads a release written in another case.

One NC OneMap Pitt snapshot writes its whole field list in upper case.
With the option, it ingests to the same columns as a lower-case
release; two headers differing only by case raise. Without the option
nothing changes. Fabricated rows only.
"""

from pathlib import Path

import pandas as pd
import pytest

from openplaces.core.schema import Entity
from openplaces.io.ingester.table_ingester import TableIngester


class _Timer:
    def mark(self, *args, **kwargs):
        pass


def _recipe(**extra):
    return {
        'admin_id': 'US-XX',
        'entity': Entity('property', 'fabricated', 'panel'),
        'columns': {
            'parcel_id_admin2': 'nparno',
            'total_value_market': 'parval',
            'improvement_value_market': 'improvval',
        },
        'partition_id_column': 'source_release',
        'drop_duplicates': [
            'parcel_id_admin2',
            'total_value_market',
            'improvement_value_market',
        ],
        **extra,
    }


def _run(recipe, raw, partition='03-04-2022'):
    ingester = TableIngester(
        recipe,
        {'partition_id_to_download': partition},
        {'admin_id_to_process': 'US-XX-AAA'},
        Path('.'),
        _Timer(),
    )
    return ingester._preprocess_recipe_data(raw)


def _rows(case):
    names = ['nparno', 'parval', 'improvval', 'ownname']
    if case == 'upper':
        names = [n.upper() for n in names]
    return pd.DataFrame(
        [['P1', 10.0, 4.0, 'x'], ['P1', 10.0, 4.0, 'x'], ['P2', 7.0, 0.0, 'y']],
        columns=names,
    )


def test_an_upper_case_release_ingests_to_the_same_columns():
    recipe = _recipe(case_insensitive_headers=True)
    lower = _run(recipe, _rows('lower'), '11-23-2026')
    upper = _run(recipe, _rows('upper'), '03-04-2022')
    mapped = ['parcel_id_admin2', 'total_value_market', 'improvement_value_market']
    assert list(lower.columns) == list(upper.columns)
    pd.testing.assert_frame_equal(
        lower[mapped].reset_index(drop=True), upper[mapped].reset_index(drop=True)
    )
    assert len(upper) == 2
    assert upper['source_release'].tolist() == ['03-04-2022', '03-04-2022']


def test_without_the_option_an_upper_case_release_still_raises():
    with pytest.raises(ValueError, match='NPARNO'):
        _run(_recipe(), _rows('upper'))


def test_headers_differing_only_by_case_raise():
    raw = _rows('lower').assign(NPARNO=['Q1', 'Q1', 'Q2'])
    with pytest.raises(ValueError, match='differ only by letter case'):
        _run(_recipe(case_insensitive_headers=True), raw)
