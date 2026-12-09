"""A `drop_duplicates` subset column the table lacks raises with its cause.

One release of a multi-release source can carry a mapped field under
another header; the mapped name is then absent and pandas' KeyError
named only it. The error now names the source headers not found and
the partition, and the subset is never narrowed to what is present.
Fabricated rows only.
"""

from pathlib import Path

import pandas as pd
import pytest

from openplaces.core.schema import Entity
from openplaces.io.ingester.table_ingester import TableIngester


class _Timer:
    def mark(self, *args, **kwargs):
        pass


def _recipe():
    return {
        'admin_id': 'US-XX',
        'entity': Entity('property', 'fabricated', 'panel'),
        'columns': {'parcel_id_admin2': 'nparno', 'total_value_market': 'parval'},
        'drop_duplicates': ['parcel_id_admin2', 'total_value_market'],
    }


def _run(raw):
    ingester = TableIngester(
        _recipe(),
        {'partition_id_to_download': '01-01-2017'},
        {'admin_id_to_process': 'US-XX-AAA'},
        Path('.'),
        _Timer(),
    )
    return ingester._preprocess_recipe_data(raw)


def test_a_release_with_other_headers_raises_naming_them():
    raw = pd.DataFrame({'NPARNO': ['P1', 'P1'], 'PARVAL': [10.0, 10.0]})
    with pytest.raises(ValueError, match='nparno') as err:
        _run(raw)
    message = str(err.value)
    assert '01-01-2017' in message
    assert 'parval' in message
    assert 'NPARNO' in message


def test_the_subset_still_drops_where_every_column_is_present():
    raw = pd.DataFrame({'nparno': ['P1', 'P1', 'P2'], 'parval': [10.0, 10.0, 5.0]})
    out = _run(raw)
    assert len(out) == 2
