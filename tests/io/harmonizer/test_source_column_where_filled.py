"""A `{col}_source` column exists only where a source labeled a cell.

A join that tracks provenance writes a sidecar for every column it
joins. Where it fills no cell of a column (a key the spine already
holds on every row, or a column every reference leaves empty), the
sidecar would name no source anywhere, so none is created. Values are
fabricated.
"""

import geopandas as gpd
import pandas as pd

from openplaces.io.harmonizer.links import _write_prioritized


def _spine() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            'admin3_id': ['XX-AA-BBB'] * 3,
            'land_value_market': [100.0, None, None],
        }
    )


def test_column_no_source_filled_gets_no_source_column():
    spine = _spine()
    # The spine holds the key on every row: a gap fill writes nothing.
    _write_prioritized(
        spine,
        'admin3_id',
        pd.Series(['XX-AA-BBB'] * 3),
        majority_coverage=1.01,
        provenance_token='src_a',
    )
    # A new column every reference row leaves empty.
    _write_prioritized(
        spine, 'year_built', pd.Series([None] * 3), provenance_token='src_a'
    )
    # A per-row token that names no source where a value was written.
    _write_prioritized(
        spine,
        'stories',
        pd.Series([2.0, None, None]),
        provenance_token=pd.Series([None, None, None], dtype=object),
    )
    assert 'admin3_id_source' not in spine.columns
    assert 'year_built_source' not in spine.columns
    assert 'stories_source' not in spine.columns


def test_column_with_one_filled_cell_keeps_its_source_column():
    spine = _spine()
    _write_prioritized(
        spine,
        'land_value_market',
        pd.Series([None, 250.0, None]),
        provenance_token='src_b',
    )
    _write_prioritized(
        spine,
        'stories',
        pd.Series([None, None, 1.0]),
        provenance_token=pd.Series([None, None, 'src_c'], dtype=object),
    )
    assert spine['land_value_market_source'].tolist() == [pd.NA, 'src_b', pd.NA]
    assert spine['stories_source'].tolist() == [pd.NA, pd.NA, 'src_c']


def test_existing_source_column_stays_when_a_later_source_fills_nothing():
    spine = _spine()
    spine['land_value_market_source'] = pd.Series(['src_a', pd.NA, pd.NA], dtype=object)
    _write_prioritized(
        spine,
        'land_value_market',
        pd.Series([None] * 3),
        provenance_token='src_b',
    )
    assert spine['land_value_market_source'].tolist() == ['src_a', pd.NA, pd.NA]
