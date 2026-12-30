"""Per-entity means over several rasters, combined (combine_raster_means).

Every value here is fabricated: three 4 by 4 rasters of 1 m cells, one
per partition of a stand-in raster recipe, and boxes drawn on them.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from openplaces.core.schema import AdminId
from openplaces.io.enricher import EnrichState, lookup_step
from openplaces.io.enricher import zonal as zonal_module
from openplaces.io.enricher.zonal import resolve_raster_reference
from openplaces.io.steps import resolve_step_columns

CRS = 'EPSG:5070'
NODATA = -9999.0
UNIT = AdminId('US-XX-ABC')

BOXES = {
    # Inside the top-left cell.
    'one_cell': box(0.2, 3.2, 0.8, 3.8),
    # Half on the top-left cell, half on the cell to its right.
    'two_cells': box(0.5, 3.2, 1.5, 3.8),
    # Inside the bottom-right cell, which partition b leaves empty.
    'gap_in_b': box(3.2, 0.2, 3.8, 0.8),
    # Off the rasters.
    'outside': box(20, 20, 21, 21),
}


def _grids():
    """Partition id to its grid; all share the top row's two cells."""
    grids = {}
    for name, (left, right) in {'a': (10, 20), 'b': (40, 80), 'c': (1, 3)}.items():
        data = np.full((4, 4), 5.0, dtype='float32')
        data[0, 0] = left
        data[0, 1] = right
        grids[name] = data
    grids['b'][3, 3] = NODATA
    return grids


@pytest.fixture
def partitions(tmp_path, monkeypatch):
    """Three rasters on disk, served as partitions of recipe `r`."""
    paths = {}
    for name, data in _grids().items():
        path = tmp_path / f'r_{name}.tif'
        with rasterio.open(
            path,
            'w',
            driver='GTiff',
            height=4,
            width=4,
            count=1,
            dtype='float32',
            crs=CRS,
            transform=from_origin(0, 4, 1, 1),
            nodata=NODATA,
        ) as dst:
            dst.write(data, 1)
        paths[name] = path
    calls = []

    def fake_get_dataset(recipe, admin_id, partition_id=None):
        calls.append((str(admin_id), partition_id))
        return paths[partition_id]

    monkeypatch.setattr(zonal_module, 'get_recipe_by_id', lambda rid: {'id': rid})
    monkeypatch.setattr(zonal_module, 'get_save_admin_level', lambda r: 1)
    monkeypatch.setattr(zonal_module, 'get_dataset', fake_get_dataset)
    return calls


def _state(spine=None):
    if spine is None:
        spine = gpd.GeoDataFrame(
            {'geometry': list(BOXES.values())},
            index=pd.Index(list(BOXES), name='parcel_id'),
            crs=CRS,
        )
    return EnrichState(
        recipe={},
        entity_recipe={},
        admin_id=UNIT,
        verbose=False,
        timer=None,
        spine=spine,
        evidence=pd.DataFrame(index=spine.index),
    )


def _combine(**kwargs):
    arguments = {
        'raster_recipe_id': 'r',
        'partitions': ['a', 'b', 'c'],
        'column': 'value',
        **kwargs,
    }
    return lookup_step('combine_raster_means')(_state(), **arguments).evidence['value']


def test_mean_is_the_plain_mean_of_the_partition_means(partitions):
    values = _combine()
    assert values['one_cell'] == pytest.approx((10 + 40 + 1) / 3)


def test_sum_adds_the_partition_means(partitions):
    values = _combine(combine='sum')
    assert values['one_cell'] == pytest.approx(10 + 40 + 1)


def test_cells_weigh_by_the_fraction_inside_the_polygon(partitions):
    values = _combine(combine='sum')
    assert values['two_cells'] == pytest.approx(15 + 60 + 2)


def test_an_entity_missing_in_one_partition_gets_no_value(partitions):
    values = _combine()
    assert pd.isna(values['gap_in_b'])
    # Without partition b the same entity has a value.
    assert _combine(partitions=['a', 'c'])['gap_in_b'] == pytest.approx(5.0)


def test_an_entity_off_the_rasters_gets_no_value(partitions):
    assert pd.isna(_combine()['outside'])


def test_a_spine_off_the_rasters_gets_the_column_all_missing(partitions):
    spine = gpd.GeoDataFrame(
        {'geometry': [BOXES['outside']]},
        index=pd.Index(['outside'], name='parcel_id'),
        crs=CRS,
    )
    state = lookup_step('combine_raster_means')(
        _state(spine), raster_recipe_id='r', partitions=['a'], column='value'
    )
    assert state.evidence['value'].isna().all()


def test_each_partition_is_read_at_the_raster_recipes_unit(partitions):
    _combine()
    assert partitions == [('US', 'a'), ('US', 'b'), ('US', 'c')]


def test_the_column_is_float(partitions):
    assert _combine().dtype == 'float64'


@pytest.mark.parametrize(
    ('kwargs', 'match'),
    [
        ({'combine': 'median'}, 'combine must be one of'),
        ({'partitions': []}, 'at least one'),
        ({'partitions': 'a'}, 'at least one'),
        ({'partitions': ['a', 'a']}, 'repeats'),
    ],
)
def test_malformed_arguments_raise(partitions, kwargs, match):
    with pytest.raises(ValueError, match=match):
        _combine(**kwargs)


def test_a_spine_without_geometry_raises(partitions):
    spine = pd.DataFrame(index=pd.Index(['x'], name='parcel_id'))
    with pytest.raises(ValueError, match='spine_geom'):
        lookup_step('combine_raster_means')(
            _state(spine), raster_recipe_id='r', partitions=['a'], column='value'
        )


def test_the_step_declares_its_column():
    params = {'raster_recipe_id': 'r', 'partitions': ['a'], 'column': 'value'}
    columns = resolve_step_columns(lookup_step('combine_raster_means'), params)
    assert columns.writes == {'value'}
    assert columns.reads == {'geometry'}


def test_a_partition_reference_names_the_partition_file(partitions):
    path = resolve_raster_reference(_state(), raster_recipe_id='r', partition='b')
    assert path.name == 'r_b.tif'
    assert partitions == [('US', 'b')]


def test_a_partition_reference_excludes_layer_year_and_path(partitions):
    with pytest.raises(ValueError, match='partition'):
        resolve_raster_reference(
            _state(), raster_recipe_id='r', partition='b', year=2020
        )
    with pytest.raises(ValueError, match='partition'):
        resolve_raster_reference(
            _state(), raster_recipe_id='r', partition='b', layer='x', year=2020
        )
