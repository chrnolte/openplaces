"""Class shares of a categorical raster per polygon (measure_class_shares).

Every value here is fabricated: a 10 by 10 raster of 1 m cells whose
top half is class 41 (left) and 81 (right), and whose bottom half is
nodata (left) and class 11 (right); boxes drawn on it.
"""

from __future__ import annotations

from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

import openplaces.io.enricher as enricher_mod
from openplaces.core.schema import AdminId
from openplaces.geo.raster import compute_class_shares
from openplaces.io import read_parquet
from openplaces.io.enricher import Enricher, EnrichState, lookup_step
from openplaces.io.enricher import series as series_mod
from openplaces.io.enricher import zonal as zonal_module
from openplaces.io.enricher.series import SeriesRecipeError, series_layers
from openplaces.io.enricher.zonal import resolve_raster_reference
from openplaces.io.ingester import raster_ingester

CRS = 'EPSG:5070'
NODATA = 250
UNIT = AdminId('US-FL-ABC')
CLASSES = {
    11: 'water_share',
    41: 'forest_deciduous_share',
    81: 'pasture_share',
}
SUMS = {'forest_share': [41, 42, 43], 'wet_or_pasture_share': [11, 81]}


def _grid(top_right=81):
    data = np.empty((10, 10), dtype='uint8')
    data[:5, :5] = 41
    data[:5, 5:] = top_right
    data[5:, :5] = NODATA
    data[5:, 5:] = 11
    return data


def _write(path, data):
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=data.dtype,
        crs=CRS,
        transform=from_origin(0, 10, 1, 1),
        nodata=NODATA,
    ) as dst:
        dst.write(data, 1)
    return path


@pytest.fixture
def raster(tmp_path):
    return _write(tmp_path / 'classes.tif', _grid())


BOXES = {
    # Inside one cell of class 41.
    'one_cell': box(1.2, 8.2, 1.8, 8.8),
    # Half on 41, half on 81.
    'two_classes': box(3, 6, 7, 8),
    # On nodata only.
    'nodata': box(0.5, 1, 4, 4),
    # A third each on 41, 81 and 11; the rest on nodata.
    'part_nodata': box(3, 4, 7, 6),
    # Off the raster.
    'outside': box(20, 20, 21, 21),
    # Two polygons overlapping on x 4 to 6.
    'left': box(0, 5, 6, 10),
    'right': box(4, 5, 10, 10),
}


def _spine(names=tuple(BOXES), sale_year=None):
    frame = gpd.GeoDataFrame(
        {'geometry': [BOXES[n] for n in names]},
        index=pd.Index(list(names), name='parcel_id'),
        crs=CRS,
    )
    if sale_year is not None:
        frame.insert(0, 'sale_year', sale_year)
    return frame


def _state(spine):
    return EnrichState(
        recipe={},
        entity_recipe={},
        admin_id=UNIT,
        verbose=False,
        timer=None,
        spine=spine,
        evidence=pd.DataFrame(index=spine.index),
    )


def _measure(raster, spine=None, **kwargs):
    spine = _spine() if spine is None else spine
    state = lookup_step('measure_class_shares')(
        _state(spine),
        classes=CLASSES,
        sums=SUMS,
        raster_path=str(raster),
        **kwargs,
    )
    return state.evidence


@pytest.fixture(autouse=True)
def _raster_paths_as_given(monkeypatch):
    monkeypatch.setattr(zonal_module, 'resolve_raster_path', lambda p: p)


def test_a_polygon_inside_one_cell_takes_that_class(raster):
    row = _measure(raster).loc['one_cell']
    assert row['forest_deciduous_share'] == pytest.approx(1.0)
    assert row['forest_share'] == pytest.approx(1.0)


def test_a_class_absent_from_the_polygon_is_zero(raster):
    row = _measure(raster).loc['one_cell']
    assert row['pasture_share'] == 0
    assert row['water_share'] == 0


def test_shares_across_cells_of_two_classes(raster):
    row = _measure(raster).loc['two_classes']
    assert row['forest_deciduous_share'] == pytest.approx(0.5)
    assert row['pasture_share'] == pytest.approx(0.5)


def test_a_polygon_on_nodata_only_is_missing_not_zero(raster):
    evidence = _measure(raster)
    assert evidence.loc['nodata'].isna().all()
    assert evidence.loc['outside'].isna().all()


def test_shares_are_of_the_valid_area(raster):
    row = _measure(raster).loc['part_nodata']
    for column in ('forest_deciduous_share', 'pasture_share', 'water_share'):
        assert row[column] == pytest.approx(1 / 3)
    # Water counts in the denominator like any class.
    assert row[list(CLASSES.values())].sum() == pytest.approx(1.0)


def test_sums_add_their_classes_and_stay_missing_without_cells(raster):
    evidence = _measure(raster)
    assert evidence.loc['two_classes', 'forest_share'] == pytest.approx(0.5)
    assert evidence.loc['part_nodata', 'wet_or_pasture_share'] == pytest.approx(2 / 3)
    assert np.isnan(evidence.loc['nodata', 'forest_share'])


def test_overlapping_polygons_each_get_their_full_measure(raster):
    together = _measure(raster)
    assert together.loc['left', 'forest_deciduous_share'] == pytest.approx(25 / 30)
    assert together.loc['right', 'forest_deciduous_share'] == pytest.approx(5 / 30)
    alone = _measure(raster, spine=_spine(['left']))
    pd.testing.assert_series_equal(alone.loc['left'], together.loc['left'])


def test_compute_class_shares_keeps_every_row(raster):
    polygons = _spine(['one_cell', 'nodata'])
    shares = compute_class_shares(polygons, raster, [41, 81, 90])
    assert list(shares.index) == ['one_cell', 'nodata']
    assert shares.loc['one_cell'].tolist() == pytest.approx([1.0, 0.0, 0.0])
    assert shares.loc['nodata'].isna().all()


def test_class_and_sum_columns_must_be_distinct(raster):
    with pytest.raises(ValueError, match='named twice'):
        lookup_step('measure_class_shares')(
            _state(_spine()),
            classes={41: 'x'},
            sums={'x': [41]},
            raster_path=str(raster),
        )
    with pytest.raises(ValueError, match='integers'):
        lookup_step('measure_class_shares')(
            _state(_spine()), classes={'41': 'x'}, raster_path=str(raster)
        )


def test_a_series_step_takes_its_declared_columns():
    (layer,) = series_layers(
        {
            'pipeline': [
                {
                    'step': 'measure_class_shares',
                    'years': [2001, 2002],
                    'raster_path': 'x_{year}.tif',
                    'classes': CLASSES,
                    'sums': SUMS,
                }
            ]
        }
    )
    assert set(layer.columns) == {*CLASSES.values(), *SUMS}


def test_a_series_step_without_columns_refuses():
    with pytest.raises(SeriesRecipeError, match='needs a column'):
        series_layers(
            {
                'pipeline': [
                    {
                        'step': 'measure_class_shares',
                        'years': [2001, 2002],
                        'raster_path': 'x.tif',
                        'classes': {41: 'x_{year}'},
                    }
                ]
            }
        )


# Series mode against the whole-spine (wide) mode.

YEARS = (2001, 2002)


@pytest.fixture
def yearly(tmp_path):
    # 2002 turns the top right from pasture to class 42 forest.
    _write(tmp_path / 'lc_2001.tif', _grid(81))
    _write(tmp_path / 'lc_2002.tif', _grid(42))
    return tmp_path


def _series_step(raster_dir):
    return {
        'step': 'measure_class_shares',
        'years': [YEARS[0], YEARS[-1]],
        'raster_path': str(raster_dir / 'lc_{year}.tif'),
        'classes': CLASSES,
        'sums': SUMS,
    }


def _enricher(recipe):
    enricher = Enricher.__new__(Enricher)
    enricher.recipe = recipe
    enricher.entity_recipe = {}
    enricher.verbose = False
    enricher._timer = None
    return enricher


@pytest.fixture
def unit(monkeypatch, tmp_path):
    out = tmp_path / 'out.parquet'
    monkeypatch.setattr(enricher_mod, 'get_output_path', lambda *a, **k: out)
    monkeypatch.setattr(series_mod, 'get_output_path', lambda *a, **k: out)
    return out


def test_series_values_equal_the_whole_spine_values(yearly, unit, monkeypatch):
    # Only 'left' and 'two_classes' are sold (in 2002 and 2003), so the
    # series measures them alone; the wide run measures every parcel.
    sale_year = [
        2003.0 if n == 'two_classes' else 2002.0 if n == 'left' else np.nan
        for n in BOXES
    ]
    spine = _spine(sale_year=sale_year)
    monkeypatch.setattr(enricher_mod, 'get_entities', lambda *a, **k: spine)
    measured = []
    real = zonal_module.compute_class_shares

    def recording(polygons, *args):
        measured.append(sorted(polygons.index))
        return real(polygons, *args)

    monkeypatch.setattr(zonal_module, 'compute_class_shares', recording)
    recipe = {
        'series': True,
        'requests': [{'from': 'spine', 'date': 'sale_year'}],
        'pipeline': [_series_step(yearly)],
    }
    _enricher(recipe)._enrich_one(UNIT)
    long = read_parquet(unit)
    assert set(long.index) == {('left', 2001), ('two_classes', 2002)}
    assert measured == [['left'], ['two_classes']]

    for (parcel, period), row in long.iterrows():
        wide = _measure(yearly / f'lc_{period}.tif', spine=spine)
        pd.testing.assert_series_equal(
            row.sort_index(),
            wide.loc[parcel, row.index].sort_index(),
            check_names=False,
        )
    # 2002's class 42 counts in the forest sum.
    assert long.loc[('two_classes', 2002), 'forest_share'] == pytest.approx(1.0)


def test_a_year_alone_names_a_yearly_raster_partition(monkeypatch):
    calls = {}
    monkeypatch.setattr(
        zonal_module,
        'get_recipe_by_id',
        lambda rid: {'download_by': {'partition': 'year'}},
    )
    monkeypatch.setattr(zonal_module, 'get_save_admin_level', lambda r: 3)

    def fake_get_dataset(recipe, admin_id, partition_id=None):
        calls['partition_id'] = partition_id
        return f'{admin_id}_{partition_id}.tif'

    monkeypatch.setattr(zonal_module, 'get_dataset', fake_get_dataset)
    state = _state(_spine())
    resolve_raster_reference(state, raster_recipe_id='r', year=2024)
    assert calls['partition_id'] == '2024'


def test_a_yearly_raster_ingest_saves_one_file_per_year(monkeypatch):
    saved = []
    monkeypatch.setattr(raster_ingester, 'get_admin', lambda *a, **k: None)
    monkeypatch.setattr(
        raster_ingester,
        'get_output_path',
        lambda recipe, admin_id, partition_id=None: _Path(
            f'{admin_id}_{partition_id}.tif'
        ),
    )
    monkeypatch.setattr(
        raster_ingester,
        'fetch_raster_from_vrt',
        lambda admin, path, url, nodata=None: saved.append(str(path)),
    )
    monkeypatch.setattr(raster_ingester, 'derive_recipe_layers', lambda *a, **k: {})
    for year in ('2001', '2002'):
        ingester = SimpleNamespace(
            recipe={
                'dataset': SimpleNamespace(nodata=None),
                'download_by': {'partition': 'year'},
            },
            download_partition={
                'partition_id_to_download': year,
                'download_url': 'u',
                'data_path': None,
            },
            admin_ids_to_process=['US-FL-ABC'],
            verbose=False,
        )
        raster_ingester.fetch_rasters_by_admin(ingester)
    assert saved == ['US-FL-ABC_2001.tif', 'US-FL-ABC_2002.tif']


class _Path(str):
    """A path stand-in whose parent can be created and is not."""

    @property
    def parent(self):
        return SimpleNamespace(mkdir=lambda **k: None)
