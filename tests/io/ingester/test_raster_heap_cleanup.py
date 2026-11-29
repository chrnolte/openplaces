"""A raster partition's heap extraction is deleted once its clips exist.

Fabricated paths only; no download and no raster is read.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import openplaces.io.ingester as ingester_mod
from openplaces.io.ingester import Ingester


def _ingester(tmp_path, data_path):
    ingester = Ingester.__new__(Ingester)
    ingester.recipe = {'dataset': SimpleNamespace(is_raster=True)}
    ingester.recipe_heap_dir = tmp_path / 'heap'
    ingester.verbose = False
    ingester.download_partition = {
        'partition_id_to_download': '2024',
        'data_path': data_path,
        'partition_heap_dir': False,
    }
    return ingester


@pytest.fixture
def recorded(monkeypatch):
    calls = {'fetched': 0, 'deleted': []}

    def fetch(ingester):
        calls['fetched'] += 1

    monkeypatch.setattr(ingester_mod, 'fetch_rasters_by_admin', fetch)
    monkeypatch.setattr(
        ingester_mod,
        'delete_extracted',
        lambda paths, heap, own_lease=None, verbose=False: calls['deleted'].extend(
            paths
        ),
    )
    return calls


def test_the_extracted_raster_is_deleted_after_the_partition(tmp_path, recorded):
    tif = tmp_path / 'heap' / 'year_2024.tif'
    ingester = _ingester(tmp_path, tif)
    ingester._process_download_partition(None, '2024', False, keep_unzipped=False)
    assert recorded['fetched'] == 1
    assert recorded['deleted'] == [tif]


def test_keep_unzipped_keeps_it(tmp_path, recorded):
    ingester = _ingester(tmp_path, tmp_path / 'heap' / 'year_2024.tif')
    ingester._process_download_partition(None, '2024', False, keep_unzipped=True)
    assert recorded['deleted'] == []


def test_a_raster_read_in_place_deletes_nothing(tmp_path, recorded):
    # A VRT or URL read directly has no extraction (no data_path).
    ingester = _ingester(tmp_path, None)
    ingester._process_download_partition(None, None, False, keep_unzipped=False)
    assert recorded['fetched'] == 1
    assert recorded['deleted'] == []
