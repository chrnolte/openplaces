"""The SSURGO scraper on a fabricated archive, without the network.

The archive is built here in the layout Web Soil Survey uses: a polygon
shapefile keyed by MUKEY and a pipe-delimited map unit table whose
column order the archive's own column list states. Area symbol, keys
and names are made up.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
import shapely

import openplaces.io.scrapers.nrcs_ssurgo_scraper as scraper

AREA = 'ZZ901'
PRIME = 'All areas are prime farmland'

# table|sequence|column, then columns the scraper does not read. The
# order differs from any real archive on purpose: positions come from
# this list, never from the code.
MSTABCOL = '\n'.join(
    [
        'mapunit|1|musym|Mapunit Symbol|x',
        'mapunit|2|farmlndcl|Farm Class|x',
        'mapunit|3|muname|Mapunit Name|x',
        'mapunit|4|mukind|Kind|x',
        'mapunit|5|mukey|Mapunit Key|x',
        'component|1|mukey|Mapunit Key|x',
        'component|2|farmlndcl|Not the map unit column|x',
    ]
)
MAPUNIT = '\n'.join(
    [
        f'AaB|{PRIME}|"Fabricated loam, 0 to 3 percent"|Consociation|9001',
        'W||Water|Miscellaneous area|9002',
    ]
)


def _write_archive(path: Path, mstabcol: str = MSTABCOL, mapunit: str = MAPUNIT):
    polygons = gpd.GeoDataFrame(
        {
            'AREASYMBOL': [AREA] * 3,
            'SPATIALVER': [7] * 3,
            'MUSYM': ['AaB', 'W', 'Zz'],
            'MUKEY': ['9001', '9002', '9003'],
        },
        geometry=[shapely.box(i, 0, i + 1, 1) for i in range(3)],
        crs='EPSG:4326',
    )
    work = path.parent / f'_build_{path.stem}'
    work.mkdir()
    polygons.to_file(work / f'soilmu_a_{AREA.lower()}.shp')
    with zipfile.ZipFile(path, 'w') as zf:
        for part in work.iterdir():
            zf.write(part, f'{AREA}/spatial/{part.name}')
            part.unlink()
        zf.writestr(f'{AREA}/tabular/mapunit.txt', mapunit)
        zf.writestr(f'{AREA}/tabular/mstabcol.txt', mstabcol)
        zf.writestr(f'{AREA}/tabular/comp.txt', 'not read')
    work.rmdir()
    return path


def _no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError('the scraper went to the network')

    monkeypatch.setattr(scraper, 'get_survey_saved_date', refuse)
    monkeypatch.setattr(scraper, 'download', refuse)
    monkeypatch.setattr(scraper.requests, 'post', refuse)


def test_archive_date_reads_both_name_forms():
    assert scraper.archive_date(Path('wss_SSA_ZZ901_[2026-09-01].zip')) == '2026-09-01'
    name = 'wss_SSA_ZZ901_soildb_US_2003_[2022-09-13].zip'
    assert scraper.archive_date(Path(name)) == '2022-09-13'
    assert scraper.archive_date(Path('wss_SSA_ZZ901_copy.zip')) is None


def test_find_archive_takes_the_latest_date_of_the_area(tmp_path):
    assert scraper.find_archive(tmp_path, AREA) is None
    for name in [
        'wss_SSA_ZZ901_soildb_US_2003_[2022-09-13].zip',
        'wss_SSA_ZZ901_[2021-06-01].zip',
        'wss_SSA_ZZ901_undated.zip',
        'wss_SSA_ZZ902_[2026-01-01].zip',
        'wss_SSA_ZZ901_[2026-01-01].txt',
    ]:
        (tmp_path / name).write_bytes(b'')
    found = scraper.find_archive(tmp_path, AREA)
    assert found.name == 'wss_SSA_ZZ901_soildb_US_2003_[2022-09-13].zip'


def test_read_archive_joins_the_map_unit_table_by_stated_position(tmp_path):
    archive = _write_archive(tmp_path / f'wss_SSA_{AREA}_[2026-09-01].zip')
    polygons = scraper.read_archive(archive, AREA)

    assert list(polygons['MUKEY']) == ['9001', '9002', '9003']
    assert polygons['farmlndcl'].iloc[0] == PRIME
    assert polygons['muname'].iloc[0] == 'Fabricated loam, 0 to 3 percent'
    assert polygons['mukind'].iloc[1] == 'Miscellaneous area'
    # An empty class is missing, and so is a key the table lacks.
    assert polygons['farmlndcl'].iloc[1:].isna().all()
    assert (polygons['saverest'] == pd.Timestamp('2026-09-01')).all()
    assert polygons.crs.to_epsg() == 4326
    # Nothing extracted is left beside the archive.
    assert [p.name for p in tmp_path.iterdir()] == [archive.name]


def test_read_map_units_refuses_a_table_without_the_class_column(tmp_path):
    (tmp_path / 'mstabcol.txt').write_text(
        MSTABCOL.replace('mapunit|2|farmlndcl', 'mapunit|2|other')
    )
    (tmp_path / 'mapunit.txt').write_text(MAPUNIT)
    with pytest.raises(ValueError, match='farmlndcl'):
        scraper.read_map_units(tmp_path)


def test_read_map_units_refuses_a_repeated_key(tmp_path):
    (tmp_path / 'mstabcol.txt').write_text(MSTABCOL)
    (tmp_path / 'mapunit.txt').write_text(MAPUNIT.replace('|9002', '|9001'))
    with pytest.raises(ValueError, match='repeats'):
        scraper.read_map_units(tmp_path)


def test_fetch_uses_an_archive_of_an_earlier_year_without_asking(tmp_path, monkeypatch):
    _no_network(monkeypatch)
    _write_archive(tmp_path / f'wss_SSA_{AREA}_soildb_US_2003_[2022-09-13].zip')
    target = tmp_path / f'soilmu_a_{AREA}.parquet'

    assert scraper.fetch(AREA, target) == target
    saved = gpd.read_parquet(target)
    assert len(saved) == 3
    assert (saved['saverest'] == pd.Timestamp('2022-09-13')).all()
    assert {'AREASYMBOL', 'MUKEY', 'farmlndcl', 'geometry'} <= set(saved.columns)


def test_fetch_names_the_download_by_the_date_soil_data_access_gives(
    tmp_path, monkeypatch
):
    asked = []

    def fake_download(url, path, **kwargs):
        asked.append(url)
        return _write_archive(Path(path))

    monkeypatch.setattr(
        scraper, 'get_survey_saved_date', lambda a, timeout: '2026-09-01'
    )
    monkeypatch.setattr(scraper, 'download', fake_download)
    target = tmp_path / 'new' / f'soilmu_a_{AREA}.parquet'

    assert scraper.fetch(AREA, target) == target
    assert asked == [scraper.CACHE_URL + f'wss_SSA_{AREA}_[2026-09-01].zip']
    assert (target.parent / f'wss_SSA_{AREA}_[2026-09-01].zip').exists()
    assert (gpd.read_parquet(target)['saverest'] == pd.Timestamp('2026-09-01')).all()


def test_fetch_with_redownload_asks_even_where_an_archive_is_present(
    tmp_path, monkeypatch
):
    _write_archive(tmp_path / f'wss_SSA_{AREA}_[2022-09-13].zip')
    asked = []

    def fake_download(url, path, **kwargs):
        asked.append(url)
        return _write_archive(Path(path))

    monkeypatch.setattr(
        scraper, 'get_survey_saved_date', lambda a, timeout: '2026-09-01'
    )
    monkeypatch.setattr(scraper, 'download', fake_download)
    target = tmp_path / f'soilmu_a_{AREA}.parquet'

    scraper.fetch(AREA, target, redownload=True)
    assert len(asked) == 1
    assert (gpd.read_parquet(target)['saverest'] == pd.Timestamp('2026-09-01')).all()
    # The earlier archive stays beside the new one.
    assert (tmp_path / f'wss_SSA_{AREA}_[2022-09-13].zip').exists()


def test_fetch_returns_none_for_an_area_without_a_published_survey(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(scraper, 'get_survey_saved_date', lambda a, timeout: None)
    monkeypatch.setattr(scraper, 'download', lambda *a, **k: pytest.fail('downloaded'))
    target = tmp_path / f'soilmu_a_{AREA}.parquet'
    assert scraper.fetch(AREA, target) is None
    assert not target.exists()


@pytest.mark.parametrize('area', ['zz901', 'ZZ90', "ZZ901' OR 1=1", '../ZZ901'])
def test_a_malformed_area_symbol_reaches_no_server(tmp_path, monkeypatch, area):
    _no_network(monkeypatch)
    with pytest.raises(ValueError, match='area symbol'):
        scraper.fetch(area, tmp_path / 'x.parquet')
    monkeypatch.undo()
    monkeypatch.setattr(
        scraper.requests, 'post', lambda *a, **k: pytest.fail('request sent')
    )
    with pytest.raises(ValueError, match='area symbol'):
        scraper.get_survey_saved_date(area)


class _Response:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_the_saved_date_is_read_from_the_catalog_row(monkeypatch):
    sent = {}

    def fake_post(url, data, headers, timeout):
        sent.update(url=url, data=data, headers=headers)
        return _Response({'Table': [['areasymbol', 'saved'], [AREA, '2026-09-01']]})

    monkeypatch.setattr(scraper.requests, 'post', fake_post)
    assert scraper.get_survey_saved_date(AREA) == '2026-09-01'
    assert sent['url'] == scraper.SDA_URL
    assert f"areasymbol = '{AREA}'" in sent['data']
    assert 'Mozilla' not in sent['headers'].get('User-Agent', '')


def test_no_catalog_row_means_no_published_survey(monkeypatch):
    monkeypatch.setattr(scraper.requests, 'post', lambda *a, **k: _Response({}))
    assert scraper.get_survey_saved_date(AREA) is None


def test_an_unanswered_query_names_the_nightly_downtime(monkeypatch):
    def fail(*args, **kwargs):
        raise scraper.requests.ConnectionError('fabricated outage')

    monkeypatch.setattr(scraper.requests, 'post', fail)
    with pytest.raises(RuntimeError, match='down nightly'):
        scraper.get_survey_saved_date(AREA)
