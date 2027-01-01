"""
Download scraper for NRCS SSURGO, one soil survey area per call.

Web Soil Survey keeps one current archive per soil survey area in its
download cache, named for the area and the day its survey was last
saved:

    wss_SSA_<AREA>_[<YYYY-MM-DD>].zip

The cache serves no listing, answers an outdated or wrong date with
HTTP 400, and the date changes with every refresh of a survey (most
areas once a year). The date is therefore asked of Soil Data Access,
NRCS's query service, when a download is needed: table `sacatalog`,
column `saverest`, one row per area. Nothing is copied by hand.

An archive already in the download folder is used whatever date its
name carries, in either of the two name forms the cache has used (with
or without a template database, `wss_SSA_<AREA>_soildb_US_2003_[...]`),
so archives fetched in an earlier year can be placed there and are not
fetched again. Where several are present the latest date wins.

The archive holds the map unit polygons as a shapefile
(`<AREA>/spatial/soilmu_a_<area>.shp`, key `MUKEY`) and the map unit
table as pipe-delimited text without a header
(`<AREA>/tabular/mapunit.txt`), whose column order the archive states
itself in `<AREA>/tabular/mstabcol.txt`. A recipe's reader takes one
file, so this scraper joins the two and writes the polygons with the
map unit's attributes as one GeoParquet file, in the source's own
column names. The archive is kept beside it.
"""

from __future__ import annotations

import json
import re
import tempfile
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests

from openplaces.io import download, request_headers

SDA_URL = 'https://sdmdataaccess.sc.egov.usda.gov/Tabular/post.rest'
CACHE_URL = 'https://websoilsurvey.sc.egov.usda.gov/DSD/Download/Cache/SSA/'
DEFAULT_TIMEOUT = 120.0

# A soil survey area symbol: two letters (state or territory) and three
# digits. Checked before the symbol enters a query or a URL.
_AREA_PATTERN = re.compile(r'^[A-Z]{2}[0-9]{3}$')
_DATE_IN_NAME = re.compile(r'\[(\d{4}-\d{2}-\d{2})\]')

# Columns of mapunit.txt kept beside the polygons, in the names of the
# archive's own column list (mstabcol.txt, colphyname).
MAPUNIT_COLUMNS = ('muname', 'mukind', 'farmlndcl')


def _log(message: str) -> None:
    print(f'  {message}')


def get_survey_saved_date(area: str, timeout: float = DEFAULT_TIMEOUT) -> str | None:
    """The day an area's survey was last saved, from Soil Data Access.

    Parameters
    ----------
    area : str
        Soil survey area symbol.
    timeout : float
        Seconds to wait for the service.

    Returns
    -------
    str or None
        `YYYY-MM-DD`, the date the download cache names the area's
        archive by; None where `sacatalog` has no row for the area (an
        area without a published survey).

    Raises
    ------
    RuntimeError
        When the service does not answer with a table. Soil Data
        Access is taken down nightly, around midnight to 2 AM Mountain
        time.
    """
    if not _AREA_PATTERN.match(area):
        raise ValueError(f'Not a soil survey area symbol: {area!r}')
    query = (
        'SELECT areasymbol, CONVERT(varchar(10), saverest, 120) AS saved '
        f"FROM sacatalog WHERE areasymbol = '{area}'"
    )
    try:
        response = requests.post(
            SDA_URL,
            data=json.dumps({'query': query, 'format': 'JSON+COLUMNNAME'}),
            headers=request_headers({'Content-Type': 'application/json'}),
            timeout=timeout,
        )
        response.raise_for_status()
        rows = response.json().get('Table') or []
    except (requests.RequestException, ValueError) as err:
        raise RuntimeError(
            f'Soil Data Access did not return the survey date of {area} '
            f'({err}). The service is down nightly (about midnight to 2 AM '
            'Mountain time); run again later, or place the archive '
            f'wss_SSA_{area}_[<date>].zip in the download folder.'
        ) from err
    # First row is the header (JSON+COLUMNNAME).
    for row in rows[1:]:
        if row and row[0] == area and row[1]:
            return str(row[1])
    return None


def find_archive(folder: Path, area: str) -> Path | None:
    """The area's archive already in *folder*, or None.

    Parameters
    ----------
    folder : pathlib.Path
        The recipe's download folder.
    area : str
        Soil survey area symbol.

    Returns
    -------
    pathlib.Path or None
        The file named `wss_SSA_<AREA>_*.zip` with the latest date in
        its name (a name without a date sorts first).
    """
    found = sorted(
        folder.glob(f'wss_SSA_{area}_*.zip'),
        key=lambda p: (archive_date(p) or '', p.name),
    )
    return found[-1] if found else None


def archive_date(path: Path) -> str | None:
    """The `YYYY-MM-DD` in an archive's name, or None."""
    match = _DATE_IN_NAME.search(Path(path).name)
    return match.group(1) if match else None


def _member(names: list[str], suffix: str) -> str:
    """The archive member ending in *suffix*, compared without case."""
    hits = [n for n in names if n.lower().endswith(suffix.lower())]
    if len(hits) != 1:
        raise ValueError(
            f'Expected one archive member ending in {suffix!r}, found {len(hits)}.'
        )
    return hits[0]


def read_map_units(tabular_dir: Path) -> pd.DataFrame:
    """Read mapunit.txt with the column names the archive states.

    Parameters
    ----------
    tabular_dir : pathlib.Path
        Folder holding `mapunit.txt` and `mstabcol.txt`.

    Returns
    -------
    pandas.DataFrame
        One row per map unit, indexed by `mukey` (text), with the
        columns of `MAPUNIT_COLUMNS`.

    Raises
    ------
    ValueError
        When `mstabcol.txt` does not list a needed column of
        `mapunit`, or a map unit key repeats.
    """
    layout = pd.read_csv(
        tabular_dir / 'mstabcol.txt',
        sep='|',
        header=None,
        dtype=str,
        usecols=[0, 1, 2],
        names=['table', 'sequence', 'column'],
        keep_default_na=False,
    )
    layout = layout[layout['table'].str.lower() == 'mapunit']
    position = {
        name.lower(): int(sequence) - 1
        for name, sequence in zip(layout['column'], layout['sequence'], strict=True)
    }
    wanted = ('mukey', *MAPUNIT_COLUMNS)
    missing = [name for name in wanted if name not in position]
    if missing:
        raise ValueError(
            f'mstabcol.txt lists no column {missing} for table mapunit ({tabular_dir}).'
        )
    units = pd.read_csv(
        tabular_dir / 'mapunit.txt',
        sep='|',
        header=None,
        dtype=str,
        usecols=[position[name] for name in wanted],
        keep_default_na=False,
        na_values=[''],
    )
    units = units.rename(columns={position[name]: name for name in wanted})
    if units['mukey'].duplicated().any():
        raise ValueError(f'mapunit.txt repeats a map unit key ({tabular_dir}).')
    return units.set_index('mukey')[list(MAPUNIT_COLUMNS)]


def read_archive(archive: Path, area: str) -> gpd.GeoDataFrame:
    """Map unit polygons of one archive, with their map unit's columns.

    Parameters
    ----------
    archive : pathlib.Path
        A `wss_SSA_<AREA>_*.zip` file.
    area : str
        Soil survey area symbol.

    Returns
    -------
    geopandas.GeoDataFrame
        The polygon shapefile's rows and columns (`AREASYMBOL`,
        `SPATIALVER`, `MUSYM`, `MUKEY`) with `MAPUNIT_COLUMNS` joined
        on the map unit key and `saverest`, the date in the archive's
        name. A polygon whose key the table lacks keeps missing values.
    """
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        stem = f'spatial/soilmu_a_{area.lower()}'
        shapefile = _member(names, f'{stem}.shp')
        parts = [n for n in names if n.lower().rsplit('.', 1)[0].endswith(stem)]
        tables = [
            _member(names, 'tabular/mapunit.txt'),
            _member(names, 'tabular/mstabcol.txt'),
        ]
        # Extracted beside the archive, not into the system temporary
        # folder, which may sit on a small or different drive.
        with tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
            zf.extractall(tmp, members=parts + tables)
            polygons = gpd.read_file(Path(tmp, shapefile))
            units = read_map_units(Path(tmp, tables[0]).parent)
    polygons['MUKEY'] = polygons['MUKEY'].astype(str)
    polygons = polygons.join(units, on='MUKEY')
    polygons['saverest'] = pd.to_datetime(archive_date(archive))
    return polygons


def fetch(
    partition_id,
    target_path,
    portal_url=None,
    *,
    admin_id_to_download=None,
    label=None,
    redownload=False,
    verbose=False,
    timeout=DEFAULT_TIMEOUT,
) -> Path | None:
    """Write one soil survey area's map unit polygons to *target_path*.

    Parameters
    ----------
    partition_id : str
        Soil survey area symbol (the recipe's download partition).
    target_path : str or pathlib.Path
        GeoParquet file the recipe reads; the archive is looked for,
        and saved, in the same folder.
    portal_url : str, optional
        Unused; the endpoints are fixed.
    admin_id_to_download : str, optional
        Unused; the partition names the file.
    label : str, optional
        Prefix for progress messages.
    redownload : bool
        Fetch the current archive even where one is in the folder. An
        archive of the same date is replaced; one of another date is
        kept beside it.
    verbose : bool
        Print progress messages.
    timeout : float
        Seconds to wait for Soil Data Access.

    Returns
    -------
    pathlib.Path or None
        *target_path*, or None where Soil Data Access lists no survey
        for the area and no archive is in the folder (not published).
    """
    area = str(partition_id)
    if not _AREA_PATTERN.match(area):
        raise ValueError(f'Not a soil survey area symbol: {area!r}')
    target_path = Path(target_path)
    folder = target_path.parent
    folder.mkdir(parents=True, exist_ok=True)
    prefix = label or 'nrcs_ssurgo_scraper'

    archive = None if redownload else find_archive(folder, area)
    if archive is None:
        saved = get_survey_saved_date(area, timeout=timeout)
        if saved is None:
            if verbose:
                _log(f'{prefix}: Soil Data Access lists no survey for {area}.')
            return None
        name = f'wss_SSA_{area}_[{saved}].zip'
        if verbose:
            _log(f'{prefix}: fetching {name}')
        archive = download(CACHE_URL + name, folder / name)
    elif verbose:
        _log(f'{prefix}: using {archive.name}')

    polygons = read_archive(archive, area)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        staged = Path(tmp, target_path.name)
        polygons.to_parquet(staged)
        staged.replace(target_path)
    return target_path
