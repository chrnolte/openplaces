"""Resolving a download URL and the downloaded and data paths,
downloading and unzipping, and running a download scraper.
"""

from __future__ import annotations

import glob
import os
import re
import ssl
import urllib
import urllib.parse
import warnings
from pathlib import Path

from openplaces.config import cfg
from openplaces.core.constants import (
    REGEX_FILENAME_IN_URL,
    REGEX_HAS_GLOB_WILDCARDS,
    ZIP_EXTENSIONS,
)
from openplaces.io import (
    delete_data,
    download,
    find_latest_file_or_gdb,
    request_headers,
    unzip,
)
from openplaces.io.archives import extracted_path_ready, is_internal
from openplaces.io.consent import terms_declines
from openplaces.io.ingester._helpers import (  # noqa: F401
    _SCRAPER_MODULE_CACHE,
    _match_extracted_file,
    _transform_partition_key,
    _warn_registry_type_mismatches,
)
from openplaces.io.ingester.partitions import PartitionNotPublished
from openplaces.io.usage_profile import require_usage_compatible
from openplaces.path import (
    external_dir,
    heap_dir,
    path_matches_pattern,
)
from openplaces.recipe import (
    get_recipe_id,
)

# Recipe key naming a source that legitimately ships no rows: true for
# every download, or a list of the admin ids whose download may be
# empty. See `_DownloadMixin._refuse_empty_download`.
EMPTY_DOWNLOAD_OK_KEY = 'empty_download_ok'

# Recipe key naming single partitions of single units that legitimately
# hold no rows, as {admin_id: [partition_id, ...]}: narrower than
# `empty_download_ok`, which accepts every partition of a unit, so a
# unit whose other partitions turn up empty still raises. For a panel
# whose source ships one release of one unit without rows (MassGIS:
# town 261's CY21_FY21 assessor table).
EMPTY_PARTITIONS_OK_KEY = 'empty_partitions_ok'

# Flat-table suffixes whose first line is a header, so a file holding
# one line holds no rows. A `.txt` or `.dat` may be fixed width, where
# one line is one record, so only a blank file counts as empty there.
_HEADER_TABLE_SUFFIXES = {'.csv', '.tab'}

# Bytes read to tell a header-only table from one with rows, and the
# largest GeoJSON parsed to count its features (an empty answer is a
# few dozen bytes; parsing a large file twice would double its read).
_HEADER_PROBE_BYTES = 1 << 16

# Vector formats whose feature count GDAL reads from a header or an
# index rather than by scanning every feature.
_INDEXED_VECTOR_SUFFIXES = {'.shp', '.gpkg', '.gdb', '.fgb'}


class EmptyDownloadError(ValueError):
    """A download made for an admin unit holds no rows.

    Raised instead of saving the unit's file without rows: an empty
    answer from a source (a service that returned zero features for a
    filter, an export cut short) is not an observation that the unit
    has none, and once cached it would be reused by every later run.
    """


def count_source_rows(path, layer=None) -> int | None:
    """Count the rows of a downloaded source file, where that is cheap.

    Parameters
    ----------
    path : pathlib.Path
        The file (or geodatabase folder) the ingest will read.
    layer : str, optional
        The layer of a multi-layer vector file the recipe reads.

    Returns
    -------
    int or None
        The number of rows, 0 for a file holding none, or None when the
        format gives no cheap count (an archive, a spreadsheet, an
        Access database, a GeoJSON file too large to be an empty
        answer) or the count cannot be read. None means "not known",
        never "empty".
    """
    path = Path(path)
    if path.is_file() and path.stat().st_size == 0:
        return 0
    suffix = path.suffix.lower()
    try:
        if (
            suffix in {'.geojson', '.json'}
            and path.is_file()
            and path.stat().st_size <= _HEADER_PROBE_BYTES
        ):
            # A service's empty answer is a 45-byte FeatureCollection,
            # which GDAL may refuse to open as a layer at all. Parsed
            # directly while small.
            import json

            content = json.loads(path.read_text(encoding='utf-8'))
            if isinstance(content, dict) and isinstance(content.get('features'), list):
                return len(content['features'])
            if isinstance(content, list):
                return len(content)
            return None
        if suffix == '.parquet':
            import pyarrow.parquet as pq

            return int(pq.ParquetFile(path).metadata.num_rows)
        if suffix in _INDEXED_VECTOR_SUFFIXES:
            import pyogrio

            info = pyogrio.read_info(path, layer=layer, force_feature_count=True)
            features = int(info.get('features', -1))
            return features if features >= 0 else None
        if suffix in _HEADER_TABLE_SUFFIXES | {'.txt', '.dat'}:
            with path.open('rb') as handle:
                head = handle.read(_HEADER_PROBE_BYTES)
                more = bool(handle.read(1))
            lines = [line for line in head.splitlines() if line.strip()]
            if not lines:
                return None if more else 0
            if suffix in _HEADER_TABLE_SUFFIXES and len(lines) == 1 and not more:
                return 0
            return None
    except Exception:  # noqa: BLE001
        # A probe that cannot read the file says nothing about its
        # rows; the read that follows raises with the real reason.
        return None
    return None


def empty_download_allowed(recipe, units, partition_id=None) -> str | None:
    """Does the recipe declare that one of these units may be empty?

    Parameters
    ----------
    recipe : dict
        The loaded recipe (or a table recipe built from it).
    units : iterable
        Admin ids the empty file stands for: the download unit and,
        for a piece read per processing unit, that unit too. None
        entries are ignored.
    partition_id : str, optional
        The download partition the empty file belongs to, checked
        against `empty_partitions_ok`.

    Returns
    -------
    str or None
        The recipe key that declares it (`empty_download_ok` where it
        is true or lists one of *units*, `empty_partitions_ok` where it
        lists *partition_id* under one of *units*), or None.
    """
    units = [str(u) for u in units if u is not None]
    allowed = recipe.get(EMPTY_DOWNLOAD_OK_KEY)
    if allowed is True:
        return EMPTY_DOWNLOAD_OK_KEY
    if isinstance(allowed, str):
        allowed = [allowed]
    if isinstance(allowed, list | tuple | set):
        listed = {str(a) for a in allowed}
        if any(u in listed for u in units):
            return EMPTY_DOWNLOAD_OK_KEY
    by_unit = recipe.get(EMPTY_PARTITIONS_OK_KEY) or {}
    if partition_id is not None and isinstance(by_unit, dict):
        for unit in units:
            partitions = by_unit.get(unit) or []
            if isinstance(partitions, str):
                partitions = [partitions]
            if str(partition_id) in {str(p) for p in partitions}:
                return EMPTY_PARTITIONS_OK_KEY
    return None


def download_source_host(recipe, partition) -> str | None:
    """The host a partition's file was fetched from, for messages."""
    candidates = [partition.get('download_url')]
    options = recipe.get('scraper_options') or {}
    candidates += [options.get('bulk_url'), options.get('layer_url')]
    entity_or_dataset = recipe.get('entity') or recipe.get('dataset')
    source = entity_or_dataset.source if entity_or_dataset else None
    if source is not None:
        candidates.append(getattr(source, 'portal_url', None))
    for url in candidates:
        if url:
            host = urllib.parse.urlparse(str(url)).netloc
            if host:
                return host
    return None


def refuse_empty_source(
    recipe,
    recipe_id,
    partition,
    path,
    units,
    detail=None,
    keep_files=False,
):
    """Raise for a source read that holds no rows, unless declared.

    The one place both checks end: the download check before any read
    (`_DownloadMixin._refuse_empty_download`) and the check on the
    primary table's first unfiltered read
    (`_TableReadMixin._refuse_empty_read`).

    Parameters
    ----------
    recipe : dict
        The recipe (or table recipe) read; `empty_download_ok` and the
        source come from it.
    recipe_id : str
        For the message.
    partition : dict
        The download partition (`download_url`, `downloaded_path`,
        `data_path`, `partition_id_to_download`).
    path : pathlib.Path
        The file found empty.
    units : list
        Admin ids the file stands for, most specific first; the first
        one that is not None names the unit in the message.
    detail : str, optional
        What inside *path* was read ('layer ParcelsX', 'members
        matching *.csv'), for the message.
    keep_files : bool, optional
        Keep the files even when the source has a download mechanism.
        Set where the empty piece is one unit's share of a download
        other units read too (`process_by.file_pattern`,
        `layer_pattern`): deleting it would refetch everything to
        repair nothing.

    Raises
    ------
    EmptyDownloadError
        Naming the recipe, the unit, the source host, the file (and
        layer or members) and how to declare a legitimately empty
        source.
    """
    unit = next((u for u in units if u is not None), None)
    unit_text = str(unit) if unit is not None else '(whole source)'
    if partition.get('partition_id_to_download') is not None:
        unit_text += f', partition {partition["partition_id_to_download"]}'
    where = f'{path}' + (f', {detail}' if detail else '')
    declared_by = empty_download_allowed(
        recipe, units, partition.get('partition_id_to_download')
    )
    if declared_by:
        # The partition's table is then saved without rows and with
        # its reason (`source_has_none`, naming the key), and a
        # partition roll-up keeps that reason in its footer
        # (`aggregate.read_empty_partitions`).
        partition.setdefault('empty_declared_by', {})[str(unit)] = declared_by
        print(
            f'{recipe_id} [{unit_text}]: download holds no rows '
            f'({Path(path).name}{", " + detail if detail else ""}); accepted '
            f'({declared_by}).',
            flush=True,
        )
        return

    entity_or_dataset = recipe.get('entity') or recipe.get('dataset')
    source = entity_or_dataset.source if entity_or_dataset else None
    fetched = source is not None and bool(
        source.download_url
        or source.download_url_source
        or getattr(source, 'download_url_scraper', None)
    )
    downloaded_path = partition.get('downloaded_path')
    deleted = []
    if fetched and not keep_files:
        for target in dict.fromkeys(p for p in (path, downloaded_path) if p):
            target = Path(target)
            if target.exists():
                delete_data(target, delete_empty_parent_dirs=False)
                deleted.append(target.name)
    host = download_source_host(recipe, partition) or 'unknown host'
    if deleted:
        action = f'Deleted {", ".join(deleted)} so the next run fetches it again.'
    elif fetched:
        action = 'The file is part of a download other units read and is kept.'
    else:
        action = 'The file was placed by hand and is kept.'
    raise EmptyDownloadError(
        f'{recipe_id} [{unit_text}]: the download from {host} holds no '
        f'rows ({where}). An empty download is not evidence that the '
        f'unit has none. {action} If this source legitimately ships no '
        f'rows for the unit, declare {EMPTY_DOWNLOAD_OK_KEY}: true (or a '
        f'list of admin ids) in the recipe, or {EMPTY_PARTITIONS_OK_KEY} '
        '({admin_id: [partition ids]}) for single partitions of a unit.'
    )


class _DownloadMixin:
    """Methods of :class:`~openplaces.io.ingester.Ingester` (download).

    State lives on the Ingester instance.
    """

    def _pinned_download_url(self):
        """The URL ``download_by.pinned_download_urls`` names for this unit.

        A source that publishes one current file per unit (FEMA USA
        Structures: one zip per state) can replace a unit's file with
        a release that is worse for this project, while the older
        file stays on the server. The map pins such a unit to that
        file, keyed by the download unit's admin id, so the recipe
        keeps scraping the current file for every other unit.

        Returns
        -------
        str or None
            The pinned URL, or None when the unit has no pin.
        """
        pins = (self.recipe.get('download_by') or {}).get('pinned_download_urls')
        unit = (getattr(self, 'download_partition', None) or {}).get(
            'admin_id_to_download'
        )
        if not pins or unit is None:
            return None
        return pins.get(str(unit))

    def _resolve_download_url(
        self,
    ):
        """Resolve the download URL of a recipe

        Identifies placeholders of partitions and substitutes them. A
        unit listed under ``download_by.pinned_download_urls`` takes
        its pinned URL instead, and no page is scraped for it.

        Example
        -------

        Download URL with placeholder:
            https://[...]/nsi_2022/nsi_2022_{admin2_id_admin1}.gpkg.zip
        Resolved download URL (for North Carolina)
            https://[...]/nsi_2022/nsi_2022_37.gpkg.zip

        """
        pinned = self._pinned_download_url()
        if pinned is not None:
            self.download_partition['download_url'] = pinned
            return

        if 'entity' in self.recipe:
            source = self.recipe['entity'].source
        elif 'dataset' in self.recipe:
            source = self.recipe['dataset'].source
        else:
            raise ValueError(
                'recipe needs an `entity` or `dataset` with a `source` for the '
                'download.'
            )

        if source.download_url is not None:
            download_url = source.download_url

            if 'download_by' in self.recipe:
                self._catch_missing_partition_ids_error()

                try:
                    download_url = self._resolve_placeholders(download_url)
                except PartitionNotPublished as err:
                    # A soft skip, as for a scraper's unpublished period:
                    # the unit gets an empty table, not a failed job.
                    warnings.warn(f'Not published: {err}. Skipping.', stacklevel=2)
                    self.download_partition['download_url'] = None
                    self.download_partition['unavailable'] = True
                    unit = self.download_partition.get('admin_id_to_download')
                    if unit is not None:
                        self.__dict__.setdefault('_unavailable_units', set()).add(
                            str(unit)
                        )
                    return
            else:
                # Catch error if the URL has placeholder
                placeholders_in_url = self._get_placeholders(download_url)
                if placeholders_in_url:
                    raise ValueError(
                        'Set `download_by` in ingestion recipe to resolve partition '
                        f'placeholders in download URL:\n{placeholders_in_url}'
                    )
        elif source.download_url_source is not None:
            if not self.recipe.get('download_by'):
                raise ValueError(
                    '`download_url_source` was provided, but '
                    '`download_by` is not defined.'
                )
            # Scrape website providing download URLs. A failed scrape is
            # not fatal yet: when the file is already on disk (found by
            # `compressed_file_name`, which may be a wildcard), the
            # ingest proceeds from it. The error is raised at download
            # time, only if a download is needed. Until 2026-10-01 a
            # changed page broke every ingest of the recipe, files on
            # disk included (FEMA USA Structures).
            download_url_source_regex = self._resolve_placeholders(
                source.download_url_source_regex
            )
            try:
                req = urllib.request.Request(
                    source.download_url_source, headers=request_headers()
                )
                ssl_context = (
                    None if source.verify_ssl else ssl._create_unverified_context()
                )
                with urllib.request.urlopen(req, context=ssl_context) as response:
                    html = response.read().decode('utf8')
                download_url_found = re.compile(download_url_source_regex).findall(html)
                if not download_url_found:
                    raise ValueError(
                        f'Could not extract {download_url_source_regex} from '
                        f'{source.download_url_source} (page length {len(html)})'
                    )
            except (OSError, ValueError) as err:
                self.download_partition['download_url'] = None
                self.download_partition['download_url_error'] = err
                return

            download_url = download_url_found[0]

            if download_url.startswith('/'):
                from urllib.parse import urlparse

                # Filepaths are relative: add URL structure from download_url_source
                parsed = urlparse(source.download_url_source)
                domain_url = f'{parsed.scheme}://{parsed.netloc}'

                download_url = domain_url + download_url

        else:
            download_url = None

        self.download_partition['download_url'] = download_url

    def _archive_varies_by_partition(self):
        """Whether each download partition has an archive of its own.

        True when the recipe's `compressed_file_name` holds the
        placeholder of its `download_by.partition` (`SDF_{year}.zip`
        partitioned by `year`). One archive with a member per partition
        is not such a case: its members are told apart by their names.
        """
        partition = (self.recipe.get('download_by') or {}).get('partition')
        name = self.recipe.get('compressed_file_name')
        if not partition or not isinstance(name, str):
            return False
        return partition in self._get_placeholders(name)

    def _resolve_downloaded_and_data_paths(self):
        """Get the paths for the data ingestion files of a recipe"""

        if (self.recipe.get('download_by') or {}).get('partition') == 'latlon_tile':
            entity_or_dataset = self.recipe.get('entity') or self.recipe.get('dataset')
            source_id = entity_or_dataset.source.source_id
            version = str(entity_or_dataset.version or 'latest')
            type_str = str(
                entity_or_dataset.entity_type
                if hasattr(entity_or_dataset, 'entity_type')
                else entity_or_dataset.theme
            )
            recipe_prefix = f'{type_str}-{source_id}-{version}'
            tile_id = self.download_partition.get('partition_id_to_download')
            self.recipe_heap_dir = heap_dir(
                self.recipe.get('admin_id'), entity_or_dataset
            )
            self.recipe_external_dir = external_dir(
                self.recipe.get('admin_id'), entity_or_dataset
            )
            cache_path = self.recipe_external_dir / f'{recipe_prefix}_{tile_id}.parquet'
            self.download_partition['downloaded_path'] = None
            self.download_partition['data_path'] = cache_path
            return

        # Set compressed file name, if given
        compressed_file_name = None
        if 'compressed_file_name' in self.recipe:
            compressed_file_name = self.recipe['compressed_file_name']
            if 'download_by' in self.recipe:
                compressed_file_name = self._resolve_placeholders(compressed_file_name)
        # A pinned unit reads the pinned file by its own name. The
        # recipe's name is often a wildcard that also matches the
        # newer file, and the newest match on disk would win.
        pinned = self._pinned_download_url()
        if pinned is not None and compressed_file_name is not None:
            re_match = re.search(REGEX_FILENAME_IN_URL, pinned)
            if re_match:
                compressed_file_name = urllib.parse.unquote(re_match.group(1))
        if self.verbose:
            print('Compressed file name:', compressed_file_name)

        # Set uncompressed file name, if given
        uncompressed_file_name = None
        if 'uncompressed_file_name' in self.recipe:
            uncompressed_file_name = self.recipe['uncompressed_file_name']
            if 'download_by' in self.recipe:
                uncompressed_file_name = self._resolve_placeholders(
                    uncompressed_file_name
                )
        if self.verbose:
            print('Uncompressed file name:', uncompressed_file_name)

        # Set external and heap directories
        if 'entity' not in self.recipe and 'dataset' not in self.recipe:
            raise NotImplementedError(
                'Either an `entity` or a `dataset` must be defined in the recipe.'
            )
        # Both directories are keyed on the same unit, so the "already
        # downloaded" and "already unzipped" checks agree about which
        # partition a file on disk belongs to.
        #
        # That unit is the partition's own download unit. A national recipe
        # whose source ships one file per state (`download_by:
        # {admin_level: 2}`) keeps each under that state's directory;
        # building the path from the recipe's `admin_id` sent every
        # partition to the country-level path, so only one state's file
        # could ever be found, and a recipe with a fixed
        # `uncompressed_file_name` resolved to one heap path shared by
        # every state, where a leftover extraction satisfied the next
        # state's skip check and it processed the previous state's data.
        #
        # A `download_by.partition_key_transformation` is the exception: it
        # deliberately maps several download units onto one download (NSI's
        # New England towns each resolve to their county's file). Keying on
        # the town hid the sibling's copy and re-fetched the same
        # multi-hundred-MB file once per town, about 1,500 fetches across
        # New England. Those recipes keep their files in the recipe's own
        # directory, where the resolved file name is what tells the
        # partitions apart.
        shares_download_across_units = bool(
            (self.recipe.get('download_by') or {}).get('partition_key_transformation')
        )
        partition_admin_id = (
            self.recipe.get('admin_id')
            if shares_download_across_units
            else (
                self.download_partition.get('admin_id_to_download')
                or self.recipe.get('admin_id')
            )
        )
        self.recipe_heap_dir = heap_dir(
            partition_admin_id,
            self.recipe.get('entity'),
            self.recipe.get('dataset'),
        )
        self.recipe_external_dir = external_dir(
            partition_admin_id,
            self.recipe.get('entity'),
            self.recipe.get('dataset'),
        )

        # The same holds for the partition: where every partition has
        # its own archive (`SDF_{year}.zip`) but the member read has one
        # name in all of them (`SALEDISC.txt`), a shared heap path let a
        # member left behind by an earlier partition, or by a run that
        # stopped before its cleanup, pass the "already unzipped" skip:
        # the partition then read another partition's file and never
        # opened its own archive (Indiana's 2021 sales read the 2026
        # file, 2026-11-21). Each such partition extracts into a folder
        # of its own, so the only file it can find is from its archive.
        partition_id = self.download_partition.get('partition_id_to_download')
        self.download_partition['partition_heap_dir'] = False
        if partition_id is not None and self._archive_varies_by_partition():
            self.recipe_heap_dir = self.recipe_heap_dir / str(partition_id)
            self.download_partition['partition_heap_dir'] = True

        # Identify path of file to import (to see whether it's already saved)
        if compressed_file_name is not None:
            if uncompressed_file_name is not None:
                # Assume that uncompressed file will be read
                data_path = self.recipe_heap_dir / uncompressed_file_name
            else:
                # Assume that compressed file will be read
                data_path = self.recipe_external_dir / compressed_file_name
        elif uncompressed_file_name is not None:
            data_path = self.recipe_external_dir / uncompressed_file_name
        else:
            data_path = None

        # Identify path of file that has been downloaded
        downloaded_path = None
        if data_path is None or not extracted_path_ready(
            data_path, self.recipe_heap_dir
        ):
            # Find the path of the downloaded file.
            if compressed_file_name is not None:
                downloaded_path = self.recipe_external_dir / compressed_file_name
            elif uncompressed_file_name is not None:
                downloaded_path = self.recipe_external_dir / uncompressed_file_name
            elif self.download_partition.get('download_url'):
                # Try to extract filename from URL. `download_url` is present
                # but None whenever the source declares no URL at all (a
                # manually placed file, or a browser-driven scraper), which
                # `re.search` cannot take.
                re_match = re.search(
                    REGEX_FILENAME_IN_URL, self.download_partition['download_url']
                )
                if re_match:
                    filename = re_match.group(1)
                    if self.verbose:
                        print(f'Name of downloaded file inferred from URL: {filename}')
                    downloaded_path = self.recipe_external_dir / filename

            # If the downloaded path contains wildcards, search for it
            if (
                downloaded_path is not None
                and not downloaded_path.exists()
                and re.search(REGEX_HAS_GLOB_WILDCARDS, str(downloaded_path))
            ):
                filepaths = glob.glob(str(downloaded_path))
                if len(filepaths) > 0:
                    downloaded_path = Path(max(filepaths, key=os.path.getmtime))
                    if len(filepaths) > 1:
                        print(
                            'Found more than one file. Selected most recent one:\n\n'
                            f'{downloaded_path}\n\n'
                            'Others:\n\n'
                            + '\n'.join([x for x in filepaths if x != downloaded_path])
                        )
                elif self.download_partition.get('download_url'):
                    # No existing file matches the wildcard pattern (nothing
                    # downloaded yet). Save under the concrete filename from
                    # the resolved download URL instead of the literal
                    # wildcard name, which some filesystems (e.g. NTFS)
                    # reject as invalid.
                    re_match = re.search(
                        REGEX_FILENAME_IN_URL,
                        self.download_partition['download_url'],
                    )
                    if re_match:
                        downloaded_path = self.recipe_external_dir / re_match.group(1)

        self.download_partition['downloaded_path'] = downloaded_path
        self.download_partition['data_path'] = data_path

    def _download_and_unzip_recipe_data(self, redownload=False):
        """Download and unzip dataset from the original source

        redownload : bool
            Set to True to skip checking for existing files (overwrite)
        """

        if (self.recipe.get('download_by') or {}).get('partition') == 'latlon_tile':
            from openplaces.io.ingester.cloud_geoparquet_ingester import (
                fetch_latlon_tile_to_cache,
            )

            download_by = self.recipe.get('download_by') or {}
            fetch_latlon_tile_to_cache(
                download_url=self.download_partition['download_url'],
                tile_id=self.download_partition['partition_id_to_download'],
                tile_size_deg=float(download_by.get('tile_size_deg', 1.0)),
                bbox_column=download_by.get('bbox_column', 'bbox'),
                cache_path=self.download_partition['data_path'],
                s3_anonymous=download_by.get('s3_anonymous', False),
                s3_region=download_by.get('s3_region'),
                redownload=redownload,
                verbose=self.verbose,
            )
            return

        # Skip if the data path exists and no redownload is requested.
        # A path in the heap that another job is still extracting
        # (io.archives.extracted_path_ready) does not count: this job
        # then extracts too, and keeps whichever copy is complete first.
        data_path = self.download_partition['data_path']
        data_ready = data_path is not None and extracted_path_ready(
            data_path, getattr(self, 'recipe_heap_dir', None)
        )
        if data_ready and not redownload:
            if self.verbose:
                print('Data file found. Download and unzipping skipped.')
            return
        if data_path is not None and data_path.exists() and not data_ready:
            print(
                f'{data_path} exists, but another job is still extracting next '
                'to it; not reading it until that extraction is complete.'
            )

        # Usage gate: a source whose terms condition access on who is
        # asking (non-commercial only, a restricted environment, a
        # jurisdictional interest) is checked against the declared usage
        # profile before any download mechanism runs. Placed here, once,
        # rather than per-mechanism, because every mechanism below passes
        # this point. A resolved decline reuses the unavailable-partition
        # soft skip, so a batch run moves on instead of dying; only the
        # unresolvable unattended case raises (inside the gate itself).
        entity_or_dataset = self.recipe.get('entity') or self.recipe.get('dataset')
        source = entity_or_dataset.source if entity_or_dataset else None
        if (
            source is not None
            and getattr(source, 'usage_requirement', None) is not None
            and not source.usage_requirement.is_empty()
        ):
            compatible = require_usage_compatible(
                source,
                recipe_id=get_recipe_id(self.recipe),
                admin_id=str(self.recipe['admin_id']),
                verbose=self.verbose,
            )
            if not compatible:
                self.download_partition['unavailable'] = True
                # Declined is not "not published": the after-run fill
                # stamps the unit's table `declined` (outputs.py).
                self._record_declined('the usage profile (usage_requirement)')
                return

        # Browser-driven acquisition: when the source names a download scraper,
        # drive a real browser to produce the per-partition file. This is the
        # dynamic-portal analog of download_url_source (which extracts a link
        # from static HTML); the scraper writes the final file directly, so no
        # HTTP download or unzip step follows.
        if source is not None and getattr(source, 'download_url_scraper', None):
            self._run_download_scraper(
                source.download_url_scraper, redownload=redownload
            )
            return

        _dl_suffix = self._mark_suffix(
            self.download_partition.get('admin_id_to_download'),
            self.download_partition.get('partition_id_to_download'),
        )

        # Download if neither downloaded file nor data file exist
        if redownload or (
            (
                self.download_partition['downloaded_path'] is None
                or not self.download_partition['downloaded_path'].exists()
            )
            and not data_ready
        ):
            # A partitioned recipe (e.g. one zip per year) with no download
            # mechanism at all -- typically request-only historical data,
            # manually placed on disk -- treats a missing partition as
            # "not yet available" rather than an error: skip it and move on,
            # reusing the same unavailable-partition short-circuit that
            # download scrapers use for an unpublished period.
            entity_or_dataset = self.recipe.get('entity') or self.recipe.get('dataset')
            source = entity_or_dataset.source if entity_or_dataset else None
            if (
                (self.recipe.get('download_by') or {}).get('partition')
                and source is not None
                and not source.download_url
                and not source.download_url_source
                and not getattr(source, 'download_url_scraper', None)
            ):
                warnings.warn(
                    f'\n\nNo download URL and no local file found for partition '
                    f"'{self.download_partition.get('partition_id_to_download')}'. "
                    'Skipping (assumed not yet available).\n',
                    stacklevel=2,
                )
                self.download_partition['unavailable'] = True
                unit = self.download_partition.get('admin_id_to_download')
                if unit is not None:
                    self.__dict__.setdefault('_unavailable_units', set()).add(str(unit))
                return

            if self.download_partition.get('download_url_error') is not None:
                raise self.download_partition['download_url_error']
            self._catch_missing_download_url_error()

            if self.verbose:
                print('Downloading...')

            entity_or_dataset = self.recipe.get('entity') or self.recipe.get('dataset')
            verify_ssl = (
                entity_or_dataset.source.verify_ssl if entity_or_dataset else True
            )
            _download_target = (
                self.download_partition['downloaded_path']
                if self.download_partition['downloaded_path'] is not None
                else self.recipe_external_dir
            )
            downloaded_path = download(
                self.download_partition['download_url'],
                _download_target,
                verify_ssl=verify_ssl,
                headers=self.recipe.get('download_headers'),
            )
            self.timer.mark(f'Download{_dl_suffix}')

            if self.download_partition['downloaded_path'] is None:
                self.download_partition['downloaded_path'] = downloaded_path
            elif self.download_partition['downloaded_path'] != downloaded_path:
                if not path_matches_pattern(
                    downloaded_path, self.download_partition['downloaded_path']
                ):
                    raise ValueError(
                        'Downloaded path from recipe does not match downloaded file\n'
                        + f'Expected:\n{self.download_partition["downloaded_path"]}\n'
                        + f'Got:\n{downloaded_path}\n'
                    )
                self.download_partition['downloaded_path'] = downloaded_path
        elif self.verbose:
            print('Downloaded data found. Skipping download.')

        # Unzip if the downloaded file is a container that wraps the actual
        # data file (downloaded_path != data_path and extension is an archive
        # format). When downloaded_path IS data_path the source is a flat file
        # (e.g. a GeoTIFF or GeoParquet) fetched directly, so no extraction
        # is needed. Check both the final suffix and recognized compound
        # suffixes so names such as data.gpkg.bz2 and data.shp.zip work.
        _dl_path = self.download_partition['downloaded_path']
        _dl_suffixes = (
            [suffix.lower() for suffix in Path(_dl_path).suffixes]
            if _dl_path is not None
            else []
        )
        _archive_suffixes = set(_dl_suffixes)
        if len(_dl_suffixes) >= 2:
            _archive_suffixes.add(''.join(_dl_suffixes[-2:]))
        _is_archive = (
            _dl_path is not None
            and _dl_path != self.download_partition['data_path']
            and bool(_archive_suffixes & ZIP_EXTENSIONS)
        )
        # Extraction is driven purely by whether the download IS an archive.
        # `redownload` must not force it: unzip() itself reuses a
        # complete extraction of the same archive (its marker) and
        # re-extracts otherwise, and forcing it on a flat file (a
        # .geojson or .csv fetched directly) fed unzip a non-archive
        # and raised BadZipFile.
        if _is_archive:
            if self.verbose:
                print('Unzipping...')

            # `extract_members` names the members this recipe reads,
            # so a roll whose archive also holds multi-GB tables no
            # recipe reads does not unpack them into the heap, where
            # the cleanup below (which deletes only `data_path`)
            # would leave them behind.
            # Partition placeholders resolve here too, so a yearly
            # archive can extract only that year's members.
            members = self.recipe.get('extract_members')
            if members and 'download_by' in self.recipe:
                members = [
                    self._resolve_placeholders(m)
                    for m in ([members] if isinstance(members, str) else members)
                ]
            unzip(
                self.download_partition['downloaded_path'],
                self.recipe_heap_dir,
                members=members,
                verbose=self.verbose,
            )
            self.timer.mark(f'Unzip{_dl_suffix}')

        # `read_members`: the partition's data is every extracted file
        # matching a pattern, read together by the table reader. Vermont
        # ships a year of transfer returns as one archive of overlapping
        # monthly and weekly extracts, so no single member is the year.
        # The first match stands in as `data_path` for the checks below.
        if self.recipe.get('read_members'):
            members_glob = self.recipe['read_members']
            if 'download_by' in self.recipe:
                members_glob = self._resolve_placeholders(members_glob)
            self.download_partition['read_members_glob'] = members_glob
            heap = self.recipe_heap_dir
            matched = (
                sorted(
                    p
                    for p in heap.glob(members_glob)
                    if p.is_file() and not is_internal(p, heap)
                )
                if heap.exists()
                else []
            )
            if not matched:
                raise FileNotFoundError(
                    f'No extracted file matches read_members {members_glob!r} '
                    f'in {self.recipe_heap_dir}.'
                )
            self.download_partition['data_path'] = matched[0]
            if self.verbose:
                print(f'Reading {len(matched)} members matching {members_glob}')

        # `join_members`: the partition's table is several extracted files
        # joined side by side on a key column. The Census Bureau's P.L.
        # 94-171 files put each record's geography in one file and its
        # counts in another, related only by a logical record number.
        # The first member stands in as `data_path` for the checks below.
        if self.recipe.get('join_members'):
            spec = self.recipe['join_members']
            members = []
            for member in spec['members']:
                name = member['file']
                if 'download_by' in self.recipe:
                    name = self._resolve_placeholders(name)
                path = self.recipe_heap_dir / name
                if not path.exists() and self.recipe_heap_dir.exists():
                    path = _match_extracted_file(self.recipe_heap_dir, path) or path
                if not path.exists():
                    raise FileNotFoundError(
                        f'join_members file {name!r} not found in '
                        f'{self.recipe_heap_dir}.'
                    )
                members.append((path, member['fields']))
            self.download_partition['join_members'] = {
                'key': spec['key'],
                'members': members,
            }
            self.download_partition['data_path'] = members[0][0]

        # If the expected flat path wasn't created by extraction, search
        # recursively (tar archives often add nested subdirectories).
        if (
            self.download_partition['data_path'] is not None
            and not re.search(
                REGEX_HAS_GLOB_WILDCARDS,
                str(self.download_partition['data_path']),
            )
            and not self.download_partition['data_path'].exists()
            and self.recipe_heap_dir.exists()
        ):
            _found = _match_extracted_file(
                self.recipe_heap_dir, self.download_partition['data_path']
            )
            if _found is not None:
                self.download_partition['data_path'] = _found
                if self.verbose:
                    _rel = _found.relative_to(self.recipe_heap_dir)
                    print(f'Extracted file found at: {_rel}')

        # Identify last extracted file if the data path is unknown
        # or contains wildcards
        if (
            self.download_partition['data_path'] is None
            or re.search(
                REGEX_HAS_GLOB_WILDCARDS, str(self.download_partition['data_path'])
            )
        ) and self.recipe_heap_dir.exists():
            self.download_partition['data_path'] = find_latest_file_or_gdb(
                self.recipe_heap_dir
            )
            if self.download_partition['data_path'] is None:
                raise ValueError(
                    f'Did not find a valid dataset in {self.recipe_heap_dir}.\n'
                    'Searched for: ' + str(self.download_partition['data_path'])
                )
            location = self.download_partition['data_path'].relative_to(
                self.recipe_heap_dir
            )
            if self.verbose:
                print(f'Inferred file to read: {location}')

        if (
            self.download_partition['data_path'] is not None
            and not self.download_partition['data_path'].exists()
        ):
            raise FileNotFoundError(
                'Did not succeed in downloading and unzipping:\n\n'
                + str(self.download_partition['data_path'])
            )

    def _record_declined(self, what: str) -> None:
        """Remember that *what* declined this partition's download.

        The after-run fill writes the unit's empty table with reason
        `declined` and this text as its detail. *what* names the
        mechanism and its key only, never a profile or config value.
        """
        unit = self.download_partition.get('admin_id_to_download')
        self.__dict__.setdefault('_declined_units', {}).setdefault(
            str(unit) if unit is not None else None, what
        )

    def _empty_download_allowed(self, unit) -> bool:
        """Does the recipe declare this unit's download may be empty?"""
        partition_id = self.download_partition.get('partition_id_to_download')
        return bool(empty_download_allowed(self.recipe, [unit], partition_id))

    def _download_source_host(self) -> str | None:
        """The host the partition's file was fetched from, for messages."""
        return download_source_host(self.recipe, self.download_partition)

    def _refuse_empty_download(self):
        """Raise when the partition's downloaded file holds no rows.

        An empty saved table is an observation that a unit has none of
        the entity; an empty download is not. A REST layer that answers
        a unit's filter with zero features writes a valid, empty
        FeatureCollection, and the cached file was reused by every later
        run, which saved the unit's output without rows.

        This check runs before any read and only where a row count is
        cheap (`count_source_rows`) and the partition is read from one
        file. Every other partition except a tile is checked when its
        primary table is first read in full
        (`_TableReadMixin._refuse_empty_read`), where the count costs
        nothing: a spreadsheet, an Access database, a large GeoJSON, a
        `process_by.file_pattern` file or `layer_pattern` layer, and
        the `read_members` or `join_members` set as a whole. A tile is
        never checked, since a tile without features is an observation.
        A recipe whose source legitimately ships no rows declares
        `empty_download_ok` (true, or a list of admin ids); the ingest
        then proceeds and prints one line.

        When the source has a download mechanism, the empty file is
        deleted before raising, the way the REST scraper discards a
        partial download, so the next run fetches it again. A file
        placed by hand is kept.

        Raises
        ------
        EmptyDownloadError
            Naming the recipe, the unit, the source host and the file.
        """
        partition = self.download_partition
        process_by = self.recipe.get('process_by') or {}
        if (
            self._is_tile_partition
            or process_by.get('file_pattern')
            or process_by.get('layer_pattern')
            or partition.get('read_members_glob')
            or partition.get('join_members')
        ):
            return
        data_path = partition.get('data_path')
        if data_path is None or not Path(data_path).exists():
            return
        layer = self.recipe.get('layer')
        n_rows = count_source_rows(data_path, layer)
        if n_rows is None:
            return
        # Counted here, so the read check does not report the same
        # file a second time (an accepted empty file prints once).
        partition['rows_counted'] = (str(data_path), layer)
        partition['source_rows'] = n_rows
        if n_rows != 0:
            return
        refuse_empty_source(
            self.recipe,
            self._recipe_id(),
            partition,
            data_path,
            [partition.get('admin_id_to_download')],
        )

    def _run_download_scraper(self, scraper_name, redownload=False):
        """Produce a partition's source file via a browser-driven scraper.

        Invoked from `_download_and_unzip_recipe_data` when the source defines
        ``download_url_scraper``.  For data reachable only through an
        interactive web portal (a JavaScript app behind a terms-of-use gate,
        with download URLs generated on the fly), the named scraper drives a
        browser to obtain the file for the current partition and writes it to
        the partition's ``downloaded_path`` (== ``data_path`` for a flat file
        such as a CSV).  Processing then continues through the normal
        `TableIngester` path.

        Parameters
        ----------
        scraper_name : str
            Value of ``source.download_url_scraper``. Names a module file in
            ``openplaces/io/scrapers/`` (stem only, e.g.
            ``'US-WI_transaction-widor-2026_scraper'``). The module is loaded by
            path — geography-specific scrapers are named like their recipe ID
            and so contain hyphens that a normal import cannot handle — and must
            expose a ``fetch(partition_id, target_path, portal_url,
            admin_id_to_download, redownload, **options)`` entrypoint
            (``admin_id_to_download`` is the current admin unit for recipes
            partitioned by ``admin_level`` rather than a partition key;
            scrapers that don't need it, or don't need ``redownload``, should
            still accept and ignore the keyword).
        redownload : bool
            Forwarded to the scraper's ``fetch`` so it can bypass any of its
            own "already downloaded/extracted" shortcuts. This method is only
            reached when the caller has already decided a fetch is needed
            (`_download_and_unzip_recipe_data`'s own exists-and-not-redownload
            skip happens before this is called), so scrapers that fetch
            unconditionally on every call don't need to consult this flag
            themselves.
        """
        data_path = self.download_partition['data_path']
        target_path = self.download_partition['downloaded_path'] or data_path
        if target_path is None:
            raise ValueError(
                'A `download_url_scraper` source must define a resolvable target '
                'filename (e.g. via `uncompressed_file_name`) so the scraper '
                'knows where to save the downloaded file.'
            )
        target_path.parent.mkdir(parents=True, exist_ok=True)

        partition_id = self.download_partition.get('partition_id_to_download')
        entity_or_dataset = self.recipe.get('entity') or self.recipe.get('dataset')
        source = entity_or_dataset.source if entity_or_dataset else None
        options = dict(self.recipe.get('scraper_options') or {})

        if self.verbose:
            target = self._chunk_label(
                self.download_partition.get('admin_id_to_download'),
                len(self.admin_ids_to_download or []),
            )
            print(f'Scrape download {self._recipe_id()} for {target}')

        fetch = self._load_scraper_fetch(scraper_name)
        # A scraper that returns None after its terms gate refused tells
        # nothing else apart from "not published"; the consent module's
        # count of refusals does.
        declines_before = terms_declines()
        result = fetch(
            partition_id=partition_id,
            target_path=target_path,
            portal_url=options.pop('portal_url', None)
            or (source.portal_url if source else None),
            admin_id_to_download=self.download_partition.get('admin_id_to_download'),
            label=options.pop('label', None) or scraper_name.removesuffix('_scraper'),
            redownload=redownload,
            verbose=self.verbose,
            **options,
        )

        _dl_suffix = self._mark_suffix(
            self.download_partition.get('admin_id_to_download'), partition_id
        )
        self.timer.mark(f'Downloaded{_dl_suffix}')

        # A scraper returns None when this partition has no published file yet
        # (e.g. a not-yet-generated month). Mark it so the partition is skipped
        # without aborting a multi-partition run.
        if result is None:
            if self.verbose:
                print(f'No source file available; skipping partition: {partition_id}')
            self.download_partition['unavailable'] = True
            if terms_declines() > declines_before:
                self._record_declined('the terms-of-use consent (accept_terms)')
                return
            unit = self.download_partition.get('admin_id_to_download')
            if unit is not None:
                self.__dict__.setdefault('_unavailable_units', set()).add(str(unit))
            return

        if not target_path.exists():
            raise FileNotFoundError(
                f"Scraper '{scraper_name}' did not produce the expected file:\n\n"
                f'{target_path}\n\n'
                'The portal layout may have changed; check scraper selectors.'
            )

        self.download_partition['downloaded_path'] = target_path
        if data_path is None:
            self.download_partition['data_path'] = target_path

    @staticmethod
    def _load_scraper_fetch(scraper_name):
        """Load a download scraper module by file path and return its ``fetch``.

        Scraper modules live in ``openplaces/io/scrapers/``. Geography-specific
        scrapers are named like their recipe ID (e.g.
        ``US-WI_transaction-widor-2026_scraper``) and contain hyphens, so they
        are loaded by file path rather than imported by dotted name. The
        loaded module is cached in `_SCRAPER_MODULE_CACHE` by *scraper_name*
        (same name always maps to the same file) so it is loaded and executed
        once per process, like a normal `import` -- this call runs once per
        (admin unit, partition), so without the cache a scraper's own
        module-level state (e.g. an in-process cache it keeps for itself)
        would be silently reset before every single call.

        Parameters
        ----------
        scraper_name : str
            Module file stem (without ``.py``).

        Returns
        -------
        callable
            The module's ``fetch`` entrypoint.
        """
        import importlib.util
        from pathlib import Path as _Path

        module = _SCRAPER_MODULE_CACHE.get(scraper_name)
        if module is None:
            scrapers_dir = _Path(__file__).parent.parent / 'scrapers'
            module_path = scrapers_dir / f'{scraper_name}.py'
            if not module_path.exists():
                raise ValueError(
                    f"Unknown download_url_scraper '{scraper_name}': no module at "
                    f'{module_path}.'
                )
            spec = importlib.util.spec_from_file_location(
                f'_op_scraper_{scraper_name}', module_path
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _SCRAPER_MODULE_CACHE[scraper_name] = module
        if not hasattr(module, 'fetch'):
            raise AttributeError(
                f"Scraper module '{scraper_name}' has no 'fetch' entrypoint."
            )
        return module.fetch

    def _catch_missing_download_url_error(self):
        entity_or_dataset = self.recipe.get('entity') or self.recipe.get('dataset')
        source = entity_or_dataset.source
        if (
            not source.download_url
            and not source.download_url_source
            and not getattr(source, 'download_url_scraper', None)
        ):
            error_message = ''
            if self.download_partition['downloaded_path'] is not None:
                filename = self.download_partition['downloaded_path'].relative_to(
                    cfg.data_root
                )
                error_message += (
                    '\n\nDownloaded file not found in the `openplaces` filesystem:'
                    f'\n\n{filename}\n\n'
                )
                location = str(self.download_partition['downloaded_path'])
            else:
                location = external_dir(
                    self.recipe.get('admin_id'),
                    self.recipe.get('entity'),
                    self.recipe.get('dataset'),
                )
            error_message += (
                f'Recipe for `{entity_or_dataset}` has no download URL.\n\n'
                '1. Download the data manually here:\n\n'
                + f'{source.portal_url}'
                + '\n\n2. Save it in this location:\n\n'
                + location
                + '\n\n3. Re-run this data ingestion script.'
            )
            raise FileNotFoundError(error_message)
