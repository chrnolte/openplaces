"""What an ingest writes besides its chunks: units the source does
not cover, entity links, merged tile partials, joined table
partitions and the aggregation to the save level.
"""

from __future__ import annotations

from openplaces.core.schema import admin_scope_covers
from openplaces.geo.link import create_entity_link, get_entity_link_path
from openplaces.io import release_unused_memory
from openplaces.io.aggregate import aggregate_to_admin_level
from openplaces.io.ingester._helpers import (  # noqa: F401
    _SCRAPER_MODULE_CACHE,
    _match_extracted_file,
    _transform_partition_key,
    _warn_registry_type_mismatches,
)
from openplaces.io.ingester.empty_outputs import (
    UnexplainedEmptyIngestError,
    save_empty_table,
)
from openplaces.io.readers import is_unexplained_empty
from openplaces.recipe import (
    STACKED_UNITS_LAYER_KEY,
    build_table_recipe,
    get_output_path,
    get_recipe_id,
)


class _OutputMixin:
    """Methods of :class:`~openplaces.io.ingester.Ingester` (outputs).

    State lives on the Ingester instance.
    """

    def _record_units_the_source_does_not_cover(self, reprocess=False):
        """Write an empty table for a unit the source has no data for.

        A soft skip means the source does not publish this unit (the
        fmv parcel source has not published Tyrrell County, so all
        three of its table partitions report 'not published'). The
        ingest then succeeds, exits 0 and writes nothing, which is
        indistinguishable from a failed job to an orchestrator: it
        demands the declared output and fails the job, and everything
        downstream of it. Recording the empty answer is the honest
        form, and it matches what the harmonize stage does for a unit
        whose pipeline resolves no spine.

        Only reached after a run that raised nothing: a real failure
        propagates, so an output still missing here is an absence in
        the source rather than an error.

        On a reprocess, a unit whose partition the scraper reported
        unavailable this time also gets the empty table, in place of
        whatever an earlier run wrote for it: a source can stop
        covering a unit (the Wikidata harvest of Curacao emptied when
        its one candidate was ruled out), and the stale rows would
        otherwise read as current.

        Every table written here records why it is empty
        (`_empty_reason_for`), and an existing table with no rows and no
        reason (`readers.is_unexplained_empty`) is replaced as well.

        Parameters
        ----------
        reprocess : bool, optional
            Whether this run was asked to rebuild existing outputs.

        Raises
        ------
        UnexplainedEmptyIngestError
            For a unit left without output for no reason this run
            recorded, rather than writing an empty table nothing
            accounts for.
        """
        stale = getattr(self, '_unavailable_units', set()) if reprocess else set()
        # A table-partitioned unit missing one table is not uncovered: a
        # fmv county delivers either boundaries or a crosswalk, never
        # both, so one partition is always unavailable. A unit the join
        # wrote this run is covered.
        stale = set(stale) - getattr(self, '_joined_units', set())
        for admin_id in self.admin_ids_to_save or []:
            out_path = get_output_path(self.recipe, admin_id)
            replacing = out_path.exists() and str(admin_id) in stale
            if (
                out_path.exists()
                and not replacing
                and not is_unexplained_empty(out_path)
            ):
                continue
            reason = self._empty_reason_for(admin_id)
            if self.verbose:
                what = 'no longer covered' if replacing else 'not covered'
                print(
                    f'{admin_id}: {what} by the source; saved an empty table '
                    f'({reason[0]}).'
                )
            save_empty_table(out_path, *reason)
            self._fill_stacked_units_layer(admin_id, reason, replace=replacing)

    def _fill_stacked_units_layer(self, admin_id, reason, replace=False):
        """Write the stacked-units layer of a unit the fill wrote empty.

        The stacked-units property layer is written by the parcel
        table's own save, so a unit with no parcel rows got none, and
        the property spine reads a missing layer file as a unit never
        ingested. The layer takes the parcel table's reason. An existing
        layer file that records a reason is kept unless *replace* (the
        parcel table was replaced because the source stopped covering
        the unit).
        """
        for spec in self.recipe.get('additional_layers', []):
            if not spec.get(STACKED_UNITS_LAYER_KEY):
                continue
            path = get_output_path(self.recipe, admin_id, layer=str(spec['entity']))
            if replace or not path.exists() or is_unexplained_empty(path):
                save_empty_table(path, *reason)

    def _empty_reason_for(self, admin_id):
        """Why *admin_id* ended this run without an output of its own.

        In order: a unit whose download the usage profile or a withheld
        terms consent refused is `declined` (the detail names the
        mechanism and its key, never a profile or config value); the
        base file of a partitioned recipe is a `marker` (its rows are in
        the `_all` file or the per-partition files); a unit whose
        download the source does not publish is `not_published`;
        otherwise the reason a writer recorded during the run for the
        unit, or for a unit containing it or inside it.

        Returns
        -------
        tuple of str
            (reason, detail).

        Raises
        ------
        UnexplainedEmptyIngestError
            When nothing this run recorded explains the missing output.
        """
        unit = str(admin_id)

        def related(other):
            other = str(other)
            return (
                other == unit
                or admin_scope_covers(other, unit)
                or admin_scope_covers(unit, other)
            )

        declined = getattr(self, '_declined_units', {})
        for other, what in declined.items():
            if other is None or related(other):
                return 'declined', f'the download was declined by {what}'

        download_by = self.recipe.get('download_by') or {}
        partition = download_by.get('partition')
        if (
            partition
            and not self._is_tile_partition
            and not self._is_joined_table_partition
        ):
            agg = self.recipe.get('aggregate_by') or {}
            where = (
                'the _all file'
                if agg.get('single_file')
                else f'the per-partition files (download_by.partition: {partition})'
            )
            return 'marker', f'rows of {unit} are in {where}'

        unavailable = sorted(
            u for u in getattr(self, '_unavailable_units', set()) if related(u)
        )
        if unavailable:
            return (
                'not_published',
                f'the source does not publish {", ".join(unavailable)}',
            )
        recorded = getattr(self, '_empty_reasons', {})
        for other in [unit, *sorted(recorded)]:
            if other in recorded and related(other):
                return recorded[other]
        raise UnexplainedEmptyIngestError(
            f'{get_recipe_id(self.recipe)} [{unit}]: the ingest ended without an '
            'output for this unit and recorded no reason (not published, not '
            'covered, source empty). No empty table is written for an absence '
            'nothing explains; rerun with verbose to see which step skipped it.'
        )

    def _create_entity_links(self, reprocess=False):
        """Persist the n:m entity links declared under `entity_links`.

        For each entry, computes the full intersection link to the
        referenced entity with create_entity_link() and saves it at the
        canonical get_entity_link_path() location (beside the finer
        entity's output). Existing link files are reused unless
        `reprocess` is True. Runs even when the primary output already
        existed, so missing links are backfilled without a reingest.
        """
        entries = self.recipe.get('entity_links') or []
        if not entries:
            return

        # Clean up memory-heavy ingestion caches to maximize available RAM
        if hasattr(self, 'tile_admin_link'):
            del self.tile_admin_link
        release_unused_memory()

        self_recipe_id = get_recipe_id(self.recipe)
        for entry in entries:
            other_recipe_id = entry['recipe_id']
            link_path = get_entity_link_path(self_recipe_id, other_recipe_id)
            if link_path.exists() and not reprocess:
                continue
            create_entity_link(self_recipe_id, other_recipe_id)
            if self.timer is not None:
                self.timer.mark(f'Create link: {self_recipe_id} - {other_recipe_id}')

    def _merge_tile_partials(self):
        """Merge per-tile partial files into final per-admin-id output files.

        For each admin_id in `admin_ids_to_save`, reads all tile partial
        files written during the tile loop, concatenates them, writes the
        merged result to the final output path, and deletes the partials.
        Admin IDs whose data came from a single tile are handled by a simple
        rename rather than a concat.

        Concatenation goes through the shared aggregation core
        (`io.aggregate._aggregate_to_file`) rather than a local `pd.concat`.
        The local copy had diverged: it did not union categorical category
        sets, so a county straddling two tiles whose observed values differ
        silently lost the categorical dtype that a single-tile county kept,
        and it skipped `coerce_mixed_object_columns`.
        """
        from openplaces.io.aggregate import _aggregate_to_file

        # Build the admin-unit-to-tiles map once. Asking the link table per
        # (admin unit x tile) was O(admins x tiles), roughly three million
        # lookups on a national run.
        downloaded_tile_ids = set(self.partition_ids_to_download)
        tiles_by_admin: dict[str, list[str]] = {}
        for tile_id, admin_id in self.tile_admin_link.index:
            if tile_id in downloaded_tile_ids:
                tiles_by_admin.setdefault(admin_id, []).append(tile_id)

        for admin_id in self.admin_ids_to_save:
            final_path = get_output_path(self.recipe, admin_id)

            # Tile IDs that were actually downloaded for this admin_id.
            tile_ids = sorted(set(tiles_by_admin.get(admin_id, [])))
            existing_tiles = [
                (tile_id, get_output_path(self.recipe, admin_id, tile_id))
                for tile_id in tile_ids
            ]
            existing_tiles = [(t, p) for t, p in existing_tiles if p.exists()]

            if not existing_tiles:
                # No tile left a partial for the unit: the tiles were
                # read (or fetched empty) and none holds its rows. A tile
                # without features is an observation, so the after-run
                # fill writes the unit's table with this reason.
                self.__dict__.setdefault('_empty_reasons', {}).setdefault(
                    str(admin_id),
                    (
                        'not_covered',
                        f'none of the {len(tile_ids)} tile(s) covering {admin_id} '
                        f'holds rows for it ({", ".join(map(str, tile_ids[:10]))})',
                    ),
                )
                continue

            if len(existing_tiles) == 1:
                partial_path = existing_tiles[0][1]
                try:
                    partial_path.replace(final_path)
                    _geo_partial = partial_path.with_stem(partial_path.stem + '_geo')
                    if _geo_partial.exists():
                        _geo_partial.replace(
                            final_path.with_stem(final_path.stem + '_geo')
                        )
                except PermissionError as e:
                    raise PermissionError(
                        f'Cannot write to {final_path.name}.\n\n'
                        '\033[1m→ Close the file in QGIS / ArcGIS / Dropbox sync '
                        'and re-run.\033[0m'
                    ) from e
                continue

            warned: list[bool] = []

            def _warn_once(df, _warned=warned):
                # The registry check is about the recipe's own columns, so
                # one input frame answers it; running it per tile would
                # repeat the same warning for every tile of every county.
                if not _warned:
                    _warned.append(True)
                    _warn_registry_type_mismatches(df)
                return df

            _aggregate_to_file(
                final_path,
                existing_tiles,
                transform=_warn_once,
                verbose=False,
            )

            if self.verbose:
                print(
                    f'Merged {len(existing_tiles)} tile partial(s) → {final_path.name}'
                )

    def _join_table_partitions(self):
        """Column-join per-table partition outputs per the recipe's
        `join_partitions_by` block (table-partition counterpart to
        `_merge_tile_partials`)."""
        from openplaces.io.aggregate import join_partitions_by_index

        join_cfg = self.recipe.get('join_partitions_by') or {}
        written = join_partitions_by_index(
            self.recipe,
            table_names=self.recipe['download_by']['table_names'],
            admin_ids=self.admin_ids_to_save,
            join_key_name=join_cfg.get('join_key_name'),
            keep_original=join_cfg.get('keep_original', False),
            sidecar_tables=join_cfg.get('sidecar_tables'),
            verbose=self.verbose,
        )
        self._joined_units = {str(a) for a in written or []}

    def _save_sidecar_table(self, admin_id_to_process, process_in_chunks=False):
        """Copy a `join_partitions_by.sidecar_tables` partition as received.

        A sidecar is not an entity table (the placeslab fmv crosswalk has
        one row per pair of parcels), so the column mapping, index and
        registry checks of `TableIngester` do not apply to it, and a
        rewrite would drop the provenance its producer put in the parquet
        footer (bundle file, hash and commit), which the enrich step
        quotes when it refuses a crosswalk. The file is copied byte for
        byte to the partition's output path.
        """
        import shutil

        partition_id = self.download_partition.get('partition_id_to_download')
        data_path = self.download_partition.get('data_path')
        if process_in_chunks:
            raise ValueError(
                f'Sidecar table {partition_id!r} cannot be split by process_by; '
                'it is copied whole for the unit it was downloaded for.'
            )
        if data_path is None or data_path.suffix.lower() != '.parquet':
            raise ValueError(
                f'Sidecar table {partition_id!r} must arrive as one parquet file; '
                f'got {data_path}.'
            )
        output_path = get_output_path(self.recipe, admin_id_to_process, partition_id)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = output_path.with_name(output_path.name + '.part')
        shutil.copyfile(data_path, temp_path)
        temp_path.replace(output_path)
        if self.verbose:
            print(f'Saved sidecar {partition_id!r} as received -> {output_path.name}')

    def _aggregate_to(self):
        """Aggregate process-level intermediate files into save-level outputs.

        Only runs in aggregate mode (save_to.admin_level coarser than
        process_by.admin_level).  Delegates to aggregate_to_admin_level()
        using the already-resolved admin_ids_to_save and admin_ids_to_process.
        """
        if not self._is_aggregate_mode or not self.admin_ids_to_save:
            return

        aggregate_to_admin_level(
            self.recipe,
            admin_ids_to_process=self.admin_ids_to_process,
            verbose=self.verbose,
        )

        for layer_spec in self.recipe.get('additional_layers', []):
            table_recipe = build_table_recipe(self.recipe, layer_spec)
            if not (table_recipe.get('save_to') or {}).get('admin_level'):
                continue
            aggregate_to_admin_level(
                table_recipe,
                admin_ids_to_process=self.admin_ids_to_process,
                verbose=self.verbose,
            )

    def _aggregate_partitions(self, reprocess=False):
        """Roll up partition outputs per the recipe's `aggregate_by` block.

        For partitioned recipes that declare `aggregate_by`, concatenate the
        per-partition output files into one combined ``..._all.parquet`` (with
        ``single_file: true``) or into per-group files (e.g. the 12 months of
        each year into one per-year file, with ``partition: year``). Delegates
        to `aggregate_partitions`.

        A reprocess of every partition replaces the combined file. The
        default ``union`` merge keeps rows the new batch does not repeat
        exactly, so a reprocess that changed a value (a re-keyed
        ``parcel_id_local``) appended a second copy of every row: Orange
        County FL's sales file doubled to 3.1M rows on 2026-09-12, and
        the curate step's dedup then kept the stale first copies.

        A reprocess of only some partitions is exact when the recipe
        names the column that says which partition a row came from
        (`aggregate_by: partition_column`): those partitions' rows
        are replaced and every other partition's kept, streamed one
        partition at a time. Without that column it is refused, since
        'replace' would narrow the file to those partitions and
        'union' would duplicate them.
        """
        agg = self.recipe.get('aggregate_by')
        if not agg or not (agg.get('single_file') or 'partition' in agg):
            return

        from openplaces.io.aggregate import aggregate_partitions

        how = agg.get('how', 'union')
        partition_column = agg.get('partition_column')
        if reprocess:
            if getattr(self, 'partition_ids', None) is None:
                how = 'replace'
            elif how == 'union' and not partition_column:
                raise ValueError(
                    f'{get_recipe_id(self.recipe)}: reprocessing some partitions '
                    'of a recipe that aggregates them into one file would leave '
                    'stale rows beside the new ones (union) or drop the other '
                    'partitions (replace). Reprocess every partition instead, '
                    'or name the column that holds the partition id under '
                    '`aggregate_by: partition_column`.'
                )

        aggregate_partitions(
            self.recipe,
            by=agg.get('partition', 'year'),
            single_file=agg.get('single_file', False),
            how=how,
            keep_original=agg.get('keep_partitions', False),
            partition_column=partition_column,
            verbose=self.verbose,
        )
