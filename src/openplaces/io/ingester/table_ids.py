"""Local parcel ids and the stacked-units split at ingest."""

from __future__ import annotations

import warnings

import geopandas as gpd
import pandas as pd

from openplaces.core.schema import AdminId
from openplaces.geo.ids import add_parcel_id_alnum
from openplaces.recipe import (
    STACKED_UNITS_LAYER_KEY,
    build_table_recipe,
    get_process_admin_level,
    get_recipe,
    get_save_admin_level,
)


def drop_resolved_suffixes(parcels: pd.DataFrame) -> pd.DataFrame:
    """Index each parcel by its `geo_id` where the split made it unique.

    Preprocessing names a parcel by its geometry hash, suffixing every
    copy of a shared hash (`X-1`, `X-2`) because the rows of a stack
    share one polygon. The stacked-units split then collapses a stack,
    or a row the source shipped twice, to the first member, which kept
    `X-1` although `X` now names one row; a lot whose parts were unioned
    took a new `geo_id` and kept its first part's index. Everything that
    keys parcels by geometry (the footprint overlay, the `_geo` sidecar)
    reads `geo_id`, so such a parcel was linked under an id that no
    parcel table carried. Measured 2026-10-17 on US-TX-HAR: 5,584 parcel
    rows indexed apart from their `geo_id`, 31,585 overlay links naming
    no parcel. A row whose `geo_id` is now unique takes it as its id;
    a hash still shared by several rows keeps its suffixed ids
    unchanged, so no surviving id is renumbered.

    Parameters
    ----------
    parcels : pandas.DataFrame
        The split's parcel table, indexed by `parcel_id`. Returned
        unchanged without a `geo_id` column or under another index name.

    Returns
    -------
    pandas.DataFrame
        The table with the index rewritten where `geo_id` is unique.
    """
    if 'geo_id' not in parcels.columns or parcels.index.name != 'parcel_id':
        return parcels
    geo_id = parcels['geo_id']
    resolved = geo_id.notna() & ~geo_id.duplicated(keep=False)
    current = pd.Series(parcels.index, index=parcels.index)
    if (current[resolved].astype(str) == geo_id[resolved].astype(str)).all():
        return parcels
    index = current.where(~resolved, geo_id.astype(object))
    if not index.is_unique:
        warnings.warn(
            'drop_resolved_suffixes: unsuffixed ids would collide with kept '
            'ones; the parcel index is left as it was.'
        )
        return parcels
    parcels = parcels.copy()
    parcels.index = pd.Index(index.to_numpy(), name='parcel_id')
    return parcels


def partition_in_range(partition_id, spec: str) -> bool:
    """Whether a download partition falls in an override row's range.

    *spec* is blank (every partition), one partition (`2025`) or an
    inclusive range open on either side (`2024-`, `-2023`,
    `2019-2021`). Numeric bounds compare as numbers; anything else
    matches only exactly. A row with a range never matches a run with
    no partition.

    Parameters
    ----------
    partition_id : str, int or None
        The partition being ingested (a roll year).
    spec : str
        The row's `partitions` value.

    Returns
    -------
    bool
    """
    spec = (spec or '').strip()
    if not spec:
        return True
    if partition_id is None:
        return False
    value = str(partition_id).strip()
    if '-' not in spec:
        return value == spec
    low, high = (part.strip() for part in spec.split('-', 1))
    try:
        number = float(value)
        return (not low or number >= float(low)) and (not high or number <= float(high))
    except ValueError:
        return False


class _TableIdMixin:
    """Methods of :class:`~openplaces.io.ingester.table_ingester.TableIngester`
    (table_ids).

    State lives on the TableIngester instance.
    """

    def _load_parcel_id_overrides(self, kind: str) -> dict | None:
        """Load the recipe-tree id-conversion override table, if present.

        Returns an ``{admin_id: {pattern, conv, [tolerance], [source]}}`` dict
        in the shape :func:`~openplaces.geo.ids.compute_parcel_id_local`'s
        ``instruction`` parameter expects (plus the ``source`` key this
        method also resolves for -- see :meth:`_resolve_parcel_id_source`),
        built from rows of ``{country}_{entity_type}_id-overrides.csv``
        (``recipes/{country}/_all/{entity_type}/_all/``) matching *kind* and
        this recipe's ``source_id`` (a blank ``source_id`` row matches any
        source at that ``admin_id``; an exact-source row at the same
        ``admin_id`` takes precedence). A row's optional ``tolerance`` column
        overrides the duplicate-guard tolerance for that admin unit (see
        ``compute_parcel_id_local``); left blank, the caller's default
        applies. A row's optional ``source`` column overrides which raw
        column feeds ``parcel_id_local`` for that admin unit (e.g. a county
        whose usual id column is itself truncated/degenerate at the source --
        confirmed for Carteret County, NC's ``ALTPARNO`` field, block-level
        truncated to 8 of the real 15-digit PIN's digits for ~99% of its
        rows: no amount of pattern/conv tuning can recover precision a
        source field never had, so a different column must be chosen
        instead). A row's optional ``partitions`` column limits it to
        the download partitions in a range (``2024-``, see
        :func:`partition_in_range`) and takes precedence over a row
        without one: a county that reordered its id between two roll
        years of a yearly panel gets one conversion per era, because a
        single conversion would key either era apart from the parcel
        layer (Orange County FL's DOR roll swapped its section and range
        digits in 2024). Admin-hierarchy walking from a specific admin id to a
        broader one is handled by
        :func:`~openplaces.geo.ids._resolve_instruction` for
        pattern/conv/tolerance and by :meth:`_resolve_parcel_id_source` for
        ``source`` -- this only builds the dict. Returns ``None`` when no
        override table exists for this recipe's country/entity_type (the
        common case today).
        """
        entity = self.recipe.get('entity')
        admin_id = self.recipe.get('admin_id')
        if entity is None or not admin_id or not admin_id.levels:
            return None
        country = AdminId(admin_id.levels[0])
        try:
            table = get_recipe(
                country,
                str(entity.entity_type),
                filename='id-overrides',
                dtype=str,
                keep_default_na=False,
            )
        except OSError:
            return None

        table = table[table['kind'] == kind]
        source_id = str(entity.source) if entity.source else ''

        def _entry(row):
            entry = {'pattern': row['pattern'], 'conv': row['conv']}
            tolerance = row.get('tolerance', '')
            if tolerance:
                entry['tolerance'] = tolerance
            source = row.get('source', '')
            if source:
                entry['source'] = source
            return entry

        partition = (getattr(self, 'download_partition', None) or {}).get(
            'partition_id_to_download'
        )
        scoped = (
            table['partitions']
            if 'partitions' in table.columns
            else pd.Series('', index=table.index)
        )
        applies = scoped.map(lambda spec: partition_in_range(partition, spec))
        # Least specific first, so that a later row overwrites: any
        # source before this source, an unranged row before a ranged one.
        overrides: dict[str, dict] = {}
        for source in ('', source_id):
            for ranged in (False, True):
                rows = table[
                    (table['source_id'] == source)
                    & applies
                    & (scoped.str.strip() != '').eq(ranged)
                ]
                for _, row in rows.iterrows():
                    if row['admin_id']:
                        overrides[row['admin_id']] = _entry(row)
        return overrides or None

    @staticmethod
    def _resolve_parcel_id_source(
        admin_unit_id, instruction: dict | None, default: str
    ) -> str:
        """Return the per-admin-unit ``source`` column override, if any.

        Walks from *admin_unit_id* up to broader admin units (same
        dash-truncation walk :func:`~openplaces.geo.ids._resolve_instruction`
        uses for ``pattern``/``conv``/``tolerance``), returning the first
        ``instruction`` entry that declares a ``source``. *instruction* is
        not itself admin-hierarchy-aware for this key (`_resolve_instruction`
        only resolves pattern/conv/tolerance), so this is a distinct, small
        walk rather than a call into that function.
        """
        if instruction:
            aid = str(admin_unit_id) if admin_unit_id is not None else None
            while aid:
                entry = instruction.get(aid)
                if entry and entry.get('source'):
                    return entry['source']
                aid = aid.rsplit('-', 1)[0] if '-' in aid else None
        return default

    def _add_parcel_id_local(self, df):
        """Add `parcel_id_local` from `parcel_id_assessor` per the recipe directive.

        Recipe directive::

            parcel_id_local:
              source: parcel_id_assessor   # default raw column to standardize
              kind: parcel                 # parcel | tax (selects default conv)
              admin_id_column: admin4_id   # optional: per-row admin unit (MA towns)
              # optional per-admin-unit override:
              instruction: {<admin_id>: {pattern: ..., conv: ..., source: ...}}

        An ``instruction`` entry's ``source`` (recipe-inline or from the
        recipe-tree override table, :meth:`_load_parcel_id_overrides`)
        overrides which raw column feeds ``parcel_id_local`` for that admin
        unit specifically, resolved by :meth:`_resolve_parcel_id_source` --
        for an admin unit whose usual *source* column is itself
        truncated/non-unique at the source (no ``pattern``/``conv`` tuning
        can recover precision a field never had).

        The conversion is admin-unit-specific: a recipe-inline `instruction`
        wins, then the recipe-tree override table
        (:meth:`_load_parcel_id_overrides`), then the bundled default table
        (see :func:`openplaces.geo.ids.compute_parcel_id_local`), and is
        hardened so it never adds duplicates beyond those already in
        `parcel_id_assessor` -- but only *within* the admin unit a given
        ingest chunk covers. When a recipe processes at a finer admin level
        than it saves at (e.g. MassGIS: per-town `process_by`, per-county
        `save_to`), multiple chunks' outputs are later merged, and nothing
        has checked uniqueness *across* those chunks. Two different towns'
        raw ids that happen to be identical (each perfectly valid, since a
        raw MassGIS map-parcel id is only documented as unique within its own
        town) would otherwise collapse into the same `parcel_id_local` once
        merged -- confirmed empirically on real Middlesex County data: 29% of
        parcels gained a "duplicate" this way, 99.9% of the colliding groups
        spanning more than one town. Prefixing with the chunk's own admin id
        whenever process level > save level closes this structurally, without
        touching `compute_parcel_id_local`'s own (still correct, per-chunk)
        duplicate guard.
        """
        spec = self.recipe.get('parcel_id_local')
        if not spec:
            return df
        from openplaces.geo.ids import compute_parcel_id_local

        default_source = spec.get('source', 'parcel_id_assessor')
        kind = spec.get('kind', 'parcel')
        instruction = {
            **(self._load_parcel_id_overrides(kind) or {}),
            **(spec.get('instruction') or {}),
        } or None
        admin_col = spec.get('admin_id_column')
        scope_across_chunks = get_process_admin_level(
            self.recipe
        ) > get_save_admin_level(self.recipe)

        if admin_col and admin_col in df.columns:
            # Per-row admin-unit-specific conversion (e.g. Massachusetts towns).
            result = pd.Series(pd.NA, index=df.index, dtype='string')
            for admin_id, group in df.groupby(admin_col):
                source = self._resolve_parcel_id_source(
                    admin_id, instruction, default_source
                )
                if source not in group.columns:
                    warnings.warn(
                        f"parcel_id_local: source column '{source}' not found "
                        f'for admin {admin_id}; skipping.',
                        stacklevel=2,
                    )
                    continue
                key = compute_parcel_id_local(
                    group[source],
                    admin_unit_id=admin_id,
                    instruction=instruction,
                    kind=kind,
                )
                if scope_across_chunks:
                    key = str(admin_id) + '|' + key
                result.loc[group.index] = key
            df['parcel_id_local'] = result
        else:
            admin_id = self.processing_chunk.get('admin_id_to_process')
            source = self._resolve_parcel_id_source(
                admin_id, instruction, default_source
            )
            if source not in df.columns:
                warnings.warn(
                    f"parcel_id_local: source column '{source}' not found; skipping.",
                    stacklevel=2,
                )
                return df
            key = compute_parcel_id_local(
                df[source],
                admin_unit_id=admin_id,
                instruction=instruction,
                kind=kind,
            )
            if scope_across_chunks and admin_id is not None:
                key = str(admin_id) + '|' + key
            df['parcel_id_local'] = key
        return add_parcel_id_alnum(df)

    # Raw id columns the fallback match key may be built from, best first. The
    # order matters: a source's own assessor id is the most specific, but a
    # statewide layer often leaves it blank or zero-filled while carrying the
    # real county PIN under parcel_id_admin3 (NC OneMap's altparno/parno pair is
    # the measured case).
    # Save

    def _split_stacked_units(self, gdf, suffix=''):
        """Split a parcel table's stacked units off into its property layer.

        Returns
        -------
        tuple
            The parcel table (unchanged when the split does not apply
            or found nothing stacked) and the property table. The
            property table is None when the split did not run, and a
            table without rows when it ran and no lot carried more than
            one record: that empty table is saved, so the layer records
            that the unit has no stacked units instead of being absent.
        """
        from openplaces.io.stacked_units import (
            is_enabled,
            lot_key_of,
            split_stacked_units,
            unit_key_of,
        )

        if not is_enabled(self.recipe) or not isinstance(gdf, gpd.GeoDataFrame):
            return gdf, None
        lot_key = lot_key_of(self.recipe)
        if lot_key not in gdf.columns:
            if lot_key == 'geo_id':
                # A parcel recipe with its own index has no geo_id column;
                # nothing to group on, so nothing to split.
                return gdf, None
            raise KeyError(
                f'lot_key {lot_key!r} names a column the table does not carry '
                f'after column mapping for {self.table_name}.'
            )
        result = split_stacked_units(
            gdf, lot_key=lot_key, unit_key=unit_key_of(self.recipe)
        )
        # Whenever the split merged, dropped or moved a row, not only
        # when it found stacks: a lot whose record the source ships twice
        # is merged without any stack, and until 2026-11-24 that left
        # 246 fewer rows in Newton County, Arkansas, with no line saying
        # why.
        rows_in, rows_out = len(gdf), len(result.parcels)
        if self.verbose or result.n_stacks or rows_out != rows_in:
            print(
                f'  stacked units{suffix}: rows {rows_in:,} to {rows_out:,}; '
                f'{result.summary()}'
            )
        # The line above already gives the counts and their cause.
        self._rows_after('stacked units', result.parcels, report=False)
        self.timer.mark(f'Split stacked units{suffix}', rows=rows_out)
        parcels = result.parcels
        if not any(
            key in self.recipe
            for key in ('set_index', 'create_index', 'index_function')
        ):
            parcels = drop_resolved_suffixes(parcels)
        properties = result.properties
        if properties is None and self._has_stacked_units_layer():
            # Nothing stacked. The property spine reads this layer for
            # every unit the parcel source covers, and a missing file
            # means "never ingested" there, so the split leaves a table
            # without rows: same columns as the units would have had.
            from openplaces.io.stacked_units import LOT_LINK_KEY

            properties = pd.DataFrame(
                parcels.drop(columns=['geometry'], errors='ignore').iloc[:0]
            )
            properties[LOT_LINK_KEY] = pd.Series(dtype=object)
        return parcels, properties

    def _save_stacked_units_layer(self, parcels, properties) -> None:
        """Save the split's property rows to the stacked-units layer.

        Every unit the parcel table is saved for gets a layer file, also
        a unit whose lots each carry one record: a table without rows,
        reason `nothing_stacked`, so the property spine reads the unit
        as ingested with no stacked units rather than never ingested.

        Parameters
        ----------
        parcels : pandas.DataFrame
            The parcel table as saved.
        properties : pandas.DataFrame
            The split's property rows, possibly none.
        """
        chunk = (self.processing_chunk or {}).get('admin_id_to_process')
        self._save_recipe_data(
            properties,
            recipe=self._stacked_units_recipe(),
            empty_reason=(
                'nothing_stacked',
                f'no stacked units in the parcel table: {len(parcels):,} parcel '
                f'row(s) saved for {chunk}, each lot carrying one record',
            ),
            units_owed=self._units_saved_from(parcels),
        )

    def _has_stacked_units_layer(self) -> bool:
        """Whether the recipe carries the implicit stacked-units layer."""
        return any(
            spec.get(STACKED_UNITS_LAYER_KEY)
            for spec in self.recipe.get('additional_layers', [])
        )

    def _stacked_units_recipe(self) -> dict:
        """The table recipe of this parcel recipe's implicit property layer.

        Built from `self.recipe` so that a temporary aggregate-mode recipe
        (save level stripped) carries over to the layer's output path.
        """
        spec = next(
            spec
            for spec in self.recipe.get('additional_layers', [])
            if spec.get(STACKED_UNITS_LAYER_KEY)
        )
        table_recipe = build_table_recipe(self.recipe, spec)
        if self.recipe.get('save_to') is not None:
            table_recipe['save_to'] = self.recipe['save_to']
        else:
            table_recipe.pop('save_to', None)
        return table_recipe
