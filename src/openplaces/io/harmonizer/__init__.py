"""
Recipe-driven harmonization: pipeline architecture where each step is a
standalone function that reads from and writes to a shared ``HarmonizeState``.
The recipe's ``pipeline`` section declares which steps to run and with what
parameters, making the process composable and entity-type-agnostic.
"""

from __future__ import annotations

import functools
import json
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import geopandas as gpd
import pandas as pd

from openplaces.core.attribute_registry import (
    PROVENANCE_SOURCE_SUFFIX as _PROVENANCE_SUFFIX,
)
from openplaces.core.provenance import (
    NOT_ON_ROLL,
    check_imputation_method,
    mark_basis_inferred,
    mark_imputed,
)
from openplaces.core.schema import AdminId, SourceGeometryType
from openplaces.io import (
    coerce_mixed_object_columns,
    release_unused_memory,
    save_parquet,
)
from openplaces.io.cleanup import (
    cleanup_consumed_inputs,
    discard_input_receipts,
    discard_receipt,
    receipt_justifies_skip,
)
from openplaces.io.harmonizer.written import journal_writes
from openplaces.io.readers import (
    UNNARROWED_ATTR,
    get_admin,
    get_admin_ids,
    unnarrowable_error,
)
from openplaces.io.steps import (
    RowTrail,
    StepAudit,
    find_step,
    make_loader,
    make_register,
)
from openplaces.io.transform import _match_where
from openplaces.recipe import (
    RECIPE_PATCHES_METADATA_KEY,
    apply_recipe_patches,
    get_output_path,
    get_recipe_by_id,
    saves_geometry,
)
from openplaces.table import require_unique_index
from openplaces.timing import get_timer

#: Footer key on a harmonized output's attribute parquet carrying the
#: pipeline metadata an attribute-only successor recipe needs to restore
#: (spine_index_name, spine_source_recipe_ids, spine_keep_columns) --
#: in-memory HarmonizeState.metadata does not survive the recipe split.
HARMONIZE_METADATA_KEY = 'openplaces:harmonize'

#: HarmonizeState.metadata key a step sets, with no spine, when the
#: unit has nothing to build from (`load_geospine` on a geospine
#: without rows). The run skips the remaining steps and saves the
#: empty table.
NOTHING_TO_BUILD_KEY = 'nothing_to_build'

#: Footer key on an attribute checkpoint stamping the side files (link
#: sidecars, link tables) the steps before it wrote.
CHECKPOINT_WRITES_KEY = 'openplaces:checkpoint_writes'


@dataclass
class HarmonizeState:
    """Mutable container passed through every pipeline step.

    Fields are populated progressively as steps run.

    Parameters
    ----------
    recipe : dict
        The loaded harmonization recipe driving this run.
    admin_id : AdminId or None
        Current admin unit being processed, or ``None`` for global runs.
    verbose : bool
        Print per-step progress messages.
    timer : object or None
        Timing helper (from :func:`~openplaces.timing.get_timer`).
    spine : GeoDataFrame or None
        The primary entity GeoDataFrame being built (e.g., footprints).
    references : dict[str, GeoDataFrame]
        Reference datasets keyed by resolved ``recipe_id``.
    crosswalks : dict[str, GeoDataFrame]
        Tabular spine ↔ reference join tables, keyed by resolved recipe_id.
    overlays : dict[str, GeoDataFrame]
        Geometry-bearing overlay results keyed by resolved recipe_id.
        Populated by ``link_to_reference`` for spatial_overlay joins and
        made available to subsequent steps (e.g., ``link_to_reference``
        for spatial_point that needs footprint-parcel geometries).
    reference_types : dict[str, str]
        Maps resolved recipe_id → entity_type (e.g.
        ``{'US-MA_parcel-mapc-2024': 'parcel'}``).  Lets steps look up all
        crosswalks of a given entity type without knowing the exact recipe_id.
    source_geometry_types : dict[str, SourceGeometryType]
        Maps resolved recipe_id → :class:`~openplaces.core.schema.SourceGeometryType`.
        Populated by ``link_to_reference`` when ``source_geometry_type`` is declared
        in the recipe step.  Used by ``classify_footprint_priority`` to identify which
        linked datasets are evidence of primary buildings.
    simplified_geometry : GeoSeries or None
        Set by ``simplify_geometries``; written as a sidecar by the save step.
    metadata : dict
        Arbitrary step-specific intermediate data (e.g. discovered admin
        sources, parcel-inferred footprint DataFrames).
    reprocess : bool
        True when the run was invoked with ``reprocess=True``; steps with
        persisted artifacts (e.g. ``link_to_reference`` with
        ``save_link``) must ignore and rewrite them.
    step_index : int or None
        Position of the currently executing entry in the recipe's
        ``pipeline`` list, set by the dispatch loop before each step runs.
        Lets a step reason about what ran before it -- the link-sidecar
        fingerprint includes the configs of every *prior* geometry-phase
        step (see ``_STEP_PHASES``), so a changed spine threshold
        invalidates a persisted overlay downstream of it.
    """

    recipe: dict
    admin_id: AdminId | None
    verbose: bool
    timer: object | None
    spine: gpd.GeoDataFrame | None = None
    references: dict[str, gpd.GeoDataFrame] = field(default_factory=dict)
    crosswalks: dict[str, gpd.GeoDataFrame] = field(default_factory=dict)
    overlays: dict[str, gpd.GeoDataFrame] = field(default_factory=dict)
    reference_types: dict[str, str] = field(default_factory=dict)
    source_geometry_types: dict[str, SourceGeometryType] = field(default_factory=dict)
    simplified_geometry: gpd.GeoSeries | None = None
    metadata: dict = field(default_factory=dict)
    save_statistics: bool = False
    reprocess: bool = False
    step_index: int | None = None

    def get_crosswalks_by_type(self, entity_type: str) -> dict[str, gpd.GeoDataFrame]:
        """Return all crosswalks whose reference matches ``entity_type``."""
        return {
            rid: cw
            for rid, cw in self.crosswalks.items()
            if self.reference_types.get(rid) == entity_type
        }

    def get_references_by_type(self, entity_type: str) -> dict[str, gpd.GeoDataFrame]:
        """Return all reference GeoDataFrames matching ``entity_type``."""
        return {
            rid: ref
            for rid, ref in self.references.items()
            if self.reference_types.get(rid) == entity_type
        }


def _attribute_checkpoint_path(recipe, admin_id):
    """Cache path of an attribute recipe's mid-pipeline checkpoint."""
    from openplaces.recipe import get_output_path

    out = get_output_path(recipe, admin_id)
    return out.with_name(out.stem + '_checkpoint.parquet')


def _checkpoint_chain(recipe, pipeline, upto, admin_id):
    """Validity fingerprint for a checkpoint after step *upto*.

    The ordered config hashes of every step up to and including the
    checkpointed one, plus the size/mtime of every geospine output the
    covered steps load: the entity_recipe, the geospine a
    `load_geospine` step names under `links_recipe_id`, and the recipe a
    `link_entities_by_id` step links against (the building spine's
    footprint-to-building table reads the footprint geospine). A change to
    any covered step config or to a loaded input invalidates the
    checkpoint, a change to a later step does not. Until 2026-10-17 only
    the entity_recipe was stamped, so a footprint geospine rerun on its
    own left the building spine restoring its old parcel evidence.

    The chain also carries a hash of the package's Python source
    (`_code_stamp`): a step config can stay the same while the code it
    runs changes, and until 2026-10-29 a rerun after a code fix restored
    a checkpoint the old code had written unless someone deleted it by
    hand.
    """
    import hashlib
    import json as _json

    from openplaces.io.harmonizer.links import _fingerprint_safe_step
    from openplaces.recipe import get_output_path, get_recipe_by_id

    hashes = []
    for step_cfg in pipeline[: upto + 1]:
        safe = _fingerprint_safe_step(step_cfg)
        hashes.append(
            hashlib.sha256(
                _json.dumps(safe, sort_keys=True, default=str).encode()
            ).hexdigest()[:16]
        )
    upstream_ids = [recipe.get('entity_recipe')] + [
        step_cfg.get('links_recipe_id')
        for step_cfg in pipeline[: upto + 1]
        if isinstance(step_cfg, dict) and step_cfg.get('step') == 'load_geospine'
    ]
    # A link table written from another spine before the checkpoint
    # (the building spine's footprint-to-building table, read from the
    # footprint geospine since the building geospine owns its parcel
    # overlay) goes stale with that spine, so its output is stamped too.
    upstream_ids += [
        step_cfg.get('recipe_id')
        for step_cfg in pipeline[: upto + 1]
        if isinstance(step_cfg, dict) and step_cfg.get('step') == 'link_entities_by_id'
    ]
    sources = []
    for upstream_id in upstream_ids:
        if not upstream_id:
            continue
        try:
            upstream = get_recipe_by_id(str(upstream_id))
            path = get_output_path(upstream, admin_id)
            stat = path.stat()
            sources.append(
                {
                    'path': path.name,
                    'size': stat.st_size,
                    'mtime': round(stat.st_mtime, 3),
                }
            )
        except Exception:
            sources.append(None)
    return {'format': 3, 'steps': hashes, 'sources': sources, 'code': _code_stamp()}


@functools.cache
def _code_stamp() -> str:
    """Hash of every Python file in the openplaces package.

    The whole package rather than the modules a step lives in, because
    a step calls helpers across layers and no list of them would stay
    complete. Any code change therefore invalidates every checkpoint,
    which costs one full attribute rerun per unit and never a stale
    restore. Computed once per process.
    """
    import hashlib

    import openplaces

    root = Path(openplaces.__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob('*.py')):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _load_attribute_checkpoint(recipe, admin_id, chain, verbose=False):
    """Return ``(spine, handoff)`` when *chain* still validates, else None.

    *handoff* is the pipeline metadata the skipped steps would have put in
    ``state.metadata`` (see :func:`_handoff_metadata`); the caller applies
    it with :func:`_apply_handoff_metadata`. A checkpoint written before
    the handoff was stored yields an empty dict.
    """
    path = _attribute_checkpoint_path(recipe, admin_id)
    if not path.exists():
        return None
    loaded = _read_checkpoint(path, chain)
    if loaded is None:
        if verbose and path.exists():
            print('  Checkpoint stale; running the full pipeline.')
        return None
    spine, handoff = loaded
    if verbose:
        print(
            f'  Checkpoint: restored {len(spine):,d} rows after step '
            f'{len(chain["steps"])}; earlier steps skipped.'
        )
    return spine, handoff


def _read_checkpoint(path, chain):
    """Read a checkpoint parquet; None when unreadable or stale.

    Stale means *chain* differs, or a file the steps before the
    checkpoint wrote is missing or changed since (see
    `_save_attribute_checkpoint`).
    """
    import json as _json

    import geopandas as gpd
    import pyarrow.parquet as pq

    from openplaces.io.harmonizer.written import stamps_hold

    try:
        meta = pq.read_schema(path).metadata or {}
        stored = _json.loads(meta[b'openplaces:checkpoint'])
        writes = _json.loads(meta[CHECKPOINT_WRITES_KEY.encode()])
    except Exception:
        return None
    if stored != chain or not stamps_hold(writes):
        return None
    try:
        try:
            spine = gpd.read_parquet(path)
        except Exception:
            spine = pd.read_parquet(path)
    except Exception:
        return None
    # The handoff key is written on every save, as {} when there is
    # nothing to hand off. A footer without it predates the handoff
    # (before 2026-09-22) and is stale: restoring it would skip
    # resolve_spine and lose a parcel spine's index name, which is the
    # bug the handoff fixes. The full pipeline re-saves it in this format.
    raw = meta.get(HARMONIZE_METADATA_KEY.encode())
    if raw is None:
        return None
    try:
        handoff = _json.loads(raw)
    except Exception:
        return None
    return spine, handoff


def _save_attribute_checkpoint(
    recipe, admin_id, spine, chain, handoff=None, written=(), verbose=False
):
    """Persist *spine*, its validity *chain* and the *handoff* metadata.

    *written* are the files the steps up to the checkpoint wrote besides
    the output (link sidecars, link tables). A restore skips those
    steps, so it is refused when any of them is gone or changed since:
    Snakemake deletes a forced job's declared outputs before the job
    runs, and on 2026-10-29 a restored US-FL-PA building spine left the
    footprint-to-building link table deleted and failed the wave.

    The checkpoint restores the frame after step N and skips every step
    before it, including ``resolve_spine``, which renames a parcel spine's
    index to a working name and records the original in
    ``state.metadata['spine_index_name']`` for the save step to restore.
    Until 2026-09-22 the checkpoint carried only the frame, so a restored
    parcel spine shipped under the working name with no ``parcel_id``
    column and curate refused it. The metadata rides in the footer under
    the same key the output parquet uses, in the same shape.
    """
    path = _attribute_checkpoint_path(recipe, admin_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_checkpoint(path, spine, chain, handoff, written)
        if verbose:
            print(f'  Checkpoint saved: {path.name}')
    except Exception as exc:
        warnings.warn(f'Could not save attribute checkpoint: {exc}')


def _write_checkpoint(path, spine, chain, handoff=None, written=()):
    """Write *spine* to *path* with *chain*, *handoff* and the stamps of
    the *written* files in the footer."""
    import json as _json

    import pyarrow.parquet as pq

    from openplaces.io import to_parquet
    from openplaces.io.harmonizer.written import file_stamps

    to_parquet(coerce_mixed_object_columns(spine.copy()), path)
    table = pq.read_table(path)
    meta = dict(table.schema.metadata or {})
    meta[b'openplaces:checkpoint'] = _json.dumps(chain).encode()
    # Always present, so a reader can tell "nothing to hand off" from a
    # checkpoint written before the handoff existed (see _read_checkpoint).
    meta[HARMONIZE_METADATA_KEY.encode()] = _json.dumps(handoff or {}).encode()
    # Always present too: a footer without it predates the stamps
    # (2026-10-29) and cannot show its side files survived.
    meta[CHECKPOINT_WRITES_KEY.encode()] = _json.dumps(file_stamps(written)).encode()
    pq.write_table(table.replace_schema_metadata(meta), path)


def _handoff_metadata(state) -> dict:
    """The JSON-able pipeline metadata a later stage has to be given back.

    ``spine_index_name`` is what the save step renames the index to;
    ``spine_source_recipe_ids`` and ``spine_keep_columns`` are what
    ``link_by_id(auto_discover=True)`` needs to keep per-geometry
    keep_columns from being pooled. Written to the output parquet's footer
    for the attribute-only successor recipe (see ``load_geospine``) and to
    the checkpoint's footer for a resumed run of the same recipe.
    """
    handoff = {}
    if state.metadata.get('spine_index_name') is not None:
        handoff['spine_index_name'] = state.metadata['spine_index_name']
    for key in ('spine_source_recipe_ids', 'spine_keep_columns'):
        if state.metadata.get(key):
            handoff[key] = sorted(state.metadata[key])
    return handoff


def _apply_handoff_metadata(state, handoff: dict) -> None:
    """Put a stored handoff back into ``state.metadata``.

    Mirrors ``load._restore_handoff_metadata``, which reads the same shape
    from a geospine output's footer; kept separate so ``load`` need not
    import this package's root at module import time.
    """
    if not handoff:
        return
    if handoff.get('spine_index_name') is not None:
        state.metadata['spine_index_name'] = handoff['spine_index_name']
    for key in ('spine_source_recipe_ids', 'spine_keep_columns'):
        if handoff.get(key):
            state.metadata[key] = set(handoff[key])


_SAINT = re.compile(r'\bSAINT\b')


def normalize_admin_name(names: pd.Series) -> pd.Series:
    """Fold an admin unit's name to the form two sources can agree on.

    Case, surrounding space, punctuation and the Saint/St spelling, and
    nothing else. Two sources naming one county rarely punctuate it the
    same way: Wisconsin's parcel layer writes `ST CROIX` where the admin
    spine registers `St. Croix`, and a comparison that folds only case
    and whitespace calls those different. That is not a cosmetic
    difference where a name is used as a key, see
    :func:`restrict_to_admin_by_name`.

    The unit's *type* word is deliberately left in place, because at
    county level it distinguishes real units (Maryland registers both
    `Baltimore` and `Baltimore city`). A caller that needs it removed,
    as a municipality name does, strips it before calling.
    """
    text = names.astype('string').str.strip().str.upper()
    text = text.str.replace(_SAINT, 'ST', regex=True)
    return text.str.replace(r'[^A-Z0-9]', '', regex=True)


def restrict_to_admin_by_name(df, recipe_id: str, admin_id: AdminId):
    """Narrow an over-broad source to *admin_id* by its admin-name column.

    `get_entities` cannot narrow a non-spatial source to *admin_id* when
    the source has no matching admin-id column of its own (e.g. a statewide
    transaction table with only a free-text county name column, no
    `admin3_id`). It raises then, unless the caller passes
    `unnarrowable='whole'`, as the callers of this function do: it
    returns the whole file and records the units it could not narrow to
    in `df.attrs['openplaces_unnarrowed']`, and this function narrows by
    name. Used by `union_spine_sources`, `link_by_id`,
    `record_link_method`, `link_address_ranges` and `append_last_sales`.

    When *df* carries an `admin{level}_name` column and its own recipe is
    scoped coarser than *admin_id*, filter locally by matching that column
    (case/whitespace-insensitively) against *admin_id*'s registered name. A
    no-op when no such column exists and the read was narrowed, or the
    source is already scoped at or finer than *admin_id*.

    Raises
    ------
    openplaces.io.readers.UnnarrowableSourceError
        When *df* is a whole coarser file its read could not narrow to
        *admin_id* and it has no `admin{level}_name` column either.
    """
    if not isinstance(admin_id, AdminId):
        admin_id = AdminId(admin_id)
    level = admin_id.get_level()
    name_col = f'admin{level}_name'
    if name_col not in df.columns:
        unnarrowed = df.attrs.get(UNNARROWED_ATTR)
        if unnarrowed and len(df):
            raise unnarrowable_error(
                unnarrowed['recipe_id'],
                unnarrowed['admin_ids'],
                unnarrowed['save_level'],
            )
        return df
    source_admin_id = get_recipe_by_id(recipe_id)['admin_id']
    if not isinstance(source_admin_id, AdminId):
        source_admin_id = AdminId(source_admin_id)
    if source_admin_id.get_level() >= level:
        return df
    target = get_admin(admin_id, level)
    if target.empty:
        return df
    target_name = normalize_admin_name(pd.Series([target['name'].iloc[0]])).iloc[0]
    match = normalize_admin_name(df[name_col]) == target_name
    if not bool(match.any()) and len(df):
        # Every row dropped is indistinguishable downstream from a
        # reference that genuinely does not cover this unit: link_by_id
        # reports 0 matched and the run looks like missing data. It cost
        # St Croix County WI its whole parcel reference (53,070 rows) on
        # a single period, found only because one county in 72 linked
        # nothing.
        warnings.warn(
            f'restrict_to_admin_by_name: no row of {recipe_id} names '
            f'{admin_id} ({target_name!r}); dropping all {len(df):,d} rows. '
            f'Check the {name_col!r} spelling against the admin spine.',
            stacklevel=2,
        )
    return df[match]


def _ensure_object_source_column(df, column: str) -> None:
    """Ensure ``column`` exists on *df* and can hold string tokens.

    Creates it as an all-missing object column if absent; casts an existing
    Categorical or numeric column (e.g. an all-NaN float64 column a prior
    join left behind without ever populating it) to object first, since a
    numeric/categorical dtype can't hold an arbitrary source-id string.
    """
    if column not in df.columns:
        df[column] = pd.Series(pd.NA, index=df.index, dtype=object)
    elif isinstance(
        df[column].dtype, pd.CategoricalDtype
    ) or pd.api.types.is_numeric_dtype(df[column].dtype):
        df[column] = df[column].astype(object)


def _record_source(df, column: str, mask, token: str) -> None:
    """Set the ``{column}_source`` sidecar to *token* for the *mask* rows.

    Harmonize-stage peer of
    :func:`openplaces.io.curator.provenance.record_source` -- this package
    may not import from ``io.curator`` (a later pipeline stage), so this is
    a shared, independent copy for :mod:`spine` and :mod:`links` (mirroring
    how :mod:`addresses` already inlines its own private copy of the same
    idiom for the identical layering reason). *mask* may be a boolean
    Series aligned to *df*'s index.
    """
    side = f'{column}{_PROVENANCE_SUFFIX}'
    _ensure_object_source_column(df, side)
    df.loc[mask, side] = token


def _record_sources(df, column: str, tokens, mask=None) -> None:
    """Set ``{column}_source`` from a per-row *tokens* series.

    The row-varying counterpart of :func:`_record_source`, and the
    harmonize-stage peer of
    :func:`openplaces.io.curator.provenance.record_sources` (same
    layering reason as above: this package may not import from
    ``io.curator``).

    It exists so a join can say where a value **originally** came from
    rather than which table it was read out of. Stamping one token per
    step names the immediate hop, so a value taken from a parcel spine
    reads `spine` and the county source that actually supplied it is
    lost: useless to `io.redaction.withhold`, which withholds a
    restricted source's values per cell by matching that name. Carrying
    the reference's own sidecar through the join keeps the original.

    A row whose token is missing is left untouched, so a reference with
    partial provenance never blanks what an earlier step recorded.
    """
    side = f'{column}{_PROVENANCE_SUFFIX}'
    _ensure_object_source_column(df, side)
    tokens = pd.Series(tokens, index=df.index).astype(object)
    write = tokens.notna()
    if mask is not None:
        write &= pd.Series(mask, index=df.index).fillna(False).astype(bool)
    if write.any():
        df.loc[write, side] = tokens[write]


class LabelRules(NamedTuple):
    """How a source recipe asks its value columns' labels to read.

    Parameters
    ----------
    basis_inferred : tuple of str
        Columns the recipe lists under `basis_inferred` (ruling M42),
        in its order: their basis is inferred, and each label says so
        (`wiscedu (basis inferred)`).
    derived : dict of str to str
        Columns the recipe lists under `derived_columns`, each with the
        imputation method that derives it from the row's own stated
        values (`imputed from assessment ratio (wiscedu)`).
    derived_where : dict of str to list
        For a derived column the recipe derives on some rows only, the
        row condition that picks those rows, in the `copy_where` form
        (a list of conditions that must all hold). A column absent
        here is derived on every row.
    """

    basis_inferred: tuple = ()
    derived: dict = {}
    derived_where: dict = {}

    @property
    def columns(self) -> list[str]:
        """Every column the rules mark, in recipe order, each once."""
        return list(dict.fromkeys([*self.basis_inferred, *self.derived]))


def _read_label_rules(recipe) -> LabelRules:
    """Return the label rules of a source recipe, given as an id or a dict.

    A recipe id that does not load gives no rules: its reader reports
    that. An unknown method under `derived_columns` raises
    (:func:`openplaces.core.provenance.check_imputation_method`).

    A `derived_columns` entry is a method name, or a mapping with
    `method` and `where` for a column derived on some rows only (Florida
    states market land on most rows and derives it on rows with
    classified-use land). `where` takes the `copy_where` conditions and
    is evaluated on the columns the harmonized source still holds.
    """
    if isinstance(recipe, str):
        try:
            recipe = get_recipe_by_id(recipe)
        except (OSError, ValueError, KeyError):
            return LabelRules()
    if recipe is None or not hasattr(recipe, 'get'):
        return LabelRules()
    inferred = recipe.get('basis_inferred') or ()
    if isinstance(inferred, str):
        inferred = (inferred,)
    derived = recipe.get('derived_columns') or {}
    if isinstance(derived, list):
        # A list of one-key mappings reads as one mapping.
        derived = {
            k: v
            for entry in derived
            if isinstance(entry, dict)
            for k, v in entry.items()
        }
    methods, where = {}, {}
    for column, entry in dict(derived).items():
        if isinstance(entry, dict):
            if entry.get('where'):
                condition = entry['where']
                where[str(column)] = (
                    condition if isinstance(condition, list) else [condition]
                )
            entry = entry.get('method')
        methods[str(column)] = check_imputation_method(entry)
    return LabelRules(
        tuple(dict.fromkeys(str(column) for column in inferred)),
        methods,
        where,
    )


def select_derived_rows(rules: LabelRules, column: str, frame) -> pd.Series | None:
    """Return the rows of *frame* on which *rules* derive *column*.

    None where the recipe derives the column on every row, or does not
    derive it. A row whose condition column is missing, or a frame
    without that column, is not derived: a label claims a derivation
    only where the row shows it.
    """
    condition = rules.derived_where.get(column)
    if condition is None or column not in rules.derived:
        return None
    return _match_where(frame, condition, silent=True)


def _mark_source_label(rules: LabelRules, column: str, label, frame=None):
    """Return a source's label for one of its columns, as its recipe asks.

    The one place harmonize applies a source recipe's `basis_inferred`
    and `derived_columns` to the labels it stamps, so every writer
    (`resolve_spine`, `union_spine_sources`, `link_by_id`) marks a
    column the same way. A derived column's label reads as a filled
    cell's, with the method the recipe names and the observed label
    as its route (`imputed from account total (wiscedu)`); a column
    whose basis is inferred carries `basis inferred` in its bracket.
    Only labels change; the values are the source's.

    Parameters
    ----------
    rules : LabelRules
        From :func:`_read_label_rules`.
    column : str
        The column as the source recipe names it.
    label : str, pandas.Series or None
        The label to stamp, or one per row; missing labels and
        `not_on_roll` stay as they are.
    frame : pandas.DataFrame, optional
        The source rows the labels are for, holding the columns of a
        row condition under `derived_columns`
        (:func:`select_derived_rows`). Without it a column derived on
        some rows only keeps its observed label.

    Returns
    -------
    str, pandas.Series or None
        Of the same kind as *label*; a Series on *frame*'s index where
        the column is derived on some rows only.
    """
    method = rules.derived.get(column)
    inferred = column in rules.basis_inferred
    if method is None and not inferred:
        return label
    conditional = column in rules.derived_where

    def mark(text, derived=True):
        if text is None or (not isinstance(text, str) and pd.isna(text)):
            return text
        if not str(text) or text == NOT_ON_ROLL:
            return text
        text = str(text)
        if method is not None and derived:
            text = mark_imputed(text, method)
        return mark_basis_inferred(text) if inferred else text

    if conditional:
        if frame is None:
            return _mark_labels(label, lambda value: mark(value, derived=False))
        rows = select_derived_rows(rules, column, frame)
        if isinstance(label, pd.Series):
            labels = label.reindex(frame.index).astype(object)
        else:
            labels = pd.Series(label, index=frame.index, dtype=object)
        return _mark_labels(labels, mark).where(
            rows, _mark_labels(labels, lambda value: mark(value, derived=False))
        )
    return _mark_labels(label, mark)


def _mark_labels(label, mark):
    """Apply *mark* to a label, or to each distinct label of a Series."""
    if isinstance(label, pd.Series):
        labels = label.astype(object)
        lookup = {value: mark(value) for value in labels.dropna().unique()}
        return labels.map(lambda value: lookup.get(value, value))
    return mark(label)


def _rename_right_index(
    gdf: pd.DataFrame,
    right_index_name: str | None,
    target: str,
) -> pd.DataFrame:
    """Rename the right-index column added by ``gpd.sjoin`` to *target*.

    geopandas names the right-index column ``'{name}_right'`` when there is a
    column-name conflict, ``'{name}'`` when there is no conflict (geopandas
    1.x), and ``'index_right'`` when the right index has no name.  This helper
    handles all three conventions. Shared by :mod:`links` and :mod:`spine`.
    """
    candidates = (
        [f'{right_index_name}_right', right_index_name, 'index_right']
        if right_index_name
        else ['index_right']
    )
    for col in candidates:
        if col in gdf.columns:
            return gdf.rename(columns={col: target})
    return gdf


#: Maps step name strings (as used in recipe ``pipeline`` sections) to the
#: callable that implements that step.
_STEP_REGISTRY: dict[str, Callable] = {}

#: Maps step name -> 'geometry' | 'attributes'. Geometry-phase steps mutate
#: spine rows/geometry or run spatial joins; their configs are part of the
#: link-sidecar fingerprint (a changed spine threshold must invalidate the
#: persisted overlay), and they are the steps a geospine recipe hosts under
#: the geometry/attribute recipe split. Attribute-phase steps only read or
#: annotate -- changing them never requires geometry rework.
_STEP_PHASES: dict[str, str] = {}

# ``@_register('name', phase='geometry')`` fills both dicts; the step
# submodules are imported by ``_load_steps`` when a step is first
# dispatched (see ``io.steps``).
_register = make_register(_STEP_REGISTRY, _STEP_PHASES)
_load_top_level_steps = make_loader(__name__, __path__)


def _load_steps() -> None:
    """Import every step module once: the top-level modules and the
    `attributes` and `links` sub-packages, which the shared loader skips
    by design (it keeps the enricher's detectors out of the import) and
    whose package files import their own modules."""
    _load_top_level_steps()
    from openplaces.io.harmonizer import attributes, links  # noqa: F401


def _missing_link_sidecars(recipe, admin_id) -> list[Path]:
    """Link sidecars this recipe owes for `admin_id` but has not written.

    A geospine's contract is its spine *plus* one sidecar per
    `link_to_reference` join, and only the spine is checked before
    skipping. The two come apart whenever a run wrote the spine while an
    upstream ingest was failing: the spine exists, so the next run skips,
    and the attribute recipe fails with "missing or stale link sidecar"
    naming a geospine that looks finished. Treating a missing sidecar as
    "not done" closes that gap, so a repaired upstream is picked up
    without anyone having to reach for `reprocess`.

    A reference with no output of its own is *not* owed a sidecar. The
    linking step reads it with `missing='warn'` and writes nothing, so
    demanding one would re-run the geometry phase on every single pass
    for as long as that upstream stays unbuilt -- turning a warning into
    a permanent rebuild.
    """
    from openplaces.geo.link import get_entity_link_path
    from openplaces.io.harmonizer.links import _resolve_reference_recipe

    def _reference_is_built(reference_id) -> bool:
        try:
            reference = get_recipe_by_id(reference_id)
            return get_output_path(reference, admin_id).exists()
        except Exception:  # noqa: BLE001 - unresolvable is "not built"
            return False

    # The pipeline the unit runs, patches included: a sidecar of a link
    # step a county's patch removed is owed by no run.
    if admin_id is not None:
        recipe, _ = apply_recipe_patches(recipe, admin_id)
    owed: list[Path] = []
    for step in recipe.get('pipeline') or []:
        if not isinstance(step, dict):
            continue
        if step.get('step') == 'link_to_reference':
            if step.get('save_link') is False:
                continue
        elif not step.get('save_link'):
            continue
        try:
            reference_id, _ = _resolve_reference_recipe(
                step.get('recipe_id'), step.get('entity_type'), admin_id
            )
        except Exception:  # noqa: BLE001 - an unresolvable reference is
            continue  # the linking step's error to raise, not ours
        if reference_id is None or not _reference_is_built(reference_id):
            continue
        path = get_entity_link_path(recipe['recipe_id'], reference_id, admin_id)
        if not path.exists():
            owed.append(path)
    return owed


class Harmonizer:
    """Recipe-driven harmonization via a composable step pipeline.

    Reads the ``pipeline`` list from the recipe and executes each declared
    step in order, passing a shared :class:`HarmonizeState` between them.
    All configuration (thresholds, sources, enrichment) lives in the recipe —
    there are no entity-type-specific subclasses.

    For recipes with ``process_by.admin_level > 0``, harmonization runs once
    per admin unit.  For recipes with ``process_by.admin_level == 0``
    (e.g., global admin geometry), harmonization runs once globally.

    Parameters
    ----------
    recipe : str or dict
        Harmonization recipe ID string or pre-loaded dict.
    admin_ids : str, list, or None
        Admin IDs to harmonize.  IDs coarser than ``process_by.admin_level``
        are automatically expanded to matching children.  ``None`` processes
        all children of the recipe's ``admin_id`` at the process level.
    verbose : bool
        Print progress messages.
    audit_steps : bool
        Hash every spine column after each step and report what a step
        changed outside its declared writes (`io.steps.StepAudit`). The
        report is kept on `step_audit` and written beside the unit's
        timer file. Off by default, and then free.
    """

    # Class defaults, so an instance built without __init__ runs as
    # before: audit mode off, no report.
    audit_steps = False
    step_audit = None

    def __init__(
        self,
        recipe: str | dict,
        admin_ids: str | list | None = None,
        verbose: bool = False,
        save_statistics: bool = False,
        audit_steps: bool = False,
    ):
        self.audit_steps = audit_steps
        self.step_audit = None
        if isinstance(recipe, str):
            recipe = get_recipe_by_id(recipe)
        if recipe is None:
            raise ValueError(
                '`recipe` must be a recipe dict or a valid recipe ID string.'
            )
        stage = recipe.get('stage', 'ingest')
        if stage != 'harmonize':
            raise ValueError(
                f"Recipe stage is '{stage}', expected 'harmonize'. "
                'Pass a harmonization recipe, not an ingest recipe.'
            )
        self.recipe = recipe
        self.verbose = verbose
        self.save_statistics = save_statistics or bool(
            recipe.get('save_statistics', False)
        )
        self._timer = None

        process_level = self._process_level
        if process_level == 0:
            self.admin_ids: list[str] = []
            return

        recipe_admin_id = recipe['admin_id']
        if admin_ids is None:
            self.admin_ids = get_admin_ids(process_level, admin_id=recipe_admin_id)
        else:
            if isinstance(admin_ids, str | AdminId):
                admin_ids = [admin_ids]
            expanded: list[str] = []
            for aid in admin_ids:
                aid = AdminId(aid) if not isinstance(aid, AdminId) else aid
                if aid.get_level() < process_level:
                    expanded += get_admin_ids(process_level, admin_id=aid)
                elif aid.get_level() == process_level:
                    expanded.append(str(aid))
                else:
                    raise ValueError(
                        f'admin_id {aid} is at level {aid.get_level()}, '
                        f'which is deeper than process_level {process_level}.'
                    )
            self.admin_ids = expanded

        invalid = [
            a
            for a in self.admin_ids
            if not recipe_admin_id.is_parent_or_equal_of(AdminId(a))
        ]
        if invalid:
            raise ValueError(
                f'Admin IDs are not children of recipe admin_id '
                f'({recipe_admin_id}): {invalid}'
            )

    @property
    def _process_level(self) -> int:
        process_by = self.recipe.get('process_by') or {}
        level = process_by.get('admin_level')
        if level is not None:
            return level
        admin_id = self.recipe.get('admin_id')
        if admin_id is None:
            return 0
        return admin_id.get_level()

    def harmonize(self, reprocess: bool = False, cleanup: str | None = None) -> None:
        """Run harmonization for all configured admin IDs.

        Parameters
        ----------
        reprocess : bool
            If ``False`` (default), skip admin IDs whose output file already
            exists.
        cleanup : str, optional
            ``'consumed'`` deletes this recipe's direct inputs after each
            admin unit finishes, iff every consumer in the recipe tree is
            complete (see
            :func:`~openplaces.io.cleanup.cleanup_consumed_inputs`).
        """
        if cleanup not in (None, 'consumed'):
            raise ValueError(f"Unknown cleanup mode: {cleanup!r} (use 'consumed').")
        if self._process_level == 0:
            self._run_global(reprocess=reprocess)
        else:
            for admin_id_str in self.admin_ids:
                admin_id = AdminId(admin_id_str)
                out_path = get_output_path(self.recipe, admin_id)
                if not reprocess and (
                    out_path.exists() or receipt_justifies_skip(self.recipe, admin_id)
                ):
                    missing = _missing_link_sidecars(self.recipe, admin_id)
                    if not missing:
                        if self.verbose:
                            print(f'[skip] {admin_id}: output exists.')
                        continue
                    if self.verbose:
                        print(
                            f'[rerun] {admin_id}: output exists but '
                            f'{len(missing)} link sidecar(s) are missing '
                            f'({missing[0].name}).'
                        )
                if reprocess:
                    # A rerun supersedes this output's receipt and its
                    # inputs' receipts, which name it as a consumer
                    discard_receipt(out_path)
                    discard_input_receipts(self.recipe, admin_id)
                if self.verbose:
                    print(f'[harmonize] {admin_id}')
                self._timer = get_timer(
                    'Harmonizer',
                    admin_id=str(admin_id),
                    verbose=self.verbose,
                    overwrite=True,
                )
                self._harmonize_one(admin_id, reprocess=reprocess)
                self._timer.finish()
                if cleanup == 'consumed':
                    cleanup_consumed_inputs(self.recipe, admin_id, verbose=self.verbose)
                release_unused_memory()

    def _run_global(self, reprocess: bool = False) -> None:
        """Run a single global harmonization (process_level == 0)."""
        admin_level = self.recipe.get('admin_level', '')
        label = f'admin{admin_level}' if admin_level else 'global'
        out_path = get_output_path(self.recipe, admin_id=None)
        if not reprocess and (
            out_path.exists() or receipt_justifies_skip(self.recipe, None)
        ):
            if self.verbose:
                print(f'[skip] {label}: output exists.')
            return
        if reprocess:
            discard_receipt(out_path)
            discard_input_receipts(self.recipe, None)
        if self.verbose:
            print(f'[harmonize] {label}')
        self._timer = get_timer(
            'Harmonizer',
            admin_id=label,
            verbose=self.verbose,
            overwrite=True,
        )
        self._harmonize_one(None, reprocess=reprocess)
        self._timer.finish()

    def _harmonize_one(self, admin_id: AdminId | None, reprocess: bool = False) -> None:
        """Build a :class:`HarmonizeState` and execute the recipe pipeline."""
        # The recipe as this unit runs it: a county's or state's patch
        # recipe amends the pipeline here, once per unit. The checkpoint
        # chain and the link fingerprints read the patched pipeline, so
        # a changed patch invalidates that unit's checkpoint and sidecars
        # and no other unit's.
        recipe, applied_patches = apply_recipe_patches(self.recipe, admin_id)
        pipeline = recipe.get('pipeline')
        if not pipeline:
            warnings.warn(
                f"Recipe has no 'pipeline' section; nothing to do for {admin_id}."
            )
            return

        state = HarmonizeState(
            recipe=recipe,
            admin_id=admin_id,
            verbose=self.verbose,
            timer=self._timer,
            save_statistics=self.save_statistics,
            reprocess=reprocess,
        )
        if applied_patches:
            state.metadata['recipe_patches'] = list(applied_patches)

        # A pipeline step marked 'checkpoint: true' persists the spine
        # after it runs; a later rerun whose config chain up to that
        # step (and the loaded entity_recipe output) is unchanged
        # restores it and runs only the remaining steps. One checkpoint
        # per recipe, placed by the recipe author after the expensive
        # reconcile block: profiling (Nueces, 2026-08-25) puts the
        # load-plus-reconcile prefix at about two-thirds of an
        # attribute rerun. Delete the '_checkpoint.parquet' beside the
        # output to force a full rerun. The chain does not cover code,
        # so a rerun after a code change restores what the old code
        # computed; `reprocess` (run_stage --reprocess) runs every step
        # and writes a fresh checkpoint.
        checkpoint_index = next(
            (
                i
                for i, s in enumerate(pipeline)
                if isinstance(s, dict) and s.get('checkpoint')
            ),
            None,
        )
        resume_from = 0
        if checkpoint_index is not None:
            chain = _checkpoint_chain(recipe, pipeline, checkpoint_index, admin_id)
            restored = (
                None
                if reprocess
                else _load_attribute_checkpoint(
                    recipe, admin_id, chain, verbose=self.verbose
                )
            )
            if restored is not None:
                state.spine, handoff = restored
                # The skipped steps set this metadata; without it the save
                # step below cannot restore a parcel spine's index name.
                _apply_handoff_metadata(state, handoff)
                resume_from = checkpoint_index + 1

        recipe_id = self.recipe.get('recipe_id', 'recipe')
        # Every later step aligns on the entity id, so check it once, as
        # soon as a spine exists (resolve_spine, load_geospine, or a
        # restored checkpoint). Repeated labels are refused here rather
        # than surfacing as a reindex error inside some later step.
        spine_checked = False
        if state.spine is not None:
            require_unique_index(
                state.spine, f'harmonize {recipe_id} for {admin_id} (checkpoint)'
            )
            spine_checked = True
        audit = None
        if self.audit_steps:
            audit = StepAudit('Harmonizer', recipe_id, admin_id, {'spine': state.spine})
        # The spine is built by the first steps, so there is no count
        # read before them unless a checkpoint was restored.
        trail = RowTrail('harmonize')
        if state.spine is not None:
            trail.after(f'checkpoint after step {resume_from - 1:02d}', state.spine)

        # The journal collects the side files the steps write, so the
        # checkpoint can stamp those of the steps a restore would skip.
        with journal_writes() as written:
            for step_index, step_cfg in enumerate(pipeline):
                if step_index < resume_from:
                    continue
                state.step_index = step_index
                step_name = step_cfg.get('step')
                if not step_name:
                    raise ValueError(
                        f"Pipeline entry is missing the 'step' key: {step_cfg!r}"
                    )
                # A retired name runs its replacement, with a warning,
                # and the timer and audit carry the current name.
                step_name, fn = find_step(_STEP_REGISTRY, _load_steps, step_name)
                if fn is None:
                    raise ValueError(
                        f"Unknown pipeline step: '{step_name}'. "
                        f'Registered steps: {", ".join(sorted(_STEP_REGISTRY))}.'
                    )
                params = {
                    k: v for k, v in step_cfg.items() if k not in ('step', 'checkpoint')
                }
                state = fn(state, **params)
                if audit is not None:
                    audit.after_step(
                        step_index, step_name, fn, params, {'spine': state.spine}
                    )
                # One mark per recipe step, so a step's time is never
                # folded into the next label a step happens to set
                # itself. Marks a step sets inside itself still split
                # its own work. Each mark carries the rows the step
                # left (io.steps.RowTrail).
                step_label = f'step {step_index:02d} {step_name}'
                rows = trail.after(step_label, state.spine)
                if state.timer:
                    state.timer.mark(step_label, rows=rows)
                if state.spine is None and state.metadata.get(NOTHING_TO_BUILD_KEY):
                    break
                if not spine_checked and state.spine is not None:
                    require_unique_index(
                        state.spine,
                        f'harmonize {recipe_id} for {admin_id} after {step_name}',
                    )
                    spine_checked = True
                if step_index == checkpoint_index and resume_from == 0:
                    _save_attribute_checkpoint(
                        self.recipe,
                        admin_id,
                        state.spine,
                        chain,
                        handoff=_handoff_metadata(state),
                        written=list(written),
                        verbose=self.verbose,
                    )

        if audit is not None:
            self.step_audit = audit.finish()
        # A spine without rows leaves a marker with the reason its
        # inputs gave. A spine restored from a checkpoint has no record
        # of its reads, so one without rows is saved as before.
        built_here = resume_from == 0
        if state.spine is None or (built_here and not len(state.spine)):
            from openplaces.io.harmonizer.source_outputs import (
                UnexplainedEmptySpineError,
                choose_empty_reason,
            )

            chosen = choose_empty_reason(
                state, state.metadata.get(NOTHING_TO_BUILD_KEY)
            )
            if chosen is not None:
                self._save_empty_spine(
                    admin_id,
                    *chosen,
                    run_record=trail.record(recipe_id, admin_id, recipe),
                )
                return
            if state.spine is None:
                raise UnexplainedEmptySpineError(
                    f'harmonize {recipe_id} for {admin_id}: sources held rows '
                    'for the unit and no spine was built.'
                )

        # Restore the spine's original index name if resolve_spine renamed it to
        # avoid the spatial-overlay 'parcel_id' reference-level clash.
        restore_name = state.metadata.get('spine_index_name')
        if restore_name is not None and state.spine.index.name != restore_name:
            state.spine.index = state.spine.index.rename(restore_name)

        out_path = get_output_path(self.recipe, admin_id)
        # A source column can be pure numeric in one merged/linked reference
        # (e.g. an all-numeric-looking parcel PIN inferred as float64) and
        # genuine string in another; concatenation then yields a mixed
        # object column pyarrow cannot serialize. Same defensive cast used
        # at ingest save and partition aggregation.
        state.spine = coerce_mixed_object_columns(state.spine)

        # Persist the pipeline metadata a successor attribute-only recipe
        # needs (see load_geospine): in-memory state.metadata does not
        # survive the geometry/attribute recipe split, so the small,
        # JSON-able keys ride in the attribute parquet's footer.
        handoff = _handoff_metadata(state)
        file_metadata = {}
        if handoff:
            file_metadata[HARMONIZE_METADATA_KEY] = json.dumps(handoff)
        # Which patches shaped this unit's pipeline, as the curator
        # records them, so a reader can tell which county rules shaped
        # this output.
        if state.metadata.get('recipe_patches'):
            file_metadata[RECIPE_PATCHES_METADATA_KEY] = json.dumps(
                state.metadata['recipe_patches']
            )
        file_metadata = file_metadata or None

        # An attribute-only recipe (save_to: geometry: false) writes a plain
        # table; its geometry lives with the entity_recipe predecessor and
        # is resolved by readers through that chain -- never duplicated.
        # Stale sidecars from a pre-split run are deleted, not just ignored:
        # a direct-parquet reader (e.g. qgis/load_joined_parquet) would
        # otherwise join the fresh attribute file's _join_id against the
        # stale sidecar's unrelated ids and get silently wrong geometry.
        if not saves_geometry(self.recipe):
            state.spine = pd.DataFrame(
                state.spine.drop(columns='geometry', errors='ignore')
            )
            for suffix in ('_geo', '_geo_simplified'):
                stale = out_path.with_stem(out_path.stem + suffix)
                stale.unlink(missing_ok=True)
        save_parquet(
            state.spine,
            out_path,
            simplified_geometry=state.simplified_geometry,
            file_metadata=file_metadata,
            run_record=trail.record(recipe_id, admin_id, recipe),
        )

    def _save_empty_spine(self, admin_id, reason, detail, run_record=None):
        """Leave a marker saying why this admin unit has no spine.

        A recipe can legitimately resolve no spine in a unit:
        US_property-spine-2026 has sources in 4 of the 86 CHEER counties.
        Writing nothing at all made that indistinguishable from a failed
        job, because an orchestrator demands the declared output and
        fails the graph, and everything downstream of it, on a job that
        exited 0. A table without rows recorded the answer but not why,
        so a spine built from a source that was never ingested read the
        same as one with nothing to build from. The marker
        (`ingester.empty_outputs.write_empty_marker`) has no column and
        no row and holds the reason (`source_outputs.choose_empty_reason`).

        Parameters
        ----------
        admin_id : AdminId
            The unit whose pipeline produced no spine.
        reason, detail : str
            Why, as `readers.empty_reason` reports it, and a short text.
        run_record : dict, optional
            The stage's run record.
        """
        from openplaces.io.ingester.empty_outputs import write_empty_marker

        warnings.warn(
            f'Pipeline for {admin_id} produced no spine ({reason}); left a marker.'
        )
        write_empty_marker(
            get_output_path(self.recipe, admin_id), reason, detail, run_record
        )

    def show_random_entity(self):
        """Plot a random entity from the first configured admin unit.

        Delegates to :func:`openplaces.viz.maps.show_random_entity`.
        """
        from openplaces.viz.maps import show_random_entity

        admin_id = self.admin_ids[0] if self.admin_ids else None
        return show_random_entity(self.recipe, admin_id)


def harmonize(
    recipe: str | dict,
    admin_ids: str | list | None = None,
    reprocess: bool = False,
    verbose: bool = False,
    save_statistics: bool = False,
    cleanup: str | None = None,
    audit_steps: bool = False,
) -> None:
    """Instantiate and run harmonization for *recipe*.

    Convenience wrapper around ``Harmonizer(recipe, ...).harmonize()``.

    Parameters
    ----------
    recipe : str or dict
        Recipe ID string or loaded recipe dict.
    admin_ids : str, list, or None
        Admin IDs to process.
    reprocess : bool
        If True, re-run even if output already exists.
    verbose : bool
        Print progress messages.
    save_statistics : bool
        If True (or the recipe sets ``save_statistics: true``), write diagnostic
        tables (e.g. the parcel-NSI occupancy linkage) to the cache without
        changing the harmonized output.
    cleanup : str, optional
        ``'consumed'`` deletes this recipe's direct inputs after each admin
        unit finishes, iff every consumer in the recipe tree is complete.
    audit_steps : bool
        Run in audit mode (see `Harmonizer`): each unit's report is
        written beside its timer file.
    """
    Harmonizer(
        recipe,
        admin_ids=admin_ids,
        verbose=verbose,
        save_statistics=save_statistics,
        audit_steps=audit_steps,
    ).harmonize(reprocess=reprocess, cleanup=cleanup)


__all__ = [
    'HARMONIZE_METADATA_KEY',
    'Harmonizer',
    'HarmonizeState',
    'SourceGeometryType',
    'harmonize',
    '_STEP_REGISTRY',
    '_STEP_PHASES',
    '_register',
    '_record_source',
    'LabelRules',
    '_read_label_rules',
    '_mark_source_label',
    '_ensure_object_source_column',
    '_rename_right_index',
]
