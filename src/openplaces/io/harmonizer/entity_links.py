"""Harmonize step writing id-based n:m link tables between entities.

A property reaches its parcel through one key column today
(parcel_id_local on the property row), and one column holds one parcel.
Three measured cases do not fit: several properties on one lot whose
units carry their own account keys, one property on several lots (260
accounts in Galveston County TX), and later a deed conveying several
parcels. A link table holds all three; a key column holds none of them.

The spatial joins already persist n:m link sidecars
(links.link_to_reference, geo.link.get_entity_link_path). This module
adds the same kind of table for a relationship found by ids instead of
by an overlay, at the same canonical path, so a reader needs one
mechanism for both.

Why exact keys and a fixed label, and nothing more: a link row records
which rule found the pair (link_method). It is not a strength score,
nothing is tuned from the links made, and no later pass removes a link
an earlier one wrote. Those three absences are deliberate and should
stay that way.
"""

from __future__ import annotations

import json
import warnings

import pandas as pd

from openplaces.core.schema import ENTITY_LINK_ORDER
from openplaces.core.tax_class import (
    TAX_CLASS_PARTS,
    TAX_SUBCLASS_PARTS,
    coalesce_tax_class,
)
from openplaces.core.value_basis import read_value_parts_on_one_basis
from openplaces.geo.link import get_entity_link_path, get_link_owner_recipe_id
from openplaces.io import to_parquet
from openplaces.io.harmonizer import HarmonizeState, _register
from openplaces.io.harmonizer.source_outputs import refuse_stale_value_columns
from openplaces.io.harmonizer.written import note_written
from openplaces.io.readers import get_entities
from openplaces.recipe import (
    get_output_path,
    get_recipe_by_id,
    get_recipe_id,
    get_save_admin_level,
)

# The only columns a link table may hold. Rolls carry owner names in
# some counties; a link table is two ids and the labels below, so it
# can never carry a person. A test pins this list. `share_basis` is
# added by `apportion_shares`, after the pairs are found.
LINK_COLUMNS_TAIL = ('link_method', 'link_source', 'share')
LINK_COLUMNS_WRITTEN = (*LINK_COLUMNS_TAIL, 'share_basis')
ENTITY_LINK_METADATA_KEY = 'openplaces:entity_link'


# Appended to link_method where link_by_id would leave the rows
# unjoined: the key is on more rows than its degenerate-key cutoff, on
# either side, and is not the one spared case (many finer rows on
# exactly one coarser row: a large stack on one lot, as in New Hanover
# County NC's parks and condominium complexes). What is left is the
# many-to-many case, where summing every finer row onto every coarser
# row put $7.5 billion on each of 2,443 Brazoria County parcel rows. A
# link table need not drop such pairs: it keeps them and says which rule
# found them. A reader that sums values leaves this method out; a
# reader that counts or locates can use it. The plain method's rows are
# the pairs link_by_id joins, less keys overused on the coarser side
# only, which link_by_id does not judge (one roll row in Galveston
# County TX, on a key carried by 418 parcel rows).
SHARED_KEY_SUFFIX = '_shared_key'


def _overused_keys(key: pd.Series) -> set:
    """Key values on more rows than link_by_id's degenerate-key cutoff."""
    from openplaces.io.harmonizer.links import (
        DEGENERATE_KEY_MAX_SHARE,
        DEGENERATE_KEY_MIN_ROWS,
    )

    counts = key.dropna().value_counts()
    cutoff = max(DEGENERATE_KEY_MIN_ROWS, DEGENERATE_KEY_MAX_SHARE * len(key))
    return set(counts[counts > cutoff].index)


def _entity_type_of(recipe) -> str:
    entity = recipe.get('entity')
    if entity is None:
        raise ValueError(
            f'link_entities_by_id: {get_recipe_id(recipe)} declares no entity.'
        )
    return str(entity.entity_type)


def _key_values(frame: pd.DataFrame, key: str):
    """The key as strings: a column, or the index when *key* names it.

    An entity's own id is its row index, not a column (the footprint
    spine is indexed by `footprint_id`), so a link whose key on one side
    is that id reads the index. None when the frame has neither.
    """
    if key in frame.columns:
        return frame[key].astype('string').to_numpy()
    if frame.index.name == key:
        return pd.Index(frame.index).astype('string').to_numpy()
    return None


def build_id_links(
    finer: pd.DataFrame,
    coarser: pd.DataFrame,
    finer_key: str,
    coarser_key: str,
    finer_id: str,
    coarser_id: str,
    link_method: str,
    source_column: str | None = 'source',
) -> pd.DataFrame:
    """Pair the rows of two tables whose key columns hold the same value.

    Every pair is kept: a finer row whose key sits on several coarser
    rows yields one link row per coarser row, and the reverse. A row
    whose key is missing, or is a placeholder rather than an identifier,
    yields none.

    Parameters
    ----------
    finer, coarser : pandas.DataFrame
        The two entity tables, each indexed by its entity id.
    finer_key, coarser_key : str
        The key column on each side.
    finer_id, coarser_id : str
        Names of the two id columns in the result.
    link_method : str
        Fixed label naming the rule that found the pairs.
    source_column : str, optional
        Column of *finer* naming the source each row came from. It
        becomes `link_source`, and placeholder keys are judged within
        each source, as the key join this table mirrors judges them
        (`links.link_by_id` reads one source at a time).

    Returns
    -------
    pandas.DataFrame
        Columns `finer_id`, `coarser_id`, `link_method`, `link_source`,
        `share` (empty: undivided), sorted by both ids.
    """
    from openplaces.io.harmonizer.links import _placeholder_key_mask

    columns = [finer_id, coarser_id, *LINK_COLUMNS_TAIL]
    finer_keys = _key_values(finer, finer_key)
    coarser_keys = _key_values(coarser, coarser_key)
    if finer_keys is None or coarser_keys is None:
        return pd.DataFrame(columns=columns)

    has_source = source_column is not None and source_column in finer.columns
    left = pd.DataFrame(
        {
            finer_id: finer.index,
            'key': finer_keys,
            'link_source': (
                finer[source_column].astype('string').to_numpy()
                if has_source
                else pd.NA
            ),
        }
    )
    left['link_source'] = left['link_source'].astype('string')
    right = pd.DataFrame(
        {
            coarser_id: coarser.index,
            'key': coarser_keys,
        }
    )
    # A key on more rows than link_by_id's cutoff, judged within each
    # source and over all of its rows, as link_by_id judges it (it
    # reads one source at a time). link_by_id does not judge the
    # spine's side at all; here a key on that many coarser rows is
    # flagged the same way, since it cannot name one of them.
    left = left.assign(shared=False)
    groups = (
        left.groupby('link_source', dropna=False, sort=False)
        if has_source
        else [(None, left)]
    )
    for _, group in groups:
        overused = _overused_keys(group['key'])
        left.loc[group.index[group['key'].isin(overused)], 'shared'] = True
    right_overused = _overused_keys(right['key'])
    # link_by_id spares an overused key that exactly one coarser row
    # carries: a large stack on one lot, where a sum lands once.
    on_one = right['key'].dropna().value_counts()
    on_one = set(on_one[on_one == 1].index)
    left.loc[left['key'].isin(on_one), 'shared'] = False

    # Blank and all-zero keys are never identifiers: no link.
    left = left[~_placeholder_key_mask(left['key'])]
    right = right[~_placeholder_key_mask(right['key'])]

    links = left.merge(right, on='key', how='inner')
    is_shared = links['shared'] | links['key'].isin(right_overused)
    links['link_method'] = link_method
    links.loc[is_shared, 'link_method'] = f'{link_method}{SHARED_KEY_SUFFIX}'
    links['share'] = pd.Series(pd.NA, index=links.index, dtype='Float64')
    links['link_method'] = links['link_method'].astype('string')
    links['link_source'] = links['link_source'].astype('string')
    return (
        links[columns]
        .sort_values([finer_id, coarser_id], kind='stable')
        .reset_index(drop=True)
    )


STACKED_UNITS_METHOD = 'stacked_units'
STACKED_UNITS_CROSSWALK_METHOD = 'stacked_units_crosswalk'


def stacked_unit_links(
    links: pd.DataFrame,
    properties: pd.DataFrame,
    parcels: pd.DataFrame,
    pairs: pd.DataFrame,
    property_key: str,
    parcel_key: str,
    property_id: str,
    parcel_id: str,
) -> pd.DataFrame:
    """Add the links that only the ingest-time split knows.

    On a stacked lot the parcel row carries the lot's key and each unit
    keeps its own, so a unit's key names no parcel row and the key pass
    finds nothing. The split recorded which unit sits on which lot
    (`io.stacked_units`, column `lot_id_local`), and two more exact
    passes use that:

    - `stacked_units`: a property row that names its lot links to the
      parcel row carrying that lot key.
    - `stacked_units_crosswalk`: any other property row whose own key
      is a split unit's key (a tax roll's row for the same unit) links
      to that unit's lot. A key the split saw on two lots links to both,
      which is how an account drawn on several lots is held.

    Pairs an earlier pass already found are kept under its method.
    Exact lookups on keys the sources issued; nothing is scored and no
    earlier link is removed or replaced.

    Parameters
    ----------
    links : pandas.DataFrame
        Links found by the key pass (`build_id_links`).
    properties, parcels : pandas.DataFrame
        The two entity tables, indexed by their ids.
    pairs : pandas.DataFrame
        Columns `unit_key` and `lot_key`: every unit-to-lot pair the
        split recorded for this admin unit.
    property_key, parcel_key : str
        The matching-key column on each side.
    property_id, parcel_id : str
        Names of the id columns in *links*.
    """
    from openplaces.io.stacked_units import LOT_LINK_KEY

    lots = pd.DataFrame(
        {
            parcel_id: parcels.index,
            'lot_key': parcels[parcel_key].astype('string').to_numpy(),
        }
    ).dropna(subset=['lot_key'])
    source = (
        properties['source'].astype('string').to_numpy()
        if 'source' in properties.columns
        else pd.NA
    )
    added = []
    if LOT_LINK_KEY in properties.columns:
        named = pd.DataFrame(
            {
                property_id: properties.index,
                'lot_key': properties[LOT_LINK_KEY].astype('string').to_numpy(),
                'link_source': source,
            }
        ).dropna(subset=['lot_key'])
        named = named.merge(lots, on='lot_key')
        named['link_method'] = STACKED_UNITS_METHOD
        added.append(named)
    if len(pairs) and property_key in properties.columns:
        keyed = pd.DataFrame(
            {
                property_id: properties.index,
                'unit_key': properties[property_key].astype('string').to_numpy(),
                'link_source': source,
            }
        ).dropna(subset=['unit_key'])
        crossed = keyed.merge(pairs.drop_duplicates(), on='unit_key').merge(
            lots, on='lot_key'
        )
        crossed['link_method'] = STACKED_UNITS_CROSSWALK_METHOD
        added.append(crossed)
    if not added:
        return links
    columns = list(links.columns)
    more = pd.concat(added, ignore_index=True)
    more['share'] = pd.Series(pd.NA, index=more.index, dtype='Float64')
    more = more.astype({'link_method': 'string', 'link_source': 'string'})
    out = pd.concat([links, more[columns]], ignore_index=True)
    out = out.drop_duplicates(subset=[property_id, parcel_id], keep='first')
    return out.sort_values([property_id, parcel_id], kind='stable').reset_index(
        drop=True
    )


def apportion_shares(
    links: pd.DataFrame, coarser: pd.DataFrame, area_column: str = 'area_ha'
) -> pd.DataFrame:
    """Divide a finer entity that sits on several coarser ones.

    A property on two lots would have its value summed onto both. Its
    links get a `share` proportional to each lot's area, and
    `share_basis` says so; every other link keeps an empty share, read
    as undivided. Area conserves the total and needs nothing new. It is
    wrong for improvements, which stand on one lot, and is recorded as
    the basis so that a better one can replace it (the derived
    property-to-footprint link). The case is rare: 260 accounts in
    Galveston County TX.
    """
    links = links.copy()
    links['share_basis'] = pd.Series(pd.NA, index=links.index, dtype='string')
    if links.empty or area_column not in coarser.columns:
        return links
    finer_id, coarser_id = links.columns[0], links.columns[1]
    several = links[finer_id].duplicated(keep=False)
    if not several.any():
        return links
    area = pd.to_numeric(
        links.loc[several, coarser_id].map(coarser[area_column]), errors='coerce'
    )
    total = area.groupby(links.loc[several, finer_id]).transform('sum')
    n = several.groupby(links[finer_id]).transform('sum')[several]
    by_area = area.notna() & total.gt(0)
    # A lot with no area cannot be weighed: fall back to an equal split
    # for that property, and say so.
    whole = by_area.groupby(links.loc[several, finer_id]).transform('all')
    share = (area / total).where(whole, 1.0 / n)
    links.loc[several, 'share'] = share.astype('Float64')
    links.loc[several, 'share_basis'] = pd.Series(
        ['area' if w else 'equal' for w in whole], index=whole.index, dtype='string'
    )
    return links


def read_entity_link(path) -> pd.DataFrame | None:
    """Read a link table if it still describes the files it was built from.

    Returns None when the file is absent, carries no footer, or one of
    its two inputs has changed since (size and mtime, or the content
    hash where only the mtime moved): a reader then falls back to what
    it did before the link existed, and says so.
    """
    from openplaces.io.aggregate import read_file_metadata
    from openplaces.io.cleanup import _resolve_relative
    from openplaces.io.harmonizer.links import _hash_file

    if path is None or not path.exists():
        return None
    raw = read_file_metadata(path).get(ENTITY_LINK_METADATA_KEY)
    if raw is None:
        return None
    try:
        stored = json.loads(raw)
    except json.JSONDecodeError:
        return None
    for entry in stored.get('sources') or []:
        try:
            source = _resolve_relative(entry.get('path'))
            if not source.exists():
                return None
            stat = source.stat()
            if stat.st_size != entry.get('size'):
                return None
            if round(stat.st_mtime, 3) != entry.get('mtime'):
                digest = entry.get('sha256')
                if not digest or _hash_file(source) != digest:
                    return None
        except OSError:
            return None
    return pd.read_parquet(path)


def load_unit_lot_pairs(admin_id) -> pd.DataFrame:
    """Every unit-to-lot pair the ingest-time split recorded for a unit.

    Read from the implicit stacked-units layer of each parcel recipe
    covering *admin_id*, not from the property spine: merging an account
    drawn on two lots into one property row keeps one lot there, and the
    split's own table keeps both.
    """
    from openplaces.io.stacked_units import LOT_LINK_KEY
    from openplaces.recipe import find_additional_layer_recipes

    frames = []
    for match in find_additional_layer_recipes('property', admin_id):
        if not match.get('stacked_units_layer'):
            continue
        try:
            units = get_entities(
                match['recipe_id'], admin_id, layer=match['layer'], missing='ignore'
            )
        except (FileNotFoundError, OSError, KeyError, ValueError):
            continue
        if units is None or LOT_LINK_KEY not in units.columns:
            continue
        if 'parcel_id_local' not in units.columns:
            continue
        frames.append(
            pd.DataFrame(
                {
                    'unit_key': units['parcel_id_local'].astype('string').to_numpy(),
                    'lot_key': units[LOT_LINK_KEY].astype('string').to_numpy(),
                }
            ).dropna()
        )
    if not frames:
        return pd.DataFrame({'unit_key': [], 'lot_key': []}, dtype='string')
    pairs = pd.concat(frames, ignore_index=True).drop_duplicates()
    # A unit carrying its lot's own key is already found by the key pass.
    return pairs[pairs['unit_key'] != pairs['lot_key']]


def _add_stacked_unit_links(
    links, properties, parcels, property_key, parcel_key, property_id, parcel_id, state
):
    pairs = load_unit_lot_pairs(state.admin_id)
    out = stacked_unit_links(
        links,
        properties,
        parcels,
        pairs,
        property_key,
        parcel_key,
        property_id,
        parcel_id,
    )
    if state.verbose and len(out) != len(links):
        print(
            f'  link_entities_by_id: {len(out) - len(links):,d} links from the '
            f'stacked-units split ({len(pairs):,d} unit-to-lot pairs)'
        )
    return out


def _input_stamp(recipe_id: str, admin_id) -> dict:
    """Size and mtime of one input's output file, for the link footer."""
    from openplaces.io.cleanup import _relative_posix

    recipe = get_recipe_by_id(recipe_id)
    unit = (
        admin_id.truncate_to_level(get_save_admin_level(recipe))
        if admin_id is not None
        else None
    )
    path = get_output_path(recipe, admin_id=unit)
    entry = {'path': _relative_posix(path), 'size': None, 'mtime': None}
    if path.exists():
        stat = path.stat()
        entry['size'] = stat.st_size
        entry['mtime'] = round(stat.st_mtime, 3)
    return entry


def write_entity_link(
    path,
    links: pd.DataFrame,
    *,
    writer_recipe_id: str,
    finer_recipe_id: str,
    coarser_recipe_id: str,
    admin_id,
    step_config: dict,
    stamped_recipe_ids: tuple[str, ...] | None = None,
) -> None:
    """Write a link table with the footer `read_entity_link` checks.

    The footer records the writer, both sides, the admin unit, the step
    configuration and a size, mtime and content hash of each stamped
    side's output file, so a reader can tell a link that predates a
    rebuilt spine (`read_entity_link`).

    Parameters
    ----------
    stamped_recipe_ids : tuple of str, optional
        The outputs whose size, mtime and hash the footer records; both
        sides by default. A recipe that writes a link table about its own
        rows in the middle of its pipeline (the transaction spine) leaves
        itself out: its output is saved after the step, so a stamp of it
        would describe the previous build and void every reader's check.
        A rebuild of such a recipe rewrites the link with it, so the
        other side's stamp is the one that can go stale.
    """
    from openplaces.io.harmonizer.links import _with_source_hashes

    if stamped_recipe_ids is None:
        stamped_recipe_ids = (finer_recipe_id, coarser_recipe_id)
    fingerprint = {
        'format': 'id-1',
        'writer_recipe_id': writer_recipe_id,
        'finer_recipe_id': finer_recipe_id,
        'coarser_recipe_id': coarser_recipe_id,
        'admin_id': str(admin_id) if admin_id is not None else None,
        'step_config': step_config,
        'sources': [_input_stamp(rid, admin_id) for rid in stamped_recipe_ids],
    }
    to_parquet(
        links,
        path,
        file_metadata={
            ENTITY_LINK_METADATA_KEY: json.dumps(_with_source_hashes(fingerprint))
        },
    )
    note_written(path)


#: Methods of the transaction link tables (io/harmonizer/transactions.py,
#: `link_transactions`). Listed beside the property-to-parcel methods
#: above so flow.core_schema's documentation test finds every label in
#: this module. The parcel-number pass reuses 'parcel_id_local' and the
#: stacked-units pass 'stacked_units'.
ASSESSOR_LAST_SALE_METHOD = 'assessor_last_sale'
#: `link_transactions_by_overlap`: a parcel lying mostly inside the
#: transaction's own polygon (a land purchase drawn by the agency).
POLYGON_OVERLAP_METHOD = 'polygon_overlap'
ADDRESS_CITY_METHOD = 'address_id_local_city'
ADDRESS_METHOD = 'address_id_local'
ADDRESS_RANGE_METHOD = 'address_range'


def _first_shared_key(spine, ref, spine_key, ref_key) -> tuple[str, str]:
    """The first (spine, reference) key pair both tables state a value in.

    Each key may be a column name or an ordered list of them; *ref_key*
    pairs with *spine_key* position by position, and a single name
    stands for itself at every position. The first pair whose two
    columns both exist and hold a value somewhere is used, as
    `curator.aggregation.aggregate_from_entities` chooses its join key,
    so that the link table and the curate's key join read one key: a
    roll bundled with MassGIS's layer carries `parcel_id_admin2` and no
    `parcel_id_local`, and with the local key alone its link came out
    empty (Somerville MA, 2026-10-17). Falls back to the first pair, so
    a table with neither key yields an empty link as before.
    """
    spine_keys = [spine_key] if isinstance(spine_key, str) else list(spine_key)
    ref_keys = [ref_key] if isinstance(ref_key, str) else list(ref_key)
    if len(ref_keys) == 1 and len(spine_keys) > 1:
        ref_keys = ref_keys * len(spine_keys)
    if len(spine_keys) == 1 and len(ref_keys) > 1:
        spine_keys = spine_keys * len(ref_keys)
    if len(spine_keys) != len(ref_keys):
        raise ValueError(
            'link_entities_by_id: spine_key and ref_key list different numbers '
            f'of keys ({spine_keys} and {ref_keys}).'
        )
    for s_key, r_key in zip(spine_keys, ref_keys, strict=True):
        s_values = _key_values(spine, s_key)
        r_values = _key_values(ref, r_key)
        if s_values is None or r_values is None:
            continue
        if pd.notna(s_values).any() and pd.notna(r_values).any():
            return s_key, r_key
    return spine_keys[0], ref_keys[0]


# Writes a link table and no spine column.
@_register('link_entities_by_id', writes=[])
def link_entities_by_id(
    state: HarmonizeState,
    recipe_id: str,
    spine_key: str | list[str] = 'parcel_id_local',
    ref_key: str | list[str] | None = None,
    link_method: str | None = None,
) -> HarmonizeState:
    """Write the n:m link table between the spine and another entity.

    Pairs the spine's rows with the rows of *recipe_id* wherever the two
    key columns hold the same value, and saves the pairs at the canonical
    link path (`geo.link.get_entity_link_path`), beside the finer
    entity's output. The spine itself is not changed.

    The step runs in the attribute recipe of the coarser entity (the
    parcel spine for property-to-parcel) rather than in the finer
    entity's own recipe, because the property spine is built before the
    parcel geospine, which reads it: the parcel rows a property links to
    do not exist yet when the property spine runs. Here both exist, and
    a rerun costs no geometry.

    The finer entity's id is its row index. The property spine's index
    is a row number, so a link is only valid against the exact property
    file it was built from; the footer records that file's size, mtime
    and content hash, and a reader must check them
    (`links._fingerprints_match`).

    Parameters
    ----------
    recipe_id : str
        Recipe of the other entity (e.g. `US_property-spine-2026`).
    spine_key, ref_key : str or list of str
        Key columns on the spine and on the other entity, or ordered
        lists of them; the first pair both tables hold values in is used
        for every row (`_first_shared_key`), and the link label names
        it. *ref_key* defaults to *spine_key*. Only an exact match on the
        standardized key is supported by design: the punctuation-free
        fallback keys are shared by hundreds of parcels in some counties,
        which a key join survives (fill_only) and an n:m table does not.
        A link that comes out empty while both tables have rows warns.
    link_method : str, optional
        Label written to every link row. Defaults to *ref_key*.
    """
    if state.spine is None:
        warnings.warn('link_entities_by_id: spine is None; skipping.')
        return state
    if ref_key is None:
        ref_key = spine_key

    own_id = get_recipe_id(state.recipe)
    # Link sidecars are named after the recipe that mints the rows: the
    # geospine when the spine is split, the recipe itself when not.
    own_owner_id = get_link_owner_recipe_id(state.recipe)
    other = get_recipe_by_id(recipe_id)
    path = get_entity_link_path(recipe_id, own_owner_id, state.admin_id)

    refuse_stale_value_columns(recipe_id, state.admin_id, 'link_entities_by_id')
    try:
        ref = get_entities(recipe_id, state.admin_id)
    except (FileNotFoundError, OSError, KeyError, ValueError):
        ref = None
    if ref is None:
        ref = pd.DataFrame()

    # Which side is finer decides the column order, as it decides the
    # path; the spine is the coarser one in the property-to-parcel case.
    ref_type = _entity_type_of(other)
    spine_type = _entity_type_of(state.recipe)
    for entity_type in (ref_type, spine_type):
        if entity_type not in ENTITY_LINK_ORDER:
            raise ValueError(
                f'link_entities_by_id: {entity_type!r} has no place in '
                'ENTITY_LINK_ORDER, so its link path is undefined.'
            )
    if ref_type == spine_type:
        raise ValueError(
            'link_entities_by_id links two different entity types; both '
            f'sides are {ref_type!r}.'
        )
    ref_is_finer = ENTITY_LINK_ORDER.index(ref_type) > ENTITY_LINK_ORDER.index(
        spine_type
    )
    requested = (spine_key, ref_key)
    # The stacked-unit passes match the split's lot keys, which are
    # values of the first listed key (`parcel_id_local`), whichever key
    # the main pass falls back to.
    lot_spine_key, lot_ref_key = (
        k if isinstance(k, str) else list(k)[0] for k in requested
    )
    spine_key, ref_key = _first_shared_key(state.spine, ref, spine_key, ref_key)
    ref_id = f'{ref_type}_id'
    spine_id = f'{spine_type}_id'
    if ref_is_finer:
        links = build_id_links(
            ref,
            state.spine,
            ref_key,
            spine_key,
            ref_id,
            spine_id,
            link_method or ref_key,
        )
    else:
        links = build_id_links(
            state.spine,
            ref,
            spine_key,
            ref_key,
            spine_id,
            ref_id,
            link_method or spine_key,
        )

    if ref_is_finer and ref_type == 'property' and spine_type == 'parcel':
        if lot_spine_key not in state.spine.columns:
            lot_spine_key = spine_key
        if lot_ref_key not in ref.columns:
            lot_ref_key = ref_key
        links = _add_stacked_unit_links(
            links, ref, state.spine, lot_ref_key, lot_spine_key, ref_id, spine_id, state
        )
    links = apportion_shares(links, state.spine if ref_is_finer else ref)
    if links.empty and len(ref) and len(state.spine):
        warnings.warn(
            f'link_entities_by_id: no {recipe_id} row of {state.admin_id} links to '
            f'this spine on any of the keys {requested}; the link table is empty.',
            stacklevel=2,
        )

    write_entity_link(
        path,
        links,
        writer_recipe_id=own_id,
        finer_recipe_id=recipe_id if ref_is_finer else own_owner_id,
        coarser_recipe_id=own_owner_id if ref_is_finer else recipe_id,
        admin_id=state.admin_id,
        step_config={
            'spine_key': spine_key,
            'ref_key': ref_key,
            'link_method': link_method,
        },
    )
    if state.verbose:
        n_finer = links.iloc[:, 0].nunique()
        n_multi = int((links.groupby(links.columns[0]).size() > 1).sum())
        print(
            f'  link_entities_by_id: {len(links):,d} links, {n_finer:,d} of '
            f'{len(ref):,d} {recipe_id} rows linked, {n_multi:,d} to more '
            f'than one; wrote {path.name}'
        )
    return state


#: `link_common_areas_by_plat`: a lot and a common area of one plat,
#: found by exact equality of subdivision code and plat reference.
PLAT_KEY_METHOD = 'plat key'
#: Id column of the common-area side of a plat link; the lot side is
#: `parcel_id`. Both are parcels, so the table names the role.
COMMON_AREA_ID = 'common_area_parcel_id'


def _positive(frame: pd.DataFrame, column: str) -> pd.Series:
    """Whether a row states a positive *column*, a presence test: the
    market value where the row states one, else the assessed value
    (`read_value_parts_on_one_basis`)."""
    read, _basis = read_value_parts_on_one_basis(frame, [column])
    return read[column].gt(0).fillna(False)


def plat_common_area_links(
    parcels: pd.DataFrame,
    lot_use_values: list[str],
    lot_use_column: str = 'tax_class_code',
    subdivision_column: str = 'subdivision_code',
    plat_column: str = 'plat_id_local',
    flag_column: str = 'is_common_area',
    lot_value_column: str = 'land_value_market',
    common_value_columns: tuple[str, ...] = (
        'land_value_market',
        'improvement_value_market',
    ),
    source_column: str | None = 'geometry_source',
) -> pd.DataFrame:
    """Pair each lot of a townhouse or condominium plat with its common areas.

    A roll that records a plat's common land as its own account states
    the relationship in two fields: the common area carries the same
    subdivision code and plat reference as the lots around it, and its
    legal description names it a common area. The pair is found by
    exact equality of those two fields, never by geometry, owner or
    name, and the table holds the two ids and a fixed label.

    Why not the existing condominium clusters: they group lots that
    touch, and most lots of a plat touch neither each other nor the
    common area, while one common area touches several unit groups.
    The plat key is what the roll itself states.

    Rows of each role:

    - common area: `flag_column` true and no positive value in any of
      `common_value_columns` (the roll counts its worth in the lots);
    - lot: `flag_column` not true and a positive `lot_value_column`,
      so an unvalued outlot or stormwater parcel is neither;
    - a plat qualifies where more than half of its lots carry one of
      `lot_use_values` in `lot_use_column` (Maryland's `TH` town house
      and `U` condominium unit), so single-family subdivisions with
      open space are left unlinked (maintainer, 2026-10-24).

    Each value is read as a presence test: the market value where the
    row states one, else the assessed value.

    Parameters
    ----------
    parcels : pandas.DataFrame
        Parcel rows indexed by `parcel_id`.
    lot_use_values : list of str
        Use codes of a townhouse or condominium lot, in the roll's own
        vocabulary.
    lot_use_column, subdivision_column, plat_column, flag_column : str
        Columns holding the lot's use code, the two key parts and the
        common area flag.
    lot_value_column : str
        Value a lot must record (positive) to count as a lot.
    common_value_columns : tuple of str
        Values a common area must not record.
    source_column : str, optional
        Column naming the source of the lot row, written to
        `link_source`.

    Returns
    -------
    pandas.DataFrame
        Columns `parcel_id` (the lot), `common_area_parcel_id`,
        `link_method`, `link_source` and `share` (empty: the curate
        step apportions), one row per pair, sorted by both ids.
    """
    from openplaces.io.harmonizer.links import _placeholder_key_mask

    columns = ['parcel_id', COMMON_AREA_ID, *LINK_COLUMNS_TAIL]
    needed = (subdivision_column, plat_column, flag_column)
    if any(c not in parcels.columns for c in needed):
        return pd.DataFrame(columns=columns)

    subdivision = parcels[subdivision_column].astype('string').str.strip()
    plat = parcels[plat_column].astype('string').str.strip()
    keyed = ~(_placeholder_key_mask(subdivision) | _placeholder_key_mask(plat))
    key = (subdivision + '/' + plat).where(keyed)

    flag = parcels[flag_column].astype('boolean').fillna(False).astype(bool)
    unvalued = ~pd.concat(
        [_positive(parcels, c) for c in common_value_columns], axis=1
    ).any(axis=1)
    is_common = keyed & flag & unvalued
    is_lot = keyed & ~flag & _positive(parcels, lot_value_column)

    if lot_use_column in parcels.columns:
        use = parcels[lot_use_column].astype('string').str.strip()
        townhouse = use.isin([str(v) for v in lot_use_values]).fillna(False)
    else:
        townhouse = pd.Series(False, index=parcels.index)
    lot_share = townhouse[is_lot].groupby(key[is_lot]).mean()
    plats = set(lot_share.index[lot_share > 0.5]) & set(key[is_common])

    in_plat = key.isin(plats)
    source = (
        parcels[source_column].astype('string')
        if source_column and source_column in parcels.columns
        else pd.Series(pd.NA, index=parcels.index, dtype='string')
    )
    lots = pd.DataFrame(
        {
            'parcel_id': parcels.index[is_lot & in_plat],
            'key': key[is_lot & in_plat].to_numpy(),
            'link_source': source[is_lot & in_plat].to_numpy(),
        }
    )
    commons = pd.DataFrame(
        {
            COMMON_AREA_ID: parcels.index[is_common & in_plat],
            'key': key[is_common & in_plat].to_numpy(),
        }
    )
    links = lots.merge(commons, on='key', how='inner')
    links['link_method'] = pd.Series(PLAT_KEY_METHOD, index=links.index, dtype='string')
    links['link_source'] = links['link_source'].astype('string')
    links['share'] = pd.Series(pd.NA, index=links.index, dtype='Float64')
    return (
        links[columns]
        .sort_values(['parcel_id', COMMON_AREA_ID], kind='stable')
        .reset_index(drop=True)
    )


#: `link_common_areas_by_contiguity`: a lot and a common area it
#: touches or lies in, where no roll states the plat.
CONTIGUITY_METHOD = 'common area contiguity'


def _parcel_value(parcels: pd.DataFrame) -> pd.Series:
    """Total value where recorded, else land plus improvement.

    Read for a threshold test on one basis per parcel
    (`read_value_parts_on_one_basis`): the market values where the
    parcel states any, else the assessed ones; a parcel stating neither
    gets no value (missing).
    """
    total_column = 'total_value_market'
    parts = ['land_value_market', 'improvement_value_market']
    read, _basis = read_value_parts_on_one_basis(
        parcels, [total_column, *parts], stated='any'
    )
    total = read[total_column]
    summed = read[parts].fillna(0).sum(axis=1)
    return total.where(total.notna(), summed.where(read[parts].notna().any(axis=1)))


def contiguity_common_area_links(
    parcels,
    common_pattern: str,
    unit_pattern: str,
    label_columns: tuple = (TAX_CLASS_PARTS, TAX_SUBCLASS_PARTS),
    area_column: str = 'area_ha',
    flag_column: str = 'is_common_area',
    min_common_m2: float = 500.0,
    max_common_per_m2: float = 5.0,
    min_unit_value: float = 50_000.0,
    max_unit_area_share: float = 1 / 3,
    min_units: int = 4,
    min_value_ratio: float = 50.0,
    min_unit_share: float = 0.5,
    source_column: str | None = 'geometry_source',
) -> pd.DataFrame:
    """Pair a townhouse or condominium lot with the common area it touches.

    For counties whose roll states no plat key (`plat_common_area_links`
    covers those that do). A common area is a parcel whose own use
    label names common land (*common_pattern*), of at least
    *min_common_m2*, valued under *max_common_per_m2* per square meter
    (the roll counts its worth in the lots; a nominal value is common,
    so a fixed zero test missed a 5.3 ha common lot at $8,600). Its
    lots are the parcels that touch it or lie in it, with no tolerance
    and no grown boundary, valued over *min_unit_value* and smaller
    than *max_unit_area_share* of it. The common area is linked when
    it has at least *min_units* such lots, their median value per
    square meter is at least *min_value_ratio* times its own, and more
    than *min_unit_share* of them carry a townhouse or condominium
    label (*unit_pattern*): single-family subdivisions' open space
    stays unlinked, as with the plat key (maintainer, 2026-10-24).

    A unit whose roll sets *flag_column* anywhere is left to the plat
    key, which is what the roll itself states.

    Why touch and not the plat key: these rolls state no plat, and the
    lots of a townhouse plat touch the common land that wraps them.
    Touching also reaches a lot of the next plat beside the common
    area; the use label, the value ratio and the townhouse share are
    the guard, and the step writes areas' links only, never a value.

    Parameters
    ----------
    parcels : geopandas.GeoDataFrame
        Parcel rows with geometry, indexed by `parcel_id`.
    common_pattern, unit_pattern : str
        Case-insensitive regular expressions over the joined use label
        (*label_columns*, joined by ' | ').
    label_columns : tuple
        Use-label parts, in order: a column name, or a tuple of names
        coalesced per row (the assessor's class: its words, then a
        crosswalk's translation). Missing parts are skipped.
    area_column : str
        Parcel area in hectares.
    flag_column : str
        A roll's own common area flag.
    min_common_m2, max_common_per_m2, min_unit_value,
    max_unit_area_share, min_units, min_value_ratio, min_unit_share
        Thresholds above.
    source_column : str, optional
        Column naming the source of the lot row, written to
        `link_source`.

    Returns
    -------
    pandas.DataFrame
        Columns `parcel_id` (the lot), `common_area_parcel_id`,
        `link_method`, `link_source` and `share` (empty), one row per
        pair, sorted by both ids.
    """
    import geopandas as gpd

    columns = ['parcel_id', COMMON_AREA_ID, *LINK_COLUMNS_TAIL]
    empty = pd.DataFrame(columns=columns)
    if flag_column in parcels.columns and (
        parcels[flag_column].astype('boolean').fillna(False).any()
    ):
        return empty
    parts = {}
    for entry in label_columns:
        names = (entry,) if isinstance(entry, str) else tuple(entry)
        part = coalesce_tax_class(parcels, names)
        if part is not None:
            parts[names[0]] = part
    if not parts or area_column not in parcels.columns:
        return empty
    # A unit whose sources load no rows: the row-wise join below
    # returns a frame, not a series, on zero rows.
    if parcels.empty:
        return empty
    label = (
        pd.DataFrame(parts, index=parcels.index)
        .astype('string')
        .fillna('')
        .agg(' | '.join, axis=1)
        .str.lower()
    )
    m2 = pd.to_numeric(parcels[area_column], errors='coerce') * 10_000
    value = _parcel_value(parcels)
    per_m2 = value / m2
    is_common = (
        label.str.contains(common_pattern, case=False, regex=True)
        & m2.ge(min_common_m2)
        & (per_m2.lt(max_common_per_m2) | value.isna())
    )
    is_lot = value.gt(min_unit_value) & ~is_common
    if not is_common.any() or not is_lot.any():
        return empty

    commons = parcels.loc[is_common, ['geometry']].rename_axis('common').reset_index()
    lots = parcels.loc[is_lot, ['geometry']].rename_axis('lot').reset_index()
    pairs = gpd.sjoin(commons, lots, predicate='intersects', how='inner')
    pairs = pairs[['common', 'lot']]
    pairs = pairs[
        m2.reindex(pairs['lot']).to_numpy()
        < max_unit_area_share * m2.reindex(pairs['common']).to_numpy()
    ]
    if pairs.empty:
        return empty
    pairs = pairs.assign(
        lot_per_m2=per_m2.reindex(pairs['lot']).to_numpy(),
        unit=label.reindex(pairs['lot'])
        .str.contains(unit_pattern, case=False, regex=True)
        .to_numpy(),
    )
    by_common = pairs.groupby('common')
    summary = pd.DataFrame(
        {
            'n': by_common['lot'].nunique(),
            'lot_per_m2': by_common['lot_per_m2'].median(),
            'unit_share': by_common['unit'].mean(),
        }
    )
    own = per_m2.reindex(summary.index).fillna(0)
    linked = summary.index[
        summary['n'].ge(min_units)
        & summary['lot_per_m2'].ge(min_value_ratio * own)
        & summary['unit_share'].gt(min_unit_share)
    ]
    pairs = pairs[pairs['common'].isin(linked)].drop_duplicates(['lot', 'common'])
    source = (
        parcels[source_column].astype('string')
        if source_column and source_column in parcels.columns
        else pd.Series(pd.NA, index=parcels.index, dtype='string')
    )
    links = pd.DataFrame(
        {
            'parcel_id': pairs['lot'].to_numpy(),
            COMMON_AREA_ID: pairs['common'].to_numpy(),
            'link_method': pd.Series(
                CONTIGUITY_METHOD, index=range(len(pairs)), dtype='string'
            ),
            'link_source': source.reindex(pairs['lot']).to_numpy(),
            'share': pd.Series(pd.NA, index=range(len(pairs)), dtype='Float64'),
        }
    )
    links['link_source'] = links['link_source'].astype('string')
    return links.sort_values(['parcel_id', COMMON_AREA_ID], kind='stable').reset_index(
        drop=True
    )[columns]


def get_contiguity_link_path(recipe, admin_id):
    """Path of the contiguity common area link table of a parcel spine.

    Beside the plat link table (`get_plat_link_path`), with a suffix:
    the geospine writes this one, the attribute spine the plat one, and
    neither may overwrite the other's rows.
    """
    path = get_plat_link_path(recipe, admin_id)
    return path.with_name(f'{path.stem}_contiguity{path.suffix}')


# Writes a link table and no spine column.
@_register('link_common_areas_by_contiguity', writes=[])
def link_common_areas_by_contiguity(
    state: HarmonizeState,
    common_pattern: str,
    unit_pattern: str,
    **thresholds,
) -> HarmonizeState:
    """Write the link table between townhouse lots and the common land they touch.

    Pairs each lot with the common area it touches or lies in, where
    the roll states no plat key (`contiguity_common_area_links`, which
    states the roles and thresholds), and saves the pairs beside the
    parcel geospine (`get_contiguity_link_path`). `link_method` is the
    fixed label `common area contiguity`. The spine itself is not
    changed; the parcel curate's `apportion_common_land` reads the
    table and divides the common area among the lots as an area, never
    as a value.

    Design limits checked: L2 (strict contiguity and containment,
    never an owner), L27 (no tolerance, no grown or unioned boundary,
    no neighbor's address), L17 (a fixed label, no score), L25 (an area
    is apportioned in curate, no value is filled).

    Parameters
    ----------
    common_pattern, unit_pattern : str
        See `contiguity_common_area_links`.
    **thresholds
        Any other keyword of `contiguity_common_area_links`.
    """
    if state.spine is None or 'geometry' not in state.spine.columns:
        warnings.warn('link_common_areas_by_contiguity: no spine geometry; skipping.')
        return state
    links = contiguity_common_area_links(
        state.spine, common_pattern, unit_pattern, **thresholds
    )
    owner = get_link_owner_recipe_id(state.recipe)
    path = get_contiguity_link_path(state.recipe, state.admin_id)
    # Written inside the geospine, whose output is saved after this
    # step: a stamp of it would describe the previous build and void
    # every read. A geospine rebuild rewrites the table with it.
    write_entity_link(
        path,
        links,
        writer_recipe_id=get_recipe_id(state.recipe),
        finer_recipe_id=owner,
        coarser_recipe_id=owner,
        admin_id=state.admin_id,
        step_config={
            'common_pattern': common_pattern,
            'unit_pattern': unit_pattern,
            **thresholds,
        },
        stamped_recipe_ids=(),
    )
    if state.verbose:
        print(
            f'  link_common_areas_by_contiguity: {len(links):,d} links, '
            f'{links["parcel_id"].nunique():,d} lots, '
            f'{links[COMMON_AREA_ID].nunique():,d} common areas; wrote {path.name}'
        )
    return state


def get_plat_link_path(recipe, admin_id):
    """Path of the plat link table of a parcel spine and admin unit.

    A parcel-to-parcel table, stored where `geo.link.get_entity_link_path`
    puts a link between a recipe and itself: beside the geospine that
    mints the parcel ids, named after it twice.
    """
    owner = get_link_owner_recipe_id(recipe)
    return get_entity_link_path(owner, owner, admin_id)


# Writes a link table and no spine column.
@_register('link_common_areas_by_plat', writes=[])
def link_common_areas_by_plat(
    state: HarmonizeState,
    lot_use_values: list[str],
    lot_use_column: str = 'tax_class_code',
    subdivision_column: str = 'subdivision_code',
    plat_column: str = 'plat_id_local',
    flag_column: str = 'is_common_area',
) -> HarmonizeState:
    """Write the link table between a plat's lots and its common areas.

    Pairs each lot of a townhouse or condominium plat with the plat's
    common areas by exact equality of subdivision code and plat
    reference (`plat_common_area_links`, which states the roles and the
    plat rule), and saves the pairs beside the parcel geospine
    (`get_plat_link_path`). `link_method` is the fixed label
    `plat key`. The spine itself is not changed; the parcel curate's
    `apportion_common_land` reads the table.

    Design limits checked: L2 (grouping by a roll-stated plat key,
    never by owner), L27 (no boundary growth, union or tolerance), L14,
    L17 and L28 (one exact pass, a fixed label, no score, no fuzzy
    tier), L25 (area is apportioned in curate, no value is filled).

    Parameters
    ----------
    lot_use_values : list of str
        Use codes of a townhouse or condominium lot in the roll's own
        vocabulary; set by the county's patch recipe.
    lot_use_column, subdivision_column, plat_column, flag_column : str
        See `plat_common_area_links`.
    """
    if state.spine is None:
        warnings.warn('link_common_areas_by_plat: spine is None; skipping.')
        return state
    links = plat_common_area_links(
        state.spine,
        lot_use_values,
        lot_use_column=lot_use_column,
        subdivision_column=subdivision_column,
        plat_column=plat_column,
        flag_column=flag_column,
    )
    owner = get_link_owner_recipe_id(state.recipe)
    path = get_plat_link_path(state.recipe, state.admin_id)
    write_entity_link(
        path,
        links,
        writer_recipe_id=get_recipe_id(state.recipe),
        finer_recipe_id=owner,
        coarser_recipe_id=owner,
        admin_id=state.admin_id,
        step_config={
            'lot_use_values': [str(v) for v in lot_use_values],
            'lot_use_column': lot_use_column,
            'subdivision_column': subdivision_column,
            'plat_column': plat_column,
            'flag_column': flag_column,
        },
        stamped_recipe_ids=(owner,),
    )
    if state.verbose:
        print(
            f'  link_common_areas_by_plat: {len(links):,d} links, '
            f'{links["parcel_id"].nunique():,d} lots, '
            f'{links[COMMON_AREA_ID].nunique():,d} common areas; wrote {path.name}'
        )
    return state
