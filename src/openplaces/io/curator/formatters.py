"""Curation steps for structural, non-semantic output formatting.

Formatters change dtypes or column layout only; they do not fill, infer, or
reconcile any values.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from openplaces.io.curator import CurateState, _register
from openplaces.io.curator.provenance import SOURCE_SUFFIX
from openplaces.io.steps import DropRule
from openplaces.recipe import provenance_suffixes as _provenance_suffixes
from openplaces.recipe import resolve_attribute_name
from openplaces.recipe import split_provenance_suffix as _split_source


def _categorical_columns(args) -> list[str]:
    """Names `cast_categoricals` may cast, as patterns.

    A registry categorical, the same name with any suffix, and every
    sidecar. The suffix pattern also matches a registered attribute
    that only starts with a categorical's name, which the step leaves
    alone, so the declaration states more than the step writes.
    """
    from openplaces.core.attribute_registry import get_categorical_attrs

    names = [f'*{SOURCE_SUFFIX}']
    for attribute in sorted(get_categorical_attrs()):
        names += [attribute, f'{attribute}_*']
    return names


# Fills only the columns that are absent, so it writes, never decides.
@_register(
    'add_empty_columns',
    phase='gather',
    writes=['{columns}'],
    deprecated=('declare_columns',),
)
def add_empty_columns(state: CurateState, columns: list[str]) -> CurateState:
    """Add each listed column that is absent, as an empty column.

    A recipe that runs across regions with uneven reference coverage
    (e.g. a footprint source or point inventory that was never built for
    one state) inherits a spine missing that reference's evidence
    columns. Downstream steps and curated-reference readers treat a
    missing declared column as a recipe error, deliberately; this step
    is the per-recipe declaration that a listed column may legitimately
    be absent, mirroring the enricher's write-declared-columns-as-null
    convention for uncovered admin units. Existing columns are never
    touched.

    Parameters
    ----------
    columns : list of str
        Column names to declare. Each missing name is added as an
        all-null column; present names are left unchanged.
    """
    curated = state.curated
    added = [col for col in columns if col not in curated.columns]
    for col in added:
        # np.nan, not pd.NA: a float-NaN column survives arithmetic and
        # comparisons in later steps, where NAType raises on bool().
        curated[col] = np.nan
    if added and state.verbose:
        print(
            f'  add_empty_columns: {len(added)} absent column(s) '
            f'declared null: {", ".join(added)}'
        )
    return state


def _withheld_columns(columns, exclude=None, keep=None) -> list:
    """The columns `keep_registered_columns` removes, in their order.

    The one statement of the step's rule: the step removes what this
    returns, and its `drops` declaration asks the same question.
    """
    from openplaces.config import get_keep_personal_columns
    from openplaces.core.attribute_registry import (
        is_personal_attribute,
        load_registry,
    )

    registered = set(load_registry().index)
    excluded = set(exclude or [])
    kept = set(keep or [])
    keep_personal = get_keep_personal_columns()
    dropped = []
    for col in columns:
        if col == 'geometry' or col in kept:
            continue
        base, attr = _attribute_of(col, registered)
        personal = is_personal_attribute(attr) and not keep_personal
        if attr not in registered or attr in excluded or base in excluded or personal:
            dropped.append(col)
    return dropped


def _attribute_of(column, registered) -> tuple[str, str]:
    """A column's base (a trailing `_source` removed) and its attribute.

    The base keeps the `_source` of a registered name; the attribute is
    the base with any provenance suffix resolved (`owner_name_parcel`
    reads `owner_name`).
    """
    base = column.removesuffix(SOURCE_SUFFIX) if column not in registered else column
    return base, resolve_attribute_name(base)


def _personal_columns(columns) -> list:
    """The columns `drop_personal_columns` removes, in their order.

    Personal attributes and their sidecars and suffixed forms, read the
    way `keep_registered_columns` reads them, or none at all where this
    installation chose to keep them. Unregistered columns are never
    among them unless their name is personal (`grantor_address`).
    """
    from openplaces.config import get_keep_personal_columns
    from openplaces.core.attribute_registry import (
        is_personal_attribute,
        load_registry,
    )

    if get_keep_personal_columns():
        return []
    registered = set(load_registry().index)
    return [
        col
        for col in columns
        if col != 'geometry'
        and is_personal_attribute(_attribute_of(col, registered)[1])
    ]


#: The columns `drop_personal_columns` removes: personal attributes, by
#: the installation's setting. Stated as a test, like the rule below.
PERSONAL_BY_SETTING = DropRule(
    'personal, by the installation setting',
    lambda column, args: bool(_personal_columns([column])),
)


@_register('drop_personal_columns', phase='format', drops=PERSONAL_BY_SETTING)
def drop_personal_columns(state: CurateState) -> CurateState:
    """Drop personal columns unless this installation chose to keep them.

    The personal-column rule of `keep_registered_columns` without its
    allow-list, for a curated entity that keeps unregistered columns on
    purpose. The parcel curate is one: about 38 of its columns on a
    Florida county (an admin unit id, the source's original address and
    city, a parcel number form, per-area ratios, placeslab predictors
    merged under their own names) have no registry row yet, and the
    allow-list would drop them with the owner names.

    A personal attribute
    (`openplaces.core.attribute_registry.is_personal_attribute`: the
    owner's name and mailing address, a deed's parties) leaves the table,
    with its `_source` sidecar and suffixed forms, unless the person
    running this set `python -m openplaces.config
    --keep-personal-columns true` in their own config (maintainer's
    ruling M31, 2026-11-28). The address of the parcel or building itself
    (`address`, `address_number`, `city`, `postal_code`) is not
    personal and stays. No recipe key can keep personal columns, and a
    delivery withholds them whatever the setting.
    """
    curated = state.curated
    dropped = _personal_columns(curated.columns)
    state.curated = curated.drop(columns=dropped)
    if state.verbose:
        print(f'  drop_personal_columns: dropped {len(dropped)} column(s)')
    return state


#: The columns `keep_registered_columns` removes: every one the
#: registry does not know, plus excluded and personal ones. Stated as
#: a test, since no list of names or patterns can state a complement.
UNREGISTERED_OR_WITHHELD = DropRule(
    'unregistered or withheld',
    lambda column, args: bool(
        _withheld_columns([column], args.get('exclude'), args.get('keep'))
    ),
)


@_register('keep_registered_columns', phase='format', drops=UNREGISTERED_OR_WITHHELD)
def keep_registered_columns(
    state: CurateState,
    exclude: list[str] | None = None,
    keep: list[str] | None = None,
) -> CurateState:
    """Keep only columns the attribute registry knows, minus *exclude*.

    An allow-list, for a curated entity whose sources carry columns that
    must not leave the build. A recorder's table names the parties to
    each deed (grantor, grantee, their mailing addresses), and a source
    ingested with `keep_unnamed_columns` brings every raw column along
    under the source's own header, where no deny-list of names can be
    complete. So the rule runs the other way: a column stays only if it,
    or the attribute left after stripping a provenance suffix or a
    trailing `_source`, is registered, and is not named in *exclude*.
    The registry lists personal attributes because ingest needs their
    types, which is why being registered is necessary and not enough.

    Personal attributes
    (`openplaces.core.attribute_registry.is_personal_attribute`: owner,
    grantor and grantee columns) are dropped unless this installation
    chose to keep them, `python -m openplaces.config
    --keep-personal-columns true`. A research installation may need the
    parties' names to tell a sale within a family from one at arm's
    length where the source states no relationship. That choice is a
    user's, stored in their own config, so a recipe cannot make it for
    them; and it reaches curated tables only, because a delivery
    withholds personal columns whatever it says. Unregistered columns
    are dropped either way: a raw source header is not something the
    choice was made about.

    Parameters
    ----------
    exclude : list of str, optional
        Registered attributes to drop whatever the installation chose,
        suffixed forms included (`owner_name` also drops
        `owner_name_parcel`).
    keep : list of str, optional
        Unregistered columns to keep (an internal join id).
    """
    curated = state.curated
    dropped = _withheld_columns(curated.columns, exclude, keep)
    state.curated = curated.drop(columns=dropped)
    if state.verbose:
        print(f'  keep_registered_columns: dropped {len(dropped)} column(s)')
    return state


# A cast changes a column's dtype, not its values; the audit counts it
# as a change, so the cast columns are declared as written.
@_register('cast_categoricals', phase='format', writes=[_categorical_columns])
def cast_categoricals(state: CurateState) -> CurateState:
    """Cast registry-defined categoricals and provenance sidecars to Categorical.

    The registry decides, under the column's own name or under the base
    name left once a provenance suffix is stripped
    (``occupancy_type_dwelling_overture`` -> ``occupancy_type``). That
    lookup runs before any name matching, so a registered non-categorical
    attribute is never cast merely because a categorical attribute happens
    to be a prefix of its name: ``roof_shape_confidence_building_cheer``
    is a float and stays one, rather than becoming an unordered
    Categorical over its own float values that raises on every ``> 0.6``
    comparison. Only a column the registry knows under neither name falls
    back to matching a categorical attribute plus an ``_`` boundary.
    """
    from openplaces.core.attribute_registry import get_categorical_attrs, load_registry

    curated = state.curated
    known = load_registry().index
    cat_attrs = get_categorical_attrs()
    cat_sorted = sorted(cat_attrs, key=len, reverse=True)
    for col in curated.columns:
        if curated[col].dtype == 'category':
            continue
        base = resolve_attribute_name(col)
        if base in known:
            is_categorical = base in cat_attrs
        else:
            is_categorical = any(col.startswith(f'{a}_') for a in cat_sorted)
        if is_categorical or col.endswith(SOURCE_SUFFIX):
            curated[col] = pd.Categorical(curated[col])
    state.curated = curated
    return state


@_register(
    'round_to_integers',
    phase='format',
    reads=['{columns}'],
    writes=['{columns}'],
    deprecated=('cast_integers',),
)
def round_to_integers(state: CurateState, columns: list[str]) -> CurateState:
    """Round numeric columns to whole numbers, stored as nullable integers.

    pandas rounds half to even (2.5 becomes 2, 3.5 becomes 4), and text
    that is not a number becomes missing. Unlike `fill_missing_numeric`,
    this does not fill missing values with a placeholder: a row with no
    evidence stays missing (`pd.NA`), not a misleading 0 (a year 0).
    The rounding is a value change, not only a type change: a chosen
    column can be non-integer (a fallback median across several
    buildings) even though the canonical attribute is a whole number.

    Parameters
    ----------
    columns : list of str
        Numeric columns to cast to pandas' nullable ``Int64``. Missing
        columns are skipped.
    """
    curated = state.curated
    for col in columns:
        if col in curated.columns:
            curated[col] = (
                pd.to_numeric(curated[col], errors='coerce').round().astype('Int64')
            )
    state.curated = curated
    return state


# Explicit display precedence for the source-variable block; auto-derived sources
# not listed here sort after the known ones (tolerant lookup via _source_rank).
_SOURCE_RANK = {'parcel': 0, 'overture': 1, 'nsi': 2, 'fema': 3, None: 9}


def _source_rank(source: str | None) -> int:
    return _SOURCE_RANK.get(source, 8)


# Canonical occupancy / enrichment outputs (block 0). Listed explicitly because
# they carry no provenance suffix to key on.
_FINAL_COLUMNS = (
    'occupancy_type',
    'roof_shape',
    'n_stories',
)
# Flag columns -> the flags/viz block (block 2), in this order.
_FLAG_COLUMNS = (
    'occupancy_type_conflict',
    'occupancy_type_review',
    'land_use_class_conflict',
    'land_use_review',
    'manufactured_home_community',
)
_MODIFIERS = ('_all', '_per_area', '_inferred')
_RELATIONAL_COUNT = re.compile(r'^n_.+_per_.+$')
_BARE_ID = re.compile(r'^(.+?)_id(_.+)?$')
_BIG = 10_000


def _attr_rank(name: str) -> float:
    # Float, not int: the registry's fractional sub-ranks (20.1, 20.2)
    # order attributes within one group, and rounding them to their
    # parent rank loses that order.
    from openplaces.core.attribute_registry import get_attribute_order

    rank = get_attribute_order(resolve_attribute_name(name))
    return _BIG if rank is None else rank


def _key_fields(col: str) -> tuple:
    """Return the (block, a, b, c, d) ranking fields for a non-sidecar column.

    Blocks: 0 = canonical/final (incl. m2), with ``priority_on_parcel`` last;
    1 = source variables (relational counts first, then suffixed evidence);
    2 = flags then visualization-only (``*_per_area``).

    A bare id column whose entity prefix is itself an entity-only provenance
    suffix (``parcel_id``, ``parcel_id_local`` — parcels map by ``_parcel``)
    leads that source's evidence group in block 1: the id naming which
    reference the group's columns describe belongs at its head, not stranded
    in block 0 without a registry rank.
    """
    if col == 'priority_on_parcel':
        return (0, _BIG + 1, 0, 0, 0)  # end of the canonical block
    if _RELATIONAL_COUNT.match(col):
        return (1, -1, 0, 0, 0)  # lead the source block
    if col in _FLAG_COLUMNS:
        return (2, _FLAG_COLUMNS.index(col), 0, 0, 0)

    modifier = ''
    base = col
    for mod in _MODIFIERS:
        if base.endswith(mod):
            modifier = mod
            base = base[: -len(mod)]
            break

    if modifier == '_per_area':
        attr, _source = _split_source(base)
        return (2, _BIG, _attr_rank(attr), 0, 0)  # viz, after flags
    if modifier == '_inferred':
        return (2, _BIG, _attr_rank(base.split('_')[0]), 1, 0)
    if col == 'm2':
        return (0, _attr_rank('m2'), 0, 0, 0)
    if col in _FINAL_COLUMNS:
        return (0, _attr_rank(col), 0, 0, 0)

    id_match = _BARE_ID.match(base)
    if id_match:
        source = dict(_provenance_suffixes()).get(f'_{id_match.group(1)}')
        if source is not None:
            # kind -1: lead the source's evidence group (existing kinds:
            # 0 counts, 1 suffixed ids, 2 other attributes)
            return (1, _source_rank(source), -1, _attr_rank(base), 0)

    attr, source = _split_source(base)
    if source is not None:
        kind = 0 if attr.startswith('n_') else (1 if '_id' in attr else 2)
        return (
            1,
            _source_rank(source),
            kind,
            _attr_rank(attr),
            1 if modifier == '_all' else 0,
        )

    return (0, _attr_rank(base), 0, 0, 0)


def _sort_key(col: str, index_of: dict[str, int]) -> tuple:
    """Deterministic sort key.

    Every ``{base}_source`` sidecar is grouped into one provenance band that
    sorts after all canonical columns (block 0) and before the source-variable
    block (block 1), ordered among themselves by their base column's rank.
    An ``{base}_all`` variant whose base column is present sorts immediately
    after that base (its key is the base's key plus a trailing marker), so
    e.g. ``parcel_id_all`` follows ``parcel_id`` even though the bare id
    columns tie on registry rank. A ``{base}_original`` variant (a raw,
    pre-reconciliation value preserved under its own name -- not evidence
    attributed from another entity, so it carries no provenance suffix to key
    on either) follows its base the same way, e.g. ``address_original`` after
    ``address``. Likewise a ``{base}_conflict`` column follows its
    ``{base}_source`` sidecar (``address_conflict`` after ``address_source``),
    unless it has an explicit ``_FLAG_COLUMNS`` slot.
    """
    if col.endswith(SOURCE_SUFFIX):
        # Band 0.5 groups every sidecar between canonical (0) and source (1),
        # ordered among themselves by their base column's rank.
        return (0.5, _key_fields(col[: -len(SOURCE_SUFFIX)]), index_of[col])
    if col.endswith('_all'):
        base = col[: -len('_all')]
        if base in index_of:
            return (*_sort_key(base, index_of), 1)
    if col.endswith('_original'):
        base = col[: -len('_original')]
        if base in index_of:
            return (*_sort_key(base, index_of), 1)
    if col.endswith('_conflict') and col not in _FLAG_COLUMNS:
        sidecar = col[: -len('_conflict')] + SOURCE_SUFFIX
        if sidecar in index_of:
            return (*_sort_key(sidecar, index_of), 1)
    fields = _key_fields(col)
    return (float(fields[0]), fields, index_of[col])


@_register('sort_rows', phase='format')
def sort_rows(state: CurateState, by: list[str]) -> CurateState:
    """Sort rows by *by*, ascending.

    Parameters
    ----------
    by : list of str
        Columns to sort by, in order. Missing columns are ignored.
    """
    curated = state.curated
    columns = [c for c in by if c in curated.columns]
    if not columns:
        return state
    state.curated = curated.sort_values(columns).reset_index(drop=True)
    return state


# Reordering changes no column; removing one is not a write.
@_register('order_columns', phase='format', drops=['{drop}'])
def order_columns(
    state: CurateState,
    overrides: list[str] | None = None,
    drop: list[str] | None = None,
) -> CurateState:
    """Order columns: canonical -> sources -> linked evidence -> flags/viz.

    Four bands: (0) canonical/final variables (incl. ``m2``), ordered by the
    attribute-registry ``sort`` rank, with ``priority_on_parcel`` ending the
    band; (0.5) every ``{col}_source`` provenance sidecar, grouped together and
    ordered by their base column's rank; (1) source variables inherited from
    other entities (relational counts first, then each source's evidence group
    led by its bare id columns — ``parcel_id``/``parcel_id_all``/
    ``parcel_id_local`` head the ``_parcel`` group); (2) flag and
    visualization-only columns (``occupancy_type_conflict``/``_review``,
    ``*_per_area``). An ``{col}_all`` or ``{col}_original`` variant always
    directly follows its base column. ``geometry`` is always kept last.
    Computed from each column's name and the registry, so the recipe needs no
    explicit column list.

    Parameters
    ----------
    overrides : list of str, optional
        Columns to force to the front, in the given order (escape hatch for any
        bespoke placement the rule does not capture). Defaults to none.
    drop : list of str, optional
        Transient columns to remove from the output (e.g. an intermediate used
        only during inference). Defaults to none.
    """
    curated = state.curated
    drop_set = set(drop or [])
    if drop_set:
        curated = curated.drop(columns=[c for c in drop_set if c in curated.columns])
    overrides = overrides or []
    cols = list(curated.columns)
    geom = [c for c in cols if c == 'geometry']
    others = [c for c in cols if c != 'geometry']

    lead = [c for c in overrides if c in others]
    rest = [c for c in others if c not in lead]
    index_of = {c: i for i, c in enumerate(others)}
    rest_sorted = sorted(rest, key=lambda c: _sort_key(c, index_of))

    state.curated = curated[lead + rest_sorted + geom]
    return state
