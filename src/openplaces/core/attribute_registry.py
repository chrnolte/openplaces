"""
Global registry of well-known attributes: their data types, units, default
aggregation functions, output ``sort`` rank, owning ``entity_type``, and the
pipeline ``stage`` that first produces them.  It is the authoritative, codebase
list of canonical attribute names, spanning every entity type (parcel, building,
footprint, transaction, admin, ...) and every pipeline stage (ingest, harmonize,
enrich, curate).  Used to:
  - drive groupby aggregations without hardcoded column lists
  - convert derived columns to the correct pandas dtype (e.g. Categorical)
  - warn when ingested data does not match the expected type
  - order curated output columns deterministically (``sort`` rank)
  - list the canonical attributes for an entity type (:func:`get_attributes`)

``entity_type`` is a scoping tag: blank means the name is shared across entity
types; a value marks a name that is uniquely specific to one type.  Names are
unique, so if a name ever needed a genuinely different definition per entity
type the loader would switch to a composite ``(name, entity_type)`` lookup; that
is not needed today.

The registry is loaded from ``attribute_registry.csv`` (same directory) and
cached on first access.

Three columns describe each attribute for the needs register
(plans/needs-register.md) and are read by no pipeline step:

  - time_class: constant (assumed not to change), series (a source gives
    it over time) or single vintage (one snapshot exists);
  - scope: global, or the places (admin ids of a country or a state,
    such as US, CO or US-FL, joined by ';') where the column has so
    far been imported or analyzed and its definition confirmed. A
    place does not say the concept is limited to it: the aim is
    globally comparable indicators wherever possible, so a scope is
    expected to widen, up to global (maintainer, 2026-11-27);
  - need: the needs-register ids the attribute serves, such as P-01 or
    PR-06, joined by ';'; blank where no stated need names it
    (:func:`list_rows_without_need`).

The loader rejects a blank or unknown time_class, a scope that is
neither global nor admin ids of level 1 or 2, and a malformed need id
(:class:`RegistryValueError`). :func:`find_columns_outside_scope` names
the columns a recipe would write outside the places confirmed so far.

Lookups are keyed on base attribute names only. A caller holding a possibly
provenance-suffixed column (e.g. ``improvement_value_market_parcel``) should resolve
it via :func:`openplaces.recipe.resolve_attribute_name` first. That helper
lives in the higher recipe layer, not here, because the provenance suffix
vocabulary is derived from the recipes directory, which layer 0 cannot import.

One suffix *is* handled here rather than in the recipe layer:
``{base}_source`` provenance sidecars (see :data:`PROVENANCE_SOURCE_SUFFIX`).
Unlike the recipe-derived suffixes above, this one is a fixed literal, not
tied to any particular ingest source, so :func:`get_agg_func` and
:func:`get_data_type` fall back to it generically for any ``{base}_source``
column whose base is itself registered -- no per-column CSV row needed.
"""

from __future__ import annotations

import re
import sys
from functools import cache
from pathlib import Path

import pandas as pd

from .schema import AdminId

_REGISTRY_PATH = Path(__file__).parent / 'attribute_registry.csv'

PROVENANCE_SOURCE_SUFFIX = '_source'

#: Allowed time_class values (needs register, section 3.1).
TIME_CLASSES = ('constant', 'series', 'single vintage')

#: The scope of a column confirmed everywhere. Any other scope is one
#: or more admin ids of a country or a state.
GLOBAL_SCOPE = 'global'

#: Admin levels a place in a scope may have: country (1), state (2).
SCOPE_ADMIN_LEVELS = (1, 2)

#: One needs-register id: an entity prefix, a hyphen, two digits.
NEED_ID_PATTERN = re.compile(r'(P|PR|T|B|DW|F|W|TR|AD|RS|S)-\d{2}')

#: Separator between several ids in one need cell, and between
#: several places in one scope cell.
NEED_SEPARATOR = ';'
SCOPE_SEPARATOR = ';'

#: Columns that describe an attribute for the needs register; no
#: pipeline step reads them, so a change to them changes no output.
DESCRIPTIVE_COLUMNS = ('time_class', 'scope', 'need')


class RegistryValueError(ValueError):
    """A registry row holds a value outside a column's vocabulary."""


@cache
def load_registry() -> pd.DataFrame:
    """Return the attribute registry as a DataFrame indexed by attribute name.

    Raises
    ------
    RegistryValueError
        If a row's time_class is blank or outside `TIME_CLASSES`, its
        scope is neither global nor admin ids of level 1 or 2, or a
        need cell holds an id that is not of the needs-register form
        (P-01, PR-06, ...).
    """
    reg = pd.read_csv(_REGISTRY_PATH).set_index('name')
    validate_registry(reg)
    return reg


_RENAMED_PATH = Path(__file__).parent / 'renamed_attributes.csv'


@cache
def load_renamed_attributes() -> dict[str, str]:
    """Return each deprecated column name mapped to its current name.

    A column the registry renamed keeps its old name here, deprecated,
    so that a table stored before the rename still reads under the new
    name (`rename_stored_columns`). Each row of
    `renamed_attributes.csv` names an old and a new attribute and the
    forms a stored table may carry them in (`_source`, `_parcel`, ...);
    every form is spelled out in the returned mapping, so a lookup is
    exact and no prefix of an unrelated column can match.

    Returns
    -------
    dict
        Old column name, in every listed form, to the new one.
    """
    table = pd.read_csv(_RENAMED_PATH, dtype=str, keep_default_na=False)
    names = {}
    for old, new, forms in zip(
        table['old_name'], table['new_name'], table['forms'], strict=True
    ):
        for form in ['', *filter(None, forms.split(';'))]:
            names[old + form] = new + form
    return names


def rename_stored_columns(columns) -> dict[str, str]:
    """Return the renames a stored table's columns need to read as current.

    Stored tables are never rewritten by a rename. A reader applies
    these renames instead, for each deprecated name present whose new
    name is not: a table that already holds the new name keeps both
    as they are.

    Parameters
    ----------
    columns : iterable of str
        The stored table's column names.

    Returns
    -------
    dict
        Stored name to current name, empty for a current table.
    """
    renamed = load_renamed_attributes()
    present = set(columns)
    return {
        column: renamed[column]
        for column in present
        if column in renamed and renamed[column] not in present
    }


@cache
def _former_bases() -> tuple[tuple[str, str], ...]:
    """Current base name -> former base name, longest current name first."""
    from .tax_class import SPLIT_FROM

    table = pd.read_csv(_RENAMED_PATH, dtype=str, keep_default_na=False)
    bases = dict(zip(table['new_name'], table['old_name'], strict=True))
    bases.update(SPLIT_FROM)
    return tuple(sorted(bases.items(), key=lambda kv: len(kv[0]), reverse=True))


def former_column_name(column: str) -> str:
    """Return *column* as it was named before the registry renamed it.

    The current base name at the start of *column* is replaced by the
    former one, its forms kept (`tax_class_label_parcel` ->
    the former combined label with `_parcel`). A column the split added
    (`tax_class_group`) takes the name of the column it was part of. A
    column no rename touched is returned as it is.

    A rule that relates columns by a shared name prefix reads both
    names through this, so that it relates the same columns as before
    the rename (`io.delivery.redaction`).

    Parameters
    ----------
    column : str
        A current column name.
    """
    for new, old in _former_bases():
        if column == new or column.startswith(f'{new}_'):
            return old + column[len(new) :]
    return column


def parse_scope(cell: object) -> tuple[AdminId, ...] | None:
    """Return the places of a scope cell, or None for global.

    Parameters
    ----------
    cell : object
        A scope value: 'global', or admin ids of level 1 or 2 joined
        by ';' ('US', 'US-FL;US-TX').

    Raises
    ------
    ValueError
        On a blank cell, global combined with places, an id AdminId
        does not parse, or an id of another level.
    """
    if not isinstance(cell, str) or not cell:
        raise ValueError(f'scope {cell!r} is blank')
    if cell == GLOBAL_SCOPE:
        return None
    places = []
    for text in cell.split(SCOPE_SEPARATOR):
        try:
            place = AdminId(text)
        except ValueError:
            place = None
        if (
            place is None
            or str(place) != text
            or len(place.levels) not in SCOPE_ADMIN_LEVELS
        ):
            raise ValueError(
                f'scope {cell!r}: {text!r} is not global or an admin id of '
                f'level {" or ".join(map(str, SCOPE_ADMIN_LEVELS))}'
            )
        places.append(place)
    return tuple(places)


def validate_registry(reg: pd.DataFrame) -> None:
    """Raise if a row's time_class, scope or need is out of vocabulary.

    Parameters
    ----------
    reg : pandas.DataFrame
        The registry, indexed by attribute name.

    Raises
    ------
    RegistryValueError
        Naming every offending row and value.
    """
    problems = []
    for column in DESCRIPTIVE_COLUMNS:
        if column not in reg.columns:
            raise RegistryValueError(f'attribute registry has no {column} column')
    bad = reg[~reg['time_class'].isin(TIME_CLASSES)]
    problems += [
        f'{name}: time_class {value!r} is not one of {TIME_CLASSES}'
        for name, value in bad['time_class'].items()
    ]
    for name, cell in reg['scope'].items():
        try:
            parse_scope(cell)
        except ValueError as error:
            problems.append(f'{name}: {error}')
    for name, cell in reg['need'].dropna().items():
        ids = str(cell).split(NEED_SEPARATOR)
        wrong = [i for i in ids if not NEED_ID_PATTERN.fullmatch(i)]
        if wrong:
            problems.append(f'{name}: need {cell!r} has malformed ids {wrong}')
    if problems:
        raise RegistryValueError('attribute_registry.csv: ' + '; '.join(problems))


def get_time_class(attr: str) -> str | None:
    """Return the time_class of *attr* (a base name), or None if unregistered."""
    reg = load_registry()
    return reg.at[attr, 'time_class'] if attr in reg.index else None


def get_scope(attr: str) -> str | None:
    """Return the scope of *attr* (a base name), or None if unregistered."""
    reg = load_registry()
    return reg.at[attr, 'scope'] if attr in reg.index else None


def find_columns_outside_scope(columns, place) -> dict[str, str]:
    """Return the registered columns whose scope does not yet cover *place*.

    A scope names where a column has so far been imported or analyzed
    and its definition confirmed. A column returned here is not wrong
    for *place*; its definition has not been confirmed there yet
    (:func:`describe_scope_gap` words the invitation to do so).

    Parameters
    ----------
    columns : iterable of str
        Base attribute names (resolve provenance suffixes first, with
        `openplaces.recipe.resolve_attribute_name`). Unregistered names
        are ignored.
    place : AdminId, str or None
        Where the columns are written: an admin id of any level, or
        None or '' for a recipe that covers the world.

    Returns
    -------
    dict
        Column name to its scope cell, for each column whose scope is
        not global and holds no place equal to or containing *place*.
    """
    reg = load_registry()
    place = AdminId(place)
    found = {}
    for column in columns:
        if column not in reg.index:
            continue
        cell = reg.at[column, 'scope']
        places = parse_scope(cell)
        if places is None:
            continue
        if not place.levels or not any(p.is_parent_or_equal_of(place) for p in places):
            found[column] = cell
    return found


def describe_scope_gap(column: str, scope: str, recipe_id: str, place) -> str:
    """Return the invitation to confirm *column* where *recipe_id* writes it.

    Parameters
    ----------
    column, scope : str
        A registered column and its scope cell.
    recipe_id : str
        The recipe that writes the column.
    place : AdminId, str or None
        Where the recipe writes it (None or '' for the whole world).
    """
    where = str(AdminId(place)) or 'every place (a recipe without an admin unit)'
    return (
        f'{column} has so far been confirmed for {scope}. Recipe {recipe_id} '
        f'writes it for {where}. Check that the registry definition holds '
        f'there, then widen the scope of {column} in attribute_registry.csv '
        f'(to global if it holds everywhere).'
    )


def get_needs(attr: str) -> tuple[str, ...]:
    """Return the needs-register ids *attr* serves, in register order.

    Empty for an unregistered name and for a row no stated need names.
    """
    reg = load_registry()
    if attr not in reg.index:
        return ()
    cell = reg.at[attr, 'need']
    return () if pd.isna(cell) else tuple(str(cell).split(NEED_SEPARATOR))


def list_rows_without_need() -> pd.DataFrame:
    """Return the registry rows whose need is blank.

    These rows serve no stated need of the needs register. The list is
    for review, not removal: many are evidence for a needed decision or
    keys that link entities (target architecture, 2.3).

    Returns
    -------
    pandas.DataFrame
        The matching registry rows, indexed by attribute name, in
        registry order.
    """
    reg = load_registry()
    return reg[reg['need'].isna()]


def get_agg_func(attr: str) -> str | None:
    """Return the default aggregation function name for *attr*, or ``None``.

    Falls back to ``'first'`` for an unregistered ``{base}_source``
    provenance sidecar when *base* is itself registered.
    """
    reg = load_registry()
    if attr in reg.index:
        return reg.at[attr, 'aggregation']
    if attr.endswith(PROVENANCE_SOURCE_SUFFIX):
        base = attr[: -len(PROVENANCE_SOURCE_SUFFIX)]
        if base in reg.index:
            return 'first'
    return None


def get_data_type(attr: str) -> str | None:
    """Return the expected data type string for *attr*, or ``None``.

    Falls back to ``'categorical'`` for an unregistered ``{base}_source``
    provenance sidecar when *base* is itself registered.
    """
    reg = load_registry()
    if attr in reg.index:
        return reg.at[attr, 'data_type']
    if attr.endswith(PROVENANCE_SOURCE_SUFFIX):
        base = attr[: -len(PROVENANCE_SOURCE_SUFFIX)]
        if base in reg.index:
            return 'categorical'
    return None


def get_null_placeholder(attr: str) -> object | None:
    """Return the raw sentinel value that means "missing" for *attr*.

    Some sources use a placeholder (e.g. ``0`` for "year never recorded")
    instead of a true null. Declaring it here lets ingestion null it out
    generically for every recipe that maps a column to this attribute --
    current or future -- rather than requiring each recipe to declare its
    own transformation. Returns ``None`` when *attr* has no declared
    placeholder.
    """
    reg = load_registry()
    if attr not in reg.index or 'null_placeholder' not in reg.columns:
        return None
    value = reg.at[attr, 'null_placeholder']
    return None if pd.isna(value) else value


#: Inclusive years a stated construction year can take. A roll's
#: "unknown" sentinels (1 in New Hanover NC, 999 in Currituck NC, 1000
#: in Wayne NC, 3000 and 8505 in Cumberland NJ, 8104 in coastal Texas)
#: fall outside it. One constant, read by every curate guard on
#: `year_built` (buildings, lots, sales) through `resolve_valid_range`,
#: so the three cannot drift apart.
#: Measured 2026-12-09 on US: 12,129 curated lot years fell outside it.
YEAR_BUILT_RANGE = (1500, 2035)

#: Ranges a recipe may name instead of stating two numbers.
NAMED_RANGES = {'YEAR_BUILT_RANGE': YEAR_BUILT_RANGE}


def resolve_valid_range(bounds) -> tuple[float, float]:
    """Return inclusive (min, max) bounds from a recipe's range entry.

    Parameters
    ----------
    bounds : sequence of two numbers or str
        Two numbers, or the name of a range in `NAMED_RANGES`
        (`YEAR_BUILT_RANGE`), so several recipes share one range.

    Raises
    ------
    ValueError
        On an unknown name or an entry that is not two numbers.
    """
    if isinstance(bounds, str):
        if bounds not in NAMED_RANGES:
            raise ValueError(
                f'unknown range {bounds!r}; named ranges: {sorted(NAMED_RANGES)}.'
            )
        bounds = NAMED_RANGES[bounds]
    low, high = bounds
    return float(low), float(high)


# Attributes that name or locate a person: the parties to a deed and a
# property's owner, mailing address included. One definition, because
# two places act on it: an installation may choose to keep these in its
# own curated tables (`config.get_keep_personal_columns`), and a
# delivery withholds them whatever that choice was.
PERSONAL_ATTRIBUTE_PREFIXES = ('owner_', 'grantor', 'grantee')

#: The closed vocabulary of a party's category: the current owner of a
#: parcel or property (`owner_type`) and the buyer and seller of a sale
#: (`buyer_type`, `seller_type`). `public_level_not_stated` is a party a
#: source's code calls public without a level, which no other evidence
#: placed (maintainer's ruling M26 a, 2026-11-28); the five `public_`
#: values are the public ones. `public_regional` is a public body below
#: the state and above the county, for example a metropolitan or
#: multi-county authority (maintainer's ruling M34 states, 2026-11-30);
#: a source's district or authority that may serve less than a county
#: is not regional. `other` is a party with a name that no
#: rule placed; `not_classified` one with no name and no code to read.
PARTY_TYPES = (
    'public_federal',
    'public_state',
    'public_regional',
    'public_local',
    'public_level_not_stated',
    'nonprofit_conservation',
    'nonprofit_other',
    'other',
    'not_classified',
)

#: Owner columns that hold a category about the owner and never a name
#: or an address, so they are not personal although they carry the
#: `owner_` prefix (maintainer's ruling M26, 2026-11-28: "make
#: owner_type an exception, as it contains no personal info for private
#: owners"). Exact names, never a pattern: a name added here is read by
#: `is_personal_attribute` as it is spelled and by nothing else, and the
#: tests pin the set, and that each entry is a registered categorical
#: or the provenance label of one. Each maps to its closed vocabulary
#: where the registry can state one, None where the values are a
#: source's own codes or provenance labels.
#:
#: - `owner_type`: the owner's category in `PARTY_TYPES`.
#: - `owner_public_code`: Florida's public-owner code (the DOR roll's
#:   PUBLIC_LND: federal, state, county, municipal, special district,
#:   water management district, the state's TIITF, railroad, other
#:   public land), blank on a private owner's row.
#: - `owner_type_source`, `owner_public_code_source`: the provenance
#:   label of each, a fixed phrase or a source id that says which
#:   evidence decided, never a name (maintainer's ruling M39,
#:   2026-11-30: "m39 exempt"). A companion of an exception is
#:   personal unless its own exact name is listed here
#:   (`openplaces.recipe.is_personal_column`).
NON_PERSONAL_OWNER_ATTRIBUTES: dict[str, tuple[str, ...] | None] = {
    'owner_type': PARTY_TYPES,
    'owner_public_code': None,
    'owner_type_source': None,
    'owner_public_code_source': None,
}


def is_personal_attribute(attr: str) -> bool:
    """Return whether *attr* names or locates a person.

    True for an attribute starting with `owner_`, `grantor` or
    `grantee`, except the exact names in
    `NON_PERSONAL_OWNER_ATTRIBUTES`, which state a category about the
    owner (`owner_type`) or its provenance label and no name. This
    function compares the name it is given; the guards read a column
    through `openplaces.recipe.is_personal_column`, under which a
    suffixed form of an exception (`owner_type_parcel`) stays personal
    unless its own name is listed.

    Parameters
    ----------
    attr : str
        A registry attribute name, already stripped of any provenance
        suffix (see `openplaces.recipe.resolve_attribute_name`).
    """
    attr = str(attr)
    if attr in NON_PERSONAL_OWNER_ATTRIBUTES:
        return False
    return attr.startswith(PERSONAL_ATTRIBUTE_PREFIXES)


def get_categorical_attrs() -> frozenset[str]:
    """Return the set of attribute names whose ``data_type`` is ``'categorical'``."""
    reg = load_registry()
    return frozenset(reg.index[reg['data_type'] == 'categorical'])


def get_attributes(
    entity_type: str | None = None, stage: str | None = None
) -> pd.DataFrame:
    """Return registry rows for an entity type and/or pipeline stage.

    The canonical attributes that apply to a given entity type are the rows
    tagged with that ``entity_type`` plus the shared rows (blank ``entity_type``),
    which apply to every entity type. ``stage`` filters the same way, but a blank
    ``stage`` means ingest/general and is only returned when no stage is
    requested (it is not treated as matching every stage).

    Parameters
    ----------
    entity_type : str, optional
        Entity type to select (e.g. ``'parcel'``). When ``None``, no entity
        filtering is applied. When given, shared (untagged) attributes are
        always included.
    stage : str, optional
        Pipeline stage to select (``'harmonize'``, ``'enrich'``, ``'curate'``).
        When ``None``, no stage filtering is applied.

    Returns
    -------
    pandas.DataFrame
        The matching subset of the registry, indexed by attribute name.
    """
    reg = load_registry()
    result = reg
    if entity_type is not None and 'entity_type' in reg.columns:
        et = reg['entity_type']
        result = result[et.isna() | (et == entity_type)]
    if stage is not None and 'stage' in reg.columns:
        result = result[result['stage'] == stage]
    return result


def get_attribute_order(attr: str) -> float | None:
    """Return the registry ``sort`` rank for *attr*, or ``None`` if unset.

    The rank gives the intra-phase ordering of attributes used by the curation
    ``order_columns`` step. Lower ranks come first.

    The rank is returned as a float, not an int. The CSV uses fractional
    sub-ranks (20.1, 20.2, 20.3 for the land-value variants; 21.1, 21.2)
    to order attributes within one group, and truncating them collapsed
    every sub-rank onto its parent, leaving the intended order to fall
    back to incoming column order.
    """
    reg = load_registry()
    if attr not in reg.index or 'sort' not in reg.columns:
        return None
    value = reg.at[attr, 'sort']
    return None if pd.isna(value) else float(value)


def main() -> int:
    """Print the registry rows serving no stated need, one per line."""
    rows = list_rows_without_need()
    for name, entity_type in rows['entity_type'].fillna('').items():
        print(f'{name}\t{entity_type}')
    print(f'{len(rows)} of {len(load_registry())} rows serve no stated need')
    return 0


if __name__ == '__main__':
    sys.exit(main())
