"""Registered curation step that writes a party's category, never its name.

`classify_party_type` writes one categorical column on every row: the
current owner of a parcel or property (`owner_type`), or the buyer or
seller of a sale (`buyer_type`, `seller_type`), in the closed
vocabulary `core.attribute_registry.PARTY_TYPES`. It reads the evidence
of the row itself, in a fixed order, and the first line that holds
decides:

1. the source's own codes (Florida's DOR use codes 83 to 89 and its
   public-owner code), mapped per state in a sidecar;
2. the protected-area owner type where an enrichment has put it on the
   parcel and that enrichment's own public-land flag is set (or its
   share reaches the stated minimum);
3. exact name rules on the same record: an exact list of organizations,
   then the registered non-profit list built from the IRS register and
   PAD-US (`registered_nonprofits`), then regular expressions naming a
   public body or a legal form, each limited to the places its scope
   names;
4. `public_level_not_stated` where a code or a protected-area owner
   type called the party public without a level and nothing above
   placed it, `other` where a name
   exists and nothing matched, `not_classified` where there is no name
   and no code.

Why this order, and not a vote: a code is the source's own statement,
and the survey that led here measured it far ahead of names (of the
parcels a Florida DEP deal covers, 96.6% on Lake and 87.3% on Polk carry
a government use code, while the old name rules called most of them
private; plans/public-and-nonprofit-acquisitions.md). No line is
weighted against another and nothing is scored: the first line that
holds decides, as `pick_first_value` does.

Why exact names and fixed patterns, and no similarity: a name is
compared with a list of organizations and with fixed patterns on the
same record only. No owner is linked to another owner, no organization
id or canonical name is written, and no row is filled from another row
(design limits L11, L25; L14, L17, L19 and L28 for the matching).

Names stay inside the step. It writes the category and a
`{column}_source` label of the evidence that decided, never a name, a
pattern's match or an organization; its verbose output is counts by
category and by evidence.

The label is a plain phrase with the column in brackets, as the
provenance labels are (maintainer, 2026-11-27: no `+` notation, the
source in brackets): `source code (use_group_code)`, `protected areas
database (owner type)`, `organization list`, `name in the registered
non-profit list`, `name rule`, `name present, no rule matched`, `no name
and no code`, `code states public, no level (use_group_code)`. The
cells are decided, not filled, so no label says `imputed`. A phrase
holds no `+`, `.` or `/`, so the readers that split a label into parts
(`core.provenance.label_parts`, delivery redaction) see one part that
names no source and no layer; a restricted roll's categories are
withheld through the recipe's `share: derived_from:` declaration
instead (redaction rule 7).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache

import pandas as pd

from openplaces.core.attribute_registry import PARTY_TYPES
from openplaces.core.schema import AdminId
from openplaces.io.curator import CurateState, _register

#: A code table's mark for a code that says the owner is public without
#: saying which level (Florida's 80, vacant governmental), and the
#: vocabulary value such a row takes. The code decides nothing at its
#: own line; if no later line places the row, it is
#: `public_level_not_stated` rather than `other` (ruling M26 a,
#: 2026-11-28).
LEVEL_NOT_STATED = 'public_level_not_stated'
#: The values a code or a rule may place a row at directly.
_PLACING_TYPES = tuple(t for t in PARTY_TYPES if t != LEVEL_NOT_STATED)

#: The `{column}_source` labels: which evidence decided, in words.
#: `{column}` is the code column that decided (`use_group_code`).
CODE_LABEL = 'source code ({column})'
PROTECTED_AREA_LABEL = 'protected areas database (owner type)'
ORGANIZATION_LABEL = 'organization list'
REGISTERED_LIST_LABEL = 'name in the registered non-profit list'
NAME_RULE_LABEL = 'name rule'
NAME_WITHOUT_RULE_LABEL = 'name present, no rule matched'
NO_NAME_LABEL = 'no name and no code'
#: A code calls the owner public, no later line placed it at a level,
#: so it is public_level_not_stated.
LEVEL_NOT_STATED_LABEL = 'code states public, no level ({column})'

#: Every label the step writes by itself, for tests and pages that list
#: them; a protected-area specification may name its own (`label`).
LABELS = (
    CODE_LABEL,
    PROTECTED_AREA_LABEL,
    ORGANIZATION_LABEL,
    REGISTERED_LIST_LABEL,
    NAME_RULE_LABEL,
    NAME_WITHOUT_RULE_LABEL,
    NO_NAME_LABEL,
    LEVEL_NOT_STATED_LABEL,
)

#: A name is read up to this length. A long string under a pattern with
#: several wildcards took hours in the project this rule table was
#: ported from (places, lib/pc.guess_orgtypes).
MAX_NAME_LENGTH = 255

_NOT_ALPHANUMERIC = re.compile(r'[^A-Z0-9]+')
# Words around an organization's name that do not tell one
# organization from another: a leading or trailing article and the
# trailing legal form. Stripped from both sides of an exact comparison.
_LEADING_WORDS = ('THE ',)
_TRAILING_WORDS = (' THE', ' INC', ' INCORPORATED')


@dataclass(frozen=True)
class NameRule:
    """One row of a name-rule table.

    Parameters
    ----------
    party_type : str
        The category the row asserts, one of `PARTY_TYPES`.
    pattern : re.Pattern
        Searched in the upper-cased name.
    scope : AdminId
        Where the row applies: a country (`US`) or a state (`US-FL`).
    """

    party_type: str
    pattern: re.Pattern
    scope: AdminId

    def applies_in(self, admin_id: AdminId) -> bool:
        """Whether the row's scope covers *admin_id*."""
        return self.scope.is_parent_or_equal_of(admin_id)


def normalize_organization_name(text) -> str:
    """Return *text* as an exact-comparison key for an organization.

    Upper case, every run of characters other than letters and digits
    as one space, and a leading `THE` and a trailing `THE`, `INC` or
    `INCORPORATED` removed. Nothing else changes: two names that differ
    in any other word are different keys.
    """
    key = _NOT_ALPHANUMERIC.sub(' ', str(text).upper()).strip()
    changed = True
    while changed:
        changed = False
        for word in _LEADING_WORDS:
            if key.startswith(word):
                key, changed = key[len(word) :].strip(), True
        for word in _TRAILING_WORDS:
            if key.endswith(word):
                key, changed = key[: -len(word)].strip(), True
    return key


def _read_sidecar(
    sidecar_id: str, required: tuple[str, ...], **read_kwargs
) -> pd.DataFrame:
    """Read a sidecar table by its id, every cell as text."""
    from openplaces.recipe import get_recipe_by_id

    table = get_recipe_by_id(
        sidecar_id, dtype=str, keep_default_na=False, **read_kwargs
    )
    missing = [c for c in required if c not in table.columns]
    if missing:
        raise KeyError(
            f'{sidecar_id} has no {missing} column(s); found {list(table.columns)}.'
        )
    return table


def _check_party_types(sidecar_id: str, values, allowed) -> None:
    wrong = sorted({v for v in values if v not in allowed})
    if wrong:
        raise ValueError(
            f'{sidecar_id}: party_type {wrong} outside the vocabulary {allowed}.'
        )


@cache
def load_code_table(sidecar_id: str) -> tuple[tuple[str, dict[str, str]], ...]:
    """Load a code table: per source column, its codes' categories.

    Parameters
    ----------
    sidecar_id : str
        A sidecar with the columns `column`, `value` and `party_type`
        (a `PARTY_TYPES` value; `LEVEL_NOT_STATED` for a code that
        states no level, which places the row only where no later line
        does). A code is compared
        with the cell as it stands, stripped, so a table lists a
        source's labels and its raw codes alike.

    Returns
    -------
    tuple of (str, dict)
        The source columns in the order they first appear, each with
        its value-to-category mapping. That order is the order in which
        the columns are consulted.
    """
    table = _read_sidecar(sidecar_id, ('column', 'value', 'party_type'))
    _check_party_types(sidecar_id, table['party_type'], PARTY_TYPES)
    columns: dict[str, dict[str, str]] = {}
    for row in table.itertuples(index=False):
        mapping = columns.setdefault(row.column.strip(), {})
        value = row.value.strip()
        if value in mapping and mapping[value] != row.party_type:
            raise ValueError(
                f'{sidecar_id}: {row.column} {value!r} is mapped twice, to '
                f'{mapping[value]!r} and {row.party_type!r}.'
            )
        mapping[value] = row.party_type
    return tuple(columns.items())


@cache
def load_name_rules(sidecar_id: str) -> tuple[NameRule, ...]:
    """Load a name-rule table, in file order.

    Parameters
    ----------
    sidecar_id : str
        A sidecar with the columns `party_type`, `pattern` (a regular
        expression, searched in the upper-cased name) and `scope` (a
        country or a state admin id).

    Raises
    ------
    ValueError
        On a category outside `PARTY_TYPES`, `not_classified` (a name
        rule always reads a name) or `public_level_not_stated` (only a
        code says that), a pattern that does not compile or a scope that
        is no admin id.
    """
    table = _read_sidecar(sidecar_id, ('party_type', 'pattern', 'scope'))
    allowed = tuple(t for t in _PLACING_TYPES if t != 'not_classified')
    _check_party_types(sidecar_id, table['party_type'], allowed)
    rules = []
    for row in table.itertuples(index=False):
        try:
            pattern = re.compile(row.pattern)
        except re.error as error:
            raise ValueError(
                f'{sidecar_id}: pattern {row.pattern!r} does not compile ({error}).'
            ) from error
        rules.append(NameRule(row.party_type, pattern, AdminId(row.scope.strip())))
    return tuple(rules)


@cache
def load_organizations(sidecar_id: str) -> tuple[tuple[str, str, AdminId], ...]:
    """Load an organization list: (normalized name, category, scope).

    Parameters
    ----------
    sidecar_id : str
        A sidecar with the columns `name`, `party_type` and `scope`.
        Each name is compared exactly, after
        `normalize_organization_name` on both sides.
    """
    table = _read_sidecar(sidecar_id, ('name', 'party_type', 'scope'))
    allowed = tuple(t for t in _PLACING_TYPES if t not in ('other', 'not_classified'))
    _check_party_types(sidecar_id, table['party_type'], allowed)
    return tuple(
        (normalize_organization_name(row.name), row.party_type, AdminId(row.scope))
        for row in table.itertuples(index=False)
    )


#: The columns of the registered non-profit list, and the only ones it
#: may hold: no register id, row id or canonical name (design limit
#: L11).
REGISTERED_LIST_COLUMNS = ('name', 'scope', 'party_type', 'source')
#: The categories a row of the registered non-profit list may yield.
REGISTERED_LIST_TYPES = ('nonprofit_conservation', 'nonprofit_other')


@cache
def load_registered_nonprofits(
    sidecar_id: str,
) -> tuple[tuple[str, str, AdminId], ...]:
    """Load the registered non-profit list: (normalized name, category, state).

    Parameters
    ----------
    sidecar_id : str
        A sidecar with exactly the columns `name`, `scope` (a state's
        admin id, `US-FL`), `party_type` (`nonprofit_conservation` or
        `nonprofit_other`) and `source`, lines starting with `#` being
        comments; built by `io.curator.registered_nonprofits` from names
        the IRS exempt-organizations register holds.

    Raises
    ------
    ValueError
        On a column beyond the four, a category outside the two, a scope
        that is not a state, or a name listed twice for one state.
    """
    table = _read_sidecar(sidecar_id, REGISTERED_LIST_COLUMNS, comment='#')
    extra = [c for c in table.columns if c not in REGISTERED_LIST_COLUMNS]
    if extra:
        raise ValueError(
            f'{sidecar_id}: columns {extra} beyond {REGISTERED_LIST_COLUMNS}.'
        )
    _check_party_types(sidecar_id, table['party_type'], REGISTERED_LIST_TYPES)
    rows = []
    for row in table.itertuples(index=False):
        scope = AdminId(row.scope.strip())
        if len(scope.levels) != 2:
            raise ValueError(f'{sidecar_id}: scope {row.scope!r} is not a state.')
        rows.append((normalize_organization_name(row.name), row.party_type, scope))
    keys = [(key, scope) for key, _, scope in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f'{sidecar_id}: a name is listed twice for one state.')
    return tuple(rows)


def classify_names(
    names: pd.Series,
    admin_id,
    name_rules: str,
    organizations: str | None = None,
    registered_nonprofits: str | None = None,
) -> pd.DataFrame:
    """Return each distinct name's category and the kind of rule that set it.

    The organization list is consulted first, then the registered
    non-profit list, then the name rules in file order; the first that
    names the name decides. Entries whose scope does not cover
    *admin_id* are skipped.

    Parameters
    ----------
    names : pandas.Series
        Names, non-empty.
    admin_id : AdminId or str
        The unit being curated.
    name_rules, organizations, registered_nonprofits : str
        Sidecar ids (see `load_name_rules`, `load_organizations`,
        `load_registered_nonprofits`).

    Returns
    -------
    pandas.DataFrame
        Indexed by the distinct names, with `party_type` and `token`
        (the label of the list or `name rule`), both missing where
        nothing matched.
    """
    admin_id = AdminId(admin_id)
    distinct = pd.Index(names.dropna().unique())
    party = pd.Series(pd.NA, index=distinct, dtype=object)
    token = pd.Series(pd.NA, index=distinct, dtype=object)
    lists = []
    if organizations:
        lists.append(
            (
                {
                    key: kind
                    for key, kind, scope in load_organizations(organizations)
                    if scope.is_parent_or_equal_of(admin_id)
                },
                ORGANIZATION_LABEL,
            )
        )
    if registered_nonprofits:
        lists.append(
            (
                {
                    key: kind
                    for key, kind, scope in load_registered_nonprofits(
                        registered_nonprofits
                    )
                    if scope.is_parent_or_equal_of(admin_id)
                },
                REGISTERED_LIST_LABEL,
            )
        )
    if lists:
        keys = pd.Series(distinct, index=distinct).map(normalize_organization_name)
    for listed, label in lists:
        hit = keys.map(listed)
        found = hit.notna() & party.isna()
        party[found] = hit[found]
        token[found] = label
    text = pd.Series(distinct, index=distinct, dtype=object).map(
        lambda n: str(n).upper()[:MAX_NAME_LENGTH]
    )
    for rule in load_name_rules(name_rules):
        if not rule.applies_in(admin_id):
            continue
        open_rows = party.isna()
        if not open_rows.any():
            break
        hit = text[open_rows].map(lambda n, p=rule.pattern: p.search(n) is not None)
        hit = hit[hit]
        party[hit.index] = rule.party_type
        token[hit.index] = NAME_RULE_LABEL
    return pd.DataFrame({'party_type': party, 'token': token})


def _first_name(curated: pd.DataFrame, name_columns: list[str]) -> pd.Series:
    """Each row's first non-empty name among *name_columns*, else missing."""
    name = pd.Series(pd.NA, index=curated.index, dtype=object)
    for column in name_columns:
        if column not in curated.columns:
            continue
        text = curated[column].astype('string').str.strip()
        has = text.notna() & text.str.contains(r'[A-Za-z0-9]', regex=True).fillna(False)
        fill = name.isna() & has
        name[fill] = text[fill].astype(object)
    return name


def _declared_reads(args) -> list[str]:
    """Columns read besides the names: code columns and the area pair."""
    names = []
    if args.get('codes'):
        try:
            names += [column for column, _ in load_code_table(args['codes'])]
        except (OSError, KeyError, ValueError):
            pass
    for area in _area_specs(args.get('protected_area')):
        keys = ('flag_column', 'share_column', 'owner_type_column')
        names += [area[k] for k in keys if k in area]
    return names


def _area_specs(protected_area) -> list[dict]:
    """The protected-area specifications, as a list, in their order."""
    if not protected_area:
        return []
    if isinstance(protected_area, dict):
        return [protected_area]
    return list(protected_area)


def _area_condition(curated: pd.DataFrame, area: dict) -> pd.Series | None:
    """Rows where a protected-area specification may decide, or None.

    A `flag_column` the enrichment set at its own threshold, or else a
    `share_column` at least `min_share`. None where the column is absent
    (the line is silent there).

    Raises
    ------
    ValueError
        If the specification names neither, or a share without a
        `min_share`.
    """
    flag, share = area.get('flag_column'), area.get('share_column')
    if flag:
        if flag not in curated.columns:
            return None
        return curated[flag].astype('boolean').fillna(False).astype(bool)
    if share:
        if 'min_share' not in area:
            raise ValueError(f'protected_area on {share!r} needs a min_share.')
        if share not in curated.columns:
            return None
        values = pd.to_numeric(curated[share], errors='coerce')
        return values.ge(float(area['min_share'])).fillna(False).astype(bool)
    raise ValueError('protected_area needs a flag_column or a share_column.')


# Writes the category and its label on every row, so it decides the
# column (the step is its one decider in each recipe).
@_register(
    'classify_party_type',
    phase='infer',
    reads=['{name_columns}', _declared_reads],
    writes=['{column}', '{column}_source'],
    decides=['{column}'],
)
def classify_party_type(
    state: CurateState,
    column: str,
    name_columns: list[str],
    name_rules: str,
    organizations: str | None = None,
    codes: str | None = None,
    protected_area: dict | list[dict] | None = None,
    registered_nonprofits: str | None = None,
) -> CurateState:
    """Write a party's category from the row's own codes, then its name.

    The evidence is read in this order, and the first line that places
    the row decides; its `{column}_source` says which line, as a plain
    phrase:

    1. *codes*: each source column of the code table in turn
       (`source code (use_group_code)`). A code marked
       `LEVEL_NOT_STATED` (public, no level) decides nothing here.
    2. *protected_area*: each specification in turn, the owner type of
       the protected land covering most of the parcel, where the
       enrichment's flag is set or the share reaches its minimum
       (`protected areas database (owner type)`, or the
       specification's own label). An owner type mapped to
       `LEVEL_NOT_STATED` decides nothing here, as a code does.
    3. The first non-empty name among *name_columns*: the organization
       list, then the registered non-profit list for the unit's state
       (its row's category, `nonprofit_conservation` or
       `nonprofit_other`), then the name rules (`organization list`,
       `name in the registered non-profit list`, `name rule`). A
       registered name therefore decides a row whose code or layer type
       said public without a level, as a name rule does.
    4. A public code or protected-area owner type without a level and
       nothing else: `public_level_not_stated` (`code states public, no
       level (use_group_code)`, the column named being the one that
       stated it). A name and nothing else: `other` (`name
       present, no rule matched`). Neither: `not_classified` (`no name
       and no code`).

    Only the row's own cells are read: a party is never filled from
    another row, a parcel, or a previous owner.

    Parameters
    ----------
    column : str
        The column to write (`owner_type`, `buyer_type`, `seller_type`).
    name_columns : list of str
        Name columns, in order (`[owner_name]`, `[grantee]`). Absent
        columns are skipped; a row with no name in any of them has none.
    name_rules : str
        Sidecar id of the name-rule table (`load_name_rules`).
    organizations : str, optional
        Sidecar id of the exact organization list (`load_organizations`).
    codes : str, optional
        Sidecar id of a state's code table (`load_code_table`); a state
        patch sets it.
    protected_area : dict or list of dict, optional
        One specification or several, tried in order. Each holds
        `owner_type_column` (the owner type of the polygon covering
        most of the parcel), `mapping` (owner type to category, a
        `PARTY_TYPES` value; a type not listed decides nothing, and one
        mapped to `LEVEL_NOT_STATED` places the row only where no later
        line does), and the condition: `flag_column`
        (true where the enrichment's own threshold is met) or
        `share_column` with `min_share` (for a layer whose enrichment
        writes a share and no flag). `label` names the line in
        `{column}_source` (default `protected areas database (owner
        type)`). Absent columns make a specification silent.
    registered_nonprofits : str, optional
        Sidecar id of the registered non-profit list
        (`load_registered_nonprofits`): names the IRS exempt-organizations
        register holds, each scoped to the state that lists it and
        carrying the category it yields.

    Raises
    ------
    ValueError
        If a protected-area mapping holds a value outside `PARTY_TYPES`.
    """
    curated = state.curated
    index = curated.index
    result = pd.Series(pd.NA, index=index, dtype=object)
    token = pd.Series(pd.NA, index=index, dtype=object)
    level_unstated = pd.Series(pd.NA, index=index, dtype=object)

    for code_column, mapping in load_code_table(codes) if codes else ():
        if code_column not in curated.columns:
            continue
        stated = (
            curated[code_column].astype('string').str.strip().map(mapping)
        ).astype(object)
        placed = result.isna() & stated.isin(_PLACING_TYPES)
        result[placed] = stated[placed]
        token[placed] = CODE_LABEL.format(column=code_column)
        unstated = (
            result.isna() & level_unstated.isna() & stated.isin([LEVEL_NOT_STATED])
        )
        level_unstated[unstated] = code_column

    for area in _area_specs(protected_area):
        kind = area.get('owner_type_column')
        mapping = area.get('mapping') or {}
        _check_party_types(f'protected_area on {kind!r}', mapping.values(), PARTY_TYPES)
        is_set = _area_condition(curated, area)
        if is_set is None or kind not in curated.columns:
            continue
        stated = (curated[kind].astype('string').str.strip().map(mapping)).astype(
            object
        )
        placed = result.isna() & is_set & stated.isin(_PLACING_TYPES)
        result[placed] = stated[placed]
        token[placed] = area.get('label') or PROTECTED_AREA_LABEL
        # A layer's type that is certainly public but states no level
        # (a special district) decides nothing here, as a code does.
        unstated = (
            result.isna()
            & level_unstated.isna()
            & is_set
            & stated.isin([LEVEL_NOT_STATED])
        )
        level_unstated[unstated] = kind

    name = _first_name(curated, name_columns)
    open_named = result.isna() & name.notna()
    if open_named.any():
        decided = classify_names(
            name[open_named],
            state.admin_id,
            name_rules,
            organizations,
            registered_nonprofits,
        )
        on_rows = decided.reindex(name[open_named].to_numpy())
        on_rows.index = name[open_named].index
        placed = on_rows['party_type'].notna()
        placed_index = on_rows.index[placed]
        result[placed_index] = on_rows.loc[placed, 'party_type']
        token[placed_index] = on_rows.loc[placed, 'token']

    rest = result.isna()
    by_code = rest & level_unstated.notna()
    result[by_code] = LEVEL_NOT_STATED
    token[by_code] = level_unstated[by_code].map(
        lambda c: LEVEL_NOT_STATED_LABEL.format(column=c)
    )
    named = result.isna() & name.notna()
    result[named] = 'other'
    token[named] = NAME_WITHOUT_RULE_LABEL
    nameless = result.isna()
    result[nameless] = 'not_classified'
    token[nameless] = NO_NAME_LABEL

    curated[column] = result
    curated[f'{column}_source'] = token
    state.curated = curated
    if state.verbose:
        counts = result.value_counts().to_dict()
        lines = token.value_counts().to_dict()
        print(f'  classify_party_type: {column} by category {counts}')
        print(f'  classify_party_type: {column} by evidence {lines}')
    return state
