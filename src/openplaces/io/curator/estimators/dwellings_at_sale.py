"""Decide each sale's dwelling count at the sale date
(plans/dwellings-at-sale-date.md, ruling D1, 2026-12-10)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from openplaces.core.provenance import ImputationMethod
from openplaces.io.curator import CurateState, _register

#: The reasons `decide_dwellings_at_sale` writes, one on every row, in
#: the order of its rules (rule 1 has two, the roll and the sale).
AT_SALE_DWELLING_REASONS = (
    'stated_by_roll',
    'stated_by_sale',
    'nothing_stood',
    'built_after_sale',
    'changed_after_sale',
    'assumed_unchanged',
    'no_count',
)


def _column_of(spec: dict | None) -> list[str]:
    return [spec['column']] if isinstance(spec, dict) and spec.get('column') else []


def _named(*names: str) -> object:
    """A declaration entry naming optional parameters' columns."""

    def entry(args) -> list[str]:
        found = []
        for name in names:
            value = args.get(name)
            if isinstance(value, dict):
                found += _column_of(value)
            elif isinstance(value, str):
                found.append(value)
        return found

    return entry


def _holds(curated: pd.DataFrame, spec: dict | None) -> pd.Series:
    """Rows where `spec['column']` equals `spec['equals']` (or one of
    a list). A column the table lacks holds on no row."""
    if not spec or spec.get('column') not in curated.columns:
        return pd.Series(False, index=curated.index)
    wanted = spec['equals']
    wanted = list(wanted) if isinstance(wanted, list | tuple) else [wanted]
    values = curated[spec['column']].astype(object)
    return values.isin(wanted).fillna(False).astype(bool)


def _number(curated: pd.DataFrame, column: str | None) -> pd.Series:
    if column and column in curated.columns:
        return pd.to_numeric(curated[column], errors='coerce').astype(float)
    return pd.Series(np.nan, index=curated.index, dtype=float)


def _keys(join_key: str | list[str] | None) -> list[str]:
    if join_key is None:
        return []
    return [join_key] if isinstance(join_key, str) else list(join_key)


def _panel_keys(args) -> list[str]:
    """The sale's keys, where the step reads a panel."""
    return _keys(args.get('join_key')) if args.get('recipe_id') else []


def _current_value_labels(curated: pd.DataFrame, current_side: str) -> pd.Series:
    """Today's count's label, marked as carried to the sale date."""
    from openplaces.core.provenance import mark_imputed

    method = ImputationMethod.CURRENT_VALUE
    if current_side not in curated.columns:
        return pd.Series(mark_imputed(None, method), index=curated.index, dtype=object)
    routes = curated[current_side].astype(object)
    filled = {route: mark_imputed(route, method) for route in routes.dropna().unique()}
    out = routes.map(filled).astype(object)
    return out.where(routes.notna(), mark_imputed(None, method))


def _key_text(values: pd.Series, normalize: bool) -> pd.Series:
    from openplaces.io.sale_records import normalized_text

    text = normalized_text(values) if normalize else values.astype('string')
    return text.astype('string').where(values.notna())


def _read_panel(
    admin_id,
    recipe_id: str,
    keys: list[str],
    vintage_column: str,
    count_column: str,
    vintage_offset_years: int,
    normalize_key: bool,
) -> pd.DataFrame | None:
    """The panel's keys, valuation year and count, long; None without one.

    One row per key and year: `_key_name`, `_key`, `_date` (the year of
    the valuation date, *vintage_column* plus *vintage_offset_years*),
    `_n` (the count as the roll states it, missing where it states
    none).
    """
    from openplaces.io.harmonizer.source_outputs import refuse_stale_value_columns
    from openplaces.io.readers import get_entities

    refuse_stale_value_columns(recipe_id, admin_id, 'decide_dwellings_at_sale')
    wanted = list(dict.fromkeys([*keys, vintage_column, count_column]))
    try:
        ref = get_entities(recipe_id, admin_id=admin_id, columns=wanted)
    except (FileNotFoundError, OSError, KeyError, ValueError):
        # A column the roll lacks fails the narrow read; read it whole
        # and keep what it has, as the roll joins do.
        try:
            ref = get_entities(recipe_id, admin_id=admin_id)
        except (FileNotFoundError, OSError, KeyError, ValueError):
            return None
    if ref is None or vintage_column not in ref.columns:
        return None
    if count_column not in ref.columns:
        return None
    date = pd.to_numeric(ref[vintage_column], errors='coerce') + vintage_offset_years
    count = pd.to_numeric(ref[count_column], errors='coerce').astype(float)
    parts = []
    for key in keys:
        if key not in ref.columns:
            continue
        part = pd.DataFrame(
            {
                '_key_name': key,
                '_key': _key_text(ref[key], normalize_key),
                '_date': date.astype(float),
                '_n': count,
            }
        ).dropna(subset=['_key', '_date'])
        parts.append(part)
    if not parts:
        return None
    return pd.concat(parts, ignore_index=True)


def _place_sales(
    curated: pd.DataFrame,
    keys: list[str],
    panel: pd.DataFrame,
    normalize_key: bool,
) -> pd.DataFrame:
    """Each sale's key: the first of *keys* the sale states and the
    panel holds in any year, compared exactly (as the roll joins try
    them). Columns `_key_name`, `_key`; sales the panel does not hold
    are left out."""
    placed = []
    remaining = curated.index
    for key in keys:
        if key not in curated.columns or not len(remaining):
            continue
        held = panel.loc[panel['_key_name'] == key, '_key']
        text = _key_text(curated.loc[remaining, key], normalize_key)
        hit = text.notna() & text.isin(set(held.dropna()))
        if hit.any():
            placed.append(
                pd.DataFrame(
                    {'_key_name': key, '_key': text[hit]}, index=text.index[hit]
                )
            )
            remaining = remaining.difference(text.index[hit])
    if not placed:
        return pd.DataFrame(columns=['_key_name', '_key'])
    return pd.concat(placed)


def _roll_at_vintage(
    curated: pd.DataFrame,
    rows: pd.Index,
    keys: list[str],
    panel: pd.DataFrame,
    dates: pd.Series,
    normalize_key: bool,
) -> tuple[pd.Series, pd.Series]:
    """The count the panel states for each of *rows* at *dates*, by
    the first key that finds a panel row there (missing where the row
    states no count), and whether a row was found."""
    out = pd.Series(np.nan, index=rows, dtype=float)
    found = pd.Series(False, index=rows)
    for key in keys:
        if key not in curated.columns:
            continue
        todo = rows[~found.to_numpy()]
        if not len(todo):
            break
        left = pd.DataFrame(
            {
                '_key': _key_text(curated.loc[todo, key], normalize_key),
                '_date': dates.reindex(todo).to_numpy(),
            },
            index=todo,
        ).dropna()
        if left.empty:
            continue
        right = panel.loc[panel['_key_name'] == key, ['_key', '_date', '_n']]
        right = right.drop_duplicates(subset=['_key', '_date'])
        hit = left.reset_index(names='_row').merge(
            right, on=['_key', '_date'], how='inner'
        )
        if hit.empty:
            continue
        hit = hit.set_index('_row')
        out.loc[hit.index] = hit['_n'].to_numpy()
        found.loc[hit.index] = True
    return out, found


def _later_rolls(
    placed: pd.DataFrame,
    sale_year: pd.Series,
    panel: pd.DataFrame,
) -> pd.DataFrame:
    """For each placed sale, the rolls dated after its year that state
    a count: the nearest one's count (`next_n`) and the lowest and
    highest count any of them states (`low_n`, `high_n`). Sales with no
    such roll are left out."""
    stated = panel.dropna(subset=['_n'])
    if placed.empty or stated.empty:
        return pd.DataFrame(columns=['next_n', 'low_n', 'high_n'])
    stated = stated.sort_values(['_key_name', '_key', '_date'], kind='stable')
    # Lowest and highest count from each roll on: the running minimum
    # and maximum within each key, taken from the last roll backward.
    backward = stated.iloc[::-1].groupby(['_key_name', '_key'], sort=False)['_n']
    stated = stated.assign(low_n=backward.cummin(), high_n=backward.cummax())
    left = placed.assign(_year=sale_year.reindex(placed.index).astype(float))
    left = left.dropna(subset=['_year'])
    pieces = []
    for key_name, sales in left.groupby('_key_name', sort=False):
        right = stated.loc[stated['_key_name'] == key_name]
        sales = sales.reset_index(names='_row').sort_values('_year')
        # The first roll dated strictly after the sale year.
        nearest = pd.merge_asof(
            sales,
            right[['_key', '_date', '_n', 'low_n', 'high_n']].sort_values('_date'),
            left_on='_year',
            right_on='_date',
            by='_key',
            direction='forward',
            allow_exact_matches=False,
        )
        pieces.append(nearest.dropna(subset=['_date']).set_index('_row'))
    if not pieces:
        return pd.DataFrame(columns=['next_n', 'low_n', 'high_n'])
    found = pd.concat(pieces)
    return found.rename(columns={'_n': 'next_n'})[['next_n', 'low_n', 'high_n']]


@_register(
    'decide_dwellings_at_sale',
    phase='infer',
    reads=[
        '{date_column}',
        '{current_column}',
        '{current_column}_source',
        '{year_built_column}',
        '{match_type_column}',
        '{joined_vintage_column}',
        '{living_area_column}',
        '{buildings_column}',
        '{output}',
        '{output}_source',
        _named('vacant_when', 'improved_when', 'stated_count_column'),
        lambda args: (
            [args['sale_source_column']] if args.get('stated_count_column') else []
        ),
        _panel_keys,
    ],
    writes=['{output}', '{output}_source', '{reason_column}'],
    decides=['{output}'],
    reads_from={'recipe_id': ['{join_key}', '{vintage_column}', '{count_column}']},
)
def decide_dwellings_at_sale(
    state: CurateState,
    output: str = 'at_sale_n_dwellings',
    reason_column: str = 'at_sale_n_dwellings_reason',
    date_column: str = 'sale_year',
    current_column: str = 'n_dwellings',
    year_built_column: str = 'year_built',
    match_type_column: str = 'property_match_type',
    stated_match_types: list[str] | tuple[str, ...] = ('exact', 'built_in_sale_year'),
    joined_vintage_column: str = 'at_sale_tax_year',
    living_area_column: str = 'at_sale_living_area_sqft',
    buildings_column: str = 'at_sale_n_buildings',
    vacant_when: dict | None = None,
    improved_when: dict | None = None,
    stated_count_column: str | None = None,
    sale_source_column: str = 'source',
    recipe_id: str | None = None,
    join_key: str | list[str] | None = None,
    vintage_column: str = 'tax_year',
    count_column: str = 'n_dwellings',
    vintage_offset_years: int = 0,
    source_token: str | None = None,
    normalize_key: bool = False,
    assume_unchanged: bool = True,
) -> CurateState:
    """Decide each sale's dwelling count at the sale date.

    The one step that sets *output* (`at_sale_n_dwellings`) on
    transactions. Six rules, the first that holds deciding; every row
    gets the reason that decided it in *reason_column*, one of
    `AT_SALE_DWELLING_REASONS`. "After" compares whole years, strictly
    (a roll is dated by the year of its valuation date); no threshold
    is set by hand.

    1. Stated at the sale (`stated_by_roll`, `stated_by_sale`). A
       record of the sale's own date states the count: a cell a join
       already filled with a stated value (its label not imputed),
       kept as it is; the roll the sale was joined to in its own year
       (*match_type_column* one of *stated_match_types*), read from the
       panel at the year the join used (*joined_vintage_column*); or
       the sale's own record (*stated_count_column* above 0; Wisconsin's
       RETR writes 0 for "not stated", so 0 is no count). Labeled with
       the source (the panel's *source_token*, `imputed from next year`
       where the join took the next roll for a house finished in the
       sale year; the sale row's *sale_source_column*). Why first: it is
       the only rule that reads the count itself rather than evidence
       about it.
    2. Nothing stood (`nothing_stood`). The sale states vacant land
       (*vacant_when*), or the roll of its own year states no count,
       no building and no living area on a sale not marked improved
       (*improved_when*). Count 0, labeled by the column read
       (`imputed from sale vacant`, `imputed from at sale n
       buildings`). Why before rule 3: a vacant sale is 0 whatever was
       built later; today's count fails there. Share of sales stated
       vacant whose sale-year roll states 0:
       Measured 2026-12-09 on US-FL-LA: 96.7% of 74,972 vacant sales.
       Measured 2026-12-09 on US-FL-PO: 99.0% of 277,781 vacant sales.
    3. Built after the sale (`built_after_sale`). Today's year built
       is after the sale year. Empty: neither 0 nor today's count is
       right often enough to guess. On improved sales built after the
       sale, today's count against the sale-year roll's:
       Measured 2026-12-09 on US-FL-LA: today's right on 77.7%, 0 on 16.8%.
       Measured 2026-12-09 on US-FL-PO: today's right on 54.2%, 0 on 41.5%.
    4. Changed after the sale (`changed_after_sale`). A roll of the
       panel dated after the sale states a count other than today's
       (*current_column*). Empty. The strongest evidence measured:
       today's count fails on 62% to 94% of these sales.
    5. No change stated (`assumed_unchanged`). The count of the
       nearest roll dated after the sale that states one, labeled
       `imputed from different year (<source_token>)`; without one,
       today's count, labeled `imputed from current value (<its
       source>)`. *assume_unchanged* false switches the rule off (a
       state whose current counts are not yet audited); its rows then
       fall to rule 6. Why the nearest later roll before today's: on
       Florida's improved sales not built after the sale it equals the
       sale-year roll on 99.9% (Lake) and 99.0% (Polk), against 99.5%
       and 98.1% for today's count.
    6. No count (`no_count`). Empty.

    The rule run without any roll (rules 2, 3 and 5 on today's count)
    against the count the roll of the sale year states, and today's
    count used everywhere against the same:
    Measured 2026-12-09 on US-FL-LA: rule agrees on 99.0% of what it fills.
    Measured 2026-12-09 on US-FL-PO: rule agrees on 98.3% of what it fills.
    Measured 2026-12-09 on US-FL-LA: today's count everywhere agrees on 95.4%.
    Measured 2026-12-09 on US-FL-PO: today's count everywhere agrees on 90.9%.

    A stated cell is never overwritten. Every other cell of *output*
    is written by this step: the value of the rule that decided it, or
    missing, with its `_source` label (missing where the value is).

    What this is against the design limits (L25 above all): rule 5
    fills a missing count from the same property's count of another
    date, a later roll or today's, found by exact keys the sale and the
    roll both state, and marks every such value imputed. It reads no
    other property's value, builds no table of values across
    properties and chooses no value by how often it co-occurs with a
    key. Do not extend it to fill from other properties of the same
    owner, street or class.

    For a forward test (nothing known after the prediction date), only
    `stated_by_roll`, `stated_by_sale` and `nothing_stood` values use
    no record dated after the sale, and of those only rows whose
    *match_type_column* is not `built_in_sale_year` (there the count is
    the next year's roll's, labeled `imputed from next year`); the
    other reasons are read from later records and must not be used to
    select rows.

    Parameters
    ----------
    output : str, optional
        The decided count (default `at_sale_n_dwellings`).
    reason_column : str, optional
        Where the reason is written (default
        `at_sale_n_dwellings_reason`).
    date_column : str, optional
        The sale year (default `sale_year`).
    current_column : str, optional
        Today's count on the sale, from the property and parcel gathers
        (default `n_dwellings`), and with `_source` its label.
    year_built_column : str, optional
        Today's year built (default `year_built`), already held to the
        valid range by the gathers.
    match_type_column : str, optional
        How the roll joins reached the sale (default
        `property_match_type`).
    stated_match_types : list of str, optional
        Match types that mean the roll of the sale's own year (default
        `exact` and `built_in_sale_year`).
    joined_vintage_column : str, optional
        The roll year the join used (default `at_sale_tax_year`).
    living_area_column, buildings_column : str, optional
        What the joined roll states about a structure, for rule 2.
    vacant_when, improved_when : dict, optional
        `{'column': ..., 'equals': ...}` (a value or a list): the
        sale's own statement that it conveyed vacant land, or a built
        property. A column the table lacks holds on no row. None (the
        default) states nothing; a state's patch names its column.
    stated_count_column : str, optional
        A count the sale's own record states, read where above 0. None
        (the default) switches that arm of rule 1 off.
    sale_source_column : str, optional
        The sale row's source, the label of a count it states (default
        `source`).
    recipe_id : str, optional
        A roll panel (as for `take_next_roll_when_built`). None, the
        default, reads no roll: rule 1 reads only cells already stated
        and the sale's own record, rule 4 never holds and rule 5 takes
        today's count.
    join_key : str or list of str, optional
        Keys tried in order, each compared exactly, as the roll joins
        take them.
    vintage_column : str, optional
        The panel's roll year (default `tax_year`).
    count_column : str, optional
        The panel's count (default `n_dwellings`).
    vintage_offset_years : int, optional
        Years added to *vintage_column* to date a roll (default 0; a
        Massachusetts fiscal year values the property a year before it,
        -1).
    source_token : str, optional
        The panel's label (`fldor`).
    normalize_key : bool, optional
        Strip keys of punctuation before comparing (default False).
    assume_unchanged : bool, optional
        Run rule 5 (default True).
    """
    from openplaces.core.provenance import is_imputed, mark_imputed
    from openplaces.io.curator.provenance import source_column

    curated = state.curated
    index = curated.index
    side = source_column(output)
    sale_year = _number(curated, date_column)
    current = _number(curated, current_column)
    built = _number(curated, year_built_column)

    # The cells a join already filled with a stated value.
    if output in curated.columns:
        before = _number(curated, output)
        before_label = (
            curated[side].astype(object)
            if side in curated.columns
            else pd.Series(pd.NA, index=index, dtype=object)
        )
        kept = before.notna() & ~is_imputed(before_label).to_numpy()
    else:
        before = pd.Series(np.nan, index=index, dtype=float)
        before_label = pd.Series(pd.NA, index=index, dtype=object)
        kept = pd.Series(False, index=index)
    kept = pd.Series(np.asarray(kept, dtype=bool), index=index)

    match = (
        curated[match_type_column].astype(object)
        if match_type_column in curated.columns
        else pd.Series(pd.NA, index=index, dtype=object)
    )
    own_year = match.isin(list(stated_match_types)).fillna(False).astype(bool)

    keys = _keys(join_key)
    panel = None
    if recipe_id and keys:
        panel = _read_panel(
            state.admin_id,
            recipe_id,
            keys,
            vintage_column,
            count_column,
            vintage_offset_years,
            normalize_key,
        )

    # The roll of the sale's own year: the row the join chose, by the
    # year it used.
    roll_count = before.where(kept)
    roll_date = pd.Series(np.nan, index=index, dtype=float)
    roll_read = kept.copy()
    if panel is not None:
        rows = index[own_year.to_numpy() & ~kept.to_numpy()]
        joined = _number(curated, joined_vintage_column) + vintage_offset_years
        if len(rows):
            counts, found = _roll_at_vintage(
                curated, rows, keys, panel, joined, normalize_key
            )
            roll_count.loc[rows] = counts.to_numpy()
            roll_date.loc[rows] = joined.loc[rows].to_numpy()
            roll_read.loc[rows] = found.to_numpy()

    stated_roll = kept | (own_year & roll_count.notna())
    sale_count = _number(curated, stated_count_column)
    stated_sale = sale_count.gt(0) & ~stated_roll

    # Rule 2: the sale's statement, then the sale-year roll's.
    vacant_sale = _holds(curated, vacant_when)
    improved = _holds(curated, improved_when)
    living = _number(curated, living_area_column)
    buildings = _number(curated, buildings_column)
    vacant_roll = (
        own_year
        & roll_read
        & roll_count.isna()
        & ~living.gt(0)
        & ~buildings.gt(0)
        & ~improved
    )
    decided = stated_roll | stated_sale
    nothing_sale = vacant_sale & ~decided
    nothing_roll = vacant_roll & ~decided & ~nothing_sale
    decided |= nothing_sale | nothing_roll

    built_after = built.gt(sale_year).fillna(False).astype(bool) & ~decided
    decided |= built_after

    later = pd.DataFrame(
        index=index, columns=['next_n', 'low_n', 'high_n'], dtype=float
    )
    if panel is not None:
        placed = _place_sales(curated, keys, panel, normalize_key)
        found = _later_rolls(placed, sale_year, panel)
        if len(found):
            later.loc[found.index, ['next_n', 'low_n', 'high_n']] = found.to_numpy(
                dtype=float
            )
    changed = (
        current.notna()
        & later['next_n'].notna()
        & (later['low_n'].ne(current) | later['high_n'].ne(current))
        & ~decided
    )
    decided |= changed

    from_later = pd.Series(False, index=index)
    from_current = pd.Series(False, index=index)
    if assume_unchanged:
        from_later = later['next_n'].notna() & ~decided
        from_current = current.notna() & ~decided & ~from_later
    decided |= from_later | from_current

    roll_new = stated_roll & ~kept
    value = pd.Series(np.nan, index=index, dtype=float)
    value = value.mask(kept, before)
    value = value.mask(roll_new, roll_count)
    value = value.mask(stated_sale, sale_count)
    value = value.mask(nothing_sale | nothing_roll, 0.0)
    value = value.mask(from_later, later['next_n'].astype(float))
    value = value.mask(from_current, current)

    label = pd.Series(pd.NA, index=index, dtype=object)
    label = label.mask(kept, before_label)
    if roll_new.any():
        label = label.mask(roll_new & roll_date.eq(sale_year), source_token)
        label = label.mask(
            roll_new & roll_date.gt(sale_year),
            mark_imputed(source_token, ImputationMethod.NEXT_YEAR),
        )
        label = label.mask(
            roll_new & roll_date.lt(sale_year),
            mark_imputed(source_token, ImputationMethod.OTHER_YEAR),
        )
    if stated_sale.any():
        sale_label = (
            curated[sale_source_column].astype(object)
            if sale_source_column in curated.columns
            else pd.Series(stated_count_column, index=index, dtype=object)
        )
        label = label.mask(stated_sale, sale_label)
    if nothing_sale.any():
        label = label.mask(
            nothing_sale,
            mark_imputed(
                None, ImputationMethod.COLUMN_RULE, column=vacant_when['column']
            ),
        )
    if nothing_roll.any():
        label = label.mask(
            nothing_roll,
            mark_imputed(None, ImputationMethod.COLUMN_RULE, column=buildings_column),
        )
    if from_later.any():
        label = label.mask(
            from_later, mark_imputed(source_token, ImputationMethod.OTHER_YEAR)
        )
    if from_current.any():
        label = label.mask(
            from_current, _current_value_labels(curated, source_column(current_column))
        )
    label = label.mask(value.isna(), pd.NA).astype(object)

    reason = pd.Series('no_count', index=index, dtype=object)
    reason[stated_roll] = 'stated_by_roll'
    reason[stated_sale] = 'stated_by_sale'
    reason[nothing_sale | nothing_roll] = 'nothing_stood'
    reason[built_after] = 'built_after_sale'
    reason[changed] = 'changed_after_sale'
    reason[from_later | from_current] = 'assumed_unchanged'

    curated[output] = value
    curated[side] = label
    curated[reason_column] = reason
    state.curated = curated

    if state.verbose:
        counts = reason.value_counts()
        print(
            '  decide_dwellings_at_sale: '
            + ', '.join(
                f'{r} {int(counts.get(r, 0)):,}' for r in AT_SALE_DWELLING_REASONS
            )
            + f'; {int(value.notna().sum()):,} of {len(index):,} filled'
        )
    return state
