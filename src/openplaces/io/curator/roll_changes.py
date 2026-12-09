"""What the rolls and permit records state about a property around its sale.

One curate step, `add_roll_changes_after_sale`, writes facts onto each
sale: the roll year before the sale, how many roll years follow it
within a window, and for each named roll column its value before the
sale and its lowest and highest value in the roll years after it; and,
where a permit source exists, the date and kind of the first permit
after the sale. It writes no verdict. Whether a sale was a teardown is
the consumer's rule (the valuation session's, under the maintainer's
ruling M27b of 2026-11-29), and so are the window and the size of a
change that counts.

Why minimum and maximum after the sale, rather than the next roll's
value. A demolished house and its replacement can both fall between two
rolls: the next roll already shows the new house, and the bare lot sits
in a roll in between, or in none. The lowest value over the window keeps
a bare roll year that the last one hides, and the highest keeps a new
year built that a later correction moves again. Both are values a roll
stated; nothing is estimated, and a roll year missing from the panel
leaves the cell missing, never 0.

Why exact keys only. A sale reaches its roll rows and its permits by
the account or parcel number both sides state, compared as text after
stripping blanks (design limits L14, L17, L28: no fuzzy tier, no score).
"""

from __future__ import annotations

import pandas as pd

from openplaces.io.curator import CurateState, _register
from openplaces.io.harmonizer.source_outputs import refuse_stale_value_columns
from openplaces.io.readers import get_dataset, get_entities

#: The three facts written per roll column.
STATS = ('before_sale', 'min_after_sale', 'max_after_sale')


def _roll_outputs(args) -> list[str]:
    prefix = args.get('prefix') or ''
    out = [f'{prefix}roll_year_before_sale', f'{prefix}n_roll_years_after_sale']
    for column in args.get('columns') or []:
        out += [f'{prefix}{column}_{stat}' for stat in STATS]
    for column in args.get('count_empty') or []:
        out.append(f'{prefix}n_roll_years_without_{column}_after_sale')
    if args.get('permit_recipe_id'):
        out += [f'{prefix}permit_date_after_sale', f'{prefix}permit_kind_after_sale']
    return out


def _dates(values) -> pd.Series:
    """Dates as naive timestamps: a source that writes UTC (Boston's
    permits) and one that writes none compare by their stated day."""
    dates = pd.to_datetime(values, errors='coerce')
    if getattr(dates.dt, 'tz', None) is not None:
        dates = dates.dt.tz_localize(None)
    return dates


def _keys(join_key) -> list[str]:
    return [join_key] if isinstance(join_key, str) else list(join_key)


def _key_text(values: pd.Series) -> pd.Series:
    """A key as stripped text, missing where the value is missing."""
    text = values.astype('string').str.strip()
    return text.where(values.notna() & (text != ''))


@_register(
    'add_roll_changes_after_sale',
    phase='gather',
    reads=['{join_key}', '{date_column}'],
    writes=[_roll_outputs],
    reads_from={'recipe_id': ['{join_key}', '{vintage_column}', '{columns}']},
)
def add_roll_changes_after_sale(
    state: CurateState,
    recipe_id: str,
    join_key: str | list[str],
    columns: list[str],
    window_years: int,
    date_column: str = 'sale_year',
    vintage_column: str = 'tax_year',
    vintage_offset_years: int = 0,
    release_column: str | None = None,
    count_empty: list[str] | None = None,
    sale_date_column: str = 'recorded_date',
    permit_recipe_id: str | None = None,
    permit_key: str | None = None,
    permit_date_column: str = 'permit_issue_date',
    permit_kind_column: str | None = None,
    permit_kinds: list[str] | None = None,
    prefix: str = '',
) -> CurateState:
    """Add the roll facts before and after each sale, and the first permit.

    For a sale in year S, the roll row before the sale is the property's
    latest roll dated in or before S, and the roll rows after it are
    those dated in S+1 to S+*window_years*. A roll is dated by its
    valuation date: *vintage_column* plus *vintage_offset_years*
    (Florida's roll of tax year t values the property on January 1 of
    t, offset 0; a Massachusetts fiscal year t values it on January 1
    of t-1, offset -1). Written, for each name in *columns*:
    `{column}_before_sale`, `{column}_min_after_sale` and
    `{column}_max_after_sale`, plus `roll_year_before_sale` (the dated
    year of the roll before the sale) and `n_roll_years_after_sale` (the
    dated years found after it). A sale whose property the roll does not
    hold, or with no roll on one side, keeps those cells missing; so a
    missing `_min_after_sale` says "not observed", never "no change".

    With *permit_recipe_id*, also `permit_date_after_sale` and
    `permit_kind_after_sale`: the issue date and the kind (the value of
    *permit_kind_column*) of the first permit on the sale's property
    issued after the sale and within *window_years* of it, among the
    kinds in *permit_kinds* (every kind when not given). The sale's date
    is *sale_date_column* where stated; a sale with no date is compared
    by year, from January 1 of S.

    Parameters
    ----------
    recipe_id : str
        The roll panel: a property recipe whose `_all` table holds one
        row per property and roll year (`US-FL_property-fldor-2026`).
    join_key : str or list of str
        Key columns both the sale and the roll state, tried in order,
        each compared exactly as stripped text.
    columns : list of str
        Roll columns to state before and after the sale.
    window_years : int
        Roll years (and, for permits, years) after the sale that count
        as after it. A plain recipe value; the consumer's rule decides
        which window it reads.
    date_column : str, optional
        The sale's year (default `sale_year`).
    vintage_column : str, optional
        The roll's year column (default `tax_year`).
    vintage_offset_years : int, optional
        Years added to *vintage_column* to date the roll (default 0).
    release_column : str, optional
        Where a source delivered one roll year twice (MassGIS releases a
        fiscal year again), the column naming the release; the release
        that sorts last as text is kept for each property and year.
    count_empty : list of str, optional
        Roll columns for which `n_roll_years_without_{column}_after_sale`
        counts the roll years after the sale whose row exists and leaves
        the column empty. A roll can state "no building" by an empty
        cell rather than a 0 (Florida's NAL leaves the living area
        "blank if not applicable"); the count says how often it did,
        and the minimum, which skips empty cells, cannot.
    sale_date_column : str, optional
        The sale's date, for comparing permit dates (default
        `recorded_date`).
    permit_recipe_id : str, optional
        A permit dataset recipe (theme `built-permit`) of this unit.
    permit_key : str, optional
        The permit table's column holding the key the sale states (the
        first of *join_key* the sale has is compared against it).
    permit_date_column : str, optional
        The permit's issue date (default `permit_issue_date`).
    permit_kind_column : str, optional
        The permit column whose value is written as the kind.
    permit_kinds : list of str, optional
        Kinds that count; the source's own values, as a recipe states
        them (Boston: `RAZE`).
    prefix : str, optional
        Prepended to every written column (default '').

    Raises
    ------
    ValueError
        If *window_years* is not a positive whole number.
    """
    if int(window_years) != window_years or window_years < 1:
        raise ValueError('window_years must be a positive whole number.')
    window_years = int(window_years)
    curated = state.curated
    keys = _keys(join_key)
    count_empty = list(count_empty or [])
    outputs = _roll_outputs(
        {
            'prefix': prefix,
            'columns': columns,
            'count_empty': count_empty,
            'permit_recipe_id': permit_recipe_id,
        }
    )
    for column in outputs:
        if column not in curated.columns:
            curated[column] = pd.NA

    sale_year = pd.to_numeric(curated.get(date_column), errors='coerce')
    read = list(dict.fromkeys([*columns, *count_empty]))
    ref = _read_roll(state, recipe_id, keys, vintage_column, read, release_column)
    if ref is not None and len(ref):
        _write_roll_facts(
            curated,
            ref,
            sale_year,
            columns,
            count_empty,
            window_years,
            vintage_offset_years,
            prefix,
        )
    if permit_recipe_id:
        _write_permit_facts(
            state,
            curated,
            keys,
            sale_year,
            window_years,
            sale_date_column,
            permit_recipe_id,
            permit_key,
            permit_date_column,
            permit_kind_column,
            permit_kinds,
            prefix,
        )
    state.curated = curated
    if state.verbose:
        before = curated[f'{prefix}roll_year_before_sale'].notna().sum()
        after = pd.to_numeric(
            curated[f'{prefix}n_roll_years_after_sale'], errors='coerce'
        ).gt(0)
        print(
            f'  add_roll_changes_after_sale ({recipe_id}): {int(before):,} sales '
            f'with a roll before, {int(after.sum()):,} with one after'
        )
    return state


def _read_roll(state, recipe_id, keys, vintage_column, columns, release_column):
    """The roll panel's rows for this unit, one per key and roll year."""
    # Only the columns the step reads: Florida's roll of one county is
    # 4 million rows of 110 columns. A roll lacking a named column is
    # read whole and the column skipped below.
    asked = [*keys, vintage_column, *columns]
    if release_column:
        asked.append(release_column)
    ref = None
    refuse_stale_value_columns(recipe_id, state.admin_id, 'add_roll_changes_after_sale')
    for read_columns in (list(dict.fromkeys(asked)), None):
        try:
            ref = get_entities(recipe_id, admin_id=state.admin_id, columns=read_columns)
            break
        except FileNotFoundError:
            return None
        except Exception:  # noqa: BLE001  (a column the roll lacks: pyarrow's error)
            continue
    if ref is None or vintage_column not in ref.columns:
        return None
    ref = ref.reset_index()
    ref_keys = [k for k in keys if k in ref.columns]
    if not ref_keys:
        return None
    wanted = [c for c in columns if c in ref.columns]
    keep = [*ref_keys, vintage_column, *wanted]
    if release_column and release_column in ref.columns:
        keep.append(release_column)
    ref = ref[list(dict.fromkeys(keep))].copy()
    ref[vintage_column] = pd.to_numeric(ref[vintage_column], errors='coerce')
    ref = ref.dropna(subset=[vintage_column])
    for column in wanted:
        ref[column] = pd.to_numeric(ref[column], errors='coerce')
    for key in ref_keys:
        ref[key] = _key_text(ref[key])
    if release_column and release_column in ref.columns:
        # One roll year delivered twice: the later release stands.
        ref = ref.sort_values(release_column, kind='stable')
    ref.attrs['keys'] = ref_keys
    ref.attrs['vintage'] = vintage_column
    return ref


def _write_roll_facts(
    curated, ref, sale_year, columns, count_empty, window_years, offset, prefix
):
    vintage = ref.attrs['vintage']
    ref_keys = ref.attrs['keys']
    read = list(dict.fromkeys([*columns, *count_empty]))
    # Each sale's key: the first key, in order, that the roll states.
    pieces = []
    for key in ref_keys:
        part = ref[[key, vintage, *[c for c in read if c in ref.columns]]]
        part = part.dropna(subset=[key]).rename(columns={key: '_key'})
        part = part.assign(_key=key + '|' + part['_key'])
        pieces.append(part)
    long = pd.concat(pieces, ignore_index=True)
    long['_year'] = long[vintage] + offset
    long = long.drop_duplicates(['_key', '_year'], keep='last')

    sale_key = pd.Series(pd.NA, index=curated.index, dtype='string')
    for key in ref_keys:
        if key not in curated.columns:
            continue
        value = _key_text(curated[key])
        tagged = key + '|' + value
        take = sale_key.isna() & tagged.isin(set(long['_key']))
        sale_key[take] = tagged[take]

    sales = pd.DataFrame(
        {'_key': sale_key, '_sale_year': sale_year}, index=curated.index
    ).dropna()
    if sales.empty:
        return
    sales.index.name = '_row'
    merged = sales.reset_index().merge(long, on='_key', how='inner')
    # The whole row of the latest roll before the sale (`groupby.last`
    # would take each column's last non-empty value, mixing years).
    before = (
        merged[merged['_year'] <= merged['_sale_year']]
        .sort_values('_year', kind='stable')
        .drop_duplicates('_row', keep='last')
        .set_index('_row')
    )
    after = merged[
        (merged['_year'] > merged['_sale_year'])
        & (merged['_year'] <= merged['_sale_year'] + window_years)
    ]
    grouped = after.groupby('_row')

    curated.loc[before.index, f'{prefix}roll_year_before_sale'] = before['_year']
    # Every sale the roll holds gets a count, 0 included: a sale whose
    # property the roll states but no year after it is an observation
    # that nothing is on file yet, unlike a property the roll lacks.
    known = sales.index[sales['_key'].notna()]
    count = grouped['_year'].nunique().reindex(known).fillna(0)
    curated.loc[known, f'{prefix}n_roll_years_after_sale'] = count.to_numpy()
    for column in columns:
        if column not in long.columns:
            continue
        curated.loc[before.index, f'{prefix}{column}_before_sale'] = before[column]
        low = grouped[column].min()
        high = grouped[column].max()
        curated.loc[low.index, f'{prefix}{column}_min_after_sale'] = low
        curated.loc[high.index, f'{prefix}{column}_max_after_sale'] = high
    for column in count_empty:
        if column not in long.columns:
            continue
        empty = after[column].isna().groupby(after['_row']).sum()
        empty = empty.reindex(known).fillna(0)
        # A sale with no roll year after it has nothing to count.
        empty[count.reindex(known).to_numpy() == 0] = float('nan')
        curated.loc[known, f'{prefix}n_roll_years_without_{column}_after_sale'] = (
            empty.to_numpy()
        )


def _write_permit_facts(
    state,
    curated,
    keys,
    sale_year,
    window_years,
    sale_date_column,
    permit_recipe_id,
    permit_key,
    permit_date_column,
    permit_kind_column,
    permit_kinds,
    prefix,
):
    try:
        permits = get_dataset(permit_recipe_id, admin_id=state.admin_id)
    except (FileNotFoundError, OSError, KeyError, ValueError):
        return
    if permits is None or permit_key not in permits.columns:
        return
    permits = permits.reset_index(drop=True)
    if permit_kinds is not None and permit_kind_column in permits.columns:
        permits = permits[
            permits[permit_kind_column].astype('string').isin(permit_kinds)
        ]
    permits = pd.DataFrame(
        {
            '_key': _key_text(permits[permit_key]),
            '_date': _dates(permits[permit_date_column]),
            '_kind': (
                permits[permit_kind_column].astype('string')
                if permit_kind_column in permits.columns
                else pd.Series(pd.NA, index=permits.index, dtype='string')
            ),
        }
    ).dropna(subset=['_key', '_date'])
    if permits.empty:
        return

    key = next((k for k in keys if k in curated.columns), None)
    if key is None:
        return
    sale_date = (
        _dates(curated[sale_date_column])
        if sale_date_column in curated.columns
        else pd.Series(pd.NaT, index=curated.index)
    )
    year_start = pd.to_datetime(
        sale_year.astype('Int64').astype('string') + '-01-01', errors='coerce'
    )
    start = sale_date.fillna(year_start)
    sales = pd.DataFrame(
        {'_key': _key_text(curated[key]), '_start': start}, index=curated.index
    ).dropna()
    if sales.empty:
        return
    sales.index.name = '_row'
    merged = sales.reset_index().merge(permits, on='_key', how='inner')
    end = merged['_start'] + pd.DateOffset(years=window_years)
    merged = merged[(merged['_date'] > merged['_start']) & (merged['_date'] <= end)]
    if merged.empty:
        return
    first = merged.sort_values('_date').groupby('_row').first()
    curated.loc[first.index, f'{prefix}permit_date_after_sale'] = first['_date']
    curated.loc[first.index, f'{prefix}permit_kind_after_sale'] = first['_kind']
