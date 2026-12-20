"""Registered curation steps specific to the transaction entity type.

The steps that put a source's rows into the entity's terms (the sale
period, the exact-duplicate drop, the document id, the parcel count, the
multi-parcel fold) and the id minting run in the transaction spine since
2026-09-29 (`io/harmonizer/transactions.py`, on the shared frame
functions of `io/sale_records.py`). They stay registered here, as thin
wrappers over the same functions, for a recipe that still lists them;
`US_transaction-openplaces-2026` no longer does.
"""

from __future__ import annotations

import json
import warnings

import pandas as pd
import pyarrow.parquet as pq

from openplaces.io import read_parquet, sale_records
from openplaces.io.curator import CurateState, _register
from openplaces.io.curator.provenance import ImputationMethod, record_source
from openplaces.io.harmonizer.source_outputs import refuse_stale_value_columns
from openplaces.io.readers import get_entities
from openplaces.io.sale_records import (  # noqa: F401  (kept importable)
    REPEATED_DOCUMENT_SHARE,
    TRANSACTION_FINGERPRINT_TIERS,
)
from openplaces.io.tables import (
    SERIES_METADATA_KEY,
    answering_periods,
    request_years,
)
from openplaces.recipe import get_output_path, get_recipe_by_id

_normalized = sale_records.normalized_text


@_register('dedup_transactions', phase='standardize')
def dedup_transactions(
    state: CurateState, key_columns: list, normalize_columns: list | None = None
) -> CurateState:
    """Drop rows that are the same recorded document, kept once.

    The transaction spine does this since 2026-09-29; kept for a recipe
    that still lists it. See `io.sale_records.duplicate_document_mask`.

    Parameters
    ----------
    key_columns : list of str
        Columns whose combination identifies one recorded document. The
        first occurrence of a repeated combination is kept. A column the
        table lacks reads as missing on every row.
    normalize_columns : list of str, optional
        Key columns compared without punctuation and case.
    """
    curated = state.curated
    repeated = sale_records.duplicate_document_mask(
        curated, key_columns, normalize_columns
    )
    state.curated = curated.loc[~repeated.to_numpy()].copy()
    if state.verbose:
        print(f'  dedup_transactions: dropped {int(repeated.sum()):,} duplicate rows')
    return state


@_register('derive_sale_period', phase='standardize')
def derive_sale_period(
    state: CurateState, date_column: str = 'recorded_date'
) -> CurateState:
    """Fill `sale_year` and `sale_month` from a date where they are missing.

    The transaction spine does this since 2026-09-29; kept for a recipe
    that still lists it. See `io.sale_records.derive_sale_period`.

    Parameters
    ----------
    date_column : str, optional
        Column holding the date (default `recorded_date`).
    """
    state.curated = sale_records.derive_sale_period(state.curated, date_column)
    return state


def _unless_fill_only(args) -> list[str]:
    """The output, where the pass rebuilds it rather than filling it."""
    return [] if args.get('fill_only') else [args['output']]


@_register(
    'flag_sales_matching_other_kind',
    phase='standardize',
    reads=['{key_column}', '{kind_column}', 'sale_year', 'sale_month', 'price'],
    writes=['{output}', _unless_fill_only],
    decides=[_unless_fill_only],
)
def flag_sales_matching_other_kind(
    state: CurateState,
    key_column: str | list[str],
    kind_column: str = 'sale_record_kind',
    flagged_kind: str = 'assessor_last_sale',
    reference_kind: str = 'deed',
    output: str = 'sale_matches_deed',
    fill_only: bool = False,
) -> CurateState:
    """Flag an assessor last-sale row that a recorded deed also reports.

    A county with a recorder's table and a roll reports its most recent
    sales twice, once as a deed and once as the roll's last-sale field.
    Both rows are kept, since nothing is filtered here; this flag is what
    lets a consumer keep the deed and drop its echo.

    The test is exact equality of four values: *key_column*, `sale_year`,
    `sale_month` and `price`. Month, not day, because a roll often
    records the month only (every last-sale date of Pitt County NC falls
    on the first of a month, and the matching deed follows within 30
    days). Nothing is fuzzy, scored or tuned, and no row is removed or
    relinked. Measured 2026-09-20 on US-NC-PIT: 89.9% of
    last-sale rows whose parcel has any recorded deed match one this way.

    Parameters
    ----------
    key_column : str or list of str
        Column, or columns, identifying the thing both rows name. A
        list is a composite key and every part must be present on a
        row for it to be compared. Which columns depends on the state:
        a parcel id where both sides carry one, and book and page where
        neither does. Massachusetts is the second case, its registry
        deeds having no `parcel_id_local` at all, so the flag was
        missing on every MA row until a second pass keyed on the
        document instead.
    fill_only : bool, optional
        Only write rows the output column has not already decided, so a
        later pass on a different key fills what the first could not
        reach without overruling it.
    kind_column : str, optional
        Column holding the record kind (default `sale_record_kind`).
    flagged_kind, reference_kind : str, optional
        The kind that receives the flag and the kind it is compared to.
    output : str, optional
        Column written: 1 on a *flagged_kind* row with a match, 0 on one
        without, missing on every other row and on a *flagged_kind* row
        lacking any of the four values.
    """
    curated = state.curated
    keys = [key_column] if isinstance(key_column, str) else list(key_column)
    needed = [*keys, kind_column, 'sale_year', 'sale_month', 'price']
    if any(c not in curated.columns for c in needed):
        # No comparison is possible on this key; the column is still
        # written, so every unit has it, and a later pass on another key
        # may still fill it.
        if output not in curated.columns:
            curated[output] = float('nan')
        state.curated = curated
        return state
    values = curated[[*keys, 'sale_year', 'sale_month', 'price']]
    complete = values.notna().all(axis=1)
    # Column-wise concatenation: a missing part makes the key missing.
    text = values.astype('string')
    key = text.iloc[:, 0]
    for column in text.columns[1:]:
        key = key + '|' + text[column]
    reference = set(key[curated[kind_column] == reference_kind].dropna())
    flag = pd.Series(float('nan'), index=curated.index, dtype='float64')
    target = (curated[kind_column] == flagged_kind) & complete
    flag.loc[target] = key.loc[target].isin(reference).astype('float64')
    if fill_only and output in curated.columns:
        flag = pd.to_numeric(curated[output], errors='coerce').fillna(flag)
    curated[output] = flag
    state.curated = curated
    if state.verbose:
        print(
            f'  flag_sales_matching_other_kind: {int((flag == 1).sum()):,} of '
            f'{int(target.sum()):,} {flagged_kind} rows match a {reference_kind}'
        )
    return state


# With an output it flags every row, so it decides the flag; without
# one it drops rows, which no column declaration can say.
@_register(
    'collapse_double_closings',
    phase='standardize',
    reads=[
        '{key_column}',
        '{within}',
        'sale_year',
        'sale_month',
        'price',
        'sale_book',
        'sale_page',
    ],
    writes=['{output}'],
    decides=['{output}'],
)
def collapse_double_closings(
    state: CurateState,
    key_column: str,
    max_gap_months: int = 1,
    keep: str = 'last',
    output: str | None = None,
    within: list[str] | None = None,
) -> CurateState:
    """Drop, or flag, the earlier leg of a double closing.

    Two genuinely different recorded documents for the same entity,
    close together in time and at an identical price, most likely
    represent one real transfer recorded as two deeds (e.g. a
    pass-through through a broker's intermediary entity) rather than two
    independent market sales. Keeping both double-counts one
    transaction. Distinct from :func:`dedup_transactions`, which removes
    the same document recorded twice, not two different documents.

    Assumes the canonical transaction columns ``sale_year``,
    ``sale_month``, ``price``, ``sale_book``, ``sale_page``.

    Parameters
    ----------
    key_column : str
        Column identifying the entity (e.g. a parcel id) the sales share.
    max_gap_months : int, optional
        Maximum gap between the two sales, in months (default 1).
    keep : {'last'}, optional
        Which leg survives. Only 'last' (the later sale) is implemented,
        matching the rationale that the later leg reflects who actually
        ended up owning the property.
    output : str, optional
        Write the judgment instead of acting on it: the named column
        gets 1 on an earlier leg and 0 elsewhere, and no row is dropped.
        Whether two documents a month apart at one price are one sale
        is a judgment a consumer may want to make with its own gap and
        price tolerance, so the canonical entity carries the flag and a
        filtered product drops the row.
    within : list of str, optional
        Columns a pair must also share, e.g. `[sale_record_kind]`. A
        deed and the assessor's last-sale record of that same deed sit
        on one parcel at one price in one month, and the assessor row
        often has no book and page, which reads as "a different
        document": without this every such pair would be flagged as a
        double closing. Columns the table lacks are ignored.
    """
    if keep != 'last':
        raise NotImplementedError("collapse_double_closings only supports keep='last'.")
    curated = state.curated
    if key_column not in curated.columns:
        # Nothing to compare by (Massachusetts rows carry no assessor
        # parcel id). The flag is still written, as missing, so that
        # every unit's table has the column and 0 keeps meaning "was
        # checked and is not an earlier leg".
        if output is not None:
            curated[output] = float('nan')
            state.curated = curated
        return state

    keys = [key_column, *[c for c in within or [] if c in curated.columns]]
    df = curated.reindex(
        columns=[*keys, 'sale_year', 'sale_month', 'price', 'sale_book', 'sale_page']
    )
    period = pd.to_numeric(df['sale_year'], errors='coerce') * 12 + pd.to_numeric(
        df['sale_month'], errors='coerce'
    )
    df = df.assign(_period=period).sort_values([*keys, '_period'])

    grouped = df.groupby(keys)
    prev_period = grouped['_period'].shift(1)
    prev_price = grouped['price'].shift(1)
    prev_book = grouped['sale_book'].shift(1)
    prev_page = grouped['sale_page'].shift(1)

    gap = df['_period'] - prev_period
    different_document = (df['sale_book'] != prev_book) | (df['sale_page'] != prev_page)
    same_price = df['price'] == prev_price
    is_later_leg = (
        gap.notna() & gap.between(0, max_gap_months) & different_document & same_price
    )

    # df is sorted by (key_column, _period), and is_later_leg is only True
    # where the shifted-within-group lookups above are non-null, so the
    # row immediately before it, by position in this sorted frame, is
    # guaranteed to be its own group's earlier leg.
    position = pd.Series(range(len(df)), index=df.index)
    drop_index = df.index[position[is_later_leg].to_numpy() - 1]

    if output is not None:
        flag = pd.Series(0, index=curated.index, dtype='int64')
        flag.loc[drop_index] = 1
        curated[output] = flag
        state.curated = curated
        if state.verbose:
            print(f'  collapse_double_closings: flagged {len(drop_index):,} rows')
        return state
    state.curated = curated.drop(index=drop_index)
    if state.verbose:
        print(f'  collapse_double_closings: dropped {len(drop_index):,} rows')
    return state


#: The columns `derive_duplicate_columns` rebuilds on every row.
_DUPLICATE_SUMMARY = (
    'sale_duplicate_of',
    'sale_duplicate_reason',
    'sale_resale_within_window',
)


@_register(
    'derive_duplicate_columns',
    phase='standardize',
    writes=list(_DUPLICATE_SUMMARY),
    decides=list(_DUPLICATE_SUMMARY),
)
def derive_duplicate_columns(
    state: CurateState, spine_recipe_id: str | None = None
) -> CurateState:
    """Summarize the spine's duplicate-sale pairs on each sale row.

    Writes `sale_duplicate_of`, `sale_duplicate_reason` and
    `sale_resale_within_window` (`io.sale_records.duplicate_columns`)
    from the pair table `link_duplicate_sales` wrote beside the spine.
    Values, not verdicts: no row is dropped, and a consumer wanting one
    row per sale drops the rows with a `sale_duplicate_of`, or only
    those of the labels it trusts.

    Reads the pair table and the curated index and nothing else, so no
    gathered value (an assessed value, a sales ratio) can reach the
    columns, which keeps the keep-which-record decision clear of
    plans/design-limits L7 and L29. A pair naming a sale the curated
    table lacks (a table built before the spine was rebuilt) is left
    out, with a warning.

    Parameters
    ----------
    spine_recipe_id : str, optional
        The spine that wrote the pair table; default the recipe this
        curate's entity chain resolves to.
    """
    from openplaces.geo.link import get_entity_link_path, get_link_owner_recipe_id

    curated = state.curated
    owner = spine_recipe_id or get_link_owner_recipe_id(state.recipe)
    path = get_entity_link_path(owner, owner, state.admin_id)
    pairs = None
    if path.exists():
        pairs = pd.read_parquet(path, columns=list(sale_records.DUPLICATE_PAIR_COLUMNS))
        ids = set(curated.index.astype('string'))
        stale = ~(
            pairs['transaction_id'].isin(ids) & pairs['other_transaction_id'].isin(ids)
        )
        if stale.any():
            warnings.warn(
                f'derive_duplicate_columns: {int(stale.sum()):,} of {len(pairs):,} '
                f'pairs in {path.name} name a sale this table lacks; rebuild '
                f'{owner} for {state.admin_id}.',
                stacklevel=2,
            )
    else:
        warnings.warn(
            f'derive_duplicate_columns: no pair table at {path.name}; the three '
            'columns are written missing.',
            stacklevel=2,
        )
    summary = sale_records.duplicate_columns(curated.index, pairs)
    for column in summary.columns:
        curated[column] = summary[column].to_numpy()
    state.curated = curated
    if state.verbose:
        print(
            '  derive_duplicate_columns: '
            f'{int(summary["sale_duplicate_of"].notna().sum()):,} duplicates '
            f'({summary["sale_duplicate_reason"].value_counts().to_dict()}), '
            f'{int((summary["sale_resale_within_window"] == 1).sum()):,} resales'
        )
    return state


def _snapshot_sidecars(args) -> list[str]:
    """The sidecars a roll join writes, where it is given a token."""
    if args.get('source_token') is None:
        return []
    prefix = args.get('prefix') or ''
    return [
        f'{prefix}{column}_source'
        for column in args['columns']
        if column != args['vintage_column']
    ]


def _restrict_column(args) -> list[str]:
    restrict = args.get('restrict_to')
    return [restrict['column']] if isinstance(restrict, dict) else []


# A pass fills the rows it matches and leaves the rest for a later
# pass, so it writes and decides nothing.
@_register(
    'join_temporal_snapshot',
    phase='gather',
    reads=['{join_key}', '{date_column}', '{match_type_column}', _restrict_column],
    writes=['{prefix}{columns}', '{match_type_column}', _snapshot_sidecars],
    reads_from={'recipe_id': ['{join_key}', '{vintage_column}', '{columns}']},
)
def join_temporal_snapshot(
    state: CurateState,
    recipe_id: str,
    join_key: str | list[str],
    date_column: str,
    vintage_column: str,
    columns: list,
    direction: str = 'backward',
    offset_years: int | None = None,
    only_unmatched: bool = False,
    restrict_to: dict | None = None,
    match_type_column: str | None = None,
    prefix: str = '',
    require_panel: bool = False,
    no_panel_value: str = 'no_panel',
    single_vintage_value: str = 'single_vintage',
    no_key_value: str = 'no_key',
    mark_unmatched: str | None = None,
    normalize_key: bool = True,
    source_token: str | None = None,
    period_rule: str | None = None,
    entity_recipe: str | None = None,
) -> CurateState:
    """Attach a dated reference snapshot valid at (or near) each row's date.

    The one temporal (as-of) join in the repo: nothing else here uses
    ``pd.merge_asof``. *join_key* is normalized (stripped of
    non-alphanumeric characters) on both sides before matching, the same
    way :func:`~openplaces.io.curator.filters.normalize_id_column` treats
    the entity side, since the reference recipe is loaded fresh here and
    never sees that step; *normalize_key* turns that off for a key that
    is already minted on both sides.

    Parameters
    ----------
    recipe_id : str
        Recipe whose output supplies the snapshot (e.g. a property roll).
    join_key : str or list of str
        Column present on both the entity and the reference, identifying
        what the snapshot is *of* (e.g. a parcel id). A list is tried in
        order, each key an exact comparison and each only for rows no
        earlier key placed in the reference; a row missing every key is
        *no_key_value*. For a series enrichment as *recipe_id*, a key
        may also be the curated table's index name (a curate keeps its
        entity id as the index only), and a column of that name is
        read as the column.
    date_column : str
        Entity-side column giving the date to match (e.g. a sale year).
    vintage_column : str
        Reference-side column giving each snapshot's own year.
    columns : list of str
        Reference columns to attach.
    direction : {'backward', 'forward', 'exact'}, optional
        ``'backward'``/``'forward'``: nearest reference year at or before
        / at or after *date_column* (a :func:`pandas.merge_asof` pass).
        ``'exact'``: only a reference year equal to *date_column* plus
        *offset_years* (required for this mode).
    offset_years : int, optional
        Required when *direction* is ``'exact'``; the number of years
        after *date_column* the reference vintage must equal.
    only_unmatched : bool, optional
        Restrict this pass to rows where *match_type_column* is not yet
        set (default False), so a later pass fills only what an earlier
        pass left unmatched.
    restrict_to : dict, optional
        ``{'column': ..., 'equals': ...}``. Restrict this pass to rows
        where that column equals that value.
    match_type_column : str, optional
        Column to write ``'exact'`` / ``'{direction}_fallback'`` into for
        rows this pass matched. Left untouched for rows it does not
        reach, so a later pass can still claim them.
    prefix : str, optional
        Prepended to each attached column's name (default ``''``).
    require_panel : bool, optional
        For a pipeline that runs everywhere: return quietly, rather than
        raising, where this admin unit has no reference on disk, and
        where the reference carries only one vintage. Only Florida's DOR
        roll is a panel today (24 yearly rolls); the other 104 assessor
        sources are one vintage each, so a nationwide recipe must treat
        "no panel here" as the ordinary case
        (`plans/multi-year-tax-rolls-property-panel.md`).
    no_panel_value, single_vintage_value : str, optional
        Written into *match_type_column* for every active row when
        *require_panel* turns the pass off. **A missing value would not
        say this**: it cannot distinguish a county with no panel from a
        sale a panel did not match, and the two mean very different
        things to anyone reading the output.
    no_key_value : str, optional
        Written into *match_type_column* for an active row whose
        *join_key* is missing (a multi-parcel deed, whose parcels are
        link rows rather than a cell since 2026-10-01). Such a row is
        not matched and not marked by *mark_unmatched* either.
    mark_unmatched : str, optional
        Written into *match_type_column* for active rows this pass left
        unset. Belongs on the last temporal pass of a recipe, where a
        row still unmarked genuinely means "the panel was read and did
        not have this property".
    normalize_key : bool, optional
        Strip *join_key* of punctuation on both sides before matching
        (default True). Set False for `parcel_id_local`, which both
        sides already minted by one rule: stripped, its segment
        separators go and `1|23` meets `12|3`, the collision the `pipe`
        conversion exists to prevent.
    source_token : str, optional
        Write a `{column}_source` sidecar for every attached column
        except *vintage_column*: *source_token* where the row's own year
        matched, and a label naming it and the method `other_year`
        (`imputed from different year (fldor)`) where a neighboring
        year supplied the values (`backward_fallback`,
        `forward_fallback`; in 'exact' mode every match is the asked-for
        year). A neighboring year's roll states the
        property as it was in that year, not at the sale, so openplaces
        chose to fill the cell with it and the cell says so
        (`provenance.mark_imputed`). The attached *vintage_column* is
        left unmarked: which roll was read is stated either way. Without
        *source_token* no sidecar is written.
    period_rule : {'before', 'at_or_before', 'now'}, optional
        For a series enrichment as *recipe_id* (an enrich recipe with
        `series: true`): the rule that picks each row's period,
        overriding the rule the enrichment declared for *columns*.
        Such a reference is read from its long table, *vintage_column*
        is 'period', the period the rule names is joined exactly
        (*direction* and *offset_years* do not apply), a match is
        'exact', a row whose date precedes the series is 'no_period',
        and *source_token* marks no cell imputed, since the rule is the
        definition of the value at the date, not a fill.
    entity_recipe : str, optional
        The spine a series enrichment ran on, where it is not the one
        its entity type resolves to.
    """
    # Validate the request before reading the reference, so a recipe
    # error is reported as one rather than as a missing data file.
    if direction not in ('backward', 'forward', 'exact'):
        raise ValueError(f'Unknown direction: {direction!r}')
    if direction == 'exact' and offset_years is None:
        raise ValueError("direction='exact' requires offset_years.")
    curated = state.curated

    active_mask = pd.Series(True, index=curated.index)
    if only_unmatched:
        active_mask &= curated[match_type_column].isna()
    if restrict_to:
        # A restriction on a column this source does not have selects no
        # rows, rather than raising: the national pipeline runs this step
        # over every state, and `sale_vacant` is Florida's word. Reached
        # before the panel check below, so it has to be survivable on its
        # own (Wisconsin has neither the column nor a panel).
        if restrict_to['column'] not in curated.columns:
            return state
        active_mask &= curated[restrict_to['column']] == restrict_to['equals']
    if not active_mask.any():
        return state

    # A source without the join key cannot reach any panel: Massachusetts
    # registry deeds carry no parcel_id_assessor at all, and the national
    # recipe runs this step there too. Under require_panel that is "no
    # panel here" for every active row, written as such so the column
    # still says why; without it the missing column is a recipe error.
    # Before 2026-09-29 this raised KeyError and Somerville's transaction
    # curate died here.
    keys = [join_key] if isinstance(join_key, str) else list(join_key)
    # A series reference may be keyed on the curated index, the entity
    # id a curate keeps as its index only. The keys are read from
    # `keyed`, which carries an index key as a column; values are
    # written to `curated`, whose shape stays as it is. The roll path
    # keeps reading columns only, as before.
    series = _is_enrichment(recipe_id)
    index_name = curated.index.name
    keyed = curated
    if (
        series
        and index_name is not None
        and index_name in keys
        and index_name not in curated.columns
    ):
        keyed = curated.assign(**{index_name: curated.index.to_numpy()})
    present = [k for k in keys if k in keyed.columns]
    if not present or date_column not in curated.columns:
        if not require_panel:
            raise KeyError(
                f'join_temporal_snapshot: none of {keys!r}, or {date_column!r}, '
                'is a column of the curated table.'
            )
        if match_type_column:
            if match_type_column not in curated.columns:
                curated[match_type_column] = pd.NA
            curated.loc[active_mask, match_type_column] = no_panel_value
        state.curated = curated
        return state
    keys = present

    # A row without any join key cannot reach any panel row, and since
    # the spine's fold (2026-10-01) a multi-parcel deed has none: its
    # parcels are link rows, not a cell. Say so, rather than let
    # `mark_unmatched` below call it "the panel was read and did not
    # have this property".
    no_key = active_mask & keyed[keys].isna().all(axis=1)
    if no_key.any() and match_type_column:
        if match_type_column not in curated.columns:
            curated[match_type_column] = pd.NA
        curated.loc[no_key, match_type_column] = no_key_value
        active_mask &= ~no_key
        if not active_mask.any():
            state.curated = curated
            return state

    def key_form(values: pd.Series) -> pd.Series:
        # A missing key stays missing: stringified, it would read 'NA'
        # and meet every other row missing that key.
        text = _normalized(values) if normalize_key else values.astype('string')
        return text.astype('string').where(values.notna())

    active = keyed.loc[active_mask, [*keys, date_column]].copy()
    for key in keys:
        active[key] = key_form(active[key])
    # Both sides to one float dtype: merge_asof refuses keys of
    # different types, and a sale year with any missing value parses to
    # float64 while a complete tax_year column parses to int64, so the
    # join fails on exactly the counties whose sale dates are imperfect.
    active[date_column] = pd.to_numeric(active[date_column], errors='coerce').astype(
        'float64'
    )

    def _mark_all(value: str) -> CurateState:
        """Say why this pass did nothing, rather than leaving it blank."""
        if match_type_column:
            if match_type_column not in curated.columns:
                curated[match_type_column] = pd.NA
            curated.loc[active_mask, match_type_column] = value
            state.curated = curated
        if state.verbose:
            print(f'  join_temporal_snapshot ({recipe_id}): {value}')
        return state

    if series:
        return _join_series_table(
            state,
            active,
            keys,
            key_form,
            _mark_all,
            recipe_id=recipe_id,
            date_column=date_column,
            vintage_column=vintage_column,
            columns=columns,
            period_rule=period_rule,
            entity_recipe=entity_recipe,
            match_type_column=match_type_column,
            prefix=prefix,
            require_panel=require_panel,
            no_panel_value=no_panel_value,
            mark_unmatched=mark_unmatched,
            source_token=source_token,
        )
    if period_rule is not None or entity_recipe is not None:
        raise ValueError(
            'period_rule and entity_recipe apply to a series enrichment only; '
            f'{recipe_id} is not one.'
        )

    refuse_stale_value_columns(recipe_id, state.admin_id, 'join_temporal_snapshot')
    try:
        ref = get_entities(recipe_id, admin_id=state.admin_id)
    except (FileNotFoundError, OSError, KeyError, ValueError):
        if not require_panel:
            raise
        return _mark_all(no_panel_value)
    if require_panel and (
        ref is None
        or vintage_column not in ref.columns
        or pd.to_numeric(ref[vintage_column], errors='coerce').nunique() < 2
    ):
        # One vintage is a roll, not a panel: joining a sale to the only
        # year on file would read as a temporal match while telling the
        # reader nothing the cross-sectional spine did not already say.
        return _mark_all(single_vintage_value)
    # Take the columns this roll actually has. One nationwide recipe
    # names one column list, and a county's roll is free not to carry
    # every field: Lake County FL has no `land_area_sqft`, and asking
    # for it failed the whole curate rather than attaching the seven
    # columns it does have.
    available = [c for c in columns if c != vintage_column and c in ref.columns]
    if not available:
        return _mark_all(no_panel_value) if require_panel else state
    ref_keys = [k for k in keys if k in ref.columns]
    ref = ref[[*ref_keys, vintage_column, *available]].copy()
    columns = [c for c in columns if c == vintage_column or c in available]
    for key in ref_keys:
        ref[key] = key_form(ref[key])
    ref[vintage_column] = pd.to_numeric(ref[vintage_column], errors='coerce').astype(
        'float64'
    )
    ref = ref.dropna(subset=[vintage_column])

    # A sale with no year cannot be placed in time at all, and
    # merge_asof refuses a null key outright. Set them aside under their
    # own label: calling them `not_in_panel` would blame the panel for a
    # gap in the sale record.
    undated = active[date_column].isna()
    if undated.any():
        if match_type_column:
            if match_type_column not in curated.columns:
                curated[match_type_column] = pd.NA
            curated.loc[active.index[undated], match_type_column] = 'no_sale_date'
        active = active[~undated]
    if active.empty:
        state.curated = curated
        return state

    def _match(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
        """One exact-key pass of the as-of (or exact-year) merge."""
        if direction == 'exact':
            right = right.drop_duplicates(subset=['_key', vintage_column])
            left = left.assign(_target_year=left[date_column] + offset_years)
            out = left.merge(
                right,
                left_on=['_key', '_target_year'],
                right_on=['_key', vintage_column],
                how='left',
            )
            out.index = left.index
            return out
        left_sorted = left.sort_values(date_column)
        out = pd.merge_asof(
            left_sorted,
            right.sort_values(vintage_column),
            left_on=date_column,
            right_on=vintage_column,
            by='_key',
            direction=direction,
        )
        out.index = left_sorted.index
        return out

    # The keys in the order given, each an exact comparison, each only
    # for rows no earlier key placed in the panel. Florida's sales name
    # their parcel by the DOR's statewide STATE_PAR_ID, which no county
    # renumbering changed, and by the county number: the first reaches
    # a sale across a renumbering, the second a row the first is
    # missing on. Neither is a score or a looser match of the other.
    pieces = []
    remaining = active
    for key in ref_keys:
        left = remaining.loc[remaining[key].notna(), [key, date_column]]
        if left.empty:
            continue
        right = ref[[key, vintage_column, *available]].dropna(subset=[key])
        found = _match(
            left.rename(columns={key: '_key'}), right.rename(columns={key: '_key'})
        )
        hit = found[vintage_column].notna()
        pieces.append(found.loc[hit])
        remaining = remaining.drop(index=found.index[hit])
    merged = (
        pd.concat(pieces).reindex(active.index)
        if pieces
        else pd.DataFrame(
            index=active.index, columns=[date_column, vintage_column, *available]
        )
    )

    matched = merged[vintage_column].notna()
    matched_index = merged.index[matched]

    for source_column in columns:
        dest_column = f'{prefix}{source_column}'
        if dest_column not in curated.columns:
            curated[dest_column] = pd.NA
        curated.loc[matched_index, dest_column] = merged.loc[
            matched, source_column
        ].to_numpy()

    if match_type_column:
        if match_type_column not in curated.columns:
            curated[match_type_column] = pd.NA
        is_exact = matched & (merged[date_column] == merged[vintage_column])
        curated.loc[merged.index[matched & ~is_exact], match_type_column] = (
            f'{direction}_fallback'
        )
        curated.loc[merged.index[matched & is_exact], match_type_column] = 'exact'
        if mark_unmatched is not None:
            # Every row still unset, not only this pass's active ones.
            # The last pass is usually a restricted one (a bare lot must
            # not inherit a later vintage's house), so marking only its
            # own rows leaves exactly the rows it declined to touch
            # blank: 0.4% of Volusia stayed empty that way, which is the
            # ambiguity this parameter exists to remove.
            curated.loc[curated[match_type_column].isna(), match_type_column] = (
                mark_unmatched
            )

    if source_token is not None:
        # In 'exact' mode every match is the year the recipe asked for;
        # only the as-of passes can land on a neighboring one.
        same_year = matched & (
            (merged[date_column] == merged[vintage_column])
            if direction != 'exact'
            else True
        )
        own_year = merged.index[same_year]
        other_year = merged.index[matched & ~same_year]
        for source_column in columns:
            if source_column == vintage_column:
                continue
            dest_column = f'{prefix}{source_column}'
            curated = record_source(curated, dest_column, own_year, source_token)
            curated = record_source(
                curated,
                dest_column,
                other_year,
                source_token,
                method=ImputationMethod.OTHER_YEAR,
            )

    state.curated = curated
    if state.verbose:
        print(
            f'  join_temporal_snapshot ({recipe_id}, {direction}): '
            f'matched {int(matched.sum()):,} / {len(active):,} active rows'
        )
    return state


def _is_enrichment(recipe_id: str) -> bool:
    """Whether *recipe_id* names an enrich recipe.

    An id no recipe has is left to the reference read, which reports it
    in the terms it always did.
    """
    try:
        recipe = get_recipe_by_id(recipe_id)
    except (KeyError, ValueError, OSError):
        return False
    return bool(recipe) and recipe.get('stage') == 'enrich'


def _join_series_table(
    state: CurateState,
    active: pd.DataFrame,
    keys: list[str],
    key_form,
    mark_all,
    *,
    recipe_id: str,
    date_column: str,
    vintage_column: str,
    columns: list,
    period_rule: str | None,
    entity_recipe: str | None,
    match_type_column: str | None,
    prefix: str,
    require_panel: bool,
    no_panel_value: str,
    mark_unmatched: str | None,
    source_token: str | None,
) -> CurateState:
    """`join_temporal_snapshot` on a series enrichment table.

    The long table (`io.enricher.series`) holds the (entity, period)
    pairs its requests asked for, not every period. An as-of merge over
    its rows would take whatever earlier period some other request
    happened to ask for, so the period each row needs is computed
    instead: by the rule the enrichment declared for the columns (or
    *period_rule*), from the periods the series has, and joined exactly.
    A pair the enrichment was not asked for stays unmatched rather than
    borrowing a neighbor's period.
    """
    curated = state.curated
    path = get_output_path(
        get_recipe_by_id(recipe_id), state.admin_id, entity_recipe_id=entity_recipe
    )
    if not path.exists():
        if not require_panel:
            raise FileNotFoundError(f'No {recipe_id} series table at {path}.')
        return mark_all(no_panel_value)
    raw = (pq.read_metadata(path).metadata or {}).get(SERIES_METADATA_KEY.encode())
    if raw is None:
        raise ValueError(
            f'{recipe_id} is not a series table; merge_enrichments joins a wide '
            'enrichment.'
        )
    if vintage_column != 'period':
        raise ValueError("A series table's vintage_column is 'period'.")
    layers = json.loads(raw)['layers']
    attached = [c for c in columns if c not in ('period', 'period_start')]
    unknown = [c for c in attached if c not in layers]
    if unknown:
        raise KeyError(f'{recipe_id} has no series column {unknown}.')
    specs = {
        (period_rule or layers[c]['rule'], tuple(layers[c]['periods']))
        for c in attached
    }
    if len(specs) != 1:
        raise ValueError(
            f'{attached} differ in period rule or periods; join each group '
            'with its own join_temporal_snapshot.'
        )
    rule, (first, last) = specs.pop()

    ref = read_parquet(path).reset_index()
    ref_keys = [k for k in keys if k in ref.columns]
    if not ref_keys:
        raise KeyError(f'{recipe_id} carries none of {keys!r} as its entity id.')
    for key in ref_keys:
        ref[key] = key_form(ref[key])
    ref['period'] = pd.to_numeric(ref['period']).astype('int64')

    years = request_years(curated.loc[active.index, date_column])
    target = answering_periods(years, range(int(first), int(last) + 1), rule)
    undated = years.isna() & (rule != 'now')
    no_period = target.isna() & ~undated
    if match_type_column and match_type_column not in curated.columns:
        curated[match_type_column] = pd.NA
    if match_type_column:
        curated.loc[undated.index[undated], match_type_column] = 'no_sale_date'
        curated.loc[no_period.index[no_period], match_type_column] = 'no_period'

    left = active.loc[target.notna(), keys].assign(_period=target[target.notna()])
    values = [c for c in columns if c != 'period' and c in ref.columns]
    pieces = []
    remaining = left
    for key in ref_keys:
        part = remaining.loc[remaining[key].notna(), [key, '_period']]
        if part.empty:
            continue
        right = ref[[key, 'period', *values]].dropna(subset=[key])
        right = right.drop_duplicates(subset=[key, 'period'])
        # The row labels travel under a name of their own: the
        # curated index may share its name with the key column.
        found = (
            part.rename_axis('_row')
            .reset_index()
            .merge(
                right,
                left_on=[key, '_period'],
                right_on=[key, 'period'],
                how='inner',
            )
        )
        found = found.set_index('_row').rename_axis(curated.index.name)
        pieces.append(found)
        remaining = remaining.drop(index=found.index)
    matched = pd.concat(pieces) if pieces else pd.DataFrame(columns=['period'])

    for source_column in columns:
        dest_column = f'{prefix}{source_column}'
        if dest_column not in curated.columns:
            curated[dest_column] = pd.NA
        if len(matched):
            curated.loc[matched.index, dest_column] = matched[source_column].to_numpy()
    if match_type_column:
        # The rule names one period, so a match is that period exactly.
        curated.loc[matched.index, match_type_column] = 'exact'
        if mark_unmatched is not None:
            curated.loc[curated[match_type_column].isna(), match_type_column] = (
                mark_unmatched
            )
    if source_token is not None and len(matched):
        for source_column in attached:
            curated = record_source(
                curated, f'{prefix}{source_column}', matched.index, source_token
            )
    state.curated = curated
    if state.verbose:
        print(
            f'  join_temporal_snapshot ({recipe_id}, series, {rule}): '
            f'matched {len(matched):,} / {len(active):,} active rows'
        )
    return state


# Replaces the join's values on the rows it qualifies: writes only.
@_register(
    'take_next_roll_when_built',
    phase='gather',
    reads=[
        '{join_key}',
        '{date_column}',
        '{match_type_column}',
        '{prefix}{market_column}',
        '{prefix}{land_column}',
        '{prefix}{structure_column}',
        _restrict_column,
    ],
    writes=[
        '{prefix}{vintage_column}',
        '{prefix}{columns}',
        '{match_type_column}',
        _snapshot_sidecars,
    ],
    reads_from={
        'recipe_id': [
            '{join_key}',
            '{vintage_column}',
            '{columns}',
            '{market_column}',
            '{land_column}',
            '{year_built_column}',
            '{structure_column}',
        ]
    },
)
def take_next_roll_when_built(
    state: CurateState,
    recipe_id: str,
    join_key: str | list[str],
    date_column: str,
    vintage_column: str,
    columns: list,
    prefix: str = '',
    match_type_column: str = 'property_match_type',
    restrict_to: dict | None = None,
    market_column: str = 'total_value_market',
    land_column: str = 'land_value_market',
    year_built_column: str = 'year_built',
    structure_column: str | None = None,
    match_type_value: str = 'built_in_sale_year',
    source_token: str | None = None,
    normalize_key: bool = False,
) -> CurateState:
    """Describe a house sold in the year it was finished by the next roll.

    A roll of year *t* states a property as it was on its assessment
    date, early in *t*, so the house on a lot sold later in *t* is often
    not on it yet: the sale-year roll reads a vacant lot under a sale
    the record itself calls improved. Measured 2026-10-23 on US-FL-LA:
    13.3% of improved sales showed no improvement value in the roll of
    their sale year and one in the roll after it.

    This step runs after an exact-year `join_temporal_snapshot` and
    replaces that year's values with the next year's where all of these
    are stated: the sale is within *restrict_to* (Florida: the sale's
    own vacant/improved code reads improved), the sale-year roll it was
    matched to gives no improvement (market value not above land
    value), and the next year's roll of the same property gives one,
    with a year built no later than the sale year. Every condition is a
    stated value; nothing is estimated. A row it changes takes
    *match_type_value* and, with *source_token*, sidecars marked
    `imputed`: its values come from a year other than the sale's, which
    the maintainer's rule for neighboring years marks (2026-10-24).

    What this is, against the design limits (L25 above all): the cells
    are filled from another row of the table, the same property's roll
    row of year *t+1*, found by exact keys the sale and the roll both
    state. No table or graph of values is built across properties, and
    no value is chosen by how often it co-occurs with a key: the one
    candidate row either meets the stated conditions or is not used.
    That is the position of the as-of join's fallback passes, which the
    maintainer kept, marked, on 2026-10-24; the marker lets a reader
    drop these rows.

    It reads the market basis only (`total_value_market` less
    `land_value_market`, ruling M40b); a unit or row without market
    values gets no result from it and keeps the sale-year values,
    unless *structure_column* is given: a row whose sale-year roll
    states 0 there is tested on that count alone (the next roll states
    more than 0), reading no value. A missing count is no 0.

    Florida's NO_BULDNG states 0 in the rolls of 2002 to 2007 and is
    blank, never 0, from 2008, so the count decides only on those
    rolls, where no market land is stated.
    Measured 2026-12-04 on US-FL-LA: the count takes 16,555 of 17,269 old takes.
    (The 17,269 are the sales before 2009 the step took before M40b.)

    Parameters
    ----------
    recipe_id : str
        The roll panel (as for `join_temporal_snapshot`).
    join_key : str or list of str
        Keys tried in order, each exact, as `join_temporal_snapshot`
        takes them.
    date_column, vintage_column, columns, prefix
        As given to the `join_temporal_snapshot` pass this follows.
    match_type_column : str, optional
        Only rows reading `exact` here are considered.
    restrict_to : dict, optional
        `{'column': ..., 'equals': ...}`: rows outside it are left alone.
        A column the table lacks selects nothing.
    market_column, land_column, year_built_column : str, optional
        Roll columns stating market total value, market land value and
        year built.
    structure_column : str, optional
        Roll column stating the number of buildings, as the source
        states it (not a derived count). Where the sale-year roll
        states 0 there, the count decides in place of the values.
    match_type_value : str, optional
        Written into *match_type_column* on the rows changed.
    source_token : str, optional
        Write `{column}_source` as a label naming *source_token* and the
        method `next_year` (`imputed from next year (fldor)`) on the rows
        changed (vintage column excepted), which tells them from the
        as-of join's `other_year` fills.
    normalize_key : bool, optional
        Strip keys of punctuation before comparing (default False).
    """
    curated = state.curated
    keys = [join_key] if isinstance(join_key, str) else list(join_key)
    keys = [k for k in keys if k in curated.columns]
    market_at = f'{prefix}{market_column}'
    land_at = f'{prefix}{land_column}'
    if (
        not keys
        or match_type_column not in curated.columns
        or market_at not in curated.columns
        or land_at not in curated.columns
    ):
        return state

    eligible = curated[match_type_column] == 'exact'
    if restrict_to:
        if restrict_to['column'] not in curated.columns:
            return state
        eligible &= curated[restrict_to['column']] == restrict_to['equals']
    improvement_then = pd.to_numeric(curated[market_at], errors='coerce') - (
        pd.to_numeric(curated[land_at], errors='coerce')
    )
    # A row whose sale-year roll states no building is tested on the
    # count alone; every other row on the market values, as before.
    structure_at = f'{prefix}{structure_column}' if structure_column else None
    if structure_at and structure_at in curated.columns:
        by_count = pd.to_numeric(curated[structure_at], errors='coerce').eq(0)
    else:
        by_count = pd.Series(False, index=curated.index)
    by_count &= eligible
    eligible &= (improvement_then <= 0).fillna(False) | by_count
    if not eligible.any():
        return state

    refuse_stale_value_columns(recipe_id, state.admin_id, 'take_next_roll_when_built')
    try:
        ref = get_entities(recipe_id, admin_id=state.admin_id)
    except (FileNotFoundError, OSError, KeyError, ValueError):
        return state
    needed = {market_column, land_column, year_built_column, vintage_column}
    if by_count.any():
        needed.add(structure_column)
    if ref is None or not needed <= set(ref.columns):
        return state
    available = [c for c in columns if c != vintage_column and c in ref.columns]
    ref_keys = [k for k in keys if k in ref.columns]
    extra = [
        c
        for c in (market_column, land_column, year_built_column, structure_column)
        if c is not None and c in needed and c not in available
    ]
    ref = ref[[*ref_keys, vintage_column, *available, *extra]].copy()
    ref[vintage_column] = pd.to_numeric(ref[vintage_column], errors='coerce')

    def key_form(values: pd.Series) -> pd.Series:
        text = _normalized(values) if normalize_key else values.astype('string')
        return text.astype('string').where(values.notna())

    sales = curated.loc[eligible, [*keys, date_column]].copy()
    sales['_next_year'] = pd.to_numeric(sales[date_column], errors='coerce') + 1
    for key in keys:
        sales[key] = key_form(sales[key])
    for key in ref_keys:
        ref[key] = key_form(ref[key])

    # The same exact keys in the same order as the as-of join: a row
    # placed by an earlier key is not looked up by a later one.
    found = []
    remaining = sales
    for key in ref_keys:
        left = remaining.loc[remaining[key].notna(), [key, '_next_year']]
        if left.empty:
            continue
        right = ref.dropna(subset=[key]).drop_duplicates(subset=[key, vintage_column])
        hit = left.reset_index().merge(
            right.drop(columns=[k for k in ref_keys if k != key]),
            left_on=[key, '_next_year'],
            right_on=[key, vintage_column],
            how='inner',
        )
        hit = hit.set_index(hit.columns[0])
        found.append(hit)
        remaining = remaining.drop(index=hit.index)
    if not found:
        return state
    nxt = pd.concat(found)

    year_built = pd.to_numeric(nxt[year_built_column], errors='coerce')
    improvement_next = pd.to_numeric(nxt[market_column], errors='coerce') - (
        pd.to_numeric(nxt[land_column], errors='coerce')
    )
    sale_year = pd.to_numeric(curated.loc[nxt.index, date_column], errors='coerce')
    counted = by_count.reindex(nxt.index).fillna(False).astype(bool)
    if counted.any():
        stated_next = pd.to_numeric(nxt[structure_column], errors='coerce') > 0
    else:
        stated_next = pd.Series(False, index=nxt.index)
    shows_building = stated_next.where(counted, improvement_next > 0)
    built = shows_building.astype(bool) & year_built.notna() & (year_built <= sale_year)
    changed = nxt.index[built.fillna(False).to_numpy()]
    if len(changed) == 0:
        return state

    for column in [vintage_column, *available]:
        dest = f'{prefix}{column}'
        if dest in curated.columns:
            curated.loc[changed, dest] = nxt.loc[changed, column].to_numpy()
    curated.loc[changed, match_type_column] = match_type_value
    if source_token is not None:
        for column in available:
            curated = record_source(
                curated,
                f'{prefix}{column}',
                changed,
                source_token,
                method=ImputationMethod.NEXT_YEAR,
            )
    state.curated = curated
    if state.verbose:
        print(
            f'  take_next_roll_when_built ({recipe_id}): {len(changed):,} of '
            f'{int(eligible.sum()):,} eligible sales take the next roll'
        )
    return state


@_register('derive_document_id', phase='standardize')
def derive_document_id(
    state: CurateState,
    candidates: list,
    output: str = 'sale_document_id',
    separator: str = '/',
    scope_column: str | None = None,
    unscoped_value: str | None = None,
) -> CurateState:
    """Name the recorded document (deed) behind each sale row.

    A deed covering several parcels is published once per parcel, and a
    consumer that treats each row as a sale counts one transfer several
    times. The document identifier is what lets the rows be recognized
    as one sale (:func:`count_parcels_per_document`,
    :func:`aggregate_multi_parcel_sales`), and every source spells it
    differently, which is why it is assembled here once rather than in
    every consumer.

    Parameters
    ----------
    candidates : list of list of str
        Column groups to try in order; the first whose columns are all
        present on a row names its document. Florida supplies a clerk
        instrument number for newer sales and an official-record book
        and page for older ones, so ``[[sale_clerk_instrument],
        [sale_book, sale_page]]``. Values are stripped of punctuation
        and joined by *separator*.
    output : str, optional
        Column written (default ``sale_document_id``). Missing where no
        candidate is complete.
    separator : str, optional
        Joins a multi-column candidate.
    scope_column : str, optional
        Column whose value is prefixed to the identifier (`value:id`),
        so that rows of different scopes never share one. With
        `sale_record_kind`, a deed and the assessor's last-sale record
        citing that deed's book and page stay two rows: counted or
        aggregated together they would read as one sale of two parcels.
        Assessor rows of one deed still share an identifier with each
        other, which is what lets a multi-parcel last sale be counted.
    unscoped_value : str, optional
        The *scope_column* value left unprefixed (`deed`), so identifiers
        already published for it do not change.
    """
    state.curated = sale_records.derive_document_id(
        state.curated, candidates, output, separator, scope_column, unscoped_value
    )
    if state.verbose:
        named = int(state.curated[output].notna().sum())
        print(
            f'  derive_document_id: {named:,} of {len(state.curated):,} rows name '
            'a document'
        )
    return state


@_register('count_parcels_per_document', phase='standardize')
def count_parcels_per_document(
    state: CurateState,
    parcel_column: str | list[str],
    document_column: str = 'sale_document_id',
    output: str = 'n_parcels_per_sale',
) -> CurateState:
    """Count the distinct parcels each recorded document covered.

    Written on every row, so a consumer can tell a multi-parcel sale from
    a single-parcel one before or after :func:`aggregate_multi_parcel_sales`
    has collapsed it. Run after the source's duplicate rows are removed
    (:func:`dedup_transactions`), or a document listed twice for the same
    parcel counts as two.

    Parameters
    ----------
    parcel_column : str or list of str
        Column identifying the parcel a row is about, or several in
        order of preference (`io.sale_records.count_parcels_per_document`).
    document_column : str, optional
        Column naming the document (default ``sale_document_id``).
    output : str, optional
        Column written (default ``n_parcels_per_sale``). Missing where
        the document is.
    """
    state.curated = sale_records.count_parcels_per_document(
        state.curated, parcel_column, document_column, output
    )
    return state


@_register('aggregate_multi_parcel_sales', phase='standardize')
def aggregate_multi_parcel_sales(
    state: CurateState,
    document_column: str = 'sale_document_id',
    weight_column: str | None = None,
    count_column: str = 'n_parcels_per_sale',
) -> CurateState:
    """Emit one row per recorded document instead of one per parcel.

    The rows of a multi-parcel deed are right about the price and wrong
    about the area: the source repeats one price on every parcel the
    deed covered. Grouped by document, the parcels become one observation
    whose extensive columns (an area, a count) are summed and whose
    other columns are taken from the row with the largest *weight_column*
    (the registry's aggregation rule decides which is which, through
    :func:`openplaces.table.aggregate_rows`). The price was never wrong;
    the denominator was.

    Rows with no document id, or alone on theirs, are kept as they are.
    The aggregated row keeps the index label of its heaviest member, so
    the entity id stays a real row's id, and *count_column* (written by
    :func:`count_parcels_per_document`) says how many rows it stands
    for. A column the registry does not know cannot be aggregated and is
    left missing on the aggregated rows.

    Parameters
    ----------
    document_column : str, optional
        Column naming the document (default ``sale_document_id``).
    weight_column : str, optional
        Column whose largest value picks the representative row for
        first-aggregated columns (a parcel area). Input order without it.
    count_column : str, optional
        Column holding the parcels-per-document count, kept as the
        representative member's value (default ``n_parcels_per_sale``).
    """
    state.curated, n_rows, n_documents, _members = (
        sale_records.aggregate_multi_parcel_sales(
            state.curated, document_column, weight_column, count_column
        )
    )
    if state.verbose and n_rows:
        print(
            f'  aggregate_multi_parcel_sales: {n_rows:,} rows on {n_documents:,} '
            'multi-parcel documents became one row each'
        )
    return state


@_register('assign_transaction_ids', phase='infer')
def assign_transaction_ids(
    state: CurateState,
    document_column: str = 'sale_document_id',
    label: str = 'sale',
) -> CurateState:
    """Index the curated sales by a stable id, scoped to the admin unit.

    A transaction had no id at all: the curated output carried an
    unnamed RangeIndex, so every county numbered its rows 0, 1, 2. That
    is invisible per county and destructive when counties are pooled -
    `export_delivery` de-duplicates on the index, because a footprint on
    a county line really is one entity curated twice, and pooling
    Wisconsin's 72 counties therefore kept 291,024 of 2,751,753 sales.
    A delivered sale also has to be referenceable by whoever reads it.

    The id is the recorded document, scoped by the admin unit that
    issued it (`US-FL-MD_<document>`), because document numbers repeat
    between counties.
    Measured 2026-09-23 on US: a document identifies a sale
    wherever the source names one: unique on 100% of Dane County WI and
    Alachua County FL rows, and on 94.8% of Miami-Dade's, whose other
    5.2% name no document at all (Florida's roll writes a blank book
    and page, which `derive_document_id` correctly reads as naming
    nothing). Those rows are fingerprinted instead, the same fallback
    `assign_entity_ids` uses for a property whose assessor issued no
    account number, but over a **deliberately minimal** column set:
    price and date first, and a further tier only where that leaves two
    unnamed sales sharing a fingerprint
    (`TRANSACTION_FINGERPRINT_TIERS`). Every column in the hash is a
    column that can change a published id, so the fewest that separate
    the rows is the right number rather than every column that might.

    Runs after `aggregate_multi_parcel_sales`, so a deed covering
    several parcels is already one row and gets one id.

    Parameters
    ----------
    state : CurateState
        Curation state; `state.curated` is re-indexed in place.
    document_column : str, optional
        Column holding the recorded document's identifier.
    label : str, optional
        Name used for rows the source gave no document, appearing in
        their id as `{admin}_{label}:{fingerprint}`.
    """
    curated = state.curated
    if curated is None or curated.empty:
        return state

    if document_column not in curated.columns:
        # Without a document there is nothing to name a sale by except
        # its content; say so rather than minting silently from a
        # fingerprint alone.
        warnings.warn(
            f'assign_transaction_ids: no {document_column!r} column, so '
            'every sale is named by its content fingerprint. Run '
            'derive_document_id first if the source carries a document '
            'reference.',
            stacklevel=2,
        )

    state.curated, report = sale_records.mint_transaction_ids(
        curated, str(state.admin_id), document_column, label
    )
    # A document that names many rows names none of them. Those rows
    # still get an id, by suffix, but the id stops being the reference
    # a reader could look the sale up by, so say so rather than let a
    # county quietly ship `..._2`, `..._3` throughout.
    repeated = report['n_repeated_documents']
    if repeated > REPEATED_DOCUMENT_SHARE * report['n_rows']:
        warnings.warn(
            f'assign_transaction_ids: {repeated:,} of {report["n_rows"]:,} '
            f'sales share their {document_column!r} with another, so '
            'that column is not identifying them. They are separated '
            'by suffix; check what derive_document_id found for this '
            'source.',
            stacklevel=2,
        )
    if state.verbose:
        print(
            f'  assign_transaction_ids: {report["n_rows"]:,} sales, '
            f'{state.curated.index.nunique():,} ids '
            f'({report["n_unnamed"]:,} fingerprinted over '
            f'{report["tiers_used"]} tier(s))'
        )
    return state
