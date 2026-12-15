"""Registered curation steps that fill missing canonical values."""

from __future__ import annotations

import numpy as np
import pandas as pd

from openplaces.io.curator import CurateState, _register


# A fill and a cast: stated values stay, so it writes, never decides.
@_register(
    'fill_missing_numeric', phase='infer', reads=['{columns}'], writes=['{columns}']
)
def fill_missing_numeric(
    state: CurateState,
    columns: list[str],
    fill_value: float = 0,
    dtype: str = 'int64',
) -> CurateState:
    """Fill missing values in numeric columns, then cast to *dtype*.

    For an evidence-derived column where a missing value carries different
    meaning than a confirmed value of *fill_value* (e.g. "no Overture address
    point matched this footprint at all" vs. "an Overture point matched and
    reported 0 dwellings"), place this step after anything that should see
    the true missing value (a priority reconciliation, a vote) — from that
    point on it only reshapes the column for output.

    Parameters
    ----------
    columns : list of str
        Columns to fill and cast. Missing columns are skipped.
    fill_value : float, optional
        Value used to fill missing entries (default 0).
    dtype : str, optional
        Target dtype after filling (default ``'int64'``).
    """
    curated = state.curated
    for col in columns:
        if col in curated.columns:
            curated[col] = (
                pd.to_numeric(curated[col], errors='coerce')
                .fillna(fill_value)
                .astype(dtype)
            )
    state.curated = curated
    return state


# Columns impute_n_dwellings reads, in preference order, most specific
# first. Deliberately an explicit ordered list and not a prefix scan:
# several occupancy-shaped columns coexist on the footprint spine with
# different vocabularies (a coarsened class, a vote on Overture dwelling
# counts, a raw source code), only one of which keys the lookup, and a
# prefix scan silently took whichever DataFrame order happened to put
# first. That made the step's output depend on incidental column order,
# up to imputing nothing at all.
_DWELLING_CLASS_COLUMNS = (
    'occupancy_type_building_nsi',
    'occupancy_type',
    'damage_subcategory',
    'tax_subclass_description',
    'tax_subclass_group',
)


def _dwelling_class_reads(args) -> list[str]:
    """The count it fills and the class columns it may key on."""
    column = args.get('column')
    return [args['target'], *((column,) if column else _DWELLING_CLASS_COLUMNS)]


# A fill behind the count's lanes, so it declares that it writes and
# decides nothing. In the building curate it fills the preliminary
# count, which decide_dwellings turns into n_dwellings after the class.
@_register(
    'impute_n_dwellings',
    phase='infer',
    reads=[_dwelling_class_reads],
    writes=['{target}', '{target}_source'],
)
def impute_n_dwellings(
    state: CurateState, column: str | None = None, target: str = 'n_dwellings'
) -> CurateState:
    """Fill a missing dwelling count from an occupancy-class lookup.

    Rows still missing a dwelling-unit count after value reconciliation are
    filled from an occupancy-class column, using the occupancy-to-units
    mapping from Lochhead et al. (2026, Table 3). That mapping is keyed on
    the NSI occupancy vocabulary, so the column has to carry it: a column
    holding a coarsened class or a raw source code matches no key and
    imputes nothing. A filled cell's label is `imputed from class`.

    Parameters
    ----------
    column : str, optional
        Occupancy-class column to read. Defaults to the first of
        ``occupancy_type_building_nsi``, ``occupancy_type``,
        ``damage_subcategory``, ``tax_subclass_description``,
        ``tax_subclass_group`` present on the curated
        frame. A named column that is absent is skipped, like a missing
        default, rather than raising.
    target : str, optional
        The count to fill (default ``n_dwellings``; the building curate
        fills ``n_dwellings_preliminary``).
    """
    from openplaces.io.harmonizer.attributes import _OCC_UNITS

    curated = state.curated
    if target not in curated.columns:
        curated[target] = np.nan

    null_mask = curated[target].isna()
    if null_mask.any():
        candidates = (column,) if column else _DWELLING_CLASS_COLUMNS
        subgroup_col = next((c for c in candidates if c in curated.columns), None)
        if subgroup_col is None and state.verbose:
            print(
                '  impute_n_dwellings: none of '
                f'{", ".join(candidates)} present; skipping.'
            )
        if subgroup_col is not None:
            inferred = curated.loc[null_mask, subgroup_col].map(_OCC_UNITS)
            curated.loc[null_mask, target] = inferred
            from openplaces.io.curator.provenance import (
                ImputationMethod,
                record_source,
            )

            # No route: the count comes from the published table, not
            # from a source of this unit (`imputed from class`).
            filled = null_mask & curated[target].notna()
            record_source(
                curated, target, filled, None, method=ImputationMethod.CLASS_LOOKUP
            )

    state.curated = curated
    return state


_GROUP_STATISTICS = {
    'mode': lambda s: s.mode().iloc[0] if not s.mode().empty else pd.NA,
    'mean': 'mean',
    'median': 'median',
    'min': 'min',
    'max': 'max',
}


# Writes every row's output from its cohort, replacing what was there,
# so it decides the output (occupancy_group_tax in the parcel curate).
#: The market columns impute_market_values_from_assessed fills where a
#: recipe names none.
_MARKET_VALUE_COLUMNS = (
    'improvement_value_market',
    'land_value_market',
    'total_value_market',
)


def _market_value_columns(args) -> list[str]:
    """The market columns the step fills."""
    return list(args.get('columns') or _MARKET_VALUE_COLUMNS)


def _assessed_value_columns(args) -> list[str]:
    """The assessed sibling of each market column, and its label."""
    from openplaces.core.value_basis import swap_value_basis

    names = []
    for column in _market_value_columns(args):
        assessed = swap_value_basis(column, 'assessed')
        if assessed:
            names += [assessed, f'{assessed}_source']
    return names


def _market_value_writes(args) -> list[str]:
    """The market columns and their labels."""
    columns = _market_value_columns(args)
    return [*columns, *(f'{column}_source' for column in columns)]


# A fill: a stated market value stays, so it writes and never decides.
@_register(
    'impute_market_values_from_assessed',
    phase='infer',
    reads=[_market_value_columns, _assessed_value_columns],
    writes=[_market_value_writes],
)
def impute_market_values_from_assessed(
    state: CurateState,
    columns: list[str] | None = None,
    ratio: float = 1.0,
) -> CurateState:
    """Fill a missing market value from the record's assessed value.

    Where a record states no market value for a part (improvement,
    land, total) and an assessed value above 0, the market cell is
    filled with the assessed value times *ratio* and labeled `imputed
    from assessed value (<source>)`, the source being the one that
    stated the assessed value. The assessed column is not changed, and
    a stated market value, a 0 included, is never replaced.

    An assessed 0 is not copied: on an exempt building the roll can
    state an assessed improvement of 0 beside a market value above 0.
    Measured 2026-12-15 on US-NC-WIL: 885 of 34,025 rows, assessed 0, market above 0.

    This is the one step that writes one basis into another's column
    (maintainer's ruling "YB2 method ok", 2026-12-15), so it is run
    only by a curate recipe, late, and only by the patch of a state
    where the ratio is measured; no national recipe names it. A filled
    cell is an estimate: the delivery imputation does not learn from it
    (`building_imputation.drop_imputed_cells`).

    The ratio is a fixed number per state, measured on rolls that state
    both bases in one row, not a ratio of the record's own totals
    (that is the harmonize method `assessment_ratio`) and not a
    sales ratio: no sale price and no period enter it.
    Improvement value, market over assessed, per lot:
    Measured 2026-12-15 on US-NC-WIL: 33,140 lots, median 1.0000, 99.9% within 1%.
    Measured 2026-12-15 on US-NC-BLA: 16,622 lots, median 1.0000, 99.2% within 1%.

    Land and total are filled the same way on the maintainer's word,
    with a known understatement: on land in a present-use program the
    assessed land value, and so the assessed total, is net of the
    deferral, which the improvement value is not.

    Parameters
    ----------
    columns : list of str, optional
        The market columns to fill (default improvement, land and
        total). Each must state the market basis in its name; its
        assessed sibling is read (`core.value_basis.swap_value_basis`).
        A column whose sibling the table lacks is skipped.
    ratio : float, optional
        Market value over assessed value (default 1.0). Must be above 0.

    Raises
    ------
    ValueError
        If a column's name does not state the market basis, or *ratio*
        is not above 0.
    """
    from openplaces.core.provenance import ImputationMethod
    from openplaces.core.value_basis import name_basis, swap_value_basis
    from openplaces.io.curator.provenance import record_sources, source_column

    if not ratio > 0:
        raise ValueError(f'ratio must be above 0, not {ratio!r}.')
    columns = list(columns or _MARKET_VALUE_COLUMNS)
    for column in columns:
        if name_basis(column) != 'market':
            raise ValueError(
                f'impute_market_values_from_assessed fills market columns only; '
                f'{column!r} does not state the market basis.'
            )
    curated = state.curated
    for column in columns:
        assessed_name = swap_value_basis(column, 'assessed')
        if assessed_name not in curated.columns:
            continue
        assessed = pd.to_numeric(curated[assessed_name], errors='coerce').astype(
            'float64'
        )
        market = (
            pd.to_numeric(curated[column], errors='coerce').astype('float64')
            if column in curated.columns
            else pd.Series(np.nan, index=curated.index)
        )
        fill = market.isna() & (assessed > 0)
        if state.verbose:
            print(
                f'  impute_market_values_from_assessed: {column} filled on '
                f'{int(fill.sum()):,} of {len(curated):,} rows.'
            )
        if not fill.any():
            continue
        curated[column] = market.where(~fill, assessed * ratio)
        side = source_column(assessed_name)
        tokens = (
            curated[side].astype(object)
            if side in curated.columns
            else pd.Series(pd.NA, index=curated.index, dtype=object)
        )
        record_sources(
            curated,
            column,
            tokens,
            mask=fill,
            method=ImputationMethod.ASSESSED_VALUE,
        )
    state.curated = curated
    return state


@_register(
    'impute_from_group_statistic',
    phase='infer',
    reads=['{group_column}', '{value_column}'],
    writes=['{output}', '{output}_source'],
    decides=['{output}'],
)
def impute_from_group_statistic(
    state: CurateState,
    group_column: str,
    value_column: str,
    output: str,
    statistic: str = 'mode',
    overrides: str | None = None,
) -> CurateState:
    """Impute each row's output from a grouped statistic of another column.

    For every row, *output* is set to a statistic of *value_column* computed
    across all rows sharing the same *group_column* value (its cohort). The
    default *statistic* is the mode (most common value), which learns a
    group -> value mapping by majority vote; mean, median, min, and max are also
    supported for numeric columns.

    An optional *overrides* crosswalk corrects known-bad group mappings: a
    two-column lookup (group value -> corrected output) loaded by recipe id.
    Corrections win wherever the row's group is a key in the table — even when
    the correction itself is blank (explicit null), which suppresses the
    learned statistic for that group rather than falling back to it. Matching
    is exact after trimming surrounding whitespace only (no case-folding or
    punctuation normalization), so override CSV keys must match the group
    column's real values. The grouped statistic fills every other group.

    Generic over any pair of columns: holds no references to specific entities
    or sources, so it can be reused for any cross-linked categorical columns.

    Parameters
    ----------
    group_column : str
        Column whose value defines each row's cohort.
    value_column : str
        Column the statistic is computed over within each cohort.
    output : str
        Name of the column to write.
    statistic : str, optional
        Cohort statistic: mode (default), mean, median, min, or max.
    overrides : str, optional
        Recipe id of a two-column correction crosswalk
        (group value -> corrected output). Corrections take precedence over the
        computed statistic.
    """
    curated = state.curated
    if group_column not in curated or value_column not in curated:
        # Still declare the output: downstream steps and curated-reference
        # readers treat a missing declared column as a recipe error. A
        # cohort input this admin unit lacks (e.g. no NSI coverage) yields
        # an all-null output, the enricher's absent-coverage convention.
        if output not in curated:
            curated[output] = np.nan
        return state

    func = _GROUP_STATISTICS.get(statistic)
    if func is None:
        raise ValueError(
            f'Unknown statistic {statistic!r}; expected one of '
            f'{", ".join(_GROUP_STATISTICS)}.'
        )

    paired = curated[[group_column, value_column]].dropna()
    base = paired.groupby(group_column, observed=True)[value_column].agg(func)
    mapped = curated[group_column].map(base)

    if overrides:
        from openplaces.io.transform import get_crosswalk

        corrections = get_crosswalk({'recipe_id': overrides})
        corrections.index = corrections.index.astype('string').str.strip()
        repeated = corrections.index[corrections.index.duplicated()].unique()
        if len(repeated):
            shown = ', '.join(repr(str(k)) for k in repeated[:5])
            more = f' (and {len(repeated) - 5} more)' if len(repeated) > 5 else ''
            # pandas would otherwise raise InvalidIndexError from the
            # .map() below, naming neither the crosswalk nor the key.
            raise ValueError(
                f'Override crosswalk {overrides!r} maps {shown}{more} more '
                f'than once, so {output!r} has no single correction for '
                'them. Keys are compared after trimming surrounding '
                'whitespace; each group value must appear exactly once.'
            )
        keys = curated[group_column].astype('string').str.strip()
        has_override = keys.isin(corrections.index)
        mapped = mapped.where(~has_override, keys.map(corrections))

    curated[output] = mapped

    # Every value this step writes is a cohort statistic or a
    # hand-entered correction -- none of it read off the row's own
    # record -- so the whole column is marked derived. The override
    # token stays distinguishable from the learned one: they fail in
    # different ways, and a reader chasing a wrong group mapping needs
    # to know which produced it.
    from openplaces.io.curator.provenance import ImputationMethod, record_source

    # The method is the whole label (`imputed from group value`).
    record_source(
        curated,
        output,
        mapped.notna(),
        None,
        method=ImputationMethod.GROUP_STATISTIC,
    )
    if overrides:
        record_source(
            curated,
            output,
            has_override & mapped.notna(),
            None,
            method=ImputationMethod.OVERRIDE,
        )

    state.curated = curated

    if state.verbose:
        n = int(mapped.notna().sum())
        print(
            f'  impute_from_group_statistic: {output} set for {n:,} rows '
            f'(statistic={statistic}).'
        )
    return state
