"""
Transformation engine for applying variable transformations to DataFrames.

This module provides a flexible system for transforming variables based on
YAML recipe specifications. It supports:
- Unary operations (log, arcsinh, power, etc.)
- Binary operations (arithmetic on two columns)
- Aggregate operations (sum, min, max across multiple columns)
- String remapping and reclassification
- Conditional transformations
- Date/time extractions
- Complex expressions
- Group operations over the rows that share a key (weighted mode)
- Row-conditioned copies and per-row ratio scaling of a column
- Pattern-based transformations
"""

import os
import warnings
from collections.abc import Callable
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from openplaces.core.constants import AC_TO_SQFT
from openplaces.io.readers import get_admin
from openplaces.recipe import get_recipe_by_id

# Re-exported: moved to openplaces.table so geo/ can use it without
# importing a higher layer.
from openplaces.table import add_unique_suffix  # noqa: F401

# Operations


def _parse_currency(x: pd.Series) -> pd.Series:
    """Parse currency-formatted strings while preserving invalid values as NA."""
    values = x.astype('string').str.strip()
    values = values.str.replace(r'[$,]', '', regex=True)
    values = values.str.replace(r'^\((.*)\)$', r'-\1', regex=True)
    return pd.to_numeric(values, errors='coerce')


def _to_string_series(x: pd.Series) -> pd.Series:
    """Render a column as strings without float or missing-value artifacts.

    An id column that became float64 because some rows were blank renders
    as '001.0' under a plain astype(str), which survives into every id
    assembled from it and never matches the source's own. Whole-numbered
    floats therefore go through a nullable integer first. Missing values
    stay missing rather than becoming the text 'nan'.

    Parameters
    ----------
    x : pd.Series
        Column to render.
    """
    if pd.api.types.is_float_dtype(x):
        finite = x.dropna()
        if len(finite) == 0 or ((finite % 1) == 0).all():
            x = x.astype('Int64')
    return x.astype('string')


def _concat_columns(cols: list[pd.Series], sep: str = '') -> pd.Series:
    """Join columns row-wise into one string column.

    Returns a Series even for a zero-row frame, where DataFrame.agg
    returns an empty DataFrame and the caller's column assignment fails.

    Parameters
    ----------
    cols : list of pd.Series
        Columns to join, in order. Missing values contribute an empty
        string, so a row missing one part still yields the other parts.
    sep : str
        Separator placed between the parts.
    """
    frame = pd.concat([_to_string_series(c).fillna('') for c in cols], axis=1)
    if frame.empty:
        return pd.Series([], index=frame.index, dtype=object)
    return frame.agg(sep.join, axis=1)


def _coalesce_columns(
    cols: list[pd.Series], empty_values: list[Any] | None = None
) -> pd.Series:
    """Take each row's first present value across columns, in order.

    A source that splits one concept over mutually exclusive columns
    needs the two read as one: a Philippine city carries a province
    code, or none at all in Metro Manila, which has no provinces and
    where the region is the parent instead. Concatenating them would be
    wrong and an outer join would duplicate rows, so the columns are
    coalesced into the single parent code.

    Missing, blank, and any value named in `empty_values` count as
    absent. The sentinel list exists because a JSON source commonly
    writes "not applicable" as `false` or `0` rather than as null, and
    those arrive as ordinary strings once the column is rendered.

    Parameters
    ----------
    cols : list of pd.Series
        Columns to read, highest priority first.
    empty_values : list, optional
        Further values that count as absent, compared as text.
    """
    sentinels = {str(value) for value in (empty_values or [])}
    result = pd.Series(pd.NA, index=cols[0].index, dtype='string')
    for col in cols:
        values = _to_string_series(col)
        present = values.notna() & (values.str.strip() != '')
        if sentinels:
            present &= ~values.isin(sentinels)
        result = result.where(result.notna(), values.where(present))
    return result


def _resolve_century(x: pd.Series, pivot: int = 68) -> pd.Series:
    """Expand a 2-digit year to 4 digits using the POSIX ``%y`` convention.

    Values 0-``pivot`` map to 20xx; (``pivot``, 99] map to 19xx. Values
    already >= 100 pass through unchanged. Matches the ``strptime('%y')``
    rule (default pivot 68: 00-68 -> 2000-2068, 69-99 -> 1969-1999).
    """
    values = pd.to_numeric(x, errors='coerce')
    # A nullable ('Int64') input makes the comparison a BooleanArray whose
    # NA np.where cannot evaluate; missing years take either branch, since
    # values + century is missing regardless.
    below_pivot = (values <= pivot).fillna(False)
    century = pd.Series(np.where(below_pivot, 2000, 1900), index=values.index)
    return values.where(values >= 100, values + century)


def _to_datetime(
    x: pd.Series, format: str | None = None, latest_year: int | None = None
) -> pd.Series:
    """Parse dates; unparseable values become missing.

    Parameters
    ----------
    x : pd.Series
        Values to parse.
    format : str, optional
        A strptime format (`'%d-%b-%y'`). Without it pandas infers one.
    latest_year : int, optional
        For a two-digit year (`%y`): a date parsed after this year is
        moved back a century. strptime reads 00-68 as 2000-2068, so a
        layer of closings since the 1930s written `DD-MON-YY` reads a
        1950 closing as 2050; with `latest_year` set to the year the
        layer was extracted it reads 1950. A 1925 closing still reads
        2025, which no rule on the text alone can tell apart.
    """
    parsed = pd.to_datetime(x, format=format, errors='coerce')
    if latest_year is not None:
        late = (parsed.dt.year > latest_year).fillna(False)
        parsed = parsed.mask(late, parsed - pd.DateOffset(years=100))
    return parsed


def _set_null(x: pd.Series) -> pd.Series:
    """Empty a column, keeping its dtype wherever the dtype can hold NA.

    Used to discard a source column that is wrong for one admin unit
    (see a transformation's `admin_ids`), so the column stays in the
    schema and a later source can fill it. A NumPy integer or boolean
    column cannot hold a missing value, so it becomes the matching
    nullable dtype ('Int64', 'UInt64', 'boolean') rather than float64.
    A categorical keeps its categories.

    Parameters
    ----------
    x : pd.Series
        Column to empty.
    """
    nullable = {'i': 'Int64', 'u': 'UInt64', 'b': 'boolean'}
    if isinstance(x.dtype, np.dtype) and x.dtype.kind in nullable:
        x = x.astype(nullable[x.dtype.kind])
    return x.mask(np.ones(len(x), dtype=bool))


UNARY_OPS: dict[str, Callable] = {
    'log': np.log,
    'arcsinh': np.arcsinh,
    'arcsinh_median_centered': lambda x: np.arcsinh(x / x.median()),
    'sqrt': np.sqrt,
    'exp': np.exp,
    'abs': np.abs,
    'power': lambda x, exponent: x**exponent,
    'parse_currency': _parse_currency,
    'resolve_century': _resolve_century,
    'to_numeric': lambda x: pd.to_numeric(x, errors='coerce'),
    # Rounds away float noise before a code packed into decimals is
    # split (a bath count published as 2.1 for two full and one half).
    'round': lambda x, decimals=0: pd.to_numeric(x, errors='coerce').round(decimals),
    'to_datetime': _to_datetime,
    # Esri serializes a date field as epoch milliseconds in f=geojson,
    # which to_datetime reads as nanoseconds and places in 1970. Dates
    # before 1970 arrive negative and are kept.
    'epoch_ms_to_datetime': lambda x: pd.to_datetime(
        pd.to_numeric(x, errors='coerce'), unit='ms', errors='coerce'
    ),
    'null_if_equal': lambda x, value: x.mask(x == value),
    'set_null': _set_null,
    'acres_to_sqft': lambda x: pd.to_numeric(x, errors='coerce') * AC_TO_SQFT,
}

BINARY_OPS: dict[str, Callable] = {
    'add': lambda x, y: x + y,
    'subtract': lambda x, y: x - y,
    'multiply': lambda x, y: x * y,
    'divide': lambda x, y: x / y,
    'power': lambda x, y: x**y,
    'mod': lambda x, y: x % y,
}


def _coalesce(cols: list[pd.Series], fill_na=None) -> pd.Series:
    """First non-missing value across *cols*, in the order given.

    For a source that states one fact in two columns depending on the
    row: Eau Claire County WI has two assessors, and a parcel's working
    number is the city's where the city assesses it and the county's
    elsewhere. An empty string counts as missing, since that is how a
    text column says "nothing here".
    """
    result = cols[0].astype(object).where(cols[0].notna() & cols[0].ne(''))
    for col in cols[1:]:
        result = result.where(result.notna(), col.where(col.ne('')))
    return result if fill_na is None else result.fillna(fill_na)


AGGREGATE_OPS: dict[str, Callable] = {
    'coalesce': _coalesce,
    'sum': lambda cols, fill_na=None: _aggregate_cols(cols, 'sum', fill_na),
    'min': lambda cols, fill_na=None: _aggregate_cols(cols, 'min', fill_na),
    'max': lambda cols, fill_na=None: _aggregate_cols(cols, 'max', fill_na),
    'mean': lambda cols, fill_na=None: _aggregate_cols(cols, 'mean', fill_na),
    'any_gt': lambda cols, threshold=0, fill_na=0: _any_threshold(
        cols, threshold, fill_na, '>'
    ),
    'any_lt': lambda cols, threshold=0, fill_na=0: _any_threshold(
        cols, threshold, fill_na, '<'
    ),
    'all_gt': lambda cols, threshold=0, fill_na=0: _all_threshold(
        cols, threshold, fill_na, '>'
    ),
}

CONDITIONAL_OPS: dict[str, Callable] = {
    'less_than': lambda x, threshold: (x < threshold).astype(int),
    'less_equal': lambda x, threshold: (x <= threshold).astype(int),
    'greater_than': lambda x, threshold: (x > threshold).astype(int),
    'greater_equal': lambda x, threshold: (x >= threshold).astype(int),
    'equal': lambda x, threshold: (x == threshold).astype(int),
    'not_equal': lambda x, threshold: (x != threshold).astype(int),
}

DATETIME_OPS: dict[str, Callable] = {
    'year': lambda x: x.dt.year,
    'month': lambda x: x.dt.month,
    'year_month': lambda x: x.dt.strftime('%Y-%m'),
    'day': lambda x: x.dt.day,
    'dayofyear': lambda x: x.dt.dayofyear,
    'quarter': lambda x: x.dt.quarter,
    # Formatted through strftime rather than astype(str) on the numeric
    # parts, which render as '2020.0-4.0' in any partition holding a NaT
    # and would give one quarter two keys.
    'year_quarter': lambda x: (
        x.dt.strftime('%Y') + '-' + x.dt.quarter.astype('Int64').astype(str)
    ),
    'year_continuous': lambda x: x.dt.year + x.dt.dayofyear.div(365),
}
TITLE_LOWERCASE = {
    'de',
    'del',
    'la',
    'el',
    'los',
    'las',
    'y',
    'e',
    'o',
    'al',
    'en',
    'a',
}
STRING_OPS: dict[str, Callable] = {
    'substring': lambda x, start, end=None: x.str[start:end],
    'upper': lambda x: x.str.upper(),
    'lower': lambda x: x.str.lower(),
    'title_smart': lambda x: x.apply(
        lambda s: (
            ' '.join(
                w.capitalize()
                if i == 0 or w.lower() not in TITLE_LOWERCASE
                else w.lower()
                for i, w in enumerate(str(s).split())
            )
            if pd.notna(s)
            else s
        )
    ),
    'strip': lambda x: x.str.strip(),
    'lstrip': lambda x, chars=None: x.str.lstrip(chars),
    'replace': lambda x, old, new: x.str.replace(old, new, regex=False),
    'concat': _concat_columns,
    'coalesce': _coalesce_columns,
    'add_prefix': lambda x, prefix: prefix + x.astype(str),
    'add_suffix': lambda x, suffix: x.astype(str) + suffix,
    'split_take': lambda x, sep, index=0: x.str.split(sep).str[index],
    'extract_named': lambda x, pattern: x.str.extract(pattern),
    'zfill': lambda x, width: x.str.zfill(width),
}

# Helper functions for aggregate operations


def _aggregate_cols(cols: list[pd.Series], operation: str, fill_na) -> pd.Series:
    """Aggregate multiple columns row-wise with one operation.

    A row whose inputs are all missing stays missing, as it already does
    for min, max and mean: a parcel with no assessed value in any input
    column has an unknown total, not a total of zero. Pass *fill_na* to
    treat a missing input as a number instead, which fills before the
    aggregation and so keeps producing a value for such a row.

    Parameters
    ----------
    cols : list of pd.Series
        Columns to aggregate, all sharing an index.
    operation : str
        Name of the DataFrame method to apply row-wise ('sum', 'min',
        'max', 'mean').
    fill_na : scalar or None
        Value substituted for missing inputs before aggregating.
    """
    df_temp = pd.concat(cols, axis=1)
    if fill_na is not None:
        df_temp = df_temp.fillna(fill_na)
    if operation == 'sum':
        # sum is the only one of these that treats an all-missing row as
        # a total rather than as unknown; min_count aligns it with the
        # other three.
        return df_temp.sum(axis=1, min_count=1)
    return getattr(df_temp, operation)(axis=1)


def _any_threshold(
    cols: list[pd.Series], threshold: float, fill_na, comparison: str
) -> pd.Series:
    """Check if any column meets threshold condition."""
    df_temp = pd.concat(cols, axis=1)
    if fill_na is not None:
        df_temp = df_temp.fillna(fill_na)
    if comparison == '>':
        return (df_temp > threshold).any(axis=1).astype(int)
    elif comparison == '<':
        return (df_temp < threshold).any(axis=1).astype(int)


def _all_threshold(
    cols: list[pd.Series], threshold: float, fill_na, comparison: str
) -> pd.Series:
    """Check if all columns meet threshold condition."""
    df_temp = pd.concat(cols, axis=1)
    if fill_na is not None:
        df_temp = df_temp.fillna(fill_na)
    if comparison == '>':
        return (df_temp > threshold).all(axis=1).astype(int)
    elif comparison == '<':
        return (df_temp < threshold).all(axis=1).astype(int)


def _get_input_value(df, input_ref):
    """Get value from dataframe or return scalar."""
    if isinstance(input_ref, str) and input_ref in df.columns:
        return df[input_ref]
    else:
        # It's a scalar (int, float, str, etc.)
        return input_ref


# Main transformation engine


def _resolve_crosswalk_id(crosswalk_id: str, admin_id: Any) -> str:
    """Substitute the partition's admin unit into a crosswalk id.

    One national recipe can then read a per-state sidecar:
    `{admin2_id}_property-shovels-2026_county-name-remap` resolves to the
    North Carolina table for a North Carolina partition. The alternative
    -- one merged national table keyed on county name -- is unsafe where
    two states share a county name, and 17 names occur in both North
    Carolina and Texas alone.

    A placeholder with no admin unit to fill it is left as-is, so the
    lookup fails on a missing crosswalk rather than quietly reading
    whichever table happens to be first.
    """
    if '{' not in crosswalk_id or admin_id is None:
        return crosswalk_id
    levels = tuple(getattr(admin_id, 'levels', ()) or ()) or tuple(
        x for x in str(admin_id).split('-') if x
    )
    for depth in (3, 2, 1):
        token = f'{{admin{depth}_id}}'
        if token in crosswalk_id and len(levels) >= depth:
            crosswalk_id = crosswalk_id.replace(token, '-'.join(levels[:depth]))
    return crosswalk_id


def _in_admin_scope(
    config: dict[str, Any], process_admin_id: Any, silent: bool = False
) -> bool:
    """Decide whether an admin-scoped transformation applies to a chunk.

    A transformation entry may carry `admin_ids`, a list of admin ids.
    It then runs only on a chunk whose admin unit is one of them or a
    descendant of one (`US-TX-ORA` is covered by `US-TX-ORA` and by
    `US-TX`). A statewide source is often wrong in one county only, and
    this is how a recipe corrects that county without forking the
    recipe or naming geography in code.

    The decision is made per chunk, never per row: a chunk coarser than
    a listed id (a whole state, when `US-TX-ORA` is listed) mixes rows
    inside and outside the scope, so the transformation is skipped with
    a warning rather than applied to rows it was not written for. The
    same holds when no chunk admin unit is known at all.

    Parameters
    ----------
    config : dict
        One transformation entry. Without `admin_ids` it always
        applies.
    process_admin_id : str or AdminId or None
        Admin unit the chunk being transformed covers.
    silent : bool
        Suppress the warning for a chunk that cannot be scoped.

    Returns
    -------
    bool
        True when the transformation should run on this chunk.
    """
    scope = config.get('admin_ids')
    if scope is None:
        return True
    if isinstance(scope, str):
        scope = [scope]
    listed = [str(s) for s in scope]
    target = config.get('output', config.get('pattern'))
    if process_admin_id is None:
        if not silent:
            warnings.warn(
                f"Skipping admin-scoped transformation to '{target}' "
                f'(admin_ids {listed}): the chunk has no admin unit.'
            )
        return False
    chunk = str(process_admin_id)
    if any(chunk == s or chunk.startswith(s + '-') for s in listed):
        return True
    if any(s.startswith(chunk + '-') for s in listed) and not silent:
        warnings.warn(
            f"Skipping admin-scoped transformation to '{target}' "
            f'(admin_ids {listed}): chunk {chunk} is coarser than the '
            'scope, so its rows cannot be told apart. Process the recipe '
            'at the scope level or finer.'
        )
    return False


def apply_transformations(
    df: pd.DataFrame | gpd.GeoDataFrame,
    recipe: dict[str, Any],
    silent: bool = False,
    admin_id: Any = None,
    process_admin_id: Any = None,
) -> pd.DataFrame | gpd.GeoDataFrame:
    """
    Apply transformations from recipe to dataframe.

    Parameters
    ----------
    df : DataFrame or GeoDataFrame
        Input data to transform
    recipe : dict
        Recipe dictionary containing 'transformations' and optionally
        'transformation_patterns' keys
    silent : bool, default False
        If True, suppress warnings
    admin_id : str or AdminId, optional
        Admin unit this partition covers. Substituted into a
        `remap_file` step's `crosswalk_id` wherever it contains
        `{admin1_id}` / `{admin2_id}` / `{admin3_id}`, which lets one
        national recipe read a per-state crosswalk sidecar. Without it
        such a placeholder is left alone and the lookup fails loudly
        rather than silently reading the wrong state's table.
    process_admin_id : str or AdminId, optional
        Admin unit of the chunk being transformed (for a statewide file
        split per county by `process_by`, the county). An entry that
        declares `admin_ids` runs only where this unit is one of the
        listed ids or a descendant of one; see `_in_admin_scope`.
        Defaults to *admin_id* when not given.

    Returns
    -------
    DataFrame or GeoDataFrame
        Transformed dataframe with new columns added
    """
    if process_admin_id is None:
        process_admin_id = admin_id
    df = df.copy()

    # Check for duplicate columns
    if df.columns.duplicated().any():
        if not silent:
            warnings.warn(
                'Duplicate column names in dataframe will be deleted: '
                + ', '.join(df.columns[df.columns.duplicated()].unique())
            )
        df = df.loc[:, ~df.columns.duplicated()]

    # Apply individual transformations
    if 'transformations' in recipe:
        for transform_config in recipe['transformations']:
            df = apply_transformation(
                df,
                transform_config,
                silent,
                admin_id=admin_id,
                process_admin_id=process_admin_id,
            )

    # Apply pattern-based transformations
    if 'transformation_patterns' in recipe:
        for pattern_config in recipe['transformation_patterns']:
            df = apply_transformation_pattern(
                df,
                pattern_config,
                silent,
                admin_id=admin_id,
                process_admin_id=process_admin_id,
            )

    return df


def apply_legacy_columns(
    df: pd.DataFrame | gpd.GeoDataFrame,
    recipe: dict[str, Any],
) -> pd.DataFrame | gpd.GeoDataFrame:
    """Rename legacy columns declared by a recipe, merging when both exist."""
    renames = recipe.get('legacy_columns') or {}
    if not renames:
        return df

    df = df.copy()
    for old, new in renames.items():
        if old not in df.columns:
            continue
        if new in df.columns:
            df[new] = df[new].where(df[new].notna(), df[old])
            df = df.drop(columns=old)
        else:
            df = df.rename(columns={old: new})
    return df


def apply_transformation(
    df: pd.DataFrame | gpd.GeoDataFrame,
    config: dict[str, Any],
    silent: bool = False,
    admin_id: Any = None,
    process_admin_id: Any = None,
) -> pd.DataFrame | gpd.GeoDataFrame:
    """Apply a single transformation based on configuration.

    Parameters
    ----------
    df : DataFrame or GeoDataFrame
        Input data to transform.
    config : dict
        One transformation entry. An optional `admin_ids` list limits
        it to chunks inside those admin units (see `_in_admin_scope`).
    silent : bool
        Suppress warnings.
    admin_id : str or AdminId, optional
        The partition's admin unit, used to resolve an `{adminN_id}`
        placeholder in a `remap_file` step's `crosswalk_id`.
    process_admin_id : str or AdminId, optional
        Admin unit of the chunk, checked against `admin_ids`. Defaults
        to *admin_id*.
    """
    if process_admin_id is None:
        process_admin_id = admin_id
    if not _in_admin_scope(config, process_admin_id, silent):
        return df
    transform_type = config['type']
    output_col = config['output']

    # A recipe is written for the full source schema; a particular file (or a
    # focused test frame) may legitimately lack some of those columns. Skip a
    # transformation whose declared input column(s) are entirely absent rather
    # than failing the whole run - mirroring apply_legacy_columns and the
    # aggregate handler, which already tolerate missing inputs.
    input_cols = config.get('inputs')
    if input_cols is None and 'input' in config:
        input_cols = [config['input']]

    # Overwriting the output column is only worth flagging when it wasn't one
    # of the transformation's own inputs. Reusing the input name as the output
    # (successive `strip`/`concat` steps refining the same column, or a
    # transformation_patterns cast like parse_currency("{column}") that casts
    # a raw column in place) is the standard idiom for cleaning a column and
    # always self-overwrites; that's not the accidental collision this warning
    # is meant to catch.
    if (
        output_col in df.columns
        and not silent
        and not (input_cols and output_col in input_cols)
    ):
        warnings.warn(f"Column '{output_col}' already exists and will be overwritten")

    if input_cols and all(col not in df.columns for col in input_cols):
        if not silent:
            warnings.warn(
                f"Skipping transformation to '{output_col}': none of its input "
                f'columns {list(input_cols)} are present.'
            )
        return df

    try:
        if transform_type == 'unary':
            df[output_col] = _apply_unary(df, config)

        elif transform_type == 'binary':
            df[output_col] = _apply_binary(df, config)

        elif transform_type == 'aggregate':
            df[output_col] = _apply_aggregate(df, config)

        elif transform_type == 'conditional':
            df[output_col] = _apply_conditional(df, config)

        elif transform_type == 'datetime':
            df[output_col] = _apply_datetime(df, config, silent)

        elif transform_type == 'string':
            df[output_col] = _apply_string(df, config, silent)

        elif transform_type == 'expression':
            df[output_col] = _apply_expression(df, config)

        elif transform_type == 'remap':
            df[output_col] = _apply_remap(
                df[config['input']], config['mapping'], config.get('default')
            )

        elif transform_type == 'remap_pattern':
            df[output_col] = _apply_remap_pattern(
                df[config['input']], config['patterns'], config.get('default')
            )

        elif transform_type == 'remap_file':
            if 'crosswalk_id' in config:
                # A recipe-relative crosswalk asset (e.g. a '*-remap.csv'
                # beside the recipe), resolved by recipe id like the
                # harmonizer's remap_id.
                df[output_col] = _map_through_crosswalk(
                    df[config['input']],
                    get_crosswalk(
                        {
                            'recipe_id': _resolve_crosswalk_id(
                                config['crosswalk_id'], admin_id
                            )
                        }
                    ),
                )
            else:
                df[output_col] = _apply_remap_file(
                    df[config['input']],
                    config['crosswalk_file'],
                    config.get('key_col', 0),
                    config.get('value_col', 1),
                )

        elif transform_type == 'remap_conditional':
            df[output_col] = _apply_remap_conditional(
                df[config['input']], config['conditions'], config.get('default')
            )

        elif transform_type == 'group':
            df[output_col] = _apply_group(df, config)

        elif transform_type == 'copy_where':
            df[output_col] = _copy_where(df, config, silent)

        elif transform_type == 'scale_by_ratio':
            df[output_col] = _scale_by_ratio(df, config)

        else:
            raise ValueError(f'Unknown transformation type: {transform_type}')

    except Exception as e:
        raise RuntimeError(f"Error applying transformation '{config}': {e}") from e

    return df


def _apply_unary(
    df: pd.DataFrame | gpd.GeoDataFrame, config: dict[str, Any]
) -> pd.Series:
    """Apply unary operation to single column."""
    operation = config['operation']
    input_col = config['input']

    if operation not in UNARY_OPS:
        raise ValueError(f'Unknown unary operation: {operation}')

    input_series = df[input_col]

    # Handle special cases with arguments
    if 'args' in config:
        return UNARY_OPS[operation](input_series, **config['args'])
    else:
        return UNARY_OPS[operation](input_series)


def _apply_binary(
    df: pd.DataFrame | gpd.GeoDataFrame, config: dict[str, Any]
) -> pd.Series:
    """Apply binary operation to two columns."""
    operation = config['operation']
    inputs = config['inputs']

    if len(inputs) != 2:
        raise ValueError(
            f'Binary operation requires exactly 2 inputs, got {len(inputs)}'
        )

    if operation not in BINARY_OPS:
        raise ValueError(f'Unknown binary operation: {operation}')

    return BINARY_OPS[operation](df[inputs[0]], df[inputs[1]])


def _apply_aggregate(
    df: pd.DataFrame | gpd.GeoDataFrame, config: dict[str, Any]
) -> pd.Series:
    """Apply aggregate operation across multiple columns."""
    operation = config['operation']
    inputs = config['inputs']

    if operation not in AGGREGATE_OPS:
        raise ValueError(f'Unknown aggregate operation: {operation}')

    # Filter to only existing columns
    existing_inputs = [col for col in inputs if col in df.columns]
    if not existing_inputs:
        raise ValueError(f'None of the input columns exist: {inputs}')

    cols = [df[col] for col in existing_inputs]

    # Extract additional arguments
    args = config.get('args', {})
    fill_na = config.get('fill_na', args.get('fill_na'))

    if fill_na is not None:
        if operation in ['any_gt', 'any_lt', 'all_gt']:
            return AGGREGATE_OPS[operation](
                cols, threshold=args.get('threshold', 0), fill_na=fill_na
            )
        else:
            return AGGREGATE_OPS[operation](cols, fill_na=fill_na)
    else:
        if operation in ['any_gt', 'any_lt', 'all_gt']:
            return AGGREGATE_OPS[operation](
                cols, threshold=args.get('threshold', 0), fill_na=args.get('fill_na', 0)
            )
        else:
            return AGGREGATE_OPS[operation](cols)


def _apply_conditional(
    df: pd.DataFrame | gpd.GeoDataFrame, config: dict[str, Any]
) -> pd.Series:
    """Apply conditional operation to create binary indicator."""
    operation = config['operation']
    input_col = config['input']
    threshold = config['args']['threshold']

    if operation not in CONDITIONAL_OPS:
        raise ValueError(f'Unknown conditional operation: {operation}')

    return CONDITIONAL_OPS[operation](df[input_col], threshold)


def _apply_datetime(
    df: pd.DataFrame | gpd.GeoDataFrame,
    config: dict[str, Any],
    silent: bool = False,
) -> pd.Series:
    """Apply datetime extraction operation.

    Parameters
    ----------
    df : pd.DataFrame or gpd.GeoDataFrame
        Frame holding the input column.
    config : dict
        Transformation configuration ('operation', 'input').
    silent : bool
        Suppress the conversion warning.
    """
    operation = config['operation']
    input_col = config['input']

    if operation not in DATETIME_OPS:
        raise ValueError(f'Unknown datetime operation: {operation}')

    # Ensure column is datetime type. Unparsable values become NaT, as in
    # the unary to_datetime op: one leaked header label in a source file
    # would otherwise abort the whole partition.
    if not pd.api.types.is_datetime64_any_dtype(df[input_col]):
        if not silent:
            warnings.warn(
                f"Column '{input_col}' is not datetime type, attempting conversion"
            )
        input_series = pd.to_datetime(df[input_col], errors='coerce')
    else:
        input_series = df[input_col]

    return DATETIME_OPS[operation](input_series)


def _apply_string(
    df: pd.DataFrame | gpd.GeoDataFrame,
    config: dict[str, Any],
    silent: bool = False,
) -> pd.Series:
    """Apply string operation to column(s).

    Parameters
    ----------
    df : pd.DataFrame or gpd.GeoDataFrame
        Frame holding the input column(s).
    config : dict
        Transformation configuration ('operation', 'input'/'inputs', 'args').
    silent : bool
        Suppress the conversion warning.
    """
    operation = config['operation']

    if operation not in STRING_OPS:
        raise ValueError(f'Unknown string operation: {operation}')

    # Handle multi-column operations like concat
    if operation in ('concat', 'coalesce'):
        inputs = config['inputs']
        # Check if all input columns exist
        missing_cols = [col for col in inputs if col not in df.columns]
        if missing_cols:
            raise ValueError(f'Missing columns for {operation}: {missing_cols}')

        cols = [df[col] for col in inputs]
        args = config.get('args', {})
        if operation == 'coalesce':
            return STRING_OPS[operation](cols, empty_values=args.get('empty_values'))
        return STRING_OPS[operation](cols, sep=args.get('sep', ''))

    # Single column operations
    input_col = config['input']

    if input_col not in df.columns:
        raise ValueError(f"Input column '{input_col}' not found in dataframe")

    input_series = df[input_col]

    # Ensure column is string type
    if not pd.api.types.is_string_dtype(input_series):
        if not silent:
            warnings.warn(
                f"Column '{input_col}' is not string type, attempting conversion"
            )
        input_series = _to_string_series(input_series)

    # Get additional arguments if any
    args = config.get('args', {})

    # Apply operation based on required arguments
    if operation == 'substring':
        start = args.get('start', 0)
        end = args.get('end', None)
        return STRING_OPS[operation](input_series, start, end)
    elif operation == 'replace':
        old = args['old']
        new = args['new']
        return STRING_OPS[operation](input_series, old, new)
    elif operation == 'add_prefix':
        prefix = args['prefix']
        return STRING_OPS[operation](input_series, prefix)
    elif operation == 'add_suffix':
        suffix = args['suffix']
        return STRING_OPS[operation](input_series, suffix)
    elif operation == 'split_take':
        sep = args['sep']
        index = args.get('index', 0)
        return STRING_OPS[operation](input_series, sep, index)
    elif operation == 'zfill':
        width = args['width']
        return STRING_OPS[operation](input_series, width)
    elif operation == 'lstrip':
        return STRING_OPS[operation](input_series, args.get('chars'))
    elif operation == 'extract_named':
        pattern = args['pattern']
        result = STRING_OPS[operation](input_series, pattern)
        # Named groups become new columns; merge them into df is the caller's
        # responsibility - but single-group patterns still return a Series.
        if result.shape[1] == 1:
            return result.iloc[:, 0]
        raise NotImplementedError(
            '`openplaces.io.transform.str.extract_named` returned multiple groups:\n\n'
            + str(result)
        )
    else:
        # Operations with no arguments (upper, lower, strip)
        return STRING_OPS[operation](input_series)


def _apply_expression(
    df: pd.DataFrame | gpd.GeoDataFrame, config: dict[str, Any]
) -> pd.Series:
    """Apply complex expression using eval or formatting."""
    expression = config['expression']
    inputs = config.get('inputs', [])

    # Check if all input columns exist
    missing_cols = [col for col in inputs if col not in df.columns]
    if missing_cols:
        raise ValueError(f'Missing columns for expression: {missing_cols}')

    # Try to use eval if expression doesn't contain formatting placeholders
    if '{' not in expression:
        try:
            return df.eval(expression)
        except Exception as e:
            raise RuntimeError(f"Error evaluating expression '{expression}': {e}")

    # Otherwise, format the expression with column names and eval
    try:
        # Replace {column} placeholders with actual column references
        formatted_expr = expression
        for col in inputs:
            formatted_expr = formatted_expr.replace(f'{{{col}}}', f'`{col}`')
        return df.eval(formatted_expr)
    except Exception as e:
        raise RuntimeError(f"Error evaluating formatted expression '{expression}': {e}")


def apply_transformation_pattern(
    df: pd.DataFrame | gpd.GeoDataFrame,
    config: dict[str, Any],
    silent: bool = False,
    admin_id: Any = None,
    process_admin_id: Any = None,
) -> pd.DataFrame | gpd.GeoDataFrame:
    """Apply pattern-based transformation to multiple columns.

    *admin_id* and *process_admin_id* are forwarded to each per-column
    transformation, and an `admin_ids` list on the pattern entry scopes
    the whole pattern; see :func:`apply_transformation`.
    """
    if process_admin_id is None:
        process_admin_id = admin_id
    if not _in_admin_scope(config, process_admin_id, silent):
        return df
    pattern = config['pattern']
    transform_type = config['type']
    apply_to_columns = config.get('apply_to_columns', [])

    # Filter to only existing columns
    existing_cols = [col for col in apply_to_columns if col in df.columns]

    if not existing_cols and not silent:
        warnings.warn(f"None of the columns for pattern '{pattern}' exist in dataframe")

    # Apply transformation to each column
    for col in existing_cols:
        # Generate output column name from pattern
        output_col = pattern.replace('{column}', col).replace('{input}', col)

        # Create individual transformation config
        individual_config = {
            'output': output_col,
            'type': transform_type,
        }

        # Copy relevant fields from pattern config
        if transform_type == 'unary':
            individual_config['input'] = col
            individual_config['operation'] = config['operation']
            if 'args' in config:
                individual_config['args'] = config['args']

        else:
            raise ValueError(
                "Pattern-based transformation only supports 'unary' type, "
                f"got '{transform_type}'"
            )

        df = apply_transformation(
            df,
            individual_config,
            silent,
            admin_id=admin_id,
            process_admin_id=process_admin_id,
        )

    return df


def _read_crosswalk_table(read, key_position: int = 0) -> pd.DataFrame:
    """Read a crosswalk table, keeping a zero-padded key column as text.

    pandas parses a key such as '037' as the integer 37, which then
    matches nothing in the string column the crosswalk maps, and the
    resulting all-NaN mapping raises nothing. The table is re-read as
    text only when that changes the key column, so a crosswalk with
    plain numeric keys and numeric values keeps the dtypes it has.

    Parameters
    ----------
    read : callable
        Called with one argument, a pandas `dtype` (None, or a
        per-column mapping), and returning the crosswalk DataFrame.
    key_position : int
        Positional index of the key column.
    """
    table = read(None)
    if table.empty:
        return table
    key_col = table.columns[key_position]
    if pd.api.types.is_string_dtype(table[key_col]):
        return table
    text = read({key_col: str})
    keys = text[key_col].astype('string')
    padded = (
        keys.str.len().gt(1)
        & keys.str.startswith('0')
        & ~keys.str.contains('.', regex=False)
    )
    return text if padded.any() else table


def _map_through_crosswalk(series: pd.Series, crosswalk: pd.Series) -> pd.Series:
    """Map a column through a crosswalk whose keys may be typed unlike it.

    `_read_crosswalk_table` keeps a key column as text when one of its
    keys is zero-padded, because that is a sure sign of an identifier.
    A key such as Canada's province code `24` carries no such sign, so
    pandas reads it as the integer 24, which matches nothing in a column
    read as text under `csv_dtype: str`, and the all-null result raises
    nothing at all: Canada's 293 census divisions each came out with no
    parent, and only `assign_admin_ids` refusing a parentless unit made
    it visible.

    Aligning here rather than at read time settles it for every
    crosswalk, because only here are both dtypes known: a crosswalk is
    an identifier table whatever its keys look like, and what it has to
    match is the column in hand.

    Parameters
    ----------
    series : pd.Series
        Column to map.
    crosswalk : pd.Series
        Keys (index) to values.
    """
    if len(crosswalk) and not series.empty:
        keys_are_text = pd.api.types.is_string_dtype(crosswalk.index)
        values_are_text = pd.api.types.is_string_dtype(
            series
        ) or pd.api.types.is_object_dtype(series)
        if values_are_text and not keys_are_text:
            crosswalk = crosswalk.copy()
            crosswalk.index = _to_string_series(pd.Series(crosswalk.index)).to_numpy()

    mapped = series.map(crosswalk)

    # A crosswalk that matches nothing at all is a defect in the recipe
    # or in the key types, never an intended outcome, and it used to
    # pass silently down the pipeline.
    if len(crosswalk) and series.notna().any() and not mapped.notna().any():
        warnings.warn(
            f'A crosswalk of {len(crosswalk)} entries matched none of the '
            f'{int(series.notna().sum())} values it was applied to. Compare '
            f'a key ({crosswalk.index[0]!r}) with a value '
            f'({series.dropna().iloc[0]!r}): the two usually differ in type '
            'or in zero padding.',
            stacklevel=2,
        )
    return mapped


def _apply_remap(
    series: pd.Series, mapping: dict[str, Any], default: Any = None
) -> pd.Series:
    """Apply simple dictionary mapping to series."""
    result = series.map(mapping)
    if default is not None:
        result = result.fillna(default)
    return result


def _apply_remap_pattern(
    series: pd.Series, patterns: list[dict], default: Any = None
) -> pd.Series:
    """Apply regex pattern-based mapping.

    The result is object-dtype from the start: with no *default* the seed
    is all-NaN, which pandas would otherwise type float64 and then refuse
    to hold the (typically string) pattern values.
    """
    result = pd.Series(default, index=series.index, dtype=object)
    for pattern_dict in patterns:
        pattern = pattern_dict['pattern']
        value = pattern_dict['value']
        mask = series.str.match(pattern, na=False)
        result.loc[mask] = value
    return result


def _apply_remap_file(
    series: pd.Series, crosswalk_file: str, key_col: int = 0, value_col: int = 1
) -> pd.Series:
    """Load and apply external crosswalk file."""
    if not os.path.exists(crosswalk_file):
        raise FileNotFoundError(f'Crosswalk file not found: {crosswalk_file}')

    crosswalk = _read_crosswalk_table(
        lambda dtype: pd.read_csv(crosswalk_file, dtype=dtype), key_col
    )
    # Same key-type alignment as the `crosswalk_id` path: a sidecar with
    # plain numeric keys reads as integers and would match nothing in a
    # text column.
    mapping = pd.Series(
        crosswalk.iloc[:, value_col].to_numpy(),
        index=crosswalk.iloc[:, key_col],
    )
    return _map_through_crosswalk(series, mapping)


def _weighted_mode(values: pd.Series, weights: pd.Series, by: pd.Series) -> pd.Series:
    """Per group of *by*, the value carrying the largest summed weight.

    A missing or non-numeric weight counts as 0. A group whose weights
    sum to 0 counts each row once, so it gets its most frequent value.
    Ties go to the value that appears first in the table. Every row of a
    group gets the group's value, a row with no value of its own
    included; a row with no key gets none.
    """
    w = pd.to_numeric(weights, errors='coerce').fillna(0).clip(lower=0)
    frame = pd.DataFrame(
        {'by': by.to_numpy(), 'value': values.to_numpy(), 'w': w.to_numpy()}
    )
    frame['order'] = np.arange(len(frame))
    stated = frame.dropna(subset=['by', 'value'])
    unweighted = stated.groupby('by')['w'].transform('sum').eq(0)
    stated = stated.assign(w=stated['w'].mask(unweighted, 1.0))
    totals = stated.groupby(['by', 'value'], sort=False).agg(
        w=('w', 'sum'), order=('order', 'min')
    )
    totals = totals.reset_index().sort_values(
        ['by', 'w', 'order'], ascending=[True, False, True]
    )
    winner = totals.drop_duplicates('by').set_index('by')['value']
    result = frame['by'].map(winner)
    result.index = values.index
    return result


def _apply_group(
    df: pd.DataFrame | gpd.GeoDataFrame, config: dict[str, Any]
) -> pd.Series:
    """Apply an operation across the rows that share a key.

    The other transformation types work row by row. This one reads the
    rows of a group together, for a detail table with several rows per
    entity (one row per building of an account) where a single value
    has to be chosen before the table is reduced to one row per key.
    Groups are formed within the partition being transformed, so the
    key's rows must not span partitions.

    Operations
    ----------
    weighted_mode
        ``inputs: [value, weight]`` and ``args: {by: <key column>}``:
        every row of a group gets the value with the largest summed
        weight (see `_weighted_mode`). An account's building type
        weighted by building value is the case it was added for.
    count_distinct
        ``inputs: [record key]`` and ``args: {by: <group column>}``:
        every row of a group gets the number of distinct records the
        group holds; a row with no group gets none. Distinct, not rows,
        because a source may draw one record as several rows (a land
        record as several polygons). An optional ``args: {no_group:
        [...]}`` lists values of the group column that the source uses
        for records belonging to no group (a catch-all); their rows get
        none, matched on the whole value. Added for the number of
        acquisitions in each acquisition project, a count that a source
        whose project names are not carried can still give.
    """
    operation = config['operation']
    by = config['args']['by']
    if operation == 'weighted_mode':
        value_col, weight_col = config['inputs']
        return _weighted_mode(df[value_col], df[weight_col], df[by])
    if operation == 'count_distinct':
        (record_col,) = config['inputs']
        counts = df.groupby(by, dropna=True)[record_col].transform('nunique')
        # transform leaves rows with no group key empty already; Float64
        # keeps them missing rather than 0.
        counts = counts.astype('Float64')
        no_group = config['args'].get('no_group') or []
        return counts.mask(df[by].isin(no_group))
    raise ValueError(f'Unknown group operation: {operation}')


_WHERE_TESTS = (
    'equals',
    'not_equals',
    'at_least',
    'in',
    'startswith',
    'not_startswith',
    'missing',
)


def _match_where(
    df: pd.DataFrame, where: dict[str, Any] | list, silent: bool
) -> pd.Series:
    """Return the rows on which a `copy_where` condition holds.

    A row whose condition column is missing never qualifies, under a
    negated test too: a row that states nothing about its condition is
    not known to meet it. The one exception is the `missing` test,
    which asks for exactly that. A condition column absent from the
    frame qualifies no row, under `missing` too: a source that does
    not carry the field says nothing about it.

    Parameters
    ----------
    df : pd.DataFrame
        Frame holding the condition column.
    where : dict or list of dict
        `column` and exactly one test: `equals` or `not_equals` (a
        value; a numeric value compares numerically, so 0 matches a
        column read as the text '0'), `at_least` (a number, compared
        numerically), `in` (a list of strings, each matched against
        the whole cell rendered as text and stripped), `startswith` or
        `not_startswith` (a string or a list of strings, compared with
        the column rendered as text and stripped), or `missing: true`
        (the cell is missing or blank). A list holds several such
        conditions, all of which must hold.
    silent : bool
        Suppress the warning for an absent condition column.
    """
    if isinstance(where, list):
        hit = pd.Series(True, index=df.index)
        for condition in where:
            hit &= _match_where(df, condition, silent)
        return hit
    column = where['column']
    tests = [key for key in _WHERE_TESTS if key in where]
    if len(tests) != 1:
        raise ValueError(
            f'copy_where needs exactly one of {list(_WHERE_TESTS)} beside '
            f"'column'; got {sorted(where)}"
        )
    (test,) = tests
    if column not in df.columns:
        if not silent:
            warnings.warn(
                f"copy_where: condition column '{column}' is absent, so no "
                'row qualifies.'
            )
        return pd.Series(False, index=df.index)
    values = df[column]
    if isinstance(values.dtype, pd.CategoricalDtype):
        values = values.astype(object)
    if test in ('equals', 'not_equals'):
        target = where[test]
        if isinstance(target, int | float) and not isinstance(target, bool):
            values = pd.to_numeric(values, errors='coerce')
        stated = values.notna()
        equal = (values == target).fillna(False).astype(bool)
        hit = equal if test == 'equals' else ~equal
        return hit & stated
    if test == 'at_least':
        numbers = pd.to_numeric(values, errors='coerce')
        return (numbers >= where[test]).fillna(False).astype(bool)
    if test == 'missing':
        if where[test] is not True:
            raise ValueError("copy_where: write the missing test as 'missing: true'")
        blank = _to_string_series(values).str.strip().eq('')
        return (values.isna() | blank.fillna(False)).astype(bool)
    prefixes = where[test]
    if isinstance(prefixes, str):
        prefixes = [prefixes]
    text = _to_string_series(values).str.strip()
    stated = text.notna() & text.ne('')
    if test == 'in':
        listed = text.isin([str(p) for p in prefixes]).fillna(False)
        return listed.astype(bool) & stated
    starts = text.str.startswith(tuple(str(p) for p in prefixes)).fillna(False)
    starts = starts.astype(bool)
    hit = starts if test == 'startswith' else ~starts
    return hit & stated


def _copy_where(
    df: pd.DataFrame | gpd.GeoDataFrame,
    config: dict[str, Any],
    silent: bool = False,
) -> pd.Series:
    """Copy a column on the rows where a condition on another holds.

    For a source column whose meaning depends on the row: a land value
    that is the market value on most rows and a use value on rows in a
    use program. The copy states the value under a name that holds one
    meaning, on the rows where the source says it has that meaning,
    and leaves every other row missing. A copy, not an estimate:
    nothing is computed.

    `input` is the column copied, `where` the condition (see
    `_match_where`).

    Parameters
    ----------
    df : pd.DataFrame or gpd.GeoDataFrame
        Frame holding both columns.
    config : dict
        Transformation configuration ('input', 'where').
    silent : bool
        Suppress the warning for an absent condition column.
    """
    values = df[config['input']]
    return values.where(_match_where(df, config['where'], silent))


def _scale_by_ratio(
    df: pd.DataFrame | gpd.GeoDataFrame, config: dict[str, Any]
) -> pd.Series:
    """Multiply a column by the ratio of two others, row by row.

    Writes `input * numerator / denominator` where the numerator is
    stated and the denominator is above zero, and leaves the row
    missing otherwise. For a part stated on one basis whose total is
    stated on two: each part takes the row's own ratio of the two
    totals, read from that row only, so no value from another row or
    source enters it. All three columns are read as numbers; text that
    is no number counts as missing.

    Parameters
    ----------
    df : pd.DataFrame or gpd.GeoDataFrame
        Frame holding the three columns.
    config : dict
        Transformation configuration ('input', 'numerator',
        'denominator', each a column name).
    """
    x = pd.to_numeric(df[config['input']], errors='coerce')
    numerator = pd.to_numeric(df[config['numerator']], errors='coerce')
    denominator = pd.to_numeric(df[config['denominator']], errors='coerce')
    usable = numerator.notna() & (denominator > 0).fillna(False).astype(bool)
    # Dividing only where usable avoids a division by zero warning and
    # an infinite value on rows that are discarded anyway.
    ratio = numerator.where(usable) / denominator.where(usable)
    return (x * ratio).where(usable)


def _apply_remap_conditional(
    series: pd.Series, conditions: list[dict], default: Any = None
) -> pd.Series:
    """Apply conditional logic for remapping.

    The result is object-dtype from the start: with no *default* the seed
    is all-NaN, which pandas would otherwise type float64 and then refuse
    to hold the (typically string) condition outputs.
    """
    result = pd.Series(default, index=series.index, dtype=object)

    for cond in conditions:
        condition_type = cond['condition']
        output_value = cond['output']

        if condition_type == 'in':
            mask = series.isin(cond['values'])
        elif condition_type == 'startswith':
            mask = series.str.startswith(cond['value'], na=False)
        elif condition_type == 'endswith':
            mask = series.str.endswith(cond['value'], na=False)
        elif condition_type == 'contains':
            mask = series.str.contains(cond['value'], na=False, regex=False)
        elif condition_type == 'regex':
            mask = series.str.contains(cond['pattern'], na=False, regex=True)
        else:
            raise ValueError(f'Unknown condition type: {condition_type}')

        result.loc[mask] = output_value

    return result


def get_crosswalk(crosswalk_dict, flip=False):
    """Get a crosswalk (Series of default keys -> source keys)

    Parameters
    ----------
    crosswalk_dict : dict
        Dictionary with crosswalk arguments
    flip : bool
        Flips keys (index) and value column (usually for joining)
    """
    if not isinstance(crosswalk_dict, dict):
        raise ValueError('crosswalk_dict must be dict.')

    if 'recipe_id' in crosswalk_dict:
        if 'dtype' in crosswalk_dict:
            crosswalk_table = get_recipe_by_id(
                crosswalk_dict['recipe_id'], dtype=crosswalk_dict['dtype']
            )
        else:
            crosswalk_table = _read_crosswalk_table(
                lambda dtype: get_recipe_by_id(crosswalk_dict['recipe_id'], dtype=dtype)
            )
        # Create a pd.Series from the first two columns:
        crosswalk_series = crosswalk_table.set_index(crosswalk_table.columns[0])[
            crosswalk_table.columns[1]
        ]
    elif 'admin_level' in crosswalk_dict:
        admin_id_crosswalk = get_admin(
            crosswalk_dict['admin_id'],
            crosswalk_dict['admin_level'],
            columns=[crosswalk_dict['admin_id_column']],
            recipe=crosswalk_dict.get('admin_recipe_id'),
        )

        column = crosswalk_dict['admin_id_column']
        if column not in admin_id_crosswalk:
            # The named admin layer covers no unit of this scope, so it
            # can map nothing here. New England is the live case: its
            # level 3 is towns, `US_admin-census-2025_admin3` therefore
            # excludes those states, and a national consumer that
            # crosswalks per state (census tracts and block groups both
            # do) reaches Connecticut and finds no county layer to join
            # against. Census tracts nest in counties, so there is no
            # correct level-3 answer for them there -- an empty mapping
            # leaves those rows unattributed instead of aborting every
            # other state's work.
            warnings.warn(
                f"No '{column}' at admin level "
                f'{crosswalk_dict["admin_level"]} for '
                f'{crosswalk_dict["admin_id"]!r} in '
                f'{crosswalk_dict.get("admin_recipe_id")!r}; '
                'rows in this scope stay unattributed.',
                stacklevel=2,
            )
            crosswalk_series = pd.Series(dtype=object, name=column)
        else:
            crosswalk_series = admin_id_crosswalk[column]
    else:
        raise ValueError(f'Crosswalk dictionary not interpretable:\n\n{crosswalk_dict}')

    if flip:
        # A blank key maps nothing, exactly as a null one does, and
        # several blanks are not a collision worth reporting. The admin
        # layer is read through `get_admin`, which outer-joins onto the
        # spine, so every unit the named recipe does not cover arrives
        # with an empty key: while the world moves off its old source
        # one country at a time, that is most of them, and Botswana's
        # six not-yet-replaced districts aborted its level-3 ingest.
        usable = crosswalk_series.notnull() & (
            crosswalk_series.astype(str).str.strip() != ''
        )
        crosswalk_series = (
            crosswalk_series[usable].reset_index().set_index(crosswalk_series.name)
        )

    mask_index_duplicates = crosswalk_series.index.duplicated(keep=False)
    if mask_index_duplicates.any():
        raise ValueError(
            'Crosswalk returned duplicated indices:\n\n'
            + str(crosswalk_series[mask_index_duplicates])
        )

    return crosswalk_series


def remap(df, recipe_id):
    """Remap values in dataframe column using recipe table

    Parameters
    ----------
    df : DataFrame or GeoDataFrame
        Data
    recipe_id : str
        ID of recipe table that contains the remapping
    """
    crosswalk = get_crosswalk({'recipe_id': recipe_id})
    shared_columns = set([crosswalk.name]) & set(df)
    if shared_columns:
        print(
            ('Column ' if len(shared_columns) == 1 else 'Columns ')
            + ', '.join([f'`{c}`' for c in shared_columns])
            + f' overwritten by `{recipe_id}`.',
        )
    return df.drop(columns=shared_columns).join(crosswalk, on=crosswalk.index.names)


def rename_index(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Rename `df`'s index to `name`, leaving values untouched.

    Usable as a recipe's `create_index.function`
    (`openplaces.io.transform.rename_index`) to opt a parcel entity out of
    `TableIngester`'s automatic geometry-hash `geo_id` indexing while
    keeping whatever index the source data already carries -- e.g. to
    preserve a shared join key across several tables meant to be merged
    later (see `io.aggregate.join_partitions_by_index`).

    Parameters
    ----------
    df : pd.DataFrame
    name : str
        New name for `df.index`.
    """
    return df.rename_axis(name)


def index_by(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Index `df` by `name`, whether it's currently the index or a plain column.

    Usable as a recipe's `create_index.function`
    (`openplaces.io.transform.index_by`) for a shared join key that a
    multi-table source doesn't expose consistently -- e.g. one table
    already indexed by it (nothing to do) and another carrying it as an
    ordinary column (promoted via `set_index`) -- so a single
    `create_index` config works across all of a recipe's
    `download_by: {partition: table}` tables regardless of which shape a
    given one arrives in.

    Parameters
    ----------
    df : pd.DataFrame
    name : str
        Column or existing index name to make `df`'s index.

    Raises
    ------
    ValueError
        If `name` is neither `df`'s current index name nor one of its
        columns.
    """
    if df.index.name == name:
        return df
    if name in df.columns:
        return df.set_index(name)
    raise ValueError(f'{name!r} is neither the current index nor a column of df.')


def index_by_key_column(df: pd.DataFrame, column: str, name: str) -> pd.DataFrame:
    """Index `df` by its key `column` if it has one, then name the index `name`.

    Usable as a recipe's `create_index.function`
    (`openplaces.io.transform.index_by_key_column`) for a multi-table
    source whose shared key arrives sometimes as the index and sometimes
    as an ordinary column beside a row-number index. The placeslab fmv
    tables do both: some deliveries store `geometry_sha3_224` as the
    pandas index, later ones as a column with a RangeIndex. Renaming the
    index alone (`rename_index`) would name a row number in the second
    case, and `io.aggregate.join_partitions_by_index` would then pair
    rows by position rather than by parcel.

    Parameters
    ----------
    df : pd.DataFrame
    column : str
        Key column to promote to the index (and drop as a column) when
        present. When absent, the existing index is kept as the key.
    name : str
        Name given to the resulting index.

    Raises
    ------
    ValueError
        If `column` is absent and `df` carries an unnamed RangeIndex,
        which holds row numbers rather than a key.
    """
    if column in df.columns:
        df = df.set_index(column)
    elif isinstance(df.index, pd.RangeIndex) and df.index.name is None:
        raise ValueError(
            f'{column!r} is not a column and the index is an unnamed '
            'RangeIndex; there is no key to index by.'
        )
    return df.rename_axis(name)


def make_index_unique(
    df: pd.DataFrame,
    sort_by: str | None = None,
    ascending: bool = False,
    separator: str = '-',
    *,
    sort_duplicates_by_area: bool = False,
    area_crs: str = 'EPSG:6933',
) -> pd.DataFrame:
    """Return a copy of a DataFrame / GeoDataFrame with a unique string index.

    Duplicate index values are resolved so that the first occurrence keeps the
    original index value and later duplicates receive suffixes ``-1``, ``-2``,
    …  Sorting controls which occurrence counts as "first".

    Unlike `add_unique_suffix`, which operates on a Series and suffixes every
    duplicate (including the first), this function preserves the unsuffixed
    value for the winning row.

    Parameters
    ----------
    df : pd.DataFrame or gpd.GeoDataFrame
        Input frame whose index will be made unique.
    sort_by : str, optional
        Column to sort the entire frame by before resolving duplicates.
    ascending : bool
        Sort direction. Default ``False`` so larger values sort first.
    separator : str
        String inserted between the original index value and the counter.
    sort_duplicates_by_area : bool
        If True, and ``df`` is a GeoDataFrame, compute equal-area geometry
        area for rows with duplicated index values and sort within each group
        so the largest polygon keeps the unsuffixed index.
    area_crs : str
        Equal-area CRS used for area calculation. Default: ``EPSG:6933``.
    """
    out = df.copy()

    if not all(isinstance(x, str) for x in out.index):
        raise TypeError('All index values must be strings.')

    if sort_by is not None:
        if sort_by not in out.columns:
            raise KeyError(f'Column not found: {sort_by!r}')
        out = out.sort_values(sort_by, ascending=ascending, kind='stable')

    elif sort_duplicates_by_area:
        if not hasattr(out, 'geometry'):
            raise TypeError(
                'sort_duplicates_by_area=True requires a GeoDataFrame '
                'with a geometry column.'
            )
        if getattr(out, 'crs', None) is None:
            raise ValueError(
                'GeoDataFrame must have a CRS to compute area '
                'in an equal-area projection.'
            )

        tmp = out.reset_index(names='__orig_index__').copy()
        tmp['__orig_order__'] = range(len(tmp))

        dup_mask = tmp['__orig_index__'].duplicated(keep=False)
        if dup_mask.any():
            dup = tmp.loc[dup_mask].copy()
            dup_gdf = dup.set_geometry(out.geometry.name, crs=out.crs)
            dup['__sort_area__'] = dup_gdf.to_crs(area_crs).geometry.area.values
            tmp['__sort_area__'] = pd.NA
            tmp.loc[dup.index, '__sort_area__'] = dup['__sort_area__'].values
            tmp = tmp.sort_values(
                by=['__orig_index__', '__sort_area__', '__orig_order__'],
                ascending=[True, ascending, True],
                kind='stable',
            )

        tmp = tmp.set_index('__orig_index__')
        tmp.index.name = out.index.name
        out = tmp.drop(columns=['__orig_order__', '__sort_area__'], errors='ignore')

    counts: dict[str, int] = {}
    new_idx: list[str] = []
    for s in out.index:
        n = counts.get(s, 0)
        new_idx.append(s if n == 0 else f'{s}{separator}{n}')
        counts[s] = n + 1

    out.index = pd.Index(new_idx, name=df.index.name)
    return out


def convert_area_unit(value, from_unit: str, to_unit: str):
    """Convert a per-unit-area value (e.g. a $/m2 rate) between area units.

    Parameters
    ----------
    value : float, numpy.ndarray, or pandas.Series
        Value(s) already expressed as an amount per `from_unit` of area.
    from_unit, to_unit : str
        Area units, keys of `core.constants.M2_PER_AREA_UNIT` (`'m2'`, `'ha'`,
        `'km2'`, `'ac'`, `'sqft'`, `'ft2'`).

    Returns
    -------
    Same type as `value`.
    """
    from openplaces.core.constants import M2_PER_AREA_UNIT

    for unit in (from_unit, to_unit):
        if unit not in M2_PER_AREA_UNIT:
            raise ValueError(
                f'Unsupported area unit {unit!r}; must be one of '
                f'{sorted(M2_PER_AREA_UNIT)}.'
            )
    if from_unit == to_unit:
        return value
    return value * M2_PER_AREA_UNIT[to_unit] / M2_PER_AREA_UNIT[from_unit]
