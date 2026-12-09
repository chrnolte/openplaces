"""The value basis a column's name states (rulings M40b and M42, 2026-12-03).

One column holds one value basis, and its name says which. The
maintainer, verbatim: "we should not mix market and assessed values
(or even appraised values). these need to be rigorously separated
(values as taxed, values as estimated to be fair market by the tax
assessor) ... never conflate the two in a column."

A roll value is named `{part}_value_{basis}`:

- part: `land`, `improvement`, `total`, and the roll's own extra
  parts `special_feature` and `other`;
- basis: `market` (the assessor's estimate of fair market value),
  `assessed` (the value as taxed, before exemptions: a statutory
  fraction, a cap, a local level of assessment, or a use value on
  program land), `taxable` (the assessed value net of exemptions) or
  `exempt` (the exempt amount). Land valued under a use program,
  where the roll states it separately, is `land_value_use`.

A source column whose basis varies by row (market on most rows, the
use value on program land) is the value as taxed and maps to
`_assessed`; a `_market` cell is written only where the source states
market for that row. Readers that add, divide or carry values into
another column read the `_market` columns only.

A test that reads values as evidence (is there a building, is the
land almost all of the value, is the improvement worth 5,000) may read
either basis, as long as one test on one row never mixes them and its
label says which it read (architect's ruling, 2026-12-04, pending the
maintainer). :func:`read_value_parts_on_one_basis` is the one place
that choice is made.

The bare names (`land_value`, `total_value`, `market_value` and the
others in :data:`RETIRED_VALUE_COLUMNS`) are retired, and a recipe that
maps a value column without its basis fails to load
(:func:`check_value_basis`). A stored table that still carries a bare
name is rebuilt, never renamed at read, where the old column held more
than one basis; `core/renamed_attributes.csv` maps only the former
names that held one basis on every row.
"""

from __future__ import annotations

import pandas as pd

#: The parts of a roll value, as the start of its column name.
VALUE_PARTS: tuple[str, ...] = (
    'land_value',
    'improvement_value',
    'total_value',
    'special_feature_value',
    'other_value',
)

#: The four basis endings, in the order a message lists them.
BASIS_ENDINGS: tuple[str, ...] = ('market', 'assessed', 'taxable', 'exempt')

#: The use value of program land, which names land only.
USE_VALUE_COLUMN = 'land_value_use'

#: Former names a recipe may no longer map, each with what replaced it.
RETIRED_VALUE_COLUMNS: dict[str, str] = {
    'market_value': 'total_value_market',
    'current_use_value': 'land_value_use',
    'land_value_preferential': 'land_value_use',
    'tax_value_net': 'tax_amount_net',
    'tax_value_gross': 'tax_amount_gross',
    'assessed_value': 'total_value_assessed',
}

# Columns that start with a value part but hold no roll value: a
# region id and its type, model outputs fitted on sale prices, and a
# raster's land value of 2010.
_NOT_ROLL_VALUES: tuple[str, ...] = (
    'land_value_region_',
    'land_value_per_ha_log',
    'land_value_per_area_log',
    'land_value_2010',
)

#: The prefix of a roll value as it stood at a sale
#: (`at_sale_land_value_market`).
AT_SALE_PREFIX = 'at_sale_'

#: The phrase a recipe line and a `_source` label carry where the
#: basis is inferred, not stated or measured (ruling M42).
BASIS_INFERRED = 'basis inferred'

#: The bases an evidence test reads, in the order it tries them: the
#: market value where the row states it, else the assessed value.
EVIDENCE_BASES: tuple[str, ...] = ('market', 'assessed')

#: The phrase an evidence label carries where the test read the
#: assessed values (`rule (assessed values)`).
ASSESSED_VALUES = 'assessed values'


class ValueBasisError(ValueError):
    """A recipe maps a value column whose name states no basis."""


def name_basis(column: str) -> str | None:
    """Return the basis a value column's name states.

    Parameters
    ----------
    column : str
        A column name.

    Returns
    -------
    str or None
        `market`, `assessed`, `taxable`, `exempt` or `use`; None for
        a column that is no roll value, or a value column that states
        no basis.
    """
    if column.startswith(_NOT_ROLL_VALUES):
        return None
    for part in VALUE_PARTS:
        if column.startswith(part + '_'):
            rest = column[len(part) + 1 :]
            first = rest.split('_', 1)[0]
            if first in BASIS_ENDINGS:
                return first
            if part == 'land_value' and first == 'use':
                return 'use'
    return None


def is_basisless_value_column(column: str) -> bool:
    """Return whether *column* is a roll value whose name states no basis.

    Parameters
    ----------
    column : str
        A column name a recipe maps.

    Returns
    -------
    bool
        True for a bare part (`land_value`), a part followed by
        anything but a basis (`land_value_parcel`), and a retired
        name (`market_value`).
    """
    column = str(column)
    if column in RETIRED_VALUE_COLUMNS:
        return True
    if column.startswith(_NOT_ROLL_VALUES):
        return False
    for part in VALUE_PARTS:
        if column == part or column.startswith(part + '_'):
            return name_basis(column) is None
    return False


def find_value_part(column: str) -> str | None:
    """Return the part of a roll value a column carries, in any form.

    The basis, a derived form (`_parcel`, `_parcel_whole`, `_imputed`,
    `_prior_year`, `_source`) and the at-sale prefix are all read past:
    `at_sale_land_value_assessed` and `land_value_market_parcel_whole`
    both carry `land_value`, and so does `land_value_use`. A retired
    name carries the part of the column that replaced it
    (`market_value`: `total_value`), and so does a bare part or a
    former form of it (`land_value_parcel`).

    Parameters
    ----------
    column : str
        A column name.

    Returns
    -------
    str or None
        One of :data:`VALUE_PARTS`; None for a column that holds no
        roll value (a land value region id, a model's land value).
    """
    name = str(column).removeprefix(AT_SALE_PREFIX)
    name = RETIRED_VALUE_COLUMNS.get(name, name)
    if name.startswith(_NOT_ROLL_VALUES):
        return None
    for part in VALUE_PARTS:
        if name == part or name.startswith(part + '_'):
            return part
    return None


def list_basis_siblings(column: str) -> tuple[str, ...]:
    """Return every value column of the part *column* carries.

    One name per basis (`{part}_market`, `_assessed`, `_taxable`,
    `_exempt`) and, for land, `land_value_use`. A source that supplied
    one of them supplied the part: an assessed land value and the
    market land value beside it come from one roll, and withholding
    one while shipping the other would release what the source's terms
    restrict (`io.delivery.redaction`).

    Parameters
    ----------
    column : str
        A column name, in any form :func:`find_value_part` reads.

    Returns
    -------
    tuple of str
        The part's basis columns, in the order of
        :data:`BASIS_ENDINGS`, the use value last; empty for a column
        that holds no roll value.
    """
    part = find_value_part(column)
    if part is None:
        return ()
    names = [f'{part}_{basis}' for basis in BASIS_ENDINGS]
    if part == 'land_value':
        names.append(USE_VALUE_COLUMN)
    return tuple(names)


def swap_value_basis(column: str, basis: str) -> str | None:
    """Return *column* with the basis its name states replaced by *basis*.

    The part, any form after the basis (`_parcel`, `_parcel_whole`) and
    the at-sale prefix are kept: `improvement_value_market_parcel` with
    `assessed` is `improvement_value_assessed_parcel`.

    Parameters
    ----------
    column : str
        A value column whose name states one of :data:`BASIS_ENDINGS`.
    basis : str
        One of :data:`BASIS_ENDINGS`.

    Returns
    -------
    str or None
        The other basis's name; None where *column* states no basis
        ending (a use value, a column that holds no roll value).
    """
    column = str(column)
    prefix = AT_SALE_PREFIX if column.startswith(AT_SALE_PREFIX) else ''
    name = column[len(prefix) :]
    stated = name_basis(name)
    if stated not in BASIS_ENDINGS:
        return None
    part = find_value_part(name)
    head = f'{part}_{stated}'
    return f'{prefix}{part}_{basis}{name[len(head) :]}'


def read_value_parts_on_one_basis(
    frame: pd.DataFrame,
    columns,
    *,
    bases: tuple[str, ...] = EVIDENCE_BASES,
    stated: str = 'all',
) -> tuple[pd.DataFrame, pd.Series]:
    """Read value parts for an evidence test, all on one basis per row.

    The one place an evidence test chooses its basis (architect's
    ruling, 2026-12-04, pending the maintainer). Per row, the first of
    *bases* on which the row states every one of *columns* is read;
    where no basis states them all, every part is missing and the test
    does not speak for that row. One part of one basis is never read
    beside a part of another.

    With *stated* `any`, the first basis on which the row states at
    least one of *columns* is read, its other parts left missing: for
    a value summed from whichever parts the row states (a total, else
    land plus improvement).

    - A presence or threshold test passes one column: the market value
      where the row states it, else the assessed one; missing on every
      basis is missing, never 0.
    - A share test passes every part of its ratio (improvement and
      land): both market where the row states both as market, else
      both assessed. On land assessed at its use value (a farm program)
      the assessed share overstates the improvement's share of the
      market value.

    A dollar threshold reads the same number on either basis, so in a
    state that assesses at a fraction of market value it is that much
    stricter on assessed rows. A column whose name states no basis (a
    count, `structure_value`) is read as it is on every basis.

    Parameters
    ----------
    frame : pandas.DataFrame
        The table the test reads.
    columns : list of str
        The parts as the test names them, on any basis
        (`improvement_value_market`, `land_value_market_parcel`).
    bases : tuple of str, optional
        The bases to try, in order (default market, then assessed).
    stated : {'all', 'any'}, optional
        Whether a basis is read on a row where it states every part
        (default) or at least one.

    Returns
    -------
    values : pandas.DataFrame
        One float column per name in *columns* (as given), indexed like
        *frame*, holding the part on the row's basis.
    basis : pandas.Series
        The basis each row was read on (`market`, `assessed`), missing
        where no basis states every part.
    """
    if stated not in ('all', 'any'):
        raise ValueError(f"stated must be 'all' or 'any', not {stated!r}")
    columns = list(dict.fromkeys(str(c) for c in columns))
    values = pd.DataFrame(float('nan'), index=frame.index, columns=columns)
    basis = pd.Series(pd.NA, index=frame.index, dtype='string')
    if not columns:
        return values, basis
    missing = pd.Series(float('nan'), index=frame.index)
    for candidate in bases:
        names = {c: swap_value_basis(c, candidate) or c for c in columns}
        present = [name in frame.columns for name in names.values()]
        if not (all(present) if stated == 'all' else any(present)):
            continue
        read = {
            c: (
                pd.to_numeric(frame[name], errors='coerce')
                if name in frame.columns
                else missing
            )
            for c, name in names.items()
        }
        notna = pd.concat([s.notna() for s in read.values()], axis=1)
        on_basis = notna.all(axis=1) if stated == 'all' else notna.any(axis=1)
        take = (on_basis & basis.isna()).astype(bool)
        if not take.any():
            continue
        for column, series in read.items():
            values.loc[take, column] = series[take].astype(float)
        basis = basis.mask(take, candidate)
    return values, basis


def find_basisless_value_columns(recipe: dict) -> list[str]:
    """Return the value columns a recipe maps without a basis.

    Read are the `columns` keys of the recipe and of each
    `additional_layers` entry, the outputs of their `transformations`,
    and the names of a `fixed_width` layout that the recipe does not
    map further (a layout that names its fields by their openplaces
    columns).

    Parameters
    ----------
    recipe : dict
        A recipe as read from its file.

    Returns
    -------
    list of str
        The offending names, in recipe order, each once.
    """
    names: list[str] = []
    layers = [recipe, *(recipe.get('additional_layers') or [])]
    for layer in layers:
        columns = layer.get('columns')
        if isinstance(columns, dict):
            names.extend(str(key) for key in columns)
            mapped_from = {str(v) for v in columns.values() if isinstance(v, str)}
        else:
            mapped_from = set()
        for entry in layer.get('fixed_width') or []:
            if isinstance(entry, list | tuple) and entry:
                name = str(entry[0])
                if name not in mapped_from:
                    names.append(name)
        for step in layer.get('transformations') or []:
            if isinstance(step, dict) and isinstance(step.get('output'), str):
                names.append(step['output'])
    return list(dict.fromkeys(n for n in names if is_basisless_value_column(n)))


def check_value_basis(recipe: dict) -> dict:
    """Refuse a recipe that maps a value column without its basis.

    Parameters
    ----------
    recipe : dict
        A recipe as read from its file.

    Returns
    -------
    dict
        The recipe, unchanged.

    Raises
    ------
    ValueBasisError
        Naming each offending column, the four basis endings and, for
        a retired name, the column that replaced it.
    """
    offending = find_basisless_value_columns(recipe)
    if not offending:
        return recipe
    hints = []
    for name in offending:
        if name in RETIRED_VALUE_COLUMNS:
            hints.append(f'{name} (retired; now {RETIRED_VALUE_COLUMNS[name]})')
        else:
            hints.append(name)
    endings = ', '.join(f'_{e}' for e in BASIS_ENDINGS)
    raise ValueBasisError(
        f'{recipe.get("recipe_id", "recipe")} maps a value column without its '
        f'basis: {", ".join(hints)}. Name it {{part}}_value_{{basis}} with one '
        f'of the four endings {endings} (land under a use program: '
        f'{USE_VALUE_COLUMN}); one column holds one basis (ruling M40b). '
        f'Where the basis is not stated, map the likeliest one and mark the '
        f"line '# {BASIS_INFERRED}' (ruling M42)."
    )
