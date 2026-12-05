"""Why a building has no class, and a standing count of such buildings.

A building whose evidence (NSI, FEMA, Overture, the lot's tax class)
names no class keeps an empty class: no rule was found that is right
often enough in every state to fill it (ruling M44, 2026-12-04,
plans/buildings-without-a-class.md). The empty class says why, in its
own `_source`, with one of three phrases read from the lot:

- `label not read`: the lot has a tax class label and no table row
  read it (in a state without a table, the label's group statistic
  found no group);
- `label names no class`: a reviewed stop row read the label and found
  no building type in it (the parcel's `names no class` marker);
- `no label`: the lot states no tax class label, or the building has
  no lot.

`report_classless_buildings` counts them for every unit on every run
and flags a unit where unread labels pass a share of its buildings.
"""

from __future__ import annotations

import pandas as pd

from openplaces.core.provenance import (
    LABEL_NAMES_NO_CLASS,
    LABEL_NOT_READ,
    NO_LABEL,
    STOP_ROW_PHRASE,
    TOKEN_SEPARATOR,
    label_parts,
)
from openplaces.io.curator import CurateState, _register
from openplaces.io.curator.provenance import record_sources, source_column

#: File the counts are written to, in the unit's building cache folder.
REPORT_FILENAME = 'classless-buildings.csv'

#: A unit fails the check where buildings whose lot label no row read
#: are more than this share of its buildings. An unread label is a gap
#: we can close by reading the label; the other two reasons are stated
#: by the evidence (the label names no building type, or there is no
#: label), so they do not fail a unit.
MAX_LABEL_NOT_READ_SHARE = 0.01

#: The reasons, in the order the report lists them.
REASONS = (LABEL_NOT_READ, LABEL_NAMES_NO_CLASS, NO_LABEL)


def _classless_reasons(
    curated: pd.DataFrame,
    column: str,
    label_column: str,
    label_source_column: str,
) -> pd.Series:
    """The reason phrase of each row whose *column* is empty, else NA."""
    reasons = pd.Series(pd.NA, index=curated.index, dtype=object)
    empty = curated[column].isna()
    if not empty.any():
        return reasons
    if label_column in curated.columns:
        label = curated[label_column].astype('string').str.strip()
        has_label = label.ne('').fillna(False).astype(bool)
    else:
        has_label = pd.Series(False, index=curated.index)
    if label_source_column in curated.columns:
        side = curated[label_source_column].astype('string')
        lookup = {
            value: STOP_ROW_PHRASE in label_parts(value)
            for value in side.dropna().unique()
        }
        stopped = side.map(lookup).fillna(False).astype(bool)
    else:
        stopped = pd.Series(False, index=curated.index)
    reasons[empty] = LABEL_NOT_READ
    reasons[empty & has_label & stopped] = LABEL_NAMES_NO_CLASS
    reasons[empty & ~has_label] = NO_LABEL
    return reasons


@_register(
    'record_classless_reasons',
    phase='infer',
    reads=['{column}', '{label_column}', '{label_source_column}'],
    writes=['{column}_source'],
)
def record_classless_reasons(
    state: CurateState,
    column: str = 'occupancy_type',
    label_column: str = 'tax_class_label_parcel',
    label_source_column: str = 'occupancy_group_tax_source',
) -> CurateState:
    """Record in an empty class's `_source` why it is empty.

    Every row whose *column* is empty gets one phrase in
    `{column}_source`: `label not read`, `label names no class` or
    `no label` (see the module docstring). A label an earlier step left
    on the empty cell is kept, and the phrase is joined to it with `+`.
    A row with a class is not touched. Run it after the last step that
    writes *column*.

    Parameters
    ----------
    state : CurateState
        The curate state.
    column : str
        The class column.
    label_column : str
        The lot's tax class label, as copied onto the row.
    label_source_column : str
        The `_source` of the lot's group from that label, where a stop
        row of the lot's translation table writes `names no class`.
    """
    curated = state.curated
    if column not in curated.columns:
        return state
    reasons = _classless_reasons(curated, column, label_column, label_source_column)
    side = source_column(column)
    if side in curated.columns:
        before = curated[side].astype('string')
        joined = (before + TOKEN_SEPARATOR + reasons.astype('string')).astype(object)
        reasons = joined.where(before.notna(), reasons)
    record_sources(curated, column, reasons)
    state.curated = curated
    return state


def count_classless_buildings(
    curated: pd.DataFrame | None, column: str = 'occupancy_type'
) -> dict:
    """Count buildings without a class, by the reason their `_source` states.

    Parameters
    ----------
    curated : pandas.DataFrame or None
        The building curate, one row per building.
    column : str
        The class column.

    Returns
    -------
    dict
        `n_buildings`, `n_classless`, one count per reason phrase (a
        row's `_source` names one), `n_classless_no_reason` (an empty
        class whose `_source` names none of them), `share_label_not_read`
        (of all buildings) and `fails` (True where that share is above
        `MAX_LABEL_NOT_READ_SHARE`). A unit with no buildings passes.
    """
    counts = {'n_buildings': 0, 'n_classless': 0}
    counts.update(dict.fromkeys(REASONS, 0))
    counts['n_classless_no_reason'] = 0
    if curated is not None and column in curated.columns:
        empty = curated[column].isna()
        counts['n_buildings'] = len(curated)
        counts['n_classless'] = int(empty.sum())
        side = source_column(column)
        if side in curated.columns:
            values = curated.loc[empty, side].astype('string')
        else:
            values = pd.Series(pd.NA, index=curated.index[empty], dtype='string')
        named = pd.Series(False, index=values.index)
        for reason in REASONS:
            lookup = {v: reason in label_parts(v) for v in values.dropna().unique()}
            hits = values.map(lookup).fillna(False).astype(bool)
            counts[reason] = int(hits.sum())
            named |= hits
        counts['n_classless_no_reason'] = int((~named).sum())
    n = counts['n_buildings']
    share = counts[LABEL_NOT_READ] / n if n else 0.0
    counts['share_label_not_read'] = round(share, 4)
    counts['fails'] = bool(share > MAX_LABEL_NOT_READ_SHARE)
    return counts


# A report: it reads the table and changes no column.
@_register(
    'report_classless_buildings',
    phase='infer',
    reads=['{column}', '{column}_source'],
    writes=[],
)
def report_classless_buildings(
    state: CurateState, column: str = 'occupancy_type'
) -> CurateState:
    """Report buildings without a class, by reason, and flag the unit.

    Counts what `count_classless_buildings` describes, prints one line
    and writes the counts to the unit's building cache, in a file
    ending in `_classless-buildings.csv`, with `fails` true where
    unread labels pass `MAX_LABEL_NOT_READ_SHARE` of the buildings.
    Like the other standing curate checks it flags and never stops the
    run: the table is saved and not changed.

    Parameters
    ----------
    state : CurateState
        The curate state.
    column : str
        The class column; run `record_classless_reasons` on it first.
    """
    from openplaces.path import cache_path

    counts = count_classless_buildings(state.curated, column)
    state.metadata['classless_buildings'] = counts
    verdict = 'FAILS' if counts['fails'] else 'passes'
    print(
        f'  report_classless_buildings: {counts["n_classless"]:,d} of '
        f'{counts["n_buildings"]:,d} buildings without a class '
        f'({counts[LABEL_NOT_READ]:,d} {LABEL_NOT_READ}, '
        f'{counts[LABEL_NAMES_NO_CLASS]:,d} {LABEL_NAMES_NO_CLASS}, '
        f'{counts[NO_LABEL]:,d} {NO_LABEL}); {verdict} the '
        f'{MAX_LABEL_NOT_READ_SHARE:.0%} limit on unread labels'
    )
    path = cache_path(
        state.admin_id, state.recipe.get('entity'), filename=REPORT_FILENAME
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {'admin_id': str(state.admin_id), **counts}
    pd.DataFrame([row]).to_csv(path, index=False)
    return state
