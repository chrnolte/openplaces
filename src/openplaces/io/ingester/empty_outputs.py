"""Every table an ingest writes without rows says why.

An empty saved table is an observation only when something says what
was observed. A stale empty parcel table, written before an empty
download raised, read as "built" to every later run: the ingest skipped
the unit and every downstream table was built from no rows without an
error. Each ingest writer of an empty table therefore goes through
`save_empty_table`, which stamps the reason (`EMPTY_REASONS`) and a
short detail in the parquet footer, and a table with no rows and no
reason is treated as not built (`readers.is_unexplained_empty`).

The later stages (harmonize, enrich, curate) write no table without
rows: they leave a marker at the output's path, a parquet file with no
columns and no rows holding the same reason (`write_empty_marker`).
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd

from openplaces.config import cfg
from openplaces.io import save_parquet
from openplaces.io.readers import (
    EMPTY_DETAIL_KEY,
    EMPTY_REASON_KEY,
    EMPTY_REASONS,
    empty_reason,
    is_placeholder_output,
)
from openplaces.io.tables import RUN_RECORD_KEY, to_parquet

# A detail is a line in a footer, not a log.
_DETAIL_MAX_CHARS = 1000


class UnexplainedEmptySourceError(RuntimeError):
    """An ingest output holds no rows and records no reason why.

    Raised where a consumer would read the file as "the unit has none".
    The file was written before ingest outputs recorded their reason,
    or by a run that stopped; rerun the unit's ingest, which treats the
    file as not built.
    """


class UnexplainedEmptyIngestError(RuntimeError):
    """An ingest ended with a unit that has no output and no known reason.

    Raised instead of writing an empty table nothing can account for.
    """


def empty_table_metadata(reason: str, detail: str) -> dict[str, str]:
    """Footer metadata for a table without rows.

    Parameters
    ----------
    reason : str
        One of `EMPTY_REASONS`.
    detail : str
        A short free text: what was read, which filter, where the rows
        are for a marker.

    Returns
    -------
    dict of str to str

    Raises
    ------
    ValueError
        For a reason outside `EMPTY_REASONS`.
    """
    if reason not in EMPTY_REASONS:
        raise ValueError(
            f'Unknown empty-table reason {reason!r}; expected one of {EMPTY_REASONS}.'
        )
    return {
        EMPTY_REASON_KEY: reason,
        EMPTY_DETAIL_KEY: str(detail)[:_DETAIL_MAX_CHARS],
    }


def save_empty_table(
    path, reason: str, detail: str, frame=None, run_record=None
) -> None:
    """Write an ingest table without rows, stamped with why it has none.

    Parameters
    ----------
    path : pathlib.Path
        The output path.
    reason : str
        One of `EMPTY_REASONS`.
    detail : str
        A short free text (see `empty_table_metadata`).
    frame : DataFrame or GeoDataFrame, optional
        The empty frame to write, keeping its columns; an empty
        GeoDataFrame in the project CRS when omitted.
    run_record : dict, optional
        The run record of the ingest that left no rows, which names the
        step that removed the last of them (`io.tables.save_parquet`).

    Raises
    ------
    ValueError
        For a frame with rows, or an unknown reason.
    """
    metadata = empty_table_metadata(reason, detail)
    if frame is None:
        frame = gpd.GeoDataFrame(
            {'geometry': gpd.GeoSeries([], dtype='geometry')}, crs=cfg.crs
        )
    elif len(frame):
        raise ValueError(f'save_empty_table got {len(frame)} rows for {path}.')
    # A plain frame writes no `_geo` sidecar, so one left by an earlier
    # run with rows would otherwise sit beside the empty table.
    for old in (path, path.with_stem(path.stem + '_geo')):
        old.unlink(missing_ok=True)
    save_parquet(frame, path, file_metadata=metadata, run_record=run_record)


def write_empty_marker(path, reason: str, detail: str, run_record=None) -> Path:
    """Write a marker in place of a later-stage output that has no rows.

    The marker sits at the output's own path, in its format: a parquet
    file with no columns and no rows whose footer holds the reason
    (`EMPTY_REASONS`, read with `readers.empty_reason`), a short
    detail and, when given, the run record. So the orchestrator sees
    the declared output, a job record digests it the same way on every
    run, and every reader of the table meets a file it already treats
    as a unit built with none of the entity
    (`readers.is_placeholder_output`), while still telling it from a
    missing file. A `_geo` or `_geo_simplified` sidecar left by an
    earlier run with rows is deleted, so no reader joins stale
    geometry to it.

    Harmonize, enrich and curate write one through this function for
    every output without rows: the reason is the inputs' own
    (`aggregate.inherit_empty_reason`), or `not_published` where there
    was nothing to read. A missing input, or one without rows and
    without a reason, is an error, never a marker.

    Parameters
    ----------
    path : pathlib.Path or str
        The output path.
    reason : str
        One of `EMPTY_REASONS`.
    detail : str
        A short free text naming what was read or looked for.
    run_record : dict, optional
        The run record of the stage (`io.steps.RowTrail.record`).

    Returns
    -------
    pathlib.Path
        The marker's path.

    Raises
    ------
    ValueError
        For a reason outside `EMPTY_REASONS`.
    """
    path = Path(path)
    metadata = empty_table_metadata(reason, detail)
    if run_record is not None:
        metadata[RUN_RECORD_KEY] = json.dumps(run_record, separators=(',', ':'))
    for suffix in ('_geo', '_geo_simplified'):
        path.with_stem(path.stem + suffix).unlink(missing_ok=True)
    to_parquet(pd.DataFrame(), path, file_metadata=metadata, index=False)
    return path


def is_empty_marker(path) -> bool:
    """True for a file with no rows, no column and a recorded reason.

    Reads the footer only. A legacy placeholder (no rows, no column but
    `_join_id`, no reason) is not one; it reads as before.

    Parameters
    ----------
    path : pathlib.Path or str
        An output file.

    Returns
    -------
    bool
    """
    return is_placeholder_output(path) and empty_reason(path) is not None
