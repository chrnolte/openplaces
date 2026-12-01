"""Shipped columns kept under their former names for one release.

Ruling M38 (2026-11-30) renamed the assessor's class columns, three of
which shipped in bundles. A bundle carries each of them under its
former name as well, for one release, so that a reader of the former
schema keeps working while it moves to the new one: the former column
holds the new parts coalesced per row, the source's words first, which
is what it held before the parts were split (`core.tax_class`).
"""

from __future__ import annotations

import pandas as pd

from openplaces.core.tax_class import (
    TAX_CLASS_PARTS,
    TAX_SUBCLASS_PARTS,
    coalesce_tax_class,
)

#: Former bundle column -> the current columns it is read from, in
#: order. Delete an entry when its release has passed.
DEPRECATED_BUNDLE_COLUMNS: dict[str, tuple[str, ...]] = {
    'use_group': TAX_CLASS_PARTS,  # rename: keep
    'use_group_code': ('tax_class_code',),  # rename: keep
    'use_subgroup': TAX_SUBCLASS_PARTS,  # rename: keep
}

#: Suffix of a column's provenance sidecar.
SOURCE_SUFFIX = '_source'


def add_deprecated_columns(
    frame: pd.DataFrame, columns
) -> tuple[pd.DataFrame, list[str]]:
    """Add the former name of each renamed column a bundle ships.

    A former column is added where any of its current columns is among
    *columns* (the bundle's canonical columns); its `_source` sidecar
    is added the same way where a current column has one. Values are
    copied, never computed anew, so a withheld cell stays withheld.

    Parameters
    ----------
    frame : pandas.DataFrame
        The pooled bundle rows, after withholding.
    columns : list of str
        The bundle's canonical columns.

    Returns
    -------
    tuple of (pandas.DataFrame, list of str)
        *frame* with the former columns, and the names added, sidecars
        not included.
    """
    added = []
    for old, parts in DEPRECATED_BUNDLE_COLUMNS.items():
        if old in frame.columns or not any(p in columns for p in parts):
            continue
        frame = frame.assign(**{old: coalesce_tax_class(frame, parts)})
        sources = coalesce_tax_class(frame, tuple(f'{p}{SOURCE_SUFFIX}' for p in parts))
        if sources is not None:
            # A sidecar names who wrote the cell the value came from:
            # where the words were empty, the translation's source. A
            # row with no value keeps the first sidecar it has (a
            # withheld cell says `withheld`).
            values = pd.Series(pd.NA, index=frame.index, dtype=object)
            for part in parts:
                side = f'{part}{SOURCE_SUFFIX}'
                if part not in frame.columns or side not in frame.columns:
                    continue
                take = values.isna() & frame[part].notna()
                values = values.mask(take, frame[side].astype(object))
            values = values.where(values.notna(), sources)
            frame = frame.assign(**{f'{old}{SOURCE_SUFFIX}': values})
        added.append(old)
    return frame, added
