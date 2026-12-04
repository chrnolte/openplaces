"""Shipped columns kept under their former names for one release.

Ruling M38 (2026-11-30) renamed the assessor's class columns, three of
which shipped in bundles. A bundle carries each of them under its
former name as well, for one release, so that a reader of the former
schema keeps working while it moves to the new one: the former column
holds the new parts coalesced per row, the source's words first, which
is what it held before the parts were split (`core.tax_class`).

Six renamed columns shipped in evidence files; the evidence file
carries them under their former names too, as plain copies.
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

#: Former evidence-file column -> the current column it is copied
#: from. These are the former names the evidence files of the CHEER
#: footprint bundles carried (eastern NC, coastal TX, Nantucket,
#: Madison, delivered 2026-10-16 to 2026-11-04); none had a `_source`
#: sidecar. Delete an entry when its release has passed.
DEPRECATED_EVIDENCE_COLUMNS: dict[str, str] = {
    'use_group_combined_parcel': 'tax_class_label_parcel',  # rename: keep
    'use_group_combined_parcel_all': 'tax_class_label_parcel_all',  # rename: keep
    'use_group_combined_labeled_parcel': 'tax_class_text_parcel',  # rename: keep
    'group_building_nsi': 'occupancy_group_building_nsi',  # rename: keep
    'group_building_nsi_all': 'occupancy_group_building_nsi_all',  # rename: keep
    'group_footprint_fema': 'occupancy_group_footprint_fema',  # rename: keep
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


def add_deprecated_evidence_columns(evidence: pd.DataFrame) -> pd.DataFrame:
    """Add the former name of each renamed column an evidence file ships.

    A former column is added where its current column is in *evidence*
    and the former one is not, as a copy placed right after it. Run it
    after withholding, so a withheld cell stays withheld in the copy.

    Parameters
    ----------
    evidence : pandas.DataFrame
        The pooled evidence rows, after withholding.

    Returns
    -------
    pandas.DataFrame
        *evidence* with the former columns.
    """
    for old, new in DEPRECATED_EVIDENCE_COLUMNS.items():
        if new not in evidence.columns or old in evidence.columns:
            continue
        evidence.insert(evidence.columns.get_loc(new) + 1, old, evidence[new])
    return evidence
