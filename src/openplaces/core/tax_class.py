"""The assessor's classification as one text column, read from its parts.

Ruling M38 (2026-11-30) split the former `use_group` into the source's
own words (`tax_class_description`) and a written crosswalk's
translation of the source's code (`tax_class_group`), and
`use_subgroup` likewise. A crosswalk only fills a row where the source
stated no words, so the former single column is the two parts
coalesced, the source's words first. Readers that took the former
column as "the assessor's class as text" read it through
`coalesce_tax_class`, so that what they see does not change.
"""

from __future__ import annotations

import pandas as pd

#: The parts of the assessor's class, the source's words first.
TAX_CLASS_PARTS = ('tax_class_description', 'tax_class_group')

#: The parts of the assessor's subclass, the source's words first.
TAX_SUBCLASS_PARTS = ('tax_subclass_description', 'tax_subclass_group')

#: Columns the split added, each with the former column it was part of
#: (`core.attribute_registry.former_column_name`).
SPLIT_FROM = {
    'tax_class_group': 'use_group',
    'tax_subclass_group': 'use_subgroup',
}


def tax_class_columns(parts=TAX_CLASS_PARTS, suffix: str = '') -> list[str]:
    """Return the part names with *suffix* appended (`_parcel` on a footprint)."""
    return [f'{part}{suffix}' for part in parts]


def coalesce_tax_class(
    frame: pd.DataFrame, parts=TAX_CLASS_PARTS, suffix: str = ''
) -> pd.Series | None:
    """Return the first part with a value on each row, or None without parts.

    Parameters
    ----------
    frame : pandas.DataFrame
        The table holding some or all of the parts.
    parts : tuple of str, optional
        `TAX_CLASS_PARTS` (default) or `TAX_SUBCLASS_PARTS`.
    suffix : str, optional
        A provenance suffix the parts carry on *frame* (`_parcel`).

    Returns
    -------
    pandas.Series or None
        Object dtype, missing where no part has a value; None where
        *frame* holds none of the parts.
    """
    present = [c for c in tax_class_columns(parts, suffix) if c in frame.columns]
    if not present:
        return None
    result = frame[present[0]].astype(object)
    for column in present[1:]:
        result = result.where(result.notna(), frame[column].astype(object))
    return result
