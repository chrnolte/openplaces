"""A table stored before ruling M38's renames survives a curate whole.

The curator reads its entity through `io.tables.read_parquet`, which
renames a stored column the registry has since renamed
(`core.attribute_registry.rename_stored_columns`) before any step runs.
`drop_unregistered_columns`, near the end of every curate recipe, and
the save-time check `refuse_unpermitted_columns` then see the current,
registered names: no stored column is dropped for its former name.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from openplaces.core.schema import AdminId
from openplaces.io.curator import CurateState, refuse_unpermitted_columns
from openplaces.io.curator.formatters import drop_unregistered_columns
from openplaces.io.tables import read_parquet

#: Former name as stored -> current name, values fabricated.
STORED = {
    'use_group': (
        'tax_class_description',
        ['RESIDENTIAL', 'COMMERCIAL', None],
    ),  # rename: keep
    'use_group_code': ('tax_class_code', ['101', '300', '400']),  # rename: keep
    'use_group_combined': (
        'tax_class_label',
        ['res | single', 'com', None],
    ),  # rename: keep
    'group_building_nsi': (
        'occupancy_group_building_nsi',
        ['Single Family', None, 'Retail'],
    ),  # rename: keep
    'group_parcel': (
        'occupancy_group_tax',
        ['Single Family', 'Retail', None],
    ),  # rename: keep
    'purpose_group': ('damage_category', ['RES', 'COM', None]),  # rename: keep
}


def test_a_stored_table_with_former_names_survives_a_curate(tmp_path):
    path = tmp_path / 'stored.parquet'
    stored = pd.DataFrame(
        {old: values for old, (_new, values) in STORED.items()},
        index=pd.Index(['p1', 'p2', 'p3'], name='parcel_id'),
    )
    stored['land_value_market'] = [1.0, np.nan, 3.0]
    stored.to_parquet(path)

    state = CurateState(
        recipe={},
        entity_recipe=None,
        admin_id=AdminId('US-NC-AL'),
        verbose=False,
        timer=None,
        curated=read_parquet(path),
    )
    curated = drop_unregistered_columns(state).curated

    for old, (new, values) in STORED.items():
        assert old not in curated.columns
        assert new in curated.columns, new
        kept = curated[new].astype(object).where(curated[new].notna(), None)
        assert kept.tolist() == values, new
    assert curated['land_value_market'].isna().tolist() == [False, True, False]
    # The save-time check finds nothing to refuse.
    refuse_unpermitted_columns(curated, 'test')
