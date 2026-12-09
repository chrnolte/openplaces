"""A prepared polygon reference keeps a value no row states missing.

The overlay sums a reference's value columns per geometry. A group
whose rows state no value on a basis must stay missing on it, not
become 0: a unit whose roll states only assessed values would
otherwise read 0 on the market basis, and an evidence reader takes a
stated market value before any assessed one. The table is fabricated.
"""

import geopandas as gpd
import numpy as np
from shapely.geometry import box

from openplaces.core.schema import AdminId
from openplaces.io.harmonizer import HarmonizeState
from openplaces.io.harmonizer.links.additions import (
    IMPROVEMENT_READ_COLUMN,
    read_gate_improvement,
)
from openplaces.io.harmonizer.links.spatial import _prepare_reference


def test_assessed_only_reference_reads_its_assessed_values():
    ref = gpd.GeoDataFrame(
        {
            'geo_id': ['g1', 'g2'],
            'improvement_value_market': [np.nan, np.nan],
            'improvement_value_assessed': [80_000.0, 0.0],
        },
        geometry=[box(0, 0, 0.001, 0.001), box(0.002, 0, 0.003, 0.001)],
        crs='EPSG:4326',
    )
    state = HarmonizeState(
        recipe={'admin_id': AdminId('US')},
        admin_id=AdminId('US-NC-BEA'),
        verbose=False,
        timer=None,
        spine=None,
    )

    prepared = _prepare_reference(ref, 'US-NC_parcel-fabparcels-2025', 'parcel', state)

    assert prepared['improvement_value_market'].isna().all()
    assert prepared.loc['g1', 'improvement_value_assessed'] == 80_000.0
    read = read_gate_improvement(prepared)
    assert read.loc['g1', IMPROVEMENT_READ_COLUMN] == 80_000.0
    assert read.loc['g1', f'{IMPROVEMENT_READ_COLUMN}_per_ha'] > 0
    assert read.loc['g2', IMPROVEMENT_READ_COLUMN] == 0.0
