"""detect_shared_land_groups reads each value on one basis per row.

A land candidate states no land and no improvement value; a unit
states a positive improvement. Each is read as a presence test: the
market value where the row states it, else the assessed value, and a
part stated on no basis counts as 0, as before the bases were named.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from openplaces.core.schema import AdminId
from openplaces.io.harmonizer import HarmonizeState
from openplaces.io.harmonizer.attributes.shared_land import detect_shared_land_groups

STEP = 0.0001
X0, Y0 = -77.0, 36.0


def _cell(i):
    return box(X0 + i * STEP, Y0, X0 + (i + 1) * STEP, Y0 + STEP)


def _spine(values):
    """Three lots in a row: a unit, the land between, a unit."""
    frame = gpd.GeoDataFrame(
        {
            'area_ha': [0.1, 0.1, 0.1],
            **values,
        },
        geometry=[_cell(0), _cell(1), _cell(2)],
        index=pd.Index(['u1', 'land', 'u2'], name='parcel_id'),
        crs='EPSG:4326',
    )
    return frame


def _run(spine):
    state = HarmonizeState(
        recipe={}, admin_id=AdminId('US'), verbose=False, timer=None, spine=spine
    )
    return detect_shared_land_groups(state).spine


def test_an_assessed_only_roll_groups_its_units_and_says_so():
    out = _run(
        _spine(
            {
                'land_value_assessed': [5_000.0, 0.0, 5_000.0],
                'improvement_value_assessed': [80_000.0, 0.0, 80_000.0],
            }
        )
    )
    assert out['shared_land_parcel_id'].tolist()[::2] == ['land', 'land']
    assert set(out['property_source']) == {'shared_land_group (assessed values)'}


def test_a_market_roll_keeps_the_plain_label():
    out = _run(
        _spine(
            {
                'land_value_market': [5_000.0, 0.0, 5_000.0],
                'improvement_value_market': [80_000.0, 0.0, 80_000.0],
            }
        )
    )
    assert set(out['property_source']) == {'shared_land_group'}


def test_land_stated_on_another_basis_is_no_zero():
    # The land lot states its land as assessed and its improvement as
    # market (as Gates County NC does): it carries value, so it is no
    # common land.
    nan = np.nan
    out = _run(
        _spine(
            {
                'land_value_market': [nan, nan, nan],
                'improvement_value_market': [80_000.0, 0.0, 80_000.0],
                'land_value_assessed': [5_000.0, 7_000.0, 5_000.0],
            }
        )
    )
    assert 'shared_land_parcel_id' not in out.columns or (
        out['shared_land_parcel_id'].isna().all()
    )


def test_a_value_stated_on_no_basis_still_counts_as_zero():
    nan = np.nan
    out = _run(
        _spine(
            {
                'land_value_market': [5_000.0, nan, 5_000.0],
                'improvement_value_market': [80_000.0, nan, 80_000.0],
            }
        )
    )
    assert out.loc['u1', 'shared_land_parcel_id'] == 'land'
    assert out.loc['land', 'property_source'] == 'shared_land_group'
