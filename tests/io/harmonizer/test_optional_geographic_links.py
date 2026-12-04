"""An optional `link_geographic_ids` link runs only where the user said so.

Ruling M41 (2026-12-03): the land-value region id is assigned beside the
census areas, but optionally. The switch is the person's own config
(`config.get_optional_geographies`), never a recipe key.
"""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

import openplaces.io.harmonizer.spine as spine_module
from openplaces import config
from openplaces.io.harmonizer import HarmonizeState

REGIONS_RECIPE = 'US_land-regions-placeslab-fmvc0003'

# Two fabricated regions side by side, read like a dataset recipe: the
# id is a column, not the index.
_REGIONS = gpd.GeoDataFrame(
    {'land_value_region_id': ['r-west', 'r-east']},
    geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
    crs='epsg:4326',
)


def _spine() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {'lat': [0.5, 0.5], 'long': [0.3, 1.7]},
        geometry=[box(0.2, 0.4, 0.4, 0.6), box(1.6, 0.4, 1.8, 0.6)],
        crs='epsg:4326',
        index=pd.Index(['P1', 'P2'], name='parcel_id'),
    )


def _state(recipe=None) -> HarmonizeState:
    return HarmonizeState(
        recipe=recipe or {'entity': {'entity_type': 'parcel'}},
        admin_id='US-NC-AR',
        verbose=False,
        timer=None,
        spine=_spine(),
    )


def _region_link(**extra) -> dict:
    return {
        'recipe_id': REGIONS_RECIPE,
        'output_column': 'land_value_region_id',
        'id_column': 'land_value_region_id',
        'optional': True,
        **extra,
    }


def _switch(monkeypatch, columns):
    monkeypatch.setattr(config, 'get_optional_geographies', lambda: list(columns))


def test_an_optional_link_switched_off_reads_nothing_and_writes_nothing(
    monkeypatch,
):
    _switch(monkeypatch, [])

    def _boom(*args, **kwargs):
        raise AssertionError('an optional link that is off must read nothing')

    monkeypatch.setattr(spine_module, 'get_entities', _boom)
    state = spine_module.link_geographic_ids(_state(), links=[_region_link()])
    assert 'land_value_region_id' not in state.spine.columns


def test_an_optional_link_switched_on_assigns_the_containing_region(monkeypatch):
    _switch(monkeypatch, ['land_value_region_id'])
    monkeypatch.setattr(spine_module, 'get_entities', lambda *a, **k: _REGIONS)
    state = spine_module.link_geographic_ids(_state(), links=[_region_link()])
    assert state.spine['land_value_region_id'].tolist() == ['r-west', 'r-east']


def test_another_column_on_the_list_does_not_switch_this_link_on(monkeypatch):
    _switch(monkeypatch, ['some_other_id'])
    monkeypatch.setattr(spine_module, 'get_entities', lambda *a, **k: _REGIONS)
    state = spine_module.link_geographic_ids(_state(), links=[_region_link()])
    assert 'land_value_region_id' not in state.spine.columns


def test_the_other_links_run_while_the_optional_one_is_off(monkeypatch):
    _switch(monkeypatch, [])
    monkeypatch.setattr(spine_module, 'get_entities', lambda *a, **k: _REGIONS)
    plain = {
        'recipe_id': 'US_tile-census-2025_tract',
        'output_column': 'census_tract_id',
        'id_column': 'land_value_region_id',
    }
    state = spine_module.link_geographic_ids(_state(), links=[plain, _region_link()])
    assert state.spine['census_tract_id'].tolist() == ['r-west', 'r-east']
    assert 'land_value_region_id' not in state.spine.columns


def test_a_recipe_key_cannot_switch_an_optional_link_on(monkeypatch):
    _switch(monkeypatch, [])
    monkeypatch.setattr(spine_module, 'get_entities', lambda *a, **k: _REGIONS)
    recipe = {
        'entity': {'entity_type': 'parcel'},
        'optional_geographies': ['land_value_region_id'],
    }
    with pytest.raises(ValueError, match='never a recipe key'):
        spine_module.link_geographic_ids(_state(recipe), links=[_region_link()])


@pytest.mark.parametrize('key', ['enabled', 'switched_on', 'optional_geographies'])
def test_a_link_key_cannot_switch_an_optional_link_on(monkeypatch, key):
    _switch(monkeypatch, [])
    monkeypatch.setattr(spine_module, 'get_entities', lambda *a, **k: _REGIONS)
    link = _region_link(**{key: True})
    with pytest.raises(ValueError, match='unknown key'):
        spine_module.link_geographic_ids(_state(), links=[link])


def test_optional_must_be_a_boolean(monkeypatch):
    _switch(monkeypatch, ['land_value_region_id'])
    with pytest.raises(ValueError, match='true or false'):
        spine_module.link_geographic_ids(_state(), links=[_region_link(optional='yes')])
