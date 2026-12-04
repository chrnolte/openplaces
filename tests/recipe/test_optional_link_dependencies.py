"""An optional link adds a dependency only where the user switched it on."""

from __future__ import annotations

import pytest

from openplaces import config
from openplaces.recipe import get_recipe_dependencies, is_switched_on

GEOSPINE = 'US_parcel-geospine-2026'
REGIONS = 'US_land-regions-placeslab-fmvc0003'


def _upstreams(monkeypatch, columns) -> set:
    monkeypatch.setattr(config, 'get_optional_geographies', lambda: list(columns))
    return {edge.upstream_recipe_id for edge in get_recipe_dependencies(GEOSPINE)}


def test_the_region_layer_is_no_dependency_while_switched_off(monkeypatch):
    upstreams = _upstreams(monkeypatch, [])
    assert REGIONS not in upstreams
    # The standard census areas stay.
    assert 'US_tile-census-2025_tract' in upstreams


def test_the_region_layer_is_a_dependency_once_switched_on(monkeypatch):
    assert REGIONS in _upstreams(monkeypatch, ['land_value_region_id'])


def test_the_committed_link_is_marked_optional():
    from openplaces.recipe import get_recipe_by_id

    step = next(
        spec
        for spec in get_recipe_by_id(GEOSPINE)['pipeline']
        if spec.get('step') == 'link_geographic_ids'
    )
    link = next(
        link
        for link in step['links']
        if link['output_column'] == 'land_value_region_id'
    )
    assert link['optional'] is True
    assert link['recipe_id'] == REGIONS


def test_an_entry_not_marked_optional_always_runs(monkeypatch):
    monkeypatch.setattr(config, 'get_optional_geographies', lambda: [])
    assert is_switched_on({'output_column': 'census_tract_id'})
    assert is_switched_on({'output_column': 'census_tract_id', 'optional': False})


def test_an_optional_entry_needs_an_output_column(monkeypatch):
    monkeypatch.setattr(config, 'get_optional_geographies', lambda: [])
    with pytest.raises(ValueError, match='output_column'):
        is_switched_on({'optional': True})


def test_the_setting_takes_registered_columns_only(monkeypatch, tmp_path):
    monkeypatch.setattr(config, 'merge_user_config', lambda *a, **k: None)
    monkeypatch.setattr(config, 'reload_config', lambda *a, **k: None)
    with pytest.raises(ValueError, match='Not registered'):
        config.set_optional_geographies(['no_such_column_anywhere'])
    config.set_optional_geographies(['land_value_region_id'])
