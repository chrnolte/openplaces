"""Which unit files the lake enrich step reads, on fabricated recipes.

A waterbody recipe is read by its own units: those of its admin id at
the level it saves its files at. No country and no level is named in
the step, and a unit whose country none of the named recipes covers is
refused instead of being reported as a unit without water.
"""

from __future__ import annotations

import geopandas as gpd
import pytest
import shapely

import openplaces.io.enricher.water as water_mod
from openplaces.core.schema import AdminId
from openplaces.io.enricher.water import WATERBODY_RECIPES, _load_waterbodies
from openplaces.recipe import get_recipe_by_id, get_save_admin_level

WGS84 = 'EPSG:4326'

# Fabricated recipes: one country saving per second-level unit (through
# download_by, as the NHD recipes do), one saving a single national file.
RECIPES = {
    'AA_water-lakes-x-1': {
        'admin_id': AdminId('AA'),
        'download_by': {'admin_level': 2},
    },
    'AA_water-lakes-x-1_area': {
        'admin_id': AdminId('AA'),
        'download_by': {'admin_level': 2},
    },
    'BB_water-lakes-y-1': {'admin_id': AdminId('BB')},
}

# Fabricated units: two AA regions side by side, a third far away, and
# country BB to the north of them.
UNITS = {
    ('AA', 2): {
        'AA-01': shapely.box(0, 0, 1, 1),
        'AA-02': shapely.box(1, 0, 2, 1),
        'AA-03': shapely.box(50, 0, 51, 1),
    },
    ('BB', 1): {'BB': shapely.box(0, 1, 2, 2)},
}


def _waterbodies(ids, x):
    return gpd.GeoDataFrame(
        {'area_km2': [0.01] * len(ids)},
        geometry=[shapely.box(x, 0.4, x + 0.01, 0.41) for _ in ids],
        index=ids,
        crs=WGS84,
    )


@pytest.fixture
def reads(monkeypatch):
    """Stub the recipe, admin and dataset readers; record what is read."""
    calls = {'admin': [], 'dataset': []}

    def fake_get_admin(admin_id, level=None, geom=False):
        calls['admin'].append((admin_id, level, geom))
        units = UNITS[(str(admin_id), level)]
        return gpd.GeoDataFrame(
            geometry=list(units.values()), index=list(units), crs=WGS84
        )

    def fake_get_dataset(recipe_id, admin_id=None, geom=False):
        calls['dataset'].append((recipe_id, str(admin_id)))
        if recipe_id.endswith('_area'):
            raise FileNotFoundError(recipe_id)
        if str(admin_id) == 'AA-01':
            return _waterbodies(['w1', 'shared'], 0.9)
        if str(admin_id) == 'AA-02':
            return _waterbodies(['shared', 'w2'], 1.1)
        return _waterbodies(['b1'], 0.95)

    monkeypatch.setattr(water_mod, 'get_recipe_by_id', RECIPES.__getitem__)
    monkeypatch.setattr(water_mod, 'get_admin', fake_get_admin)
    monkeypatch.setattr(water_mod, 'get_dataset', fake_get_dataset)
    return calls


REGION = shapely.box(0.8, 0.3, 1.2, 0.5)


def test_a_recipe_is_read_by_its_own_units_at_its_save_level(reads):
    recipe_ids = ['AA_water-lakes-x-1', 'AA_water-lakes-x-1_area']
    water = _load_waterbodies(REGION, recipe_ids, WGS84, AdminId('AA-01-XYZ'))
    # One admin read for both recipes: same country, same save level.
    assert reads['admin'] == [('AA', 2, True)]
    # Only the units touching the region, in admin order per recipe.
    assert reads['dataset'] == [
        ('AA_water-lakes-x-1', 'AA-01'),
        ('AA_water-lakes-x-1', 'AA-02'),
        ('AA_water-lakes-x-1_area', 'AA-01'),
        ('AA_water-lakes-x-1_area', 'AA-02'),
    ]
    # A waterbody in two unit files is kept once.
    assert water.index.tolist() == ['w1', 'shared', 'w2']
    assert water.index.name == 'waterbody_id_nhd'


def test_a_recipe_of_another_country_is_read_by_that_country(reads):
    recipe_ids = ['AA_water-lakes-x-1', 'BB_water-lakes-y-1']
    region = shapely.box(0.8, 0.3, 1.2, 1.5)
    _load_waterbodies(region, recipe_ids, WGS84, AdminId('AA-01-XYZ'))
    assert reads['admin'] == [('AA', 2, True), ('BB', 1, True)]
    assert reads['dataset'][-1] == ('BB_water-lakes-y-1', 'BB')


def test_a_unit_with_no_recipe_of_its_country_is_refused(reads):
    with pytest.raises(ValueError, match='No waterbody recipe covers CC-07'):
        _load_waterbodies(REGION, ['AA_water-lakes-x-1'], WGS84, 'CC-07')
    # Refused before any file is read.
    assert reads == {'admin': [], 'dataset': []}


def test_no_unit_means_no_country_check(reads):
    water = _load_waterbodies(REGION, ['AA_water-lakes-x-1'], WGS84)
    assert water.index.tolist() == ['w1', 'shared', 'w2']


@pytest.mark.parametrize('recipe_id', WATERBODY_RECIPES)
def test_the_nhd_recipes_are_read_by_state(recipe_id):
    """What the step named outright before it read it off the recipe."""
    recipe = get_recipe_by_id(recipe_id)
    assert str(recipe['admin_id']) == 'US'
    assert get_save_admin_level(recipe) == 2
