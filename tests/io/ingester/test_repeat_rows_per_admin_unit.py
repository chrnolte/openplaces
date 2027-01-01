"""A polygon reaching into several admin units is saved with each.

Two units side by side and a layer of three polygons: one inside the
first unit, one across the line between them, one outside both.
Assignment by centroid gives the straddling polygon to one unit and
leaves the other with a hole; `repeat_rows_per_admin_unit` gives it to
both, uncut.
"""

import geopandas as gpd
import pandas as pd
import shapely

from openplaces.geo.overlay import repeat_rows_per_admin_unit
from openplaces.recipe import get_recipe_by_id

CRS = 'EPSG:32618'


def _units():
    return gpd.GeoSeries(
        [shapely.box(0, 0, 100, 100), shapely.box(100, 0, 200, 100)],
        index=pd.Index(['XX-AA-ONE', 'XX-AA-TWO'], name='admin3_id'),
        crs=CRS,
    )


def _layer():
    return gpd.GeoDataFrame(
        {'kind': ['inside', 'across', 'outside']},
        geometry=[
            shapely.box(10, 10, 40, 40),
            # Centroid at x = 85, in the first unit.
            shapely.box(50, 10, 120, 40),
            shapely.box(500, 500, 520, 520),
        ],
        index=[7, 7, 9],
        crs=CRS,
    )


def test_a_polygon_across_the_line_is_kept_whole_in_both_units():
    layer = _layer()
    out = repeat_rows_per_admin_unit(layer, _units())

    pairs = sorted(zip(out['admin3_id'].astype(str), out['kind'], strict=True))
    assert pairs == [
        ('XX-AA-ONE', 'across'),
        ('XX-AA-ONE', 'inside'),
        ('XX-AA-TWO', 'across'),
    ]
    across = out[out['kind'] == 'across']
    assert across.geometry.area.tolist() == [70 * 30, 70 * 30]
    assert list(out.index) == [0, 1, 2]
    assert out.crs == layer.crs
    assert isinstance(out['admin3_id'].dtype, pd.CategoricalDtype)


def test_an_admin_column_already_present_is_replaced():
    layer = _layer().assign(admin3_id='stale')
    out = repeat_rows_per_admin_unit(layer, _units())
    assert 'stale' not in set(out['admin3_id'].astype(str))
    assert list(out.columns).count('admin3_id') == 1


def test_a_layer_touching_no_unit_comes_back_empty():
    out = repeat_rows_per_admin_unit(_layer().iloc[[2]], _units())
    assert out.empty and 'admin3_id' in out.columns


def test_the_soil_recipe_saves_every_unit_a_polygon_touches():
    recipe = get_recipe_by_id('US_land-soil-nrcs-ssurgo')
    assert recipe['overlay_admin_ids']['every_unit_touched'] is True
    assert recipe['download_by']['tile_recipe_id'] == 'US_tile-nrcs-ssurgo'


def test_the_soil_sources_are_recorded_as_public_domain():
    for recipe_id, key in [
        ('US_land-soil-nrcs-ssurgo', 'dataset'),
        ('US_parcel_land-soil-nrcs-ssurgo', 'dataset'),
        ('US_tile-nrcs-ssurgo', 'entity'),
    ]:
        source = get_recipe_by_id(recipe_id)[key].source
        assert str(source.license).startswith('public-domain')
        assert source.redistribution_restricted is False
        assert not getattr(source, 'usage_requirement', None)
