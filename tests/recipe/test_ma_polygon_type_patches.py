"""MassGIS polygon type: the US-MA spine and curate patches apply in MA only."""

from openplaces.core.attribute_registry import get_attributes
from openplaces.core.schema import AdminId
from openplaces.recipe import apply_recipe_patches, get_recipe_by_id


def _steps(recipe_id, admin):
    recipe, _ = apply_recipe_patches(get_recipe_by_id(recipe_id), AdminId(admin))
    return recipe['pipeline']


def test_spine_links_polygon_type_after_the_checkpoint_in_massachusetts():
    steps = _steps('US_parcel-spine-2026', 'US-MA-WIN')
    names = [s['step'] for s in steps]
    link = next(s for s in steps if s.get('columns') == ['polygon_type'])
    i = steps.index(link)
    assert names[i + 1] == 'estimate_property_counts'
    checkpoint = max(j for j, s in enumerate(steps) if s.get('checkpoint'))
    assert i > checkpoint
    assert link['spine_key'] == link['ref_key'] == 'parcel_id_admin2'


def _classify(admin):
    steps = _steps('US_parcel-openplaces-2026', admin)
    return next(s for s in steps if s['step'] == 'classify_land_use')


def test_curate_reads_no_label_on_road_polygons_in_massachusetts_only():
    groups = _classify('US-MA-WIN')['unread_where']
    polygon = [g for g in groups if any(i.get('column') == 'polygon_type' for i in g)]
    assert len(polygon) == 1
    assert set(polygon[0][0]['values']) == {'ROW', 'WATER', 'RAIL_ROW', 'PRIV_ROW'}
    assert not _classify('US-NC-NHA').get('unread_where')


def test_polygon_type_is_registered():
    assert 'polygon_type' in get_attributes('parcel').index
