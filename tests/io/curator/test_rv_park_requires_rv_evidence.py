"""A lot is an RV park only where its label says so.

A recreation label also describes a club house, a golf course or a
ballpark; only an RV word in the assessor's label makes the lot an RV
park. Read through the shipped national table; labels are fabricated.
"""

from openplaces.io.curator.translation import first_match, load_translation_table
from openplaces.path import recipe_path
from openplaces.recipe import get_recipe_by_id


def _read(label):
    recipe = get_recipe_by_id('US_parcel-openplaces-2026')
    folder = recipe_path(recipe['admin_id'], recipe['entity'], as_dir=True)
    path = folder / 'US_parcel-openplaces-2026_land-use-class-keywords.csv'
    rule = first_match(label, load_translation_table(str(path), 'land_use_class'))
    return None if rule is None else rule.target


def test_recreation_alone_is_not_an_rv_park():
    assert _read('recreational | golf course') == 'Recreation'
    assert _read('commercial | rv park') == 'RV Park'
    assert _read('campground') == 'RV Park'
