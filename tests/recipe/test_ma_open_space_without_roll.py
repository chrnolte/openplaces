"""US-MA parcel patch: no land-use class on protected open space without a roll.

Fabricated rows: a reservation with no roll record has no class; a
house with a roll record on restricted land, and a lot with no roll
record but little open space, keep theirs.
"""

import pandas as pd

from openplaces.core.schema import AdminId
from openplaces.io.curator import CurateState
from openplaces.io.curator.land_use import classify_land_use
from openplaces.recipe import apply_recipe_patches, get_recipe_by_id

PARCEL = 'US_parcel-openplaces-2026'


def _steps(admin):
    recipe, _ = apply_recipe_patches(get_recipe_by_id(PARCEL), AdminId(admin))
    return recipe['pipeline']


def _classify(steps):
    return next(s for s in steps if s['step'] == 'classify_land_use')


def _open_space_group(step):
    return next(
        g
        for g in step.get('unread_where') or []
        if any(i.get('column') == 'protected_open_space_share' for i in g)
    )


def test_rule_is_read_by_the_decider_after_the_open_space_merge_in_ma_only():
    steps = _steps('US-MA-STM')
    names = [s['step'] for s in steps]
    decider = steps.index(_classify(steps))
    assert decider > names.index('merge_enrichments')
    assert _open_space_group(steps[decider])
    other = _classify(_steps('US-NC-NHA'))
    assert not other.get('unread_where')


def test_open_space_without_a_roll_record_has_no_class():
    step = _classify(_steps('US-MA-STM'))
    curated = pd.DataFrame(
        {
            'tax_class_text': ['single family'] * 3,
            'property_source': ['none', 'massgis', 'none'],
            'protected_open_space_share': [0.84, 0.95, 0.10],
            'polygon_type': ['FEE'] * 3,
        },
        index=pd.Index(['reservation', 'restricted_house', 'small_share'], name='id'),
    )
    state = CurateState(
        recipe=get_recipe_by_id(PARCEL),
        entity_recipe=None,
        admin_id=AdminId('US-MA-STM'),
        verbose=False,
        timer=None,
        curated=curated,
    )
    params = {k: v for k, v in step.items() if k not in ('step', 'enabled')}
    out = classify_land_use(state, **params).curated['land_use_class']
    assert pd.isna(out['reservation'])
    assert out['restricted_house'] == 'Single-Family'
    assert out['small_share'] == 'Single-Family'
