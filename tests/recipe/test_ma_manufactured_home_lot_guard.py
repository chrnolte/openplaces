"""Manufactured Home only where a source states it, in every state."""

import pandas as pd
import pytest

from openplaces.core.schema import AdminId
from openplaces.io.curator import CurateState
from openplaces.io.curator.reconcilers import resolve_by_vote
from openplaces.recipe import apply_recipe_patches, get_recipe_by_id

RID = 'US_building-openplaces-2026'
GUARD = 'manufactured_home_stated_guard'
#: Units in several states, Massachusetts among them (the rule began
#: as a US-MA patch, ruling OC2 made it national).
UNITS = ['US-MA-SOM', 'US-MA-CAM', 'US-NC-NHA', 'US-TX-GAL', 'US-DC-DC']
MH = 'Manufactured Home'


def _steps(admin):
    recipe, _ = apply_recipe_patches(get_recipe_by_id(RID), AdminId(admin))
    return recipe['pipeline']


def _decider(admin):
    """The vote that decides occupancy_type (it has a base_column)."""
    deciders = [
        s
        for s in _steps(admin)
        if s['step'] == 'resolve_by_vote' and s.get('base_column')
    ]
    assert len(deciders) == 1
    return deciders[0]


def _state(frame):
    return CurateState(
        recipe={},
        entity_recipe={},
        admin_id=None,
        verbose=False,
        timer=None,
        curated=frame,
    )


@pytest.mark.parametrize('admin', UNITS)
def test_the_stated_source_guard_is_part_of_the_decider_in_every_state(admin):
    decider = _decider(admin)
    assert decider['base_column'] == 'occupancy_type_prevote'
    assert {g['source'] for g in decider['guards']} == {GUARD}
    manufactured = [d for d in decider['decisions'] if d.get('class') == MH]
    assert manufactured and 'insufficient_alone' not in manufactured[0]


def test_guard_on_fabricated_outlines():
    # The guard alone, as the decider applies it after its own vote.
    params = {'target': 'occupancy_type', 'decisions': _decider('US-MA-SOM')['guards']}
    frame = pd.DataFrame(
        {
            'occupancy_type': [MH, MH, MH, MH, MH, 'Single-Family', MH],
            'occupancy_type_source': [
                'morphology',
                'morphology+keyword_probability',
                'morphology',
                'morphology+keyword_probability+keyword',
                'nsi+no_improvement_value',
                'dwellings',
                'morphology',
            ],
            'occupancy_group_tax': [
                None,
                'Single Family',
                MH,
                'Single Family',
                None,
                None,
                'College/University',
            ],
            'priority_on_parcel': ['secondary'] + ['primary'] * 6,
            'dwelling_multiplicity': ['single'] * 7,
            'occupancy_type_prevote': [None] * 6 + ['College/University'],
        },
        index=['SHED', 'ROW_UNIT', 'MH_LOT', 'KEYWORD', 'NSI', 'HOUSE', 'COLLEGE'],
    )
    out = resolve_by_vote(_state(frame), **params).curated['occupancy_type']
    out = out.astype(str)
    assert out['SHED'] == 'Secondary'  # shape alone, secondary
    assert out['ROW_UNIT'] == 'Single-Family'  # shape and score alone
    assert out['MH_LOT'] == MH  # the roll's group states it
    assert out['KEYWORD'] == MH  # the assessor's keyword states it
    assert out['NSI'] == MH  # NSI states it
    assert out['HOUSE'] == 'Single-Family'
    assert out['COLLEGE'] == 'College/University'  # class before the vote


def _candidates():
    """Fabricated single-wide shapes: one on shape and score alone, one
    with each stating source."""
    names = ['SHAPE_ONLY', 'NSI', 'FEMA', 'KEYWORD']
    n = len(names)
    frame = pd.DataFrame(
        {
            'dwelling_multiplicity': ['single'] * n,
            'priority_on_parcel': ['primary'] * n,
            'area_m2': [70.0] * n,
            'aspect_ratio': [4.0] * n,
            'width_m': [4.3] * n,
            'p_manufactured_home': [0.9] * n,
            'occupancy_type_prevote': ['Single-Family'] * n,
            'occupancy_type_prevote_source': ['parcel'] * n,
            'occupancy_class_building_nsi': [None, MH, None, None],
            'occupancy_class_footprint_fema': [None, None, MH, None],
            'occupancy_class_tax_class_keywords': [None, None, None, MH],
            'occupancy_group_tax': [None] * n,
        },
        index=names,
    )
    return frame


@pytest.mark.parametrize('admin', UNITS)
def test_shape_alone_never_decides_and_one_stating_source_does(admin):
    params = {k: v for k, v in _decider(admin).items() if k != 'step'}
    state = resolve_by_vote(_state(_candidates()), **params)
    out = state.curated['occupancy_type'].astype(str)
    assert out['SHAPE_ONLY'] == 'Single-Family'
    assert out['NSI'] == MH
    assert out['FEMA'] == MH
    assert out['KEYWORD'] == MH
