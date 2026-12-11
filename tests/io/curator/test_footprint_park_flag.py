"""A manufactured-home outline cut at its lots keeps a park flag.

An outline the harmonize stage cut at lot lines is one footprint and
several buildings, one per piece. The building curate flags parks per
lot (flag_manufactured_home_communities), so two pieces of one home on
two lots can hold different flags. The footprint curate folds the
pieces back with `columns: all`, whose rule for a registry `first`
column is `agree`: pieces that disagree left the footprint's flag
missing, and the delivery's park_flags raised MissingParkFlagError on
the one manufactured home without it. The flag is the lot's, so the
footprint takes the flag of the lot it names, its dominant piece's.
Fabricated ids and values throughout.
"""

import pandas as pd
import pytest

from openplaces.core.schema import AdminId
from openplaces.io.building_imputation import MissingParkFlagError, park_flags
from openplaces.io.curator import CurateState, aggregation
from openplaces.recipe import get_recipe_by_id

FOOTPRINT_RECIPE = 'US_footprint-cheer-2026'
MH = 'Manufactured Home'


def _fold_step(recipe_id):
    """The footprint recipe's own aggregate_from_entities arguments."""
    pipeline = get_recipe_by_id(recipe_id)['pipeline']
    (step,) = [s for s in pipeline if s['step'] == 'aggregate_from_entities']
    return {k: v for k, v in step.items() if k != 'step'}


def _state(curated):
    return CurateState(
        recipe={},
        entity_recipe={},
        admin_id=AdminId('US', 'XX', 'YY'),
        verbose=False,
        timer=None,
        curated=curated,
    )


def _fold(monkeypatch, tmp_path, buildings, footprint_of, aggregations=None):
    import openplaces.geo.link as link_module
    import openplaces.io.harmonizer.entity_links as entity_links

    links = pd.DataFrame(
        {
            'building_id': list(buildings.index),
            'footprint_id': footprint_of,
            'link_method': 'footprint_id',
            'link_source': 'footprint',
            'share': pd.Series([pd.NA] * len(buildings), dtype='Float64'),
        }
    )
    monkeypatch.setattr(
        aggregation,
        'get_entities',
        lambda recipe_id, admin_id, columns=None, missing='raise': buildings[
            [c for c in columns if c in buildings.columns]
        ],
    )
    monkeypatch.setattr(
        aggregation,
        'describe_recipe',
        lambda recipe_id, admin_id: pd.DataFrame(index=buildings.columns),
    )
    monkeypatch.setattr(
        aggregation, '_linked_recipe_id', lambda recipe_id: 'US_building-spine-2026'
    )
    monkeypatch.setattr(
        link_module,
        'get_link_owner_recipe_id',
        lambda recipe: (
            'US_building-geospine-2026'
            if recipe == 'US_building-spine-2026'
            else 'US_footprint-geospine-2026'
        ),
    )
    monkeypatch.setattr(
        link_module,
        'get_entity_link_path',
        lambda a, b, admin_id=None: tmp_path / f'{a}__{b}.parquet',
    )
    (tmp_path / 'US_building-geospine-2026__US_footprint-geospine-2026.parquet').touch()
    monkeypatch.setattr(
        entity_links,
        'read_entity_link',
        lambda path: links if path.name.startswith('US_building-geospine') else None,
    )
    curated = pd.DataFrame(
        {'admin3_id': 'US-XX-YY'},
        index=pd.Index(sorted(set(footprint_of)), name='footprint_id'),
    )
    args = _fold_step(FOOTPRINT_RECIPE)
    if aggregations is not None:
        args['aggregations'] = aggregations
    return aggregation.aggregate_from_entities(_state(curated), **args).curated


def _buildings():
    """f1: one home cut in two pieces on two lots, the larger piece on a
    park lot (p1), the smaller on a lot that is not one (p2). f2: one
    home on one park lot. f3: two pieces on two park lots."""
    return pd.DataFrame(
        {
            'occupancy_type': [MH, MH, MH, MH, MH],
            'manufactured_home_community': [True, False, True, True, True],
            'n_manufactured_homes_per_parcel': [5, 5, 9, 9, 9],
            'parcel_id': ['p1', 'p2', 'p3', 'p3', 'p4'],
            'area_m2': [60.0, 20.0, 70.0, 50.0, 30.0],
        },
        index=pd.Index(['b1', 'b2', 'b3', 'b4', 'b5'], name='building_id'),
    )


FOOTPRINT_OF = ['f1', 'f1', 'f2', 'f3', 'f3']


def test_disagreeing_pieces_left_the_flag_missing_under_agree(monkeypatch, tmp_path):
    """The failure as shipped on c04caa9f: the fold's default rule for
    the flag, agree, leaves a manufactured home without one."""
    args = _fold_step(FOOTPRINT_RECIPE)
    without = {
        k: v
        for k, v in args['aggregations'].items()
        if k != 'manufactured_home_community'
    }
    out = _fold(monkeypatch, tmp_path, _buildings(), FOOTPRINT_OF, without)
    assert out.loc['f1', 'occupancy_type'] == MH
    assert pd.isna(out.loc['f1', 'manufactured_home_community'])
    with pytest.raises(MissingParkFlagError, match='US-XX-YY: 1'):
        park_flags(out, out['occupancy_type'].eq(MH))


def test_the_footprint_takes_its_dominant_lots_flag(monkeypatch, tmp_path):
    out = _fold(monkeypatch, tmp_path, _buildings(), FOOTPRINT_OF)
    # f1's lot is its larger piece's (parcel_id: first), and so is its
    # flag; a footprint whose pieces agree keeps the shared flag.
    assert out.loc['f1', 'parcel_id'] == 'p1'
    assert out['manufactured_home_community'].tolist() == [True, True, True]
    flags = park_flags(out, out['occupancy_type'].eq(MH))
    assert flags.tolist() == [True, True, True]


def test_the_smaller_piece_on_the_park_lot_does_not_carry_it(monkeypatch, tmp_path):
    """The flag follows the lot the footprint names, not any piece."""
    buildings = _buildings()
    buildings['manufactured_home_community'] = [False, True, True, True, True]
    out = _fold(monkeypatch, tmp_path, buildings, FOOTPRINT_OF)
    assert out.loc['f1', 'parcel_id'] == 'p1'
    assert out['manufactured_home_community'].tolist() == [False, True, True]
