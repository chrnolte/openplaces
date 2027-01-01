"""The share of a parcel in classes of a polygon layer, on synthetic geometry.

Four map units meet in a field: one prime, one of statewide
importance, one "prime if drained", and one the survey gives no class.
The step promises: a share is the area in the listed classes over the
lot's area, a class listed nowhere counts toward no column, a lot the
layer does not reach has no value, not 0, and a unit without a saved
layer gets every column, all missing.
"""

import geopandas as gpd
import pandas as pd
import pytest
import shapely

from openplaces.core.schema import AdminId
from openplaces.io.enricher import EnrichState
from openplaces.io.enricher import overlay as overlay_module
from openplaces.io.enricher.overlay import (
    class_shares,
    measure_polygon_class_shares,
    overlay_shares,
)
from openplaces.recipe import get_recipe_by_id, get_recipe_dependencies

# UTM zone 18N (meters), so the scene lies in the United States.
CRS = 'EPSG:32618'
X0, Y0 = 350_000, 3_970_000
REFERENCE = 'US_land-soil-nrcs-ssurgo'
ENRICH = 'US_parcel_land-soil-nrcs-ssurgo'
PRIME = 'All areas are prime farmland'
STATEWIDE = 'Farmland of statewide importance'
DRAINED = 'Prime farmland if drained'
COLUMNS = [
    'soil_farmland_prime_share',
    'soil_farmland_statewide_share',
    'soil_farmland_local_share',
    'soil_farmland_unique_share',
]


def _box(x0, y0, x1, y1):
    return shapely.box(X0 + x0, Y0 + y0, X0 + x1, Y0 + y1)


def _map_units():
    """Four squares of 100 m around the point (100, 100).

    The index repeats a label on purpose: a unit's file gathered from
    two survey areas carries each area's row positions.
    """
    return gpd.GeoDataFrame(
        {
            'soil_map_unit_key': ['901', '902', '903', '904'],
            'soil_farmland_class': [PRIME, STATEWIDE, DRAINED, None],
        },
        geometry=[
            _box(0, 0, 100, 100),
            _box(100, 0, 200, 100),
            _box(0, 100, 100, 200),
            _box(100, 100, 200, 200),
        ],
        index=[0, 1, 0, 1],
        crs=CRS,
    )


def _lots():
    return gpd.GeoDataFrame(
        geometry=[
            _box(10, 10, 40, 40),  # all prime
            _box(80, 10, 140, 40),  # 20 m prime, 40 m statewide
            _box(10, 110, 40, 140),  # prime if drained only
            _box(110, 110, 140, 140),  # on the unit without a class
            _box(180, 10, 220, 40),  # half on statewide, half off the layer
            _box(300, 300, 330, 330),  # off the layer
            shapely.Polygon(),  # no geometry
        ],
        index=pd.Index(['a', 'b', 'c', 'd', 'e', 'f', 'g'], name='parcel_id'),
        crs=CRS,
    )


def _state(admin_id='US-NC-TYR'):
    lots = _lots().to_crs('EPSG:4326')
    return EnrichState(
        recipe=get_recipe_by_id(ENRICH),
        entity_recipe=get_recipe_by_id('US_parcel-spine-2026'),
        admin_id=AdminId(admin_id),
        verbose=False,
        timer=None,
        spine=lots,
        evidence=pd.DataFrame(index=lots.index),
    )


def _step():
    (step,) = get_recipe_by_id(ENRICH)['pipeline']
    assert step['step'] == 'measure_polygon_class_shares'
    return {k: v for k, v in step.items() if k != 'step'}


def test_class_shares_of_the_entity_and_of_its_covered_part():
    units = _map_units().reset_index(drop=True)
    lots = _lots().geometry.iloc[:6]
    *_, pairs, own = overlay_shares(lots, units, return_pairs=True)
    groups = {'prime': [PRIME], 'any_prime': [PRIME, DRAINED], 'state': [STATEWIDE]}

    whole = class_shares(pairs, own, units['soil_farmland_class'], groups)
    covered = class_shares(pairs, own, units['soil_farmland_class'], groups, 'covered')

    assert whole.loc['a'].tolist() == pytest.approx([1, 1, 0])
    assert whole.loc['b'].tolist() == pytest.approx([20 / 60, 20 / 60, 40 / 60])
    assert whole.loc['c'].tolist() == pytest.approx([0, 1, 0])
    # A unit without a class is surveyed land in none of the groups.
    assert whole.loc['d'].tolist() == pytest.approx([0, 0, 0])
    # Half the lot lies off the layer: half of it is statewide soil,
    # all of its surveyed part is.
    assert whole.loc['e', 'state'] == pytest.approx(0.5)
    assert covered.loc['e', 'state'] == pytest.approx(1)
    assert whole.loc['f'].isna().all() and covered.loc['f'].isna().all()


def test_class_shares_refuses_an_unknown_denominator():
    empty = pd.DataFrame({'entity': [], 'ref': [], 'area': []})
    with pytest.raises(ValueError, match='share_of'):
        class_shares(empty, pd.Series(dtype=float), pd.Series(dtype=object), {}, 'x')


def test_the_recipe_counts_conditional_classes_with_their_class(monkeypatch):
    monkeypatch.setattr(overlay_module, '_load_reference', lambda *a: _map_units())
    evidence = measure_polygon_class_shares(_state(), **_step()).evidence

    assert list(evidence.columns) == COLUMNS
    prime, statewide, local, unique = (evidence[c] for c in COLUMNS)
    assert prime['a'] == pytest.approx(1, rel=1e-3)
    assert prime['b'] == pytest.approx(20 / 60, rel=1e-3)
    assert statewide['b'] == pytest.approx(40 / 60, rel=1e-3)
    # "Prime farmland if drained" counts as prime (ruling 2026-12-30).
    assert prime['c'] == pytest.approx(1, rel=1e-3)
    assert statewide['c'] == 0
    assert (evidence.loc['d'] == 0).all()
    assert statewide['e'] == pytest.approx(0.5, rel=1e-3)
    # No map unit under the lot, or no lot: no value.
    assert evidence.loc['f'].isna().all()
    assert evidence.loc['g'].isna().all()
    assert (local.dropna() == 0).all() and (unique.dropna() == 0).all()


def test_a_class_text_in_none_of_the_recipe_lists_is_refused(monkeypatch):
    units = _map_units()
    units.loc[units['soil_farmland_class'] == STATEWIDE, 'soil_farmland_class'] = (
        'Farmland of fabricated importance'
    )
    monkeypatch.setattr(overlay_module, '_load_reference', lambda *a: units)
    with pytest.raises(ValueError, match='fabricated importance'):
        measure_polygon_class_shares(_state(), **_step())

    # Without the closing list an unlisted text counts toward nothing.
    step = {k: v for k, v in _step().items() if k != 'no_share_classes'}
    evidence = measure_polygon_class_shares(_state(), **step).evidence
    assert evidence.loc['b', 'soil_farmland_statewide_share'] == 0


def test_not_prime_farmland_is_listed_and_counts_toward_nothing(monkeypatch):
    units = _map_units()
    units['soil_farmland_class'] = units['soil_farmland_class'].fillna(
        'Not prime farmland'
    )
    monkeypatch.setattr(overlay_module, '_load_reference', lambda *a: units)
    evidence = measure_polygon_class_shares(_state(), **_step()).evidence
    assert (evidence.loc['d'] == 0).all()


def test_every_text_is_in_one_list_under_the_class_it_names():
    step = _step()
    starts = {
        'soil_farmland_prime_share': (
            'All areas are prime farmland',
            'Prime farmland if ',
        ),
        'soil_farmland_statewide_share': ('Farmland of statewide importance',),
        'soil_farmland_local_share': ('Farmland of local importance',),
        'soil_farmland_unique_share': ('Farmland of unique importance',),
    }
    assert list(step['shares']) == COLUMNS
    texts = list(step['no_share_classes'])
    for column, values in step['shares'].items():
        assert all(value.startswith(starts[column]) for value in values), column
        texts += values
    assert step['no_share_classes'] == ['Not prime farmland']
    # NRCS's domain farmland_classification has 28 choices.
    assert len(texts) == len(set(texts)) == 28


def test_a_unit_without_a_saved_layer_gets_the_columns_all_missing(monkeypatch):
    monkeypatch.setattr(overlay_module, '_load_reference', lambda *a: None)
    evidence = measure_polygon_class_shares(_state(), **_step()).evidence

    assert list(evidence.columns) == COLUMNS
    assert evidence.isna().all().all()


def test_a_missing_class_column_is_an_error(monkeypatch):
    units = _map_units().drop(columns='soil_farmland_class')
    monkeypatch.setattr(overlay_module, '_load_reference', lambda *a: units)
    with pytest.raises(ValueError, match='soil_farmland_class'):
        measure_polygon_class_shares(_state(), **_step())


def test_the_step_needs_spine_geometry():
    state = _state()
    state.spine = pd.DataFrame(index=state.spine.index)
    with pytest.raises(ValueError, match='spine_geom'):
        measure_polygon_class_shares(state, **_step())


def test_the_enrich_recipe_depends_on_the_soil_ingest():
    edges = get_recipe_dependencies(get_recipe_by_id(ENRICH))
    assert REFERENCE in {edge.upstream_recipe_id for edge in edges}
