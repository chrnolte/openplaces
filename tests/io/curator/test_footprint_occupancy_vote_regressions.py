"""Regressions for the CHEER footprint occupancy vote, on the shipped recipe.

Loads `US_building-openplaces-2026`'s own `derive_indicators` and both
`resolve_by_vote` blocks rather than hand-copied fixtures, so a recipe edit
that reintroduces one of these behaviors fails here.

Occupancy is decided in two steps -- dwelling multiplicity first, then
construction type among single-dwelling footprints -- so these tests run both
votes in order, exactly as the pipeline does.
"""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Polygon

from openplaces.io.curator import CurateState
from openplaces.io.curator.group_context import derive_group_count, derive_group_rank
from openplaces.io.curator.inferers import derive_indicators
from openplaces.io.curator.reconcilers import empty_selected_cells, resolve_by_vote
from openplaces.recipe import get_recipe_by_id
from openplaces.recipe.patches import apply_recipe_patches

RECIPE_ID = 'US_building-openplaces-2026'

# Columns a county patch may withdraw before the vote reads them.
STATEMENT_COLUMNS = ('occupancy_statement_parcel',)

# The recipe's votes, in pipeline order. n_sections gates on the occupancy
# class, so it has to run after the vote that decides it.
VOTE_TARGETS = ('dwelling_multiplicity', 'occupancy_type', 'n_sections')

# Steps between the votes that derive what the second occupancy pass
# reads from the first.
PARCEL_INDICATOR_STEPS = {
    'derive_group_count': derive_group_count,
    'derive_group_rank': derive_group_rank,
}

# Every column the votes may read. A column absent from the frame makes
# evaluate_indicator return all-False, so an indicator referencing it would
# silently never fire -- see test_every_vote_input_is_available.
DEFAULTS = {
    'occupancy_type': None,
    'tax_class_label_parcel': None,
    'tax_class_text_parcel': None,
    # The roll's structure description; most rolls publish none.
    'building_style_parcel': None,
    'occupancy_group_tax': None,
    # The roll's class as override_occupancy_by_keywords writes it before the vote.
    'occupancy_type_parcel': None,
    'occupancy_group_footprint_fema': None,
    'occupancy_type_building_nsi': None,
    'land_use_class_parcel': None,
    'land_use_class_source_parcel': None,
    'manufactured_home_community': False,
    'priority_on_parcel': 'primary',
    'p_manufactured_home': 0.0,
    # 0 is the zero-filled "Overture saw nothing here" value, so this
    # default really is no evidence; cases that want a count set one.
    'n_dwellings_overture': 0,
    'improvement_value_market_parcel': 150_000.0,
    'land_value_market_parcel': 50_000.0,
    # The parcel's own undivided values -- the denominator of the
    # manufactured-home value test, whose numerator stays the apportioned
    # `improvement_value_market_parcel` above. Defaulted equal to the apportioned
    # pair, i.e. a parcel carrying exactly one building, so a case that does
    # not care about the distinction behaves as it always did.
    'improvement_value_market_parcel_whole': 150_000.0,
    'land_value_market_parcel_whole': 50_000.0,
    # The parcel's own undivided values, which the manufactured-home value
    # test reads -- distinct from the apportioned pair above.
    'improvement_value_market_parcel_total': 150_000.0,
    'land_value_market_parcel_total': 50_000.0,
    # The footprint sits on a parcel: the absence reading of the
    # manufactured-home value test needs one. A case modelling a footprint
    # no parcel covers sets it to None.
    'parcel_id': 'p1',
    'n_stories': None,
    # Parcels under the footprint: missing unless a case sets it.
    'n_parcels_per_building': None,
    # Dwelling kinds the parcel's roll lists: missing (no roll with
    # unit types) unless a case sets them.
    'n_manufactured_home_units_parcel': None,
    'n_travel_trailers_parcel': None,
    'n_park_models_parcel': None,
    'n_residential_buildings_parcel': None,
    # A plainly non-manufactured shape unless a case overrides it.
    'length_m': 20.0,
    'width_m': 15.0,
}


@pytest.fixture(scope='module')
def recipe():
    return get_recipe_by_id(RECIPE_ID)


def _votes(recipe, target):
    return [
        s
        for s in recipe['pipeline']
        if s['step'] == 'resolve_by_vote' and s['target'] == target
    ]


def _box(lon, lat, length_m, width_m):
    """A rectangle of the given metric dimensions, in lon/lat."""
    dx = length_m / (111_320.0 * 0.82)
    dy = width_m / 110_574.0
    return Polygon([(lon, lat), (lon + dx, lat), (lon + dx, lat + dy), (lon, lat + dy)])


def _run(recipe, rows: list[dict]) -> pd.DataFrame:
    """Run derive_indicators plus both occupancy votes, in pipeline order."""
    # Mirror the production invariant between the two land-use columns:
    # wherever the parcel's land use is real vocabulary (every plain-English
    # string these fixtures use), the labeled column carries the same text,
    # and both keyword rulesets read the labeled one. Only a code-only
    # county diverges -- a test modelling one sets the labeled column to
    # None itself (see test_raw_code_does_not_fire_a_text_rule).
    rows = [
        {
            'tax_class_text_parcel': row.get('tax_class_label_parcel'),
            **row,
        }
        for row in rows
    ]
    merged = [{**DEFAULTS, **row} for row in rows]
    # And between the roll's figures and structure_value: outside a
    # county patch that derives improvement from the total, the figure
    # structure_value is apportioned from is the roll's own, so a case
    # that sets only the roll's values gets the same structure value.
    # A case modelling such a patch sets structure_value itself.
    for r in merged:
        r.setdefault('structure_value', r['improvement_value_market_parcel'])
        r.setdefault(
            'improvement_value_market_imputed_parcel_whole',
            r['improvement_value_market_parcel_whole'],
        )
        r.setdefault(
            'land_value_market_imputed_parcel_whole',
            r['land_value_market_parcel_whole'],
        )
    # Each row is its own box 0.01 degrees from the next, touching
    # nothing, unless a case draws its own outline (shared walls).
    geometry = []
    for i, r in enumerate(merged):
        box = _box(-78.0 + 0.01 * i, 35.0, r.pop('length_m'), r.pop('width_m'))
        geometry.append(r.pop('geometry', None) or box)
    frame = gpd.GeoDataFrame(merged, geometry=geometry, crs='EPSG:4326')
    frame['area_m2'] = frame.to_crs(frame.estimate_utm_crs()).area

    state = CurateState(
        recipe=recipe,
        entity_recipe={},
        admin_id=None,
        verbose=False,
        timer=None,
        curated=frame,
    )
    # Every derivation, in pipeline order (the second reads the roll's
    # class that override_occupancy_by_keywords writes, which the fixture supplies),
    # and the suppression a county patch may insert before the vote.
    for step in recipe['pipeline']:
        if step['step'] == 'derive_indicators':
            state = derive_indicators(state, step['indicators'])
        elif step['step'] == 'empty_selected_cells' and step.get('column') in (
            STATEMENT_COLUMNS
        ):
            state = empty_selected_cells(
                state, column=step['column'], indicators=step.get('indicators')
            )

    # The fixture's occupancy_type is the class the sources name, which
    # the pipeline writes into the evidence column the decider reads as
    # its base (base_column).
    curated = state.curated
    curated['occupancy_type_prevote'] = curated['occupancy_type']
    if 'occupancy_type_source' in curated:
        curated['occupancy_type_prevote_source'] = curated['occupancy_type_source']

    # The votes and the parcel indicators the second occupancy pass
    # reads, in the recipe's own order.
    for step in recipe['pipeline']:
        kwargs = {k: v for k, v in step.items() if k != 'step'}
        if step['step'] in PARCEL_INDICATOR_STEPS:
            state = PARCEL_INDICATOR_STEPS[step['step']](state, **kwargs)
        elif step['step'] == 'resolve_by_vote' and step['target'] in VOTE_TARGETS:
            state = resolve_by_vote(state, **kwargs)
    return state.curated


HEIGHT_BANDS = [
    (2, 'Low-Rise Multi-Family'),
    (3, 'Low-Rise Multi-Family'),
    (5, 'Mid-Rise Multi-Family'),
    (7, 'Mid-Rise Multi-Family'),
    (20, 'High-Rise Multi-Family'),
    (None, 'Multi-Family'),
    # A roll's half story is kept in n_stories: 3.5 is above the
    # low-rise bound, 7.5 above the mid-rise one.
    (2.5, 'Low-Rise Multi-Family'),
    (3.5, 'Mid-Rise Multi-Family'),
    (7.5, 'High-Rise Multi-Family'),
]


def _classify(recipe, rows: list[dict]) -> pd.Series:
    return _run(recipe, rows)['occupancy_type'].astype(object)


def _multiplicity(recipe, rows: list[dict]) -> pd.Series:
    return _run(recipe, rows)['dwelling_multiplicity'].astype(object)


def _referenced_columns(indicators, out):
    """Collect every column an indicator tree reads."""
    for ind in indicators:
        if ind.get('type') in ('any_of', 'all_of', 'none_of'):
            _referenced_columns(ind.get('indicators', []), out)
            continue
        if ind.get('column'):
            out.add(ind['column'])
        if ind.get('type') == 'column_greater_than':
            out.add(ind['other'])
        if ind.get('type') in ('value_share_below', 'value_share_at_least'):
            out.add(ind['value'])
            out.update(ind.get('total', []))


def test_every_vote_input_is_available(recipe):
    """No indicator may reference a column nothing provides.

    `evaluate_indicator` returns all-False for an absent column, so a typo or
    a forgotten fixture entry makes a gate silently never fire while every
    behavioral test still passes. This asserts the fixture plus the recipe's
    own derived outputs cover every column both votes read.
    """
    referenced: set[str] = set()
    for target in VOTE_TARGETS:
        for vote in _votes(recipe, target):
            for decision in vote['decisions']:
                _referenced_columns(decision.get('indicators', []), referenced)
                _referenced_columns(decision.get('require', []), referenced)
                guards = decision.get('insufficient_alone') or []
                if isinstance(guards, dict):
                    guards = [guards]
                for guard in guards:
                    if guard.get('where'):
                        _referenced_columns([guard['where']], referenced)

    derived = {
        spec['output']
        for s in recipe['pipeline']
        if s['step'] == 'derive_indicators'
        for spec in s['indicators']
    }
    # A vote also provides its own target and any base_output snapshot, which
    # later decisions in the same or a following vote may require.
    written = {'area_m2', 'geometry'}
    # Any step that declares an output column provides it too (e.g.
    # derive_group_class_share). Collected generically so a new
    # column-producing step does not have to be added here by hand.
    for step in recipe['pipeline']:
        for key in ('output', 'count_output'):
            value = step.get(key)
            if isinstance(value, str):
                written.add(value)
        # A step that maps reference columns onto the spine provides its
        # output names (the mapping's values), e.g. copy_from_curated_entity and
        # split_curated_values.
        columns = step.get('columns')
        if isinstance(columns, dict):
            written.update(str(v) for v in columns.values())
        elif isinstance(columns, list):
            written.update(str(c) for c in columns if isinstance(c, str))
    for target in VOTE_TARGETS:
        for vote in _votes(recipe, target):
            written.add(vote['target'])
            # Its provenance sidecar, which a later vote may read.
            written.add(f'{vote["target"]}_source')
            if vote.get('base_output'):
                written.add(vote['base_output'])
    provided = set(DEFAULTS) | derived | written
    assert not referenced - provided, (
        f'vote reads columns nothing provides: {sorted(referenced - provided)}'
    )


def test_two_dwellings_resolve_to_multi_then_multi_family(recipe):
    # Question 1 is answered by the dwelling count alone -- it is 92% precise
    # for multi-dwelling -- and question 2 simply carries that through.
    out = _run(recipe, [{'n_dwellings_overture': 2}])
    assert out['dwelling_multiplicity'].astype(object).iloc[0] == 'multi'
    assert out['occupancy_type'].astype(object).iloc[0] == 'Multi-Family'


_TWO_STORY_HOUSE_TWO_ADDRESSES = {
    'n_dwellings_overture': 2,
    'n_stories': 2,
    'occupancy_type_parcel': 'Single-Family',
    'land_use_class_parcel': 'Single-Family',
    'n_parcels_per_building': 1,
}


def test_two_addresses_on_a_roll_single_family_house_do_not_prove_multi(recipe):
    # plans/overture-count-multi-family-over-call.md: a corner house
    # addressed on both streets, which the stories lane of the guard
    # used to let through. The count no longer votes multi; the
    # single decision still needs its own evidence, here NSI's.
    out = _run(recipe, [_TWO_STORY_HOUSE_TWO_ADDRESSES])
    assert out['dwelling_multiplicity'].astype(object).iloc[0] != 'multi'
    nsi = {'occupancy_type_building_nsi': 'Single Family, 2 story, with basement'}
    out = _run(recipe, [{**_TWO_STORY_HOUSE_TWO_ADDRESSES, **nsi}])
    assert out['dwelling_multiplicity'].astype(object).iloc[0] == 'single'
    assert out['occupancy_type'].astype(object).iloc[0] == 'Single-Family'


@pytest.mark.parametrize(
    'context',
    [
        # A townhome row spans several parcels: CHEER's Multi-Family.
        {'n_parcels_per_building': 3},
        {'land_use_class_parcel': 'Townhome'},
        {'occupancy_type_parcel': None},
    ],
    ids=['several-parcels', 'townhome-land-use', 'roll-silent'],
)
def test_two_addresses_still_prove_multi_outside_a_one_parcel_house(recipe, context):
    out = _run(recipe, [{**_TWO_STORY_HOUSE_TWO_ADDRESSES, **context}])
    assert out['dwelling_multiplicity'].astype(object).iloc[0] == 'multi'


def test_halifax_roll_is_no_house_statement_for_the_overture_guard(recipe):
    # The Halifax patch withdraws the roll's statement on "Residential"
    # parcels, so the count decides there as it did before.
    patched, _ = apply_recipe_patches(recipe, 'US-NC-HAL')
    row = {**_TWO_STORY_HOUSE_TWO_ADDRESSES, 'tax_class_label_parcel': 'Residential'}
    out = _run(patched, [row])
    assert out['dwelling_multiplicity'].astype(object).iloc[0] == 'multi'


def test_one_dwelling_alone_resolves_to_single_family(recipe):
    # Single-family is the residual of the single-dwelling group: one
    # dwelling and no manufactured-home evidence is a site-built house.
    out = _run(recipe, [{'n_dwellings_overture': 1}])
    assert out['dwelling_multiplicity'].astype(object).iloc[0] == 'single'
    assert out['occupancy_type'].astype(object).iloc[0] == 'Single-Family'


def test_manufactured_evidence_claims_a_single_dwelling_building(recipe):
    # The separation the split buys: the same dwelling count supports both
    # classes at question 1, and question 2 is decided by a stating
    # source, with shape adding its score (ruling OC2, 2026-12-09).
    shape = {'n_dwellings_overture': 1, 'length_m': 18.0, 'width_m': 5.0}
    stated = {**shape, 'occupancy_type_building_nsi': 'Manufactured Home'}
    result = _classify(recipe, [shape, stated])
    assert result.tolist() == ['Single-Family', 'Manufactured Home']


_ROW_UNIT = {
    'n_dwellings_overture': 1,
    'p_manufactured_home': 0.9,
    'length_m': 18.0,
    'width_m': 5.0,
}


@pytest.mark.parametrize(
    ('roll', 'nsi'),
    [
        ('Single-Family', 'Single Family, 2 story, with basement'),
        # Two site-built classes that differ still agree it is not a
        # manufactured home: a roll's townhouse row as Multi-Family.
        ('Multi-Family', 'Single Family, 2 story, with basement'),
    ],
)
def test_shape_alone_cannot_overrule_a_roll_and_nsi_naming_site_built(
    recipe, roll, nsi
):
    # Maintainer's rule 2026-10-22: shape is a helper. An attached
    # row unit drawn as its own narrow outline has a single-wide's
    # shape; with the roll and NSI both naming a site-built class,
    # morphology and the shape-trained probability alone stop short.
    out = _run(
        recipe,
        [
            {
                **_ROW_UNIT,
                'occupancy_type_parcel': roll,
                'occupancy_type_building_nsi': nsi,
            }
        ],
    )
    assert out['occupancy_type'].astype(object).iloc[0] == 'Single-Family'


@pytest.mark.parametrize(
    'context',
    [
        # NSI silent.
        {'occupancy_type_parcel': 'Single-Family'},
        # Roll silent.
        {'occupancy_type_building_nsi': 'Single Family, 1 story'},
        # A zero improvement value with the roll silent.
        {
            'occupancy_type_building_nsi': 'Single Family, 1 story',
            'improvement_value_market_parcel': 0.0,
        },
        # Nobody speaks.
        {},
    ],
    ids=['nsi-silent', 'roll-silent', 'no-value-roll-silent', 'all-silent'],
)
def test_shape_never_decides_without_a_stating_source(recipe, context):
    # Ruling OC2 (2026-12-09): shape, its probability and a missing
    # value add score but the class stands only where a source states it.
    out = _run(recipe, [{**_ROW_UNIT, **context}])
    assert out['occupancy_type'].astype(object).iloc[0] == 'Single-Family'


def test_shape_adds_its_weight_beside_a_stating_source(recipe):
    context = {
        'occupancy_type_parcel': 'Single-Family',
        'occupancy_type_building_nsi': 'Single Family, 1 story',
        'occupancy_group_footprint_fema': 'Manufactured Home',
    }
    out = _run(recipe, [{**_ROW_UNIT, **context}])
    assert out['occupancy_type'].astype(object).iloc[0] == 'Manufactured Home'


_SITE_BUILT_NO_VALUE = {
    **_ROW_UNIT,
    'occupancy_type_parcel': 'Single-Family',
    'occupancy_type_building_nsi': 'Single Family, 1 story',
    'improvement_value_market_parcel': 0.0,
    'tax_class_label_parcel': 'Residential',
}


def test_a_zero_value_is_no_partner_where_roll_and_nsi_name_site_built(recipe):
    # Maintainer, 2026-11-01 (plans/zero-structure-value-reasons.md,
    # part C): a roll that values no building says nothing about its
    # kind, so shape and a zero value together still stop short.
    out = _run(recipe, [_SITE_BUILT_NO_VALUE])
    assert out['occupancy_type'].astype(object).iloc[0] == 'Single-Family'


def test_halifax_shape_and_a_zero_value_do_not_decide_either(recipe):
    # Halifax's patch withdraws its "Residential" statement from the
    # overture_count house guard. Shape and a zero value state nothing
    # there either (ruling OC2), so the house stays Single-Family.
    patched, applied = apply_recipe_patches(recipe, 'US-NC-HAL')
    assert applied == ['US-NC-HAL_building-openplaces-2026']
    out = _run(patched, [_SITE_BUILT_NO_VALUE])
    assert out['occupancy_type'].astype(object).iloc[0] == 'Single-Family'
    # The roll's class itself is untouched for the rest of the vote.
    assert out['occupancy_type_parcel'].astype(object).iloc[0] == 'Single-Family'


def _outline(x0, y0, x1, y1, lon=-77.0, lat=36.0):
    """A rectangle from metric offsets (m) to lon/lat.

    Every corner goes through the same arithmetic, so outlines drawn
    against one another share their vertices bit for bit, as a
    rowhouse block's party walls do in a cadastre.
    """

    def point(x, y):
        return (lon + x / (111_320.0 * 0.81), lat + y / 110_574.0)

    return Polygon([point(x0, y0), point(x1, y0), point(x1, y1), point(x0, y1)])


class TestSharedWallGuard:
    """Shape and value cannot make a Manufactured Home of a wall-sharing
    outline alone (maintainer, 2026-10-24), nor since ruling OC2
    (2026-12-09) of any outline; shared_wall_m is still measured. All
    geometries fabricated."""

    # A narrow row unit drawn one per outline: 5.5 m by 15 m is aspect
    # 2.7 and 82 m2, a single-wide's shape. Its morphology score is
    # 0.9 because no roll names a manufactured home (the rule score).
    ROW_UNIT = {'n_dwellings_overture': 1, 'p_manufactured_home': 0.9}

    def _row(self, n, **extra):
        return [
            {
                **self.ROW_UNIT,
                'parcel_id': f'row{i}',
                'geometry': _outline(5.5 * i, 0.0, 5.5 * (i + 1), 15.0),
                **extra,
            }
            for i in range(n)
        ]

    def test_a_rowhouse_row_is_not_manufactured_on_shape_alone(self, recipe):
        # Neither the roll nor NSI speaks: no source states a
        # manufactured home, so the row stays Single-Family.
        out = _run(recipe, self._row(3))
        # The degree conversion in _outline is approximate.
        assert out['shared_wall_m'].tolist() == pytest.approx([15.0] * 3, rel=0.02)
        classes = out['occupancy_type'].astype(object).tolist()
        assert classes == ['Single-Family'] * 3
        # The same outline standing alone states nothing either.
        alone = _run(recipe, self._row(1))
        assert alone['shared_wall_m'].iloc[0] == 0.0
        assert alone['occupancy_type'].astype(object).iloc[0] == 'Single-Family'

    def test_a_parcel_without_improvement_value_is_no_partner(self, recipe):
        out = _run(
            recipe,
            self._row(
                2,
                improvement_value_market_parcel=0.0,
                improvement_value_market_parcel_whole=0.0,
            ),
        )
        assert out['occupancy_type'].astype(object).tolist() == ['Single-Family'] * 2

    def test_a_single_wide_with_a_porch_drawn_beside_it_still_is(self, recipe):
        # Home A, 20 m by 4.5 m, with a 2.5 m porch drawn on its end
        # (11 m2, under the 20 m2 partner floor); home B with a 2.8 m
        # by 8 m deck (22 m2) against its long side, a 2.8 m run. NSI
        # states both homes.
        home = {
            'n_dwellings_overture': 1,
            'occupancy_type_building_nsi': 'Manufactured Home',
        }
        porch = {'priority_on_parcel': 'secondary'}
        out = _run(
            recipe,
            [
                {**home, 'parcel_id': 'a', 'geometry': _outline(0, 0, 20, 4.5)},
                {**porch, 'parcel_id': 'a', 'geometry': _outline(20, 0, 22.5, 4.5)},
                {**home, 'parcel_id': 'b', 'geometry': _outline(0, 50, 20, 54.5)},
                {**porch, 'parcel_id': 'b', 'geometry': _outline(5, 54.5, 7.8, 62.5)},
            ],
        )
        walls = out['shared_wall_m'].tolist()
        assert walls[0] == 0.0
        assert walls[2] == pytest.approx(2.8, rel=0.02)
        classes = out['occupancy_type'].astype(object).tolist()
        assert classes[0] == 'Manufactured Home'
        assert classes[2] == 'Manufactured Home'

    @pytest.mark.parametrize(
        'partner',
        [
            {'occupancy_type_building_nsi': 'Manufactured Home'},
            {'occupancy_group_footprint_fema': 'Manufactured Home'},
            {'tax_class_label_parcel': 'MOBILE HOME'},
        ],
        ids=['nsi', 'fema', 'roll-keyword'],
    )
    def test_a_wall_sharing_home_a_source_names_stays(self, recipe, partner):
        out = _run(recipe, self._row(2, **partner))
        assert (out['shared_wall_m'] >= 3).all()
        assert (
            out['occupancy_type'].astype(object).tolist() == ['Manufactured Home'] * 2
        )


def test_manufactured_home_signals_also_prove_single_dwelling(recipe):
    # A manufactured home is one dwelling, so NSI/FEMA saying Manufactured
    # Home is 100% precise evidence for question 1. The flat vote threw this
    # away by treating the two classes as competitors at this stage.
    out = _run(
        recipe,
        [
            {
                'occupancy_type_building_nsi': 'Manufactured Home',
                'occupancy_group_footprint_fema': 'Manufactured Home',
                'length_m': 18.0,
                'width_m': 5.0,
            }
        ],
    )
    assert out['dwelling_multiplicity'].astype(object).iloc[0] == 'single'
    assert out['occupancy_type'].astype(object).iloc[0] == 'Manufactured Home'


def test_elongation_alone_does_not_score_without_a_small_area(recipe):
    # A 60m x 12m warehouse is elongated but far too large; both halves of
    # the shape signal must hold together to count at all.
    result = _classify(
        recipe, [{'n_dwellings_overture': 1, 'length_m': 60.0, 'width_m': 12.0}]
    )
    assert result.iloc[0] != 'Manufactured Home'


def test_minimum_area_floor_applies_to_every_route_to_the_class(recipe):
    # Overwhelming manufactured-home evidence on a 10 m2 footprint. The
    # `require` floor vetoes the decision outright.
    result = _classify(
        recipe,
        [
            {
                'n_dwellings_overture': 1,
                'tax_class_label_parcel': 'MANUFACTURED HOME',
                'occupancy_group_footprint_fema': 'Manufactured Home',
                'occupancy_type_building_nsi': 'Manufactured Home',
                'p_manufactured_home': 0.99,
                'length_m': 5.0,
                'width_m': 2.0,
            }
        ],
    )
    assert result.iloc[0] != 'Manufactured Home'


def test_accessory_structures_resolve_to_secondary(recipe):
    # Without the priority gate the single-family residual would relabel
    # every shed on a single-dwelling parcel as a house.
    result = _classify(
        recipe,
        [{'n_dwellings_overture': 1, 'priority_on_parcel': 'secondary'}],
    )
    assert result.iloc[0] == 'Secondary'


def test_habitable_home_in_a_community_outscores_the_secondary_residual(recipe):
    # A manufactured-home community's own dwellings are frequently marked
    # non-primary on their parcel. They are homes, not accessory structures,
    # so the paired community/size indicator has to beat Secondary -- this is
    # the carve-out that used to be a special case inside
    # classify_occupancy_by_source_vote.
    result = _classify(
        recipe,
        [
            {
                'n_dwellings_overture': 1,
                'priority_on_parcel': 'secondary',
                'manufactured_home_community': True,
                'occupancy_type_building_nsi': 'Manufactured Home',
                'length_m': 18.0,
                'width_m': 5.0,
            }
        ],
    )
    assert result.iloc[0] == 'Manufactured Home'


def test_a_shed_in_a_community_stays_secondary(recipe):
    # The mirror, and the reason the size half of the pair exists: a small
    # structure on the same community parcel is still a shed.
    result = _classify(
        recipe,
        [
            {
                'n_dwellings_overture': 1,
                'priority_on_parcel': 'secondary',
                'manufactured_home_community': True,
                'length_m': 4.0,
                'width_m': 3.0,
            }
        ],
    )
    assert result.iloc[0] == 'Secondary'


def test_park_signal_counts_only_on_the_rule_route(recipe):
    # land_use_class_parcel == 'Manufactured Home Park' is trustworthy only
    # where the parcel lane's own vote assigned it (that route carries a hard
    # footprint-count require). A reconcile_land_use fill is an NSI/FEMA
    # re-vote and must not score.
    rule = _classify(
        recipe,
        [
            {
                'n_dwellings_overture': 1,
                'land_use_class_parcel': 'Manufactured Home Park',
                'land_use_class_source_parcel': 'rule',
                'p_manufactured_home': 0.8,
            }
        ],
    )
    filled = _classify(
        recipe,
        [
            {
                'n_dwellings_overture': 1,
                'land_use_class_parcel': 'Manufactured Home Park',
                'land_use_class_source_parcel': 'nsi/fema',
                'p_manufactured_home': 0.8,
            }
        ],
    )
    assert rule.iloc[0] == 'Manufactured Home'
    assert filled.iloc[0] != 'Manufactured Home'


def test_zero_evidence_footprint_falls_through_unclassified(recipe):
    # No dwelling count, no source agreeing on anything: question 1 has no
    # answer, so both gated decisions are vetoed and the incoming value
    # stands.
    result = _classify(recipe, [{'occupancy_type': None}])
    assert pd.isna(result.iloc[0])


@pytest.mark.parametrize(('n_stories', 'expected'), HEIGHT_BANDS)
def test_height_bands_reproduce_the_retired_cascade(recipe, n_stories, expected):
    """The band vote must match refine_occupancy_height's cascade exactly.

    Three overlapping upper bounds plus earliest-listed-wins is a cascade:
    two stories satisfies both the 3 and the 7 bound and takes Low-Rise. A
    missing story count satisfies none, so no decision is eligible and the
    plain Multi-Family class survives.
    """
    frame = _run(recipe, [{'n_dwellings_overture': 4, 'n_stories': n_stories}])
    assert frame['occupancy_type'].astype(object).iloc[0] == expected
    # The pre-refinement class is preserved for provenance.
    assert frame['occupancy_type_base'].astype(object).iloc[0] == 'Multi-Family'


def test_condominium_parcel_class_is_never_read(recipe):
    """Condominium describes tenure, not structure.

    Measured on ground truth it splits 35/36/29 across the three classes,
    because near-zero land value covers condo buildings, detached condos and
    manufactured homes on leased pads alike. It must not appear in any
    indicator -- and since the predicate vocabulary has no negation,
    exclusion is only expressible by omission, which is easy to undo by
    accident.
    """
    values: list = []
    for target in VOTE_TARGETS:
        for vote in _votes(recipe, target):
            for decision in vote['decisions']:
                for group in (
                    decision.get('indicators', []),
                    decision.get('require', []),
                ):
                    for ind in group:
                        nested = ind.get('indicators', []) or [ind]
                        for sub in nested:
                            if sub.get('value') is not None:
                                values.append(sub['value'])
                            values.extend(sub.get('values', []) or [])
    assert 'Condominium' not in values


def test_residuals_do_not_overwrite_a_nonresidential_base(recipe):
    """A positively non-residential base class survives both residuals.

    Permits confirmed ~2,650 New Hanover footprints (churches, retail,
    warehouses) that the Single-Family residual had claimed; the
    occupancy_type_prevote gate stops the overwrite while a missing base
    still resolves normally (one-dwelling residual case above).
    """
    out = _run(
        recipe,
        [
            {'occupancy_type': 'Retail', 'n_dwellings_overture': 1},
            {
                'occupancy_type': 'Commercial',
                'n_dwellings_overture': 2,
                'tax_class_label_parcel': 'APARTMENTS',
            },
        ],
    )
    got = out['occupancy_type'].astype(object)
    assert got.iloc[0] == 'Retail'
    assert got.iloc[1] == 'Commercial'


def test_nsi_and_fema_agreement_alone_cannot_prove_multi(recipe):
    """The NSI/FEMA pair pools to one corroborating vote, not two.

    The two sources are near-copies (97.5% identical), so their agreement
    must not reach the multi decision's min_score by itself -- that is
    what flipped true single-family homes wherever FEMA coverage is
    complete. With a dwelling count of one, the row resolves single.
    """
    out = _run(
        recipe,
        [
            {
                'occupancy_type_building_nsi': 'Multi-Family, 2 units',
                'occupancy_group_footprint_fema': 'Multi-Family',
                'n_dwellings_overture': 1,
            }
        ],
    )
    assert out['dwelling_multiplicity'].astype(object).iloc[0] == 'single'
    assert out['occupancy_type'].astype(object).iloc[0] == 'Single-Family'


def test_a_specific_multi_unit_claim_corroborates_the_pooled_pair(recipe):
    """NSI's 3-plus-unit claims are evidence; its duplex guess is noise.

    Measured against CHEER, 'Multi-Family, 2 units' is 35% right while
    the 3-plus-unit claims are 80-86% right -- so a specific claim earns
    the second vote that generic NSI/FEMA agreement deliberately does
    not, and the row resolves multi even with a dwelling count of one.
    """
    out = _run(
        recipe,
        [
            {
                'occupancy_type_building_nsi': 'Multi-Family, 10-19 units',
                'occupancy_group_footprint_fema': 'Multi-Family',
                'n_dwellings_overture': 1,
            }
        ],
    )
    assert out['dwelling_multiplicity'].astype(object).iloc[0] == 'multi'
    assert out['occupancy_type'].astype(object).iloc[0] == 'Multi-Family'


def test_restricted_shovels_columns_are_never_published(recipe):
    """Shovels permit evidence is restricted-use and must never be published.

    Permit-derived columns may inform curation, but the shipped recipe's
    order_columns drop list has to remove every one of them from the output
    -- including columns another branch's steps might join in. Runs the
    shipped drop list over a frame carrying the known shovels columns and
    asserts none survive.
    """
    from openplaces.io.curator.formatters import order_columns

    # The counts are named for the building in the building curate and
    # for the footprint in the curate that ships, and the footprint spine
    # carries them as evidence too: both recipes' drop lists have to
    # remove both spellings.
    restricted = [
        'occupancy_type_property_shovels',
        'occupancy_type_property_shovels_source',
        'n_permits_per_footprint',
        'n_permits_per_footprint_address',
    ]
    for shipped in (recipe, get_recipe_by_id('US_footprint-cheer-2026')):
        names = restricted
        if shipped is recipe:
            names = [c.replace('_footprint', '_building') for c in restricted]
        frame = pd.DataFrame(
            {'occupancy_type': ['Single-Family'], **{c: [1] for c in names}}
        )
        state = CurateState(
            recipe=shipped,
            entity_recipe={},
            admin_id=None,
            verbose=False,
            timer=None,
            curated=frame,
        )
        step = next(s for s in shipped['pipeline'] if s['step'] == 'order_columns')
        out = order_columns(
            state, overrides=step.get('overrides'), drop=step.get('drop')
        ).curated
        leaked = [c for c in out.columns if 'shovels' in c or 'permit' in c]
        assert not leaked, (
            f'restricted permit columns survive order_columns of '
            f'{shipped.get("entity")}: {leaked}'
        )


# Manufactured-home section count (n_sections).
#
# The assessor keyword is exact but silent in 35 of the 45 delivered
# counties; the shape lane covers all of them. These pin the four outcomes
# that matter: keyword wins over a contradicting shape, shape decides alone
# where the keyword is silent, contradictory shape decides nothing, and the
# whole question is never asked of a non-manufactured footprint.

# Reviewed keyword in parcel-occupancy-keywords.csv that classifies the
# footprint as a manufactured home while saying nothing about sections, so
# the shape lane is the only section evidence.
_MH_NO_SECTION = 'MOBILE HOME'


def _sections(recipe, rows: list[dict]) -> pd.Series:
    return _run(recipe, rows)['n_sections'].astype(object)


def test_section_keyword_outranks_a_contradicting_shape(recipe):
    """An assessor saying DOUBLE WIDE beats a single-wide silhouette.

    The keyword carries weight 2 and reaches min_score alone; both shape
    indicators point the other way and together reach only 2 for the
    single-wide decision, which loses the tie to the earlier-listed one.
    """
    out = _run(
        recipe,
        [
            {
                'tax_class_label_parcel': 'DOUBLE WIDE MOHO',
                'length_m': 20.0,
                'width_m': 4.5,
            }
        ],
    )
    assert out['occupancy_type'].astype(object).iloc[0] == 'Manufactured Home'
    assert out['n_sections'].astype(object).iloc[0] == 2


def test_wide_unelongated_manufactured_home_is_multi_section(recipe):
    """Two ~14.5 ft boxes side by side: wide, and not elongated."""
    assert (
        _sections(
            recipe,
            [
                {
                    'tax_class_label_parcel': _MH_NO_SECTION,
                    'length_m': 18.0,
                    'width_m': 9.0,
                }
            ],
        ).iloc[0]
        == 2
    )


def test_narrow_elongated_manufactured_home_is_single_wide(recipe):
    """One road-legal box: narrow, and elongated."""
    assert (
        _sections(
            recipe,
            [
                {
                    'tax_class_label_parcel': _MH_NO_SECTION,
                    'length_m': 20.0,
                    'width_m': 4.5,
                }
            ],
        ).iloc[0]
        == 1
    )


def test_contradictory_shape_records_no_section_count(recipe):
    """Narrow but not elongated: each decision scores 1, neither reaches 2.

    `preserve_base: false` leaves the count missing rather than letting one
    of the two shape tests decide on its own -- a null here means the shape
    is ambiguous, never that the home has one section.
    """
    assert pd.isna(
        _sections(
            recipe,
            [
                {
                    'tax_class_label_parcel': _MH_NO_SECTION,
                    'length_m': 12.0,
                    'width_m': 6.0,
                }
            ],
        ).iloc[0]
    )


def test_triple_wide_is_not_rounded_down_to_a_double(recipe):
    """Also pins that TRIPLE WIDE reaches the class at all.

    parcel-occupancy-keywords.csv listed SINGLE WIDE and DOUBLE WIDE but not
    TRIPLE WIDE, so before this the word alone did not even make the footprint
    a manufactured home, and the section decision could never be reached.
    """
    out = _run(
        recipe,
        [
            {
                'tax_class_label_parcel': 'TRIPLE WIDE',
                'length_m': 20.0,
                'width_m': 12.0,
            }
        ],
    )
    assert out['occupancy_type'].astype(object).iloc[0] == 'Manufactured Home'
    assert out['n_sections'].astype(object).iloc[0] == 3


def _section_rows(recipe):
    """A roll-stated double-wide, then a shape-only single-wide."""
    return _run(
        recipe,
        [
            {
                'tax_class_label_parcel': 'DOUBLE WIDE MOHO',
                'length_m': 20.0,
                'width_m': 4.5,
            },
            {
                'tax_class_label_parcel': _MH_NO_SECTION,
                'length_m': 20.0,
                'width_m': 4.5,
            },
        ],
    )


def test_section_source_says_whether_the_roll_or_the_shape_decided(recipe):
    out = _section_rows(recipe)
    tokens = out['n_sections_source'].astype(str).tolist()
    assert tokens[0].split('+')[0] == 'parcel.keyword'
    assert tokens[1] == 'shape_width+shape_aspect'


def test_a_restricted_rolls_section_count_is_withheld_and_shape_ships(recipe):
    from openplaces.io.delivery.redaction import withhold

    out = _section_rows(recipe)[['n_sections', 'n_sections_source']].copy()
    out['admin2_id'] = 'US-XX-AAA'
    # A fabricated restricted roll, reached through the curated
    # parcels the way a county roll reaches the footprints.
    roll = {
        'source_id': 'closedroll',
        'entity_type': 'property',
        'admin_id': 'US-XX-AAA',
        'attributes': ['tax_class_text_parcel'],
        'layer_source': False,
        'via_entities': ['parcel'],
        'reasons': ['redistribution restricted'],
    }

    shipped, counts = withhold(
        out,
        [roll],
        'admin2_id',
        known_sources={'closedroll'},
        supplied={'closedroll': {'US-XX-AAA'}},
    )

    assert pd.isna(shipped['n_sections'].iloc[0])
    assert shipped['n_sections_source'].iloc[0] == 'withheld'
    assert shipped['n_sections'].astype(object).iloc[1] == 1
    assert counts == {'closedroll': {'rows': 0, 'cells': 1}}


def test_site_built_house_gets_no_section_count(recipe):
    """The question is only asked of manufactured homes.

    A wide, unelongated site-built house satisfies both of the multi-section
    shape indicators; only the `require` on occupancy_type keeps it out.
    """
    out = _run(
        recipe,
        [
            {
                'tax_class_label_parcel': 'SINGLE FAMILY',
                'n_dwellings_overture': 1,
                'length_m': 18.0,
                'width_m': 9.0,
            }
        ],
    )
    assert out['occupancy_type'].astype(object).iloc[0] == 'Single-Family'
    assert pd.isna(out['n_sections'].astype(object).iloc[0])


def test_single_family_keyword_reads_a_dropped_l(recipe):
    """A county vocabulary spelling SINGE FAMILY still names the class.

    One eastern NC county's land-use text reads 'SINGE FAMILY
    RESIDENTIAL' throughout. Its only other Single-Family word came from
    an address-type list that was removed at ingest (2026-09-16), after
    which 1,084 permit-confirmed houses fell to NSI's Agricultural class.
    """
    label = 'RURAL HOME SITE -  SINGE FAMILY RESIDENTIAL'
    out = _run(
        recipe,
        [
            {
                'tax_class_label_parcel': label,
                'tax_class_text_parcel': label,
                'n_dwellings_overture': 1,
                'length_m': 15.0,
                'width_m': 12.0,
            }
        ],
    )
    assert (
        out['occupancy_class_tax_class_keywords'].astype(object).iloc[0]
        == 'Single-Family'
    )
    assert out['occupancy_type'].astype(object).iloc[0] == 'Single-Family'


@pytest.mark.parametrize(
    'label',
    ['RES THREE FAMILY', 'RES 3-FAMILY', 'FOUR FAMILY', 'THREE DECKER'],
)
def test_three_family_and_decker_keywords_read_multi_family(recipe, label):
    """Counts above two and the decker name the class, as two-family does.

    The parcel vote's keyword file reads them; the footprint file
    stopped at two-family, so a three-decker's footprint had no keyword
    claim at all.
    """
    out = _run(
        recipe,
        [
            {
                'tax_class_label_parcel': label,
                'n_dwellings_overture': 3,
                'length_m': 15.0,
                'width_m': 10.0,
            }
        ],
    )
    assert (
        out['occupancy_class_tax_class_keywords'].astype(object).iloc[0]
        == 'Multi-Family'
    )


def test_a_shed_on_a_multi_family_parcel_is_secondary(recipe):
    """The parcel's keyword marks every footprint alike; a secondary
    footprint keeps Multi-Family only on its own dwelling evidence.

    Wake County NC: 94 secondary footprints of median 27 m2 on THREEFAM
    and FOURFAM parcels read Multi-Family from the parcel label alone.
    """
    out = _run(
        recipe,
        [
            # The shed: secondary, small, no dwellings of its own.
            {
                'tax_class_label_parcel': 'RES THREE FAMILY',
                'priority_on_parcel': 'secondary',
                'length_m': 6.0,
                'width_m': 4.5,
            },
            # A second building with its own dwelling points keeps the class.
            {
                'tax_class_label_parcel': 'RES THREE FAMILY',
                'priority_on_parcel': 'secondary',
                'n_dwellings_overture': 3,
                'length_m': 15.0,
                'width_m': 10.0,
            },
            # The principal building, as before.
            {
                'tax_class_label_parcel': 'RES THREE FAMILY',
                'n_dwellings_overture': 3,
                'length_m': 15.0,
                'width_m': 10.0,
            },
        ],
    )
    classes = out['occupancy_type'].astype(object).tolist()
    assert classes[0] == 'Secondary'
    assert classes[1] == 'Multi-Family'
    assert classes[2] == 'Multi-Family'


def test_an_apartment_building_without_a_dwelling_point_stays_multi_family(
    recipe,
):
    """A large secondary footprint on a multi-family parcel is a building
    of the complex, not an accessory structure.

    Galveston County TX, 2026-09-28: the first cut of the shed guard
    demoted 2,668 multi-family secondary footprints of median 239 m2 on
    parcels of median 18 footprints, apartment buildings no Overture
    point had landed on. Size keeps the class where dwelling evidence
    is missing.
    """
    out = _run(
        recipe,
        [
            # An apartment building: secondary, 360 m2, no points of its own.
            {
                'tax_class_label_parcel': 'APARTMENTS',
                'priority_on_parcel': 'secondary',
                'n_dwellings_overture': 0,
                'length_m': 30.0,
                'width_m': 12.0,
            },
            # The carport beside it stays an accessory structure.
            {
                'tax_class_label_parcel': 'APARTMENTS',
                'priority_on_parcel': 'secondary',
                'n_dwellings_overture': 0,
                'length_m': 12.0,
                'width_m': 6.0,
            },
        ],
    )
    classes = out['occupancy_type'].astype(object).tolist()
    assert classes[0] == 'Multi-Family'
    assert classes[1] == 'Secondary'


def test_raw_code_does_not_fire_a_text_rule(recipe):
    """A code-only county's land use must not match keyword patterns.

    Both keyword rulesets read tax_class_text_parcel, which
    withholds the raw-code fallback, precisely so a county whose land use
    arrives only as an uncrosswalked assessor code cannot false-match an
    English pattern -- here a fabricated code whose '(DW)' fragment would
    read as double-wide if the coalesced column fed the ruleset.
    """
    out = _run(
        recipe,
        [
            {
                'tax_class_label_parcel': '0475-MH(DW)-R',
                'tax_class_text_parcel': None,
                'occupancy_group_footprint_fema': 'Manufactured Home',
                'occupancy_type_building_nsi': 'Manufactured Home',
                'p_manufactured_home': 0.99,
                'length_m': 16.0,
                'width_m': 4.5,
            }
        ],
    )
    assert pd.isna(out['section_keyword_class'].astype(object).iloc[0])
    assert pd.isna(out['occupancy_class_tax_class_keywords'].astype(object).iloc[0])


def test_section_count_survives_the_integer_cast(recipe):
    """resolve_by_vote writes a Categorical, so the recipe casts it back.

    Without n_sections in round_to_integers the delivered column would be a
    category of '1'/'2'/'3' strings rather than a number.
    """
    from openplaces.io.curator.formatters import round_to_integers

    step = next(s for s in recipe['pipeline'] if s['step'] == 'round_to_integers')
    assert 'n_sections' in step['columns']

    out = _run(
        recipe,
        [
            {
                'tax_class_label_parcel': 'DOUBLE WIDE',
                'length_m': 18.0,
                'width_m': 9.0,
            }
        ],
    )
    state = CurateState(
        recipe=recipe,
        entity_recipe={},
        admin_id=None,
        verbose=False,
        timer=None,
        curated=out,
    )
    cast = round_to_integers(state, step['columns']).curated
    assert cast['n_sections'].dtype == 'Int64'
    assert cast['n_sections'].iloc[0] == 2


class TestManufacturedHomeValueTestBasis:
    """The value test asks a structure-level question against a parcel-level
    base, and both halves matter.

    Numerator: does *this building* carry improvement value? Denominator: out
    of how much value does the parcel hold in total? Two earlier formulations
    each got one half wrong -- apportioned values for both put the ratio on an
    inconsistent base (improvement divided by area share, land whole), and
    parcel values for both lost manufactured homes sharing a parcel with a
    site-built house, because such a parcel plainly does carry improvement
    value (measured: Manufactured Home F1 -0.0112).
    """

    # A keyword the parcel land-use ruleset resolves to Manufactured Home,
    # supplying the second point this decision's min_score of 2 needs. The
    # value indicator alone can never win, which is the point of testing it
    # alongside a corroborator rather than by itself.
    MH_KEYWORD = {'tax_class_label_parcel': 'DOUBLE WIDE MOHO'}

    def test_a_manufactured_home_beside_a_house_keeps_its_evidence(self, recipe):
        """The case parcel-level values got wrong: the parcel carries real
        improvement value (the house), but this structure's share of the
        parcel's total is negligible."""
        out = _run(
            recipe,
            [
                {
                    **self.MH_KEYWORD,
                    'n_dwellings_overture': 1,
                    # this building's apportioned share: almost nothing
                    'improvement_value_market_parcel': 500.0,
                    # the parcel as a whole: a house plus land
                    'improvement_value_market_parcel_whole': 120_000.0,
                    'land_value_market_parcel_whole': 60_000.0,
                    'land_value_market_parcel': 60_000.0,
                }
            ],
        )
        assert out['occupancy_type'].astype(object).iloc[0] == 'Manufactured Home'
        assert 'no_improvement_value' in str(
            out['occupancy_type_source'].astype(object).iloc[0]
        )

    def test_a_normally_valued_building_does_not_fire_the_test(self, recipe):
        out = _run(
            recipe,
            [
                {
                    **self.MH_KEYWORD,
                    'n_dwellings_overture': 1,
                    'improvement_value_market_parcel': 150_000.0,
                    'improvement_value_market_parcel_whole': 150_000.0,
                    'land_value_market_parcel_whole': 50_000.0,
                }
            ],
        )
        assert 'no_improvement_value' not in str(
            out['occupancy_type_source'].astype(object).iloc[0]
        )

    def test_the_denominator_is_the_parcel_not_this_building(self, recipe):
        """Identical structure-level numerator, two different parcel totals:
        the ratio has to follow the parcel's total. That is what makes the
        base consistent, and it is exactly what reading the apportioned
        `land_value_market_parcel` could not guarantee."""
        shared = {
            **self.MH_KEYWORD,
            'n_dwellings_overture': 1,
            'improvement_value_market_parcel': 3_000.0,
            'land_value_market_parcel': 50_000.0,
            'improvement_value_market_parcel_whole': 3_000.0,
        }
        # 3,000 / 53,000 = 5.7%, above the 2.5% cutoff
        small = _run(recipe, [{**shared, 'land_value_market_parcel_whole': 50_000.0}])
        # 3,000 / 5,003,000 = 0.06%, below it
        big = _run(recipe, [{**shared, 'land_value_market_parcel_whole': 5_000_000.0}])

        assert 'no_improvement_value' not in str(
            small['occupancy_type_source'].astype(object).iloc[0]
        )
        assert 'no_improvement_value' in str(
            big['occupancy_type_source'].astype(object).iloc[0]
        )


class TestNoImprovementValueFollowsStructureValue:
    """A county patch that derives improvement from the total leaves the
    roll's figure at 0 and fills structure_value (Northampton NC). The
    signal reads structure_value there, and the roll's 0 only where
    structure_value is missing (maintainer's ruling, 2026-11-14)."""

    NSI_MH = {
        'occupancy_type_building_nsi': 'Manufactured Home',
        'n_dwellings_overture': 1,
    }

    def test_a_derived_structure_value_silences_the_rolls_zero(self, recipe):
        out = _run(
            recipe,
            [
                {
                    **self.NSI_MH,
                    'improvement_value_market_parcel': 0.0,
                    'improvement_value_market_parcel_whole': 0.0,
                    'land_value_market_parcel_whole': 20_000.0,
                    'structure_value': 64_000.0,
                    'improvement_value_market_imputed_parcel_whole': 64_000.0,
                    'land_value_market_imputed_parcel_whole': 20_000.0,
                }
            ],
        )
        assert 'no_improvement_value' not in str(
            out['occupancy_type_source'].astype(object).iloc[0]
        )

    def test_without_a_structure_value_the_rolls_zero_still_counts(self, recipe):
        out = _run(
            recipe,
            [
                {
                    **self.NSI_MH,
                    'improvement_value_market_parcel': 0.0,
                    'improvement_value_market_parcel_whole': 0.0,
                    'land_value_market_parcel_whole': 0.0,
                    'structure_value': None,
                    'improvement_value_market_imputed_parcel_whole': None,
                    'land_value_market_imputed_parcel_whole': None,
                }
            ],
        )
        assert 'no_improvement_value' in str(
            out['occupancy_type_source'].astype(object).iloc[0]
        )


class TestNoImprovementValueWithoutAParcelTotal:
    """The absence reading: a zero improvement value counts on a parcel the
    assessor never valued, while a zero or missing total still yields no
    share (the Sampson County protection, 1f59d42).

    Eleven surveyed manufactured homes (Beaufort 8, Halifax 3) sat on
    parcels with a zero or missing whole-parcel total and lost this
    evidence when the share reading alone stopped matching there; NSI or
    FEMA alone then fell short of min_score and they shipped Single-Family.
    """

    NSI_MH = {
        'occupancy_type_building_nsi': 'Manufactured Home',
        'n_dwellings_overture': 1,
    }

    @pytest.mark.parametrize('whole', [None, 0.0])
    def test_zero_value_on_an_unvalued_parcel_is_evidence(self, recipe, whole):
        out = _run(
            recipe,
            [
                {
                    **self.NSI_MH,
                    'improvement_value_market_parcel': 0.0,
                    'improvement_value_market_parcel_whole': whole,
                    'land_value_market_parcel_whole': whole,
                }
            ],
        )
        assert out['occupancy_type'].astype(object).iloc[0] == 'Manufactured Home'
        assert 'no_improvement_value' in str(
            out['occupancy_type_source'].astype(object).iloc[0]
        )

    def test_a_missing_value_on_an_unvalued_parcel_is_not(self, recipe):
        out = _run(
            recipe,
            [
                {
                    **self.NSI_MH,
                    'improvement_value_market_parcel': None,
                    'improvement_value_market_parcel_whole': None,
                    'land_value_market_parcel_whole': None,
                }
            ],
        )
        assert 'no_improvement_value' not in str(
            out['occupancy_type_source'].astype(object).iloc[0]
        )

    def test_a_zero_without_a_parcel_is_not(self, recipe):
        out = _run(
            recipe,
            [
                {
                    **self.NSI_MH,
                    'parcel_id': None,
                    'improvement_value_market_parcel': 0.0,
                    'improvement_value_market_parcel_whole': None,
                    'land_value_market_parcel_whole': None,
                }
            ],
        )
        assert 'no_improvement_value' not in str(
            out['occupancy_type_source'].astype(object).iloc[0]
        )


class TestSecondaryFootprintsAreNotManufacturedByValueAlone:
    """An accessory building must never be called a manufactured home just
    because it was allocated no improvement value.

    Apportionment *masks* `improvement_value_market_parcel` on secondary entities
    (a shed is not credited with a share of the house's assessed value), so
    a secondary footprint's value indicator reads missing rather than zero.
    Were it ever to read zero -- a zero-fill added upstream, or a source
    that genuinely records 0 -- `include_zero` would fire it, and the only
    thing standing between that and a misclassification is that the
    indicator carries weight 1 against a `min_score` of 2.

    Measured on the ten surveyed counties: of 24,881 secondary footprints
    classified Manufactured Home, the value test contributed to 957 and was
    the sole evidence for **none**. These tests keep it that way.
    """

    def test_a_secondary_footprint_with_zero_value_is_not_manufactured(self, recipe):
        out = _run(
            recipe,
            [
                {
                    'n_dwellings_overture': 1,
                    'priority_on_parcel': 'secondary',
                    # the shape the mask would otherwise leave behind
                    'improvement_value_market_parcel': 0.0,
                    'improvement_value_market_parcel_whole': 120_000.0,
                    'land_value_market_parcel_whole': 60_000.0,
                }
            ],
        )
        assert out['occupancy_type'].astype(object).iloc[0] == 'Secondary'

    def test_a_missing_value_does_not_fire_the_indicator(self, recipe):
        """The production shape: apportionment masks the column outright."""
        out = _run(
            recipe,
            [
                {
                    'n_dwellings_overture': 1,
                    'priority_on_parcel': 'secondary',
                    'improvement_value_market_parcel': None,
                    'improvement_value_market_parcel_whole': 120_000.0,
                    'land_value_market_parcel_whole': 60_000.0,
                }
            ],
        )
        assert out['occupancy_type'].astype(object).iloc[0] == 'Secondary'
        assert 'no_improvement_value' not in str(
            out['occupancy_type_source'].astype(object).iloc[0]
        )

    def test_the_value_indicator_can_never_win_on_its_own(self, recipe):
        """Structural, not incidental: weight 1 against min_score 2. A future
        edit raising that weight, or lowering the threshold, breaks the
        guarantee -- which is what this asserts against."""
        vote = next(
            v
            for v in _votes(recipe, 'occupancy_type')
            if any(d['class'] == 'Manufactured Home' for d in v['decisions'])
        )
        mh = next(d for d in vote['decisions'] if d['class'] == 'Manufactured Home')
        value_ind = next(
            i for i in mh['indicators'] if i.get('label') == 'no_improvement_value'
        )
        assert float(value_ind.get('weight', 1)) < float(mh['min_score']), (
            'the no-improvement-value indicator can now satisfy the '
            'manufactured-home decision by itself; a secondary footprint '
            'allocated no value would be reclassified on that alone'
        )


# A site-built house: overture sees one dwelling, the shape is not
# elongated.
_HOUSE = {'n_dwellings_overture': 1, 'length_m': 15.0, 'width_m': 12.0}
# A keyword-labeled mobile-home parcel's home: large and elongated.
_KEYWORD_HOME = {
    'tax_class_label_parcel': 'MOBILE HOME',
    'length_m': 20.0,
    'width_m': 4.5,
}


def _cls(out, i):
    return out['occupancy_type'].astype(object).iloc[i]


def _src(out, i):
    return str(out['occupancy_type_source'].astype(object).iloc[i])


class TestSecondPassOnSmallSecondaryManufacturedHomes:
    """The two-pass rule of the travel-trailer plan's proposed rule.

    Every parcel in a case is its own `parcel_id`, so the groupby the
    pass reads sees exactly the footprints the case lists.
    """

    @pytest.mark.parametrize(('length_m', 'width_m'), [(10.0, 3.5), (12.0, 4.0)])
    def test_a_shape_only_secondary_is_secondary_at_any_size(
        self, recipe, length_m, width_m
    ):
        # Ruling OC2 (2026-12-09): no source states a manufactured home
        # here, so the decider's stated-source guard makes it Secondary
        # before the second pass reads it, under 40 m2 or not.
        out = _run(
            recipe,
            [
                {**_HOUSE, 'parcel_id': 'a'},
                {
                    'parcel_id': 'a',
                    'priority_on_parcel': 'secondary',
                    'n_dwellings_overture': 1,
                    'length_m': length_m,
                    'width_m': width_m,
                },
            ],
        )
        assert _cls(out, 0) == 'Single-Family'
        assert _cls(out, 1) == 'Secondary'
        assert 'imputed' not in _src(out, 1)

    def test_label_path_needs_a_primary_manufactured_home(self, recipe):
        out = _run(
            recipe,
            [
                # A keyword parcel with a primary home and a small shed.
                {**_KEYWORD_HOME, 'parcel_id': 'a'},
                {
                    'parcel_id': 'a',
                    'priority_on_parcel': 'secondary',
                    'tax_class_label_parcel': 'MOBILE HOME',
                    'length_m': 6.0,
                    'width_m': 5.0,
                },
                # The same shed on a keyword parcel with no primary.
                {
                    'parcel_id': 'b',
                    'priority_on_parcel': 'secondary',
                    'tax_class_label_parcel': 'MOBILE HOME',
                    'length_m': 6.0,
                    'width_m': 5.0,
                },
            ],
        )
        assert _cls(out, 0) == 'Manufactured Home'
        assert _cls(out, 1) == 'Secondary'
        assert _src(out, 1) == 'priority+primary_manufactured_home'
        assert _cls(out, 2) == 'Manufactured Home'

    def test_label_path_cap_is_55_only_with_a_unit_count(self, recipe):
        shed_45 = {
            'priority_on_parcel': 'secondary',
            'tax_class_label_parcel': 'MOBILE HOME',
            'length_m': 9.0,
            'width_m': 5.0,
        }
        out = _run(
            recipe,
            [
                {**_KEYWORD_HOME, 'parcel_id': 'a'},
                {**shed_45, 'parcel_id': 'a'},
                {
                    **_KEYWORD_HOME,
                    'parcel_id': 'b',
                    'n_manufactured_home_units_parcel': 1,
                },
                {**shed_45, 'parcel_id': 'b', 'n_manufactured_home_units_parcel': 1},
            ],
        )
        assert _cls(out, 1) == 'Manufactured Home'
        assert _cls(out, 3) == 'Secondary'

    def test_record_keeps_as_many_homes_as_it_lists(self, recipe):
        shed_30 = {
            'priority_on_parcel': 'secondary',
            'tax_class_label_parcel': 'MOBILE HOME',
            'length_m': 6.0,
            'width_m': 5.0,
        }
        out = _run(
            recipe,
            [
                {
                    **_KEYWORD_HOME,
                    'parcel_id': 'a',
                    'n_manufactured_home_units_parcel': 2,
                },
                {**shed_30, 'parcel_id': 'a', 'n_manufactured_home_units_parcel': 2},
                {
                    **_KEYWORD_HOME,
                    'parcel_id': 'b',
                    'n_manufactured_home_units_parcel': 0,
                },
                {**shed_30, 'parcel_id': 'b', 'n_manufactured_home_units_parcel': 0},
            ],
        )
        # Rank 2 of a record listing two homes stays.
        assert _cls(out, 1) == 'Manufactured Home'
        # A record listing buildings but no mobile home keeps none.
        assert _cls(out, 3) == 'Secondary'

    def test_a_unit_count_alone_does_not_keep_a_shape_only_home(self, recipe):
        # The roll's count of manufactured homes on the lot is not one
        # of the stating sources of ruling OC2 (group, keyword, NSI,
        # FEMA, park, community), so shape beside it does not decide.
        out = _run(
            recipe,
            [
                {**_HOUSE, 'parcel_id': 'a', 'n_manufactured_home_units_parcel': 1},
                {
                    'parcel_id': 'a',
                    'priority_on_parcel': 'secondary',
                    'n_dwellings_overture': 1,
                    'n_manufactured_home_units_parcel': 1,
                    'length_m': 10.0,
                    'width_m': 3.5,
                },
            ],
        )
        assert _cls(out, 1) == 'Secondary'

    def test_nsi_on_the_structure_never_flips(self, recipe):
        out = _run(
            recipe,
            [
                {**_HOUSE, 'parcel_id': 'a'},
                {
                    'parcel_id': 'a',
                    'priority_on_parcel': 'secondary',
                    'n_dwellings_overture': 1,
                    'occupancy_type_building_nsi': 'Manufactured Home',
                    'length_m': 10.0,
                    'width_m': 3.5,
                },
            ],
        )
        assert _cls(out, 1) == 'Manufactured Home'
        assert 'nsi' in _src(out, 1).split('+')

    def test_a_primary_is_never_changed(self, recipe):
        out = _run(
            recipe,
            [
                {
                    'parcel_id': 'a',
                    'n_dwellings_overture': 1,
                    'occupancy_type_building_nsi': 'Manufactured Home',
                    'length_m': 10.0,
                    'width_m': 3.5,
                }
            ],
        )
        assert _cls(out, 0) == 'Manufactured Home'


class TestRvDwelling:
    """The RV Dwelling decision of the travel-trailer plan, 5.3."""

    _ONE_TRAILER = {
        'n_travel_trailers_parcel': 1,
        'n_park_models_parcel': 0,
        'n_residential_buildings_parcel': 1,
    }

    def test_roll_class_names_the_primary_on_a_one_trailer_lot(self, recipe):
        out = _run(
            recipe,
            [
                {
                    **self._ONE_TRAILER,
                    'parcel_id': 'a',
                    'length_m': 12.0,
                    'width_m': 8.0,
                },
                {
                    **self._ONE_TRAILER,
                    'parcel_id': 'a',
                    'priority_on_parcel': 'secondary',
                    'length_m': 5.0,
                    'width_m': 4.0,
                },
            ],
        )
        assert _cls(out, 0) == 'RV Dwelling'
        assert _src(out, 0) == 'roll_class'
        assert _cls(out, 1) == 'Secondary'

    def test_roll_class_needs_a_one_unit_parcel(self, recipe):
        out = _run(
            recipe,
            [
                {
                    **self._ONE_TRAILER,
                    'n_residential_buildings_parcel': 2,
                    'parcel_id': 'a',
                    'length_m': 12.0,
                    'width_m': 8.0,
                }
            ],
        )
        assert _cls(out, 0) != 'RV Dwelling'

    def test_rv_park_pairs_with_a_unit_sized_footprint(self, recipe):
        park = {
            'parcel_id': 'a',
            'land_use_class_parcel': 'RV Park',
            'land_use_class_source_parcel': 'rule',
            'priority_on_parcel': 'secondary',
        }
        out = _run(
            recipe,
            [
                {**park, 'length_m': 9.0, 'width_m': 3.5},
                {**park, 'length_m': 10.0, 'width_m': 6.0},
                # The parcel lane's fill route is not a park claim.
                {
                    **park,
                    'parcel_id': 'b',
                    'land_use_class_source_parcel': 'nsi',
                    'length_m': 9.0,
                    'width_m': 3.5,
                },
            ],
        )
        assert _cls(out, 0) == 'RV Dwelling'
        assert _src(out, 0) == 'rv_park+towable_size'
        assert _cls(out, 1) == 'Secondary'
        assert _cls(out, 2) != 'RV Dwelling'

    def test_towable_size_alone_never_decides(self, recipe):
        out = _run(
            recipe,
            [
                {**_HOUSE, 'parcel_id': 'a'},
                {
                    'parcel_id': 'a',
                    'priority_on_parcel': 'secondary',
                    'n_dwellings_overture': 1,
                    'length_m': 8.0,
                    'width_m': 3.0,
                },
            ],
        )
        assert _cls(out, 1) != 'RV Dwelling'

    def test_rv_dwelling_is_a_residential_and_single_dwelling_class(self, recipe):
        assert 'RV Dwelling' in recipe['occupancy']['residential_classes']
        # Validation lives with the footprint curate that ships.
        validation = get_recipe_by_id('US_footprint-cheer-2026')['validation']
        assert 'RV Dwelling' in validation['single_dwelling_classes']
        vote = next(
            v
            for v in _votes(recipe, 'occupancy_type')
            if any(d['class'] == 'Manufactured Home' for d in v['decisions'])
        )
        order = [d['class'] for d in vote['decisions']]
        assert order.index('RV Dwelling') < order.index('Manufactured Home')


class TestMultiSectionShapeBand:
    """The double-wide band: aspect in [2.0, 2.5), area <= 220 m2, weight 1.

    Fabricated boxes: 18.2 m by 8.3 m is aspect ~2.2 and ~151 m2, a
    typical double-wide; 23.5 m by 10.7 m has the same aspect at ~251 m2.
    """

    DOUBLE_WIDE = {'length_m': 18.2, 'width_m': 8.3}
    TOO_LARGE = {'length_m': 23.5, 'width_m': 10.7}

    def test_band_plus_one_source_is_a_manufactured_home(self, recipe):
        out = _run(
            recipe,
            [
                {
                    'n_dwellings_overture': 1,
                    'occupancy_type_building_nsi': 'Manufactured Home',
                    **self.DOUBLE_WIDE,
                }
            ],
        )
        assert out['occupancy_type'].astype(object).iloc[0] == 'Manufactured Home'
        source = str(out['occupancy_type_source'].astype(object).iloc[0])
        assert source.split('+') == ['shape_band', 'nsi']
        # A double-wide's width puts it in the multi-section class.
        assert str(out['n_sections'].astype(object).iloc[0]) == '2'

    def test_band_with_no_improvement_value_alone_is_not_enough(self, recipe):
        """Permit-scored: this pairing was mostly site-built houses."""
        result = _classify(
            recipe,
            [
                {
                    'n_dwellings_overture': 1,
                    'improvement_value_market_parcel': 0.0,
                    'improvement_value_market_parcel_whole': 0.0,
                    'improvement_value_market_parcel_total': 0.0,
                    **self.DOUBLE_WIDE,
                }
            ],
        )
        assert result.iloc[0] != 'Manufactured Home'

    def test_band_alone_does_not_reach_the_threshold(self, recipe):
        result = _classify(recipe, [{'n_dwellings_overture': 1, **self.DOUBLE_WIDE}])
        assert result.iloc[0] == 'Single-Family'

    def test_band_does_not_fire_above_its_area_ceiling(self, recipe):
        result = _classify(
            recipe,
            [
                {
                    'n_dwellings_overture': 1,
                    'occupancy_type_building_nsi': 'Manufactured Home',
                    **self.TOO_LARGE,
                }
            ],
        )
        assert result.iloc[0] == 'Single-Family'

    def test_band_and_morphology_never_score_together(self, recipe):
        """Half-open at the morphology cutoff, so a value on it scores once."""
        mh = next(
            d
            for v in _votes(recipe, 'occupancy_type')
            for d in v['decisions']
            if d['class'] == 'Manufactured Home'
        )
        band = next(i for i in mh['indicators'] if i.get('label') == 'shape_band')
        morph = next(i for i in mh['indicators'] if i.get('label') == 'morphology')
        upper = next(
            i
            for i in band['indicators']
            if i['column'] == 'aspect_ratio' and i['type'] != 'numeric_at_least'
        )
        lower = next(i for i in morph['indicators'] if i['column'] == 'aspect_ratio')
        assert upper['type'] == 'numeric_below'
        assert float(upper['max']) == float(lower['min'])
        assert float(band.get('weight', 1)) < float(mh['min_score'])


class TestMultiFamilyProvenance:
    """occupancy_type_source keeps the evidence that decided Multi-Family."""

    def test_height_band_appends_to_the_deciding_evidence(self, recipe):
        out = _run(recipe, [{'n_dwellings_overture': 4, 'n_stories': 2}])
        assert out['occupancy_type'].astype(object).iloc[0] == 'Low-Rise Multi-Family'
        source = str(out['occupancy_type_source'].astype(object).iloc[0])
        assert source == 'overture_count+height_band'
        # A classification vote is never marked as an imputed value.
        assert 'imputed' not in source.split('+')

    def test_unbanded_multi_family_keeps_its_evidence_alone(self, recipe):
        out = _run(recipe, [{'n_dwellings_overture': 4, 'n_stories': None}])
        assert out['occupancy_type'].astype(object).iloc[0] == 'Multi-Family'
        source = str(out['occupancy_type_source'].astype(object).iloc[0])
        assert source == 'overture_count'

    def test_every_carried_label_is_named(self, recipe):
        out = _run(
            recipe,
            [
                {
                    'n_dwellings_overture': 1,
                    'occupancy_type_building_nsi': 'Multi-Family, 10-19 units',
                    'occupancy_group_footprint_fema': 'Multi-Family',
                    'n_stories': 3,
                }
            ],
        )
        source = str(out['occupancy_type_source'].astype(object).iloc[0])
        assert source == 'nsi_fema+nsi_units+height_band'


class TestStructureDescriptionLane:
    """The roll's dwelling style speaks where the land use is silent."""

    DUPLEX = {
        'tax_class_label_parcel': 'RESIDENTIAL PRIMARY',
        'building_style_parcel': 'Duplex/Triplex',
        'occupancy_type_building_nsi': 'Multi-Family, 2 units',
        'occupancy_group_footprint_fema': 'Multi-Family',
        'n_dwellings_overture': 1,
    }

    def test_duplex_style_with_nsi_agreement_is_multi_family(self, recipe):
        out = _run(recipe, [dict(self.DUPLEX)])
        assert out['dwelling_multiplicity'].astype(object).iloc[0] == 'multi'
        assert out['occupancy_type'].astype(object).iloc[0] == 'Multi-Family'
        source = str(out['occupancy_type_source'].astype(object).iloc[0])
        assert source.split('+')[:2] == ['assessor_keyword', 'nsi_fema']

    def test_style_is_ignored_where_the_land_use_names_a_class(self, recipe):
        row = {**self.DUPLEX, 'tax_class_label_parcel': 'SINGLE FAMILY'}
        out = _run(recipe, [row])
        assert out['occupancy_class_style_keywords'].isna().iloc[0]
        assert out['occupancy_type'].astype(object).iloc[0] == 'Single-Family'

    def test_style_alone_does_not_decide(self, recipe):
        """The keyword guard still applies: one story, one dwelling and
        NSI saying single-family keep the row single."""
        row = {
            **self.DUPLEX,
            'occupancy_type_building_nsi': 'Single Family, 1 story, no basement',
            'occupancy_group_footprint_fema': 'Single Family',
            'n_stories': 1,
        }
        result = _classify(recipe, [row])
        assert result.iloc[0] == 'Single-Family'
