"""Regressions for the parcel land-use vote, run against the shipped recipe.

These load `US_parcel-openplaces-2026`'s own `derive_indicators` and
`resolve_by_vote` blocks rather than hand-copied fixtures, so a future edit to
the recipe that reintroduces one of these bugs fails here.

Each case covers a decision that used to be resolved by rule-list position
rather than by evidence.
"""

from __future__ import annotations

import pandas as pd
import pytest

from openplaces.io.curator import CurateState
from openplaces.io.curator.inferers import derive_indicators
from openplaces.io.curator.reconcilers import resolve_by_vote
from openplaces.recipe import get_recipe_by_id

RECIPE_ID = 'US_parcel-openplaces-2026'


@pytest.fixture(scope='module')
def recipe():
    return get_recipe_by_id(RECIPE_ID)


def _step(recipe, name):
    return next(s for s in recipe['pipeline'] if s['step'] == name)


def _classify(recipe, rows: list[dict]) -> pd.Series:
    """Run the recipe's real derive + vote blocks over synthetic parcels."""
    # Columns every decision may reference; absent ones would silently cast no
    # vote, which would make a test pass for the wrong reason.
    defaults = {
        'tax_class_label': None,
        'occupancy_group_tax': None,
        'occupancy_group_footprint_fema': None,
        'n_small_elongated_buildings_per_parcel': 0,
        'n_buildings_per_parcel': 0,
        'n_primary_buildings_per_parcel': 0,
        'max_parcels_per_footprint': 0,
        'max_footprint_area_m2': 100.0,
        'footprint_area_m2_in_parcel': 100.0,
        'footprint_area_m2_primary': 100.0,
        'area_ha': 1.0,
        'land_value_market': 50_000.0,
        'improvement_value_market': 150_000.0,
    }
    frame = pd.DataFrame([{**defaults, **row} for row in rows])

    state = CurateState(
        recipe=recipe,
        entity_recipe={},
        admin_id=None,
        verbose=False,
        timer=None,
        curated=frame,
    )
    derive = _step(recipe, 'derive_indicators')
    state = derive_indicators(state, derive['indicators'])

    vote = _step(recipe, 'resolve_by_vote')
    state = resolve_by_vote(
        state,
        target=vote['target'],
        decisions=vote['decisions'],
        preserve_base=vote.get('preserve_base', True),
        default_source=vote.get('default_source', 'vote'),
        flag_column=vote.get('flag_column'),
        flag_class=vote.get('flag_class'),
    )
    return state.curated['land_use_class'].astype(object)


def test_manufactured_home_without_park_scale_is_not_a_park(recipe):
    # Keyword + both group sources say manufactured home, but there is no
    # park-scale footprint evidence at all. This used to tie Manufactured
    # Home Park against Manufactured Home at score 3 and resolve to the park
    # purely because that decision is listed first.
    result = _classify(
        recipe,
        [
            {
                'tax_class_label': 'MANUFACTURED HOME',
                'occupancy_group_tax': 'Manufactured Home',
                'occupancy_group_footprint_fema': 'Manufactured Home',
                'n_small_elongated_buildings_per_parcel': 1,
            }
        ],
    )
    assert result.iloc[0] == 'Manufactured Home'


def test_park_scale_footprint_count_still_yields_a_park(recipe):
    # The mirror case: with genuine park-scale evidence the park decision
    # must still win, so the fix gates on evidence rather than disabling it.
    result = _classify(
        recipe,
        [
            {
                'tax_class_label': 'MOBILE HOME PARK',
                'occupancy_group_tax': 'Manufactured Home',
                'occupancy_group_footprint_fema': 'Manufactured Home',
                'n_small_elongated_buildings_per_parcel': 12,
            }
        ],
    )
    assert result.iloc[0] == 'Manufactured Home Park'


def test_bank_parcel_resolves_to_office_on_evidence_not_order(recipe):
    # 'BANK' matched Office's keyword while occupancy_group_tax='Bank' also sat in
    # Commercial's in_set, so both scored 1 and Office won by position.
    # Office now claims both signals and Commercial claims neither.
    result = _classify(
        recipe,
        [{'tax_class_label': 'BANK BRANCH', 'occupancy_group_tax': 'Bank'}],
    )
    assert result.iloc[0] == 'Office'


def test_hotel_parcel_still_resolves_to_commercial(recipe):
    # Proves the Office fix narrowed Commercial rather than breaking it.
    result = _classify(
        recipe,
        [{'tax_class_label': 'COMMERCIAL LODGING', 'occupancy_group_tax': 'Hotel'}],
    )
    assert result.iloc[0] == 'Commercial'


def test_retail_parcel_resolves_to_retail_not_commercial(recipe):
    result = _classify(
        recipe,
        [{'tax_class_label': 'RETAIL STORE', 'occupancy_group_tax': 'Retail'}],
    )
    assert result.iloc[0] == 'Retail'


def test_wholesale_resolves_to_industrial_matching_the_class_map(recipe):
    # occupancy_group_tax='Wholesale' used to score toward Commercial via the rule
    # vote while the land-use class map independently mapped the same raw
    # value to Industrial -- two paths contradicting each other.
    result = _classify(recipe, [{'occupancy_group_tax': 'Wholesale'}])
    assert result.iloc[0] == 'Industrial'


def test_wholesale_agrees_with_the_land_use_class_map(recipe):
    """The rule vote and the crosswalk fallback must not disagree."""
    from openplaces.io.transform import get_crosswalk

    reconcile = _step(recipe, 'reconcile_land_use')
    crosswalk = get_crosswalk({'recipe_id': reconcile['class_map_id']})
    assert crosswalk['Wholesale'] == 'Industrial'
    assert (
        _classify(recipe, [{'occupancy_group_tax': 'Wholesale'}]).iloc[0]
        == 'Industrial'
    )


def test_keyword_class_assigns_exactly_one_land_use_class(recipe):
    # The structural half of the park fix: the park pattern precedes the bare
    # manufactured-home pattern, so first-match-wins makes the ambiguous
    # double match that caused the tie impossible to express.
    state = CurateState(
        recipe=recipe,
        entity_recipe={},
        admin_id=None,
        verbose=False,
        timer=None,
        curated=pd.DataFrame(
            {
                'tax_class_label': [
                    'MOBILE HOME PARK',
                    'MANUFACTURED HOME',
                    'VACANT LAND',
                    'SOMETHING UNMAPPED',
                ]
            }
        ),
    )
    derive = _step(recipe, 'derive_indicators')
    spec = next(i for i in derive['indicators'] if i['output'] == 'keyword_class')
    out = derive_indicators(state, [spec]).curated['keyword_class']

    assert out.iloc[0] == 'Manufactured Home Park'
    assert out.iloc[1] == 'Manufactured Home'
    assert out.iloc[2] == 'Vacant'
    assert pd.isna(out.iloc[3])


def test_service_station_is_not_swept_into_rv_park(recipe):
    # The old RV pattern was an unanchored 'RV', so any label containing
    # those two letters -- 'SERVICE' among them -- matched. The ruleset
    # anchors it to a word boundary.
    state = CurateState(
        recipe=recipe,
        entity_recipe={},
        admin_id=None,
        verbose=False,
        timer=None,
        curated=pd.DataFrame({'tax_class_label': ['SERVICE STATION', 'RV PARK']}),
    )
    derive = _step(recipe, 'derive_indicators')
    spec = next(i for i in derive['indicators'] if i['output'] == 'keyword_class')
    out = derive_indicators(state, [spec]).curated['keyword_class']

    # Matches nothing at all now, rather than matching the RV pattern.
    assert pd.isna(out.iloc[0])
    assert out.iloc[1] == 'RV Park'


def _keyword_class(recipe, labels: list[str]) -> pd.Series:
    """Classify labels with the shipped keyword_class indicator alone."""
    state = CurateState(
        recipe=recipe,
        entity_recipe={},
        admin_id=None,
        verbose=False,
        timer=None,
        curated=pd.DataFrame({'tax_class_label': labels}),
    )
    derive = _step(recipe, 'derive_indicators')
    spec = next(i for i in derive['indicators'] if i['output'] == 'keyword_class')
    return derive_indicators(state, [spec]).curated['keyword_class'].astype(object)


# Fabricated labels in the shapes assessor rolls use. Each pins either a
# Multi-Family match or a rule the Multi-Family row must not displace.
MULTI_FAMILY_KEYWORD_CASES = [
    ('residential | two family', 'Multi-Family'),
    ('residential | three family', 'Multi-Family'),
    ('RES/ 2-FAMILY', 'Multi-Family'),
    ('DUPLEX', 'Multi-Family'),
    ('THREE DECKER', 'Multi-Family'),
    ('residential | apartments 4-8 units', 'Multi-Family'),
    # An apartment building taxed as commercial is still apartments.
    ('COMMERCIAL | MULTI FAMILY DWELLING', 'Multi-Family'),
    # "Family" alone is not a count: single family names no class here.
    ('residential | single family', None),
    ('MULTIPLE HOUSES ON ONE PARCEL', 'Multiple Single-Family'),
    # MULTI must qualify a dwelling, not a split-level house.
    ('SPLIT MULTI LEVEL', None),
    # Earlier rows keep precedence where the label names them.
    ('residential | condominium | TWO FAMILY', 'Condominium'),
    ('TOWNHOUSE APARTMENT', 'Townhome'),
    ('DOUBLE WIDE DUPLEX', 'Manufactured Home'),
    ('VACANT DUPLEX LOT', 'Vacant'),
    # Mixed use keeps its non-residential reading.
    ('mixed | mixed residential commercial', 'Commercial'),
    ('STORES/APT', 'Retail'),
    ('OFFICE/APTS', 'Office'),
    ('DEPARTMENT STORE', 'Retail'),
]


@pytest.mark.parametrize(('label', 'expected'), MULTI_FAMILY_KEYWORD_CASES)
def test_multi_family_keyword_row(recipe, label, expected):
    out = _keyword_class(recipe, [label])
    if expected is None:
        assert pd.isna(out.iloc[0])
    else:
        assert out.iloc[0] == expected


def test_multi_family_land_use_outvotes_a_single_family_default(recipe):
    # NSI and FEMA both model a single-family house, but the roll
    # records two families. Without the keyword decision the parcel was
    # left to reconcile_land_use, where the two models outvote the roll.
    result = _classify(
        recipe,
        [
            {
                'tax_class_label': 'residential | two family',
                'occupancy_group_tax': 'Single Family',
                'occupancy_group_footprint_fema': 'Single Family',
            }
        ],
    )
    assert result.iloc[0] == 'Multi-Family'


def test_style_asserts_multi_family_only_with_corroboration(recipe):
    # A structure description is a second reading of the same record: on
    # its own it leaves the parcel to the reconcile_land_use default,
    # and it counts once an independent source reads Multi Family.
    result = _classify(
        recipe,
        [
            {
                'tax_class_label': 'residential | other residential',
                'building_style': 'APARTMENTS',
            },
            {
                'tax_class_label': 'residential | other residential',
                'building_style': 'APARTMENTS',
                'occupancy_group_footprint_fema': 'Multi Family',
            },
        ],
    )
    assert pd.isna(result.iloc[0])
    assert result.iloc[1] == 'Multi-Family'


def test_row_house_style_does_not_override_a_multi_family_land_use(recipe):
    # A three family whose style reads ROW MIDDLE is a multi-unit row
    # house: the land use names the class, so the style is silent. The
    # same style on a single-family land use still marks a townhome.
    result = _classify(
        recipe,
        [
            {
                'tax_class_label': 'residential | three family',
                'building_style': 'ROW MIDDLE',
                'occupancy_group_tax': 'Single Family',
            },
            {
                'tax_class_label': 'residential | single family',
                'building_style': 'ROW MIDDLE',
                'occupancy_group_tax': 'Single Family',
            },
        ],
    )
    assert result.iloc[0] == 'Multi-Family'
    assert result.iloc[1] == 'Townhome'


def test_an_institutional_residence_style_outranks_an_apartments_land_use(recipe):
    # Boston files nursing homes and day-care centers as apartments and
    # names them only in the structure description. The land use alone
    # would read Multi-Family; the style vetoes that and asserts
    # Institutional. Public-housing apartments (style APARTMENTS) are
    # untouched.
    result = _classify(
        recipe,
        [
            {
                'tax_class_label': 'residential | apartments',
                'building_style': 'ELDERLY HOME',
            },
            {
                'tax_class_label': 'residential | other residential',
                'building_style': 'DAY CARE CENTER',
            },
            {
                'tax_class_label': 'residential | apartments',
                'building_style': 'APARTMENTS',
                'occupancy_group_tax': 'Government Services',
            },
        ],
    )
    assert result.iloc[0] == 'Institutional'
    assert result.iloc[1] == 'Institutional'
    assert result.iloc[2] == 'Multi-Family'


def test_manufactured_home_evidence_vetoes_a_multi_family_land_use(recipe):
    # Polk County FL codes lots holding mobile homes "multi-family less
    # than 10 units". The structure evidence reads Manufactured Home,
    # so the land-use keyword must not claim the parcel; it falls to
    # the reconcile_land_use default, as it did before the decision.
    result = _classify(
        recipe,
        [
            {
                'tax_class_label': 'residential | multi-family less than 10',
                'occupancy_group_tax': 'Manufactured Home',
            },
            {
                'tax_class_label': 'residential | multi-family less than 10',
                'occupancy_group_footprint_fema': 'Manufactured Home',
            },
            {
                'tax_class_label': 'residential | multi-family less than 10',
                'occupancy_group_tax': 'Multi Family',
            },
        ],
    )
    assert pd.isna(result.iloc[0])
    assert pd.isna(result.iloc[1])
    assert result.iloc[2] == 'Multi-Family'


# Footprint evidence that reaches the Multiple Single-Family score on
# its own: two primary outlines, none small and elongated, a FEMA
# single-family reading, and any land share.
_TWO_HOUSES_FROM_ABOVE = {
    'n_buildings_per_parcel': 2,
    'n_primary_buildings_per_parcel': 2,
    'occupancy_group_tax': 'Single Family',
    'occupancy_group_footprint_fema': 'Single Family',
}


@pytest.mark.parametrize(
    'label, expected',
    [
        ('open_space | vacant', 'Vacant'),
        ('INDUSTRIAL', 'Industrial'),
        ('COMMERCIAL | CONVENIENCE STORE', 'Retail'),
        ('Commercial | Unused Land', 'Commercial'),
    ],
)
def test_a_non_residential_land_use_vetoes_multiple_single_family(
    recipe, label, expected
):
    # The roll records no building value and names a non-residential
    # use; outlines seen from above must not make the lot a group of
    # homes. It falls to the class its land use names.
    result = _classify(
        recipe,
        [
            {
                **_TWO_HOUSES_FROM_ABOVE,
                'tax_class_label': label,
                'improvement_value_market': 0.0,
            }
        ],
    )
    assert result.iloc[0] == expected


@pytest.mark.parametrize(
    'label',
    [
        'COMMERCIAL | SINGLE FAMILY RESIDENTIAL',
        'RES RU ACR | COMMERCIAL SERVICE SHOP',
        'residential | single family',
        None,
    ],
)
def test_houses_on_a_lot_the_roll_also_calls_residential_stay_multiple(recipe, label):
    # A commercial code beside a residential one is a house on
    # commercially coded land; with no land use at all the footprints
    # still decide.
    result = _classify(recipe, [{**_TWO_HOUSES_FROM_ABOVE, 'tax_class_label': label}])
    assert result.iloc[0] == 'Multiple Single-Family'
