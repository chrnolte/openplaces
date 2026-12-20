"""A building is attached where the roll states it or its outline lies on two lots.

`flag_attached_buildings` decides `is_attached` (ruling TH1,
2026-12-09): true where the roll states an attached house, else true
where the outline lies on two or more lots, missing otherwise, never
false. The lot reads it from its buildings (`attached_lots`), and
`classify_land_use` keeps a house or residential lot with an attached
building, or whose own roll texts state an attached house (ruling
LU1, `test_classify_land_use.py`), as Townhome. Every label and id
below is fabricated.
"""

import pandas as pd
import pytest

from openplaces.core.schema import AdminId
from openplaces.io.curator import CurateState, attached, land_use


def _state(curated):
    return CurateState(
        recipe={},
        entity_recipe={},
        admin_id=AdminId('US', 'XX', 'YY'),
        verbose=False,
        timer=None,
        curated=curated,
    )


def _flag(curated, **kwargs):
    return attached.flag_attached_buildings(_state(curated), **kwargs).curated


def _values(series):
    return [None if pd.isna(v) else bool(v) for v in series]


@pytest.mark.parametrize(
    ('label', 'expected'),
    [
        ('residential | townhouse', True),
        ('TOWN HOME END UNIT', True),
        ('ROWHOUSE', True),
        ('row house', True),
        ('END ROW', True),
        ('ROW INSIDE', True),
        ('SEMI-DETACHED', True),
        ('DWELLING ATTACHED', True),
        ('single family attached', True),
        ('attached dwelling', True),
        ('attached single-family', True),
        ('sfr attached', True),
        ('Residential | Single Family Attached condo', True),
        ('attached carport', False),
        ('single family attached garage', False),
        ('house attached carport', False),
        ('attached garage', False),
        ('detached house with attached shed', False),
        ('attached deck', False),
        ('DETACHED', False),
        ('SINGLE FAMILY W/ ATTACHED GARAGE', False),
        ('residential | single family', False),
    ],
)
def test_shipped_words_read_the_roll(label, expected):
    rule_sets = attached.load_attached_words([attached.NATIONAL_WORDS], 'US')
    stated = attached.roll_states_attached(
        pd.DataFrame({'tax_class_text_parcel': [label]}), rule_sets
    )
    assert bool(stated.iloc[0]) is expected


def test_roll_first_then_outline_and_never_false():
    curated = pd.DataFrame(
        {
            'tax_class_text_parcel': ['townhouse', 'single family', None, None],
            'building_style_parcel': [None, None, 'ROW END', None],
            'footprint_id': ['f1', 'f2', 'f3', 'f4'],
            'parcel_id': ['p1', 'p2', 'p3', 'p4'],
            'n_parcels_per_building': [2, 2, 1, 1],
        },
        index=pd.Index(['b1', 'b2', 'b3', 'b4'], name='building_id'),
    )
    out = _flag(curated)
    assert _values(out['is_attached']) == [True, True, True, None]
    assert out['is_attached_source'].astype(object).where(
        out['is_attached_source'].notna(), None
    ).tolist() == [
        attached.ROLL_STATES_IT,
        attached.OUTLINE_ON_TWO_LOTS,
        attached.ROLL_STATES_IT,
        None,
    ]


def test_pieces_cut_from_one_outline_over_two_lots_are_attached():
    # A row the building geospine cut at the lot lines: each piece
    # counts one lot, the outline stands on two.
    curated = pd.DataFrame(
        {
            'footprint_id': ['row', 'row', 'house'],
            'parcel_id': ['p1', 'p2', 'p3'],
            'n_parcels_per_building': [1, 1, 1],
        },
        index=pd.Index(['b1', 'b2', 'b3'], name='building_id'),
    )
    out = _flag(curated)
    assert _values(out['is_attached']) == [True, True, None]


def test_a_tables_entry_needs_a_recipe_and_a_table():
    with pytest.raises(ValueError, match='recipe and'):
        attached.load_attached_words([{'table': 'x'}])
    with pytest.raises(FileNotFoundError):
        attached.load_attached_words(
            [{'recipe': 'US_building-openplaces-2026', 'table': 'no-such-table'}]
        )


def test_the_national_table_is_the_building_curate_of_the_units_country():
    # `national` resolves through the unit's country, not a literal id.
    by_country = attached.load_attached_words([attached.NATIONAL_WORDS], 'US-XX-YY')
    by_name = attached.load_attached_words(
        [{'recipe': 'US_building-openplaces-2026', 'table': 'attached-house-keywords'}]
    )
    assert by_country == by_name
    with pytest.raises(ValueError, match='national'):
        attached.load_attached_words([attached.NATIONAL_WORDS])


def _panel():
    """Lots, a building spine, its overlay pairs (all fabricated)."""
    lots = pd.DataFrame(
        {
            'tax_class_text': [
                'residential | townhouse',
                'residential | single family',
                'residential | single family',
                'residential | single family',
                'commercial | store',
            ],
        },
        index=pd.Index(['L1', 'L2', 'L3', 'L4', 'L5'], name='parcel_id'),
    )
    buildings = pd.DataFrame(
        {
            # b2 lies on L2 and L3; b4 is a lone house; b5 a shop row.
            'footprint_id': ['f1', 'f2', 'f4', 'f5'],
            'parcel_id': ['L1', 'L2', 'L4', 'L5'],
            'n_parcels_per_building': [1, 2, 1, 1],
        },
        index=pd.Index(['b1', 'b2', 'b4', 'b5'], name='building_id'),
    )
    pairs = pd.DataFrame(
        {
            'building': ['b1', 'b2', 'b2', 'b4', 'b5'],
            'lot': ['L1', 'L2', 'L3', 'L4', 'L5'],
        }
    )
    return lots, buildings, pairs


def test_the_lot_reads_is_attached_from_its_buildings():
    lots, buildings, pairs = _panel()
    rule_sets = attached.load_attached_words([attached.NATIONAL_WORDS], 'US')
    on_lot = attached.attached_lots(
        lots, ['tax_class_text', 'building_style'], rule_sets, buildings, pairs
    )
    # The same buildings through the building step: their texts are
    # their dominant lot's, as copy_from_curated_entity gives them.
    frame = buildings.assign(
        tax_class_text_parcel=buildings['parcel_id'].map(lots['tax_class_text'])
    )
    flags = _flag(frame)['is_attached'].fillna(False).astype(bool)
    expected = (
        pairs.assign(flag=pairs['building'].map(flags))
        .groupby('lot')['flag']
        .any()
        .reindex(lots.index, fill_value=False)
    )
    assert on_lot.tolist() == expected.tolist() == [True, True, True, False, False]


def test_classify_land_use_keeps_attached_houses_as_townhome(monkeypatch):
    national = pd.DataFrame(
        {
            'pattern': ['SINGLE FAM', 'RESID', 'COMMERCIAL'],
            'match_type': ['contains', 'contains', 'contains'],
            'land_use_class': ['Single-Family', 'Residential', 'Commercial'],
        }
    )
    rules = tuple(
        land_use.TranslationRule(p, m, t, False)
        for p, m, t in national.itertuples(index=False)
    )
    monkeypatch.setattr(land_use, '_keywords_path', lambda state, name: 'unused')
    monkeypatch.setattr(land_use, 'load_translation_table', lambda path, target: rules)
    curated = pd.DataFrame(
        {
            'tax_class_text': [
                'single family',
                'resid',
                'commercial',
                'single family',
                None,
            ]
        },
        index=pd.Index(['L1', 'L2', 'L3', 'L4', 'L5'], name='parcel_id'),
    )
    flags = pd.Series([True, True, True, False, True], index=curated.index)
    monkeypatch.setattr(land_use, '_attached_lots', lambda *args: flags)
    state = _state(curated)
    out = land_use.classify_land_use(
        state, building_recipe_id='US_building-spine-2026'
    ).curated
    classes = (
        out['land_use_class'].astype(object).where(out['land_use_class'].notna(), None)
    )
    # A house or residential lot with an attached building is a
    # Townhome; a store row stays a store; a lot without a class
    # stays without one.
    assert classes.tolist() == [
        'Townhome',
        'Townhome',
        'Commercial',
        'Single-Family',
        None,
    ]
    sources = out['land_use_class_source'].astype(object).tolist()
    assert sources[:4] == [
        'keywords+attached',
        'keywords+attached',
        'keywords',
        'keywords',
    ]
