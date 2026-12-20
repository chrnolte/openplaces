"""A lot's land-use class is the use its assessor states, read through one table.

`classify_land_use` reads a state's code tables first, then the
national keyword table; the first row that reads the label decides, a
stop row decides "no class", and a lot whose several properties'
labels disagree gets none. A house or residential lot takes Townhome
where a building linked to it is attached or its own roll texts state
an attached house (rulings TH1 and LU1). Every label, code and source
id below is fabricated.
"""

import pandas as pd
import pytest

from openplaces.core.schema import AdminId
from openplaces.io.curator import CurateState, account_values, attached, land_use

NATIONAL = """\
# A header comment, as the shipped tables carry.
pattern,match_type,land_use_class,status
CONDO,contains,Condominium,in use
SINGLE FAM,contains,Single-Family,draft
\\bEXEMPT\\b,regex,,draft
RESID,regex,Residential,draft
COMMERCIAL,contains,Commercial,in use
VACANT,contains,Vacant,draft
MULTI FAM,contains,Multi-Family,draft
"""

CODES = """\
pattern,match_type,land_use_class,status
9Z,exact,Agricultural,draft
8Q,exact,,draft
"""


@pytest.fixture
def tables(tmp_path, monkeypatch):
    paths = {
        'land-use-class-keywords': tmp_path / 'national.csv',
        'codes-xx': tmp_path / 'codes.csv',
    }
    paths['land-use-class-keywords'].write_text(NATIONAL, encoding='utf-8')
    paths['codes-xx'].write_text(CODES, encoding='utf-8')
    monkeypatch.setattr(land_use, '_keywords_path', lambda state, name: paths[name])
    monkeypatch.setattr(land_use, '_code_table_path', lambda spec: paths[spec['table']])


def _run(curated, **kwargs):
    state = CurateState(
        recipe={},
        entity_recipe={},
        admin_id=AdminId('US', 'XX', 'YY'),
        verbose=False,
        timer=None,
        curated=curated,
    )
    return land_use.classify_land_use(state, **kwargs).curated


def _classes(out):
    return (
        out['land_use_class']
        .astype(object)
        .where(out['land_use_class'].notna(), None)
        .tolist()
    )


def test_first_matching_row_decides(tables):
    out = _run(
        pd.DataFrame(
            {
                'tax_class_text': [
                    'residential | condo unit',
                    'residential | single family',
                    'residential',
                    'commercial',
                ]
            }
        )
    )
    # CONDO precedes RESID: the class row wins over the group row.
    assert _classes(out) == [
        'Condominium',
        'Single-Family',
        'Residential',
        'Commercial',
    ]
    assert out['land_use_class_source'].astype(str).eq('keywords').all()


def test_stop_row_decides_no_class_and_says_so(tables):
    out = _run(pd.DataFrame({'tax_class_text': ['residential | exempt', 'garage x']}))
    assert _classes(out) == [None, None]
    sources = out['land_use_class_source'].astype(object).tolist()
    # The stop row reads before the RESID row and stops there.
    assert sources[0] == 'names no class'
    assert sources[1] == 'label not read'


def test_lot_without_a_label_has_no_class_and_no_sidecar(tables):
    out = _run(pd.DataFrame({'tax_class_text': [None, 'commercial']}))
    assert _classes(out) == [None, 'Commercial']
    assert pd.isna(out['land_use_class_source'].iloc[0])


def test_code_rows_come_before_keywords(tables):
    curated = pd.DataFrame(
        {
            'tax_class_code': ['9z', '8Q', '77', None],
            'tax_class_text': ['commercial', 'commercial', 'commercial', 'resid'],
        }
    )
    codes = [{'column': 'tax_class_code', 'table': 'codes-xx', 'recipe': 'r'}]
    out = _run(curated, codes=codes)
    # 9z: the code row (case ignored); 8Q: a code stop row, no fall
    # through to the keyword that would say Commercial; 77: no code
    # row reads it, so the keywords decide; no code: keywords.
    assert _classes(out) == ['Agricultural', None, 'Commercial', 'Residential']
    sources = out['land_use_class_source'].astype(object).tolist()
    assert sources == ['override', 'names no class', 'keywords', 'keywords']


def test_joined_labels_must_agree(tables):
    curated = pd.DataFrame(
        {
            'tax_class_text': [
                'condo a + condo b',
                'condo a + garage x',
                'condo a + commercial',
                'single family + exempt',
            ]
        }
    )
    out = _run(curated)
    # Parts no row reads say nothing; parts that are read must agree.
    assert _classes(out) == ['Condominium', 'Condominium', None, None]


def test_source_ids_come_from_the_stated_use_sidecars(tables):
    curated = pd.DataFrame(
        {
            'tax_class_text': ['commercial', 'commercial', 'zzz'],
            'tax_class_description_source': ['srca', None, 'srca'],
            'tax_class_group_source': ['srcb', 'srcb', None],
        }
    )
    out = _run(curated)
    assert out['land_use_class_source'].astype(object).tolist() == [
        'srca+srcb+keywords',
        'srcb+keywords',
        'srca+label not read',
    ]


@pytest.mark.parametrize('empty', [None, ''])
def test_a_sidecar_without_any_id_adds_nothing(tables, empty):
    # A roll that states a use column on no row leaves its sidecar
    # empty on every row; the ids come from the other sidecars.
    curated = pd.DataFrame(
        {
            'tax_class_text': ['commercial', 'commercial'],
            'tax_class_description_source': ['srca', None],
            'tax_class_code_source': [empty, empty],
        }
    )
    out = _run(curated)
    assert out['land_use_class_source'].astype(object).tolist() == [
        'srca+keywords',
        'keywords',
    ]


def test_unread_where_leaves_the_label_unread(tables):
    curated = pd.DataFrame(
        {
            'tax_class_text': ['commercial', 'commercial'],
            'polygon_type': ['ROW', 'FEE'],
        }
    )
    on_row = {'type': 'in_set', 'column': 'polygon_type', 'values': ['ROW']}
    out = _run(curated, unread_where=[[on_row]])
    assert _classes(out) == [None, 'Commercial']
    assert pd.isna(out['land_use_class_source'].iloc[0])


def test_replaces_any_class_already_there(tables):
    curated = pd.DataFrame(
        {
            'tax_class_text': ['zzz', 'commercial'],
            'land_use_class': ['Vacant', 'Retail'],
        }
    )
    out = _run(curated)
    assert _classes(out) == [None, 'Commercial']


@pytest.mark.parametrize(
    'entry',
    [{'column': 'c'}, {'column': 'c', 'table': 'codes-xx'}],
)
def test_a_codes_entry_needs_a_column_a_table_and_a_recipe(tables, entry):
    with pytest.raises(ValueError, match='column, a table'):
        _run(pd.DataFrame({'tax_class_text': ['x']}), codes=[entry])


def test_a_code_table_lies_beside_its_patch_recipe():
    path = land_use._code_table_path(
        {'table': 'land-use-class-codes', 'recipe': 'US-NJ_parcel-openplaces-2026'}
    )
    assert path.endswith('US-NJ_parcel-openplaces-2026_land-use-class-codes.csv')
    with pytest.raises(FileNotFoundError):
        land_use._code_table_path(
            {'table': 'no-such-table', 'recipe': 'US-NJ_parcel-openplaces-2026'}
        )


def _shipped_folder():
    from openplaces.path import recipe_path
    from openplaces.recipe import get_recipe_by_id

    recipe = get_recipe_by_id('US_parcel-openplaces-2026')
    return recipe_path(recipe['admin_id'], recipe['entity'], as_dir=True)


# Fabricated labels in the shapes assessor rolls use, read through the
# shipped national table. Ported from the keyword-row cases the vote
# carried: each pins a match, or a row a later row must not displace.
SHIPPED_KEYWORD_CASES = [
    ('residential | two family', 'Multi-Family'),
    ('residential | three family', 'Multi-Family'),
    ('RES/ 2-FAMILY', 'Multi-Family'),
    ('DUPLEX', 'Multi-Family'),
    ('THREE DECKER', 'Multi-Family'),
    ('residential | apartments 4-8 units', 'Multi-Family'),
    ('COMMERCIAL | MULTI FAMILY DWELLING', 'Multi-Family'),
    ('residential | single family', 'Single-Family'),
    ('MULTIPLE HOUSES ON ONE PARCEL', 'Multiple Single-Family'),
    ('SPLIT MULTI LEVEL', None),
    ('residential | condominium | TWO FAMILY', 'Condominium'),
    ('TOWNHOUSE APARTMENT', 'Townhome'),
    ('DOUBLE WIDE DUPLEX', 'Manufactured Home'),
    ('VACANT DUPLEX LOT', 'Vacant'),
    ('mixed | mixed residential commercial', 'Commercial'),
    ('STORES/APT', 'Retail'),
    ('OFFICE/APTS', 'Office'),
    ('DEPARTMENT STORE', 'Retail'),
    ('MOBILE HOME PARK', 'Manufactured Home Park'),
    ('MANUFACTURED HOME', 'Manufactured Home'),
    ('RV PARK', 'RV Park'),
    # An unanchored RV once read SERVICE as an RV park.
    ('SERVICE STATION', 'Commercial'),
    ('BANK BRANCH', 'Office'),
    ('residential | other residential', 'Residential'),
    ('residential | exempt', None),
]


@pytest.mark.parametrize(('label', 'expected'), SHIPPED_KEYWORD_CASES)
def test_shipped_national_table_reads(monkeypatch, label, expected):
    folder = _shipped_folder()
    monkeypatch.setattr(
        land_use,
        '_keywords_path',
        lambda state, name: folder / f'US_parcel-openplaces-2026_{name}.csv',
    )
    out = _run(pd.DataFrame({'tax_class_text': [label]}))
    assert _classes(out) == [expected]


def test_shipped_tables_name_known_classes():
    from openplaces.io.curator.translation import load_translation_table

    folder = _shipped_folder()
    known = {
        'Single-Family', 'Multi-Family', 'Manufactured Home',
        'Manufactured Home Park', 'Multiple Single-Family', 'Townhome',
        'Condominium', 'Residential', 'Vacant', 'Retail', 'Office',
        'Commercial', 'Industrial', 'Institutional', 'Recreation',
        'RV Park', 'Agricultural',
    }  # fmt: skip
    paths = [folder / 'US_parcel-openplaces-2026_land-use-class-keywords.csv']
    for recipe_id in ('US-NJ_parcel-openplaces-2026', 'US-WI_parcel-openplaces-2026'):
        spec = {'table': 'land-use-class-codes', 'recipe': recipe_id}
        paths.append(land_use._code_table_path(spec))
    for path in paths:
        rules = load_translation_table(str(path), 'land_use_class')
        assert rules, path
        assert {r.target for r in rules if r.target} <= known, path


# The lot's own attached statement (ruling LU1). Labels and structure
# descriptions are fabricated; the attached words are the shipped
# national table's, with a patch's stop row where a test lists one.
STOP_WORDS = """\
pattern,match_type,is_attached,status
TOWNHOUSE LOT ONLY,contains,,draft
"""

STATED_LOTS = pd.DataFrame(
    {
        'tax_class_text': [
            'single family',
            'resid',
            'vacant',
            'multi family',
            None,
            'condo',
            'single family',
            'single family',
            'single family',
        ],
        'building_style': [
            'TOWNHOUSE',
            'END ROW',
            'TOWNHOUSE',
            'TOWNHOUSE',
            'TOWNHOUSE',
            'TOWNHOUSE',
            'SINGLE FAMILY W/ ATTACHED GARAGE',
            'TOWNHOUSE LOT ONLY',
            'COLONIAL',
        ],
    },
    index=pd.Index([f'L{i}' for i in range(1, 10)], name='parcel_id'),
)

STATED_CLASSES = [
    'Townhome',
    'Townhome',
    'Vacant',
    'Multi-Family',
    None,
    'Condominium',
    'Single-Family',
    'Single-Family',
    'Single-Family',
]


@pytest.fixture
def stop_words(tmp_path, monkeypatch):
    """A patch table with a stop row, read before the national one."""
    from openplaces.io.curator import translation

    path = tmp_path / 'stop.csv'
    path.write_text(STOP_WORDS, encoding='utf-8')
    shipped = translation.source_override_path

    def override_path(recipe, table):
        return path if table == 'stop-xx' else shipped(recipe, table)

    monkeypatch.setattr(translation, 'source_override_path', override_path)
    return [{'recipe': 'r', 'table': 'stop-xx'}, attached.NATIONAL_WORDS]


def test_own_statement_turns_only_house_and_residential_lots(tables, stop_words):
    out = _run(STATED_LOTS.copy(), attached_tables=stop_words)
    # Vacant, Multi-Family, Condominium and a classless lot keep what
    # they read; "attached garage" and the stop row read no attached
    # house; a lot stating nothing attached stays a house.
    assert _classes(out) == STATED_CLASSES
    sources = out['land_use_class_source'].astype(object).tolist()
    assert sources[:2] == ['keywords+attached', 'keywords+attached']
    assert sources[2] == 'keywords'


def test_own_statement_without_a_building_spine(tables, stop_words, monkeypatch):
    monkeypatch.setattr(account_values, '_building_overlaps', lambda *args: None)
    out = _run(
        STATED_LOTS.copy(),
        attached_tables=stop_words,
        building_recipe_id='US_building-spine-2026',
    )
    assert _classes(out) == STATED_CLASSES


def _spine(monkeypatch, buildings, pairs):
    monkeypatch.setattr(account_values, '_building_overlaps', lambda *args: pairs)
    monkeypatch.setattr(land_use, 'get_entities', lambda *args, **kw: buildings)


def test_own_statement_on_a_lot_without_a_building(tables, monkeypatch):
    # The spine holds one lone house on L2; L1 states a townhouse and
    # has no building at all.
    curated = pd.DataFrame(
        {
            'tax_class_text': ['single family', 'single family'],
            'building_style': ['TOWNHOUSE', 'COLONIAL'],
        },
        index=pd.Index(['L1', 'L2'], name='parcel_id'),
    )
    buildings = pd.DataFrame(
        {'footprint_id': ['f2'], 'parcel_id': ['L2'], 'n_parcels_per_building': [1]},
        index=pd.Index(['b2'], name='building_id'),
    )
    pairs = pd.DataFrame({'building': ['b2'], 'lot': ['L2']})
    _spine(monkeypatch, buildings, pairs)
    out = _run(curated, building_recipe_id='US_building-spine-2026')
    assert _classes(out) == ['Townhome', 'Single-Family']
    assert out['land_use_class_source'].astype(object).tolist() == [
        'keywords+attached',
        'keywords',
    ]


def test_lot_reading_is_its_buildings_or_its_own_statement(tables, monkeypatch):
    # L1 states a townhouse and has no building; b2 lies on L2 and L3;
    # L4 states a townhouse and carries its own building; L5 is a lone
    # house; L6 states a townhouse but is vacant.
    curated = pd.DataFrame(
        {
            'tax_class_text': [
                'single family',
                'single family',
                'resid',
                'single family',
                'single family',
                'vacant',
            ],
            'building_style': [
                'TOWNHOUSE',
                None,
                None,
                'ROW HOUSE',
                'COLONIAL',
                'TOWNHOUSE',
            ],
        },
        index=pd.Index([f'L{i}' for i in range(1, 7)], name='parcel_id'),
    )
    buildings = pd.DataFrame(
        {
            'footprint_id': ['f2', 'f4', 'f5'],
            'parcel_id': ['L2', 'L4', 'L5'],
            'n_parcels_per_building': [2, 1, 1],
        },
        index=pd.Index(['b2', 'b4', 'b5'], name='building_id'),
    )
    pairs = pd.DataFrame(
        {'building': ['b2', 'b2', 'b4', 'b5'], 'lot': ['L2', 'L3', 'L4', 'L5']}
    )
    _spine(monkeypatch, buildings, pairs)
    out = _run(curated.copy(), building_recipe_id='US_building-spine-2026')

    # The building step's flags, their texts copied from the dominant
    # lot, read by the lot with any over its links.
    frame = buildings.assign(
        building_style_parcel=buildings['parcel_id'].map(curated['building_style'])
    )
    state = CurateState(
        recipe={},
        entity_recipe={},
        admin_id=AdminId('US', 'XX', 'YY'),
        verbose=False,
        timer=None,
        curated=frame,
    )
    flags = attached.flag_attached_buildings(state).curated['is_attached']
    flags = flags.fillna(False).astype(bool)
    by_building = (
        pairs.assign(flag=pairs['building'].map(flags))
        .groupby('lot')['flag']
        .any()
        .reindex(curated.index, fill_value=False)
    )
    rule_sets = attached.load_attached_words([attached.NATIONAL_WORDS], 'US')
    own = attached.roll_states_attached(curated[['building_style']], rule_sets)
    house = curated['tax_class_text'].isin(['single family', 'resid'])
    expected = house & (by_building | own)
    assert out['land_use_class'].eq('Townhome').tolist() == expected.tolist()
    assert expected.tolist() == [True, True, True, True, False, False]
