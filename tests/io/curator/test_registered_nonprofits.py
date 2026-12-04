"""The registered non-profit list: its build, its use, its file.

Every organization and person name here is fabricated for these tests
and names no real body or person. The last tests read the committed
sidecar and check its shape only.
"""

from __future__ import annotations

import pandas as pd
import pytest

from openplaces.core.schema import AdminId
from openplaces.io.curator import CurateState
from openplaces.io.curator import party_type as pt
from openplaces.io.curator import registered_nonprofits as rn

CONS, OTHER = rn.CONSERVATION, rn.OTHER

# The register as the IRS writes it, with two columns the build must
# never carry (an id and an in-care-of name).
_REGISTER = pd.DataFrame(
    [
        # name, state, subsection, NTEE, foundation
        ('Thistledown Heron Land Trust Inc', 'FL', '03', 'C34', '15'),
        ('Marrowfen Open Space Society', 'MA', '03', 'B20', '16'),
        ('Brindlecombe Community Land Trust', 'OH', '03', 'L21', '15'),
        ('Gildersleeve Wetland Fund', 'FL', '03', 'C34', '04'),
        ('Quarrelbrook Prairie Alliance', 'FL', '04', 'C34', '00'),
        ('Pewterline Arts Guild', 'FL', '03', 'A20', '15'),
        # PAD-US names the register also knows:
        ('Cobblewick Nature Fund', 'FL', '03', 'B99', '03'),
        ('Saltmarrow Ridge Preserve Fund', 'GA', '03', 'B99', '04'),
        ('Fernhollow Prairie Keepers', 'TX', '03', 'D30', '15'),
        ('Fernhollow Prairie Keepers', 'OK', '03', 'B99', '04'),
        ('Thistledown Heron Land Trust', 'GA', '03', 'C34', '17'),
        ('Hazelrigg Scout Camp Association', 'WI', '03', 'O50', '15'),
        ('Wrenfield Nature Society', 'MI', '03', '', '15'),
    ],
    columns=['NAME', 'STATE', 'SUBSECTION', 'NTEE_CD', 'FOUNDATION'],
).assign(EIN='000000000', ICO='FABRICATED CARE OF')

_PADUS = pd.DataFrame(
    [
        # owner type, owner name, state
        ('NGO', 'The Thistledown Heron Land Trust', 'GA'),
        ('NGO', 'Brindlecombe Community Land Trust', 'OH'),
        ('NGO', 'Cobblewick Nature Fund', 'FL'),
        ('NGO', 'Saltmarrow Ridge Preserve Fund', 'AL'),
        ('NGO', 'Fernhollow Prairie Keepers', 'TX'),
        ('NGO', 'Hazelrigg Scout Camp Association', 'WI'),
        ('NGO', 'Wrenfield Nature Society', 'MI'),
        ('NGO', 'Lanternmoss Woods Conservancy', 'WI'),
        ('NGO', 'Ottoline Fairweather', 'WI'),
        ('LOC', 'Town of Quillborough', 'WI'),
        ('NGO', 'Unknown', 'WI'),
        ('NGO', 'Private Landowner', 'WI'),
        ('NGO', 'Non Profit', 'WI'),
        ('NGO', None, 'WI'),
    ],
    columns=['Own_Type', 'Loc_Own', 'State_Nm'],
)


def _listed() -> pd.DataFrame:
    return rn.select_registered_nonprofits(_REGISTER, _PADUS)


def test_the_rule_selects_and_categorizes_registered_names():
    out = _listed()
    rows = set(
        zip(out['name'], out['scope'], out['party_type'], out['source'], strict=True)
    )
    assert rows == {
        ('THISTLEDOWN HERON LAND TRUST', 'US-FL', CONS, rn.REGISTER_SOURCE),
        ('MARROWFEN OPEN SPACE SOCIETY', 'US-MA', OTHER, rn.REGISTER_SOURCE),
        ('BRINDLECOMBE COMMUNITY LAND TRUST', 'US-OH', OTHER, rn.BOTH_SOURCES),
        ('THISTLEDOWN HERON LAND TRUST', 'US-GA', CONS, rn.BOTH_SOURCES),
        # PAD-US owners the register holds: NTEE group D, then a word.
        ('FERNHOLLOW PRAIRIE KEEPERS', 'US-TX', CONS, rn.PROTECTED_AREA_SOURCE),
        ('WRENFIELD NATURE SOCIETY', 'US-MI', CONS, rn.PROTECTED_AREA_SOURCE),
        ('HAZELRIGG SCOUT CAMP ASSOCIATION', 'US-WI', OTHER, rn.PROTECTED_AREA_SOURCE),
    }


def test_a_name_the_register_does_not_hold_never_enters():
    names = set(_listed()['name'])
    # A conservation word does not admit an unregistered PAD-US value,
    # and neither does a value that reads as a person's name.
    assert 'LANTERNMOSS WOODS CONSERVANCY' not in names
    assert 'OTTOLINE FAIRWEATHER' not in names


def test_private_foundations_are_left_out():
    names = set(_listed()['name'])
    # A private foundation by the register, though C34 and 501(c)(3).
    assert 'GILDERSLEEVE WETLAND FUND' not in names
    # A PAD-US owner the register marks private in the same state.
    assert 'COBBLEWICK NATURE FUND' not in names
    # No register row in its own state, private in another: out.
    assert 'SALTMARROW RIDGE PRESERVE FUND' not in names
    # Public charity in its own state, private elsewhere: in, there.
    assert 'FERNHOLLOW PRAIRIE KEEPERS' in names


def test_other_subsections_codes_and_placeholders_are_left_out():
    names = set(_listed()['name'])
    assert 'QUARRELBROOK PRAIRIE ALLIANCE' not in names  # 501(c)(4)
    assert 'PEWTERLINE ARTS GUILD' not in names  # no land code or word
    assert 'TOWN OF QUILLBOROUGH' not in names  # a local fee owner
    assert not names & {'UNKNOWN', 'PRIVATE LANDOWNER', 'NON PROFIT', ''}


def test_the_list_holds_four_columns_sorted_and_unique():
    out = _listed()
    assert tuple(out.columns) == rn.COLUMNS == pt.REGISTERED_LIST_COLUMNS
    assert set(out['party_type']) <= set(pt.REGISTERED_LIST_TYPES)
    assert not out.duplicated(['name', 'scope']).any()
    assert out.equals(out.sort_values(['name', 'scope']).reset_index(drop=True))
    text = out.to_csv(index=False)
    assert '000000000' not in text and 'CARE OF' not in text


def test_the_build_is_stable_under_row_order():
    shuffled = rn.select_registered_nonprofits(
        _REGISTER.sample(frac=1, random_state=3), _PADUS.sample(frac=1, random_state=5)
    )
    assert shuffled.equals(_listed())


def test_a_missing_input_column_is_refused():
    with pytest.raises(KeyError, match='FOUNDATION'):
        rn.select_registered_nonprofits(_REGISTER.drop(columns='FOUNDATION'), _PADUS)


def test_the_written_file_reads_back(tmp_path, monkeypatch):
    monkeypatch.setattr(rn, 'read_register', lambda folder: _REGISTER)
    monkeypatch.setattr(rn, 'read_protected_fee', lambda gdb=None: _PADUS)
    target = rn.write_registered_nonprofit_list(
        tmp_path, '2026-01-01', out=tmp_path / 'list.csv', built='2026-01-02'
    )
    assert target.read_text(encoding='utf-8').startswith('# ')
    back = pd.read_csv(target, dtype=str, comment='#', keep_default_na=False)
    assert back.equals(_listed())


# The step, with fabricated sidecars.

_RULES = pd.DataFrame(
    {
        'party_type': ['public_local', 'other'],
        'pattern': [r'\bCOUNTY\b', r'\bLLC\b'],
        'scope': ['US', 'US'],
        'note': ['', ''],
    }
)
_ORGANIZATIONS = pd.DataFrame(
    {
        'name': ['Gorsemoor County Land Trust'],
        'party_type': ['public_local'],
        'scope': ['US'],
        'note': [''],
    }
)
_LIST = pd.DataFrame(
    {
        'name': [
            'GORSEMOOR COUNTY LAND TRUST',
            'BRAMBLEDOWN COUNTY CONSERVANCY',
            'MOSSBANK COUNTY YOUTH CAMP',
        ],
        'scope': ['US-FL', 'US-FL', 'US-FL'],
        'party_type': [CONS, CONS, OTHER],
        'source': [rn.REGISTER_SOURCE, rn.PROTECTED_AREA_SOURCE, rn.BOTH_SOURCES],
    }
)


@pytest.fixture
def sidecars(monkeypatch):
    tables = {'rules': _RULES, 'orgs': _ORGANIZATIONS, 'list': _LIST}

    def read(sidecar_id, required, **read_kwargs):
        return tables[sidecar_id].copy()

    monkeypatch.setattr(pt, '_read_sidecar', read)
    loaders = (pt.load_name_rules, pt.load_organizations)
    loaders += (pt.load_registered_nonprofits,)
    for loader in loaders:
        loader.cache_clear()
    yield tables
    for loader in loaders:
        loader.cache_clear()


def _run(names, admin_id='US-FL-ZZ', column='owner_type', **kwargs):
    state = CurateState(
        recipe={},
        entity_recipe={},
        admin_id=AdminId(admin_id),
        verbose=kwargs.pop('verbose', False),
        timer=None,
        curated=pd.DataFrame({'owner_name': names}),
    )
    params = {
        'column': column,
        'name_columns': ['owner_name'],
        'name_rules': 'rules',
        'organizations': 'orgs',
        'registered_nonprofits': 'list',
    } | kwargs
    return pt.classify_party_type(state, **params).curated


def test_a_listed_name_takes_its_rows_category(sidecars):
    names = [
        'Brambledown County Conservancy, Inc.',
        'Mossbank County Youth Camp',
        'Brambledown County Trust',
    ]
    out = _run(names)
    assert out['owner_type'].tolist() == [CONS, OTHER, 'public_local']
    label = 'name in the registered non-profit list'
    assert out['owner_type_source'].tolist() == [label, label, 'name rule']


def test_the_list_applies_only_in_the_state_that_lists_it(sidecars):
    out = _run(['Brambledown County Conservancy'], admin_id='US-WI-ZZ')
    assert out['owner_type'][0] == 'public_local'
    assert out['owner_type_source'][0] == 'name rule'


def test_the_hand_written_list_comes_first(sidecars):
    out = _run(['Gorsemoor County Land Trust'])
    assert out['owner_type'][0] == 'public_local'
    assert out['owner_type_source'][0] == 'organization list'


def test_a_state_layer_type_and_a_listed_name_on_one_parcel(sidecars):
    # Ruling M34 states with M34 q2: a layer type that states a level
    # decides before any name; a type that is public with no level (a
    # special district) lets the listed name decide; with no listed
    # name the parcel is public with no level.
    frame = pd.DataFrame(
        {
            'open_space_share': [0.9, 0.9, 0.9],
            'open_space_owner': ['State', 'District', 'District'],
            'owner_name': [
                'Brambledown County Conservancy',
                'Brambledown County Conservancy',
                None,
            ],
        }
    )
    state = CurateState(
        recipe={},
        entity_recipe={},
        admin_id=AdminId('US-FL-ZZ'),
        verbose=False,
        timer=None,
        curated=frame,
    )
    spec = {
        'share_column': 'open_space_share',
        'min_share': 0.5,
        'owner_type_column': 'open_space_owner',
        'label': 'fabricated open space (owner type)',
        'mapping': {'State': 'public_state', 'District': pt.LEVEL_NOT_STATED},
    }
    out = pt.classify_party_type(
        state,
        column='owner_type',
        name_columns=['owner_name'],
        name_rules='rules',
        organizations='orgs',
        registered_nonprofits='list',
        protected_area=[spec],
    ).curated
    assert out['owner_type'].tolist() == [
        'public_state',
        CONS,
        pt.LEVEL_NOT_STATED,
    ]
    assert out['owner_type_source'].tolist() == [
        'fabricated open space (owner type)',
        'name in the registered non-profit list',
        'code states public, no level (open_space_owner)',
    ]


def test_buyer_and_seller_read_the_list_too(sidecars):
    out = _run(['Mossbank County Youth Camp'], column='seller_type')
    assert out['seller_type'][0] == OTHER


def test_no_listed_name_leaves_the_step(sidecars, capsys):
    names = ['Brambledown County Conservancy', 'Mossbank County Youth Camp']
    out = _run(names, verbose=True)
    printed = capsys.readouterr().out.upper()
    cells = ' '.join(
        out[['owner_type', 'owner_type_source']].astype(str).to_numpy().ravel()
    ).upper()
    for word in ('BRAMBLEDOWN', 'MOSSBANK'):
        assert word not in printed
        assert word not in cells


@pytest.mark.parametrize(
    ('table', 'message'),
    [
        (_LIST.assign(ein='000000000'), 'beyond'),
        (_LIST.assign(party_type=[CONS, CONS, 'other']), 'outside the vocabulary'),
        (_LIST.assign(scope=['US', 'US-FL', 'US-FL']), 'not a state'),
        (_LIST.assign(name=['GORSEMOOR COUNTY LAND TRUST'] * 3), 'listed twice'),
    ],
)
def test_a_malformed_list_is_refused(sidecars, table, message):
    sidecars['list'] = table
    with pytest.raises(ValueError, match=message):
        pt.load_registered_nonprofits('list')


# The committed sidecar.


def _committed() -> pd.DataFrame:
    return pd.read_csv(rn.sidecar_path(), dtype=str, comment='#', keep_default_na=False)


def test_the_committed_list_holds_only_its_four_columns():
    table = _committed()
    assert tuple(table.columns) == rn.COLUMNS
    forbidden = {'ein', 'ico', 'street', 'zip', 'city', 'canonical_name', 'objectid'}
    assert not {c.lower() for c in table.columns} & forbidden


def test_the_committed_list_loads_and_is_unique():
    pt.load_registered_nonprofits.cache_clear()
    rows = pt.load_registered_nonprofits(rn.SIDECAR_ID)
    assert rows and {kind for _, kind, _ in rows} == set(pt.REGISTERED_LIST_TYPES)
    table = _committed()
    assert not table.duplicated(['name', 'scope']).any()
    assert set(table['source']) <= {
        rn.REGISTER_SOURCE,
        rn.PROTECTED_AREA_SOURCE,
        rn.BOTH_SOURCES,
    }
    # Stored already normalized, sorted, and under 1 MB.
    assert table['name'].map(pt.normalize_organization_name).eq(table['name']).all()
    assert table.equals(table.sort_values(['name', 'scope']).reset_index(drop=True))
    assert rn.sidecar_path().stat().st_size < 1_000_000


def test_the_committed_list_states_its_origin():
    head = rn.sidecar_path().read_text(encoding='utf-8').split('\n', 16)[:16]
    header = ' '.join(line for line in head if line.startswith('#'))
    for phrase in ('M34 q2', 'IRS', 'PAD-US', 'Rebuild', 'Built'):
        assert phrase in header
