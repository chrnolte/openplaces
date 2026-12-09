"""The owner, buyer and seller category step.

Every name and code here is fabricated: the organizations are invented
for these tests and name no real body or person.
"""

from __future__ import annotations

import pandas as pd
import pytest

from openplaces.core.attribute_registry import PARTY_TYPES
from openplaces.core.schema import AdminId
from openplaces.io.curator import CurateState
from openplaces.io.curator import party_type as pt

_RULES = pd.DataFrame(
    {
        'party_type': ['other', 'public_regional', 'public_local', 'public_state'],
        'pattern': [r'(?:LLC|INC\.?$)', r'MARROWSTONE WATER', r'\bQDD\b', 'STATE OF '],
        'scope': ['US', 'US-FL', 'US-FL', 'US'],
        'note': ['', '', '', ''],
    }
)
_ORGANIZATIONS = pd.DataFrame(
    {
        'name': ['The Thistledown Heron Conservancy'],
        'party_type': ['nonprofit_conservation'],
        'scope': ['US'],
        'note': [''],
    }
)
_CODES = pd.DataFrame(
    {
        'column': ['use_code', 'use_code', 'use_code', 'public_code'],
        'value': ['Governmental, none said', 'Federal land', '088', 'Q'],
        'party_type': [
            pt.LEVEL_NOT_STATED,
            'public_federal',
            'public_federal',
            'public_regional',
        ],
        'note': ['', '', '', ''],
    }
)


@pytest.fixture(autouse=True)
def _fabricated_sidecars(monkeypatch):
    tables = {'rules': _RULES, 'orgs': _ORGANIZATIONS, 'codes': _CODES}

    def read(sidecar_id, required):
        return tables[sidecar_id].copy()

    monkeypatch.setattr(pt, '_read_sidecar', read)
    for loader in (pt.load_code_table, pt.load_name_rules, pt.load_organizations):
        loader.cache_clear()
    yield
    for loader in (pt.load_code_table, pt.load_name_rules, pt.load_organizations):
        loader.cache_clear()


def _state(df: pd.DataFrame, admin_id: str = 'US-FL-ZZ') -> CurateState:
    return CurateState(
        recipe={},
        entity_recipe={},
        admin_id=AdminId(admin_id),
        verbose=False,
        timer=None,
        curated=df,
    )


def _run(df, admin_id='US-FL-ZZ', **kwargs):
    params = {
        'column': 'owner_type',
        'name_columns': ['owner_name'],
        'name_rules': 'rules',
        'organizations': 'orgs',
    } | kwargs
    return pt.classify_party_type(_state(df, admin_id), **params).curated


def test_first_line_that_holds_decides_in_order():
    df = pd.DataFrame(
        {
            'use_code': ['Federal land', None, None, None, None, None],
            'public_code': [None, 'Q', None, None, None, None],
            'has_public_land': [False, False, True, False, False, False],
            'protected_area_owner_type': [None, None, 'LOC', None, None, None],
            'owner_name': [
                'Bluefin Hollow QDD',  # a name rule, but a code comes first
                'State of Nowhere Lands',  # the public code comes first
                'Larkspur Ridge Holdings LLC',  # PAD-US before names
                'Bluefin Hollow QDD',
                'Quillborough Pantry Co',
                None,
            ],
        }
    )
    out = _run(
        df,
        codes='codes',
        protected_area={
            'flag_column': 'has_public_land',
            'owner_type_column': 'protected_area_owner_type',
            'mapping': {'LOC': 'public_local'},
        },
    )
    assert out['owner_type'].tolist() == [
        'public_federal',
        'public_regional',
        'public_local',
        'public_local',
        'other',
        'not_classified',
    ]
    assert out['owner_type_source'].tolist() == [
        'source code (use_code)',
        'source code (public_code)',
        'protected areas database (owner type)',
        'name rule',
        'name present, no rule matched',
        'no name and no code',
    ]


def test_a_public_code_without_a_level_is_never_other():
    df = pd.DataFrame(
        {
            'use_code': ['Governmental, none said'] * 3,
            'owner_name': ['Quillborough Pantry Co', 'Bluefin Hollow QDD', None],
        }
    )
    out = _run(df, codes='codes')
    # A name rule still places the level; without one the row is public
    # with no level (ruling M26 a), whether it has a name or not.
    assert out['owner_type'].tolist() == [
        'public_level_not_stated',
        'public_local',
        'public_level_not_stated',
    ]
    assert out['owner_type_source'].tolist() == [
        'code states public, no level (use_code)',
        'name rule',
        'code states public, no level (use_code)',
    ]


def test_no_rule_table_may_state_public_without_a_level(monkeypatch):
    bad = _RULES.assign(party_type=[pt.LEVEL_NOT_STATED] * len(_RULES))
    monkeypatch.setattr(pt, '_read_sidecar', lambda sidecar_id, required: bad)
    pt.load_name_rules.cache_clear()
    with pytest.raises(ValueError, match='outside the vocabulary'):
        pt.load_name_rules('rules')


def test_undecoded_and_padded_codes_are_read_as_stated():
    df = pd.DataFrame({'use_code': [' 088 ', '88'], 'owner_name': [None, None]})
    out = _run(df, codes='codes')
    # '88' is not in the fabricated table: a code is never guessed.
    assert out['owner_type'].tolist() == ['public_federal', 'not_classified']


def test_the_organization_list_is_exact_and_comes_first():
    df = pd.DataFrame(
        {
            'owner_name': [
                'THISTLEDOWN HERON CONSERVANCY, INC.',  # list, over the LLC row
                'Thistledown Heron Conservancy Trust',  # another name
                'Friends of the Thistledown Heron Conservancy',
            ]
        }
    )
    out = _run(df)
    assert out['owner_type'].tolist() == ['nonprofit_conservation', 'other', 'other']
    assert out['owner_type_source'][0] == 'organization list'


def test_a_rule_applies_only_inside_its_scope():
    df = pd.DataFrame({'owner_name': ['Marrowstone Water District']})
    assert _run(df, admin_id='US-FL-ZZ')['owner_type'][0] == 'public_regional'
    assert _run(df, admin_id='US-WI-ZZ')['owner_type'][0] == 'other'


def test_a_legal_form_names_a_private_body_over_a_public_word():
    df = pd.DataFrame({'owner_name': ['State of Mind Holdings LLC']})
    assert _run(df)['owner_type'][0] == 'other'


def test_a_party_is_never_filled_from_another_row():
    # Two sales of one parcel: the second names nobody, and stays so.
    df = pd.DataFrame(
        {
            'parcel_id_local': ['p1', 'p1'],
            'grantee': ['Bluefin Hollow QDD', None],
        }
    )
    out = _run(df, column='buyer_type', name_columns=['grantee'])
    assert out['buyer_type'].tolist() == ['public_local', 'not_classified']


def test_protected_area_specifications_are_tried_in_order():
    # A state layer with a share and no flag first, then two flagged
    # lines on one owner-type column (ruling M32 items 2 and 3).
    df = pd.DataFrame(
        {
            'open_space_share': [0.8, 0.2, 0.0, 0.0, 0.9],
            'open_space_owner': [
                'Fabricated Trust',
                'Fabricated Trust',
                None,
                None,
                'B',
            ],
            'has_public_land': [True, True, False, False, False],
            'has_nonprofit_land': [False, False, True, False, False],
            'protected_area_owner_type': ['STAT', 'STAT', 'NGO', 'NGO', None],
            'owner_name': ['Larkspur Ridge LLC'] * 5,
        }
    )
    specs = [
        {
            'share_column': 'open_space_share',
            'min_share': 0.5,
            'owner_type_column': 'open_space_owner',
            'label': 'fabricated open space (owner type)',
            'mapping': {'Fabricated Trust': 'nonprofit_conservation'},
        },
        {
            'flag_column': 'has_public_land',
            'owner_type_column': 'protected_area_owner_type',
            'mapping': {'STAT': 'public_state'},
        },
        {
            'flag_column': 'has_nonprofit_land',
            'owner_type_column': 'protected_area_owner_type',
            'mapping': {'NGO': 'nonprofit_conservation'},
        },
    ]
    out = _run(df, protected_area=specs)
    assert out['owner_type'].tolist() == [
        'nonprofit_conservation',
        'public_state',
        'nonprofit_conservation',
        'other',
        'other',
    ]
    assert out['owner_type_source'].tolist() == [
        'fabricated open space (owner type)',
        'protected areas database (owner type)',
        'protected areas database (owner type)',
        'name rule',
        'name rule',
    ]


def test_a_protected_area_line_needs_a_condition():
    df = pd.DataFrame({'kind': ['NGO'], 'owner_name': [None]})
    with pytest.raises(ValueError, match='flag_column or a share_column'):
        _run(df, protected_area={'owner_type_column': 'kind', 'mapping': {}})
    with pytest.raises(ValueError, match='min_share'):
        _run(
            df,
            protected_area={'share_column': 'kind', 'owner_type_column': 'kind'},
        )


def test_a_protected_area_type_without_a_level_lets_later_lines_decide():
    # A state layer's special district: public, level not stated. A
    # later PAD-US line or a name rule places it; else it is public
    # with no level, never other (ruling M26 a, applied to a layer).
    df = pd.DataFrame(
        {
            'open_space_share': [0.9, 0.9, 0.9, 0.9],
            'open_space_owner': ['Special District / Fabricated'] * 4,
            'has_public_land': [True, False, False, False],
            'protected_area_owner_type': ['RGN', None, None, None],
            'owner_name': [None, 'Bluefin Hollow QDD', 'Quillborough Pantry Co', None],
        }
    )
    specs = [
        {
            'share_column': 'open_space_share',
            'min_share': 0.5,
            'owner_type_column': 'open_space_owner',
            'label': 'fabricated open space (owner type)',
            'mapping': {'Special District / Fabricated': pt.LEVEL_NOT_STATED},
        },
        {
            'flag_column': 'has_public_land',
            'owner_type_column': 'protected_area_owner_type',
            # A fabricated code that states a regional body.
            'mapping': {'RGN': 'public_regional'},
        },
    ]
    out = _run(df, protected_area=specs)
    assert out['owner_type'].tolist() == [
        'public_regional',
        'public_local',
        'public_level_not_stated',
        'public_level_not_stated',
    ]
    assert out['owner_type_source'].tolist() == [
        'protected areas database (owner type)',
        'name rule',
        'code states public, no level (open_space_owner)',
        'code states public, no level (open_space_owner)',
    ]


def test_a_protected_area_type_below_its_share_decides_nothing():
    df = pd.DataFrame(
        {
            'open_space_share': [0.3],
            'open_space_owner': ['Special District / Fabricated'],
            'owner_name': [None],
        }
    )
    spec = {
        'share_column': 'open_space_share',
        'min_share': 0.5,
        'owner_type_column': 'open_space_owner',
        'mapping': {'Special District / Fabricated': pt.LEVEL_NOT_STATED},
    }
    assert _run(df, protected_area=spec)['owner_type'].tolist() == ['not_classified']


def test_a_protected_area_mapping_stays_inside_the_vocabulary():
    df = pd.DataFrame({'kind': ['L'], 'flag': [True], 'owner_name': [None]})
    spec = {
        'flag_column': 'flag',
        'owner_type_column': 'kind',
        'mapping': {'L': 'land_trust'},
    }
    with pytest.raises(ValueError, match='outside the vocabulary'):
        _run(df, protected_area=spec)


def test_labels_are_plain_phrases_every_reader_passes_through():
    from openplaces.core import provenance
    from openplaces.io.delivery.redaction import _tokens

    # read_label arrives with the provenance labels (bfc2e1ce); main
    # has is_imputed only. The test reads with whichever is there.
    read_label = getattr(provenance, 'read_label', None)
    is_imputed = provenance.is_imputed

    labels = [
        label.format(column='tax_class_code') if '{column}' in label else label
        for label in pt.LABELS
    ]
    for label in labels:
        assert '+' not in label and '.' not in label and '/' not in label
        assert 'imputed' not in label
        if read_label is not None:
            assert not read_label(label).imputed
        # One part, naming no source, layer or marker. Since the M42
        # grammar a bracket after an observed label is read for its
        # items, so the quoted code column is a token too; it is no
        # source id, so no redaction rule matches it.
        assert _tokens(label) <= {label.partition(' (')[0], 'tax_class_code'}
        assert label.partition(' (')[0] in _tokens(label)
    assert not is_imputed(pd.Series(labels)).any()


def test_a_source_label_column_does_not_change_the_label():
    df = pd.DataFrame(
        {'owner_name': ['Bluefin Hollow QDD', None], 'source': ['fabroll', '']}
    )
    out = _run(df)
    assert out['owner_type_source'].tolist() == ['name rule', 'no name and no code']


def test_no_name_leaves_the_step(capsys):
    names = ['Bluefin Hollow QDD', 'Quillborough Pantry Co', 'Larkspur Ridge LLC']
    df = pd.DataFrame({'owner_name': names})
    state = _state(df)
    state.verbose = True
    out = pt.classify_party_type(
        state,
        column='owner_type',
        name_columns=['owner_name'],
        name_rules='rules',
        organizations='orgs',
    ).curated
    printed = capsys.readouterr().out
    written = out[['owner_type', 'owner_type_source']].astype(str).to_numpy().ravel()
    for name in names:
        assert name not in printed
        assert not any(name.upper() in cell.upper() for cell in written)
    assert set(out['owner_type']) <= set(PARTY_TYPES)


def test_a_table_outside_the_vocabulary_is_refused(monkeypatch):
    bad = _RULES.assign(party_type=['owner_like_category'] * len(_RULES))
    monkeypatch.setattr(pt, '_read_sidecar', lambda sidecar_id, required: bad)
    pt.load_name_rules.cache_clear()
    with pytest.raises(ValueError, match='outside the vocabulary'):
        pt.load_name_rules('rules')


def test_normalized_organization_keys():
    key = pt.normalize_organization_name
    assert key('The Thistledown Heron Conservancy, Inc.') == key(
        'THISTLEDOWN HERON CONSERVANCY'
    )
    assert key('Thistledown Heron Conservancy Trust') != key(
        'Thistledown Heron Conservancy'
    )
