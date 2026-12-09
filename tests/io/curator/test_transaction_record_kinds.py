"""Curate steps that keep deeds and assessor last sales apart.

Every value here is fabricated.
"""

from __future__ import annotations

import pandas as pd

from openplaces.core.schema import AdminId
from openplaces.io.curator import CurateState
from openplaces.io.curator.transactions import (
    collapse_double_closings,
    dedup_transactions,
    derive_document_id,
    derive_sale_period,
    flag_sales_matching_other_kind,
)


def _state(df: pd.DataFrame) -> CurateState:
    return CurateState(
        recipe={},
        entity_recipe={},
        admin_id=AdminId('US'),
        verbose=False,
        timer=None,
        curated=df,
    )


def _pair() -> pd.DataFrame:
    """One sale reported as a deed and as the roll's last-sale field."""
    return pd.DataFrame(
        {
            'sale_record_kind': ['deed', 'assessor_last_sale'],
            'parcel_id_local': ['p1', 'p1'],
            'parcel_id_assessor': ['p1', 'p1'],
            'recorded_date': pd.to_datetime(['2021-06-17', None]),
            'sale_year': [None, 2021.0],
            'sale_month': [None, 6.0],
            'price': [210000.0, 210000.0],
            'book': ['40', None],
            'page': ['7', None],
            'sale_book': [None, '40'],
            'sale_page': [None, '7'],
        }
    )


def test_sale_period_is_filled_from_the_date_and_never_overwritten():
    df = pd.DataFrame(
        {
            'recorded_date': pd.to_datetime(['2021-06-17', '2019-03-02', None]),
            'sale_year': [None, 2018.0, 2020.0],
            'sale_month': [None, None, 4.0],
        }
    )
    out = derive_sale_period(_state(df)).curated
    assert out['sale_year'].tolist() == [2021.0, 2018.0, 2020.0]
    assert out['sale_month'].tolist() == [6.0, 3.0, 4.0]


def test_dedup_tolerates_a_key_column_the_county_lacks():
    df = _pair()
    key = ['sale_record_kind', 'parcel_id_local', 'price', 'sale_clerk_instrument']
    out = dedup_transactions(_state(df), key_columns=key).curated
    # Different kinds, so both stay; the absent column raised before.
    assert len(out) == 2


def test_deed_and_its_assessor_echo_do_not_share_a_document():
    out = derive_document_id(
        _state(_pair()),
        candidates=[['sale_book', 'sale_page'], ['book', 'page']],
        scope_column='sale_record_kind',
        unscoped_value='deed',
    ).curated
    assert out['sale_document_id'].tolist() == ['40/7', 'assessor_last_sale:40/7']


def test_placeholder_book_and_page_name_no_document():
    # A roll that writes a space (or zeros) where it has no book and
    # page would otherwise name one document for every row.
    df = pd.DataFrame(
        {
            'sale_book': [' ', '0', '000', '40', None],
            'sale_page': [' ', '0', '7', '7', '7'],
        }
    )
    out = derive_document_id(
        _state(df), candidates=[['sale_book', 'sale_page']]
    ).curated
    assert out['sale_document_id'].isna().tolist() == [True, True, True, False, True]
    assert out['sale_document_id'][3] == '40/7'


def test_assessor_rows_of_one_deed_still_share_a_document():
    df = pd.DataFrame(
        {
            'sale_record_kind': ['assessor_last_sale'] * 2,
            'sale_book': ['40', '40'],
            'sale_page': ['7', '7'],
        }
    )
    out = derive_document_id(
        _state(df),
        candidates=[['sale_book', 'sale_page']],
        scope_column='sale_record_kind',
        unscoped_value='deed',
    ).curated
    assert out['sale_document_id'].nunique() == 1


def test_deed_and_its_echo_are_not_a_double_closing():
    df = derive_sale_period(_state(_pair())).curated
    flagged = collapse_double_closings(
        _state(df.copy()), key_column='parcel_id_assessor', output='leg'
    ).curated
    assert flagged['leg'].sum() == 1  # the defect `within` removes
    scoped = collapse_double_closings(
        _state(df.copy()),
        key_column='parcel_id_assessor',
        output='leg',
        within=['sale_record_kind'],
    ).curated
    assert scoped['leg'].sum() == 0


def _set_keep_personal(monkeypatch, keep: bool) -> None:
    """Fix the installation's choice, whatever this machine's config says."""
    import openplaces.config as config

    monkeypatch.setattr(config, 'get_keep_personal_columns', lambda: keep)


def _drop_both(df):
    """The two column steps every curate recipe runs, in their order."""
    from openplaces.io.curator.formatters import (
        drop_personal_columns,
        drop_unregistered_columns,
    )

    return drop_unregistered_columns(drop_personal_columns(_state(df))).curated


def test_only_registered_non_personal_columns_leave_the_build(monkeypatch):
    _set_keep_personal(monkeypatch, False)

    df = pd.DataFrame(
        {
            'price': [1.0],
            'land_value_market_parcel': [2.0],
            'address_source': ['fabricated'],
            'grantor': ['Fabricated Seller'],
            'grantee_address': ['1 Fabricated Way'],
            'owner_name_parcel': ['Fabricated Owner'],
            'Grantee Agent Name': ['Fabricated Agent'],
            'Preparer Name': ['Fabricated Preparer'],
            '_join_id': ['x'],
        }
    )
    assert list(_drop_both(df).columns) == [
        'price',
        'land_value_market_parcel',
        'address_source',
        '_join_id',
    ]


def test_an_installation_may_keep_personal_columns_but_never_raw_headers(
    monkeypatch,
):
    _set_keep_personal(monkeypatch, True)
    df = pd.DataFrame(
        {
            'price': [1.0],
            'grantor': ['Fabricated Seller'],
            'owner_name_parcel': ['Fabricated Owner'],
            'Grantee Agent Name': ['Fabricated Agent'],
            'fabricated_unregistered_field': ['x'],
        }
    )
    assert list(_drop_both(df).columns) == ['price', 'grantor', 'owner_name_parcel']


def test_the_unregistered_step_keeps_registered_personal_columns(monkeypatch):
    # One effect each: the allow-list knows nothing of the setting.
    from openplaces.io.curator.formatters import drop_unregistered_columns

    _set_keep_personal(monkeypatch, False)
    df = pd.DataFrame(
        {'price': [1.0], 'owner_name': ['Fabricated'], 'fabricated_field': ['x']}
    )
    out = drop_unregistered_columns(_state(df)).curated
    assert list(out.columns) == ['price', 'owner_name']


def test_storage_keys_stay(monkeypatch):
    _set_keep_personal(monkeypatch, False)
    df = pd.DataFrame({'price': [1.0], '_join_id': ['x'], 'bbox': ['b']})
    assert list(_drop_both(df).columns) == ['price', '_join_id', 'bbox']


def test_no_recipe_setting_turns_personal_columns_on():
    import inspect

    from openplaces.io.curator.formatters import (
        drop_personal_columns,
        drop_unregistered_columns,
    )

    assert set(inspect.signature(drop_personal_columns).parameters) == {'state'}
    assert set(inspect.signature(drop_unregistered_columns).parameters) == {'state'}


def test_the_old_step_name_runs_the_new_step():
    import warnings

    from openplaces.io.curator import _STEP_REGISTRY, _load_steps
    from openplaces.io.curator.formatters import drop_unregistered_columns
    from openplaces.io.steps import DEPRECATED_STEP_NAMES, find_step

    assert DEPRECATED_STEP_NAMES['keep_registered_columns'] == (
        'drop_unregistered_columns'
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        name, fn = find_step(_STEP_REGISTRY, _load_steps, 'keep_registered_columns')
    assert name == 'drop_unregistered_columns'
    assert fn is drop_unregistered_columns


def test_a_delivery_never_carries_personal_columns():
    import pytest

    from openplaces.io import delivery

    for column in (
        'grantor',
        'grantee',
        'owner_name',
        'owner_name_parcel',
        'owner_address_source',
        'grantor_source',
    ):
        assert delivery._is_personal_column(column), column
    for column in ('price', 'land_value_market_parcel', 'address', 'address_source'):
        assert not delivery._is_personal_column(column), column
    delivery._refuse_personal_columns(['price', 'address'])
    with pytest.raises(delivery.PersonalColumnError):
        delivery._refuse_personal_columns(['price', 'owner_name_parcel'])


def test_an_owner_category_is_no_personal_column():
    # Ruling M26 (2026-11-28): owner_type holds a category, never a
    # name, so a delivery may carry it; owner names still never ship.
    # Ruling M39 (2026-11-30): the two categories' provenance labels
    # pass by their exact names; any other companion is personal.
    import pytest

    from openplaces.io import delivery

    passing = (
        'owner_type',
        'owner_public_code',
        'owner_type_source',
        'owner_public_code_source',
        'buyer_type',
        'seller_type_source',
    )
    for column in passing:
        assert not delivery._is_personal_column(column), column
    for column in ('owner_type_parcel', 'owner_name_source', 'owner_type_all'):
        assert delivery._is_personal_column(column), column
    delivery._refuse_personal_columns(['price', *passing])
    for personal in ('owner_name', 'owner_name_parcel', 'grantee', 'owner_types'):
        with pytest.raises(delivery.PersonalColumnError):
            delivery._refuse_personal_columns(['owner_type', personal])


def test_without_personal_columns_the_owner_category_stays(monkeypatch):
    _set_keep_personal(monkeypatch, False)
    df = pd.DataFrame(
        {
            'price': [1.0],
            'owner_name': ['Fabricated Owner'],
            'owner_type': ['other'],
            'owner_type_source': ['name_without_rule'],
            'owner_type_parcel': ['other'],
            'grantee': ['Fabricated Buyer'],
            'buyer_type': ['other'],
        }
    )
    out = _drop_both(df)
    # The label stays by its exact name (ruling M39); a suffixed form
    # of the category is personal.
    assert list(out.columns) == [
        'price',
        'owner_type',
        'owner_type_source',
        'buyer_type',
    ]


def test_curate_recipe_keeps_party_and_owner_columns_out_of_share(monkeypatch):
    # Runs the shipped recipe's own two column steps over every personal
    # attribute the registry lists and over raw source headers of the
    # kind RETR brings along.
    from openplaces.core.attribute_registry import (
        is_personal_attribute,
        load_registry,
    )

    _set_keep_personal(monkeypatch, False)
    from openplaces.recipe import get_recipe_by_id

    recipe = get_recipe_by_id('US_transaction-openplaces-2026')
    names = [s['step'] for s in recipe['pipeline']]
    start = names.index('drop_personal_columns')
    # After them, nothing may add a column again.
    assert names[start:] == [
        'drop_personal_columns',
        'drop_unregistered_columns',
        'order_columns',
    ]
    assert all(set(s) == {'step'} for s in recipe['pipeline'][start : start + 2])

    personal = [name for name in load_registry().index if is_personal_attribute(name)]
    assert {'grantor', 'grantee', 'owner_name', 'owner_address'} <= set(personal)
    raw = ['Grantor Name', 'Grantee Agent Address', 'Preparer Name', 'Tax Bill Name']
    unregistered = ['grantor_address', 'grantee_address']
    suffixed = [f'{name}_parcel' for name in personal]
    columns = ['price', *personal, *suffixed, *raw, *unregistered]
    df = pd.DataFrame({c: ['fabricated'] for c in columns})
    assert list(_drop_both(df).columns) == ['price']


def _grading_specs(outputs, admin_id=None):
    # The recipe as *admin_id* runs it: each state grades its own
    # vocabulary in a patch, so the specs are read after patching.
    from openplaces.recipe import apply_recipe_patches, get_recipe_by_id

    if isinstance(outputs, str):
        outputs = {outputs}
    recipe = get_recipe_by_id('US_transaction-openplaces-2026')
    if admin_id is not None:
        recipe, _ = apply_recipe_patches(recipe, admin_id)
    return [
        spec
        for step in recipe['pipeline']
        for spec in step.get('indicators', [])
        if spec['output'] in outputs
    ]


def test_national_recipe_grades_no_state_vocabulary():
    # A grade is a statement about one source's vocabulary, so it lives
    # in that state's patch. A state with no patch (North Carolina) runs
    # no grading map at all, and Florida's, Wisconsin's and
    # Massachusetts's maps never reach each other's rows.
    graded = {'sale_arms_length_confidence', 'sale_qualification_group'}
    assert _grading_specs(graded) == []
    assert _grading_specs(graded, 'US-NC-CUR') == []
    massachusetts = _grading_specs(graded, 'US-MA-NTC')
    assert {str(spec['column']) for spec in massachusetts} == {
        str(['source', '_nal_letter'])
    }
    columns = {
        str(spec.get('column', spec.get('columns')))
        for spec in _grading_specs(graded, 'US-WI')
    }
    assert 'sale_qualification_code' not in columns
    florida = _grading_specs(graded, 'US-FL')
    # The DOR's qualification codes, and the kind of conveyance DEP's
    # state land acquisitions state (fill_only, behind the codes).
    assert {spec['column'] for spec in florida} == {
        'sale_qualification_code',
        'conveyance_type',
    }
    assert all(
        spec.get('fill_only') for spec in florida if spec['column'] == 'conveyance_type'
    )


def test_wisconsin_sale_is_graded_from_conveyance_and_relationship():
    from openplaces.io.curator.inferers import derive_indicators

    df = pd.DataFrame(
        {
            'conveyance_type': [
                'Sale',
                'Sale',
                'Sale',
                'Gift',
                'Sale',
                'Trust (conveyance to)',
                'Sale',
                None,
            ],
            'sale_party_relationship': [
                'No relationship',
                'Family',
                'Other',
                'No relationship',
                'Spouses',
                'No relationship',
                None,
                'Family',
            ],
        }
    )
    wanted = {
        '_conveyance_grade',
        '_relationship_grade',
        'sale_arms_length_confidence',
        'sale_qualification_group',
    }
    specs = _grading_specs(wanted, 'US-WI')
    out = derive_indicators(_state(df), indicators=specs).curated
    conf = out['sale_arms_length_confidence']
    # A sale between strangers is the only 1.0; an unlisted conveyance
    # type is not a sale.
    assert conf.tolist()[:6] == [1.0, 0.0, 0.7, 0.0, 0.0, 0.0]
    # Half an answer is not graded.
    assert conf.isna().tolist()[6:] == [True, True]
    assert out['sale_qualification_group'].tolist()[:6] == [
        'qualified',
        'related_parties_family',
        'related_parties_unspecified',
        'not_a_sale',
        'related_parties_family',
        'not_a_sale',
    ]


def test_florida_government_transfers_are_labeled_not_dropped():
    from openplaces.io.curator.inferers import derive_indicators

    df = pd.DataFrame(
        {
            'sale_qualification_code': [
                'Disqualified - transfer to/from government agency',
                '18',
                '01',
                'Disqualified - transfer to/from utility company',
            ],
            'price': [410000.0, 95000.0, 300000.0, 12000.0],
        }
    )
    wanted = {'sale_arms_length_confidence', 'sale_qualification_group'}
    specs = _grading_specs(wanted, 'US-FL')
    out = derive_indicators(_state(df), indicators=specs).curated
    # Every sale stays, with its price; the group says who the party
    # was, and the confidence keeps it out of a market model.
    assert len(out) == len(df)
    assert out['price'].tolist() == df['price'].tolist()
    assert out['sale_qualification_group'].tolist() == [
        'government_transfer',
        'government_transfer',
        'qualified',
        'disqualified',
    ]
    assert out['sale_arms_length_confidence'].tolist() == [0.0, 0.0, 1.0, 0.0]


def test_florida_codes_grade_like_their_labels():
    from pathlib import Path

    import openplaces

    specs = _grading_specs('sale_arms_length_confidence', 'US-FL')
    florida = next(s for s in specs if s['column'] == 'sale_qualification_code')
    labels = pd.read_csv(
        Path(openplaces.__file__).parent
        / 'recipes/US/FL/_all/transaction/fldor/2026'
        / 'US-FL_transaction-fldor-2026_sale-qualification-code-labels.csv',
        dtype=str,
    )
    mapping = florida['mapping']
    for code, label in zip(labels['code'], labels['label']):
        key = f'{int(code):02d}'
        assert mapping.get(key) == mapping.get(label), (key, label)


def test_connecticut_non_usable_codes_are_graded_in_both_spellings():
    from openplaces.io.curator.inferers import derive_indicators
    from openplaces.recipe import apply_recipe_patches, get_recipe_by_id

    recipe, applied = apply_recipe_patches(
        get_recipe_by_id('US_transaction-openplaces-2026'), AdminId('US-CT-TOR')
    )
    assert 'US-CT_transaction-openplaces-2026' in applied
    wanted = {'sale_arms_length_confidence', 'sale_qualification_group'}
    specs = [
        spec
        for step in recipe['pipeline']
        for spec in step.get('indicators', [])
        if spec['output'] in wanted
    ]
    codes = [
        'NU:',
        'NU:07 - Change in Property',
        'NU:7',
        'NU:01 - Family',
        'NU:29',
        'NU:88',
        None,
    ]
    df = pd.DataFrame({'sale_qualification_code': codes})
    out = derive_indicators(_state(df), indicators=specs).curated
    conf = out['sale_arms_length_confidence']
    assert conf.tolist()[:5] == [1.0, 0.7, 0.7, 0.0, 0.0]
    # A code outside OPM's list, and a row without the field, stay
    # missing: neither is the assessor accepting the sale.
    assert conf.isna().tolist()[5:] == [True, True]
    assert out['sale_qualification_group'].tolist()[:5] == [
        'qualified',
        'qualified_parcel_changed',
        'qualified_parcel_changed',
        'related_parties',
        'not_a_sale',
    ]
    # Every labelled spelling grades like its bare number.
    patch = next(s for s in specs if 'NU:' in s.get('mapping', {}))
    for key, grade in patch['mapping'].items():
        if ' - ' in key:
            bare = 'NU:' + str(int(key[3:5]))
            assert patch['mapping'][bare] == grade, key


def test_adams_deed_types_grade_only_what_rules_out_a_market_price():
    from openplaces.io.curator.inferers import derive_indicators
    from openplaces.recipe import apply_recipe_patches, get_recipe_by_id

    recipe, applied = apply_recipe_patches(
        get_recipe_by_id('US_transaction-openplaces-2026'), AdminId('US-CO-AD')
    )
    assert 'US-CO-AD_transaction-openplaces-2026' in applied
    wanted = {'sale_arms_length_confidence', 'sale_qualification_group'}
    specs = [
        spec
        for step in recipe['pipeline']
        for spec in step.get('indicators', [])
        if spec['output'] in wanted
    ]
    df = pd.DataFrame({'doc_type': ['QC', 'PTD', 'DTH', 'WD', 'BLK', None]})
    out = derive_indicators(_state(df), indicators=specs).curated
    conf = out['sale_arms_length_confidence']
    assert conf.tolist()[:3] == [0.0, 0.0, 0.0]
    # A warranty or blanket deed says nothing about arm's length.
    assert conf.isna().tolist()[3:] == [True, True, True]
    assert out['sale_qualification_group'].tolist()[:3] == ['not_a_sale'] * 3


def test_maryland_how_conveyed_is_graded_and_no_data_stays_missing():
    from openplaces.io.curator.inferers import derive_indicators
    from openplaces.recipe import apply_recipe_patches, get_recipe_by_id

    recipe, applied = apply_recipe_patches(
        get_recipe_by_id('US_transaction-openplaces-2026'), AdminId('US-MD-SO')
    )
    assert 'US-MD_transaction-openplaces-2026' in applied
    wanted = {'sale_arms_length_confidence', 'sale_qualification_group'}
    specs = [
        spec
        for step in recipe['pipeline']
        for spec in step.get('indicators', [])
        if spec['output'] in wanted
    ]
    codes = [
        'Private arms-length transfer, Improved (1)',
        'Private arms-length transfer, Vacant at time of sale (2)',
        'Private arms-length transfer, multiple parcel (3)',
        'Private non-arms-length transfer such as a foreclosure, gift or auction (4)',
        'No Data',
    ]
    df = pd.DataFrame({'sale_qualification_code': codes})
    out = derive_indicators(_state(df), indicators=specs).curated
    conf = out['sale_arms_length_confidence']
    assert conf.tolist()[:4] == [1.0, 1.0, 0.7, 0.0]
    assert pd.isna(conf.iloc[4])
    assert out['sale_qualification_group'].tolist()[:4] == [
        'qualified',
        'qualified',
        'qualified_multi_parcel',
        'disqualified',
    ]


def test_clermont_sale_validity_is_graded_and_bypass_stays_missing():
    from openplaces.io.curator.inferers import derive_indicators
    from openplaces.recipe import apply_recipe_patches, get_recipe_by_id

    recipe, applied = apply_recipe_patches(
        get_recipe_by_id('US_transaction-openplaces-2026'), AdminId('US-OH-CL')
    )
    assert 'US-OH-CL_transaction-openplaces-2026' in applied
    wanted = {'sale_arms_length_confidence', 'sale_qualification_group'}
    specs = [
        spec
        for step in recipe['pipeline']
        for spec in step.get('indicators', [])
        if spec['output'] in wanted
    ]
    codes = [
        'VALID SALE',
        'VALID SALE INVOLVING MULTIPLE PARCELS',
        'NEW CONSTRUCTION SALE',
        'NOT VALID',
        'RELATED INDIVIDUALS OR CORPORATIONS',
        'BYPASS FOR MODELING',
        None,
    ]
    df = pd.DataFrame({'sale_qualification_code': codes})
    out = derive_indicators(_state(df), indicators=specs).curated
    conf = out['sale_arms_length_confidence']
    assert conf.tolist()[:5] == [1.0, 0.7, 0.7, 0.0, 0.0]
    assert conf.isna().tolist()[5:] == [True, True]
    assert out['sale_qualification_group'].tolist()[:5] == [
        'qualified',
        'qualified_multi_parcel',
        'qualified_parcel_changed',
        'disqualified',
        'related_parties',
    ]


def test_a_second_source_fills_only_what_the_first_left_missing():
    from openplaces.io.curator.inferers import derive_indicators

    df = pd.DataFrame({'a': ['x', None], 'b': ['y', 'y']})
    specs = [
        {'output': 'grade', 'type': 'value_map', 'column': 'a', 'mapping': {'x': 1.0}},
        {
            'output': 'grade',
            'type': 'value_map',
            'column': 'b',
            'mapping': {'y': 0.0},
            'fill_only': True,
        },
    ]
    out = derive_indicators(_state(df), indicators=specs).curated
    assert out['grade'].tolist() == [1.0, 0.0]


def test_echo_is_flagged_on_exact_month_and_price_only():
    df = pd.concat(
        [
            _pair(),
            pd.DataFrame(
                {
                    'sale_record_kind': ['assessor_last_sale'] * 3,
                    'parcel_id_local': ['p2', 'p1', 'p3'],
                    'sale_year': [2021.0, 2021.0, None],
                    'sale_month': [6.0, 6.0, 6.0],
                    # p2: no deed; p1: a dollar off; p3: no year.
                    'price': [210000.0, 210001.0, 210000.0],
                }
            ),
        ],
        ignore_index=True,
    )
    df = derive_sale_period(_state(df)).curated
    out = flag_sales_matching_other_kind(_state(df), key_column='parcel_id_local')
    flag = out.curated['sale_matches_deed']
    assert pd.isna(flag[0])  # the deed itself
    assert flag[1] == 1.0
    assert flag[2] == 0.0
    assert flag[3] == 0.0
    assert pd.isna(flag[4])
    assert len(out.curated) == 5  # nothing removed
