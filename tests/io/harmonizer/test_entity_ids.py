"""Stable entity ids for a non-spatial spine (io.harmonizer.entity_ids).

Every id and value below is fabricated.
"""

import pandas as pd
import pytest

from openplaces.io.harmonizer.entity_ids import (
    choose_id_column,
    merge_on_id,
    mint_ids,
    normalize_issued_id,
    select_latest_vintage,
)

ADMIN = 'US-XX-ABC'


def _roll(numbers, **columns):
    return pd.DataFrame({'account': numbers, 'source': 'roll', **columns})


def test_two_publications_of_one_number_normalize_alike():
    values = pd.Series(['12-34 ab', '12_34__AB', ' 12.34.ab. '])
    assert normalize_issued_id(values).tolist() == ['12-34-AB'] * 3


def test_separator_positions_are_part_of_the_number():
    # Map 12, block A, lot 1, unit 2 is not map 12, block A, lot 12.
    values = pd.Series(['12_A_1_2', '12_A_12'])
    assert normalize_issued_id(values).is_unique


def test_blank_and_all_zero_numbers_are_not_numbers():
    values = pd.Series(['', '000-00', None, '0', ' - '])
    assert normalize_issued_id(values).isna().all()


def test_the_id_is_the_admin_unit_and_the_issued_number():
    ids, report = mint_ids(_roll(['a 1', 'A-2']), ADMIN, 'account', 'roll')
    assert ids.tolist() == ['US-XX-ABC_A-1', 'US-XX-ABC_A-2']
    assert report == {'n_without_number': 0, 'n_repeated': 0, 'n_exact_duplicates': 0}


def test_ids_do_not_depend_on_row_order():
    rows = _roll(['A1', 'A2', 'A3'], value=[1.0, 2.0, 3.0])
    forward, _ = mint_ids(rows, ADMIN, 'account', 'roll')
    shuffled = rows.iloc[[2, 0, 1]]
    backward, _ = mint_ids(shuffled, ADMIN, 'account', 'roll')
    assert dict(zip(rows['value'], forward)) == dict(zip(shuffled['value'], backward))


def test_a_repeated_number_gets_a_suffix_ordered_by_content_not_position():
    rows = _roll(['A1'] * 2 + [f'B{i}' for i in range(200)], value=range(202))
    ids, report = mint_ids(rows, ADMIN, 'account', 'roll')
    assert ids.is_unique
    assert sorted(ids[:2]) == ['US-XX-ABC_A1', 'US-XX-ABC_A1_2']
    assert report['n_repeated'] == 2
    flipped = rows.iloc[[1, 0, *range(2, 202)]]
    again, _ = mint_ids(flipped, ADMIN, 'account', 'roll')
    assert dict(zip(rows['value'], ids)) == dict(zip(flipped['value'], again))


def test_exact_duplicate_rows_share_one_id():
    rows = _roll(['A1', 'A1', 'A2'], value=[5.0, 5.0, 6.0])
    ids, report = mint_ids(rows, ADMIN, 'account', 'roll')
    assert ids.tolist() == ['US-XX-ABC_A1', 'US-XX-ABC_A1', 'US-XX-ABC_A2']
    assert report['n_exact_duplicates'] == 1


def test_the_account_column_is_the_one_that_repeats_least():
    # The lot's PIN sits on every unit of a lot; the account number on
    # one row each. Listed first or not, the PIN is not chosen.
    rows = pd.DataFrame(
        {
            'pin': [f'LOT{i // 10}' for i in range(100)],
            'account': [f'A{i}' for i in range(100)],
            'empty': [None] * 100,
        }
    )
    assert choose_id_column(rows, ('empty', 'pin', 'account', 'absent')) == 'account'
    assert choose_id_column(rows, ('absent',)) is None


def test_a_source_with_no_account_number_is_named_by_content_not_refused():
    # Ten units on each of ten lots and no better column: the number
    # repeats on every row, so it names no unit.
    rows = _roll([f'LOT{i // 10}' for i in range(100)], unit=range(100))
    with pytest.warns(UserWarning, match='issues no account number'):
        ids, report = mint_ids(rows, ADMIN, 'account', 'roll')
    assert ids.is_unique
    assert ids.str.startswith('US-XX-ABC_roll:').all()
    assert report['n_coarse_numbers'] == 100


def test_only_the_latest_roll_year_of_a_panel_is_kept():
    rows = pd.DataFrame(
        {
            'account': ['A1', 'A1', 'A2', 'A3'],
            'tax_year': [2024, 2025, 2025, 2009],
        }
    )
    latest, n_dropped = select_latest_vintage(rows)
    # A3 was retired in 2009: it is not revived with its last values.
    assert latest['account'].tolist() == ['A1', 'A2'] and n_dropped == 2
    same, none = select_latest_vintage(rows.assign(tax_year=2025))
    assert len(same) == 4 and none == 0
    assert select_latest_vintage(rows.drop(columns='tax_year'))[1] == 0


def test_rows_stamped_with_different_years_are_not_a_panel():
    # Each row is its own property with its own roll year (units split
    # off Wisconsin's statewide layer): nothing repeats, nothing goes.
    rows = pd.DataFrame(
        {
            'parcel_id_local': ['U1', 'U2', 'U3', 'U4'],
            'tax_year': [2024, 2024, 2024, 2025],
        }
    )
    kept, n_dropped = select_latest_vintage(rows)
    assert len(kept) == 4 and n_dropped == 0
    # The same years on a key that repeats are a panel.
    panel = rows.assign(parcel_id_local=['U1', 'U1', 'U2', 'U1'])
    kept, n_dropped = select_latest_vintage(panel)
    assert kept['parcel_id_local'].tolist() == ['U1'] and n_dropped == 3


def _yearly_rolls(keys_by_year):
    return pd.DataFrame(
        [
            {'parcel_id_local': key, 'tax_year': year}
            for year, keys in keys_by_year.items()
            for key in keys
        ]
    )


def test_a_panel_whose_key_format_changed_mid_panel_is_still_a_panel():
    # Ten old-format years of 40 accounts, then three years in a new
    # format: 400 earlier rows repeat no key of the latest roll, the
    # 2024 roll repeats 38 of its 40.
    old = [f'{i:013d}' for i in range(40)]
    new = [f'N{i:09d}' for i in range(40)]
    rows = _yearly_rolls(
        {
            **{year: old for year in range(2012, 2022)},
            2022: new,
            2023: new,
            2024: new,
            2025: new[2:] + ['N900000001', 'N900000002'],
        }
    )
    kept, n_dropped = select_latest_vintage(rows)
    assert (kept['tax_year'] == 2025).all() and len(kept) == 40
    assert n_dropped == len(rows) - 40


def test_a_multi_year_table_of_different_properties_is_not_a_panel():
    # Each property stamped with the year its record was last
    # touched: two years, no account in both.
    rows = _yearly_rolls(
        {
            2023: [f'A{i}' for i in range(30)],
            2024: [f'B{i}' for i in range(50)],
            2025: [f'C{i}' for i in range(5)] + ['A1'],
        }
    )
    kept, n_dropped = select_latest_vintage(rows)
    assert len(kept) == len(rows) and n_dropped == 0


def test_a_single_year_roll_passes_through():
    rows = _yearly_rolls({2025: [f'A{i}' for i in range(10)]})
    kept, n_dropped = select_latest_vintage(rows)
    assert len(kept) == 10 and n_dropped == 0
    with_gap = rows.assign(tax_year=rows['tax_year'].where(rows.index > 2))
    kept, n_dropped = select_latest_vintage(with_gap)
    assert len(kept) == 10 and n_dropped == 0


def test_split_units_keep_the_numbers_that_do_name_one_unit():
    # A parcel layer that repeats the lot's number on every unit of one
    # stack, and gives the units of another their own.
    rows = _roll(['LOT'] * 30 + [f'U{i}' for i in range(30)], unit=range(60))
    ids, report = mint_ids(
        rows, ADMIN, 'account', 'layer:units', repeats_by_content=True
    )
    assert ids.is_unique
    assert ids[30:].tolist() == [f'US-XX-ABC_U{i}' for i in range(30)]
    assert ids[:30].str.startswith('US-XX-ABC_layer:units:').all()
    assert report['n_coarse_numbers'] == 30


def test_rows_differing_only_in_owner_fields_are_one_property():
    # One account repeated on a row per co-owner, each row carrying the
    # account's full value; the second account has two real units.
    rows = _roll(
        ['LOT'] * 3 + ['LOT2'] * 2,
        land_value_market=[100.0, 100.0, 100.0, 50.0, 60.0],
        owner_name=['Owner A', 'Owner B', 'Owner C', 'Owner D', 'Owner D'],
        owner_postal_code=['00001', '00002', '00003', '00004', '00004'],
    )
    for by_content in (False, True):
        ids, _ = mint_ids(
            rows, ADMIN, 'account', 'layer:units', repeats_by_content=by_content
        )
        assert ids[:3].nunique() == 1
        assert ids[3:].nunique() == 2
        merged = merge_on_id(rows, ids, 'property_id')
        assert merged['land_value_market'].sum() == 210.0
    # The ids do not depend on whether the build kept the owner columns.
    stripped = rows.drop(columns=['owner_name', 'owner_postal_code'])
    with_owner, _ = mint_ids(rows, ADMIN, 'account', 'u', repeats_by_content=True)
    without, _ = mint_ids(stripped, ADMIN, 'account', 'u', repeats_by_content=True)
    assert with_owner.tolist() == without.tolist()


def test_a_row_without_a_number_is_named_by_its_content():
    rows = _roll([None, 'A2'], value=[1.0, 2.0])
    ids, report = mint_ids(rows, ADMIN, 'account', 'roll')
    assert ids[0].startswith('US-XX-ABC_roll:')
    assert report['n_without_number'] == 1
    again, _ = mint_ids(rows.iloc[[1, 0]], ADMIN, 'account', 'roll')
    assert again[0] == ids[0]


def test_two_sources_with_the_same_ids_merge_into_one_row_each():
    county = pd.DataFrame(
        {'account': ['A1', 'A2'], 'rooms': [5, None], 'source': 'county'}
    )
    state = pd.DataFrame(
        {
            'account': ['a1', ' a2', 'a3.'],
            'rooms': [9, 4, 7],
            'use': ['R', 'R', 'C'],
            'source': 'state',
        }
    )
    rows = pd.concat([county, state], ignore_index=True)
    ids = pd.concat(
        [
            mint_ids(county, ADMIN, 'account', 'county')[0],
            mint_ids(state, ADMIN, 'account', 'state')[0],
        ],
        ignore_index=True,
    )
    merged = merge_on_id(rows, ids, 'property_id')

    assert merged.index.name == 'property_id'
    assert list(merged.index) == ['US-XX-ABC_A1', 'US-XX-ABC_A2', 'US-XX-ABC_A3']
    # The first source wins a cell; the second fills what it left empty.
    assert merged['rooms'].tolist() == [5, 4, 7]
    assert merged['use'].tolist() == ['R', 'R', 'C']
    assert merged['source'].tolist() == ['county+state', 'county+state', 'state']
