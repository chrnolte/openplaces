"""Texas state code crosswalks: two characters where the Comptroller does.

The statewide table names the categories the Comptroller's Property
Classification Guide (March 2026) defines at two characters (Exhibit 1,
and J1 to J9 in Exhibit 5) beside the one-letter rows, which stay as
the fallback for codes a district defines on its own. County copies
repeat the statewide table.
"""

from pathlib import Path

import pandas as pd

import openplaces

TX = Path(openplaces.__file__).parent / 'recipes' / 'US' / 'TX'
STATEWIDE = (
    TX / '_all/parcel/txgio/2025/US-TX_parcel-txgio-2025_tax-class-code-remap.csv'
)
COMPTROLLER = {
    'C1',
    'C2',
    'D1',
    'D2',
    'F1',
    'F2',
    'G1',
    'G2',
    'G3',
    'L1',
    'L2',
    'M1',
    'M2',
    *(f'J{i}' for i in range(1, 10)),
}


def _unscoped():
    table = pd.read_csv(STATEWIDE, dtype=str)
    return table[table['admin_id'].fillna('') == ''].drop(columns='admin_id')


def test_statewide_two_character_keys_are_the_comptrollers_and_a2():
    keys = _unscoped()['tax_class_code']
    assert keys.is_unique
    assert set(keys[keys.str.len() == 2]) == COMPTROLLER | {'A2'}
    assert set(keys[keys.str.len() == 1]) >= set('ABCDEFGJLMOX')


def test_a2_is_a_mobile_home_except_in_kleberg():
    # A district code, not the Comptroller's, but one meaning across
    # Texas: NSI's manufactured homes sit on most A2 parcels.
    table = pd.read_csv(STATEWIDE, dtype=str)
    a2 = table[table['tax_class_code'] == 'A2'].set_index(
        table.loc[table['tax_class_code'] == 'A2', 'admin_id'].fillna('')
    )
    assert a2.loc['', 'tax_subclass_group'] == 'mobile home'
    assert pd.isna(a2.loc['US-TX-KLE', 'tax_subclass_group'])


def test_commercial_and_industrial_are_split():
    table = _unscoped().set_index('tax_class_code')
    assert table.loc['F1', 'tax_subclass_group'] == 'commercial'
    assert 'industrial' in table.loc['F2', 'tax_subclass_group']
    assert 'industrial' not in table.loc['F1', 'tax_subclass_group']


def test_cameron_stays_on_the_letter_labels_until_its_building_types_land():
    # Maintainer's decision 2026-10-18: Cameron's Office or Retail is to
    # come from its own building data, not from the cohort's mode.
    table = pd.read_csv(STATEWIDE, dtype=str)
    letters = _unscoped().set_index('tax_class_code')
    held = table[table['admin_id'] == 'US-TX-CAM'].set_index('tax_class_code')
    assert set(held.index) == COMPTROLLER
    for code, row in held.iterrows():
        assert (
            row['tax_subclass_group'] == letters.loc[code[0], 'tax_subclass_group']
        ), code


def test_county_copies_repeat_the_statewide_table():
    statewide = _unscoped().reset_index(drop=True)
    copies = [
        p
        for p in TX.glob('*/_all/*/*/*/*tax-class-code-remap.csv')
        if p.parts[-6] not in ('_all', 'HAR')
    ]
    assert copies
    for path in copies:
        pd.testing.assert_frame_equal(
            pd.read_csv(path, dtype=str), statewide, obj=path.name
        )
