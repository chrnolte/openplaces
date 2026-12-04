"""Harris County's two-character state class crosswalk.

The statewide TxGIO crosswalk keys on the first letter and reads both
F1 (commercial) and F2 (industrial) as "commercial and industrial". The
HCAD crosswalk splits them and repeats the statewide label for every
other code it names.
"""

import pandas as pd

import openplaces.io.harmonizer.links as links
from openplaces.io.harmonizer import HarmonizeState
from openplaces.path import recipe_path
from openplaces.recipe import get_recipe_by_id

HCAD = 'US-TX-HAR_property-hcad-2026'
TXGIO = 'US-TX_parcel-txgio-2025'


def _table(recipe_id):
    recipe = get_recipe_by_id(recipe_id)
    folder = recipe_path(recipe['admin_id'], recipe['entity'], as_dir=True)
    return pd.read_csv(folder / f'{recipe_id}_tax-class-code-remap.csv', dtype=str)


def test_hcad_crosswalk_splits_commercial_from_industrial_over_statewide():
    codes = ['A1'] * 6 + ['F1', 'F2', 'X1', 'Z4']
    spine = pd.DataFrame(
        {
            'tax_class_code': codes,
            'tax_class_group': ['residential'] * 6
            + ['commercial', 'commercial', 'exempt', None],
            'tax_subclass_group': ['single family'] * 6
            + ['commercial and industrial'] * 2
            + ['totally exempt', None],
        },
        index=pd.Index([f'p{i}' for i in range(len(codes))], name='parcel_id'),
    )
    state = HarmonizeState(
        recipe={}, admin_id=None, verbose=False, timer=None, spine=spine
    )
    out = links._apply_remap_csvs(state, HCAD).spine.set_index('tax_class_code')

    assert out.loc['F1', 'tax_class_group'] == 'commercial'
    assert out.loc['F1', 'tax_subclass_group'] == 'commercial'
    assert out.loc['F2', 'tax_class_group'] == 'industrial'
    assert out.loc['F2', 'tax_subclass_group'] == 'industrial and manufacturing'
    assert out.loc['X1', 'tax_subclass_group'] == 'totally exempt'
    # A code the HCAD table does not name keeps what it had.
    assert pd.isna(out.loc['Z4', 'tax_class_group'])


def test_hcad_crosswalk_repeats_statewide_labels_except_category_f():
    hcad = _table(HCAD)
    state = _table(TXGIO)
    state = state[state['admin_id'].fillna('') == ''].set_index('tax_class_code')

    assert hcad['tax_class_code'].str.len().eq(2).all()
    assert hcad['tax_class_code'].is_unique
    other = hcad[~hcad['tax_class_code'].str.startswith('F')]
    # A2 (mobile home) repeats the statewide A2 row, every other code
    # its letter's.
    key = other['tax_class_code'].where(
        other['tax_class_code'].eq('A2'), other['tax_class_code'].str[0]
    )
    for col in ('tax_class_group', 'tax_subclass_group'):
        assert (other[col].to_numpy() == key.map(state[col]).to_numpy()).all()
