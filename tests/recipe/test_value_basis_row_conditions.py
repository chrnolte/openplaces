"""Row conditions and derivations of value columns in the state recipes.

Ruling M40b: one column holds one value basis, and a `_market` cell is
written only on rows where the source states market for that row.
Florida and Massachusetts copy a mixed column to its `_market` name on
those rows; Wisconsin derives its market parts from the row's own
assessment ratio (M42, 2026-12-04) and adds managed-forest land to the
assessed values only. The frames below are fabricated.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import openplaces
from openplaces.core.value_basis import find_basisless_value_columns
from openplaces.io.transform import apply_transformations

RECIPES = Path(openplaces.__file__).parent / 'recipes'

FL_GIO = [
    'US/FL/_all/parcel/floridagio/2025/US-FL_parcel-floridagio-2025.yaml',
    'US/FL/_all/parcel/floridagio/2026/US-FL_parcel-floridagio-2026.yaml',
    'US/FL/_all/parcel/floridagio/202611/US-FL_parcel-floridagio-202611.yaml',
]
FL_DOR = 'US/FL/_all/property/fldor/2026/US-FL_property-fldor-2026.yaml'
MA_PARCEL = 'US/MA/_all/parcel/massgis/2025/US-MA_parcel-massgis-2025.yaml'
MA_PANEL = 'US/MA/_all/property/massgis/panel2025/US-MA_property-massgis-panel2025.yaml'
WI_V11 = 'US/WI/_all/parcel/wiscedu/v11/US-WI_parcel-wiscedu-v11.yaml'
WI_V4 = 'US/WI/_all/parcel/wiscedu/v4/US-WI_parcel-wiscedu-v4.yaml'
NE = 'US/NE/_all/parcel/nebraskamap/2026/US-NE_parcel-nebraskamap-2026.yaml'
NC_ONEMAP = 'US/NC/_all/parcel/nconemap/2025/US-NC_parcel-nconemap-2025.yaml'
NC_PITT_PANEL = (
    'US/NC/PIT/_all/property/nconemap/panel2026/'
    'US-NC-PIT_property-nconemap-panel2026.yaml'
)

# Source fields a value transformation reads and nothing after it, so
# the recipe drops them before the table is saved (round 2, item 5).
WORKING_VALUE_COLUMNS = [
    (FL_DOR, 'market_value_classified_use'),
    (WI_V11, 'mfl_value'),
    (NE, 'ag_land_value'),
]

# Chapter land, and multiple-use codes with chapter land as a
# secondary use (0X6, 0X7, 0X8).
CHAPTER_LAND = ['6', '7', '8', '06', '07', '08'] + [
    f'0{main}{chapter}' for main in '12345' for chapter in '678'
]


def _load(relative):
    return yaml.safe_load((RECIPES / relative).read_text(encoding='utf-8'))


def _steps(layer, output):
    return [s for s in layer.get('transformations') or [] if s.get('output') == output]


@pytest.mark.parametrize(
    'relative', [*FL_GIO, FL_DOR, MA_PARCEL, MA_PANEL, WI_V11, WI_V4, NE]
)
def test_recipe_states_a_basis_for_every_value_column(relative):
    assert find_basisless_value_columns(_load(relative)) == []


@pytest.mark.parametrize('relative', FL_GIO)
def test_floridagio_writes_no_market_land_or_improvement(relative):
    # The layer carries no JV_CLASS_USE, so no row says its land is
    # at market.
    recipe = _load(relative)
    outputs = {s.get('output') for s in recipe.get('transformations') or []}
    assert not outputs & {'land_value_market', 'improvement_value_market'}
    assert 'land_value_market' not in recipe['columns']


def test_fldor_copies_land_where_no_classified_use():
    recipe = _load(FL_DOR)
    land = _steps(recipe, 'land_value_market')[0]
    assert land['type'] == 'copy_where'
    assert land['input'] == 'land_value_assessed'
    assert land['where'] == [
        {'column': 'market_value_classified_use', 'missing': True},
        {'column': 'tax_year', 'at_least': 2009},
    ]
    (improvement,) = _steps(recipe, 'improvement_value_market')
    assert 'land_value_market' in improvement['inputs']
    assert recipe['derived_columns']['improvement_value_market'] == 'total_minus_land'

    # The NAL leaves JV_CLASS_USE blank where no land is classified;
    # before 2009 the field is absent, so a blank says nothing.
    df = pd.DataFrame(
        {
            'total_value_market': [300_000.0, 200_000.0],
            'land_value_assessed': [100_000.0, 50_000.0],
            'special_feature_value_market': [10_000.0, 0.0],
            'market_value_classified_use': [np.nan, np.nan],
            'land_value_use': [np.nan, np.nan],
            'tax_year': [2025, 2008],
        }
    )
    out = apply_transformations(df, recipe, silent=True)
    assert out['land_value_market'].tolist()[0] == 100_000.0
    assert out['land_value_market'].iloc[1:].isna().all()
    assert out['improvement_value_market'].iloc[0] == 190_000.0
    assert out['improvement_value_market'].iloc[1:].isna().all()


def test_fldor_derives_market_land_on_classified_rows():
    # The maintainer's ruling "m40e FL classified rows": market land
    # is LND_VAL with its classified-use part AV_CLASS_USE replaced by
    # the roll's just value of that land, JV_CLASS_USE, from 2009 on.
    recipe = _load(FL_DOR)
    df = pd.DataFrame(
        {
            'total_value_market': [500_000.0, 90_000.0, 400_000.0],
            'land_value_assessed': [30_000.0, 8_000.0, 30_000.0],
            'special_feature_value_market': [0.0, 0.0, 0.0],
            'market_value_classified_use': [400_000.0, 90_000.0, 300_000.0],
            'land_value_use': [20_000.0, 8_000.0, 20_000.0],
            'tax_year': [2025, 2025, 2008],
        }
    )
    out = apply_transformations(df, recipe, silent=True)
    assert out['land_value_market'].iloc[0] == 410_000.0
    assert out['land_value_market'].iloc[1] == 90_000.0
    # A roll before 2009 is not filled.
    assert pd.isna(out['land_value_market'].iloc[2])
    assert out['improvement_value_market'].iloc[0] == 90_000.0
    assert out['improvement_value_market'].iloc[1] == 0.0
    assert pd.api.types.is_numeric_dtype(out['land_value_market'])
    assert 'land_value_market_classified' in recipe['drop_columns']
    assert recipe['derived_columns']['land_value_market'] == {
        'method': 'classified_use',
        'where': [
            {'column': 'land_value_use', 'at_least': 0},
            {'column': 'tax_year', 'at_least': 2009},
        ],
    }


def _ma_frame():
    return pd.DataFrame(
        {
            'land_value_assessed': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            'total_value_assessed': [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0],
            'tax_class_code': ['101', '601', '720', '805', None, '0130', '0717'],
        }
    )


@pytest.mark.parametrize('relative', [MA_PARCEL, MA_PANEL])
def test_ma_market_copies_skip_chapter_land(relative):
    recipe = _load(relative)
    layer = recipe['additional_layers'][0] if relative == MA_PARCEL else recipe
    for output, source in (
        ('land_value_market', 'land_value_assessed'),
        ('total_value_market', 'total_value_assessed'),
    ):
        (step,) = _steps(layer, output)
        assert step['type'] == 'copy_where'
        assert step['input'] == source
        assert step['where'] == {
            'column': 'tax_class_code',
            'not_startswith': CHAPTER_LAND,
        }
    out = apply_transformations(_ma_frame(), layer, silent=True)
    stated = [True, False, False, False, False, True, False]
    assert out['land_value_market'].notna().tolist() == stated
    assert out['total_value_market'].notna().tolist() == stated
    assert out.loc[0, 'land_value_market'] == 1.0
    assert out.loc[5, 'total_value_market'] == 60.0
    # A row-conditioned copy is a stated value, not a derived one.
    assert 'land_value_market' not in (recipe.get('derived_columns') or {})


def _wi_frame(with_mfl=True):
    # The last row is a parcel of two classes: its market total is
    # stated, but no part is derived on it.
    df = pd.DataFrame(
        {
            'land_value_assessed': [20_000.0, 5_000.0, 10_000.0, np.nan, 30_000.0],
            'improvement_value_assessed': [80_000.0, 0.0, 30_000.0, np.nan, 60_000.0],
            'total_value_assessed': [100_000.0, 5_000.0, 40_000.0, 0.0, 90_000.0],
            'total_value_market': [110_000.0, np.nan, 50_000.0, 0.0, 90_000.0],
            # PROPCLASS lists every class on the parcel.
            'tax_class_description': ['1', '5', '2', '4', '1,6'],
        }
    )
    if with_mfl:
        df['mfl_value'] = [np.nan, 3_000.0, 2_000.0, 1_000.0, np.nan]
    return df


@pytest.mark.parametrize('relative', [WI_V11, WI_V4])
def test_wi_market_parts_follow_the_row_ratio(relative):
    recipe = _load(relative)
    assert recipe['derived_columns'] == {
        'land_value_market': 'assessment_ratio',
        'improvement_value_market': 'assessment_ratio',
    }
    for scaled, assessed in (
        ('_land_value_scaled', 'land_value_assessed'),
        ('_improvement_value_scaled', 'improvement_value_assessed'),
    ):
        (step,) = _steps(recipe, scaled)
        assert step['type'] == 'scale_by_ratio'
        assert step['input'] == assessed
        assert step['numerator'] == 'total_value_market'
        assert step['denominator'] == 'total_value_assessed'
        assert scaled in recipe['drop_columns']
    for output in ('land_value_market', 'improvement_value_market'):
        (step,) = _steps(recipe, output)
        assert step['type'] == 'copy_where'
        assert step['where'] == {
            'column': 'tax_class_description',
            'in': ['1', '2', '3', '6', '7'],
        }

    out = apply_transformations(
        _wi_frame(with_mfl=relative == WI_V11), recipe, silent=True
    )
    # No market part where the market total is missing, the assessed
    # total is not above 0, or the parcel has several classes.
    for output in ('land_value_market', 'improvement_value_market'):
        assert out[output].notna().tolist() == [True, False, True, False, False]
    parts = out['land_value_market'] + out['improvement_value_market']
    stated = out['total_value_market'].notna() & parts.notna()
    assert (parts[stated] - out['total_value_market'][stated]).abs().max() <= 1
    # The ratio reads the stated land and total, before managed forest
    # land is added.
    assert out.loc[2, 'land_value_market'] == pytest.approx(12_500.0)
    assert out.loc[2, 'improvement_value_market'] == pytest.approx(37_500.0)


def test_wi_v11_adds_managed_forest_to_assessed_values_only():
    recipe = _load(WI_V11)
    names = [s.get('output') for s in recipe['transformations']]
    first_mfl = names.index('_mfl_value_or_zero')
    assert names.index('_land_value_scaled') < first_mfl
    assert names.index('_improvement_value_scaled') < first_mfl
    assert '_mfl_value_or_zero' in recipe['drop_columns']
    for step in recipe['transformations']:
        if step.get('output', '').endswith('_market'):
            used = [step.get('input'), *(step.get('inputs') or [])]
            assert 'mfl_value' not in used
            assert '_mfl_value_or_zero' not in used

    out = apply_transformations(_wi_frame(), recipe, silent=True)
    # Missing MFL counts as 0; a missing assessed value stays missing.
    assert out['land_value_assessed'].tolist()[:3] == [20_000.0, 8_000.0, 12_000.0]
    assert pd.isna(out.loc[3, 'land_value_assessed'])
    assert out['total_value_assessed'].tolist() == [
        100_000.0,
        8_000.0,
        42_000.0,
        1_000.0,
        90_000.0,
    ]
    # The market total stays as stated, and its parts exclude MFL.
    assert out.loc[2, 'total_value_market'] == 50_000.0
    assert out.loc[2, 'land_value_market'] + out.loc[
        2, 'improvement_value_market'
    ] == pytest.approx(50_000.0)


@pytest.mark.parametrize('relative', [NC_ONEMAP, NC_PITT_PANEL])
def test_nconemap_copies_values_where_the_row_states_market(relative):
    recipe = _load(relative)
    df = pd.DataFrame(
        {
            'total_value_assessed': [100.0, 200.0, 300.0, 400.0],
            'land_value_assessed': [10.0, 20.0, 30.0, 40.0],
            'improvement_value_assessed': [90.0, 180.0, 270.0, 360.0],
            'value_type': pd.Categorical(['Market', 'Assessed', 'Appraised', None]),
        }
    )
    out = apply_transformations(df, recipe, silent=True)
    for market_column, assessed_column in (
        ('total_value_market', 'total_value_assessed'),
        ('land_value_market', 'land_value_assessed'),
        ('improvement_value_market', 'improvement_value_assessed'),
    ):
        market = out[market_column]
        assert market.notna().tolist() == [True, False, False, False]
        assert market.iloc[0] == out[assessed_column].iloc[0]
    # Land and improvement share the parcel value's label by inference.
    assert {'land_value_market', 'improvement_value_market'} <= set(
        recipe['basis_inferred']
    )


def test_ne_adds_agricultural_land_to_assessed_land():
    recipe = _load(NE)
    (step,) = _steps(recipe, 'land_value_assessed')
    assert step['type'] == 'aggregate'
    assert step['operation'] == 'sum'
    assert step['inputs'] == ['land_value_assessed', 'ag_land_value']
    df = pd.DataFrame(
        {
            'land_value_assessed': [1_000.0, np.nan, 2_000.0, np.nan],
            'ag_land_value': [500.0, 700.0, np.nan, np.nan],
        }
    )
    out = apply_transformations(df, {'transformations': [step]}, silent=True)
    assert out['land_value_assessed'].tolist()[:3] == [1_500.0, 700.0, 2_000.0]
    assert pd.isna(out.loc[3, 'land_value_assessed'])


@pytest.mark.parametrize(('relative', 'column'), WORKING_VALUE_COLUMNS)
def test_working_value_columns_never_leave_ingest(relative, column):
    recipe = _load(relative)
    assert column in recipe['columns']
    read = [
        s
        for s in recipe.get('transformations') or []
        if column in (s.get('inputs') or [])
        or column == s.get('input')
        or column in str(s.get('where'))
    ]
    assert read, f'{column} is read by no transformation'
    assert column in recipe['drop_columns']
