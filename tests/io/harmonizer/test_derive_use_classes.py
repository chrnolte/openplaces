"""Tests for the derive_use_classes harmonize step (tax_class_label)."""

import pandas as pd

import openplaces.io.harmonizer.attributes as attrs
from openplaces.io.harmonizer import HarmonizeState
from openplaces.recipe import get_recipe_by_id


def _state(spine):
    return HarmonizeState(
        recipe={'recipe_id': 'US_parcel-spine-2026'},
        admin_id='US-MA-MI',
        verbose=False,
        timer=None,
        spine=spine,
    )


def test_ma_use_code_remap_103_is_manufactured_home():
    table = get_recipe_by_id(
        'US-MA_parcel-massgis-2025_tax-class-code-remap', dtype=str
    )
    by_code = table.set_index(table.columns[0])
    assert by_code.loc['103', 'tax_class_group'] == 'residential'
    # Case-insensitive 'MOBILE|MANUFACTURED' keyword vote depends on this.
    assert 'manufactured' in by_code.loc['103', 'tax_subclass_group'].lower()
    assert by_code.loc['101', 'tax_subclass_group'].lower().startswith('single')


def test_combines_both_columns():
    spine = pd.DataFrame(
        {
            'tax_class_description': ['residential', 'residential', None],
            'tax_subclass_description': [
                'manufactured home',
                'single family',
                'Vacant',
            ],
        }
    )
    state = attrs.derive_use_classes(_state(spine))
    combined = state.spine['tax_class_label'].astype(str)
    assert combined[0] == 'residential | manufactured home'
    assert combined[1] == 'residential | single family'
    # tax_class_description is genuinely missing here (None), not empty -- falls back to
    # tax_subclass_description alone, no 'n/a' filler.
    assert combined[2] == 'Vacant'


def test_empty_strings_are_treated_as_missing():
    spine = pd.DataFrame(
        {
            'tax_class_description': ['', 'residential', '  '],
            'tax_subclass_description': ['', '', 'single family'],
        }
    )
    state = attrs.derive_use_classes(_state(spine))
    combined = state.spine['tax_class_label']
    assert pd.isna(combined[0])  # both empty -> missing, not ' | '
    assert combined[1] == 'residential'  # subgroup empty -> group alone
    assert combined[2] == 'single family'  # group whitespace-only -> subgroup alone


def test_falls_back_to_use_group_only():
    spine = pd.DataFrame({'tax_class_description': ['residential', 'commercial']})
    state = attrs.derive_use_classes(_state(spine))
    assert list(state.spine['tax_class_label']) == ['residential', 'commercial']


def test_falls_back_to_use_subgroup_only():
    spine = pd.DataFrame({'tax_subclass_description': ['Single Family', 'Retail']})
    state = attrs.derive_use_classes(_state(spine))
    assert list(state.spine['tax_class_label']) == ['Single Family', 'Retail']


def test_noop_when_neither_present():
    spine = pd.DataFrame({'parcel_id_local': ['A']})
    state = attrs.derive_use_classes(_state(spine))
    assert 'tax_class_label' not in state.spine.columns


def test_noop_when_spine_is_none():
    state = attrs.derive_use_classes(_state(None))
    assert state.spine is None


def test_extra_column_extends_the_label():
    """A third source column joins the label without displacing the first two.

    Motivating case: a county whose land-use column is a land *segment*
    type carrying no occupancy signal, while its structure description
    names the building type.
    """
    spine = pd.DataFrame(
        {
            'tax_class_description': ['HOMESITE', 'CROPLAND', 'LOT'],
            'tax_subclass_description': [None, None, None],
            'building_style': ['DOUBLE WIDE MOHO', None, 'RANCH'],
        }
    )
    out = (
        attrs.derive_use_classes(
            _state(spine),
            columns=[
                'tax_class_description',
                'tax_subclass_description',
                'building_style',
            ],
        )
        .spine['tax_class_label']
        .astype('string')
    )

    assert out.iloc[0] == 'HOMESITE | DOUBLE WIDE MOHO'
    assert out.iloc[1] == 'CROPLAND'  # no style -> land use alone
    assert out.iloc[2] == 'LOT | RANCH'


def test_extra_column_alone_still_labels():
    """A row with only the extra column populated is not dropped."""
    spine = pd.DataFrame(
        {
            'tax_class_description': [None],
            'tax_subclass_description': [None],
            'building_style': ['DOUBLE WIDE MOHO'],
        }
    )
    out = (
        attrs.derive_use_classes(
            _state(spine),
            columns=[
                'tax_class_description',
                'tax_subclass_description',
                'building_style',
            ],
        )
        .spine['tax_class_label']
        .astype('string')
    )
    assert out.iloc[0] == 'DOUBLE WIDE MOHO'


def test_default_columns_unchanged_when_extra_absent():
    """Omitting `columns` keeps the historical two-column behaviour."""
    spine = pd.DataFrame(
        {
            'tax_class_description': ['residential'],
            'tax_subclass_description': ['single family'],
        }
    )
    out = attrs.derive_use_classes(_state(spine)).spine['tax_class_label']
    assert out.astype('string').iloc[0] == 'residential | single family'


def test_code_column_fills_only_where_the_crosswalk_did_not():
    """The raw code is a fallback, never an addition.

    20 recipes map a use_*_code but only 5 ship a crosswalk for it, so the
    code has to reach the label where nothing crosswalked it -- without
    adding a second label value where something did, which would fragment
    the cohorts keyed on tax_class_label.
    """
    spine = pd.DataFrame(
        {
            'tax_class_description': ['residential', None, '', None],
            'tax_class_code': ['A1', 'B2', 'C1', None],
            'tax_subclass_description': ['single family', None, None, None],
            'tax_subclass_code': ['RS', 'RMH', None, 'RL'],
        }
    )
    combined = attrs.derive_use_classes(_state(spine)).spine['tax_class_label']
    # Crosswalk fired: the codes contribute nothing.
    assert combined[0] == 'residential | single family'
    # No crosswalked value at all: both codes carry the label.
    assert combined[1] == 'B2 | RMH'
    # Group code alone (empty string counts as missing).
    assert combined[2] == 'C1'
    # Subgroup code alone -- the Galveston County, TX case.
    assert combined[3] == 'RL'


def test_flat_column_list_still_ignores_code_columns():
    """A recipe naming plain columns must not pick up codes implicitly."""
    spine = pd.DataFrame(
        {
            'tax_class_description': [None],
            'tax_class_code': ['A1'],
            'tax_subclass_description': [None],
            'tax_subclass_code': ['RS'],
        }
    )
    combined = attrs.derive_use_classes(
        _state(spine), columns=['tax_class_description', 'tax_subclass_description']
    ).spine['tax_class_label']
    assert pd.isna(combined[0])


def test_labeled_column_withholds_the_raw_code_fallback():
    # The coalesced label may fall back to a code; the labeled one may not.
    # A keyword ruleset reads the second, because it matches English text
    # and a code reaching it is inert at best and a false match at worst.
    spine = pd.DataFrame(
        {
            'tax_class_description': ['Residential', None, None],
            'tax_class_code': ['R1', '03-MFR-CONST(04-COND/TWN/DUP-SFR)', None],
        }
    )
    state = attrs.derive_use_classes(
        _state(spine), columns=[['tax_class_description', 'tax_class_code']]
    )
    combined = state.spine['tax_class_label'].astype(object)
    labeled = state.spine['tax_class_text'].astype(object)

    # Row 0 has the crosswalked vocabulary: both columns carry it.
    assert combined[0] == 'Residential'
    assert labeled[0] == 'Residential'
    # Row 1 only has a code: it groups, but it must not reach a text rule.
    assert combined[1] == '03-MFR-CONST(04-COND/TWN/DUP-SFR)'
    assert pd.isna(labeled[1])
    # Row 2 has neither.
    assert pd.isna(combined[2]) and pd.isna(labeled[2])


def test_labeled_column_can_be_switched_off():
    spine = pd.DataFrame(
        {'tax_class_description': ['Residential'], 'tax_class_code': ['R1']}
    )
    state = attrs.derive_use_classes(
        _state(spine),
        columns=[['tax_class_description', 'tax_class_code']],
        labeled_column=None,
    )
    assert 'tax_class_text' not in state.spine.columns


def test_a_single_column_group_appears_in_both_labels():
    # building_style is listed as a bare column, not a code fallback, so
    # withholding fallbacks must not drop it.
    spine = pd.DataFrame(
        {'tax_class_description': ['Residential'], 'building_style': ['Single Wide MH']}
    )
    state = attrs.derive_use_classes(
        _state(spine), columns=['tax_class_description', 'building_style']
    )
    assert state.spine['tax_class_label'].astype(object)[0] == (
        'Residential | Single Wide MH'
    )
    assert state.spine['tax_class_text'].astype(object)[0] == (
        'Residential | Single Wide MH'
    )
