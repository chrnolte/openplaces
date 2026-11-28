"""The imputation methods and the label a filled cell carries."""

import pandas as pd
import pytest

from openplaces.core.provenance import (
    IMPUTATION_METHODS,
    ImputationMethod,
    ProvenanceLabel,
    UnknownImputationMethodError,
    describe_imputation_methods,
    find_imputation_methods,
    is_carried_through,
    is_imputed,
    label_parts,
    mark_imputed,
    mark_open,
    read_label,
)


def test_every_method_has_a_phrase_and_a_one_line_definition():
    assert set(IMPUTATION_METHODS) == set(ImputationMethod)
    for method, text in IMPUTATION_METHODS.items():
        assert text.definition.strip() and '\n' not in text.definition, method
        assert text.definition.endswith('.'), method
        words = text.phrase.split()
        assert words[0] in ('from', 'as') and len(words) <= 4, method
        assert text.phrase == text.phrase.lower(), method
        assert not set('+()_') & set(text.phrase), method


def test_describe_gives_each_label_and_definition():
    described = describe_imputation_methods()
    assert list(described) == [str(m) for m in ImputationMethod]
    assert described['place_lookup'].label == 'imputed from zip'
    assert described['other_year'].label == 'imputed from different year'
    text = IMPUTATION_METHODS[ImputationMethod.CLASS_LOOKUP].definition
    assert described['class_lookup'].definition == text


def test_an_unknown_method_raises():
    with pytest.raises(UnknownImputationMethodError):
        mark_imputed('fabricatedroll', 'guess')


@pytest.mark.parametrize('empty', [None, pd.NA, ''])
def test_the_word_is_never_written_alone(empty):
    with pytest.raises(ValueError):
        mark_imputed(empty)
    assert mark_imputed(empty, 'class_lookup') == 'imputed from class'


@pytest.mark.parametrize(
    ('route', 'method', 'expected'),
    [
        # The ruled phrases, with the source in brackets.
        ('fldor', 'other_year', 'imputed from different year (fldor)'),
        ('fldor', 'next_year', 'imputed from next year (fldor)'),
        # The ZIP table is what the phrase says: no bracket.
        ('zipcodes', 'place_lookup', 'imputed from zip'),
        (None, 'total_minus_land', 'imputed from total minus land'),
        ('roll1+roll2', 'sum_of_parts', 'imputed from account total (roll1, roll2)'),
        # Two methods: the shared preposition once.
        (
            'imputed from value share (peers by city)',
            'area_rate',
            'imputed from area rate and value share (peers by city)',
        ),
    ],
)
def test_labels_read_as_words(route, method, expected):
    assert mark_imputed(route, method) == expected


def test_details_lanes_and_open_go_in_the_bracket():
    label = mark_imputed(None, 'area_rate', detail='peers by city')
    assert label == 'imputed from area rate (peers by city)'
    assert (
        mark_open(label) == 'imputed from area rate (peers by city, open values only)'
    )
    crossed = mark_imputed('massgis', 'area_rate', lane='parcel')
    assert crossed == 'imputed from area rate (massgis, via parcel)'


def test_marking_twice_changes_nothing():
    once = mark_imputed('fldor', ImputationMethod.NEXT_YEAR)
    assert mark_imputed(once, ImputationMethod.NEXT_YEAR) == once
    assert mark_imputed(once) == once


def test_a_route_with_no_known_method_keeps_the_earlier_form():
    # A value carried from lots curated before methods were named.
    assert mark_imputed('parcel.massgis') == 'parcel.massgis+imputed'


def test_a_model_label_names_its_version():
    label = mark_imputed(
        ProvenanceLabel(sources=('building-imputation-v0.8',)), 'model', open_only=True
    )
    assert label == 'imputed from model (building-imputation-v0.8, open values only)'
    assert read_label(label).sources == ('building-imputation-v0.8',)
    assert 'open' in label_parts(label)


def test_the_result_is_a_plain_string():
    assert type(mark_imputed(None, ImputationMethod.CLASS_LOOKUP)) is str


def test_a_column_rule_names_the_column_it_read():
    label = mark_imputed(None, ImputationMethod.COLUMN_RULE, column='occupancy_type')
    assert label == 'imputed from occupancy type'
    read = read_label(label)
    assert read.imputed and read.methods == ('column_rule',)
    assert read.columns == ('occupancy type',)
    # The method and its column go together.
    with pytest.raises(ValueError):
        mark_imputed(None, ImputationMethod.COLUMN_RULE)
    with pytest.raises(ValueError):
        mark_imputed(None, ImputationMethod.CLASS_LOOKUP, column='occupancy_type')
    # Written once more with a second method, both are named.
    both = mark_imputed(label, ImputationMethod.AREA_RATE)
    assert both == 'imputed from area rate and occupancy type'
    assert read_label(both).columns == ('occupancy type',)


@pytest.mark.parametrize(
    'old',
    [
        'secondary+imputed',
        'secondary_nonresidential_lot+imputed',
        'single_family+imputed',
        'imputed as secondary building',
        'imputed as secondary, nonresidential lot',
        'imputed as single-family',
    ],
)
def test_every_earlier_dwelling_label_still_reads_as_filled(old):
    assert is_imputed([old]).iloc[0]


def test_read_label_reads_both_forms():
    new = read_label('imputed from area rate (massgis, via parcel, open values only)')
    assert new == ProvenanceLabel(
        imputed=True,
        methods=('area_rate',),
        sources=('massgis',),
        lanes=('parcel',),
        open=True,
    )
    old = read_label('parcel.share_city+open+imputed')
    assert old.imputed and old.open and old.lanes == ('parcel',)
    assert read_label('fldor') == ProvenanceLabel(sources=('fldor',))
    assert read_label(None) == ProvenanceLabel()
    assert read_label('imputed from value share and area rate').methods == (
        'area_rate',
        'value_share',
    )


def test_methods_are_found_in_both_forms():
    assert find_imputation_methods('imputed from different year (fldor)') == [
        'other_year'
    ]
    assert find_imputation_methods('total_minus_land+imputed') == ['total_minus_land']
    assert find_imputation_methods('fldor+imputed') == []
    assert find_imputation_methods(None) == []


def test_label_parts_match_the_earlier_form():
    assert label_parts('imputed from zip') >= {'imputed', 'zipcodes'}
    assert label_parts('zipcodes+imputed') == {'zipcodes', 'imputed'}
    new = label_parts('imputed from area rate (nconemap, via parcel, open values only)')
    old = label_parts('parcel.nconemap+open+imputed')
    assert old <= new and new - old == {'area_rate'}


def test_old_and_new_labels_read_alike():
    old = ['fldor+imputed', 'zipcodes+imputed', 'imputed', 'share_x+open+imputed']
    new = [
        'imputed from different year (fldor)',
        'imputed from zip',
        'imputed from class',
        'imputed from value share (peers by city, open values only)',
        # A union of a read and a filled row's labels.
        'parcel.massgis+imputed from zip',
    ]
    assert is_imputed(old).all()
    assert is_imputed(new).all()
    assert not is_imputed(['fldor', 'parcel.massgis', None, 'imputed_rates']).any()
    assert not is_imputed(pd.Series(['nsi', 'x'], dtype='category')).any()


def test_carried_through_reads_both_forms():
    labels = [
        'parcel.massgis',
        'parcel.city+imputed',
        'imputed from area rate (massgis, via parcel)',
        'imputed from zip',
        'nsi',
        None,
    ]
    assert is_carried_through(labels, 'parcel').tolist() == [
        True,
        True,
        True,
        False,
        False,
        False,
    ]
