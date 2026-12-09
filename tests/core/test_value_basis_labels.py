"""A value whose basis is inferred says so in its label (ruling M42).

The phrase `basis inferred` goes in the bracket of the value's
`_source` label, observed or filled, and every reader still finds the
source before it: a delivery withholds a restricted source's cells by
that name. Sources here are fabricated.
"""

import pandas as pd
import pytest

from openplaces.core.bracket_phrases import (
    UnknownBracketPhraseError,
    check_bracket_phrase,
    describe_bracket_phrases,
)
from openplaces.core.provenance import (
    IMPUTATION_METHODS,
    ImputationMethod,
    ProvenanceLabel,
    find_route_tokens,
    is_carried_through,
    is_imputed,
    label_parts,
    mark_basis_inferred,
    mark_imputed,
    read_label,
)
from openplaces.core.value_basis import BASIS_INFERRED
from openplaces.io.delivery.redaction import units_supplied


def test_the_phrase_is_listed_and_checked():
    assert BASIS_INFERRED in describe_bracket_phrases()
    assert check_bracket_phrase(BASIS_INFERRED) == BASIS_INFERRED
    with pytest.raises(UnknownBracketPhraseError):
        check_bracket_phrase('basis guessed')


def test_assessment_ratio_is_a_method():
    text = IMPUTATION_METHODS[ImputationMethod.ASSESSMENT_RATIO]
    assert str(ImputationMethod.ASSESSMENT_RATIO) == 'assessment_ratio'
    assert text.phrase == 'from assessment ratio'
    label = mark_imputed('fabroll', 'assessment_ratio')
    assert label == 'imputed from assessment ratio (fabroll)'
    assert read_label(label).methods == ('assessment_ratio',)


@pytest.mark.parametrize(
    ('label', 'expected'),
    [
        ('wiscedu', 'wiscedu (basis inferred)'),
        ('parcel.nconemap', 'parcel.nconemap (basis inferred)'),
        (
            'imputed from account total (wiscedu)',
            'imputed from account total (wiscedu, basis inferred)',
        ),
        ('fabroll+imputed', 'fabroll (basis inferred)+imputed'),
    ],
)
def test_marking_appends_the_phrase_once(label, expected):
    assert mark_basis_inferred(label) == expected
    assert mark_basis_inferred(expected) == expected


@pytest.mark.parametrize('empty', [None, pd.NA, ''])
def test_a_missing_label_stays_missing(empty):
    assert mark_basis_inferred(empty) is empty


def test_an_observed_label_with_the_phrase_reads_its_source():
    read = read_label('wiscedu (basis inferred)')
    assert read == ProvenanceLabel(sources=('wiscedu',), details=(BASIS_INFERRED,))
    assert not read.imputed
    assert label_parts('wiscedu (basis inferred)') == {'wiscedu'}
    crossed = read_label('parcel.nconemap (basis inferred)')
    assert crossed.sources == ('nconemap',) and crossed.lanes == ('parcel',)
    assert label_parts('parcel.nconemap (basis inferred)') == {'parcel', 'nconemap'}


def test_a_union_reads_both_labels():
    label = 'fabroll (basis inferred)+imputed from zip'
    read = read_label(label)
    assert read.imputed
    assert read.sources == ('fabroll',)
    assert read.details == (BASIS_INFERRED,)
    assert read.methods == ('place_lookup',)
    assert label_parts(label) >= {'fabroll', 'imputed', 'zipcodes', 'place_lookup'}
    assert find_route_tokens(label) == ['fabroll']


def test_the_phrase_changes_no_other_reading():
    labels = ['wiscedu (basis inferred)', 'parcel.nconemap (basis inferred)']
    assert not is_imputed(labels).any()
    assert is_carried_through(labels, 'parcel').tolist() == [False, True]
    assert find_route_tokens('parcel.nconemap (basis inferred)+imputed') == [
        'parcel.nconemap',
        'imputed',
    ]


def test_a_fill_from_a_marked_label_keeps_the_phrase():
    label = mark_imputed('wiscedu (basis inferred)', 'sum_of_parts')
    assert label == 'imputed from account total (wiscedu, basis inferred)'
    read = read_label(label)
    assert read.sources == ('wiscedu',) and read.details == (BASIS_INFERRED,)


def test_a_delivery_still_finds_the_source():
    frame = pd.DataFrame(
        {
            'admin3_id': ['US-XX-AAA', 'US-XX-BBB', 'US-XX-CCC'],
            'total_value_market': [1.0, 2.0, 3.0],
            'total_value_market_source': [
                'fabroll (basis inferred)',
                'imputed from assessment ratio (fabroll, basis inferred)',
                'otherroll (basis inferred)',
            ],
        }
    )
    sources = [{'source_id': 'fabroll', 'attributes': ['total_value_market']}]
    supplied = units_supplied(frame, sources, 'admin3_id')
    assert supplied == {'fabroll': {'US-XX-AAA', 'US-XX-BBB'}}
