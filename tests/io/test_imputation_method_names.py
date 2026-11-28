"""No imputation method is spelled like a part readers look for.

Readers find a source, a lane or a place reference by whole token
parts (`io.delivery.redaction`, the recipes' `has_token` indicators,
`decide_dwellings` rule 3), so a method named like one of them would
be read as one.
"""

from pathlib import Path

import pytest
import yaml

import openplaces
from openplaces.core.provenance import (
    CLIPPED_MARKER,
    IMPUTED_MARKER,
    NOT_ON_ROLL,
    OPEN_MARKER,
    describe_imputation_methods,
)
from openplaces.core.schema import ENTITY_TYPES
from openplaces.geo.address import POSTAL_CITY_BACKENDS
from openplaces.io.delivery import redaction
from openplaces.io.delivery.terms import known_source_ids

METHODS = frozenset(describe_imputation_methods())


def _has_token_values(node, found):
    if isinstance(node, dict):
        if node.get('type') == 'has_token':
            found.update(str(v) for v in node.get('values') or ())
        for value in node.values():
            _has_token_values(value, found)
    elif isinstance(node, list):
        for value in node:
            _has_token_values(value, found)


def test_no_method_is_a_source_id():
    assert not METHODS & known_source_ids()


def test_no_method_is_an_entity_name_place_reference_or_qualifier():
    reserved = {str(e) for e in ENTITY_TYPES} | set(POSTAL_CITY_BACKENDS)
    reserved |= {
        OPEN_MARKER,
        CLIPPED_MARKER,
        IMPUTED_MARKER,
        NOT_ON_ROLL,
        redaction.WITHHELD,
    }
    assert not METHODS & reserved
    assert redaction.OPEN == OPEN_MARKER


def test_no_method_starts_like_an_entity_qualified_source():
    # redaction._names_source reads `<entity>_<source id>` as a source.
    entities = {str(e) for e in ENTITY_TYPES}
    assert not {m for m in METHODS if m.partition('_')[0] in entities}


def test_no_method_is_a_token_a_recipe_indicator_looks_for():
    root = Path(openplaces.__file__).parent / 'recipes'
    found: set[str] = set()
    for path in root.rglob('*.yaml'):
        text = path.read_text(encoding='utf-8')
        if 'has_token' in text:
            _has_token_values(yaml.safe_load(text), found)
    assert found, 'expected the building recipes to use has_token'
    assert not METHODS & found


def test_redaction_reads_every_method_as_unspecific():
    assert METHODS <= redaction._UNSPECIFIC


@pytest.mark.parametrize(
    ('old', 'new', 'derived'),
    [
        # Rule 5's place exemption: the ZIP table, in either form.
        ('zipcodes+imputed', 'imputed from zip', False),
        # Rule 5's open exemption.
        (
            'parcel.city+open+imputed',
            'imputed from area rate (peers by city, via parcel, open values only)',
            False,
        ),
        # An estimate learned from the unit's values.
        (
            'parcel.city+imputed',
            'imputed from area rate (peers by city, via parcel)',
            True,
        ),
    ],
)
def test_redaction_rule_five_reads_both_forms_alike(old, new, derived):
    source = {'source_id': 'fabricatedroll', 'reasons': ['fabricated']}
    test = redaction._derived_by(source, frozenset({'fabricatedroll'}))
    assert test(redaction._tokens(old)) is derived
    assert test(redaction._tokens(new)) is derived


def test_a_source_in_the_bracket_is_found_by_redaction():
    tokens = redaction._tokens('imputed from different year (fabricatedroll)')
    assert 'fabricatedroll' in tokens
    assert redaction.IMPUTED in tokens
