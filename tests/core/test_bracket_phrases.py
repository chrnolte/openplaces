"""Every phrase a step can put in a label's bracket is registered.

`core.bracket_phrases.BRACKET_PHRASES` is the one list (ruling M35,
2026-11-30). These tests collect what the code and the recipes can
write and check each against it, so a new phrase fails here until it
is listed with its meaning.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest
import yaml

from openplaces.core import provenance
from openplaces.core.bracket_phrases import (
    BRACKET_PHRASES,
    UnknownBracketPhraseError,
    check_bracket_phrase,
    describe_bracket_phrases,
)
from openplaces.core.provenance import ImputationMethod, mark_imputed, read_label

SRC = Path(provenance.__file__).resolve().parents[1]
RECIPES = SRC / 'recipes'
TIER_KEYS = ('group_tiers', 'share_group_tiers')


def _module_name(path: Path) -> str:
    parts = path.relative_to(SRC.parent).with_suffix('').parts
    return '.'.join(parts)


def _detail_writes():
    """(path, expression) of every `detail=` given to mark_imputed."""
    for path in sorted(SRC.rglob('*.py')):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = (
                func.attr
                if isinstance(func, ast.Attribute)
                else getattr(func, 'id', None)
            )
            if name != 'mark_imputed':
                continue
            for keyword in node.keywords:
                if keyword.arg == 'detail':
                    yield path, keyword.value


def _walk(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key, item
            yield from _walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk(item)


def _recipes():
    for path in sorted(RECIPES.rglob('*.yaml')):
        try:
            loaded = yaml.safe_load(path.read_text(encoding='utf-8'))
        except yaml.YAMLError:
            continue
        if loaded is not None:
            yield path, loaded


def _recipe_tiers():
    tiers = []
    for _path, recipe in _recipes():
        for key, item in _walk(recipe):
            if key in TIER_KEYS and isinstance(item, list):
                tiers.extend(t for t in item if isinstance(t, list) and t)
    return tiers


def test_every_detail_the_code_writes_is_listed():
    from openplaces.io.curator.land_value import _peer_words

    # The default tiers of impute_land_value, and those recipes name.
    tiers = [
        ['address_street', 'city'],
        ['city', '_is_residential'],
        ['land_use_class'],
        ['city', '_size_band', '_coverage_band'],
        ['_is_residential'],
        *_recipe_tiers(),
    ]
    seen = 0
    for path, expression in _detail_writes():
        seen += 1
        if isinstance(expression, ast.Constant):
            phrases = [expression.value]
        elif isinstance(expression, ast.Name):
            module = importlib.import_module(_module_name(path))
            phrases = [getattr(module, expression.id)]
        elif (
            isinstance(expression, ast.Call)
            and getattr(expression.func, 'id', None) == '_peer_words'
        ):
            phrases = [
                _peer_words(tier, other) for tier in tiers for other in (False, True)
            ]
        else:
            pytest.fail(
                f'{path.name}: a detail this test cannot read '
                f'({ast.unparse(expression)}); teach the test to collect it.'
            )
        for phrase in phrases:
            assert check_bracket_phrase(phrase) == phrase, (path.name, phrase)
    # dwellings.py and land_value.py write details today.
    assert seen >= 2


def test_items_provenance_writes_itself_are_listed():
    for item in (
        provenance._OPEN_ITEM,
        provenance._CLIPPED_ITEM,
        f'{provenance._VIA}parcel',
    ):
        assert check_bracket_phrase(item) == item


def test_labels_in_recipes_carry_listed_phrases_only():
    for path, recipe in _recipes():
        for _key, item in _walk(recipe):
            if not (isinstance(item, str) and item.startswith('imputed ')):
                continue
            for detail in read_label(item).details:
                assert check_bracket_phrase(detail) == detail, (path.name, item)


@pytest.mark.parametrize(
    'phrase',
    [
        'address point in no outline',
        'peers by',
        'peers by street, city',
        'open values only+',
        'score 0.8',
    ],
)
def test_check_refuses_unlisted_and_malformed(phrase):
    with pytest.raises(UnknownBracketPhraseError):
        check_bracket_phrase(phrase)


def test_mark_imputed_refuses_an_unlisted_detail():
    with pytest.raises(UnknownBracketPhraseError):
        mark_imputed(None, ImputationMethod.AREA_RATE, detail='a new caveat')
    label = mark_imputed(
        None, ImputationMethod.AREA_RATE, detail='peers by street and city'
    )
    assert label == 'imputed from area rate (peers by street and city)'


def test_every_phrase_has_a_meaning_and_no_separator():
    described = describe_bracket_phrases()
    assert len(described) == len(BRACKET_PHRASES)
    for phrase, meaning in described.items():
        assert phrase == phrase.lower()
        assert not any(char in phrase for char in ',+()')
        assert meaning.strip().endswith('.')
