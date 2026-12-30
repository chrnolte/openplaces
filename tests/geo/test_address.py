"""Tests for address-number range handling in `geo/address.py`.

A raw address number like '704-706' (a standard multi-unit/multi-family deed
notation) must survive `normalize_address_components` intact -- the generic
`clean_text` punctuation stripping used for every other component would
otherwise squash it into the unmatchable digit string '704706'.
"""

import pytest

from openplaces.geo.address import (
    _parse_fallback,
    canonicalize_for_match,
    get_address_format,
    harmonize_address_case,
    lookup_postal_city,
    match_streets,
    normalize_address_components,
    parse_address,
    parse_address_components,
    split_number_range,
)


def test_digit_range_is_preserved():
    result = normalize_address_components(
        address_street='Broadway', address_number='704-706'
    )
    assert result['address_number'] == '704-706'


def test_range_with_trailing_letter_is_preserved():
    result = normalize_address_components(
        address_street='Sycamore St', address_number='36-36A'
    )
    assert result['address_number'] == '36-36A'


def test_non_range_number_is_unaffected():
    result = normalize_address_components(
        address_street='Main St', address_number='123'
    )
    assert result['address_number'] == '123'


def test_three_part_range_falls_back_to_plain_cleaning():
    # Not a two-part range -- behaves exactly as before the fix.
    result = normalize_address_components(
        address_street='Main St', address_number='38-40-42'
    )
    assert result['address_number'] == '384042'


def test_non_range_punctuation_falls_back_to_plain_cleaning():
    result = normalize_address_components(
        address_street='Main St', address_number='38 REAR'
    )
    assert result['address_number'] == '38 REAR'


def test_split_number_range():
    assert split_number_range('704-706') == ('704', '706')
    assert split_number_range('36-36A') == ('36', '36A')


def test_split_number_range_returns_none_for_non_range():
    assert split_number_range('123') is None
    assert split_number_range('38-40-42') is None
    assert split_number_range('') is None
    assert split_number_range(None) is None


def test_parse_address_preserves_range_via_usaddress_path():
    # A well-formed full address string usaddress tags cleanly (the primary
    # path, _parse_cached) -- confirms the fix at the tagged-component
    # cleaning step, not just normalize_address_components downstream.
    result = parse_address('704-706 Broadway', admin1_id='US')
    assert result.components['address_number'] == '704-706'

    result = parse_address('57-59 Sycamore St', admin1_id='US')
    assert result.components['address_number'] == '57-59'


def test_parse_fallback_preserves_leading_range():
    # Directly exercises the regex fallback path (used when usaddress
    # raises RepeatedLabelError), which has its own independent
    # whole-string clean_text call that would otherwise squash the range
    # before the number is ever pulled out.
    parsed = _parse_fallback('704-706 Broadway Extra Words Here', 'US')
    assert parsed['address_number'] == '704-706'


def test_parse_fallback_plain_number_unaffected():
    parsed = _parse_fallback('123 Main St', 'US')
    assert parsed['address_number'] == '123'


# Real MA deed-vs-parcel spelling mismatches found while investigating the
# transaction-linkage match rate: the transaction source truncates or
# informally abbreviates these street suffixes/words, while MassGIS parcel
# data uses the fuller or differently-abbreviated form.
def test_terr_matches_terrace_abbreviation():
    assert canonicalize_for_match('Gilman Ter', 'US') == canonicalize_for_match(
        'Gilman Terr', 'US'
    )


def test_blv_matches_blvd_abbreviation():
    a = canonicalize_for_match('Powder House Blv', 'US')
    b = canonicalize_for_match('Powder House Blvd', 'US')
    assert a == b


def test_pkw_matches_pkwy_abbreviation():
    a = canonicalize_for_match('Alewife Brook Pkw', 'US')
    b = canonicalize_for_match('Alewife Brook Pkwy', 'US')
    assert a == b


def test_pk_matches_park_abbreviation():
    assert canonicalize_for_match('Wesley Pk', 'US') == canonicalize_for_match(
        'Wesley Park', 'US'
    )


def test_powderhouse_matches_powder_house_phrase():
    a = canonicalize_for_match('Powderhouse Terr', 'US')
    b = canonicalize_for_match('Powder House Terr', 'US')
    assert a == b


# No country means no country: a caller that states none (admin1_id
# None) gets no country's tables, parser or postal lookup, and 'US'
# behaves as it always did. Every address below is invented.
def test_no_country_abbreviates_nothing():
    kwargs = dict(
        address_street='NORTH ELM STREET',
        address_number='12',
        unit_number='APARTMENT 4B',
    )
    none = normalize_address_components(**kwargs)
    assert none['address_street'] == 'NORTH ELM STREET'
    assert none['unit_number'] == 'APARTMENT 4B'
    us = normalize_address_components(**kwargs, admin1_id='US')
    assert us['address_street'] == 'N ELM ST'
    assert us['unit_number'] == 'APT 4B'


def test_no_country_keeps_the_state_code_unvalidated():
    # 'BY' is a German level-2 code and no US state: with a country it
    # is held against that country's list, with none against no list.
    def state(admin1_id):
        return normalize_address_components(
            'ELM STREET', state='BY', admin1_id=admin1_id
        )['state']

    assert state(None) == 'BY'
    assert state('DE') == 'BY'
    assert state('US') == ''


def test_no_country_matches_no_street_through_the_tables():
    assert canonicalize_for_match('NORTH ELM STREET') == 'NORTH ELM STREET'
    assert canonicalize_for_match('NORTH ELM STREET', 'US') == 'N ELM ST'
    # Equal only through the USPS tables (phrase, suffix, noise token).
    pairs = [
        ('OLD US 64', 'OLD UNITED STATES HIGHWAY 64'),
        ('ELM STREET NULL NULL NULL', 'ELM ST'),
    ]
    for a, b in pairs:
        assert canonicalize_for_match(a) != canonicalize_for_match(b)
        assert not match_streets(a, b)
        assert match_streets(a, b, admin1_id='US')
    # Spelling similarity alone still matches, whatever the country.
    assert match_streets('NORTH ELM STREET', 'NORTH ELM STRET')


def test_no_country_parses_nothing_on_the_auto_backend():
    text = '12 NORTH ELM STREET, FERNVALE, NC 28599'
    none = parse_address(text)
    assert none.metadata == {'parser': 'none', 'version': None, 'status': 'fallback'}
    assert all(v is None for v in none.components.values())
    assert none.address_raw == text
    assert none.address_normalized == '12 NORTH ELM STREET FERNVALE NC 28599'
    assert all(v is None for v in parse_address_components(text).values())

    us = parse_address(text, admin1_id='US')
    assert us.metadata['parser'] == 'usaddress'
    assert us.components['postal_code'] == '28599'
    assert us.components['state'] == 'NC'
    assert us.address_normalized == '12 N ELM ST, FERNVALE, NC 28599'
    assert us.address_formatted == '12 N Elm St, Fernvale, NC 28599'


def test_no_country_forced_usaddress_tags_but_applies_no_tables():
    # The caller asked for the parser by name, not for a country.
    result = parse_address('12 NORTH ELM STREET', backend='usaddress')
    assert result.components['address_number'] == '12'
    assert result.address_normalized == '12 NORTH ELM STREET'
    assert result.address_formatted == '12 North Elm Street'


def test_no_country_formats_with_the_default_row_and_no_unit_sign():
    assert get_address_format(None) == get_address_format('FR')
    # No unit table: a bare identifier cannot be told from a designator.
    assert harmonize_address_case('NORTH ELM STREET', '12', '4B') == (
        '12 North Elm Street 4B'
    )
    assert harmonize_address_case('NORTH ELM STREET', '12', '4B', admin1_id='US') == (
        '12 N Elm St #4B'
    )


def test_no_country_five_digits_are_no_zip_code():
    pytest.importorskip('zipcodes')
    assert lookup_postal_city('02459') is None
    assert lookup_postal_city('02459', None) is None
    assert lookup_postal_city('02459', 'DE') is None
    match = lookup_postal_city('02459', 'US')
    assert match is not None and match.state == 'MA'
