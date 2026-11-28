"""Tests for the attribute registry: unique names and entity/stage filtering.

The registry is the authoritative list of canonical attribute names across every
entity type and pipeline stage. Names must stay unique (the loader indexes by
name), and `get_attributes` must scope by entity type while always including the
shared (blank entity_type) rows.
"""

import re

import pytest

from openplaces.core.attribute_registry import (
    _REGISTRY_PATH,
    GLOBAL_SCOPE,
    NEED_SEPARATOR,
    TIME_CLASSES,
    RegistryValueError,
    describe_scope_gap,
    find_columns_outside_scope,
    get_agg_func,
    get_attribute_order,
    get_attributes,
    get_data_type,
    get_needs,
    get_null_placeholder,
    get_scope,
    get_time_class,
    list_rows_without_need,
    load_registry,
    parse_scope,
    validate_registry,
)


def test_registry_names_unique():
    assert load_registry().index.is_unique


def test_source_suffix_falls_back_to_base_without_registry_row():
    # year_built_source has no CSV row of its own -- it's a provenance
    # sidecar of the registered year_built attribute, and both accessors
    # must recognize that generically.
    assert get_agg_func('year_built_source') == 'first'
    assert get_data_type('year_built_source') == 'categorical'


def test_source_suffix_fallback_requires_registered_base():
    assert get_agg_func('totally_made_up_source') is None
    assert get_data_type('totally_made_up_source') is None


def test_get_null_placeholder():
    assert get_null_placeholder('year_built') == 0
    assert get_null_placeholder('address') is None


def test_get_attributes_parcel_includes_shared_excludes_other_entities():
    parcel = get_attributes(entity_type='parcel')
    # parcel-specific
    assert 'owner_name' in parcel.index
    assert 'last_sale_price' in parcel.index
    # shared (blank entity_type) are always included
    assert 'land_value' in parcel.index
    assert 'address' in parcel.index
    # transaction-only must not leak in
    assert 'grantor' not in parcel.index


def test_get_attributes_stage_filter():
    curate = get_attributes(stage='curate')
    assert 'occupancy_type' in curate.index
    # an ingest/general (blank stage) attribute is not returned for a stage query
    assert 'land_value' not in curate.index


def test_fractional_sort_ranks_are_not_truncated():
    # The CSV orders the land-value variants with sub-ranks under one
    # parent rank (20.1, 20.2, 20.3 under land_value's 20). Casting the
    # rank to int collapsed all four onto 20, so the intended order fell
    # back to whatever order the columns arrived in.
    assert get_attribute_order('land_value') == 20
    assert get_attribute_order('land_value_exempt') == 20.1
    assert get_attribute_order('land_value_taxable') == 20.2
    assert get_attribute_order('land_value_preferential') == 20.3
    ranks = [
        get_attribute_order(name)
        for name in (
            'land_value',
            'land_value_exempt',
            'land_value_taxable',
            'land_value_preferential',
        )
    ]
    assert ranks == sorted(ranks)
    assert len(set(ranks)) == len(ranks)


def test_unset_sort_rank_is_none():
    assert get_attribute_order('totally_made_up_attribute') is None


def test_registry_header_is_pinned():
    header = _REGISTRY_PATH.read_text(encoding='utf-8').splitlines()[0]
    assert header.split(',') == [
        'name',
        'description',
        'unit',
        'data_type',
        'aggregation',
        'sort',
        'entity_type',
        'stage',
        'null_placeholder',
        'time_class',
        'scope',
        'need',
    ]


def test_needs_register_vocabulary_is_pinned():
    assert TIME_CLASSES == ('constant', 'series', 'single vintage')
    assert GLOBAL_SCOPE == 'global'
    reg = load_registry()
    assert set(reg['time_class']) <= set(TIME_CLASSES)
    for cell in reg['scope']:
        places = parse_scope(cell)
        assert places is None or all(len(p.levels) in (1, 2) for p in places)


def test_scope_names_places_not_bare_words():
    assert parse_scope('global') is None
    assert [str(p) for p in parse_scope('US-FL;CO')] == ['US-FL', 'CO']
    for cell in ('country', 'state', 'US-NC-CUR', 'global;US', 'US,CO', 'us', ''):
        with pytest.raises(ValueError):
            parse_scope(cell)


def test_find_columns_outside_scope_and_its_invitation():
    # elevation is global; holding_agency has so far been confirmed in
    # Florida only; a county inside it is covered, another state is not.
    assert get_scope('holding_agency') == 'US-FL'
    assert (
        find_columns_outside_scope(['elevation', 'holding_agency'], 'US-FL-LAK') == {}
    )
    gaps = find_columns_outside_scope(
        ['elevation', 'holding_agency', 'not_registered'], 'US-TX'
    )
    assert gaps == {'holding_agency': 'US-FL'}
    assert find_columns_outside_scope(['holding_agency'], None) == gaps
    text = describe_scope_gap(
        'holding_agency', 'US-FL', 'US-TX_transaction-x-2026', 'US-TX'
    )
    assert 'so far been confirmed for US-FL' in text
    assert 'widen the scope' in text


def test_every_need_id_has_the_register_form():
    # Whether each id exists in the needs register cannot be tested
    # from here (plans/ is not part of the package); its form can.
    for cell in load_registry()['need'].dropna():
        for need_id in cell.split(NEED_SEPARATOR):
            assert re.fullmatch(r'(P|PR|T|B|DW|F|W|TR|AD|RS|S)-\d{2}', need_id), cell


def test_typed_accessors():
    assert get_time_class('elevation') == 'constant'
    assert get_scope('elevation') == 'global'
    assert get_needs('elevation') == ('P-03',)
    assert get_needs('totally_made_up_attribute') == ()
    assert get_time_class('totally_made_up_attribute') is None


def test_list_rows_without_need_returns_the_blank_need_rows():
    reg = load_registry()
    listed = list_rows_without_need()
    assert list(listed.index) == list(reg.index[reg['need'].isna()])
    assert listed['need'].isna().all()
    assert 'owner_name' in listed.index
    assert 'land_value' not in listed.index


def _registry_with(**values):
    reg = load_registry().head(2).copy()
    for column, value in values.items():
        reg[column] = value
    return reg


@pytest.mark.parametrize(
    'values',
    [
        {'time_class': 'annual'},
        {'time_class': None},
        {'scope': 'county'},
        {'scope': None},
        {'need': 'P-1'},
        {'need': 'P-01,P-02'},
        {'need': 'X-01'},
    ],
)
def test_out_of_vocabulary_values_fail_loudly(values):
    with pytest.raises(RegistryValueError, match=next(iter(values))):
        validate_registry(_registry_with(**values))


def test_valid_values_pass():
    validate_registry(_registry_with(need='P-01;PR-06;S-18'))
