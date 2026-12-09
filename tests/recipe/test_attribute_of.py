"""The shared column reader: which registry attribute a column is a form of.

`attribute_of` is read by the curate steps that keep or drop columns by
the registry, by the delivery's personal-column test and by the column
reports in `flow`. The table pins the 32 names of groups C and D of
plans/same-column-steps-for-every-entity.md: curated columns that are
forms of a registered attribute (a modifier, a provenance suffix, a
qualifier) and so need no registry row of their own.
"""

import pytest

from openplaces.core.attribute_registry import load_registry
from openplaces.core.constants import STORAGE_KEYS
from openplaces.recipe import attribute_of, is_known_column

#: Group C: modifiers and a source's own `_source` field (15).
MODIFIER_FORMS = {
    'occupancy_group_building_nsi_all': 'occupancy_group',
    'occupancy_group_footprint_fema_all': 'occupancy_group',
    'occupancy_type_building_nsi_all': 'occupancy_type',
    'occupancy_type_footprint_fema_all': 'occupancy_type',
    'parcel_id_local_all': 'parcel_id_local',
    'tax_class_label_parcel_all': 'tax_class_label',
    'improvement_value_market_per_area': 'improvement_value_market',
    'total_value_market_per_area': 'total_value_market',
    'structure_value_per_area': 'structure_value',
    'structure_value_building_nsi_per_area': 'structure_value',
    'structure_value_full_building_nsi_per_area': 'structure_value_full',
    'improvement_value_market_parcel_whole_per_area': (
        'improvement_value_market_parcel_whole'
    ),
    'address_original': 'address',
    'city_original': 'city',
    'year_built_source_footprint_ncdps': 'year_built',
}

#: Group D: qualifiers, a radius, a vintage, a census geography, a
#: decay (17).
QUALIFIED_FORMS = {
    'building_footprint_share_500m': 'building_footprint_share',
    'building_footprint_share_1000m': 'building_footprint_share',
    'building_footprint_share_5000m': 'building_footprint_share',
    'coastal_water_share_50m': 'coastal_water_share',
    'coastal_water_share_2500m': 'coastal_water_share',
    'protected_land_share_2010_5000m': 'protected_land_share',
    'census_tract_id_2016': 'census_tract_id',
    'census_blockgroup_id_2016': 'census_blockgroup_id',
    'postal_code_2016': 'postal_code',
    'household_income_median_block_group_2012_2016': 'household_income_median',
    'population_asian_share_block_group_2012_2016': 'population_asian_share',
    'population_black_share_block_group_2012_2016': 'population_black_share',
    'population_hispanic_share_block_group_2012_2016': 'population_hispanic_share',
    'population_mixed_race_share_block_group_2012_2016': (
        'population_mixed_race_share'
    ),
    'population_native_american_share_block_group_2012_2016': (
        'population_native_american_share'
    ),
    'population_pacific_islander_share_block_group_2012_2016': (
        'population_pacific_islander_share'
    ),
    'population_gravity_index_exp_c4': 'population_gravity_index',
}


def test_the_table_holds_the_32_names_of_groups_c_and_d():
    assert len(MODIFIER_FORMS) == 15
    assert len(QUALIFIED_FORMS) == 17
    registered = load_registry().index
    for column in {**MODIFIER_FORMS, **QUALIFIED_FORMS}:
        # Each is a form, never a row of its own.
        assert column not in registered, column


@pytest.mark.parametrize(
    ('column', 'attribute'), sorted({**MODIFIER_FORMS, **QUALIFIED_FORMS}.items())
)
def test_each_form_resolves_to_its_registered_attribute(column, attribute):
    assert attribute in load_registry().index
    assert attribute_of(column) == attribute
    assert is_known_column(column)


@pytest.mark.parametrize(
    'column',
    [
        'fabricated_nonsense_column',
        'fabricated_nonsense_column_500m',
        'fabricated_nonsense_column_source',
        'keyword_class',
        'is_transacted',
        'land_use_review',
        'footprint_fema_id_all',
    ],
)
def test_a_name_no_rule_reaches_is_not_known(column):
    assert attribute_of(column) not in load_registry().index
    assert not is_known_column(column)


def test_a_registered_name_is_its_own_attribute():
    # An exact row wins over every rule: stripping `_fema` and then
    # `_per_parcel` would read these two wrongly.
    for column in ('n_footprints_fema_per_parcel', 'n_parcels_per_footprint_fema'):
        assert attribute_of(column) == column


def test_the_renamed_fema_id_list_resolves_to_the_footprint_id():
    # footprint_fema_id_all, renamed 2026-11-29, read nothing; the new
    # name is the id plus source suffix plus `_all`.
    from openplaces.io.harmonizer.attributes.polygon import linked_ids_column

    assert linked_ids_column('footprint', 'footprint_fema') == 'footprint_id_fema_all'
    assert linked_ids_column('parcel', 'parcel') == 'parcel_id_all'
    assert attribute_of('footprint_id_fema_all') == 'footprint_id'


def test_a_conflict_column_is_a_form_of_its_attribute():
    # The `{col}_conflict` convention: no row of its own.
    assert 'land_use_class_conflict' not in load_registry().index
    assert attribute_of('land_use_class_conflict') == 'land_use_class'


def test_sidecars_and_provenance_suffixes_read_as_before():
    assert attribute_of('year_built_source') == 'year_built'
    assert attribute_of('improvement_value_market_parcel') == 'improvement_value_market'
    assert (
        attribute_of('at_sale_total_value_market_source')
        == 'at_sale_total_value_market'
    )
    assert attribute_of('building_id_nsi') == 'building_id'


def test_storage_keys_are_exempt():
    assert set(STORAGE_KEYS) == {'geometry', '_join_id', 'bbox'}
    for column in STORAGE_KEYS:
        assert attribute_of(column) == column
        assert is_known_column(column)


def test_an_unregistered_personal_name_keeps_its_prefix():
    # The personal test reads an unregistered name by its prefix, so
    # the fallback must not strip it to something else.
    assert attribute_of('grantor_fabricated_field') == 'grantor_fabricated_field'
    assert attribute_of('owner_fabricated_field_source') == 'owner_fabricated_field'
