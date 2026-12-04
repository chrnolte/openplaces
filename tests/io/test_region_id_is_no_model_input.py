"""Design limit L31: a region id is never an input of the hub's models.

An installation may assign `land_value_region_id` to parcels (ruling
M41, 2026-12-03) so that a valuation model can choose its training rows
by region. The hub's own models (building imputation) must not read it:
region type and distance to a core are inputs, region ids are not.
"""

from __future__ import annotations

import pytest

from openplaces.io import building_imputation as bi
from openplaces.io.curator.formatters import unregistered_columns

REGION_ID = 'land_value_region_id'


@pytest.mark.parametrize(
    'spec', [*bi.TARGETS, bi.MANUFACTURED_VALUE], ids=lambda spec: spec.column
)
def test_no_imputation_model_reads_the_region_id(spec):
    inputs = bi.input_columns(spec)
    assert not [column for column in inputs if 'region_id' in column]


def test_the_region_id_is_no_evidence_or_location_input():
    assert REGION_ID not in bi.EVIDENCE_COLUMNS
    for source, column, county in bi.LOCATION_INPUTS.values():
        assert REGION_ID not in (source, column, county)
    assert not [c for c in bi.NUMERIC_INPUTS if 'region_id' in c]
    assert not [c for c in bi.CATEGORICAL_INPUTS if 'region_id' in c]


def test_the_region_id_passes_through_curate_as_a_registered_column():
    """Curate keeps a present region id: it is a registered attribute."""
    assert REGION_ID not in unregistered_columns([REGION_ID, 'census_tract_id'])
