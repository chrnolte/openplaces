"""No bundle carries an unreleased column, whatever the curated file holds.

An installation may assign `land_value_region_id` to its parcels (ruling
M41, 2026-12-03); the regions' licence is not chosen, so every delivery
withholds the column: it never reaches the evidence file, and a recipe
declaring it under `share` is refused.
"""

from __future__ import annotations

import pandas as pd
import pytest

from openplaces.core.schema import AdminId, Entity
from openplaces.io import read_parquet, save_parquet
from openplaces.io.delivery import (
    UNRELEASED_COLUMNS,
    UnreleasedColumnError,
    _is_never_delivered,
    export_delivery,
)
from openplaces.recipe import get_output_path

CANONICAL = ['admin3_id', 'land_value_market', 'parcel_id_local']


def _recipe(columns=CANONICAL):
    return {
        'recipe_id': 'US_parcel-test-2026',
        'admin_id': AdminId('US'),
        'stage': 'curate',
        'entity': Entity('parcel', 'test', '2026'),
        'process_by': {'admin_level': 3},
        'save_to': {'data_dir': 'core'},
        'share': {
            'columns': list(columns),
            'geometry': False,
            'delivery': {'admin_level': 2, 'admin_ids': ['US-NC-AL']},
        },
    }


@pytest.fixture
def county(mock_data_root):
    frame = pd.DataFrame(
        {
            'admin3_id': ['US-NC-AL'] * 2,
            'land_value_market': [10_000.0, 20_000.0],
            'parcel_id_local': ['p0', 'p1'],
            # Fabricated region ids, as an installation that switched
            # the optional link on would hold them.
            'land_value_region_id': ['r-1', 'r-2'],
            'census_tract_id': ['t-1', 't-2'],
        },
        index=pd.Index(['a', 'b'], name='parcel_id'),
    )
    save_parquet(frame, get_output_path(_recipe(), 'US-NC-AL'))
    return ['US-NC-AL']


def test_the_region_id_is_unreleased():
    assert 'land_value_region_id' in UNRELEASED_COLUMNS
    assert _is_never_delivered('land_value_region_id')
    assert not _is_never_delivered('census_tract_id')


def test_the_region_id_never_reaches_a_delivered_file(county):
    paths = export_delivery(_recipe(), 'US-NC', admin_ids=county, allow_stale=True)
    for name in ('canonical', 'evidence'):
        columns = read_parquet(paths[name]).columns
        assert 'land_value_region_id' not in columns, name
    # The rest of the evidence still ships.
    assert 'census_tract_id' in read_parquet(paths['evidence']).columns


def test_a_recipe_declaring_the_region_id_is_refused(county):
    recipe = _recipe([*CANONICAL, 'land_value_region_id'])
    with pytest.raises(UnreleasedColumnError):
        export_delivery(recipe, 'US-NC', admin_ids=county, allow_stale=True)
