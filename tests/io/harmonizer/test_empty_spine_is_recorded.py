"""A unit with nothing to build from gets a marker, not no file.

`US_property-spine-2026` has sources in 4 of the 86 CHEER counties. In
the other 82 its pipeline resolves no spine at all, which is a correct
answer about the data rather than a failure. Writing nothing made the
two indistinguishable to an orchestrator: the job exits 0, the declared
output never appears, and Snakemake fails the job and everything
downstream of it. The marker sits at the output's path, has no column
and no row, and holds the reason.
"""

import geopandas as gpd
import pandas as pd
import pyarrow.parquet as pq
import pytest

import openplaces.io.harmonizer as harmonizer_module
from openplaces.core.schema import AdminId
from openplaces.io import read_parquet
from openplaces.io.harmonizer.links import link_by_id
from openplaces.io.readers import empty_reason, is_placeholder_output, run_record

ADMIN_ID = AdminId('US-NC-TYR')


def _harmonizer(monkeypatch, tmp_path, recipe_id, filename):
    """A Harmonizer stub whose output path is inside tmp_path."""
    out_path = tmp_path / filename
    monkeypatch.setattr(harmonizer_module, 'get_output_path', lambda *a, **k: out_path)
    harmonizer = harmonizer_module.Harmonizer.__new__(harmonizer_module.Harmonizer)
    harmonizer.recipe = {'recipe_id': recipe_id, 'admin_id': AdminId('US')}
    harmonizer.verbose = False
    return harmonizer, out_path


def test_the_marker_has_no_column_no_row_and_the_reason(monkeypatch, tmp_path):
    harmonizer, out_path = _harmonizer(
        monkeypatch, tmp_path, 'US_property-spine-2026', 'property.parquet'
    )
    # A sidecar an earlier run with rows left must not stay beside it.
    stale = out_path.with_stem(out_path.stem + '_geo')
    stale.write_bytes(b'stale')

    with pytest.warns(UserWarning, match='left a marker'):
        harmonizer._save_empty_spine(
            ADMIN_ID,
            'not_published',
            'no property source covers US-NC-TYR',
            run_record={'stage': 'harmonize', 'steps': [['step 00 x', None]]},
        )

    assert out_path.exists()
    assert not stale.exists()
    meta = pq.read_metadata(out_path)
    assert meta.num_rows == 0
    assert pq.read_schema(out_path).names == []
    assert empty_reason(out_path) == 'not_published'
    assert run_record(out_path)['stage'] == 'harmonize'
    assert is_placeholder_output(out_path)


def test_a_marker_reads_as_an_empty_table_with_or_without_geometry(
    monkeypatch, tmp_path
):
    harmonizer, out_path = _harmonizer(
        monkeypatch, tmp_path, 'US_footprint-spine-2026', 'attributes.parquet'
    )
    with pytest.warns(UserWarning):
        harmonizer._save_empty_spine(ADMIN_ID, 'not_published', 'nothing to read')

    back = read_parquet(out_path)
    assert len(back) == 0
    assert not isinstance(back, gpd.GeoDataFrame)
    drawn = read_parquet(out_path, geom=True)
    assert isinstance(drawn, gpd.GeoDataFrame)
    assert len(drawn) == 0
    narrowed = read_parquet(out_path, columns=['parcel_id', 'area_ha'])
    assert list(narrowed.columns) == ['parcel_id', 'area_ha']
    assert len(narrowed) == 0


def test_a_link_skips_the_empty_table_instead_of_raising(monkeypatch):
    """The consumer takes the branch it already takes for a missing file.

    `link_by_id` returns the state untouched when the reference has no
    key column, and a marker has no columns at all, so recording the
    empty answer introduces no new failure mode downstream.
    """

    class _State:
        spine = pd.DataFrame(
            {'address_id_local': ['a', 'b']},
            index=pd.Index([1, 2], name='footprint_id'),
        )
        admin_id = ADMIN_ID
        references: dict = {}
        metadata: dict = {}
        verbose = False

    state = _State()
    monkeypatch.setattr(
        'openplaces.io.harmonizer.links.by_id.get_entities',
        lambda *a, **k: pd.DataFrame(),
    )

    with pytest.warns(UserWarning):
        out = link_by_id(
            state,
            recipe_id='US_property-spine-2026',
            spine_key='address_id_local',
            ref_key='address_id_local',
            columns={'occupancy_type_raw': 'occupancy_type_property_shovels'},
        )

    assert out is state
    assert 'occupancy_type_property_shovels' not in out.spine.columns
