"""The DAG builds the region layer for the geospine only when switched on.

Ruling M41 (2026-12-03): the land-value region link is optional, so a
build whose user did not list `land_value_region_id` in their own config
must not schedule, or wait on, the region layer.
"""

from __future__ import annotations

from openplaces import config
from openplaces.flow import RecipeDAG

GEOSPINE = 'US_parcel-geospine-2026'
REGIONS = 'US_land-regions-placeslab-fmvc0003'
COUNTY = 'US-NC-BRU'


def _region_nodes(monkeypatch, columns) -> list:
    monkeypatch.setattr(config, 'get_optional_geographies', lambda: list(columns))
    dag = RecipeDAG(GEOSPINE, admin_ids=[COUNTY], deliver=False)
    return [node for node in dag.nodes() if node.recipe_id == REGIONS]


def test_no_region_job_while_switched_off(monkeypatch):
    assert _region_nodes(monkeypatch, []) == []


def test_a_region_job_once_switched_on(monkeypatch):
    nodes = _region_nodes(monkeypatch, ['land_value_region_id'])
    assert [node.stage for node in nodes] == ['ingest']
