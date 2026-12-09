"""Readers that add, divide or compare values read the market basis only.

Ruling M40b (2026-12-03), rule 6: the readers of section 9.4 of the
plan vacancy-evidence-and-value-units read the `_market` columns and
nothing else. A unit whose roll states only values as taxed
(`_assessed`) gets no ratio, no residual and no apportioned market
value from them (the split writes them to `_assessed` columns of their
own); the same unit with market values gets the result it always got.
A reader that uses a value as evidence (a presence, share or threshold
test) reads the market value where the row states it, else the
assessed one (architect's ruling, 2026-12-04;
`core.value_basis.read_value_parts_on_one_basis`).
Every frame here is fabricated.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import yaml
from shapely.geometry import box

import openplaces
from openplaces.io.curator import CurateState
from openplaces.io.curator.account_values import (
    divide_account_values,
    identity_failures,
)
from openplaces.io.curator.inferers import derive_indicators, derive_metrics
from openplaces.io.harmonizer.apportion import apportion_reference_values
from openplaces.io.harmonizer.dominant_parcel import rank_overlaps, tie_breakers
from openplaces.io.harmonizer.entity_links import _parcel_value
from openplaces.viz.web_scene import lot_total_value

ASSESSED = {
    'land_value_assessed': [40000.0, 25000.0],
    'improvement_value_assessed': [60000.0, 0.0],
    'total_value_assessed': [100000.0, 25000.0],
}
MARKET = {
    'land_value_market': [50000.0, 30000.0],
    'improvement_value_market': [150000.0, 0.0],
    'total_value_market': [200000.0, 30000.0],
}


def _state(curated, recipe=None) -> CurateState:
    return CurateState(
        recipe=recipe or {},
        entity_recipe={},
        admin_id=None,
        verbose=False,
        timer=None,
        curated=curated,
    )


def test_parcel_value_reads_market_else_assessed():
    # A threshold test (architect's ruling, 2026-12-04): the market
    # values where the parcel states any, else the assessed ones.
    assessed = pd.DataFrame(ASSESSED)
    assert _parcel_value(assessed).tolist() == [100000.0, 25000.0]

    market = pd.DataFrame(MARKET)
    assert _parcel_value(market).tolist() == [200000.0, 30000.0]
    # Land plus improvement where no market total is stated.
    parts = pd.DataFrame(MARKET).drop(columns='total_value_market')
    assert _parcel_value(parts).tolist() == [200000.0, 30000.0]
    # Both bases: market, never a sum across them.
    both = pd.DataFrame({**ASSESSED, **MARKET})
    assert _parcel_value(both).tolist() == [200000.0, 30000.0]


def test_lot_total_value_reads_market_only():
    assessed = pd.DataFrame(ASSESSED)
    assert np.isnan(lot_total_value(assessed, 'not_a_column')).all()

    market = pd.DataFrame(MARKET)
    assert lot_total_value(market, 'not_a_column').tolist() == [200000.0, 30000.0]


def test_dominant_parcel_tie_reads_market_else_assessed_improvement():
    pairs = pd.DataFrame(
        {
            'building_id': ['b1', 'b1'],
            'parcel_id': ['p1', 'p2'],
            'area_intersection_m2': [120.0, 120.0],
        }
    )
    # p1 is the larger parcel; only p1 has a building on the roll.
    ref = pd.DataFrame(
        {
            'improvement_value_assessed': [90000.0, 0.0],
            'area_ha': [2.0, 0.1],
        },
        index=pd.Index(['p1', 'p2'], name='parcel_id'),
    )
    improvement, area = tie_breakers(ref)
    assert improvement.tolist() == [90000.0, 0.0]
    ranked = rank_overlaps(
        pairs,
        spine_id_col='building_id',
        improvement_value_market=improvement,
        ref_area=area,
    )
    # A presence test: the assessed improvement is read where no
    # market one is stated, so the improved lot wins the tie.
    assert ranked['parcel_id'].iloc[0] == 'p1'

    # A stated market 0 decides on that row, whatever is assessed.
    ref['improvement_value_market'] = [0.0, 150000.0]
    improvement, area = tie_breakers(ref)
    ranked = rank_overlaps(
        pairs,
        spine_id_col='building_id',
        improvement_value_market=improvement,
        ref_area=area,
    )
    assert ranked['parcel_id'].iloc[0] == 'p2'

    ref['improvement_value_market'] = [150000.0, 0.0]
    improvement, area = tie_breakers(ref)
    ranked = rank_overlaps(
        pairs,
        spine_id_col='building_id',
        improvement_value_market=improvement,
        ref_area=area,
    )
    assert ranked['parcel_id'].iloc[0] == 'p1'


def test_account_identity_defaults_to_market_parts():
    defaults = inspect.signature(divide_account_values).parameters
    by_area = list(defaults['by_area'].default)
    by_floor = list(defaults['by_floor_area'].default)
    total = defaults['total'].default
    assert total == 'total_value_market'
    parts = [c for c in [*by_area, *by_floor] if c.endswith('_value_market')]
    assert parts and all(c.endswith('_market') for c in parts)

    assert identity_failures(pd.DataFrame(ASSESSED), parts, total) == (0, 0)

    market = pd.DataFrame(MARKET)
    market.loc[1, 'total_value_market'] = 99999.0
    assert identity_failures(market, parts, total) == (2, 1)


def test_derive_metrics_divides_market_values_only():
    geometry = [box(20 * i, 0, 20 * i + 10, 10) for i in range(2)]
    assessed = gpd.GeoDataFrame({**ASSESSED, 'geometry': geometry}, crs='epsg:6933')
    out = derive_metrics(_state(assessed)).curated
    assert not [c for c in out.columns if c.endswith('_per_area')]

    market = gpd.GeoDataFrame({**MARKET, 'geometry': geometry}, crs='epsg:6933')
    out = derive_metrics(_state(market)).curated
    assert out['total_value_market_per_area'].tolist() == [2000.0, 300.0]
    assert out['improvement_value_market_per_area'].tolist() == [1500.0, 0.0]


def _sale_ratio_spec() -> dict:
    """The transaction recipe's own sale-price ratio spec."""
    path = (
        Path(openplaces.__file__).parent
        / 'recipes/US/_all/transaction/openplaces/2026'
        / 'US_transaction-openplaces-2026.yaml'
    )
    recipe = yaml.safe_load(path.read_text(encoding='utf-8'))
    for step in recipe.get('steps') or recipe.get('pipeline') or []:
        if isinstance(step, dict) and step.get('step') == 'derive_indicators':
            for spec in step['indicators']:
                if spec['output'] == 'sale_price_to_total_value_market_ratio':
                    return spec
    pytest.fail('no sale_price_to_total_value_market_ratio spec in the recipe')


def test_sale_price_ratio_reads_market_only():
    spec = _sale_ratio_spec()
    assert spec['denominator'] == ['land_value_market', 'improvement_value_market']

    assessed = pd.DataFrame({'price': [210000.0, 28000.0], **ASSESSED})
    out = derive_indicators(_state(assessed), [spec]).curated
    ratio = out.get(spec['output'])
    assert ratio is None or ratio.isna().all()

    market = pd.DataFrame({'price': [210000.0, 27000.0], **MARKET})
    out = derive_indicators(_state(market), [spec]).curated
    assert out[spec['output']].tolist() == pytest.approx([1.05, 0.9])


def test_apportion_keeps_assessed_values_out_of_market_columns():
    # An assessed value is split into its own `_assessed` column (the
    # building curate's improvement_value_assessed_parcel and siblings)
    # and never into a market column.
    pairs = pd.DataFrame(
        {
            'footprint_id': ['f1', 'f2'],
            'parcel_id': ['p1', 'p1'],
            'area_intersection_m2': [300.0, 100.0],
        }
    )
    priority = pd.Series({'f1': 'primary', 'f2': 'primary'})
    index = pd.Index(['p1'], name='parcel_id')

    assessed = pd.DataFrame(
        {'land_value_assessed': [40000.0], 'improvement_value_assessed': [60000.0]},
        index=index,
    )
    out = apportion_reference_values(
        pairs, assessed, spine_id_col='footprint_id', priority=priority
    )
    assert not [c for c in out.columns if '_market' in c]
    assert out['land_value_assessed'].sum() == pytest.approx(40000.0)
    assert out['improvement_value_assessed'].tolist() == pytest.approx(
        [45000.0, 15000.0]
    )

    market = pd.DataFrame(
        {'land_value_market': [400000.0], 'improvement_value_market': [200000.0]},
        index=index,
    )
    out = apportion_reference_values(
        pairs, market, spine_id_col='footprint_id', priority=priority
    )
    assert out['land_value_market'].sum() == pytest.approx(400000.0)
    assert out['improvement_value_market'].sum() == pytest.approx(200000.0)
