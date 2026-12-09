"""Tests for `split_curated_values` (curate-stage parcel value attribution).

The step re-uses the n:m footprint-parcel link sidecar persisted by the
harmonize overlay (save_link: true) and the shared apportionment
implementation to distribute the *curated* parcel's values across footprints
with the same semantics the harmonize stage applies to raw parcel values —
instead of re-attaching undivided parcel totals by a dominant-parcel id-join.
"""

from __future__ import annotations

import pandas as pd
import pytest

import openplaces.io.curator.evidence as evidence_mod
from openplaces.core.schema import AdminId
from openplaces.io.curator import CurateState
from openplaces.io.curator.evidence import split_curated_values
from tests.links_patching import patch_links


def _state(df: pd.DataFrame) -> CurateState:
    return CurateState(
        recipe={},
        entity_recipe={},
        admin_id=AdminId('US'),
        verbose=False,
        timer=None,
        curated=df,
    )


def _curated_footprints():
    # F1 alone on P1; F2 + F3 share P2 (overlaps 100/300); F4 is a synthetic
    # parcel-fallback for P3 (postdates the sidecar); F5 is unlinked.
    return pd.DataFrame(
        {
            'parcel_id': ['P1', 'P2', 'P2', 'P3', None],
            'priority_on_parcel': [
                'primary',
                'primary',
                'primary',
                'primary',
                'unknown',
            ],
            'n_dwellings_overture': [0.0, 0.0, 0.0, 0.0, 0.0],
            'geometry_source': ['obm', 'obm', 'microsoft', 'parcel.spine', 'obm'],
        },
        index=pd.Index(['F1', 'F2', 'F3', 'F4', 'F5'], name='footprint_id'),
    )


def _sidecar():
    # The persisted overlay: link-labeled pairs plus one sub-threshold sliver
    # (link missing) that must not participate. F4/P3 is absent (synthetic).
    return pd.DataFrame(
        {
            'footprint_id': ['F1', 'F2', 'F3', 'F1'],
            'parcel_id': ['P1', 'P2', 'P2', 'P9'],
            'area_intersection_m2': [120.0, 100.0, 300.0, 0.5],
            'link': ['ok', 'ok', 'ok', None],
        }
    )


def _curated_parcels():
    return pd.DataFrame(
        {
            'parcel_id': ['P1', 'P2', 'P3', 'P9'],
            'improvement_value_market': [100000.0, 400000.0, 70000.0, 999999.0],
            'land_value_market': [30000.0, 50000.0, 10000.0, 888888.0],
            'land_value_market_imputed': [12000.0, 20000.0, 4000.0, 355555.0],
            'improvement_value_market_imputed': [88000.0, 380000.0, 66000.0, 644444.0],
            'land_use_class': [
                'Single-Family',
                'Commercial',
                'Single-Family',
                'Commercial',
            ],
        }
    )


def _patch(monkeypatch, tmp_path, sidecar: pd.DataFrame, ref: pd.DataFrame):
    sidecar_path = tmp_path / 'link.parquet'
    sidecar.to_parquet(sidecar_path)
    monkeypatch.setattr(
        evidence_mod, 'get_recipe_by_id', lambda recipe_id: {'stage': 'curate'}
    )
    monkeypatch.setattr(evidence_mod, 'get_output_path', lambda *a, **k: 'fake/path')
    monkeypatch.setattr(evidence_mod, 'read_parquet', lambda path: ref)
    # The readers resolve the sidecar's owner through the entity_recipe
    # chain (the geospine under the split); stub the resolution outright.
    monkeypatch.setattr(
        evidence_mod, 'get_link_owner_recipe_id', lambda recipe: 'entity-recipe'
    )
    monkeypatch.setattr(
        evidence_mod, 'get_entity_link_path', lambda *a, **k: sidecar_path
    )
    patch_links(
        monkeypatch, '_resolve_reference_recipe', lambda *a, **k: ('parcel-ref', None)
    )


def _apportion(
    df, monkeypatch, tmp_path, sidecar=None, ref=None, columns=None, **kwargs
):
    _patch(
        monkeypatch,
        tmp_path,
        _sidecar() if sidecar is None else sidecar,
        _curated_parcels() if ref is None else ref,
    )
    return split_curated_values(
        _state(df),
        recipe_id='US_parcel-openplaces-2026',
        columns=columns
        or {
            'improvement_value_market': 'improvement_value_market_parcel',
            'land_value_market': 'land_value_market_parcel',
        },
        **kwargs,
    ).curated


def test_sole_footprint_gets_full_parcel_value(monkeypatch, tmp_path):
    out = _apportion(_curated_footprints(), monkeypatch, tmp_path)
    assert out.loc['F1', 'improvement_value_market_parcel'] == 100000.0
    assert out.loc['F1', 'land_value_market_parcel'] == 30000.0


def test_shared_parcel_splits_by_overlap_share(monkeypatch, tmp_path):
    out = _apportion(_curated_footprints(), monkeypatch, tmp_path)
    assert out.loc['F2', 'improvement_value_market_parcel'] == 100000.0  # 100/400
    assert out.loc['F3', 'improvement_value_market_parcel'] == 300000.0  # 300/400


def test_synthetic_fallback_row_gets_its_parcels_value(monkeypatch, tmp_path):
    # F4 postdates the persisted overlay (infer_spine_additions), so it is
    # linked through its own parcel_id column instead, at full weight.
    out = _apportion(_curated_footprints(), monkeypatch, tmp_path)
    assert out.loc['F4', 'improvement_value_market_parcel'] == 70000.0
    assert out.loc['F4', 'land_value_market_parcel'] == 10000.0


def test_sub_threshold_sliver_pairs_do_not_participate(monkeypatch, tmp_path):
    # F1's sliver overlap with P9 has no link label: P9's value must not
    # leak into F1 (which would add 999999 to its total).
    out = _apportion(_curated_footprints(), monkeypatch, tmp_path)
    assert out.loc['F1', 'improvement_value_market_parcel'] == 100000.0


def test_unlinked_footprint_gets_missing_values(monkeypatch, tmp_path):
    out = _apportion(_curated_footprints(), monkeypatch, tmp_path)
    assert pd.isna(out.loc['F5', 'improvement_value_market_parcel'])
    assert pd.isna(out.loc['F5', 'land_value_market_parcel'])


def test_secondary_footprint_gets_missing_improvement_value(monkeypatch, tmp_path):
    df = _curated_footprints()
    df.loc['F3', 'priority_on_parcel'] = 'secondary'
    out = _apportion(df, monkeypatch, tmp_path)
    assert pd.isna(out.loc['F3', 'improvement_value_market_parcel'])
    assert pd.isna(out.loc['F3', 'land_value_market_parcel'])
    # The secondary's share passes to the primary rather than going
    # unallocated (maintainer, 2026-10-17): F2 holds the whole $400k.
    assert out.loc['F2', 'improvement_value_market_parcel'] == 400000.0


def test_dwelling_linked_footprint_takes_whole_parcel_value(monkeypatch, tmp_path):
    df = _curated_footprints()
    df.loc['F2', 'n_dwellings_overture'] = 1.0
    # The priority step makes a footprint without the dwelling point
    # secondary (a primary one keeps its share, see
    # test_primary_entity_beside_a_dwelling_point_keeps_its_area_share).
    df.loc['F3', 'priority_on_parcel'] = 'secondary'
    out = _apportion(df, monkeypatch, tmp_path)
    assert out.loc['F2', 'improvement_value_market_parcel'] == 400000.0
    assert pd.isna(out.loc['F3', 'improvement_value_market_parcel'])
    assert pd.isna(out.loc['F3', 'land_value_market_parcel'])


def test_unknown_column_semantics_raise():
    # Raised before any IO: dominant-reference attributes belong to
    # copy_from_curated_entity, not this step.
    with pytest.raises(ValueError, match='no apportionment semantics'):
        split_curated_values(
            _state(_curated_footprints()),
            recipe_id='ref',
            columns={'tax_class_label': 'tax_class_label_parcel'},
        )


def test_equal_area_non_residential_secondary_footprint_keeps_its_share(
    monkeypatch, tmp_path
):
    # P2 is 'Commercial' (non-residential): F3, marked secondary, must now
    # keep its overlap-area share of improvement_value_market instead of the
    # residential-style secondary masking test_secondary_footprint_gets_
    # missing_improvement_value exercises.
    df = _curated_footprints()
    df.loc['F3', 'priority_on_parcel'] = 'secondary'
    out = _apportion(
        df,
        monkeypatch,
        tmp_path,
        land_use_column='land_use_class',
        non_residential_classes=['Commercial'],
    )
    assert out.loc['F2', 'improvement_value_market_parcel'] == 100000.0  # 100/400
    assert out.loc['F3', 'improvement_value_market_parcel'] == 300000.0  # 300/400
    # land_value_market is unaffected by the non-residential equal-area rule.
    assert pd.isna(out.loc['F3', 'land_value_market_parcel'])


def test_equal_area_config_does_not_affect_residential_parcels(monkeypatch, tmp_path):
    # P1 ('Single-Family') is not in non_residential_classes, so its lone
    # footprint's behavior is unchanged.
    out = _apportion(
        _curated_footprints(),
        monkeypatch,
        tmp_path,
        land_use_column='land_use_class',
        non_residential_classes=['Commercial'],
    )
    assert out.loc['F1', 'improvement_value_market_parcel'] == 100000.0


def test_missing_land_use_column_skips_equal_area_rule_without_raising(
    monkeypatch, tmp_path
):
    df = _curated_footprints()
    df.loc['F3', 'priority_on_parcel'] = 'secondary'
    out = _apportion(
        df,
        monkeypatch,
        tmp_path,
        land_use_column='not_a_real_column',
        non_residential_classes=['Commercial'],
    )
    # Falls back to ordinary (non-equal-area) secondary masking.
    assert pd.isna(out.loc['F3', 'improvement_value_market_parcel'])


_IMPUTED_COLUMNS = {
    'land_value_market_imputed': 'land_value_market_imputed_parcel',
    'improvement_value_market_imputed': 'improvement_value_market_imputed_parcel',
}


def test_improvement_value_imputed_splits_like_improvement_value(monkeypatch, tmp_path):
    # improvement_value_market_imputed keeps improvement_value_market's
    # own area-proportional split treatment (PROPORTIONAL_SPLIT_COLUMNS).
    out = _apportion(
        _curated_footprints(), monkeypatch, tmp_path, columns=_IMPUTED_COLUMNS
    )
    assert out.loc['F1', 'improvement_value_market_imputed_parcel'] == 88000.0
    assert out.loc['F2', 'improvement_value_market_imputed_parcel'] == 95000.0
    assert out.loc['F3', 'improvement_value_market_imputed_parcel'] == 285000.0


def test_land_value_imputed_whole_on_principal_footprint(monkeypatch, tmp_path):
    # land_value_market_imputed is conceptually "land_value_market,
    # gap-filled" -- it gets land_value_market's own
    # whole-on-principal-footprint-only treatment
    # (WHOLE_VALUE_COLUMNS), not improvement_value_market's proportional split.
    df = _curated_footprints()
    df.loc['F3', 'priority_on_parcel'] = 'secondary'
    out = _apportion(df, monkeypatch, tmp_path, columns=_IMPUTED_COLUMNS)
    assert out.loc['F1', 'land_value_market_imputed_parcel'] == 12000.0  # sole on P1
    assert out.loc['F2', 'land_value_market_imputed_parcel'] == 20000.0  # whole value
    assert pd.isna(out.loc['F3', 'land_value_market_imputed_parcel'])  # secondary


def test_imputed_value_columns_respect_secondary_masking_by_default(
    monkeypatch, tmp_path
):
    df = _curated_footprints()
    df.loc['F3', 'priority_on_parcel'] = 'secondary'
    out = _apportion(df, monkeypatch, tmp_path, columns=_IMPUTED_COLUMNS)
    assert pd.isna(out.loc['F3', 'land_value_market_imputed_parcel'])
    assert pd.isna(out.loc['F3', 'improvement_value_market_imputed_parcel'])


def test_imputed_value_columns_map_directly_to_bare_footprint_columns(
    monkeypatch, tmp_path
):
    # Mirrors the actual recipe: land_value_market_imputed and
    # improvement_value_market_imputed apportion straight into the
    # footprint's own bare land_value_market and
    # improvement_value_market -- these become the canonical, final
    # columns, with no further reconciliation step needed.
    out = _apportion(
        _curated_footprints(),
        monkeypatch,
        tmp_path,
        columns={
            'land_value_market_imputed': 'land_value_market',
            'improvement_value_market_imputed': 'improvement_value_market',
        },
    )
    assert out.loc['F1', 'land_value_market'] == 12000.0
    assert out.loc['F1', 'improvement_value_market'] == 88000.0


def test_default_params_leave_existing_improvement_value_land_value_behavior_unchanged(
    monkeypatch, tmp_path
):
    # No land_use_column/non_residential_classes passed: identical to the
    # pre-existing behavior exercised by the tests above this section.
    out = _apportion(_curated_footprints(), monkeypatch, tmp_path)
    assert out.loc['F1', 'improvement_value_market_parcel'] == 100000.0
    assert out.loc['F1', 'land_value_market_parcel'] == 30000.0


def test_missing_sidecar_raises(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path, _sidecar(), _curated_parcels())
    monkeypatch.setattr(
        evidence_mod,
        'get_entity_link_path',
        lambda *a, **k: tmp_path / 'absent.parquet',
    )
    with pytest.raises(FileNotFoundError, match='save_link'):
        split_curated_values(
            _state(_curated_footprints()),
            recipe_id='ref',
            columns={'improvement_value_market': 'improvement_value_market_parcel'},
        )


def _complex_split(monkeypatch, tmp_path, land_use, **kwargs):
    # One lot: the address point sits on A (the office), B and C are
    # apartment buildings the priority step left secondary, D a garage.
    footprints = pd.DataFrame(
        {
            'parcel_id': ['L'] * 4,
            'priority_on_parcel': ['primary', 'secondary', 'secondary', 'secondary'],
            'n_dwellings_overture': [12.0, 0.0, 0.0, 0.0],
            'geometry_source': ['obm'] * 4,
        },
        index=pd.Index(['A', 'B', 'C', 'D'], name='footprint_id'),
    )
    sidecar = pd.DataFrame(
        {
            'footprint_id': ['A', 'B', 'C', 'D'],
            'parcel_id': ['L'] * 4,
            'area_intersection_m2': [100.0, 300.0, 300.0, 50.0],
            'link': ['ok'] * 4,
        }
    )
    parcels = pd.DataFrame(
        {
            'parcel_id': ['L'],
            'improvement_value_market': [700000.0],
            'n_dwellings': [70.0],
            'land_use_class': [land_use],
        }
    )
    return _apportion(
        footprints,
        monkeypatch,
        tmp_path,
        sidecar=sidecar,
        ref=parcels,
        columns={
            'improvement_value_market': 'improvement_value_market_parcel',
            'n_dwellings': 'n_dwellings_parcel',
        },
        land_use_column='land_use_class',
        **kwargs,
    )


def test_complex_lot_shares_its_value_among_large_buildings(monkeypatch, tmp_path):
    out = _complex_split(
        monkeypatch,
        tmp_path,
        'Multi-Family',
        complex_classes=['Multi-Family'],
        complex_min_m2=200,
    )
    value = out['improvement_value_market_parcel']
    assert value['A'] == 100000.0
    assert value['B'] == value['C'] == 300000.0
    assert pd.isna(value['D'])
    assert out.loc['B', 'n_dwellings_parcel'] == 30.0
    # The spine's role stays as the priority step set it.
    assert out.loc['B', 'priority_on_parcel'] == 'secondary'


#: Both bases as the building curate maps them (ruling M40b).
_BOTH_BASES = {
    'improvement_value_market': 'improvement_value_market_parcel',
    'land_value_market': 'land_value_market_parcel',
    'total_value_market': 'total_value_market_parcel',
    'improvement_value_assessed': 'improvement_value_assessed_parcel',
    'land_value_assessed': 'land_value_assessed_parcel',
    'total_value_assessed': 'total_value_assessed_parcel',
}

_MARKET_PARCEL = [c for c in _BOTH_BASES.values() if '_market_' in c]
_ASSESSED_PARCEL = [c for c in _BOTH_BASES.values() if '_assessed_' in c]


def _parcels_by_basis():
    # P1 states both bases, P2 assessed values only, P3 market values
    # only; P9 sits behind an unlabeled sliver and must pass nothing.
    nan = float('nan')
    return pd.DataFrame(
        {
            'parcel_id': ['P1', 'P2', 'P3', 'P9'],
            'improvement_value_market': [100000.0, nan, 70000.0, 999999.0],
            'land_value_market': [30000.0, nan, 10000.0, 888888.0],
            'total_value_market': [130000.0, nan, 80000.0, 777777.0],
            'improvement_value_assessed': [40000.0, 160000.0, nan, 666666.0],
            'land_value_assessed': [12000.0, 20000.0, nan, 555555.0],
            'total_value_assessed': [52000.0, 180000.0, nan, 444444.0],
        }
    )


def test_assessed_values_split_into_their_own_columns(monkeypatch, tmp_path):
    out = _apportion(
        _curated_footprints(),
        monkeypatch,
        tmp_path,
        ref=_parcels_by_basis(),
        columns=_BOTH_BASES,
    )
    # P1 states both: each basis lands whole in its own columns.
    assert out.loc['F1', 'improvement_value_assessed_parcel'] == 40000.0
    assert out.loc['F1', 'land_value_assessed_parcel'] == 12000.0
    assert out.loc['F1', 'total_value_assessed_parcel'] == 52000.0
    assert out.loc['F1', 'improvement_value_market_parcel'] == 100000.0
    assert out.loc['F1', 'land_value_market_parcel'] == 30000.0
    assert out.loc['F1', 'total_value_market_parcel'] == 130000.0
    # P2's two primaries: improvement by overlap share (100/300), land
    # and total whole per parcel, divided by overlap area, as market.
    assert out.loc['F2', 'improvement_value_assessed_parcel'] == 40000.0
    assert out.loc['F3', 'improvement_value_assessed_parcel'] == 120000.0
    assert out.loc['F2', 'land_value_assessed_parcel'] == 5000.0
    assert out.loc['F3', 'land_value_assessed_parcel'] == 15000.0
    assert out.loc['F2', 'total_value_assessed_parcel'] == 45000.0
    assert out.loc['F3', 'total_value_assessed_parcel'] == 135000.0


def test_market_columns_take_no_assessed_value(monkeypatch, tmp_path):
    out = _apportion(
        _curated_footprints(),
        monkeypatch,
        tmp_path,
        ref=_parcels_by_basis(),
        columns=_BOTH_BASES,
    )
    # P2 states assessed values only: its footprints get no market cell.
    assert out.loc[['F2', 'F3'], _MARKET_PARCEL].isna().all().all()
    # P3 states market values only: its footprint gets no assessed cell.
    assert out.loc['F4', 'improvement_value_market_parcel'] == 70000.0
    assert out.loc['F4', _ASSESSED_PARCEL].isna().all()
    # Each basis sums to its own parcels' values, never the other's.
    assert out['improvement_value_market_parcel'].sum() == 170000.0
    assert out['improvement_value_assessed_parcel'].sum() == 200000.0
    assert out['total_value_assessed_parcel'].sum() == 232000.0


def test_assessed_split_follows_the_secondary_rule(monkeypatch, tmp_path):
    df = _curated_footprints()
    df.loc['F3', 'priority_on_parcel'] = 'secondary'
    out = _apportion(
        df, monkeypatch, tmp_path, ref=_parcels_by_basis(), columns=_BOTH_BASES
    )
    assert out.loc['F2', 'improvement_value_assessed_parcel'] == 160000.0
    assert out.loc['F2', 'land_value_assessed_parcel'] == 20000.0
    assert out.loc['F3', _ASSESSED_PARCEL].isna().all()


def test_assessed_only_county_gets_assessed_cells_and_no_market(monkeypatch, tmp_path):
    # A county whose roll states values as taxed alone: the curated
    # parcels carry no market column at all.
    parcels = pd.DataFrame(
        {
            'parcel_id': ['P1', 'P2', 'P3'],
            'improvement_value_assessed': [40000.0, 160000.0, 28000.0],
            'land_value_assessed': [12000.0, 20000.0, 4000.0],
            'total_value_assessed': [52000.0, 180000.0, 32000.0],
        }
    )
    out = _apportion(
        _curated_footprints(),
        monkeypatch,
        tmp_path,
        ref=parcels,
        columns=_BOTH_BASES,
    )
    linked = ['F1', 'F2', 'F3', 'F4']
    assert out.loc[linked, _ASSESSED_PARCEL].notna().all().all()
    assert out[_MARKET_PARCEL].isna().all().all()
    assert out.loc['F4', 'total_value_assessed_parcel'] == 32000.0


@pytest.mark.parametrize(
    'columns',
    [
        {'improvement_value_assessed': 'improvement_value_market_parcel'},
        {'land_value_assessed': 'land_value_market'},
        {'improvement_value_assessed': 'structure_value'},
        {'improvement_value_market': 'improvement_value_assessed_parcel'},
        {'total_value_market': 'total_value_assessed_parcel'},
    ],
)
def test_a_mapping_that_mixes_bases_is_refused(columns):
    # Raised before any IO: one column holds one basis (ruling M40b).
    with pytest.raises(ValueError, match='one value basis'):
        split_curated_values(
            _state(_curated_footprints()), recipe_id='ref', columns=columns
        )


def test_complex_rule_is_off_by_default_and_on_other_lots(monkeypatch, tmp_path):
    off = _complex_split(monkeypatch, tmp_path, 'Multi-Family')
    house = _complex_split(
        monkeypatch, tmp_path, 'Single-Family', complex_classes=['Multi-Family']
    )
    for out in (off, house):
        assert out.loc['A', 'improvement_value_market_parcel'] == 700000.0
        assert out['improvement_value_market_parcel'].drop('A').isna().all()
