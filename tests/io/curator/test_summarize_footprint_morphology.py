"""Tests for `summarize_footprint_morphology`.

Covers: joining by the globally-unique `parcel_id` (the parcel spine's own true
id lives on its index at this point in the pipeline, not a plain column -- see
`resolve_spine`), the `min_overlap_m2` sliver floor, the `priority_on_parcel`
exclusion feeding `n_primary_buildings_per_parcel`, and the synthetic-fallback
bypass of both.
"""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

import openplaces.io.harmonizer.attributes as attrs
import openplaces.io.readers as readers
from openplaces.io.harmonizer import HarmonizeState


def _parcel_spine(parcel_ids):
    spine = gpd.GeoDataFrame(
        index=pd.Index(parcel_ids, name='parcel_id'),
        geometry=[box(i, 0, i + 1, 1) for i in range(len(parcel_ids))],
        crs='EPSG:4326',
    )
    return HarmonizeState(
        recipe={}, admin_id='US-NC-AR', verbose=False, timer=None, spine=spine
    )


def _parcel_spine_m(parcel_ids, geometries):
    """Like `_parcel_spine`, but caller-supplied geometries in the same
    metric CRS as `_footprints`, so a real spatial overlay against footprint
    geometry can be exercised (unlike `_parcel_spine`'s placeholder boxes,
    which live in a different CRS and location and never spatially overlap
    `_footprints`' boxes).
    """
    spine = gpd.GeoDataFrame(
        index=pd.Index(parcel_ids, name='parcel_id'),
        geometry=geometries,
        crs='EPSG:32617',
    )
    return HarmonizeState(
        recipe={}, admin_id='US-NC-AR', verbose=False, timer=None, spine=spine
    )


def _footprints(rows):
    """Build a footprint GeoDataFrame from a list of dicts (defaults filled in)."""
    defaults = {
        'geometry_source': 'obm',
        'area_intersection_m2_parcel': 1000.0,
        'priority_on_parcel': 'primary',
        'n_dwellings_overture': 0,
        'n_parcels_per_building': 1,
    }
    keys = set(defaults) | {k for r in rows for k in r if k != 'geometry'}
    data = {k: [r.get(k, defaults.get(k)) for r in rows] for k in keys}
    return gpd.GeoDataFrame(
        data,
        geometry=[r['geometry'] for r in rows],
        crs='EPSG:32617',  # metric CRS so areas are physically meaningful
    )


def test_joins_by_parcel_id_not_parcel_id_local(monkeypatch):
    # Two genuinely distinct parcels ('A', 'B') share a non-unique
    # parcel_id_local ('DUP') -- exactly the condo-PIN-collision bug. Each has
    # its own single footprint. Joining by the default 'parcel_id' must keep
    # their counts separate (1 each), not merged (2 each).
    state = _parcel_spine(['A', 'B'])
    footprints = _footprints(
        [
            {'parcel_id': 'A', 'parcel_id_local': 'DUP', 'geometry': box(0, 0, 10, 10)},
            {'parcel_id': 'B', 'parcel_id_local': 'DUP', 'geometry': box(0, 0, 10, 10)},
        ]
    )
    monkeypatch.setattr(readers, 'get_entities', lambda *a, **k: footprints)

    state = attrs.summarize_footprint_morphology(state, footprint_recipe_id='fp')

    assert state.spine.loc['A', 'n_buildings_per_parcel'] == 1
    assert state.spine.loc['B', 'n_buildings_per_parcel'] == 1


def test_sliver_below_floor_excluded_from_all_counts(monkeypatch):
    state = _parcel_spine(['A'])
    footprints = _footprints(
        [
            {
                'parcel_id': 'A',
                'area_intersection_m2_parcel': 5.0,
                'geometry': box(0, 0, 10, 10),
            },
        ]
    )
    monkeypatch.setattr(readers, 'get_entities', lambda *a, **k: footprints)

    state = attrs.summarize_footprint_morphology(
        state, footprint_recipe_id='fp', min_overlap_m2=10.0
    )

    assert state.spine.loc['A', 'n_buildings_per_parcel'] == 0
    assert state.spine.loc['A', 'n_small_elongated_buildings_per_parcel'] == 0
    assert state.spine.loc['A', 'n_primary_buildings_per_parcel'] == 0


def test_overlap_at_or_above_floor_counted(monkeypatch):
    state = _parcel_spine(['A'])
    footprints = _footprints(
        [
            {
                'parcel_id': 'A',
                'area_intersection_m2_parcel': 10.0,
                'geometry': box(0, 0, 10, 10),
            },
        ]
    )
    monkeypatch.setattr(readers, 'get_entities', lambda *a, **k: footprints)

    state = attrs.summarize_footprint_morphology(
        state, footprint_recipe_id='fp', min_overlap_m2=10.0
    )

    assert state.spine.loc['A', 'n_buildings_per_parcel'] == 1
    assert state.spine.loc['A', 'n_primary_buildings_per_parcel'] == 1


def test_synthetic_fallback_bypasses_floor(monkeypatch):
    # A synthetic parcel-shaped fallback footprint (geometry_source contains
    # '.') has no meaningful overlap area, but must still count.
    state = _parcel_spine(['A'])
    footprints = _footprints(
        [
            {
                'parcel_id': 'A',
                'geometry_source': 'parcel.nconemap',
                'area_intersection_m2_parcel': 0.0,
                'priority_on_parcel': 'secondary',
                'geometry': box(0, 0, 10, 10),
            },
        ]
    )
    monkeypatch.setattr(readers, 'get_entities', lambda *a, **k: footprints)

    state = attrs.summarize_footprint_morphology(
        state, footprint_recipe_id='fp', min_overlap_m2=10.0
    )

    assert state.spine.loc['A', 'n_buildings_per_parcel'] == 1
    # Synthetic rows bypass the priority exclusion too.
    assert state.spine.loc['A', 'n_primary_buildings_per_parcel'] == 1
    # But size/shape aggregates still exclude synthetic rows.
    assert state.spine.loc['A', 'n_small_elongated_buildings_per_parcel'] == 0


def test_synthetic_fallback_counts_without_parcel_id_all(monkeypatch):
    # The building spine names a fallback outline's lot in parcel_id and
    # leaves parcel_id_all missing; the lot still counts its building.
    # A drawn outline with a missing parcel_id_all stays uncounted.
    state = _parcel_spine(['A', 'B', 'C'])
    footprints = _footprints(
        [
            {
                'parcel_id': 'A',
                'parcel_id_all': None,
                'geometry_source': 'parcel.nconemap',
                'area_intersection_m2_parcel': None,
                'geometry': box(0, 0, 10, 10),
            },
            {
                'parcel_id': 'B',
                'parcel_id_all': 'B',
                'geometry': box(20, 0, 30, 10),
            },
            {
                'parcel_id': 'C',
                'parcel_id_all': None,
                'geometry': box(40, 0, 50, 10),
            },
        ]
    )
    monkeypatch.setattr(readers, 'get_entities', lambda *a, **k: footprints)

    state = attrs.summarize_footprint_morphology(
        state, footprint_recipe_id='fp', min_overlap_m2=10.0
    )

    assert state.spine.loc['A', 'n_buildings_per_parcel'] == 1
    assert state.spine.loc['A', 'n_primary_buildings_per_parcel'] == 1
    assert state.spine.loc['B', 'n_buildings_per_parcel'] == 1
    assert state.spine.loc['C', 'n_buildings_per_parcel'] == 0


def test_secondary_priority_excluded_from_primary_count_only(monkeypatch):
    # A parcel with one primary home and one legitimate, substantial (not a
    # sliver) accessory structure: n_buildings_per_parcel should count both,
    # n_primary_buildings_per_parcel only the primary one.
    state = _parcel_spine(['A'])
    footprints = _footprints(
        [
            {
                'parcel_id': 'A',
                'priority_on_parcel': 'primary',
                'geometry': box(0, 0, 10, 10),
            },
            {
                'parcel_id': 'A',
                'priority_on_parcel': 'secondary',
                'geometry': box(20, 0, 30, 10),
            },
        ]
    )
    monkeypatch.setattr(readers, 'get_entities', lambda *a, **k: footprints)

    state = attrs.summarize_footprint_morphology(state, footprint_recipe_id='fp')

    assert state.spine.loc['A', 'n_buildings_per_parcel'] == 2
    assert state.spine.loc['A', 'n_primary_buildings_per_parcel'] == 1


def test_primary_footprint_area_excludes_secondary(monkeypatch):
    # Same setup as above, but checking the area sum rather than the count:
    # footprint_area_m2_dominant totals both footprints (200), while
    # footprint_area_m2_primary reflects only the primary one (100).
    state = _parcel_spine(['A'])
    footprints = _footprints(
        [
            {
                'parcel_id': 'A',
                'priority_on_parcel': 'primary',
                'geometry': box(0, 0, 10, 10),
            },
            {
                'parcel_id': 'A',
                'priority_on_parcel': 'secondary',
                'geometry': box(20, 0, 30, 10),
            },
        ]
    )
    monkeypatch.setattr(readers, 'get_entities', lambda *a, **k: footprints)

    state = attrs.summarize_footprint_morphology(state, footprint_recipe_id='fp')

    dominant_area = state.spine.loc['A', 'footprint_area_m2_dominant']
    primary_area = state.spine.loc['A', 'footprint_area_m2_primary']
    assert dominant_area == pytest.approx(200.0, rel=1e-2)
    assert primary_area == pytest.approx(100.0, rel=1e-2)


def test_dwelling_confirmed_footprint_sets_span_and_dwelling_maxima(monkeypatch):
    # Footprint 1 is dwelling-confirmed (n_dwellings_overture > 0) and spans 2
    # parcels and holds 3 dwellings -> both maxima should reflect it.
    # Footprint 2 has no dwelling confirmation at all (n_dwellings_overture=0)
    # but claims a much larger span/dwelling count -- it must be ignored,
    # since is_primary_candidate alone (sole footprint on its own parcel, NSI-
    # only, or synthetic) does not confirm a real dwelling.
    state = _parcel_spine(['A'])
    footprints = _footprints(
        [
            {
                'parcel_id': 'A',
                'n_dwellings_overture': 3,
                'n_parcels_per_building': 2,
                'geometry': box(0, 0, 10, 10),
            },
            {
                'parcel_id': 'A',
                'n_dwellings_overture': 0,
                'n_parcels_per_building': 9,
                'geometry': box(20, 0, 30, 10),
            },
        ]
    )
    monkeypatch.setattr(readers, 'get_entities', lambda *a, **k: footprints)

    state = attrs.summarize_footprint_morphology(state, footprint_recipe_id='fp')

    assert state.spine.loc['A', 'max_dwellings_per_building'] == 3
    assert state.spine.loc['A', 'max_parcels_per_footprint'] == 2


def test_no_dwelling_confirmation_leaves_maxima_zero(monkeypatch):
    # A sole footprint on its own parcel is is_primary_candidate=True but has
    # no dwelling evidence -- it must not count toward either maximum, even
    # though it reports a span of 2.
    state = _parcel_spine(['A'])
    footprints = _footprints(
        [
            {
                'parcel_id': 'A',
                'n_dwellings_overture': 0,
                'n_parcels_per_building': 2,
                'geometry': box(0, 0, 10, 10),
            },
        ]
    )
    monkeypatch.setattr(readers, 'get_entities', lambda *a, **k: footprints)

    state = attrs.summarize_footprint_morphology(state, footprint_recipe_id='fp')

    assert state.spine.loc['A', 'max_dwellings_per_building'] == 0
    assert state.spine.loc['A', 'max_parcels_per_footprint'] == 0


def test_missing_dwelling_and_span_columns_does_not_crash(monkeypatch):
    state = _parcel_spine(['A'])
    footprints = gpd.GeoDataFrame(
        {'parcel_id': ['A'], 'geometry_source': ['obm']},
        geometry=[box(0, 0, 10, 10)],
        crs='EPSG:32617',
    )
    monkeypatch.setattr(readers, 'get_entities', lambda *a, **k: footprints)

    state = attrs.summarize_footprint_morphology(state, footprint_recipe_id='fp')

    assert state.spine.loc['A', 'max_dwellings_per_building'] == 0
    assert state.spine.loc['A', 'max_parcels_per_footprint'] == 0


def test_dominant_footprint_area_reflects_total_not_just_the_largest(monkeypatch):
    # Two differently-sized real footprints on one parcel: max_footprint_area_m2
    # should be the larger one alone (100), footprint_area_m2_dominant the
    # total of both (150) -- distinct aggregates, not aliases of each other.
    state = _parcel_spine(['A'])
    footprints = _footprints(
        [
            {'parcel_id': 'A', 'geometry': box(0, 0, 10, 10)},  # 100 m2
            {'parcel_id': 'A', 'geometry': box(20, 0, 25, 10)},  # 50 m2
        ]
    )
    monkeypatch.setattr(readers, 'get_entities', lambda *a, **k: footprints)

    state = attrs.summarize_footprint_morphology(state, footprint_recipe_id='fp')

    max_area = state.spine.loc['A', 'max_footprint_area_m2']
    dominant_area = state.spine.loc['A', 'footprint_area_m2_dominant']
    assert max_area == pytest.approx(100.0, rel=1e-2)
    assert dominant_area == pytest.approx(150.0, rel=1e-2)
    assert dominant_area > max_area


def test_synthetic_fallback_excluded_from_sum_area(monkeypatch):
    # A parcel whose only footprint is a synthetic parcel-shaped fallback: like
    # max_footprint_area_m2, footprint_area_m2_dominant must stay NaN (no real
    # footprint area evidence), not silently become 0.
    state = _parcel_spine(['A'])
    footprints = _footprints(
        [
            {
                'parcel_id': 'A',
                'geometry_source': 'parcel.nconemap',
                'area_intersection_m2_parcel': 0.0,
                'geometry': box(0, 0, 10, 10),
            },
        ]
    )
    monkeypatch.setattr(readers, 'get_entities', lambda *a, **k: footprints)

    state = attrs.summarize_footprint_morphology(
        state, footprint_recipe_id='fp', min_overlap_m2=10.0
    )

    assert pd.isna(state.spine.loc['A', 'max_footprint_area_m2'])
    assert pd.isna(state.spine.loc['A', 'footprint_area_m2_dominant'])
    # The synthetic fallback's geometry is the parcel boundary itself, not a
    # real structure -- it must not count as coverage either.
    assert pd.isna(state.spine.loc['A', 'footprint_area_m2_in_parcel'])


def test_missing_overlap_and_priority_columns_does_not_crash(monkeypatch):
    state = _parcel_spine(['A'])
    footprints = gpd.GeoDataFrame(
        {'parcel_id': ['A'], 'geometry_source': ['obm']},
        geometry=[box(0, 0, 10, 10)],
        crs='EPSG:32617',
    )
    monkeypatch.setattr(readers, 'get_entities', lambda *a, **k: footprints)

    state = attrs.summarize_footprint_morphology(state, footprint_recipe_id='fp')

    # No floor/priority columns available -> no filtering applied, matching
    # prior (pre-fix) behavior.
    assert state.spine.loc['A', 'n_buildings_per_parcel'] == 1
    assert state.spine.loc['A', 'n_primary_buildings_per_parcel'] == 1
    # This fixture's spine (EPSG:4326, near-origin unit boxes) and footprint
    # (EPSG:32617, a UTM-meter box) never spatially coincide -- the new
    # overlay-based column must degrade to NaN, not crash or silently 0-fill.
    assert pd.isna(state.spine.loc['A', 'footprint_area_m2_in_parcel'])


def test_dominant_sum_vs_clipped_coverage_sum_diverge_on_a_straddling_footprint(
    monkeypatch,
):
    # Two adjoining parcels, A (x in [0, 10]) and B (x in [10, 20]), and one
    # footprint straddling the boundary (x in [5, 15]), split 50/50 between
    # them by area. The footprint's `parcel_id`/`area_intersection_m2_parcel`
    # fixture fields independently declare A as its dominant parcel (these
    # signals are set explicitly by the fixture, not derived from geometry).
    state = _parcel_spine_m(['A', 'B'], [box(0, 0, 10, 10), box(10, 0, 20, 10)])
    footprints = _footprints(
        [
            {
                'parcel_id': 'A',
                'area_intersection_m2_parcel': 50.0,
                'geometry': box(5, 0, 15, 10),
            },
        ]
    )
    monkeypatch.setattr(readers, 'get_entities', lambda *a, **k: footprints)

    state = attrs.summarize_footprint_morphology(
        state, footprint_recipe_id='fp', min_overlap_m2=10.0
    )

    # Full, unclipped area (100) credited only to the dominant parcel A.
    assert state.spine.loc['A', 'footprint_area_m2_dominant'] == pytest.approx(
        100.0, rel=1e-2
    )
    # B is no footprint's dominant parcel, so its dominant sum is zero,
    # agreeing with its count of zero (a null would say unknown).
    assert state.spine.loc['B', 'footprint_area_m2_dominant'] == 0.0

    # Clipped area correctly split between both touching parcels.
    assert state.spine.loc['A', 'footprint_area_m2_in_parcel'] == pytest.approx(
        50.0, rel=1e-2
    )
    assert state.spine.loc['B', 'footprint_area_m2_in_parcel'] == pytest.approx(
        50.0, rel=1e-2
    )

    # The exact discrepancy this whole change fixes: the dominant sum alone
    # overstates A's coverage share; the in-parcel sum cannot.
    assert (
        state.spine.loc['A', 'footprint_area_m2_dominant']
        > state.spine.loc['A', 'footprint_area_m2_in_parcel']
    )


def test_in_parcel_sum_excludes_a_sub_floor_sliver_on_a_non_dominant_parcel(
    monkeypatch,
):
    # A third parcel, C (x in [20, 21]), touches the same straddling footprint
    # (x in [5, 15]) not at all -- use a footprint that clips a <10 m2 sliver
    # onto C instead, to confirm the per-pair min_overlap_m2 floor excludes it
    # even though the footprint clears the floor on its dominant parcel A.
    state = _parcel_spine_m(['A', 'C'], [box(0, 0, 10, 10), box(9.5, 0, 19.5, 10)])
    footprints = _footprints(
        [
            {
                'parcel_id': 'A',
                'area_intersection_m2_parcel': 95.0,
                'geometry': box(0, 0, 10, 10),
            },
        ]
    )
    monkeypatch.setattr(readers, 'get_entities', lambda *a, **k: footprints)

    state = attrs.summarize_footprint_morphology(
        state, footprint_recipe_id='fp', min_overlap_m2=10.0
    )

    # A's full footprint area, correctly clipped (the footprint is entirely
    # within A here, so dominant == in-parcel).
    assert state.spine.loc['A', 'footprint_area_m2_in_parcel'] == pytest.approx(
        100.0, rel=1e-2
    )
    # C only overlaps a 0.5 x 10 = 5 m2 sliver, below the 10 m2 floor.
    # The floor says that is no footprint, so the count is 0 and the
    # area agrees at 0.0 rather than reading as unknown.
    assert state.spine.loc['C', 'n_buildings_per_parcel'] == 0
    assert state.spine.loc['C', 'footprint_area_m2_in_parcel'] == 0.0


def _four_lot_kinds(monkeypatch):
    """Run the step on lots A to F, one per kind of building cover.

    A has one drawn outline. B and C lie under one condominium cluster
    outline kept whole. D's only building is a stand-in (its own lot
    polygon). E has a drawn outline, and F, beside it, a stand-in.
    """
    lots = ['A', 'B', 'C', 'D', 'E', 'F']
    state = _parcel_spine_m(
        lots, [box(i * 20, 0, i * 20 + 20, 20) for i in range(len(lots))]
    )
    footprints = _footprints(
        [
            {
                'parcel_id': 'A',
                'parcel_id_all': 'A',
                'geometry': box(5, 5, 15, 15),
            },
            {
                'parcel_id': 'B',
                'parcel_id_all': 'B|C',
                'geometry_source': 'condo_cluster.obm',
                'area_intersection_m2_parcel': 300.0,
                'n_parcels_per_building': 2,
                'geometry': box(25, 5, 55, 15),
            },
            {
                'parcel_id': 'D',
                'parcel_id_all': None,
                'geometry_source': 'parcel.floridagio',
                'area_intersection_m2_parcel': None,
                'geometry': box(60, 0, 80, 20),
            },
            {
                'parcel_id': 'E',
                'parcel_id_all': 'E',
                'geometry': box(85, 5, 95, 15),
            },
            {
                'parcel_id': 'F',
                'parcel_id_all': None,
                'geometry_source': 'parcel.floridagio',
                'area_intersection_m2_parcel': None,
                'geometry': box(100, 0, 120, 20),
            },
        ]
    )
    monkeypatch.setattr(readers, 'get_entities', lambda *a, **k: footprints)
    return attrs.summarize_footprint_morphology(
        state, footprint_recipe_id='US_building-spine-2026', min_overlap_m2=10.0
    ).spine


def test_drawn_outline_counts_with_its_area(monkeypatch):
    spine = _four_lot_kinds(monkeypatch)
    assert spine.loc['A', 'n_buildings_per_parcel'] == 1
    in_parcel = spine.loc['A', 'footprint_area_m2_in_parcel']
    assert in_parcel == pytest.approx(100.0, rel=1e-2)
    assert spine.loc['A', 'footprint_area_m2_dominant'] == pytest.approx(
        100.0, rel=1e-2
    )


def test_condo_cluster_outline_is_measured_on_each_of_its_lots(monkeypatch):
    # Each lot under a cluster outline carries the part of the
    # outline inside it. The outline's full size is no lot's building
    # size, so the largest and dominant areas stay empty, as on main.
    spine = _four_lot_kinds(monkeypatch)
    for lot in ('B', 'C'):
        assert spine.loc[lot, 'n_buildings_per_parcel'] == 1, lot
        in_parcel = spine.loc[lot, 'footprint_area_m2_in_parcel']
        assert in_parcel == pytest.approx(150.0, rel=1e-2), lot
        for column in (
            'max_footprint_area_m2',
            'footprint_area_m2_dominant',
            'footprint_area_m2_primary',
        ):
            assert pd.isna(spine.loc[lot, column]), (lot, column)
        assert spine.loc[lot, 'n_small_elongated_buildings_per_parcel'] == 0


def test_cluster_lot_leaves_the_cohort_z_score_of_other_lots(monkeypatch):
    # The parcel curate scores each lot's largest building against
    # its use group (footprint_area_log_zscore). A cluster's full
    # area must not enter that cohort, or ordinary houses read small.
    from types import SimpleNamespace

    from openplaces.io.curator.inferers import _derive_group_statistic

    lots = ['A', 'B', 'C', 'D']
    drawn = [
        {'parcel_id': 'A', 'parcel_id_all': 'A', 'geometry': box(5, 5, 15, 15)},
        {'parcel_id': 'B', 'parcel_id_all': 'B', 'geometry': box(23, 3, 37, 17)},
    ]
    cluster = {
        'parcel_id': 'C',
        'parcel_id_all': 'C|D',
        'geometry_source': 'condo_cluster.obm',
        'area_intersection_m2_parcel': 300.0,
        'n_parcels_per_building': 2,
        'geometry': box(45, 5, 75, 15),
    }

    def z_scores(rows):
        state = _parcel_spine_m(
            lots, [box(i * 20, 0, i * 20 + 20, 20) for i in range(len(lots))]
        )
        footprints = _footprints(rows)
        monkeypatch.setattr(readers, 'get_entities', lambda *a, **k: footprints)
        spine = attrs.summarize_footprint_morphology(
            state, footprint_recipe_id='US_building-spine-2026', min_overlap_m2=10.0
        ).spine
        spine['use_group_combined'] = 'residential'
        spec = {
            'group_column': 'use_group_combined',
            'value_column': 'max_footprint_area_m2',
            'transform': 'log1p',
            'statistic': 'zscore',
        }
        return _derive_group_statistic(SimpleNamespace(curated=spine), spec)

    without = z_scores(drawn)
    with_cluster = z_scores(drawn + [cluster])
    assert without[['A', 'B']].notna().all()
    pd.testing.assert_series_equal(
        with_cluster[['A', 'B']], without[['A', 'B']], check_names=False
    )


def test_stand_in_lot_counts_one_building_with_no_area(monkeypatch):
    # The roll implies a building on D and no outline was found: a
    # count of 1 and missing areas, never 0 and 0.
    spine = _four_lot_kinds(monkeypatch)
    assert spine.loc['D', 'n_buildings_per_parcel'] == 1
    assert spine.loc['D', 'n_primary_buildings_per_parcel'] == 1
    for column in (
        'footprint_area_m2_in_parcel',
        'footprint_area_m2_dominant',
        'footprint_area_m2_primary',
        'max_footprint_area_m2',
    ):
        assert pd.isna(spine.loc['D', column]), column


def test_stand_in_beside_a_drawn_outline_stays_on_its_own_lot(monkeypatch):
    spine = _four_lot_kinds(monkeypatch)
    assert spine.loc['E', 'n_buildings_per_parcel'] == 1
    in_parcel = spine.loc['E', 'footprint_area_m2_in_parcel']
    assert in_parcel == pytest.approx(100.0, rel=1e-2)
    assert spine.loc['F', 'n_buildings_per_parcel'] == 1
    assert pd.isna(spine.loc['F', 'footprint_area_m2_in_parcel'])


def test_parcel_with_no_footprints_has_zero_area_not_unknown(monkeypatch):
    # The count says 0 for a parcel with no footprints; the area sums
    # must agree. Measured on Lake County FL (2026-09-08), the sum was
    # null on 98.1% of footprint-less parcels, and a vacant-land analysis
    # selects exactly those rows. B has a footprint, A has none.
    state = _parcel_spine_m(['A', 'B'], [box(0, 0, 10, 10), box(20, 0, 30, 10)])
    footprints = _footprints([{'parcel_id': 'B', 'geometry': box(22, 2, 28, 8)}])
    monkeypatch.setattr(readers, 'get_entities', lambda *a, **k: footprints)
    state = attrs.summarize_footprint_morphology(state, footprint_recipe_id='fp')
    for column in (
        'footprint_area_m2_dominant',
        'footprint_area_m2_in_parcel',
        'footprint_area_m2_primary',
    ):
        assert state.spine.loc['A', column] == 0.0, column
        assert state.spine.loc['B', column] > 0.0, column
    assert state.spine.loc['A', 'n_buildings_per_parcel'] == 0
