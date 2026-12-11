"""The second width method: the median of cuts across the long axis.

Fabricated shapes whose cuts have known lengths: the cuts of N = 10 sit
at the midpoints of ten equal segments of the rectangle's length.
"""

from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely import affinity
from shapely.geometry import Polygon, box

from openplaces.geo.polygon import (
    DEFAULT_N_CUTS,
    describe_width_method,
    measure_cross_sections,
    measure_length_and_width,
    read_width_method,
)
from openplaces.io.curator import CurateState
from openplaces.io.curator.outline_measures import measure_outline_length_and_width
from openplaces.io.delivery.slicing import _measure_pieces

MEDIAN = 'median_cross_section'
RECTANGLE = 'minimum_rotated_rectangle'
UTM = 'EPSG:32617'


def _both(shape, n_cuts=10):
    rect = measure_length_and_width([shape], RECTANGLE)
    median = measure_length_and_width([shape], MEDIAN, n_cuts)
    return (rect[0][0], rect[1][0]), (median[0][0], median[1][0])


def test_a_rectangle_has_the_same_width_by_both_methods():
    shape = affinity.rotate(box(0, 0, 20, 8), 25, origin=(0, 0))
    (rect_length, rect_width), (length, width) = _both(shape)
    assert length == rect_length
    assert rect_width == pytest.approx(8.0)
    assert width == pytest.approx(8.0)


def test_the_length_is_the_rectangles_whatever_the_method():
    shape = Polygon([(0, 0), (20, 0), (20, 4), (4, 4), (4, 10), (0, 10)])
    (rect_length, _), (length, _) = _both(shape)
    assert length == rect_length == pytest.approx(20.0)


def test_an_l_shape_takes_the_width_of_its_long_wing():
    # Cuts at x = 1 and 3 cross the 10 m wing, the other eight the
    # 4 m one: the median is 4 m, the rectangle 10 m.
    shape = Polygon([(0, 0), (20, 0), (20, 4), (4, 4), (4, 10), (0, 10)])
    (_, rect_width), (_, width) = _both(shape)
    assert rect_width == pytest.approx(10.0)
    assert width == pytest.approx(4.0)


def test_a_porch_does_not_widen_the_median():
    # A 20 m by 8 m body with a 4 m by 2 m porch on its long side.
    shape = Polygon(
        [(0, 0), (20, 0), (20, 8), (12, 8), (12, 10), (8, 10), (8, 8), (0, 8)]
    )
    (_, rect_width), (_, width) = _both(affinity.rotate(shape, 33))
    assert rect_width == pytest.approx(10.0)
    assert width == pytest.approx(8.0)


def test_a_hole_counts_only_what_lies_inside():
    # 20 m by 10 m with a 2 m courtyard running from x = 2 to x = 18:
    # eight of ten cuts cross it and measure 10 - 2 = 8 m, summed
    # over both sides.
    shape = Polygon(
        [(0, 0), (20, 0), (20, 10), (0, 10)],
        holes=[[(2, 4), (18, 4), (18, 6), (2, 6)]],
    )
    (_, rect_width), (_, width) = _both(shape)
    assert rect_width == pytest.approx(10.0)
    assert width == pytest.approx(8.0)
    cuts = measure_cross_sections([shape], 10)[0]
    assert cuts.tolist() == pytest.approx([10.0] + [8.0] * 8 + [10.0])


def test_a_multipolygon_sums_its_parts_along_each_cut():
    # Two 10 m by 4 m parts 3 m apart: cuts every 2.3 m from 1.15 m,
    # two of ten (10.35 m, 12.65 m) fall in the gap.
    shape = shapely.MultiPolygon([box(0, 0, 10, 4), box(13, 0, 23, 4)])
    (length, width) = _both(shape)[1]
    assert length == pytest.approx(23.0)
    assert width == pytest.approx(4.0)
    cuts = measure_cross_sections([shape], 10)[0]
    assert cuts.tolist() == pytest.approx([4.0] * 4 + [0.0] * 2 + [4.0] * 4)


def test_a_thin_sliver_and_a_flat_shape():
    sliver = box(0, 0, 10, 0.01)
    (_, rect_width), (_, width) = _both(sliver)
    assert width == pytest.approx(rect_width) == pytest.approx(0.01)
    flat = Polygon([(0, 0), (1, 0), (2, 0)])
    (_, width_flat) = _both(flat)[1]
    assert math.isnan(width_flat)
    assert np.isnan(measure_cross_sections([flat, None], 5)).all()


def test_a_median_cut_of_zero_length_is_missing():
    # Two 1 m posts 12 m apart: the cuts at x = 2, 6 and 10 all fall
    # between them, so the median is 0 and nothing is measured.
    shape = shapely.MultiPolygon([box(0, 0, 1, 4), box(11, 0, 12, 4)])
    length, width = measure_length_and_width([shape], MEDIAN, 3)
    assert math.isnan(width[0]) and math.isnan(length[0])
    assert measure_cross_sections([shape], 3)[0].tolist() == [0.0, 0.0, 0.0]


def test_one_cut_measures_the_middle():
    # A 12 m by 4 m block with a 2 m notch in the middle of one side:
    # the one cut, at x = 6, crosses the notch and measures 2 m.
    shape = Polygon([(0, 0), (12, 0), (12, 4), (7, 4), (7, 2), (5, 2), (5, 4), (0, 4)])
    assert measure_cross_sections([shape], 1)[0].tolist() == pytest.approx([2.0])


@pytest.mark.parametrize('n_cuts', [0, -3, 2.5, True, '10', None])
def test_n_cuts_must_be_a_whole_number_of_at_least_one(n_cuts):
    with pytest.raises(ValueError, match='n_cuts'):
        measure_length_and_width([box(0, 0, 2, 1)], MEDIAN, n_cuts)
    with pytest.raises(ValueError, match='n_cuts'):
        measure_cross_sections([box(0, 0, 2, 1)], n_cuts)


def test_the_label_names_the_method_and_the_number_of_cuts():
    assert describe_width_method(MEDIAN, 10) == 'median of 10 cross sections'
    assert describe_width_method(RECTANGLE) == 'minimum rotated rectangle'
    assert read_width_method('obm (median of 25 cross sections)') == (MEDIAN, 25)
    assert read_width_method('median of 3 cross sections') == (MEDIAN, 3)
    assert read_width_method('condo_cluster.obm (minimum rotated rectangle)') == (
        RECTANGLE,
        DEFAULT_N_CUTS,
    )
    for label in ('obm (median of 0 cross sections)', 'obm', 'withheld', None):
        assert read_width_method(label) is None


def _frame():
    porch = Polygon(
        [(0, 0), (20, 0), (20, 8), (12, 8), (12, 10), (8, 10), (8, 8), (0, 8)]
    )
    return gpd.GeoDataFrame(
        {'geometry_source': ['obm', 'parcel.somecounty']},
        geometry=[
            affinity.translate(porch, 400_000, 3_900_000),
            affinity.translate(box(0, 0, 30, 30), 400_100, 3_900_000),
        ],
        index=pd.Index(['a', 'b'], name='footprint_id'),
        crs=UTM,
    )


def _state(frame):
    return CurateState(
        recipe={'entity': {'entity_type': 'footprint'}},
        entity_recipe={},
        admin_id=None,
        verbose=False,
        timer=None,
        curated=frame,
    )


def test_the_step_writes_the_median_width_beside_the_rectangle():
    out = measure_outline_length_and_width(_state(_frame())).curated
    # width stays the rectangle's short side; the porch does not widen
    # width_median.
    assert out.loc['a', 'width'] == pytest.approx(10.0, rel=1e-3)
    assert out.loc['a', 'width_source'] == 'obm (minimum rotated rectangle)'
    assert out.loc['a', 'width_median'] == pytest.approx(8.0, rel=1e-3)
    assert out.loc['a', 'width_median_source'] == 'obm (median of 11 cross sections)'
    assert out.loc['a', 'length'] == pytest.approx(20.0, rel=1e-3)
    assert out.loc['a', 'length_source'] == 'obm (minimum rotated rectangle)'
    assert pd.isna(out.loc['b', 'width_median'])
    assert pd.isna(out.loc['b', 'width_median_source'])
    five = measure_outline_length_and_width(_state(_frame()), n_cuts=5).curated
    assert five.loc['a', 'width_median_source'] == 'obm (median of 5 cross sections)'
    assert five.loc['a', 'width_source'] == 'obm (minimum rotated rectangle)'


def test_the_step_refuses_a_bad_number_of_cuts():
    with pytest.raises(ValueError, match='n_cuts'):
        measure_outline_length_and_width(_state(_frame()), n_cuts=0)


def test_a_zero_median_leaves_width_median_missing_and_width_measured():
    # Two posts 10 m apart: the middle cut crosses neither.
    posts = shapely.MultiPolygon([box(0, 0, 1, 4), box(11, 0, 12, 4)])
    frame = gpd.GeoDataFrame(
        {'geometry_source': ['obm']},
        geometry=[affinity.translate(posts, 400_000, 3_900_000)],
        index=pd.Index(['a'], name='footprint_id'),
        crs=UTM,
    )
    out = measure_outline_length_and_width(_state(frame), n_cuts=3).curated
    assert out.loc['a', 'length'] == pytest.approx(12.0, rel=1e-3)
    assert out.loc['a', 'width'] == pytest.approx(4.0, rel=1e-3)
    assert pd.isna(out.loc['a', 'width_median'])
    assert pd.isna(out.loc['a', 'width_median_source'])


def test_a_cut_piece_is_measured_by_the_cuts_its_label_names():
    porch = Polygon(
        [(0, 0), (20, 0), (20, 8), (12, 8), (12, 10), (8, 10), (8, 8), (0, 8)]
    )
    pieces = gpd.GeoSeries([affinity.translate(porch, 400_000, 3_900_000)] * 2, crs=UTM)
    rect = 'obm (minimum rotated rectangle)'
    sliced = pd.DataFrame(
        {
            'length': [1.0, 1.0],
            'width': [1.0, 1.0],
            'width_median': [1.0, 1.0],
            'length_source': [rect] * 2,
            'width_source': [rect] * 2,
            'width_median_source': [
                'obm (median of 5 cross sections)',
                'obm (median of 1 cross sections)',
            ],
        }
    )
    _measure_pieces(sliced, pieces)
    # Five cuts miss the porch at x = 8 to 12 but for the middle one;
    # one cut, at x = 10, crosses it.
    assert sliced['width_median'].tolist() == pytest.approx([8.0, 10.0], rel=1e-3)
    assert sliced['width'].tolist() == pytest.approx([10.0, 10.0], rel=1e-3)
    assert sliced['length'].tolist() == pytest.approx([20.0, 20.0], rel=1e-3)
