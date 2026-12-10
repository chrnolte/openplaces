"""The delivered length and width of a building outline.

`geo.polygon.measure_length_and_width` measures, the curate step
`measure_outline_length_and_width` writes the columns and their labels,
the delivery measures a piece it cut again and withholds a restricted
outline's measures with the outline. Fabricated geometries only.
"""

from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box

from openplaces.geo.polygon import LENGTH_WIDTH_METHODS, measure_length_and_width
from openplaces.io.curator import CurateState
from openplaces.io.curator.outline_measures import (
    find_unmeasured_outlines,
    label_length_and_width,
    measure_outline_length_and_width,
)
from openplaces.io.delivery.redaction import withhold
from openplaces.io.delivery.slicing import _measure_pieces

# UTM 17N: a metric CRS in eastern North Carolina, where a fabricated
# outline drawn in meters keeps its sides when the step reprojects it.
UTM = 'EPSG:32617'
X0, Y0 = 400_000.0, 3_900_000.0


def _state(frame, entity_type='footprint') -> CurateState:
    return CurateState(
        recipe={'entity': {'entity_type': entity_type}},
        entity_recipe={},
        admin_id=None,
        verbose=False,
        timer=None,
        curated=frame,
    )


def _at(geom):
    return affinity.translate(geom, X0, Y0)


def test_a_rectangle_at_an_angle_returns_its_sides():
    rectangle = affinity.rotate(box(0, 0, 20, 8), 30, origin=(0, 0))
    length, width = measure_length_and_width([rectangle])
    assert length[0] == pytest.approx(20.0)
    assert width[0] == pytest.approx(8.0)


def test_an_l_shape_returns_the_rectangle_around_both_wings():
    # Wings of 20 m by 4 m and 4 m by 10 m: the smallest rectangle at
    # any angle is the 20 m by 10 m one around both.
    shape = Polygon([(0, 0), (20, 0), (20, 4), (4, 4), (4, 10), (0, 10)])
    length, width = measure_length_and_width([shape])
    assert length[0] == pytest.approx(20.0)
    assert width[0] == pytest.approx(10.0)


def test_a_square_has_equal_sides():
    length, width = measure_length_and_width([affinity.rotate(box(0, 0, 9, 9), 17)])
    assert length[0] == pytest.approx(9.0)
    assert width[0] == pytest.approx(9.0)


def test_a_multipolygon_is_measured_as_one_shape():
    shape = shapely.MultiPolygon([box(0, 0, 4, 4), box(10, 0, 14, 4)])
    length, width = measure_length_and_width([shape])
    assert (length[0], width[0]) == pytest.approx((14.0, 4.0))


@pytest.mark.parametrize(
    'geom',
    [
        None,
        Polygon(),
        Polygon([(0, 0), (1, 0), (2, 0)]),
        LineString([(0, 0), (5, 5)]),
        Point(1, 1),
    ],
    ids=['missing', 'empty', 'collinear', 'line', 'point'],
)
def test_a_degenerate_or_empty_geometry_is_missing(geom):
    length, width = measure_length_and_width([geom, box(0, 0, 3, 2)])
    assert math.isnan(length[0]) and math.isnan(width[0])
    assert (length[1], width[1]) == pytest.approx((3.0, 2.0))


def test_an_unknown_method_raises():
    with pytest.raises(ValueError, match='most_common_width'):
        measure_length_and_width([box(0, 0, 1, 1)], method='most_common_width')


def _outlines() -> gpd.GeoDataFrame:
    drawn = _at(affinity.rotate(box(0, 0, 18, 5), 40, origin=(0, 0)))
    return gpd.GeoDataFrame(
        {
            'geometry_source': [
                'obm',
                'parcel.somecounty',
                'condo_cluster.obm',
                'microsoft',
                'obm',
                'condo_cluster.parcel.somecounty',
            ],
        },
        geometry=[
            drawn,
            _at(box(100, 0, 140, 30)),
            _at(box(200, 0, 260, 40)),
            None,
            Polygon(),
            _at(box(300, 0, 350, 20)),
        ],
        index=pd.Index(['a', 'b', 'c', 'd', 'e', 'f'], name='footprint_id'),
        crs=UTM,
    )


def test_the_step_measures_drawn_outlines_and_leaves_the_rest_missing():
    out = measure_outline_length_and_width(_state(_outlines())).curated
    assert out.loc['a', 'length'] == pytest.approx(18.0, rel=1e-3)
    assert out.loc['a', 'width'] == pytest.approx(5.0, rel=1e-3)
    # A parcel-shaped stand-in, a cluster made from parcels, a row
    # with no geometry and one with an empty geometry get no value
    # and no label.
    for row in ('b', 'd', 'e', 'f'):
        for column in ('length', 'width', 'width_median'):
            assert pd.isna(out.loc[row, column]), (row, column)
            assert pd.isna(out.loc[row, f'{column}_source']), (row, column)
    measured = out['length'].notna()
    assert (out.loc[measured, 'length'] >= out.loc[measured, 'width']).all()
    assert (
        out.loc[measured, 'width'] >= out.loc[measured, 'width_median'] - 1e-6
    ).all()


def test_a_cluster_outline_a_source_drew_is_measured():
    out = measure_outline_length_and_width(_state(_outlines())).curated
    assert out.loc['c', 'length'] == pytest.approx(60.0, rel=1e-3)
    assert out.loc['c', 'width'] == pytest.approx(40.0, rel=1e-3)
    assert out.loc['c', 'length_source'] == (
        'condo_cluster.obm (minimum rotated rectangle)'
    )


def test_a_cluster_made_from_parcels_is_not_measured():
    out = measure_outline_length_and_width(_state(_outlines())).curated
    assert pd.isna(out.loc['f', 'length']) and pd.isna(out.loc['f', 'width'])
    unmeasured = find_unmeasured_outlines(_outlines(), {'entity_type': 'footprint'})
    assert unmeasured.tolist() == [False, True, False, False, False, True]


def test_the_own_entity_type_is_no_stand_in():
    # The recipe's own entity type, bare or behind the cluster prefix,
    # is not another entity's layer.
    frame = pd.DataFrame(
        {'geometry_source': ['condo_cluster.footprint.x', 'footprint.x']}
    )
    assert find_unmeasured_outlines(frame, {'entity_type': 'footprint'}).tolist() == [
        False,
        False,
    ]
    assert find_unmeasured_outlines(frame, {'entity_type': 'building'}).tolist() == [
        True,
        True,
    ]


def test_the_label_names_the_outline_source_and_the_method():
    out = measure_outline_length_and_width(_state(_outlines())).curated
    for column in ('length_source', 'width_source'):
        assert out.loc['a', column] == 'obm (minimum rotated rectangle)'
    assert out.loc['a', 'width_median_source'] == 'obm (median of 11 cross sections)'
    # Every method's phrase reaches the label.
    for method, phrase in LENGTH_WIDTH_METHODS.items():
        labels = label_length_and_width(pd.Series(['msft', None]), method, 7)
        filled = phrase.format(n_cuts=7)
        assert labels.tolist() == [f'msft ({filled})', filled]


def test_the_measures_are_not_marked_imputed():
    from openplaces.io.curator.provenance import is_imputed

    out = measure_outline_length_and_width(_state(_outlines())).curated
    assert not is_imputed(out['length_source']).any()
    assert not is_imputed(out['width_source']).any()
    assert not is_imputed(out['width_median_source']).any()


def test_a_restricted_outlines_length_and_width_never_ship():
    """Rule 1 leaves out the row whose outline a restricted source
    drew, and rule 2 empties a measure whose label names it, so neither
    the outline nor its sides reach a shipped file."""
    frame = gpd.GeoDataFrame(
        {
            'admin3_id': ['US-XX-AAA', 'US-XX-AAA', 'US-XX-BBB'],
            'geometry_source': ['closedfp', 'obm', 'obm'],
        },
        geometry=[
            _at(box(0, 0, 12, 6)),
            _at(box(50, 0, 70, 9)),
            _at(box(90, 0, 99, 7)),
        ],
        index=pd.Index(['a', 'b', 'c'], name='footprint_id'),
        crs=UTM,
    )
    frame = measure_outline_length_and_width(_state(frame)).curated
    # A cell whose label alone names the restricted source (as a
    # measure carried from its outline would) goes too.
    frame.loc['c', 'length_source'] = 'closedfp (minimum rotated rectangle)'
    frame.loc['c', 'width_source'] = 'closedfp (minimum rotated rectangle)'
    frame.loc['c', 'width_median_source'] = 'closedfp (median of 11 cross sections)'
    source = {
        'source_id': 'closedfp',
        'entity_type': 'footprint',
        'admin_id': 'US-XX-AAA',
        'attributes': [],
        'reasons': ['redistribution restricted'],
    }
    shipped, counts = withhold(frame, [source], 'admin3_id', {'closedfp', 'obm'})
    assert 'a' not in shipped.index
    assert pd.isna(shipped.loc['c', 'length'])
    assert pd.isna(shipped.loc['c', 'width'])
    assert pd.isna(shipped.loc['c', 'width_median'])
    assert shipped.loc['c', 'length_source'] == 'withheld'
    assert shipped.loc['c', 'width_median_source'] == 'withheld'
    # The open outline's measures ship.
    assert shipped.loc['b', 'length'] == pytest.approx(20.0, rel=1e-3)
    assert shipped.loc['b', 'width_source'] == 'obm (minimum rotated rectangle)'
    assert shipped.loc['b', 'width_median'] == pytest.approx(9.0, rel=1e-3)
    assert shipped.loc['b', 'width_median_source'] == (
        'obm (median of 11 cross sections)'
    )
    assert counts['closedfp']['rows'] == 1


def test_a_piece_the_delivery_cuts_is_measured_again():
    pieces = gpd.GeoSeries(
        [_at(box(0, 0, 10, 4)), _at(box(10, 0, 30, 4)), _at(box(0, 10, 5, 15))],
        crs=UTM,
    )
    sliced = pd.DataFrame(
        {
            # The copies' values, measured on the uncut outline.
            'length': [30.0, 30.0, 40.0],
            'width': [4.0, 4.0, 40.0],
            'length_source': [
                'obm (minimum rotated rectangle)',
                'obm (minimum rotated rectangle)',
                pd.NA,
            ],
            'width_source': [
                'obm (minimum rotated rectangle)',
                'obm (minimum rotated rectangle)',
                pd.NA,
            ],
        }
    )
    _measure_pieces(sliced, pieces)
    assert sliced['length'].iloc[:2].tolist() == pytest.approx([10.0, 20.0], rel=1e-3)
    assert sliced['width'].iloc[:2].tolist() == pytest.approx([4.0, 4.0], rel=1e-3)
    # A copy the curate left unmeasured stays unmeasured.
    assert np.isnan(sliced['length'].iloc[2]) and np.isnan(sliced['width'].iloc[2])
    assert pd.isna(sliced['length_source'].iloc[2])


def test_a_piece_the_delivery_cuts_gets_its_own_median_width():
    # An uncut 30 m outline: a 4 m body with a 10 m wing at its west
    # end. Cut at x = 10, the east piece is all body (median 4 m) and
    # the west piece all wing (10 m).
    pieces = gpd.GeoSeries([_at(box(0, 0, 10, 10)), _at(box(10, 0, 30, 4))], crs=UTM)
    label = 'obm (median of 11 cross sections)'
    rect = 'obm (minimum rotated rectangle)'
    sliced = pd.DataFrame(
        {
            'length': [30.0, 30.0],
            'width': [10.0, 10.0],
            'width_median': [4.0, 4.0],
            'length_source': [rect, rect],
            'width_source': [rect, rect],
            'width_median_source': [label, label],
        }
    )
    _measure_pieces(sliced, pieces)
    assert sliced['width_median'].tolist() == pytest.approx([10.0, 4.0], rel=1e-3)
    assert sliced['width'].tolist() == pytest.approx([10.0, 4.0], rel=1e-3)
    assert sliced['length'].tolist() == pytest.approx([10.0, 20.0], rel=1e-3)
    assert sliced['width_median_source'].tolist() == [label, label]


def test_the_cheer_footprint_bundle_ships_length_and_width():
    from openplaces.io.delivery import share_columns
    from openplaces.recipe import get_recipe_by_id

    recipe = get_recipe_by_id('US_footprint-cheer-2026')
    columns, _ = share_columns(recipe)
    assert {'length', 'width'} <= set(columns)
    steps = [s.get('step') for s in recipe['pipeline']]
    assert 'measure_outline_length_and_width' in steps
    order = steps.index('order_columns')
    assert steps.index('measure_outline_length_and_width') < order
    drop = recipe['pipeline'][order].get('drop') or []
    assert 'length' not in drop and 'width' not in drop
    # width_median is curated but not shipped until the maintainer
    # rules: not under share, and kept out of the evidence file, which
    # otherwise takes every curated column no share lists.
    assert 'width_median' not in columns


def test_width_median_leaves_in_no_delivered_file():
    from openplaces.io.delivery import (
        UnreleasedColumnError,
        _is_never_delivered,
        _refuse_unreleased_columns,
    )

    assert _is_never_delivered('width_median')
    assert _is_never_delivered('width_median_source')
    assert not _is_never_delivered('width')
    assert not _is_never_delivered('width_source')
    with pytest.raises(UnreleasedColumnError):
        _refuse_unreleased_columns(['length', 'width', 'width_median'])


def test_width_median_is_registered():
    from openplaces.core.attribute_registry import load_registry

    registry = load_registry()
    assert registry.loc['width_median', 'unit'] == 'm'
    assert registry.loc['width_median', 'data_type'] == 'float'
