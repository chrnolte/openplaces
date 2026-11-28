"""Tests for the graduated-renderer retarget in the QGIS generator."""

import math
import re
import xml.etree.ElementTree as ET
import zipfile

import pandas as pd
import pytest

from openplaces.viz.qgis_map.generator import (
    _classes,
    _default_template_path,
    _retarget_graduated,
)
from openplaces.viz.qgis_map.style_registry import get_style_variants


def _clone():
    clone = ET.Element('maplayer')
    renderer = ET.SubElement(clone, 'renderer-v2', {'type': 'graduatedSymbol'})
    ET.SubElement(renderer, 'ranges')
    ET.SubElement(renderer, 'symbols')
    return clone


@pytest.fixture
def values_parquet(tmp_path):
    """A value column in stored units, spread over four decades."""
    path = tmp_path / 'values.parquet'
    pd.DataFrame({'structure_value': [1e4 * i for i in range(1, 121)]}).to_parquet(path)
    return path


def test_quantile_breaks_are_in_the_rendered_unit(values_parquet):
    """The renderer classifies a scaled expression, so breaks must scale.

    A registry row with a scale and no explicit breaks classified in raw
    units, so every feature fell outside every class and the layer
    rendered empty.
    """
    clone = _clone()
    _retarget_graduated(
        clone,
        values_parquet,
        'structure_value',
        scale='0.001',
        verbose=False,
    )
    renderer = clone.find('.//renderer-v2')
    assert renderer.get('attr') == '"structure_value" * 0.001'

    ranges = renderer.find('ranges').findall('range')
    assert ranges
    lower = float(ranges[0].get('lower'))
    upper = float(ranges[-1].get('upper'))
    # Data runs 10,000 to 1,200,000; displayed in thousands.
    assert lower == pytest.approx(10.0)
    assert upper == pytest.approx(1200.0)


def test_unscaled_breaks_are_unchanged(values_parquet):
    clone = _clone()
    _retarget_graduated(clone, values_parquet, 'structure_value', verbose=False)
    ranges = clone.find('.//renderer-v2').find('ranges').findall('range')
    assert float(ranges[0].get('lower')) == pytest.approx(10000.0)
    assert float(ranges[-1].get('upper')) == pytest.approx(1200000.0)


# The registry row of the stories view (ruling of 2026-11-27).
_STORY_BREAKS = '0.75|1.25|1.75|2.25|2.75|3.25|3.75|4.25|6.25'


class _Null:
    """QGIS NULL: arithmetic on it stays NULL."""

    def _propagate(self, *_):
        return self

    __truediv__ = __add__ = __mul__ = _propagate


_NULL = _Null()


def _evaluate(expression, value):
    """Evaluate the renderer's stories expression as QGIS would.

    The expression uses only a field reference, arithmetic, floor and
    coalesce, so Python evaluates it once the field is bound and NULL
    propagates through the arithmetic.
    """
    namespace = {
        'x': _NULL if value is None else value,
        'floor': lambda v: v if v is _NULL else math.floor(v),
        'coalesce': lambda *args: next(a for a in args if a is not _NULL),
    }
    code = expression.replace('"n_stories"', 'x')
    return eval(code, {'__builtins__': {}}, namespace)


def _stories_renderer(tmp_path, values):
    path = tmp_path / 'stories.parquet'
    pd.DataFrame({'n_stories': pd.Series(values, dtype='float64')}).to_parquet(path)
    clone = _clone()
    _retarget_graduated(
        clone,
        path,
        'n_stories',
        explicit_breaks=_STORY_BREAKS,
        step='0.5',
        verbose=False,
    )
    return clone.find('renderer-v2')


def _labels_by_range(renderer, value):
    """Labels of the ranges that draw *value*, by the renderer's own test."""
    shown = _evaluate(renderer.get('attr'), value)
    return [
        r.get('label')
        for r in renderer.find('ranges')
        if float(r.get('lower')) <= shown <= float(r.get('upper'))
    ]


def _labels_by_rule(renderer, value):
    """Labels of the rule filters (_classes) that select *value*."""
    shown = _evaluate(renderer.get('attr'), value)
    out = []
    for filter_expr, label, _, _ in _classes(renderer):
        match = re.fullmatch(r'\(.*\) (>=|>) (\S+) AND \(.*\) <= (\S+)', filter_expr)
        assert match, filter_expr
        op, lower, upper = match.group(1), float(match.group(2)), float(match.group(3))
        above = shown >= lower if op == '>=' else shown > lower
        if above and shown <= upper:
            out.append(label)
    return out


def test_registry_stories_view_is_the_tested_one():
    """The registry row carries the bounds and step tested below."""
    [stories] = [
        v
        for v in get_style_variants('footprint-output')
        if v.style_key == 'footprint-output-n-stories'
    ]
    assert stories.attr_override == 'n_stories'
    assert stories.attr_breaks == _STORY_BREAKS
    assert stories.attr_step == '0.5'

    # attr_override needs a graduated prototype in the template.
    with zipfile.ZipFile(_default_template_path()) as zf:
        [name] = [n for n in zf.namelist() if n.endswith('.qgs')]
        root = ET.fromstring(zf.read(name))
    [layer] = [
        ml
        for ml in root.iter('maplayer')
        if ml.findtext('layername') == stories.template_layer_name
    ]
    assert layer.find('renderer-v2').get('type') == 'graduatedSymbol'


class TestHalfStoryClasses:
    """Decimal story counts are drawn in half-story classes."""

    VALUES = [1.0, 1.33, 1.5, 2.5, 6.5, 40.0, None]
    EXPECTED = {
        1.0: '1',
        1.33: '1.5',
        1.5: '1.5',
        2.5: '2.5',
        6.5: '6.5 and more',
        40.0: '6.5 and more',
        None: 'No value',
    }

    def test_each_value_falls_in_exactly_one_class(self, tmp_path):
        renderer = _stories_renderer(tmp_path, self.VALUES)
        for value, label in self.EXPECTED.items():
            assert _labels_by_range(renderer, value) == [label], value
            assert _labels_by_rule(renderer, value) == [label], value

    def test_class_list_is_half_steps_then_wider_classes(self, tmp_path):
        renderer = _stories_renderer(tmp_path, self.VALUES)
        labels = [r.get('label') for r in renderer.find('ranges')]
        assert labels == [
            'No value',
            '1',
            '1.5',
            '2',
            '2.5',
            '3',
            '3.5',
            '4',
            '4.5 to 6',
            '6.5 and more',
        ]

    def test_halves_round_up(self, tmp_path):
        renderer = _stories_renderer(tmp_path, [1.2, 1.25, 1.75, 2.0])
        assert _labels_by_range(renderer, 1.2) == ['1']
        assert _labels_by_range(renderer, 1.25) == ['1.5']
        assert _labels_by_range(renderer, 1.75) == ['2']

    def test_values_below_one_are_drawn_in_the_first_class(self, tmp_path):
        renderer = _stories_renderer(tmp_path, [0.0, 0.4, 1.0, 2.0])
        labels = [r.get('label') for r in renderer.find('ranges')]
        assert labels[0] == '1 or less'
        assert _labels_by_range(renderer, 0.0) == ['1 or less']
        assert _labels_by_range(renderer, 0.4) == ['1 or less']
        # No open top class when nothing exceeds the last bound.
        assert labels[-1] == '4.5 to 6'

    def test_class_colors_do_not_depend_on_the_data(self, tmp_path):
        tall = _stories_renderer(tmp_path, [1.0, 40.0])
        low = _stories_renderer(tmp_path, [1.0, 2.0])

        def colors(renderer):
            return {
                s.get('name'): next(
                    o.get('value') for o in s.iter('Option') if o.get('name') == 'color'
                )
                for s in renderer.find('symbols')
            }

        tall_colors, low_colors = colors(tall), colors(low)
        for name, color in low_colors.items():
            assert tall_colors[name] == color
