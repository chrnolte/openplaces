"""A list of `process_by.layer_pattern` patterns is tried in order.

MassGIS ships one geodatabase per town and release with layers named
by the town's number (M261Assess), except one release whose layers
read M000. A second, wildcard pattern finds the assessor layer inside
that town's own file; each pattern must match exactly one layer.
Fabricated layer lists: the file's layer names are set on the
partition, so no file is read.
"""

from __future__ import annotations

import pandas as pd
import pytest

from openplaces.io.ingester.table_ingester import TableIngester

PATTERNS = ['M{town_code}Assess', 'M*Assess']


def _ingester(layers: list[str]) -> TableIngester:
    ti = TableIngester.__new__(TableIngester)
    ti.recipe = {'process_by': {'admin_level': 3, 'layer_pattern': PATTERNS}}
    ti.download_partition = {
        'partition_id_to_download': 'CY21_FY21',
        'admin_id_crosswalk_reverse': pd.Series(
            ['261'],
            index=pd.Index(['XX-AA-SA'], name='admin3_id'),
            name='town_code',
        ),
        'layer_names': {'town.gdb': layers},
    }
    ti.processing_chunk = {'admin_id_to_process': 'XX-AA-SA'}
    ti.verbose = False
    return ti


def test_the_unit_code_pattern_wins_where_it_matches():
    layers = ['M261TaxPar', 'M261Assess', 'M261_LUT']
    assert _ingester(layers)._resolve_layer_pattern(PATTERNS, 'town.gdb') == (
        'M261Assess'
    )


def test_a_release_with_another_prefix_falls_to_the_next_pattern():
    layers = ['M000TaxPar', 'M000Assess', 'M000_LUT', 'M000OthLeg']
    assert _ingester(layers)._resolve_layer_pattern(PATTERNS, 'town.gdb') == (
        'M000Assess'
    )


def test_a_single_pattern_still_raises_on_the_other_prefix():
    # The failure the cluster ran into, kept as the behavior of one
    # pattern: no fallback that was not asked for.
    layers = ['M000TaxPar', 'M000Assess']
    with pytest.raises(ValueError, match='M261Assess'):
        _ingester(layers)._resolve_layer_pattern('M{town_code}Assess', 'town.gdb')


def test_a_pattern_matching_several_layers_raises():
    layers = ['M000Assess', 'M001Assess']
    with pytest.raises(ValueError, match='exactly one'):
        _ingester(layers)._resolve_layer_pattern(PATTERNS, 'town.gdb')


def test_no_pattern_matching_raises_and_lists_the_layers():
    layers = ['M261TaxPar', 'M261_LUT']
    with pytest.raises(ValueError, match='M261_LUT') as err:
        _ingester(layers)._resolve_layer_pattern(PATTERNS, 'town.gdb')
    assert 'M261Assess' in str(err.value)
