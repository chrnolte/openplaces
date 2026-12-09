"""Tests for NSI-first occupancy inference and the parcel-correction step.

occupancy_type is NSI-first (parcel fills gaps); reviewed parcel keywords override
the base; occupancy_type_conflict is a categorical summary with sources grouped
by unique value ('label1/label2: class | label3: class', see
table.summarize_conflicts). Value- and dwelling-based class assignment is covered
by test_resolve_by_vote. All terminology comes from the recipe config.
"""

from __future__ import annotations

import pandas as pd
import pytest

import openplaces.io.curator.occupancy as occ_mod
import openplaces.io.curator.reconcilers as rec
import openplaces.path as op_path
from openplaces.core.schema import AdminId
from openplaces.io.curator import CurateState
from openplaces.io.curator.estimators.occupancy import classify_occupancy_by_source_vote

CLASS_MAP = [
    {
        'pattern': 'Single Family',
        'match_type': 'contains',
        'occupancy_type': 'Single-Family',
    },
    {
        'pattern': 'Single-Family',
        'match_type': 'contains',
        'occupancy_type': 'Single-Family',
    },
    {'pattern': 'Multi', 'match_type': 'contains', 'occupancy_type': 'Multi-Family'},
    {
        'pattern': 'Manufactured',
        'match_type': 'contains',
        'occupancy_type': 'Manufactured Home',
    },
]

OCC_CONFIG = {
    'class_map': 'occupancy-class-map.csv',
    'residential_classes': ['Single-Family', 'Multi-Family', 'Manufactured Home'],
    'secondary_class': 'Secondary',
    'evidence': [
        {'column': 'occupancy_type_building_nsi', 'label': 'nsi'},
        {'column': 'occupancy_group_tax', 'label': 'parcel'},
    ],
    'columns': {
        'improvement_value_market': 'improvement_value_market_parcel',
        'land_value_market': 'land_value_market_parcel',
        'n_dwellings': 'n_dwellings',
    },
    'rules': {
        'multi_family_dwellings': {'class': 'Multi-Family'},
        'single_family_dwellings': {'class': 'Single-Family'},
    },
}


def _state(df: pd.DataFrame) -> CurateState:
    return CurateState(
        recipe={
            'entity': 'footprint-cheer-2026',
            'admin_id': 'US',
            'occupancy': OCC_CONFIG,
        },
        entity_recipe={},
        admin_id=AdminId('US'),
        verbose=False,
        timer=None,
        curated=df,
    )


def _patch(monkeypatch, tmp_path, keyword_rules):
    def fake_load(state, ruleset):
        # class-map vs keyword ruleset distinguished by filename
        return CLASS_MAP if 'class-map' in ruleset else keyword_rules

    monkeypatch.setattr(occ_mod, 'load_ruleset', fake_load)
    monkeypatch.setattr(
        op_path, 'reports_path', lambda *a, **k: tmp_path / 'occupancy-conflicts.csv'
    )


def _base_frame(**overrides) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            'tax_class_label_parcel': ['RES'],
            'occupancy_group_tax': ['Single Family'],
            'occupancy_type': ['Single-Family'],
            'occupancy_type_building_nsi': ['Single Family, 1 story'],
            'improvement_value_market_parcel': [100000.0],
            'land_value_market_parcel': [50000.0],
            'n_dwellings': [1.0],
        }
    )
    for k, v in overrides.items():
        df[k] = v
    return df


def test_impute_occupancy_type_is_nsi_first(monkeypatch):
    monkeypatch.setattr(occ_mod, 'load_ruleset', lambda s, r: CLASS_MAP)
    curated = pd.DataFrame(
        {
            'occupancy_type_building_nsi': ['Manufactured Home', None],
            'occupancy_group_tax': ['Single Family', 'Single Family'],
        }
    )
    out = classify_occupancy_by_source_vote(_state(curated))
    # row 0: NSI present -> Manufactured Home (not the parcel Single-Family);
    # row 1: NSI absent -> parcel fills -> Single-Family.
    assert list(out.curated['occupancy_type'].astype(object)) == [
        'Manufactured Home',
        'Single-Family',
    ]


def test_conflict_is_categorical_summary_and_base_kept(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path, keyword_rules=[])
    curated = pd.DataFrame(
        {
            'tax_class_label_parcel': ['RES', 'RES2'],
            'occupancy_group_tax': ['Single Family', 'Single Family'],
            'occupancy_type': ['Manufactured Home', 'Single-Family'],
            'occupancy_type_building_nsi': [
                'Manufactured Home',
                'Single Family, 1 story',
            ],
            'improvement_value_market_parcel': [100000.0, 100000.0],
            'land_value_market_parcel': [50000.0, 50000.0],
            'n_dwellings': [1.0, 1.0],
        }
    )
    out = rec.override_occupancy_by_keywords(_state(curated), ruleset='kw.csv').curated
    # No corrections fire -> NSI base unchanged.
    assert list(out['occupancy_type'].astype(object)) == [
        'Manufactured Home',
        'Single-Family',
    ]
    conf = out['occupancy_type_conflict'].astype(object).tolist()
    assert conf[0] == 'nsi: Manufactured Home | parcel: Single-Family'
    assert pd.isna(conf[1])


def test_conflict_buckets_non_residential(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path, keyword_rules=[])
    curated = pd.DataFrame(
        {
            'tax_class_label_parcel': ['RES', 'COM'],
            'occupancy_group_tax': ['Single Family', 'Office'],
            'occupancy_type': ['Single-Family', 'Retail'],
            'occupancy_type_building_nsi': ['Retail', 'Warehouse'],
            'improvement_value_market_parcel': [100000.0, 100000.0],
            'land_value_market_parcel': [50000.0, 50000.0],
            'n_dwellings': [1.0, 1.0],
        }
    )
    out = rec.override_occupancy_by_keywords(_state(curated), ruleset='kw.csv').curated
    conf = out['occupancy_type_conflict'].astype(object).tolist()
    # Non-residential nsi vs residential parcel -> bucketed conflict.
    assert conf[0] == 'nsi: Non-Residential | parcel: Single-Family'
    # Two different non-residential categories collapse to one bucket, so they no
    # longer count as a conflict.
    assert pd.isna(conf[1])


def test_conflict_lists_all_present_sources(monkeypatch, tmp_path):
    # Three evidence sources: NSI + FEMA agree Single-Family, parcel says
    # Multi-Family -> the summary lists all three present sources. FEMA is selected
    # generically; occupancy_type_parcel must reflect the parcel (occupancy_group_tax),
    # not the FEMA column sitting at evidence index 1.
    _patch(monkeypatch, tmp_path, keyword_rules=[])
    config = {
        **OCC_CONFIG,
        'evidence': [
            {'column': 'occupancy_type_building_nsi', 'label': 'nsi'},
            {'column': 'occupancy_type_footprint_fema', 'label': 'fema'},
            {'column': 'occupancy_group_tax', 'label': 'parcel'},
        ],
    }
    curated = pd.DataFrame(
        {
            'tax_class_label_parcel': ['RES', 'RES'],
            'occupancy_group_tax': ['Multi Family', 'Single Family'],
            'occupancy_type_footprint_fema': ['Single Family', 'Single Family'],
            'occupancy_type': ['Single-Family', 'Single-Family'],
            'occupancy_type_building_nsi': ['Single Family', 'Single Family'],
            'improvement_value_market_parcel': [100000.0, 100000.0],
            'land_value_market_parcel': [50000.0, 50000.0],
            'n_dwellings': [1.0, 1.0],
        }
    )
    state = CurateState(
        recipe={
            'entity': 'footprint-cheer-2026',
            'admin_id': 'US',
            'occupancy': config,
        },
        entity_recipe={},
        admin_id=AdminId('US'),
        verbose=False,
        timer=None,
        curated=curated,
    )
    out = rec.override_occupancy_by_keywords(state, ruleset='kw.csv').curated
    conf = out['occupancy_type_conflict'].astype(object).tolist()
    # Row 0: parcel disagrees -> sources grouped by value (nsi + fema agree),
    # groups ordered by first-appearing label in recipe order.
    assert conf[0] == 'nsi/fema: Single-Family | parcel: Multi-Family'
    # Row 1: all agree -> null.
    assert pd.isna(conf[1])
    # occupancy_type_parcel reflects the parcel evidence
    # (occupancy_group_tax), not FEMA.
    assert out['occupancy_type_parcel'].astype(object).tolist() == [
        'Multi-Family',
        'Single-Family',
    ]


def test_reviewed_keyword_overrides_nsi(monkeypatch, tmp_path):
    _patch(
        monkeypatch,
        tmp_path,
        keyword_rules=[
            {
                'pattern': 'MANUFACTURED',
                'match_type': 'contains',
                'occupancy_type': 'Manufactured Home',
                'reviewed': True,
            }
        ],
    )
    curated = _base_frame(tax_class_label_parcel=['MANUFACTURED HOUSING'])
    out = rec.override_occupancy_by_keywords(_state(curated), ruleset='kw.csv').curated
    assert out['occupancy_type'].iloc[0] == 'Manufactured Home'


@pytest.mark.parametrize('improvement', [0.0, 1000.0])
def test_low_improvement_share_keeps_base_and_writes_no_flag(
    monkeypatch, tmp_path, improvement
):
    # override_occupancy_by_keywords does not class a zero or small
    # value share as Manufactured Home (that is a resolve_by_vote
    # indicator), and writes no review flag for it (ruling M35,
    # 2026-11-30: occupancy_type_review left curated output).
    _patch(monkeypatch, tmp_path, keyword_rules=[])
    curated = _base_frame(improvement_value_market_parcel=[improvement])
    out = rec.override_occupancy_by_keywords(_state(curated), ruleset='kw.csv').curated
    assert out['occupancy_type'].iloc[0] == 'Single-Family'
    assert 'occupancy_type_review' not in out.columns


def test_dwellings_do_not_override_in_resolve_occupancy(monkeypatch, tmp_path):
    # n_dwellings>=2 multi-family assignment moved to resolve_by_vote; here the
    # base class must be left untouched.
    _patch(monkeypatch, tmp_path, keyword_rules=[])
    curated = _base_frame(n_dwellings=[3.0])
    out = rec.override_occupancy_by_keywords(_state(curated), ruleset='kw.csv').curated
    assert out['occupancy_type'].iloc[0] == 'Single-Family'


def test_missing_occupancy_config_columns_noop(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path, keyword_rules=[])
    curated = pd.DataFrame({'tax_class_label_parcel': ['RES']})  # no occupancy_type
    out = rec.override_occupancy_by_keywords(_state(curated), ruleset='kw.csv').curated
    assert 'occupancy_type_conflict' not in out.columns


def test_unknown_class_passes_through(monkeypatch):
    # Non-residential NSI label has no class-map rule -> kept verbatim.
    monkeypatch.setattr(occ_mod, 'load_ruleset', lambda s, r: CLASS_MAP)
    curated = pd.DataFrame(
        {'occupancy_type_building_nsi': ['Retail'], 'occupancy_group_tax': [None]}
    )
    out = classify_occupancy_by_source_vote(_state(curated))
    assert out.curated['occupancy_type'].iloc[0] == 'Retail'


def test_secondary_priority_is_no_longer_decided_here(monkeypatch):
    # The accessory-structure demotion moved out of this step into a
    # Secondary decision in resolve_by_vote, so that a habitable home on a
    # manufactured-home-community parcel can outscore it on evidence rather
    # than being demoted first and rescued afterwards. This step now reports
    # only what the evidence says, which for this row is nothing.
    monkeypatch.setattr(occ_mod, 'load_ruleset', lambda s, r: CLASS_MAP)
    curated = pd.DataFrame(
        {
            'occupancy_type_building_nsi': [None],
            'occupancy_group_tax': [None],
            'priority_on_parcel': ['secondary'],
        }
    )
    out = classify_occupancy_by_source_vote(_state(curated)).curated
    assert out['occupancy_type'].isna().all()
