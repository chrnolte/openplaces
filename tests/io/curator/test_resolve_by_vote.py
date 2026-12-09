"""Tests for the generic weighted-voting reconciler (resolve_by_vote).

Each decision tallies the weights of its matched indicators; among decisions that
reach their min_score, the highest score wins (ties broken by recipe order). The
manufactured-home scenario checks that low value plus a parcel/NSI
manufactured-home signal outvote a lone n_dwellings>=2 multi-family vote, while
a genuine multi-unit parcel still resolves to Multi-Family.
"""

from __future__ import annotations

import pandas as pd

from openplaces.core.schema import AdminId
from openplaces.io.curator import CurateState
from openplaces.io.curator.reconcilers import resolve_by_vote

MANUFACTURED_HOME_DECISION = {
    'class': 'Manufactured Home',
    'min_score': 2,
    'indicators': [
        {
            'type': 'value_share_below',
            'value': 'improvement_value_market_parcel',
            'total': ['improvement_value_market_parcel', 'land_value_market_parcel'],
            'max_ratio': 0.025,
            'include_zero': True,
        },
        {
            'type': 'keyword',
            'column': 'tax_class_label_parcel',
            'pattern': 'MOBILE|MANUFACTURED|SINGLE WIDE|DOUBLE WIDE',
            'regex': True,
        },
        {
            'type': 'equals',
            'column': 'occupancy_group_tax',
            'value': 'Manufactured Home',
        },
    ],
}

MULTI_FAMILY_DECISION = {
    'class': 'Multi-Family',
    'source': 'multi_family_dwellings',
    'min_score': 1,
    'indicators': [{'type': 'numeric_at_least', 'column': 'n_dwellings', 'min': 2}],
}

DECISIONS = [MANUFACTURED_HOME_DECISION, MULTI_FAMILY_DECISION]


def _state(df: pd.DataFrame) -> CurateState:
    return CurateState(
        recipe={'entity': 'footprint-cheer-2026', 'admin_id': 'US'},
        entity_recipe={},
        admin_id=AdminId('US'),
        verbose=False,
        timer=None,
        curated=df,
    )


def _frame(**overrides) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            'occupancy_type': ['Single-Family'],
            'tax_class_label_parcel': ['RESIDENTIAL'],
            'occupancy_group_tax': ['Single Family'],
            'improvement_value_market_parcel': [100000.0],
            'land_value_market_parcel': [50000.0],
            'n_dwellings': [1.0],
        }
    )
    for key, value in overrides.items():
        df[key] = value
    return df


def _vote(df: pd.DataFrame) -> pd.DataFrame:
    return resolve_by_vote(
        _state(df), target='occupancy_type', decisions=DECISIONS
    ).curated


def test_low_value_plus_keyword_beats_dwellings():
    # Low value (0) + manufactured-home keyword = 2 votes for Manufactured Home;
    # n_dwellings=3 is 1 vote for Multi-Family. Manufactured Home wins.
    out = _vote(
        _frame(
            improvement_value_market_parcel=[0.0],
            tax_class_label_parcel=['MOBILE HOME PARK'],
            n_dwellings=[3.0],
        )
    )
    assert out['occupancy_type'].iloc[0] == 'Manufactured Home'
    assert out['occupancy_type_source'].iloc[0] == 'vote'


def test_low_value_plus_nsi_group_tendency_beats_dwellings():
    # Low value + NSI-mode occupancy_group_tax == Manufactured Home = 2 votes; the
    # manufactured-home keyword is absent. Still beats the lone n_dwellings vote.
    out = _vote(
        _frame(
            improvement_value_market_parcel=[500.0],  # 500/50500 = 0.0099 < 0.025
            occupancy_group_tax=['Manufactured Home'],
            tax_class_label_parcel=['RESIDENTIAL'],
            n_dwellings=[4.0],
        )
    )
    assert out['occupancy_type'].iloc[0] == 'Manufactured Home'


def test_genuine_multifamily_resolves_to_multifamily():
    # No manufactured-home evidence: Manufactured Home scores 0, Multi-Family
    # scores 1.
    out = _vote(
        _frame(
            improvement_value_market_parcel=[300000.0],
            tax_class_label_parcel=['APARTMENTS'],
            occupancy_group_tax=['Multi Family'],
            n_dwellings=[4.0],
        )
    )
    assert out['occupancy_type'].iloc[0] == 'Multi-Family'
    # The token is the decision's own name, not the bare 'dwellings' this used
    # to share with classify_occupancy_by_source_vote's single_family_dwellings rule.
    assert out['occupancy_type_source'].iloc[0] == 'multi_family_dwellings'


def test_single_manufactured_home_indicator_does_not_reach_min_score():
    # Only the keyword fires (1 vote < min_score 2) and n_dwellings is 1, so no
    # decision is eligible: the base class is kept and no source is stamped.
    out = _vote(
        _frame(
            improvement_value_market_parcel=[100000.0],
            tax_class_label_parcel=['MOBILE HOME'],
            occupancy_group_tax=['Single Family'],
            n_dwellings=[1.0],
        )
    )
    assert out['occupancy_type'].iloc[0] == 'Single-Family'
    assert pd.isna(out.get('occupancy_type_source', pd.Series([pd.NA])).iloc[0])


def test_no_eligible_decision_keeps_base():
    out = _vote(_frame())  # nothing matches
    assert out['occupancy_type'].iloc[0] == 'Single-Family'


def test_tie_broken_by_recipe_order():
    # Two decisions tie at score 1; the earlier one in the list wins.
    decisions = [
        {
            'class': 'First',
            'min_score': 1,
            'indicators': [
                {'type': 'numeric_at_least', 'column': 'n_dwellings', 'min': 2}
            ],
        },
        {
            'class': 'Second',
            'min_score': 1,
            'indicators': [
                {'type': 'equals', 'column': 'occupancy_group_tax', 'value': 'X'}
            ],
        },
    ]
    df = pd.DataFrame(
        {
            'occupancy_type': ['Base'],
            'n_dwellings': [3.0],
            'occupancy_group_tax': ['X'],
        }
    )
    out = resolve_by_vote(
        _state(df), target='occupancy_type', decisions=decisions
    ).curated
    assert out['occupancy_type'].iloc[0] == 'First'


def test_missing_columns_contribute_no_votes():
    # When indicator columns are absent the indicator is simply skipped; here only
    # n_dwellings exists, so Multi-Family wins on its single vote.
    df = pd.DataFrame({'occupancy_type': ['Single-Family'], 'n_dwellings': [2.0]})
    out = resolve_by_vote(
        _state(df), target='occupancy_type', decisions=DECISIONS
    ).curated
    assert out['occupancy_type'].iloc[0] == 'Multi-Family'


def test_require_blocks_decision_even_when_score_is_reached():
    # All three Manufactured Home indicators fire (score 3 >= min_score 2), but
    # `require` (m2 >= 20) fails for a tiny footprint: the decision must not
    # win, and the existing 'Secondary' value is preserved untouched.
    decisions = [
        {
            **MANUFACTURED_HOME_DECISION,
            'require': [{'type': 'numeric_at_least', 'column': 'area_m2', 'min': 20}],
        }
    ]
    df = _frame(
        occupancy_type=['Secondary'],
        improvement_value_market_parcel=[0.0],
        tax_class_label_parcel=['MOBILE HOME PARK'],
        area_m2=[5.0],
    )
    out = resolve_by_vote(
        _state(df), target='occupancy_type', decisions=decisions
    ).curated
    assert out['occupancy_type'].iloc[0] == 'Secondary'
    assert pd.isna(out.get('occupancy_type_source', pd.Series([pd.NA])).iloc[0])


def test_require_allows_decision_once_size_threshold_is_met():
    decisions = [
        {
            **MANUFACTURED_HOME_DECISION,
            'require': [{'type': 'numeric_at_least', 'column': 'area_m2', 'min': 20}],
        }
    ]
    df = _frame(
        occupancy_type=['Secondary'],
        improvement_value_market_parcel=[0.0],
        tax_class_label_parcel=['MOBILE HOME PARK'],
        area_m2=[25.0],
    )
    out = resolve_by_vote(
        _state(df), target='occupancy_type', decisions=decisions
    ).curated
    assert out['occupancy_type'].iloc[0] == 'Manufactured Home'


def test_require_with_no_indicators_behaves_like_before():
    # A decision with no `require` key is unaffected (fully backward compatible).
    out = _vote(_frame(improvement_value_market_parcel=[300000.0], n_dwellings=[4.0]))
    assert out['occupancy_type'].iloc[0] == 'Multi-Family'


def test_is_null_indicator_matches_only_missing_values():
    # is_null is the absence half of not_null: inside an any_of with an
    # in_set allow-list it expresses "one of these values, or nothing
    # known" -- the vocabulary's stand-in for negation.
    decisions = [
        {
            'class': 'Allowed',
            'min_score': 1,
            'require': [
                {
                    'type': 'any_of',
                    'indicators': [
                        {'type': 'in_set', 'column': 'base', 'values': ['Res']},
                        {'type': 'is_null', 'column': 'base'},
                    ],
                }
            ],
            'indicators': [{'type': 'equals', 'column': 'x', 'value': 1}],
        }
    ]
    df = pd.DataFrame(
        {
            'occupancy_type': [None, None, 'Retail'],
            'base': ['Res', None, 'Retail'],
            'x': [1, 1, 1],
        }
    )
    out = resolve_by_vote(
        _state(df), target='occupancy_type', decisions=decisions
    ).curated
    # Residential and missing bases resolve; a positively different base
    # vetoes the decision and the incoming value stands.
    assert out['occupancy_type'].tolist() == ['Allowed', 'Allowed', 'Retail']


def test_not_null_indicator_scores_presence_only():
    # not_null votes wherever the column holds any value, and never where it
    # is missing -- the presence test the vocabulary previously faked with a
    # numeric_at_least min: 0.
    decisions = [
        {
            'class': 'Counted',
            'min_score': 1,
            'indicators': [{'type': 'not_null', 'column': 'n_stories'}],
        }
    ]
    df = pd.DataFrame({'occupancy_type': [None, None], 'n_stories': [3.0, None]})
    out = resolve_by_vote(
        _state(df), target='occupancy_type', decisions=decisions
    ).curated
    assert out['occupancy_type'].iloc[0] == 'Counted'
    assert pd.isna(out['occupancy_type'].iloc[1])


def test_uncontested_winner_has_no_margin_and_is_never_review_flagged():
    # Rows: (0) contested 2-vs-1 -> margin 1, flagged at review_margin 2;
    # (1) uncontested lone winner -> no runner-up, no margin, never flagged,
    # however large the review_margin. Before this contract an uncontested
    # score-1 win reported margin 2.0 (score minus a -1 sentinel) and read
    # as *more* corroborated than a genuine 3-vs-2 contest.
    decisions = [
        {
            'class': 'A',
            'min_score': 1,
            'indicators': [
                {'type': 'equals', 'column': 'x', 'value': 1},
                {'type': 'equals', 'column': 'y', 'value': 1},
            ],
        },
        {
            'class': 'B',
            'min_score': 1,
            'indicators': [{'type': 'equals', 'column': 'x', 'value': 1}],
        },
    ]
    df = pd.DataFrame({'occupancy_type': [None, None], 'x': [1, 0], 'y': [1, 1]})
    out = resolve_by_vote(
        _state(df),
        target='occupancy_type',
        decisions=decisions,
        review_column='review',
        review_margin=100.0,
    ).curated
    assert out['occupancy_type'].tolist() == ['A', 'A']
    assert bool(out['review'].iloc[0]) is True  # contested: margin 1 < 100
    assert bool(out['review'].iloc[1]) is False  # uncontested: no margin


def test_score_decisions_is_pure_and_returns_requested_scores():
    # The scoring core never writes to the frame it reads -- score columns
    # are returned and assigned by the resolve_by_vote wrapper.
    from openplaces.io.curator.indicators import score_decisions

    decisions = [
        {
            'class': 'A',
            'min_score': 1,
            'indicators': [{'type': 'equals', 'column': 'x', 'value': 1}],
        }
    ]
    df = pd.DataFrame({'x': [1, 0]})
    columns_before = list(df.columns)
    winner, token, best, second, scores = score_decisions(df, decisions, {'A'})
    assert list(df.columns) == columns_before
    assert scores['A'].tolist() == [1.0, 0.0]
    assert winner.tolist()[0] == 'A' and pd.isna(winner.iloc[1])
    # A lone winner has no runner-up: second_score is missing, not -1.
    assert second.isna().all()


def test_numeric_below_is_strict():
    from openplaces.io.curator.indicators import evaluate_indicator

    df = pd.DataFrame({'aspect_ratio': [2.0, 2.4999, 2.5, None]})
    matched = evaluate_indicator(
        df, {'type': 'numeric_below', 'column': 'aspect_ratio', 'max': 2.5}
    )
    assert matched.tolist() == [True, True, False, False]


def test_label_column_carries_an_earlier_votes_evidence():
    # A relay decision names what the earlier vote recorded; where that
    # record is missing it falls back to its own source.
    decisions = [
        {
            'class': 'Multi-Family',
            'source': 'relay',
            'indicators': [
                {
                    'type': 'equals',
                    'column': 'multiplicity',
                    'value': 'multi',
                    'label_column': 'multiplicity_source',
                }
            ],
        }
    ]
    df = pd.DataFrame(
        {
            'occupancy_type': [None, None, None],
            'multiplicity': ['multi', 'multi', 'single'],
            'multiplicity_source': ['count+survey', None, 'count'],
        }
    )
    out = resolve_by_vote(
        _state(df), target='occupancy_type', decisions=decisions
    ).curated
    source = out['occupancy_type_source'].astype(object)
    assert source.iloc[0] == 'count+survey'
    assert source.iloc[1] == 'relay'
    assert pd.isna(source.iloc[2])


def test_append_source_keeps_the_refined_decisions_token():
    decisions = [
        {
            'class': 'Low-Rise',
            'require': [{'type': 'equals', 'column': 'base', 'value': 'MF'}],
            'indicators': [
                {'type': 'numeric_at_most', 'column': 'n_stories', 'max': 3}
            ],
        }
    ]
    df = pd.DataFrame(
        {
            'occupancy_type': ['MF', 'MF', 'MF'],
            'base': ['MF', 'MF', 'MF'],
            'n_stories': [2, 2, None],
            'occupancy_type_source': ['overture_count', None, 'keyword'],
        }
    )
    out = resolve_by_vote(
        _state(df),
        target='occupancy_type',
        decisions=decisions,
        default_source='height_band',
        append_source=True,
    ).curated
    source = out['occupancy_type_source'].astype(object).tolist()
    # Refined rows keep what decided them; a row with no earlier token
    # gets the band alone; an unrefined row is untouched.
    assert source == ['overture_count+height_band', 'height_band', 'keyword']
    assert out['occupancy_type'].astype(object).tolist() == [
        'Low-Rise',
        'Low-Rise',
        'MF',
    ]


def test_default_source_mode_still_replaces_the_token():
    decisions = [
        {
            'class': 'Low-Rise',
            'indicators': [
                {'type': 'numeric_at_most', 'column': 'n_stories', 'max': 3}
            ],
        }
    ]
    df = pd.DataFrame(
        {
            'occupancy_type': ['MF'],
            'n_stories': [2],
            'occupancy_type_source': ['overture_count'],
        }
    )
    out = resolve_by_vote(
        _state(df), target='occupancy_type', decisions=decisions, default_source='band'
    ).curated
    assert out['occupancy_type_source'].astype(object).iloc[0] == 'band'


def test_insufficient_alone_needs_a_partner_only_where_its_context_holds():
    # Fabricated rows: 'shape' is a helper wherever 'agree' is set.
    df = pd.DataFrame(
        {
            'occupancy_type': [None] * 5,
            'shape': [True, True, True, True, False],
            'other': [False, False, True, False, True],
            'agree': [False, True, True, None, True],
        },
        index=['NO_CONTEXT', 'ALONE', 'PARTNER', 'CONTEXT_UNKNOWN', 'PARTNER_ONLY'],
    )
    decisions = [
        {
            'class': 'A',
            'min_score': 2,
            'insufficient_alone': {
                'labels': ['shape'],
                'where': {'type': 'equals', 'column': 'agree', 'value': True},
            },
            'indicators': [
                {
                    'type': 'equals',
                    'column': 'shape',
                    'value': True,
                    'weight': 2,
                    'label': 'shape',
                },
                {'type': 'equals', 'column': 'other', 'value': True, 'label': 'other'},
            ],
        },
        {'class': 'B', 'indicators': [{'type': 'not_null', 'column': 'shape'}]},
    ]
    out = resolve_by_vote(_state(df), target='occupancy_type', decisions=decisions)
    cls = out.curated['occupancy_type'].astype(object)
    assert cls['NO_CONTEXT'] == 'A'
    assert cls['ALONE'] == 'B'
    assert cls['PARTNER'] == 'A'
    assert cls['CONTEXT_UNKNOWN'] == 'A'
    # The partner alone stays short of min_score: the guard never adds
    # weight, it only withholds eligibility.
    assert cls['PARTNER_ONLY'] == 'B'
    assert out.curated['occupancy_type_source'].astype(object)['PARTNER'] == (
        'shape+other'
    )


def test_insufficient_alone_without_where_applies_everywhere():
    df = pd.DataFrame({'occupancy_type': [None], 'shape': [True]})
    decisions = [
        {
            'class': 'A',
            'insufficient_alone': {'labels': ['shape']},
            'indicators': [
                {'type': 'equals', 'column': 'shape', 'value': True, 'label': 'shape'}
            ],
        }
    ]
    out = resolve_by_vote(_state(df), target='occupancy_type', decisions=decisions)
    assert out.curated['occupancy_type'].isna().all()


def test_insufficient_alone_list_applies_every_guard_with_its_own_helpers():
    # Fabricated rows. Guard 1: 'shape' needs a partner where 'agree'.
    # Guard 2: 'shape' and 'value' need one where 'wall'. 'value' is a
    # partner for guard 1 and a helper for guard 2.
    df = pd.DataFrame(
        {
            'occupancy_type': [None] * 5,
            'shape': [True] * 5,
            'value': [False, True, True, True, False],
            'source': [False, False, False, False, True],
            'agree': [False, True, False, True, False],
            'wall': [False, False, True, True, True],
        },
        index=['NONE', 'AGREE_VALUE', 'WALL_VALUE', 'BOTH_VALUE', 'WALL_SOURCE'],
    )
    decisions = [
        {
            'class': 'A',
            'min_score': 2,
            'insufficient_alone': [
                {
                    'labels': ['shape'],
                    'where': {'type': 'equals', 'column': 'agree', 'value': True},
                },
                {
                    'labels': ['shape', 'value'],
                    'where': {'type': 'equals', 'column': 'wall', 'value': True},
                },
            ],
            'indicators': [
                {
                    'type': 'equals',
                    'column': 'shape',
                    'value': True,
                    'weight': 2,
                    'label': 'shape',
                },
                {'type': 'equals', 'column': 'value', 'value': True, 'label': 'value'},
                {
                    'type': 'equals',
                    'column': 'source',
                    'value': True,
                    'label': 'source',
                },
            ],
        },
        {'class': 'B', 'indicators': [{'type': 'not_null', 'column': 'shape'}]},
    ]
    out = resolve_by_vote(_state(df), target='occupancy_type', decisions=decisions)
    cls = out.curated['occupancy_type'].astype(object)
    assert cls['NONE'] == 'A'
    # 'value' partners shape under the first guard...
    assert cls['AGREE_VALUE'] == 'A'
    # ...but is itself a helper under the second.
    assert cls['WALL_VALUE'] == 'B'
    assert cls['BOTH_VALUE'] == 'B'
    assert cls['WALL_SOURCE'] == 'A'


def test_insufficient_alone_mapping_and_list_of_one_agree():
    df = pd.DataFrame(
        {
            'occupancy_type': [None] * 3,
            'shape': [True, True, True],
            'other': [False, True, False],
            'agree': [True, True, False],
        }
    )
    guard = {
        'labels': ['shape'],
        'where': {'type': 'equals', 'column': 'agree', 'value': True},
    }

    def run(insufficient_alone):
        decisions = [
            {
                'class': 'A',
                'insufficient_alone': insufficient_alone,
                'indicators': [
                    {
                        'type': 'equals',
                        'column': 'shape',
                        'value': True,
                        'label': 'shape',
                    },
                    {
                        'type': 'equals',
                        'column': 'other',
                        'value': True,
                        'label': 'other',
                    },
                ],
            }
        ]
        out = resolve_by_vote(
            _state(df.copy()), target='occupancy_type', decisions=decisions
        )
        cls = out.curated['occupancy_type'].astype(object)
        return cls.where(cls.notna(), 'none').tolist()

    # Row 0: shape alone in context, held back; row 1: a partner;
    # row 2: out of context.
    assert run(guard) == run([guard]) == ['none', 'A', 'A']
