"""`add_roll_changes_after_sale` writes what rolls and permits state.

Fabricated rows only: account numbers, values and dates are invented.
"""

import pandas as pd
import pytest

from openplaces.io.curator import CurateState, roll_changes


def _state(sales):
    return CurateState(
        recipe={},
        entity_recipe={},
        admin_id='US-XX-AAA',
        verbose=False,
        timer=None,
        curated=sales,
    )


def _roll():
    # Account A1: a house, then a bare lot (2016), then a new house.
    # Account A2: a house that stands throughout. A3: one roll only.
    rows = [
        ('A1', 2014, 90000.0, 1500.0, 1955.0, 0.0),
        ('A1', 2015, 92000.0, 1500.0, 1955.0, 0.0),
        ('A1', 2016, 0.0, 0.0, None, 88000.0),
        ('A1', 2017, 310000.0, 2600.0, 2016.0, 0.0),
        ('A2', 2014, 120000.0, 1800.0, 1971.0, 0.0),
        ('A2', 2015, 121000.0, 1800.0, 1971.0, 0.0),
        ('A2', 2016, 125000.0, 1800.0, 1971.0, 0.0),
        ('A3', 2015, 50000.0, 900.0, 1940.0, 0.0),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            'account',
            'tax_year',
            'improvement_value_market',
            'living_area_sqft',
            'year_built',
            'deletion_value',
        ],
    )


def _sales():
    return pd.DataFrame(
        {
            'account': ['A1', 'A2', 'A3', 'A9', None],
            'sale_year': [2015, 2015, 2015, 2015, 2015],
            'recorded_date': pd.to_datetime(
                ['2015-06-01', '2015-06-01', '2015-06-01', '2015-06-01', None]
            ),
        },
        index=pd.Index(['t1', 't2', 't3', 't4', 't5'], name='transaction_id'),
    )


COLUMNS = [
    'improvement_value_market',
    'living_area_sqft',
    'year_built',
    'deletion_value',
]


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(roll_changes, 'get_entities', lambda *a, **k: _roll())
    permits = pd.DataFrame(
        {
            'parcel': ['A1', 'A1', 'A2'],
            'permit_issue_date': pd.to_datetime(
                ['2015-09-01', '2016-02-01', '2019-01-01']
            ),
            'work': ['ELECTRICAL', 'RAZE', 'RAZE'],
        }
    )
    monkeypatch.setattr(roll_changes, 'get_dataset', lambda *a, **k: permits)


def _run(**kwargs):
    args = dict(
        recipe_id='fabricated-roll',
        join_key='account',
        columns=COLUMNS,
        window_years=3,
    )
    args.update(kwargs)
    return roll_changes.add_roll_changes_after_sale(_state(_sales()), **args).curated


def test_before_and_window_facts(patched):
    out = _run()
    a1 = out.loc['t1']
    assert a1['roll_year_before_sale'] == 2015
    assert a1['n_roll_years_after_sale'] == 2
    assert a1['improvement_value_market_before_sale'] == 92000.0
    assert a1['improvement_value_market_min_after_sale'] == 0.0
    assert a1['improvement_value_market_max_after_sale'] == 310000.0
    assert a1['living_area_sqft_min_after_sale'] == 0.0
    assert a1['year_built_max_after_sale'] == 2016.0
    assert a1['deletion_value_max_after_sale'] == 88000.0
    a2 = out.loc['t2']
    assert a2['improvement_value_market_min_after_sale'] == 125000.0
    assert a2['deletion_value_max_after_sale'] == 0.0


def test_missing_is_never_zero(patched):
    out = _run()
    # A3: the roll holds the property but no year after the sale.
    assert out.loc['t3', 'n_roll_years_after_sale'] == 0
    assert pd.isna(out.loc['t3', 'improvement_value_market_min_after_sale'])
    # A9: the roll does not hold the property; t5 states no key.
    for row in ('t4', 't5'):
        assert pd.isna(out.loc[row, 'n_roll_years_after_sale'])
        assert pd.isna(out.loc[row, 'roll_year_before_sale'])


def test_empty_cells_after_the_sale_are_counted(patched):
    out = _run(count_empty=['year_built'])
    column = 'n_roll_years_without_year_built_after_sale'
    # A1's bare year states no year built; A2 states one every year.
    assert out.loc['t1', column] == 1
    assert out.loc['t2', column] == 0
    # A3 has no roll year after the sale: nothing to count.
    assert pd.isna(out.loc['t3', column])
    # The minimum skips the empty cell; only the count shows it.
    assert out.loc['t1', 'year_built_min_after_sale'] == 2016.0


def test_before_is_one_whole_roll_row(monkeypatch):
    roll = _roll()
    # The 2015 roll of A1 leaves living area empty: the fact before the
    # sale is that empty cell, not the 2014 value.
    roll.loc[
        (roll['account'] == 'A1') & (roll['tax_year'] == 2015), 'living_area_sqft'
    ] = None
    monkeypatch.setattr(roll_changes, 'get_entities', lambda *a, **k: roll)
    out = _run()
    assert pd.isna(out.loc['t1', 'living_area_sqft_before_sale'])
    assert out.loc['t1', 'improvement_value_market_before_sale'] == 92000.0


def test_vintage_offset_dates_the_roll(patched):
    # A fiscal-year roll valued on January 1 of the year before.
    out = _run(vintage_offset_years=-1)
    # Tax year 2016 values the property on January 1, 2015: before
    # the sale.
    assert out.loc['t1', 'roll_year_before_sale'] == 2015
    assert out.loc['t1', 'improvement_value_market_before_sale'] == 0.0
    assert out.loc['t1', 'n_roll_years_after_sale'] == 1


def test_first_permit_of_the_named_kinds(patched):
    out = _run(
        permit_recipe_id='fabricated-permits',
        permit_key='parcel',
        permit_kind_column='work',
        permit_kinds=['RAZE'],
    )
    assert out.loc['t1', 'permit_date_after_sale'] == pd.Timestamp('2016-02-01')
    assert out.loc['t1', 'permit_kind_after_sale'] == 'RAZE'
    # A2's permit falls after the window.
    assert pd.isna(out.loc['t2', 'permit_date_after_sale'])


def test_every_kind_when_none_is_named(patched):
    out = _run(
        permit_recipe_id='fabricated-permits',
        permit_key='parcel',
        permit_kind_column='work',
    )
    assert out.loc['t1', 'permit_kind_after_sale'] == 'ELECTRICAL'


def test_a_later_release_of_a_roll_year_stands(monkeypatch):
    roll = _roll()
    again = roll[(roll['account'] == 'A2') & (roll['tax_year'] == 2016)].copy()
    again['improvement_value_market'] = 0.0
    roll['release'] = 'R1'
    again['release'] = 'R2'
    both = pd.concat([again, roll], ignore_index=True)
    monkeypatch.setattr(roll_changes, 'get_entities', lambda *a, **k: both)
    out = _run(release_column='release')
    assert out.loc['t2', 'improvement_value_market_min_after_sale'] == 0.0


def test_window_must_be_whole_years(patched):
    with pytest.raises(ValueError):
        _run(window_years=1.5)
