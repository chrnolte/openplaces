"""Owner names and mailing addresses leave the curated parcels by setting.

Maintainer's ruling M31 (2026-11-28): the owner's name and mailing
address are dropped unless the installation keeps personal columns; the
address of the parcel or building itself stays, and so do unregistered
columns. Every value here is fabricated.
"""

from __future__ import annotations

import pandas as pd

from openplaces.core.schema import AdminId
from openplaces.io.curator import CurateState
from openplaces.io.curator.formatters import drop_personal_columns

PERSONAL = [
    'owner_name',
    'owner_name_2',
    'owner_address',
    'owner_city',
    'owner_admin2_id_admin1',
    'owner_postal_code',
    'owner_name_source',
    'owner_name_parcel',
]
PROPERTY_ADDRESS = [
    'address',
    'address_number',
    'address_street',
    'city',
    'postal_code',
    'address_source',
]
UNREGISTERED = ['address_original', 'city_original', 'keyword_class', 'admin4_id']
OTHER = ['land_value_market', 'tax_class_code']


def _frame() -> pd.DataFrame:
    columns = [*OTHER, *PERSONAL, *PROPERTY_ADDRESS, *UNREGISTERED]
    return pd.DataFrame({c: ['fabricated'] for c in columns})


def _state(df: pd.DataFrame) -> CurateState:
    return CurateState(
        recipe={},
        entity_recipe={},
        admin_id=AdminId('US'),
        verbose=False,
        timer=None,
        curated=df,
    )


def _set_keep_personal(monkeypatch, keep: bool) -> None:
    import openplaces.config as config

    monkeypatch.setattr(config, 'get_keep_personal_columns', lambda: keep)


def test_with_the_setting_off_owner_columns_leave_and_the_rest_stays(monkeypatch):
    _set_keep_personal(monkeypatch, False)
    out = drop_personal_columns(_state(_frame())).curated
    assert list(out.columns) == [*OTHER, *PROPERTY_ADDRESS, *UNREGISTERED]


def test_with_the_setting_on_every_column_stays(monkeypatch):
    _set_keep_personal(monkeypatch, True)
    frame = _frame()
    out = drop_personal_columns(_state(frame)).curated
    assert list(out.columns) == list(frame.columns)


def test_no_recipe_setting_keeps_personal_columns():
    import inspect

    assert set(inspect.signature(drop_personal_columns).parameters) == {'state'}


def test_the_parcel_curate_drops_them_after_every_writer():
    from openplaces.recipe import get_recipe_by_id

    steps = [
        s['step'] for s in get_recipe_by_id('US_parcel-openplaces-2026')['pipeline']
    ]
    assert steps.count('drop_personal_columns') == 1
    assert steps[steps.index('drop_personal_columns') :] == [
        'drop_personal_columns',
        'drop_unregistered_columns',
        'order_columns',
    ]
