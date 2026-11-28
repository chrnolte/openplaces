"""Florida DEP's acquisitions say which program and agency paid.

The ingest carries FUNDING_SOURCE_NAME and FUNDING_AGENCY_NAME as
written, a semicolon list included, and counts the acquisitions in each
deal's project without carrying the project's name.

All values below are fabricated.
"""

import pandas as pd

from openplaces.core.attribute_registry import load_registry
from openplaces.io.transform import apply_transformations
from openplaces.recipe import get_recipe_by_id

INGEST = 'US-FL_transaction-fldep-2026'
NEW_COLUMNS = ['funding_program', 'funding_agency', 'n_transactions_per_project']


def _renamed(frame, recipe):
    # The ingester renames mapped source columns before any
    # transformation runs (table_preprocess).
    return frame.rename(columns={v: k for k, v in recipe['columns'].items()})


def test_program_and_agency_are_mapped_as_written_and_kept_as_codes():
    recipe = get_recipe_by_id(INGEST)
    assert recipe['columns']['funding_program'] == 'FUNDING_SOURCE_NAME'
    assert recipe['columns']['funding_agency'] == 'FUNDING_AGENCY_NAME'
    assert {'funding_program', 'funding_agency'} <= set(
        recipe['columns_to_categorical']
    )
    # No transformation rewrites them: a list stays as the source wrote it.
    outputs = {t['output'] for t in recipe['transformations']}
    assert not outputs & {'funding_program', 'funding_agency'}


def test_project_count_counts_land_ids_not_polygons():
    recipe = get_recipe_by_id(INGEST)
    steps = [
        t
        for t in recipe['transformations']
        if t['output'] in ('conveyance_type', 'n_transactions_per_project')
    ]
    raw = pd.DataFrame(
        {
            # Land id 1 is drawn as three polygons.
            'FL_SOLARIS_LAND_ID': [1, 1, 1, 2, 3, 4, 5],
            'PROJECT_NAME': [
                'Sample Basin',
                'Sample Basin',
                'Sample Basin',
                'Sample Basin',
                'Other Tract',
                'Sample Basin;Other Tract',
                None,
            ],
            'FUNDING_SOURCE_NAME': [
                'Some Trust Fund (STF);Another Fund',
                'Some Trust Fund (STF);Another Fund',
                'Some Trust Fund (STF);Another Fund',
                'Donation Value',
                'Another Fund',
                'Some Trust Fund (STF)',
                'Another Fund',
            ],
            'FUNDING_AGENCY_NAME': [
                'Sample Agency;Non-State Agency-Federal',
                'Sample Agency;Non-State Agency-Federal',
                'Sample Agency;Non-State Agency-Federal',
                'Donor',
                'Sample Agency',
                'Sample Agency',
                'Sample Agency',
            ],
        }
    )
    frame = _renamed(raw, recipe)
    out = apply_transformations(frame, {'transformations': steps}, silent=True)

    counts = out['n_transactions_per_project']
    # Two land ids share 'Sample Basin' (four polygon rows); a list cell
    # is its own project, as written.
    assert counts.iloc[:4].tolist() == [2, 2, 2, 2]
    assert counts.iloc[4:6].tolist() == [1, 1]
    assert pd.isna(counts.iloc[6])
    assert out['funding_program'].iloc[0] == 'Some Trust Fund (STF);Another Fund'
    assert out['conveyance_type'].iloc[:4].tolist() == [
        'acquisition',
        'acquisition',
        'acquisition',
        'donation',
    ]
    assert 'PROJECT_NAME' not in recipe['columns'].values()


def test_land_bought_outside_any_project_gets_no_project_count():
    recipe = get_recipe_by_id(INGEST)
    steps = [
        t
        for t in recipe['transformations']
        if t['output'] == 'n_transactions_per_project'
    ]
    raw = pd.DataFrame(
        {
            'FL_SOLARIS_LAND_ID': [1, 2, 3, 4, 5],
            'PROJECT_NAME': [
                'Non-Project Acquisition',
                'Non-Project Acquisition',
                'Non-Project Acquisition;Sample Basin',
                'Sample Basin',
                'Sample Basin',
            ],
        }
    )
    out = apply_transformations(
        _renamed(raw, recipe), {'transformations': steps}, silent=True
    )
    counts = out['n_transactions_per_project']
    assert counts.iloc[:2].isna().all()
    # The list cell stays its own group; no list is split.
    assert counts.iloc[2:].tolist() == [1, 2, 2]


def test_new_columns_are_registered_on_transactions():
    registry = load_registry()
    for name in NEW_COLUMNS:
        row = registry.loc[name]
        assert row['entity_type'] == 'transaction'
        assert row['stage'] == 'ingest'
