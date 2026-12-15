"""Tests for building attribute imputation (fabricated data only)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from openplaces.io import building_imputation as bi


def test_nsi_token_matches_route_parts_only():
    tokens = pd.Series(['nsi', 'nsi/fema/parcel', 'parcel', 'nsight', None, 'a+nsi'])
    flags = bi.is_nsi_token(tokens.fillna(''))
    assert flags.tolist() == [True, True, False, False, False, True]


def test_year_labels_drop_nsi_and_out_of_range():
    frame = pd.DataFrame(
        {
            'year_built': [1950, 1975, 1000, 2001],
            'year_built_source': ['parcel', 'nsi', 'parcel', 'ncdps'],
        }
    )
    labels = bi.year_labels(frame)
    assert labels.tolist()[0] == 1950
    assert np.isnan(labels.tolist()[1])
    assert np.isnan(labels.tolist()[2])
    assert labels.tolist()[3] == 2001


def test_value_labels_keep_zero_and_drop_withheld_and_nsi():
    frame = pd.DataFrame(
        {
            'structure_value': [0.0, 100.0, 200.0, 300.0],
            'structure_value_source': ['parcel', 'nsi', 'withheld', 'parcel.x'],
        }
    )
    labels = bi.value_labels(frame)
    assert labels.iloc[0] == 0.0
    assert labels.iloc[1:3].isna().all()
    assert labels.iloc[3] == 300.0


def _homes():
    # Fabricated manufactured homes, 100 m2 each, one per setting.
    return pd.DataFrame(
        {
            'occupancy_type': ['Manufactured Home'] * 6 + ['Single-Family'],
            # The house is above SMALL_ZERO_MAX_M2.
            'area_m2': [100.0] * 6 + [150.0],
            'structure_value': [
                40000.0,  # alone on its parcel, $400/m2: listed
                0.0,  # alone, zero: personal property
                3000.0,  # alone, $30/m2: site improvements only
                12000.0,  # alone, $120/m2: between the thresholds
                40000.0,  # a park's share of the park's improvements
                np.nan,  # no value
                0.0,  # a house with zero value stays a label
            ],
            'structure_value_source': ['parcel'] * 5 + [None, 'parcel'],
            'n_manufactured_homes_per_parcel': [1, 1, 1, 1, 40, 1, 0],
            'manufactured_home_community': [False] * 4 + [True, False, False],
        }
    )


def test_the_park_is_the_curate_flag_not_a_count_of_homes():
    # Fabricated: a home of $400/m2 is listed alone on its lot, and
    # unlisted where the curate calls the lot a park, however few
    # homes it holds; 40 homes on a lot the curate calls a family lot
    # are no park (unclear: not alone, so not listed either).
    frame = _homes().iloc[[0, 0, 4]].reset_index(drop=True)
    frame['n_manufactured_homes_per_parcel'] = [1, 3, 40]
    frame['manufactured_home_community'] = [False, True, False]
    listing = bi.manufactured_home_listing(frame)
    assert listing.tolist() == ['listed', 'unlisted', 'unclear']


def test_a_home_without_a_park_flag_fails_loudly():
    frame = _homes().drop(columns='manufactured_home_community')
    with pytest.raises(bi.MissingParkFlagError, match='manufactured_home_community'):
        bi.manufactured_home_listing(frame)
    # A unit whose curated file lacked the flag: its homes came in
    # empty, and the error names the unit.
    frame = _homes()
    frame['admin3_id'] = ['US-XX-AAA'] * 4 + ['US-XX-BBB'] * 3
    frame['manufactured_home_community'] = [False] * 4 + [None] * 3
    with pytest.raises(bi.MissingParkFlagError, match='US-XX-BBB: 2'):
        bi.value_labels(frame)
    # Without manufactured homes the flag is not needed.
    houses = _homes().iloc[[6]].drop(columns='manufactured_home_community')
    assert bi.manufactured_home_listing(houses).isna().all()


def test_the_park_factor_scales_the_homes_the_curate_calls_park_homes():
    # Fabricated county: 25 park homes on the roll at $20,000 against a
    # model value of $40,000 (factor 0.5); a filled home on a flagged
    # lot of 2 homes is scaled, one among 40 homes on an unflagged lot
    # is not.
    n = 25
    frame = pd.DataFrame(
        {
            'admin3_id': ['US-XX-AAA'] * (n + 2),
            'occupancy_type': ['Manufactured Home'] * (n + 2),
            'structure_value': [20000.0] * n + [np.nan, np.nan],
            'structure_value_source': ['parcel'] * n + [None, None],
            'area_m2': [100.0] * (n + 2),
            'n_manufactured_homes_per_parcel': [40] * n + [2, 40],
            'manufactured_home_community': [True] * n + [True, False],
        }
    )
    imputer = object.__new__(bi.Imputer)
    imputer.frame = frame
    imputer.value_scale = pd.Series(1.0, index=frame.index)
    current = pd.Series(40000.0, index=frame.index)
    missing = pd.Series(True, index=frame.index)
    out = imputer._apply_park_factor(current, missing, lambda message: None)
    assert imputer.park_factor == pytest.approx(0.5)
    # Recorded: the homes it was applied to and those it was fit on.
    assert imputer.park_homes == n + 1
    assert (imputer.park_fit_homes, imputer.park_fit_counties) == (n, 1)
    assert out.iloc[n] == pytest.approx(20000.0)
    assert out.iloc[n + 1] == pytest.approx(40000.0)


def test_manufactured_home_listing_follows_the_roll():
    listing = bi.manufactured_home_listing(_homes())
    assert listing.tolist()[:6] == [
        'listed',
        'unlisted',
        'unlisted',
        'unclear',
        'unlisted',
        'unlisted',
    ]
    assert pd.isna(listing.iloc[6])


def test_a_value_via_the_parcel_reads_alike_in_both_label_forms():
    # The same fabricated listed home (alone on its lot, $400/m2), its
    # value read from the parcel (`parcel`), or estimated on the lot
    # and carried over, in the earlier and the current label form.
    labels = [
        'parcel',
        'parcel.class_city+imputed',
        'imputed from area rate (peers by city, via parcel)',
        'imputed from zip',
    ]
    frame = _homes().iloc[[0] * 4].reset_index(drop=True)
    frame['structure_value_source'] = labels
    listing = bi.manufactured_home_listing(frame)
    assert listing.tolist() == ['listed', 'listed', 'listed', 'unlisted']


def test_the_park_factor_reads_a_via_parcel_label_in_both_forms():
    # As the park factor test above, with the roll values labeled in
    # both forms (PARK_FACTOR_MIN_HOMES observed homes).
    n = 3 * bi.PARK_FACTOR_MIN_HOMES
    sources = (
        ['parcel'] * (n // 3)
        + ['parcel.city+imputed'] * (n // 3)
        + ['imputed from area rate (peers by city, via parcel)'] * (n // 3)
    )
    frame = pd.DataFrame(
        {
            'admin3_id': ['US-XX-AAA'] * (n + 1),
            'occupancy_type': ['Manufactured Home'] * (n + 1),
            'structure_value': [20000.0] * n + [np.nan],
            'structure_value_source': sources + [None],
            'area_m2': [100.0] * (n + 1),
            'n_manufactured_homes_per_parcel': [40] * (n + 1),
            'manufactured_home_community': [True] * (n + 1),
        }
    )
    imputer = object.__new__(bi.Imputer)
    imputer.frame = frame
    imputer.value_scale = pd.Series(1.0, index=frame.index)
    current = pd.Series(40000.0, index=frame.index)
    missing = pd.Series(True, index=frame.index)
    # drop_imputed_cells keeps the filled values out of the fit, in
    # either form: only the observed `parcel` homes are fit on.
    imputer._apply_park_factor(current, missing, lambda message: None)
    assert imputer.park_fit_homes == n // 3


def test_a_value_copied_from_the_assessed_one_is_a_label():
    # Fabricated. A market value the curate copied from the record's
    # own assessed value is the roll's figure: a label. A peer-group
    # estimate is none, alone or beside the copied figure.
    assessed = 'imputed from assessed value (srca, basis inferred, via parcel)'
    area_rate = 'imputed from area rate (peers by city, via parcel)'
    labels = pd.Series(
        ['parcel.srca', assessed, area_rate, f'{assessed}+{area_rate}', 'srca+imputed']
    )
    assert bi.is_estimate(labels).tolist() == [False, False, True, True, True]
    frame = pd.DataFrame({'structure_value_source': labels})
    values = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    kept = bi.drop_imputed_cells(frame, 'structure_value', values)
    assert kept.tolist()[:2] == [1.0, 2.0] and kept.iloc[2:].isna().all()


def test_a_low_value_with_a_building_record_is_kept():
    # Fabricated: $30/m2 on a parcel that records the home's year built
    # is a listed home valued cheaply; a zero stays unlisted either way.
    frame = _homes()
    frame['year_built_source'] = ['parcel'] * 7
    listing = bi.manufactured_home_listing(frame)
    assert listing.iloc[2] == 'unclear'
    assert listing.iloc[1] == 'unlisted'


def test_only_listed_homes_train_and_unclear_ones_are_kept():
    frame = _homes()
    train = bi.value_labels(frame)
    keep = bi.value_labels(frame, train=False)
    assert train.iloc[0] == 40000.0 and train.iloc[1:6].isna().all()
    assert keep.iloc[3] == 12000.0 and keep.iloc[[1, 2, 4, 5]].isna().all()
    # Zero stays a valid label for buildings that are not manufactured.
    assert train.iloc[6] == 0.0


def test_a_dwelling_whose_lot_value_sits_elsewhere_stays_unfilled():
    # Fabricated lots: 'a' holds its roll value on one building and has
    # two more dwellings without one, a manufactured home and a shed;
    # 'b' has a value only from NSI; 'c' has no value at all.
    frame = pd.DataFrame(
        {
            'parcel_id': ['a', 'a', 'a', 'a', 'a', 'b', 'b', 'c', None],
            'occupancy_type': [
                'Multi-Family',
                'Multi-Family',
                'Single-Family',
                'Manufactured Home',
                'Secondary',
                'Single-Family',
                'Single-Family',
                'Single-Family',
                'Single-Family',
            ],
            'structure_value': [
                900000.0,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                150000.0,
                np.nan,
                np.nan,
                np.nan,
            ],
            'structure_value_source': [
                'parcel.x',
                None,
                None,
                None,
                None,
                'nsi',
                None,
                None,
                None,
            ],
        }
    )
    flagged = bi.lot_value_elsewhere(frame)
    assert flagged.tolist() == [
        False,  # holds the lot's value
        True,
        True,
        False,  # an unlisted home is filled
        False,  # a secondary is never filled anyway
        False,
        False,  # an NSI value is not the roll's
        False,  # no building on the lot holds a value
        False,  # no lot
    ]


def test_without_a_lot_key_nothing_is_held():
    frame = pd.DataFrame(
        {
            'occupancy_type': ['Single-Family'],
            'structure_value': [np.nan],
            'structure_value_source': [None],
        }
    )
    assert not bi.lot_value_elsewhere(frame).any()


def test_a_small_dwelling_at_zero_is_filled_not_a_label():
    # Fabricated: a 90 m2 house at 0 reads as a home off the roll; a
    # 150 m2 house and a 90 m2 barn at 0 stay labels.
    frame = pd.DataFrame(
        {
            'occupancy_type': ['Single-Family', 'Single-Family', 'Agricultural'],
            'area_m2': [90.0, 150.0, 90.0],
            'structure_value': [0.0, 0.0, 0.0],
            'structure_value_source': ['parcel'] * 3,
        }
    )
    for train in (True, False):
        labels = bi.value_labels(frame, train=train)
        assert pd.isna(labels.iloc[0])
        assert labels.iloc[1:].tolist() == [0.0, 0.0]


def test_a_zero_trains_only_where_its_reason_is_the_roll_statement():
    # Fabricated 150 m2 houses at 0, one per reason, and one valued.
    reasons = [
        'no_value',
        'personal_property',
        'exempt',
        'included_elsewhere',
        'secondary',
        'not_on_roll',
        None,
    ]
    frame = pd.DataFrame(
        {
            'occupancy_type': ['Single-Family'] * 7,
            'area_m2': [150.0] * 7,
            'structure_value': [0.0] * 6 + [200000.0],
            'structure_value_source': ['parcel'] * 7,
            'structure_value_zero_reason': reasons,
        }
    )
    train = bi.value_labels(frame)
    keep = bi.value_labels(frame, train=False)
    assert train.iloc[0] == 0.0 and train.iloc[6] == 200000.0
    assert train.iloc[1:6].isna().all()
    # Refilled reasons are missing; secondary and not_on_roll keep 0.
    assert keep.iloc[1:4].isna().all()
    assert keep.iloc[4:6].tolist() == [0.0, 0.0]


def test_a_small_zero_the_roll_no_longer_carries_keeps_its_zero():
    frame = pd.DataFrame(
        {
            'occupancy_type': ['Single-Family'] * 2,
            'area_m2': [90.0] * 2,
            'structure_value': [0.0] * 2,
            'structure_value_source': ['parcel'] * 2,
            'structure_value_zero_reason': ['not_on_roll', 'no_value'],
        }
    )
    keep = bi.value_labels(frame, train=False)
    assert keep.iloc[0] == 0.0 and pd.isna(keep.iloc[1])


def test_manufactured_value_model_reads_the_home_not_the_parcel():
    inputs = bi.input_columns(bi.MANUFACTURED_VALUE)
    assert 'log_area_m2' in inputs and 'chain_year_built' in inputs
    for parcel_level in (
        'n_footprints_per_parcel',
        'n_manufactured_homes_per_parcel',
        'log_land_value_market_parcel',
        'log_structure_value_building_nsi',
        'region_type',
    ):
        assert parcel_level not in inputs


def test_every_listed_input_is_a_feature_build_features_makes():
    # A renamed evidence column once left NUMERIC_INPUTS naming a
    # feature build_features no longer made; the pooled models then
    # failed with a KeyError 20 minutes into a regional export.
    numeric = [
        'area_m2',
        'x',
        'y',
        'land_value_2010',
        'distance_to_core_km',
        'structure_value_building_nsi',
        'structure_value_building_nsi_per_area',
        'gross_floor_area_sqft_building_nsi',
        'land_value_market_parcel',
        'living_area_sqft_parcel',
        'year_built_block_median_building_nsi',
        'n_stories_building_nsi',
        'n_dwellings_nsi',
        'n_buildings_nsi',
        'n_stories_parcel',
        'n_footprints_per_parcel',
        'n_parcels_per_footprint',
        'overlap_fraction_parcel',
        'n_manufactured_homes_per_parcel',
        'n_stories_building_cheer',
        'n_stories_brails',
        'has_homestead_exemption_parcel',
    ]
    frame = pd.DataFrame({c: [1.0, 2.0] for c in numeric + bi.CENSUS_COLUMNS})
    for column in bi.CATEGORICAL_INPUTS:
        frame[column] = ['a', 'b']
    frame['geometry_source'] = ['obm.x', 'parcel']
    features = bi.build_features(frame)
    listed = set(bi.NUMERIC_INPUTS) | set(bi.CATEGORICAL_INPUTS)
    assert listed - set(features.columns) == set()
    assert set(bi.PARCEL_VALUE_INPUTS) <= set(bi.NUMERIC_INPUTS)
    for spec in [*bi.TARGETS, bi.MANUFACTURED_VALUE]:
        made = set(features.columns) | set(bi.COUNTY_FEATURES)
        inputs = {c for c in bi.input_columns(spec) if not c.startswith('chain_')}
        assert inputs - made == set()


def test_a_categorical_input_keeps_its_most_frequent_levels():
    # Fabricated: 300 levels, level k on k + 1 rows; the models accept
    # 255, so the 45 rarest are left out, whatever the row order.
    values = pd.Series([f'code{k:03d}' for k in range(300) for _ in range(k + 1)])
    kept = bi.frequent_categories(values)
    assert len(kept) == bi.MAX_INPUT_CATEGORIES
    assert kept == [f'code{k:03d}' for k in range(45, 300)]
    assert bi.frequent_categories(values.sample(frac=1, random_state=0)) == kept
    few = pd.Series(['b', 'a', None, 'b'])
    assert bi.frequent_categories(few) == ['a', 'b']
    x = bi._category_frame(pd.DataFrame({'c': ['code000', 'code299']}), {'c': kept})
    assert x['c'].isna().tolist() == [True, False]


def test_park_factor_is_the_median_over_counties_with_enough_homes():
    # Fabricated: county A values park homes at half the prediction,
    # county B at 0.7; county C has too few homes to count.
    county = pd.Series(['A'] * 30 + ['B'] * 25 + ['C'] * 5)
    predicted = pd.Series([100.0] * 60)
    observed = pd.Series([50.0] * 30 + [70.0] * 25 + [500.0] * 5)
    factor = bi.park_value_factor(observed, predicted, county, min_homes=20)
    assert factor == pytest.approx(0.6)
    assert bi.park_value_factor(observed[:5], predicted[:5], county[:5]) == 1.0


def _factor_before_the_record(observed, predicted, county, min_homes):
    # park_value_factor as it was before the per-county record.
    ratio = observed / predicted.where(predicted > 0)
    frame = pd.DataFrame({'ratio': ratio, 'county': county}).dropna()
    counts = frame.groupby('county').size()
    keep = counts.index[counts >= min_homes]
    if len(keep) == 0:
        return 1.0
    medians = frame[frame['county'].isin(keep)].groupby('county')['ratio'].median()
    return float(medians.median())


def _fabricated_park_homes(seed=0):
    # Fabricated: counties A and B have enough park homes on the roll,
    # C too few; some predictions are drawn zeros, some values missing.
    rng = np.random.default_rng(seed)
    county = pd.Series(['US-XX-AAA'] * 40 + ['US-XX-BBB'] * 25 + ['US-XX-CCC'] * 7)
    predicted = pd.Series(rng.uniform(20_000, 60_000, len(county)))
    predicted[[3, 50]] = 0.0
    observed = pd.Series(rng.uniform(5_000, 50_000, len(county)))
    observed[[10]] = np.nan
    return observed, predicted, county


@pytest.mark.parametrize('seed', [0, 1, 2])
@pytest.mark.parametrize('min_homes', [5, 20, 100])
def test_the_park_factor_record_leaves_the_factor_bit_identical(seed, min_homes):
    observed, predicted, county = _fabricated_park_homes(seed)
    before = _factor_before_the_record(observed, predicted, county, min_homes)
    factor, _, _ = bi.measure_park_factor(observed, predicted, county, min_homes)
    assert factor == before
    assert bi.park_value_factor(observed, predicted, county, min_homes) == before
    if min_homes == 100:
        assert factor == 1.0


@pytest.mark.parametrize(
    ('min_homes', 'expected'),
    [
        # A drawn zero and a missing roll value leave their county:
        # AAA keeps 38 homes, BBB 24, CCC 7.
        (5, (38 + 24 + 7, 3)),
        (20, (38 + 24, 2)),
        (100, (0, 0)),
    ],
)
def test_the_park_factor_counts_the_homes_and_counties_it_rests_on(min_homes, expected):
    observed, predicted, county = _fabricated_park_homes()
    _, homes, counties = bi.measure_park_factor(observed, predicted, county, min_homes)
    assert (homes, counties) == expected


def test_appraisal_year_falls_back_to_previous_revaluation():
    reval = pd.DataFrame(
        {
            'county_fips': ['99001', '99003'],
            'last_reval_year': [2026, 2023],
            'previous_reval_year': [2018, 2015],
        }
    )
    years = bi.appraisal_years(reval, roll_year=2025)
    assert years.to_dict() == {'99001': 2018, '99003': 2023}


def test_value_scales_use_index_ratio_and_fall_back_to_median():
    hpi = pd.DataFrame(
        {
            'fips': ['99001', '99001', '99003', '99003', '99005'],
            'year': [2020, 2025, 2020, 2025, 2020],
            'hpi': [100.0, 150.0, 100.0, 130.0, 100.0],
        }
    )
    appraisal = pd.Series({'99001': 2020, '99003': 2020, '99005': 2020})
    scales = bi.value_scales(hpi, appraisal, common_year=2025)
    assert scales.at['99001', 'scale'] == pytest.approx(1.5)
    assert scales.at['99003', 'scale'] == pytest.approx(1.3)
    assert bool(scales.at['99005', 'fallback'])
    assert scales.at['99005', 'scale'] == pytest.approx(1.4)


def _toy_frame():
    rng = np.random.default_rng(0)
    rows = []
    for i, county in enumerate(['C1', 'C2', 'C3']):
        for _ in range(20):
            rows.append(
                {
                    'admin3_id': county,
                    'region_id': f'r{i}',
                    'x': 1000.0 * 100 * i + rng.normal(),
                    'y': 0.0,
                    'structure_value_building_nsi_per_area': 100.0 + i,
                    'year_built_block_median_building_nsi': 1980 + i,
                    'occupancy_type': 'Single-Family',
                    'area_m2': 150.0,
                    'land_value_2010': 1000.0,
                    'region_type': 'metro',
                    'distance_to_core_km': 5.0,
                }
            )
    return pd.DataFrame(rows)


def test_own_county_weight_is_one_and_far_regions_decay():
    frame = _toy_frame()
    table = bi.county_table(frame, pd.Series({'C1': 10.0, 'C2': 10.0, 'C3': 10.0}))
    orders = bi.region_orders(
        {'r0': {'r1'}, 'r1': {'r0', 'r2'}, 'r2': {'r1'}}, max_order=6
    )
    donors = bi.DonorWeights(frame, table, orders)
    config = bi.DonorConfig(mode='region', decay=0.5)
    w = donors.weights('C1', frame, config)
    by_county = pd.Series(w).groupby(frame['admin3_id']).first()
    assert by_county['C1'] == 1.0
    assert by_county['C2'] == pytest.approx(0.5)
    assert by_county['C3'] == pytest.approx(0.25)


def test_radius_drops_distant_donor_counties():
    frame = _toy_frame()
    table = bi.county_table(frame, pd.Series({'C1': 10.0, 'C2': 10.0, 'C3': 10.0}))
    donors = bi.DonorWeights(frame, table, bi.region_orders({}, 6))
    config = bi.DonorConfig(mode='equal', radius_km=150)
    w = pd.Series(donors.weights('C1', frame, config)).groupby(frame['admin3_id'])
    assert w.first()['C3'] == 0.0
    assert w.first()['C2'] == 1.0


def test_donor_weights_depend_on_distance_only():
    # Design limit L30: no county is paired with another by how alike
    # their buildings are, so changing a donor's buildings leaves its
    # weight unchanged, and a recipe asking for similarity fails.
    frame = _toy_frame()
    area = pd.Series({'C1': 10.0, 'C2': 10.0, 'C3': 10.0})
    config = bi.DonorConfig(mode='km', bandwidth_km=100.0)
    before = bi.DonorWeights(frame, bi.county_table(frame, area), {})
    changed = frame.copy()
    changed.loc[changed['admin3_id'] == 'C2', 'area_m2'] *= 10
    after = bi.DonorWeights(changed, bi.county_table(changed, area), {})
    np.testing.assert_array_equal(
        before.weights('C1', frame, config), after.weights('C1', frame, config)
    )
    with pytest.raises(ValueError, match='similarity_bandwidth'):
        bi.delivery_config({'donors': {'mode': 'km', 'similarity_bandwidth': 1.0}})


def test_value_model_takes_no_core_type():
    # Design limit L24: no core size or type in the structure value model.
    spec = next(s for s in bi.TARGETS if s.column == 'structure_value')
    assert 'region_type' not in bi.input_columns(spec)


def test_zero_size_or_value_reads_as_missing():
    out = bi._log(pd.Series([0.0, -1.0, 9.0]))
    assert out.iloc[:2].isna().all()
    assert out.iloc[2] == pytest.approx(np.log(10.0))


def test_per_county_models_take_no_county_features_or_coordinates():
    spec = next(s for s in bi.TARGETS if s.column == 'year_built')
    columns = bi.input_columns(spec)
    assert not set(bi.COUNTY_FEATURES) & set(columns)
    assert not bi.LOCATION & set(columns)


def test_label_evidence_is_never_an_input_of_its_own_column():
    for spec in bi.TARGETS:
        evidence = bi.LABEL_EVIDENCE.get(spec.column, set())
        assert not evidence & set(bi.input_columns(spec)), spec.column


def test_cost_measures_and_market_value_never_read_each_other():
    # NSI's cost measures ship beside the market value, never mixed with
    # it (maintainer, 2026-10-28): no measure is an input, chain input
    # or label source of structure_value, nor the roll's values of a
    # measure (design limit L13: no prediction feeds another value
    # model).
    measures = {s.column for s in bi.MEASURE_TARGETS}
    value = next(s for s in bi.TARGETS if s.column == 'structure_value')
    assert not measures & set(bi.CHAIN_INPUTS['structure_value'])
    assert not {f'chain_{m}' for m in measures} & set(bi.input_columns(value))
    for spec in bi.MEASURE_TARGETS:
        columns = set(bi.input_columns(spec))
        assert 'chain_structure_value' not in columns
        assert not (measures - {spec.column}) & set(bi.CHAIN_INPUTS[spec.column])
        assert not set(bi.PARCEL_VALUE_INPUTS) & columns
        assert 'log_structure_value_building_nsi' not in columns
        assert 'region_type' not in columns


def test_cost_measure_labels_are_positive_and_not_withheld():
    frame = pd.DataFrame(
        {
            'replacement_cost': [0.0, 250000.0, 300000.0, np.nan],
            'replacement_cost_source': ['nsi', 'nsi', 'withheld', None],
        }
    )
    spec = next(s for s in bi.MEASURE_TARGETS if s.column == 'replacement_cost')
    labels = bi.labels_for(spec, frame)
    assert labels.iloc[1] == 250000.0
    assert labels.drop(index=1).isna().all()


def test_depreciation_odds_keep_only_ratios_below_one():
    # Fabricated costs: a ratio of 0.75 has odds 3; equal or missing
    # costs are no label.
    depreciated = pd.Series([150000.0, 200000.0, np.nan, 0.0])
    replacement = pd.Series([200000.0, 200000.0, 200000.0, 200000.0])
    odds = bi.depreciation_odds(depreciated, replacement)
    assert odds.iloc[0] == pytest.approx(3.0)
    assert odds.iloc[1:].isna().all()


def test_replacement_cost_is_filled_before_the_depreciated_cost():
    columns = [s.column for s in bi.MEASURE_TARGETS]
    assert columns.index('replacement_cost') < columns.index(bi.DEPRECIATED_COST)


def test_a_county_trains_a_cost_measure_on_its_own_values():
    # The own-only configuration Imputer._fill_measure uses: a radius
    # of 0 km leaves every other county a weight of 0.
    frame = _toy_frame()
    area = pd.Series({'C1': 10.0, 'C2': 10.0, 'C3': 10.0})
    donors = bi.DonorWeights(frame, bi.county_table(frame, area), {})
    config = bi.DonorConfig(mode='km', bandwidth_km=250.0, radius_km=0.0)
    w = pd.Series(donors.weights('C1', frame, config)).groupby(frame['admin3_id'])
    assert w.max().to_dict() == {'C1': 1.0, 'C2': 0.0, 'C3': 0.0}


def test_extensions_are_optional_and_load_by_name():
    assert bi.load_extensions(None) == bi.ImputationExtensions()
    loaded = bi.load_extensions(
        'openplaces.io.building_imputation:ImputationExtensions'
    )
    assert loaded is bi.ImputationExtensions


def _block(index):
    block = pd.DataFrame(index=index)
    for spec in bi.TARGETS:
        numeric = spec.column not in {
            'construction_type',
            'foundation_type',
            'roof_shape',
        }
        block[spec.column] = 9.0 if numeric else 'Wood'
        block[f'{spec.column}_source'] = 'm+imputed'
    return block


SCALES = {'99001': {'scale': 2.0, 'appraisal_year': 2020.0}}


def test_public_overlay_takes_the_block_everywhere():
    pooled = pd.DataFrame(
        {
            'year_built': [1990.0, np.nan],
            'year_built_source': ['parcel', None],
            'county_fips': ['99001', '99001'],
        },
        index=pd.Index(['a', 'b'], name='footprint_id'),
    )
    out = bi.overlay_delivery(
        pooled, _block(pooled.index), keep_observed=False, scales=SCALES
    )
    assert out['year_built'].tolist() == [9.0, 9.0]
    assert out['structure_value_adjusted'].tolist() == [18.0, 18.0]


def test_team_overlay_keeps_its_own_observed_values():
    pooled = pd.DataFrame(
        {
            'year_built': [1990.0, 1980.0, np.nan],
            'year_built_source': ['parcel', 'nsi', None],
            'county_fips': ['99001'] * 3,
        },
        index=pd.Index(['a', 'b', 'c'], name='footprint_id'),
    )
    out = bi.overlay_delivery(
        pooled, _block(pooled.index), keep_observed=True, scales=SCALES
    )
    assert out['year_built'].tolist() == [1990.0, 9.0, 9.0]
    assert out['year_built_source'].tolist() == ['parcel', 'm+imputed', 'm+imputed']


def test_team_overlay_restores_only_what_the_public_twin_withheld():
    # Row a: withheld in the public twin, so the team's own value comes
    # back. Row b: the public imputation refilled an observed value on
    # purpose, so the block wins. Row c: the team has a row the public
    # twin lacks, so its own value stays.
    pooled = pd.DataFrame(
        {
            'structure_value': [50_000.0, 3_000.0, 70_000.0],
            'structure_value_source': ['parcel', 'parcel', 'parcel'],
            'county_fips': ['99001'] * 3,
        },
        index=pd.Index(['a', 'b', 'c'], name='footprint_id'),
    )
    block = _block(pd.Index(['a', 'b'], name='footprint_id'))
    block['structure_value_withheld'] = [True, False]
    out = bi.overlay_delivery(pooled, block, keep_observed=True, scales=SCALES)
    assert out['structure_value'].tolist() == [50_000.0, 9.0, 70_000.0]
    # The adjusted value follows the value shipped beside it, on rows
    # the public twin lacks too.
    assert out['structure_value_adjusted'].tolist() == [100_000.0, 18.0, 140_000.0]
    assert out['appraisal_year'].tolist() == [2020.0] * 3
    assert bi.imputed_cells(out, 'm')['structure_value'] == 1


def test_the_model_label_names_version_and_open_and_is_counted():
    label = bi._model_label('building-imputation-v0.9')
    assert label == 'imputed from model (building-imputation-v0.9, open values only)'
    clipped = bi._model_label('building-imputation-v0.9', clipped=True)
    assert clipped.endswith('open values only, clipped to bound)')
    frame = pd.DataFrame(
        {
            'structure_value_source': [
                label,
                clipped,
                'building-imputation-v0.9+open+imputed',
                'building-imputation-v0.8+open+imputed',
                'imputed from model (building-imputation-v0.8, open values only)',
                'parcel',
                None,
            ]
        }
    )
    assert bi.imputed_cells(frame, 'building-imputation-v0.9') == {'structure_value': 3}


def test_an_excluded_location_input_takes_its_county_summary_with_it():
    for feature, (_, _, county) in bi.LOCATION_INPUTS.items():
        assert county in bi.COUNTY_FEATURES
        assert {feature, county} <= set(bi.UNUSED_LOCATION_INPUTS)


def test_value_model_fits_with_a_single_zero_label():
    rng = np.random.default_rng(0)
    x = pd.DataFrame({'a': rng.normal(size=400)})
    y = pd.Series(np.exp(11 + x['a'].to_numpy()))
    y.iloc[0] = 0.0
    model = bi.fit_value_model(x, y, np.ones(len(y)), seed=1)
    assert model.zero is None


def test_pooled_scores_count_classes_and_shares():
    results = pd.DataFrame(
        {
            'admin3_id': ['A'] * 4,
            'config': ['model'] * 4,
            'observed': ['Wood', 'Wood', 'Masonry', 'Masonry'],
            'predicted': ['Masonry', 'Wood', 'Wood', 'Masonry'],
        }
    )
    row = bi.score_pooled(results, 'class').loc['model']
    assert row['accuracy'] == 0.5
    assert row['macro_f1'] == pytest.approx(0.5)
    # Right shares, wrong buildings.
    assert row['county_share_gap_median'] == 0.0
    counts = results.assign(observed=[1, 2, 2, 1], predicted=[1.0, 2.0, 3.0, 1.0])
    row = bi.score_pooled(counts, 'count').loc['model']
    assert row['accuracy'] == 0.75
    assert row['mae'] == 0.25


def test_nsi_anchor_moves_a_county_to_its_donor_calibrated_nsi_total():
    # Donor A's roll totals are half its NSI totals; C has no labels,
    # NSI of 100 per building, and filled values of 31.25: its target
    # total is 0.5 * 100 per building, so the factor is 1.6.
    n = bi.ANCHOR_MIN_HOMES
    index = pd.RangeIndex(2 * n)
    frame = pd.DataFrame(
        {
            'admin3_id': ['A'] * n + ['C'] * n,
            'structure_value_building_nsi': [100.0] * (2 * n),
        },
        index=index,
    )
    y = pd.Series([50.0] * n + [np.nan] * n, index=index)
    stub = SimpleNamespace(
        frame=frame,
        value_scale=pd.Series(1.0, index=index),
        donors=SimpleNamespace(
            weights=lambda county, donors, config: np.ones(len(donors))
        ),
        config=None,
    )
    values = pd.Series(31.25, index=index[n:])
    factor = bi.Imputer._nsi_anchor(stub, 'C', values, y, exclude_own=True)
    assert factor == pytest.approx(1.6)


def test_an_appraisal_after_the_index_is_measured_from_its_last_year():
    hpi = pd.DataFrame(
        {'fips': ['99001'] * 2, 'year': [2019, 2025], 'hpi': [100.0, 171.0]}
    )
    scales = bi.value_scales(hpi, pd.Series({'99001': 2026}), 2025)
    assert scales.at['99001', 'scale'] == pytest.approx(1.0)
    assert not scales.at['99001', 'fallback']


def test_roll_level_check_flags_a_county_far_from_its_acs_level():
    n = bi.ANCHOR_MIN_HOMES
    frame = pd.DataFrame(
        {
            'admin3_id': ['A'] * n + ['B'] * n,
            'occupancy_type': ['Single-Family'] * (2 * n),
        }
    )
    labels = pd.Series([100.0] * n + [170.0] * n)
    # Only the market value's labels are the roll's; the cost measures
    # appended after it in TARGETS must not be read.
    stub = SimpleNamespace(
        frame=frame,
        acs_value=pd.Series({'A': 150.0, 'B': 110.0}),
        _labels=lambda spec: (
            labels if spec.column == 'structure_value' else labels * 0 + 1e6
        ),
    )
    level = bi.roll_level_check(stub)
    assert level['ratio'] == {'A': 0.667, 'B': 1.545}
    assert level['flagged'] == {'B': 1.545}


def test_targets_draw_independent_numbers_and_reproduce():
    a = bi.target_rng(2026, 'construction_type').random(1000)
    b = bi.target_rng(2026, 'foundation_type').random(1000)
    assert abs(np.corrcoef(a, b)[0, 1]) < 0.1
    again = bi.target_rng(2026, 'construction_type').random(1000)
    assert np.array_equal(a, again)


def test_appraisal_scales_require_every_county():
    years = pd.DataFrame({'county_fips': ['99001'], 'appraisal_year': [2020]})
    hpi = pd.DataFrame(
        {
            'county_fips': ['99001', '99001'],
            'index_year': [2020, 2025],
            'house_price_index': [100.0, 120.0],
        }
    )
    scales = bi.appraisal_scales(pd.Series(['99001']), years, hpi, 2025)
    assert scales.at['99001', 'scale'] == pytest.approx(1.2)
    with pytest.raises(ValueError):
        bi.appraisal_scales(pd.Series(['99001', '99003']), years, hpi, 2025)


def test_rare_classes_are_masked_for_training():
    y = pd.Series(['a'] * 60 + ['b'] * 3)
    masked = bi.drop_rare_classes(y)
    assert masked.isna().sum() == 3


def test_positive_values_stay_in_range_with_tiny_labels():
    # Labels from $100 to $100M, as on a roll: the positive model must
    # not leave the labels' range (gamma loss diverged on such data).
    rng = np.random.default_rng(0)
    n = 4000
    x = pd.DataFrame({'a': rng.normal(size=n), 'b': rng.normal(size=n)})
    y = pd.Series(np.exp(rng.uniform(np.log(100), np.log(1e8), size=n)))
    y[rng.random(n) < 0.05] = 0.0
    spec = bi.TargetSpec('structure_value', 'value', per_county=True)
    model = bi.fit_target(spec, x, y, np.ones(n), seed=1)
    pred = bi._predict_value(model, x)
    assert np.isfinite(pred).all()
    assert pred.max() <= 10 * y.max()
    # Training totals are matched by construction.
    assert pred.sum() == pytest.approx(y.sum(), rel=1e-6)


def _skewed_values(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({'a': rng.normal(size=n), 'b': rng.normal(size=n)})
    log_value = 11.5 + 0.8 * x['b'] + rng.normal(scale=0.9, size=n)
    y = pd.Series(np.exp(log_value))
    y[x['a'] > 0.8] = 0.0
    return x, y


def test_drawn_values_keep_totals_and_spread():
    # Drawn values are zero or positive with the roll's scatter: totals
    # match the expectation, and the spread is not collapsed onto the
    # mean of buildings like it.
    x, y = _skewed_values()
    spec = bi.TargetSpec('structure_value', 'value', per_county=True)
    model = bi.fit_target(spec, x, y, np.ones(len(y)), seed=1)
    drawn = bi._predict_value(model, x, np.random.default_rng(2))
    expected = bi._predict_value(model, x)
    assert drawn.sum() == pytest.approx(expected.sum(), rel=0.05)
    is_zero = drawn == 0
    assert 0.1 < is_zero.mean() < 0.3
    observed_spread = np.std(np.log(y[y > 0]))
    drawn_spread = np.std(np.log(drawn[~is_zero]))
    assert drawn_spread > 0.8 * observed_spread


def test_sparse_own_labels_give_way_to_donors():
    imputer = object.__new__(bi.Imputer)
    imputer.frame = pd.DataFrame({'admin3_id': ['A'] * 100 + ['B'] * 100 + ['C'] * 100})
    y = pd.Series(np.nan, index=imputer.frame.index)
    y.iloc[:10] = 2005.0  # A: 10% labeled
    y.iloc[100:160] = 1970.0  # B: 60% labeled; C: none
    applicable = pd.Series(True, index=imputer.frame.index)
    spec = bi.TargetSpec('year_built', 'year', per_county=True)
    assert imputer._own_labels_too_sparse(spec, y, applicable, 'A')
    assert not imputer._own_labels_too_sparse(spec, y, applicable, 'B')
    assert not imputer._own_labels_too_sparse(spec, y, applicable, 'C')
    assert not imputer._own_labels_too_sparse(bi.MANUFACTURED_VALUE, y, applicable, 'A')


def test_a_county_index_that_stops_early_continues_with_its_state():
    # Fabricated series: county 99001 stops in 2021, 99003 runs on.
    hpi = pd.DataFrame(
        {
            'county_fips': ['99001', '99001', '99003', '99003'],
            'index_year': [2020, 2021, 2021, 2023],
            'house_price_index': [200.0, 250.0, 100.0, 130.0],
        }
    )
    state = pd.DataFrame(
        {
            'admin2_id': ['US-XX'] * 3,
            'year': [2021, 2022, 2023],
            'house_price_index': [400.0, 440.0, 500.0],
        }
    )
    by_fips = pd.Series({'99001': 'US-XX', '99003': 'US-XX'})
    out, continued = bi.continue_with_state_index(hpi, state, by_fips)
    assert continued == ['99001']
    county = out[out['county_fips'] == '99001'].set_index('index_year')
    # Its 2021 level carried by the state's change after 2021.
    assert county.at[2022, 'house_price_index'] == pytest.approx(275.0)
    assert county.at[2023, 'house_price_index'] == pytest.approx(312.5)
    # A series reaching the state's last year is left as published.
    assert (out['county_fips'] == '99003').sum() == 2


def test_an_attribute_without_labels_in_the_region_stays_empty():
    imputer = object.__new__(bi.Imputer)

    def no_fit(*args):
        raise AssertionError('fitted without labels')

    imputer._guarded_fit_predict = no_fit
    index = pd.RangeIndex(4)
    y = pd.Series(np.nan, index=index, dtype=object)
    rows = pd.Series(True, index=index)
    current = pd.Series([np.nan] * 4, index=index, dtype=object)
    spec = bi.TargetSpec('roof_shape', 'class', per_county=False)
    values, filled = imputer._fill_pooled(
        spec, y, rows, rows.copy(), current, pd.DataFrame(index=index), print
    )
    # Nothing written, and no cell flagged as imputed.
    assert values.isna().all()
    assert not filled.any()


def test_a_county_no_labeled_building_reaches_is_not_fitted():
    # Fabricated: county A has no labels, B's are beyond the radius.
    imputer = object.__new__(bi.Imputer)
    imputer.frame = pd.DataFrame({'admin3_id': ['A', 'A', 'B', 'B'], 'region_id': 'r'})
    imputer.config = SimpleNamespace(own_cap=10, donor_cap=10)
    imputer.seed = 0
    imputer.donors = SimpleNamespace(weights=lambda c, s, cfg: np.zeros(len(s)))
    imputer._x = lambda idx, spec, filled: pd.DataFrame(
        {'area_m2': [100.0] * len(idx)}, index=idx
    )

    def no_fit(*args):
        raise AssertionError('fitted without labels')

    imputer._guarded_fit_predict = no_fit
    y = pd.Series([np.nan, np.nan, 1950.0, 1960.0])
    target = imputer.frame['admin3_id'].eq('A')
    spec = bi.TargetSpec('year_built', 'year', per_county=True)
    pred = imputer._fit_predict_county(spec, y, None, 'A', target, exclude=False)
    assert pred is None


def test_own_labels_only_is_resolved_per_region():
    spec = {'own_labels_only': {'region-a': ['year_built']}}
    assert bi.own_labels_only(spec, 'region-a') == ('year_built',)
    assert bi.own_labels_only(spec, 'region-b') == ()
    # The delivery's and the capture's spec hold the list itself.
    assert bi.own_labels_only({'own_labels_only': ['year_built']}) == ('year_built',)
    assert bi.own_labels_only({}) == ()
    with pytest.raises(ValueError, match='resolve'):
        bi.own_labels_only(spec)


def test_own_labels_only_takes_per_county_targets_only():
    with pytest.raises(ValueError, match='per-county'):
        bi.Imputer(None, None, {}, None, own_labels_only=('roof_shape',))


def test_only_targets_is_resolved_per_region():
    spec = {'only_targets': {'region-a': ['year_built']}}
    assert bi.only_targets(spec, 'region-a') == ('year_built',)
    # A region the map does not name fills every target.
    assert bi.only_targets(spec, 'region-b') == ()
    assert bi.only_targets({'only_targets': ['year_built']}) == ('year_built',)
    assert bi.only_targets({}) == ()
    with pytest.raises(ValueError, match='resolve'):
        bi.only_targets(spec)
    with pytest.raises(ValueError, match='targets are'):
        bi.only_targets({'only_targets': ['price']})


def test_a_run_limited_to_some_targets_stops_after_the_last_of_them():
    # The targets before the last named one are still filled, because
    # a later model reads them; none after it is.
    imputer = object.__new__(bi.Imputer)
    imputer.frame = pd.DataFrame(index=pd.RangeIndex(2))
    seen = []
    filled, flags = imputer.run(log=seen.append, targets=('year_built',))
    assert filled.empty and flags.empty
    named = [message.split(':')[0] for message in seen]
    assert named == ['area_m2', 'year_built']


def test_cheer_only_targets_names_imputed_regions():
    from openplaces.recipe import get_recipe_by_id

    spec = get_recipe_by_id('US_footprint-cheer-2026')['share']['delivery']['impute']
    targets = spec.get('only_targets') or {}
    assert set(targets) <= set(spec['regions'])
    assert bi.only_targets(spec, 'western-nc') == ('year_built', 'structure_value')
    assert bi.only_targets(spec, 'cheer-eastern-nc') == ()


def test_price_anchor_is_resolved_per_region():
    spec = {'price_anchor': {'default': 'acs', 'region-a': 'none'}}
    assert bi.price_anchor(spec, 'region-a') == 'none'
    assert bi.price_anchor(spec, 'region-b') == 'acs'
    # The delivery's and the capture's spec hold the mode itself.
    assert bi.price_anchor({'price_anchor': 'none'}) == 'none'
    assert bi.price_anchor({}) == 'acs'
    with pytest.raises(ValueError, match='resolve'):
        bi.price_anchor(spec)


def test_no_anchor_leaves_every_county_at_its_donors_level():
    imputer = object.__new__(bi.Imputer)
    imputer.anchor = 'none'
    imputer.acs_value = pd.Series({'A': 300_000.0})
    imputer.donors_only = {'structure_value': ['A']}
    assert not imputer._anchors_price(pd.Series(dtype=float), 'A')
    with pytest.raises(ValueError, match='anchor'):
        bi.Imputer(None, None, {}, None, anchor='premium')


def test_cheer_price_anchor_names_imputed_regions():
    from openplaces.recipe import get_recipe_by_id

    spec = get_recipe_by_id('US_footprint-cheer-2026')['share']['delivery']['impute']
    modes = spec['price_anchor']
    assert set(modes) - {'default'} <= set(spec['regions'])
    assert set(modes.values()) <= bi.ANCHOR_MODES
    assert modes['wisconsin-statewide'] == 'none'


def test_a_county_on_its_own_labels_takes_no_donors():
    imputer = object.__new__(bi.Imputer)
    imputer.config = bi.DonorConfig(mode='km', bandwidth_km=250, radius_km=400)
    config = imputer._own_only_config()
    assert config.radius_km == 0.0
    assert config.bandwidth_km == 250


def test_cheer_own_labels_only_names_imputed_regions():
    from openplaces.recipe import get_recipe_by_id

    spec = get_recipe_by_id('US_footprint-cheer-2026')['share']['delivery']['impute']
    targets = spec.get('own_labels_only') or {}
    assert set(targets) <= set(spec['regions'])
    assert targets.get('wisconsin-statewide') == ['year_built']


def _census_fixture():
    # Fabricated levels for two tracts, one block group and two places.
    ids = [
        '1400000US37015960100',
        '1400000US37015960200',
        '1500000US370159601001',
        '1600000US3700001',
        '1600000US3700002',
        '0500000US37015',
    ]
    acs = {
        'b25077': pd.DataFrame(
            {'B25077_E001': [98_500, -666666666, 90_000, 0, 0, 98_000]}, index=ids
        ),
        'b25035': pd.DataFrame(
            {'med_year_built': [1976, 1988, 1980, 0, 0, 1979]}, index=ids
        ),
        'b19013': pd.DataFrame({'B19013_E001': [0, 0, 41_000, 0, 0, 0]}, index=ids),
        'b01003': pd.DataFrame(
            {'B01003_E001': [4_000, 2_000, 900, 60_000, 12_000, 20_000]}, index=ids
        ),
    }
    gazetteer = {
        'tracts': pd.DataFrame(
            {'land_area_m2': [40e6, 0.0], 'lat': [36.0, 36.2], 'long': [-77.0, -77.1]},
            index=['37015960100', '37015960200'],
        ),
        'place': pd.DataFrame(
            {'land_area_m2': [9e7, 2e7], 'lat': [36.0, 36.5], 'long': [-77.5, -77.0]},
            index=['3700001', '3700002'],
        ),
    }
    return bi.census_levels(acs, gazetteer)


def test_census_levels_are_read_per_unit_without_jam_values():
    census = _census_fixture()
    tract = census['tract']
    assert tract.loc['37015960100', 'acs_median_home_value_tract'] == 98_500
    assert np.isnan(tract.loc['37015960200', 'acs_median_home_value_tract'])
    assert tract.loc['37015960100', 'population_density_tract'] == pytest.approx(100)
    # No land area: no density, rather than a division by zero.
    assert np.isnan(tract.loc['37015960200', 'population_density_tract'])
    assert census['blockgroup'].loc['370159601001', 'acs_median_income_blockgroup'] == (
        41_000
    )
    assert census['place']['population'].to_dict() == {
        '3700001': 60_000,
        '3700002': 12_000,
    }


def test_settlement_inputs_have_no_radius():
    census = _census_fixture()
    frame = pd.DataFrame(
        {
            'census_tract_id': ['37015960200', '37015960100', None],
            'census_blockgroup_id': [None, '370159601001', None],
            'lat': [36.2, 36.0, 30.0],
            'long': [-77.1, -77.0, -90.0],
        }
    )
    bi.attach_census_inputs(frame, census)
    assert frame['acs_median_year_built_tract'].tolist()[:2] == [1988, 1976]
    assert frame['acs_median_income_blockgroup'].tolist()[1] == 41_000
    # A building far from every place still gets its nearest distance
    # and the city: no radius cuts either off (design limit L24).
    assert frame['distance_to_place_10k_km'].notna().all()
    assert frame['distance_to_place_50k_km'].iloc[2] > 1000
    # Only the 60,000-person place counts for the 50k distance.
    assert frame['distance_to_place_50k_km'].iloc[1] == pytest.approx(45, abs=1)
    assert (frame['place_gravity_tract'].iloc[:2] > 0).all()


def test_acs_levels_move_from_the_survey_period_to_the_common_year():
    # County index 100 on average over 2020-2024 and 150 in 2025: the
    # ACS value is moved by 1.5; a county without an index gets the
    # median factor.
    years = list(range(2018, 2026))
    hpi = pd.DataFrame(
        {
            'county_fips': ['37001'] * len(years),
            'index_year': years,
            'house_price_index': [90, 95, 80, 90, 100, 110, 120, 150],
        }
    )
    fips = pd.Series({'US-NC-ALA': '37001', 'US-NC-XXX': '37999'})
    acs = pd.Series({'37001': 200_000.0, '37999': 100_000.0})
    levels = bi.acs_value_levels(acs, fips, hpi, 2025)
    assert levels['US-NC-ALA'] == pytest.approx(300_000)
    assert levels['US-NC-XXX'] == pytest.approx(150_000)


def test_price_anchor_matches_the_donors_ratio_to_acs():
    # Two donor counties value single-family homes at 0.6 of their ACS
    # home value; the target's filled values sit at 0.9 of its own, so
    # the anchor scales them by 0.6 / 0.9.
    n = 300
    frame = pd.DataFrame(
        {
            'admin3_id': ['A'] * n + ['B'] * n + ['T'] * n,
            'occupancy_type': ['Single-Family'] * (3 * n),
        }
    )
    imputer = object.__new__(bi.Imputer)
    imputer.frame = frame
    imputer.config = bi.DonorConfig(mode='equal')
    distance = pd.DataFrame(0.0, index=['A', 'B', 'T'], columns=['A', 'B', 'T'])

    class Donors:
        def weights(self, target, donors, config):
            return np.ones(len(donors))

    imputer.donors = Donors()
    imputer.distance = distance
    imputer.acs_value = pd.Series({'A': 100_000.0, 'B': 200_000.0, 'T': 150_000.0})
    y = pd.Series([60_000.0] * n + [120_000.0] * n + [np.nan] * n)
    values = pd.Series(135_000.0, index=frame.index[2 * n :])
    factor = imputer._price_anchor('T', values, y, exclude_own=True)
    assert factor == pytest.approx(0.6 / 0.9)


def test_filled_values_are_clipped_to_their_class_bound():
    occupancy = pd.Series(['Single-Family'] * 60 + ['Retail'] * 3 + ['Single-Family'])
    area = pd.Series([100.0] * 63 + [200.0])
    labels = pd.Series([100_000.0] * 63 + [np.nan])
    caps, overall = bi.value_per_area_caps(labels, area, occupancy)
    # Retail has too few labels: the bound over all labels applies.
    assert 'Retail' not in caps.index
    assert overall == pytest.approx(1000.0)
    values = pd.Series([50_000.0] * 63 + [9e8])
    rows = pd.Series([False] * 63 + [True])
    clipped_values, clipped = bi.clip_to_caps(
        values, rows, area, occupancy, caps, overall
    )
    assert clipped.tolist() == [False] * 63 + [True]
    assert clipped_values.iloc[-1] == pytest.approx(200_000.0)
    assert clipped_values.iloc[0] == 50_000.0


# Fabricated value of each target, a label under its own rules.
_LABEL_VALUES = {
    'area_m2': 120.0,
    'year_built': 1950,
    'n_stories': 2,
    'construction_type': 'Wood',
    'foundation_type': 'Slab',
    'roof_shape': 'Gable',
    'has_garage': 1,
    'n_sections': 2,
    'n_dwellings': 1,
    'structure_value': 100_000.0,
    'replacement_cost': 200_000.0,
    'depreciated_replacement_cost': 150_000.0,
}


def _observed_and_imputed(column, with_source=True):
    # Fabricated: two cells with the same value, one read off a
    # source and one curate filled from a peer group.
    frame = pd.DataFrame({column: [_LABEL_VALUES[column]] * 2})
    if with_source:
        frame[f'{column}_source'] = ['parcel', 'parcel.class_city+imputed']
    return frame


@pytest.mark.parametrize('spec', bi.TARGETS, ids=lambda s: s.column)
def test_a_cell_openplaces_filled_is_no_label_but_stays_observed(spec):
    frame = _observed_and_imputed(spec.column)
    labels = bi.labels_for(spec, frame)
    assert labels.notna().tolist() == [True, False]
    # It is still the bundle's value: kept, not refilled.
    assert bi.labels_for(spec, frame, train=False).notna().all()


@pytest.mark.parametrize('column', ['area_m2', 'has_garage'])
def test_an_attribute_without_a_source_column_keeps_every_label(column):
    spec = next(s for s in bi.TARGETS if s.column == column)
    frame = _observed_and_imputed(column, with_source=False)
    assert bi.labels_for(spec, frame).notna().all()


def test_a_cell_openplaces_filled_is_no_donor():
    # Fabricated: target county A and donor county B, each with one
    # recorded year and one curate filled.
    frame = pd.DataFrame(
        {
            'admin3_id': ['A', 'A', 'A', 'B', 'B'],
            'region_id': 'r',
            'occupancy_type': 'Single-Family',
            'year_built': [np.nan, 1950, 1960, 1970, 1980],
            'year_built_source': [
                None,
                'parcel',
                'parcel.class_city+imputed',
                'parcel',
                'parcel.class_city+imputed',
            ],
        }
    )
    imputer = object.__new__(bi.Imputer)
    imputer.frame = frame
    imputer.config = SimpleNamespace(own_cap=10, donor_cap=10)
    imputer.seed = 0
    imputer.donors = SimpleNamespace(weights=lambda c, s, cfg: np.ones(len(s)))
    imputer.extensions = bi.ImputationExtensions()
    imputer._x = lambda idx, spec, filled: pd.DataFrame(
        {'area_m2': [100.0] * len(idx)}, index=idx
    )
    trained = {}

    def record(spec, x, y, w, xt, patterns=None):
        trained['rows'] = list(x.index)
        return np.full(len(xt), 1955.0)

    imputer._guarded_fit_predict = record
    spec = bi.TargetSpec('year_built', 'year', per_county=True)
    y = imputer._labels(spec)
    target = pd.Series([True, False, False, False, False])
    imputer._fit_predict_county(spec, y, None, 'A', target, exclude=False)
    # The recorded years train, own and donor; the filled ones do not.
    assert sorted(trained['rows']) == [1, 3]


def test_a_park_value_curate_filled_does_not_set_the_park_factor():
    # Fabricated county: 25 park homes on the roll at $20,000 and 30
    # whose $40,000 curate filled, against a model value of $40,000.
    # Read as roll values, the filled ones would move the factor to 1.
    n, m = 25, 30
    frame = pd.DataFrame(
        {
            'admin3_id': ['US-XX-AAA'] * (n + m),
            'occupancy_type': ['Manufactured Home'] * (n + m),
            'structure_value': [20000.0] * n + [40000.0] * m,
            'structure_value_source': ['parcel'] * n
            + ['parcel.class_city+imputed'] * m,
            'area_m2': [100.0] * (n + m),
            'n_manufactured_homes_per_parcel': [40] * (n + m),
            'manufactured_home_community': [True] * (n + m),
        }
    )
    imputer = object.__new__(bi.Imputer)
    imputer.frame = frame
    imputer.value_scale = pd.Series(1.0, index=frame.index)
    current = pd.Series(40000.0, index=frame.index)
    missing = pd.Series(True, index=frame.index)
    imputer._apply_park_factor(current, missing, lambda message: None)
    assert imputer.park_factor == pytest.approx(0.5)
