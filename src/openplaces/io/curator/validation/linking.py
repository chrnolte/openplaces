"""Link hand-labeled points to curated entities, identity first
and distance as the fallback, and label each row's outcome.
"""

from __future__ import annotations

import pandas as pd

# Per-row validation outcomes. A misclassified row is, strictly, both an
# omission for its true class and a commission for the predicted one; as a
# single per-row label, 'commission' means "we asserted a class and it was
# wrong" and 'omission' means "we asserted nothing where a label exists".
RESULT_CORRECT = 'correct'
RESULT_OMISSION = 'omission'
RESULT_COMMISSION = 'commission'


def normalize_house_number(value) -> str | None:
    """Normalize a house number so it compares across dtypes.

    A number that round-tripped through a float column arrives as ``5114.0``
    while the entity side stores ``'5114'``. Comparing the raw strings matches
    nothing at all, and does so silently -- every row falls through to the
    distance fallback and the linkage still looks like it worked.
    """
    if pd.isna(value):
        return None
    text = str(value).strip()
    if text.endswith('.0'):
        text = text[:-2]
    return text or None


def link_points_to_entities(
    points,
    entities,
    *,
    number_column: str = 'address_number',
    street_column: str = 'address_street',
    lon_column: str = 'lon',
    lat_column: str = 'lat',
    max_distance_m: float = 15.0,
    street_threshold: float = 80.0,
    admin1_id: str | None = None,
    suffix: str = '_inv',
    prefer_column: str | None = None,
    prefer_values: tuple = (),
) -> pd.DataFrame:
    """Link labelled *points* to *entities*, by address first then distance.

    Parameters
    ----------
    points : pandas.DataFrame
        Labelled points, carrying *lon_column*/*lat_column* and optionally the
        address columns.
    entities : geopandas.GeoDataFrame
        Curated entities to link against; every column is carried through.
    number_column, street_column : str, optional
        Address component columns, expected on both sides. Address matching is
        skipped when either is absent from *entities*.
    max_distance_m : float, optional
        Fallback radius for rows with no address match (default 15).
    street_threshold : float, optional
        Fuzzy street-similarity cutoff, 0-100 (default 80).
    admin1_id : str, optional
        Admin id of the points, at any level (`'US'`, `'US-NC'`). Its
        country selects the street equivalence tables.
    suffix : str, optional
        Appended to every entity column (default ``'_inv'``). Both sides
        routinely share column names -- the class being validated most of all
        -- and overwriting the ground-truth side would make every comparison
        trivially agree with itself.
    prefer_column : str, optional
        Entity column used to rank several entities matching one point's
        address. Entities whose value is in *prefer_values* win; remaining
        ties keep row order. Without this, an address shared by a house and
        its outbuildings resolves to whichever happens to come first.
    prefer_values : tuple, optional
        Values of *prefer_column* that mark an entity as preferred. Named by
        the caller, since this module knows no vocabulary of its own.

    Returns
    -------
    pandas.DataFrame
        One row per linked point: the point's own columns, every entity column
        suffixed, and ``matched_by`` recording ``'address'`` or ``'distance'``.
        Points that matched nothing are absent.
    """
    import geopandas as gpd

    from openplaces.geo.address import match_streets

    if points.empty or entities is None or len(entities) == 0:
        return pd.DataFrame()

    # The address tables are keyed by country. A deeper admin id
    # ('US-NC') selects none of them, and streets would then be
    # compared without their suffix and directional equivalences.
    country = str(admin1_id).split('-')[0] if admin1_id else None

    entities = entities.reset_index(drop=True)
    has_address = {number_column, street_column} <= set(entities.columns)

    matched: dict[int, int] = {}
    if has_address and {number_column, street_column} <= set(points.columns):
        # An exact house number narrows the candidates to a handful, so the
        # fuzzy street comparison stays cheap.
        by_number: dict[str, list[int]] = {}
        for position, number in enumerate(entities[number_column]):
            key = normalize_house_number(number)
            if key:
                by_number.setdefault(key, []).append(position)

        preferred = None
        if prefer_column and prefer_column in entities.columns:
            wanted = set(prefer_values)
            preferred = entities[prefer_column].isin(wanted).to_numpy()

        for index, row in points.iterrows():
            key = normalize_house_number(row.get(number_column))
            street = row.get(street_column)
            if key is None or pd.isna(street):
                continue
            candidates: list[int] = []
            for position in by_number.get(key, ()):
                if match_streets(
                    street,
                    entities[street_column].iloc[position],
                    threshold=street_threshold,
                    admin1_id=country,
                ):
                    candidates.append(position)
                    if preferred is None:
                        # Nothing to rank by, so the rest of the
                        # bucket cannot change the answer.
                        break
            if not candidates:
                continue
            if len(candidates) > 1:
                # Stable sort: preferred entities move ahead, and
                # anything still tied keeps row order.
                candidates.sort(key=lambda position: not preferred[position])
            matched[index] = candidates[0]

    nearest: dict[int, int] = {}
    remaining = points.drop(index=list(matched))
    if not remaining.empty:
        metric_crs = entities.estimate_utm_crs()
        located = gpd.GeoDataFrame(
            remaining,
            geometry=gpd.points_from_xy(remaining[lon_column], remaining[lat_column]),
            crs='EPSG:4326',
        ).to_crs(metric_crs)
        joined = gpd.sjoin_nearest(
            located[['geometry']],
            entities[['geometry']].to_crs(metric_crs),
            how='left',
            distance_col='dist_m',
            lsuffix='pt',
            rsuffix='ent',
        )
        joined = joined.sort_values('dist_m').groupby(level=0).first()
        joined = joined[joined['dist_m'] <= max_distance_m]
        nearest = joined['index_ent'].dropna().astype(int).to_dict()

    pairs = {**matched, **nearest}
    if not pairs:
        return pd.DataFrame()

    point_index = list(pairs)
    linked = points.loc[point_index].reset_index(drop=True)
    picked = entities.iloc[[pairs[i] for i in point_index]].reset_index(drop=True)

    linked['matched_by'] = [
        'address' if i in matched else 'distance' for i in point_index
    ]
    for column in picked.columns:
        linked[f'{column}{suffix}'] = picked[column].to_numpy()
    return linked


def classify_validation_result(truth: pd.Series, predicted: pd.Series) -> pd.Series:
    """Label each row ``correct``, ``omission`` or ``commission``.

    ``omission`` is reserved for rows where a label exists but nothing was
    predicted -- the classifier declined to answer. ``commission`` is an
    answer that was wrong. Keeping them apart matters because they have
    different fixes: an omission means evidence was missing or a threshold was
    too strict, a commission means the evidence present was misread.
    """
    truth_values = truth.astype(object)
    predicted_values = predicted.astype(object)
    result = pd.Series(RESULT_COMMISSION, index=truth.index, dtype=object)
    result[predicted_values.isna()] = RESULT_OMISSION
    result[predicted_values.notna() & (predicted_values == truth_values)] = (
        RESULT_CORRECT
    )
    return result


def summarize_sources(
    sources: dict[str, pd.Series], separator: str = ' | '
) -> pd.Series:
    """Render each row's per-source values as one readable string.

    Produces e.g. ``'truth: Multi-Family | nsi: Single-Family | fema: -'``, so
    a reviewer can see the whole evidence picture for a disputed row without
    scanning a dozen columns. Missing values are rendered rather than dropped:
    a source that said nothing is itself informative.
    """
    if not sources:
        return pd.Series(dtype=object)
    frame = pd.DataFrame(
        {label: series.astype(object) for label, series in sources.items()}
    )
    return frame.apply(
        lambda row: separator.join(
            f'{label}: {"-" if pd.isna(row[label]) else row[label]}'
            for label in frame.columns
        ),
        axis=1,
    )
