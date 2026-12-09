"""Registered curation step that measures each outline's own geometry."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from openplaces.io.curator import CurateState, _register

#: The columns the step writes, each with its `_source` label.
LENGTH_COLUMN = 'length'
WIDTH_COLUMN = 'width'


def label_length_and_width(geometry_source: pd.Series, method: str) -> pd.Series:
    """Return the `_source` label of a measured length and width.

    The outline's own source, then the method in plain words in
    brackets (`obm (minimum rotated rectangle)`), the bracket form of an
    observed label (`core.provenance.label_parts`): its tokens are the
    outline's source and nothing else, so the delivery withholds the
    measure wherever it withholds that source's values
    (`io.delivery.redaction`, rule 2). A row without a
    `geometry_source` is labeled with the method alone.

    Parameters
    ----------
    geometry_source : pandas.Series
        Each row's outline source.
    method : str
        A key of `openplaces.geo.polygon.LENGTH_WIDTH_METHODS`.

    Returns
    -------
    pandas.Series
        Object labels, indexed like *geometry_source*.
    """
    from openplaces.geo.polygon import LENGTH_WIDTH_METHODS

    phrase = LENGTH_WIDTH_METHODS[method]
    source = geometry_source.astype(object)
    known = source.notna() & source.astype(str).str.len().gt(0)
    labels = pd.Series(phrase, index=geometry_source.index, dtype=object)
    labels[known] = source[known].astype(str) + f' ({phrase})'
    return labels


def find_unmeasured_outlines(curated, entity=None):
    """Rows whose geometry no source drew: geometry made from parcels.

    One rule: an outline a source drew is measured, a geometry
    openplaces made from another entity is not. A condominium cluster
    outline (`condo_cluster.<source>`) is read by what follows its
    prefix, so `condo_cluster.obm`, a drawn outline kept whole over its
    lots, is measured, and `condo_cluster.parcel.<source>`, made from
    parcels, is not.

    Parameters
    ----------
    curated : GeoDataFrame
        The rows, with `geometry_source` where known.
    entity : dict or Entity, optional
        The recipe's entity block; its own entity type is not a
        stand-in's (`core.schema.synthetic_geometry_pattern`).

    Returns
    -------
    numpy.ndarray of bool
        True where `geometry_source`, its cluster prefix removed, names
        another entity's layer (`parcel.<source>`, as
        `core.schema.is_synthetic_geometry` reads it). Missing and empty
        geometries are left to the measurement, which gives them no
        value.
    """
    from openplaces.core.schema import synthetic_geometry_pattern
    from openplaces.io.harmonizer.links.condo_clusters import CLUSTER_SOURCE_PREFIX

    if 'geometry_source' not in curated.columns:
        return np.zeros(len(curated), dtype=bool)
    own = (
        entity.get('entity_type')
        if isinstance(entity, dict)
        else getattr(entity, 'entity_type', None)
    )
    source = (
        curated['geometry_source']
        .astype('string')
        .str.removeprefix(CLUSTER_SOURCE_PREFIX)
    )
    pattern = synthetic_geometry_pattern(str(own) if own else None)
    return source.str.match(pattern, na=False).fillna(False).to_numpy(dtype=bool)


@_register(
    'measure_outline_length_and_width',
    phase='infer',
    reads=['geometry', 'geometry_source'],
    writes=[LENGTH_COLUMN, WIDTH_COLUMN, 'length_source', 'width_source'],
    decides=[LENGTH_COLUMN, WIDTH_COLUMN],
)
def measure_outline_length_and_width(
    state: CurateState,
    method: str = 'minimum_rotated_rectangle',
) -> CurateState:
    """Measure the length and width of each row's own outline, in meters.

    Writes `length` and `width` on every row, with `length_source` and
    `width_source` naming the outline's source and the method
    (`label_length_and_width`). They are measurements of a drawn
    outline, not estimates, so they carry no `imputed` marker. The
    geometry is projected to the unit's local metric CRS
    (`geo.polygon.local_metric_crs`) and measured by
    `geo.polygon.measure_length_and_width`. The measured outline is the
    row's own geometry: on a footprint the whole drawn outline, not its
    pieces at lot lines, and where the geospine cut an outline at a
    unit line, that unit's piece. A piece the delivery cuts at a unit
    line is measured again there (`io.delivery.slicing`).

    An outline a source drew is measured, a condominium cluster outline
    kept whole included (`condo_cluster.obm`). A row gets missing
    values, and an empty label, where openplaces made its geometry from
    another entity (a parcel-shaped stand-in, `parcel.<source>`, also
    behind the cluster prefix; `find_unmeasured_outlines`) or where the
    geometry is missing, empty or degenerate.

    Measured 2026-12-09 on US-TX-GAL: 93.0% of 161,012 outlines, 2.7 s per 100,000
    Measured 2026-12-09 on US-NC-CUR: 87.2% of 27,294 outlines measured
    Measured 2026-12-09 on US-MA-SOM: 100% of 15,379 outlines measured

    On those files (curated 2026-11-01) every cluster outline was made
    from parcels (`condo_cluster.parcel.<source>`), so none was measured;
    clusters of drawn outlines appear only in units rebuilt since.

    Parameters
    ----------
    state : CurateState
        The run; `state.curated` needs a geometry.
    method : str, default 'minimum_rotated_rectangle'
        A key of `openplaces.geo.polygon.LENGTH_WIDTH_METHODS`. It is
        written into the labels in plain words, so the data says how
        each value was measured.

    Returns
    -------
    CurateState
        With the four columns written.

    Raises
    ------
    ValueError
        If *method* is unknown.
    """
    from openplaces.geo.polygon import (
        LENGTH_WIDTH_METHODS,
        local_metric_crs,
        measure_length_and_width,
    )
    from openplaces.io.curator.provenance import source_column

    if method not in LENGTH_WIDTH_METHODS:
        raise ValueError(
            f'measure_outline_length_and_width: unknown method {method!r}; '
            f'expected one of {sorted(LENGTH_WIDTH_METHODS)}.'
        )
    curated = state.curated
    length = np.full(len(curated), np.nan)
    width = np.full(len(curated), np.nan)
    if 'geometry' in curated.columns and len(curated):
        geometry = curated.geometry
        measured = ~find_unmeasured_outlines(curated, state.recipe.get('entity'))
        measured &= ~(geometry.isna() | geometry.is_empty).to_numpy(dtype=bool)
        if measured.any():
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                metric = geometry[measured].to_crs(local_metric_crs(geometry[measured]))
            length[measured], width[measured] = measure_length_and_width(
                metric.array, method
            )
    source = curated.get('geometry_source', pd.Series(pd.NA, index=curated.index))
    has_value = ~np.isnan(length)
    labels = label_length_and_width(source, method).where(has_value, pd.NA)
    for column, values in ((LENGTH_COLUMN, length), (WIDTH_COLUMN, width)):
        curated[column] = values
        curated[source_column(column)] = labels.astype(object)
    state.curated = curated
    if state.verbose:
        print(
            f'  measure_outline_length_and_width: {int(has_value.sum()):,} '
            f'of {len(curated):,} outlines measured ({method})'
        )
    return state
