"""
Registered enrich step: the share of each entity's area covered by a
reference polygon layer, and the attributes of the reference polygon
covering most of it.

Written for a classified area layer whose polygons do not overlap one
another (protected open space, zoning districts, flood zones): the
question per parcel is "how much of it lies inside, and inside what".
Source-agnostic: the reference is any polygon dataset recipe, and the
recipe names the columns to carry.

Why not the existing overlays. `enrich_parcels_from_reference_crosswalk`
builds a parcel-to-parcel crosswalk keyed on matching geometry
identifiers and calibrates offsets between two cadastres, which a
thematic layer does not need and cannot supply. The harmonize polygon
attribution (`io/harmonizer/attributes/polygon.py`) attaches evidence
during the spine build, so a new layer would cost a geometry rerun of
every spine. Here the overlay runs once per admin unit against the
persisted spine, and the result is evidence only: curate decides what
to merge.

The dominant polygon is the one with the largest intersection area;
the share is the summed intersection area over the entity's own area,
capped at 1. Summing is exact only where reference polygons do not
overlap; the recipe states what was measured on its layer. A layer
whose polygons overlap one another (PAD-US easements, where one
easement can be recorded by two sources) sets ``dissolve: true``, and
the share is then the area of the union of the entity's intersections,
so that land under two records counts once.

A recipe can also restrict the reference to rows with given codes
(``where``) and turn the share into a flag at a stated threshold
(``flag_column``, ``min_share``). The flag is a fixed cut on one
measured share: no score, no vote between layers.

For a layer whose polygons carry the year they took effect, the share
in effect by a year is written as one column per year by the wide step
(`year_column`, `year_range`, `year_share_column`), or as one column of
a series table by `measure_share_in_effect`.
"""

from __future__ import annotations

from functools import lru_cache

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from openplaces.core.schema import AdminId
from openplaces.geo.polygon import subdivide_polygons
from openplaces.io.enricher import EnrichState, _register
from openplaces.io.readers import get_dataset
from openplaces.recipe import get_recipe_by_id, get_save_admin_level


@lru_cache(maxsize=2)
def _load_reference(recipe_id: str, admin_id: str) -> gpd.GeoDataFrame | None:
    """Reference polygons saved for *admin_id*, or None when absent.

    Cached because a state-wide layer is read once per county or town
    of the same run; two entries cover a run that alternates layers.
    """
    try:
        gdf = get_dataset(recipe_id, admin_id=admin_id, geom=True)
    except FileNotFoundError:
        return None
    if gdf is None or gdf.empty:
        return None
    return gdf


def _reference_admin_id(reference_recipe: dict, admin_id: AdminId) -> AdminId | None:
    """The unit the reference saves that holds *admin_id*, or None.

    None where the reference does not cover *admin_id* (a state layer
    asked about a county of another state) or saves at a finer level
    than the unit processed.
    """
    scope = reference_recipe['admin_id']
    if not scope.is_parent_or_equal_of(admin_id):
        return None
    level = get_save_admin_level(reference_recipe)
    if level is None or level > admin_id.get_level():
        return None
    return AdminId(*admin_id.levels[:level]) if level else scope


def _dissolved_cover(
    covered: pd.Series,
    pairs: pd.DataFrame,
    entity_ids: np.ndarray,
    shared: np.ndarray,
) -> pd.Series:
    """Covered area per entity with overlapping reference land counted once.

    *covered* is the summed area per entity; *pairs* the per (entity,
    reference) areas. An entity touched by one reference polygon keeps
    its sum: the pieces of one polygon do not overlap. An entity touched
    by two or more gets the area of the union of its intersection
    pieces (*shared*, aligned with *entity_ids*).
    """
    n_refs = pairs.groupby('entity')['ref'].nunique()
    several = n_refs.index[n_refs > 1]
    if len(several) == 0:
        return covered
    covered = covered.copy()
    keep = pd.Index(entity_ids).isin(several) & ~shapely.is_empty(shared)
    groups = pd.Series(np.flatnonzero(keep)).groupby(entity_ids[keep])
    for entity, rows in groups:
        covered.loc[entity] = shapely.area(
            shapely.union_all(shapely.make_valid(shared[rows.to_numpy()]))
        )
    return covered


def overlay_shares(
    entities: gpd.GeoSeries,
    reference: gpd.GeoDataFrame,
    max_vertices: int = 256,
    dissolve: bool = False,
    return_pairs: bool = False,
):
    """Covered share and dominant reference polygon per entity.

    Parameters
    ----------
    entities : geopandas.GeoSeries
        Entity polygons in a projected CRS, indexed by entity id.
    reference : geopandas.GeoDataFrame
        Reference polygons in the same CRS, indexed by their own id.
    max_vertices : int
        Reference polygons are cut into pieces of at most this many
        coordinates (`openplaces.geo.polygon.subdivide_polygons`) before
        the overlay, so that a large site is not scanned once per
        entity it touches.
    dissolve : bool
        Measure the covered area as the union of the entity's
        intersections with all reference polygons, not their sum, for
        a reference whose polygons overlap one another.
    return_pairs : bool
        Also return the intersection areas per (entity, reference)
        pair and the entities' own areas, for `yearly_shares`. The
        pair areas are summed, not dissolved, whatever *dissolve* says.

    Returns
    -------
    share : pandas.Series
        Covered area (summed, or dissolved with *dissolve*) over the
        entity's area, capped at 1; 0.0 for an entity no reference
        polygon touches.
    dominant : pandas.Series
        Index label of the reference polygon with the largest
        intersection area; missing where none intersects.
    dominant_share : pandas.Series
        That polygon's intersection area over the entity's area.
    pairs, own : pandas.DataFrame, pandas.Series
        Only with *return_pairs*: columns entity, ref, area; and each
        entity's own area (missing where zero).
    """
    share = pd.Series(0.0, index=entities.index)
    dominant = pd.Series(pd.NA, index=entities.index, dtype=object)
    dominant_share = pd.Series(np.nan, index=entities.index)
    empty_pairs = pd.DataFrame({'entity': [], 'ref': [], 'area': []})
    own = pd.Series(
        shapely.area(shapely.make_valid(entities.values)), index=entities.index
    )
    own = own.where(own > 0)

    def _out(pairs):
        result = (share.fillna(0.0), dominant, dominant_share)
        return (*result, pairs, own) if return_pairs else result

    if entities.empty or reference.empty:
        return _out(empty_pairs)
    ref = gpd.GeoSeries(
        shapely.make_valid(reference.geometry.values),
        index=reference.index,
        crs=reference.crs,
    )
    pieces = subdivide_polygons(ref, max_vertices=max_vertices)
    pieces = pieces[~pieces.is_empty & pieces.notna()]
    geoms = shapely.make_valid(entities.values)
    i_e, i_p = shapely.STRtree(pieces.values).query(geoms, predicate='intersects')
    if len(i_e) == 0:
        return _out(empty_pairs)
    shared = shapely.intersection(geoms[i_e], pieces.values[i_p])
    area = shapely.area(shared)
    pairs = (
        pd.DataFrame(
            {
                'entity': entities.index.to_numpy()[i_e],
                'ref': pieces.index.to_numpy()[i_p],
                'area': area,
            }
        )
        .groupby(['entity', 'ref'], sort=False)['area']
        .sum()
        .reset_index()
    )
    pairs = pairs[pairs['area'] > 0]
    covered = pairs.groupby('entity')['area'].sum()
    if dissolve:
        covered = _dissolved_cover(
            covered, pairs, entities.index.to_numpy()[i_e], shared
        )
    share.loc[covered.index] = (covered / own.reindex(covered.index)).clip(upper=1)
    # Largest overlap first; a tie goes to the smaller reference id so
    # that a rerun picks the same polygon.
    top = pairs.sort_values(['entity', 'area', 'ref'], ascending=[True, False, True])
    top = top.drop_duplicates('entity').set_index('entity')
    dominant.loc[top.index] = top['ref'].to_numpy()
    dominant_share.loc[top.index] = (top['area'] / own.reindex(top.index)).clip(upper=1)
    return _out(pairs)


def yearly_shares(
    pairs: pd.DataFrame,
    own: pd.Series,
    ref_years: pd.Series,
    years: range,
) -> pd.DataFrame:
    """Covered share per entity and year, counting references by their year.

    For a layer of areas each established in a known year (a protected
    area's declaration, a reserve's constitution): the share of each
    entity covered, in year *y*, by the areas established in *y* or
    earlier. Areas without a year are left out of every year, so a
    share never counts an area before its date is known.

    Parameters
    ----------
    pairs : pandas.DataFrame
        Columns entity, ref, area, from `overlay_shares(...,
        return_pairs=True)`.
    own : pandas.Series
        Each entity's own area, indexed by entity id.
    ref_years : pandas.Series
        Year each reference polygon was established, indexed by its id.
    years : range
        Years to write.

    Returns
    -------
    pandas.DataFrame
        One column per year (named by the year), indexed like *own*;
        0.0 where no dated area covers the entity by then.
    """
    out = pd.DataFrame(0.0, index=own.index, columns=list(years))
    if pairs.empty:
        return out
    dated = pairs.assign(year=pairs['ref'].map(ref_years)).dropna(subset=['year'])
    for year in years:
        covered = dated.loc[dated['year'] <= year].groupby('entity')['area'].sum()
        if len(covered):
            out.loc[covered.index, year] = (
                (covered / own.reindex(covered.index))
                .clip(upper=1)
                .fillna(0.0)
                .to_numpy()
            )
    return out


def _nearby_reference(state: EnrichState, reference_recipe_id: str, where: dict | None):
    """The spine's polygons and the reference polygons near them.

    Returns
    -------
    (entities, nearby) or None
        Entities with a geometry and the reference polygons that meet
        the spine's bounding box (restricted by *where*), both in the
        spine's UTM zone; None where the reference has no saved layer
        for the unit processed.
    """
    reference_recipe = get_recipe_by_id(reference_recipe_id)
    spine = state.spine
    ref_admin = _reference_admin_id(reference_recipe, AdminId(str(state.admin_id)))
    reference = (
        _load_reference(reference_recipe_id, str(ref_admin)) if ref_admin else None
    )
    if reference is None:
        if state.verbose:
            print(f'  no {reference_recipe_id} for {state.admin_id}; all missing.')
        return None

    entities = gpd.GeoSeries(spine.geometry, crs=spine.crs)
    entities = entities[~entities.is_empty & entities.notna()]
    crs = entities.estimate_utm_crs()
    entities = entities.to_crs(crs)
    bounds = gpd.GeoSeries([shapely.box(*entities.total_bounds)], crs=crs)
    window = bounds.to_crs(reference.crs).iloc[0]
    nearby = reference.iloc[
        reference.sindex.query(window, predicate='intersects')
    ].to_crs(crs)
    if where:
        if where['column'] not in nearby.columns:
            raise ValueError(
                f"overlay_reference_polygons: 'where' column {where['column']!r} "
                f'is not in {reference_recipe_id}.'
            )
        nearby = nearby[nearby[where['column']].isin(list(where['values']))]
    if state.timer:
        state.timer.mark('load reference polygons')
    return entities, nearby


@_register('overlay_reference_polygons')
def overlay_reference_polygons(
    state: EnrichState,
    reference_recipe_id: str,
    share_column: str,
    columns: dict[str, str] | None = None,
    id_column: str | None = None,
    suffix: str | None = None,
    withhold: dict | None = None,
    max_vertices: int = 256,
    where: dict | None = None,
    dissolve: bool = False,
    flag_column: str | None = None,
    min_share: float | None = None,
    year_column: str | None = None,
    year_range: list[int] | None = None,
    year_share_column: str | None = None,
) -> EnrichState:
    """Write covered share and dominant-polygon attributes for each entity.

    Parameters
    ----------
    state : EnrichState
        The recipe must set ``spine_geom: true``.
    reference_recipe_id : str
        Polygon dataset recipe. Read at its own save level, the unit
        that holds the admin unit processed (a state layer for a town).
        An admin unit outside the reference's scope, or with no saved
        reference, gets the columns written all-missing (the share
        too), so curate's merge finds them and leaves its values empty.
    share_column : str
        Name of the covered-share column (before *suffix*).
    columns : dict, optional
        ``{reference column: evidence column}`` copied from the dominant
        reference polygon. Columns absent from the reference are
        written all-missing.
    id_column : str, optional
        Evidence column receiving the dominant polygon's own index
        label (its id in the source).
    suffix : str, optional
        Appended to every evidence column; defaults to ``_`` plus the
        reference recipe's source id (``_massgis``).
    withhold : dict, optional
        ``{column, values, columns}``: on reference polygons whose
        *column* is one of *values*, the listed evidence columns stay
        missing. For a label that may name a person on private land (a
        site named after its owner); the share and the other columns
        are still written.
    max_vertices : int
        Passed to :func:`overlay_shares`.
    where : dict, optional
        ``{column, values}``: overlay only the reference polygons whose
        *column* is one of *values* (fee land held by a public owner,
        say). The dominant polygon is chosen among those too.
    dissolve : bool
        Passed to :func:`overlay_shares`; set it for a reference whose
        polygons overlap one another.
    flag_column : str, optional
        Boolean evidence column, true where the share is at least
        *min_share*. Missing where the reference does not cover the
        admin unit, like the share.
    min_share : float, optional
        Threshold for *flag_column*, required with it. The recipe
        states why its value fits its layer.
    year_column, year_range, year_share_column : optional
        For a layer whose polygons each carry the year they took effect
        (a declaration or constitution year in *year_column*): also
        write, for every year from ``year_range[0]`` to
        ``year_range[1]`` (not ``years``, which the enricher unrolls
        into one step per year), the
        share covered by the polygons in effect by then
        (:func:`yearly_shares`), under *year_share_column* with
        ``{year}`` replaced (no *suffix* is added; name the source in
        the template, as in ``protected_share_pnn_{year}``). Polygons
        without a year count in no year.

    Returns
    -------
    EnrichState
        With the share, flag, id and attribute evidence columns added.
    """
    columns = dict(columns or {})
    if flag_column and min_share is None:
        raise ValueError("overlay_reference_polygons: 'flag_column' needs 'min_share'.")
    spine = state.spine
    if 'geometry' not in getattr(spine, 'columns', ()):
        raise ValueError(
            "overlay_reference_polygons needs spine geometry; set 'spine_geom: true'."
        )
    reference_recipe = get_recipe_by_id(reference_recipe_id)
    if suffix is None:
        dataset = reference_recipe.get('dataset') or reference_recipe.get('entity')
        suffix = f'_{dataset.source.source_id}'
    outputs = [
        share_column,
        *([flag_column] if flag_column else []),
        *([id_column] if id_column else []),
        *columns.values(),
    ]
    evidence = pd.DataFrame(index=spine.index, columns=outputs, dtype=object)
    if year_column and not (year_range and year_share_column):
        raise ValueError('year_column needs year_range and year_share_column.')
    years = range(year_range[0], year_range[1] + 1) if year_column else range(0)
    annual = pd.DataFrame(np.nan, index=spine.index, columns=list(years))

    def _finish():
        evidence[share_column] = pd.to_numeric(evidence[share_column], errors='coerce')
        if flag_column:
            share = evidence[share_column]
            evidence[flag_column] = share.ge(min_share).astype('boolean')
            evidence.loc[share.isna(), flag_column] = pd.NA
        for column in outputs:
            state.evidence[f'{column}{suffix}'] = evidence[column].reindex(
                state.evidence.index
            )
        if len(years):
            # One concat, not one insert per year: 28 years of six layers
            # inserted one by one fragment the evidence frame.
            named = annual.rename(columns=lambda y: year_share_column.format(year=y))
            state.evidence = pd.concat(
                [
                    state.evidence.drop(columns=named.columns, errors='ignore'),
                    named.reindex(state.evidence.index),
                ],
                axis=1,
            )
        return state

    found = _nearby_reference(state, reference_recipe_id, where)
    if found is None:
        return _finish()
    entities, nearby = found

    share, dominant, _, pairs, own = overlay_shares(
        entities,
        nearby,
        max_vertices=max_vertices,
        dissolve=dissolve,
        return_pairs=True,
    )
    evidence[share_column] = share.reindex(evidence.index)
    if year_column:
        ref_years = (
            pd.to_numeric(nearby[year_column], errors='coerce')
            if year_column in nearby.columns
            else pd.Series(np.nan, index=nearby.index)
        )
        per_year = yearly_shares(pairs, own, ref_years, years)
        annual.loc[per_year.index, :] = per_year.to_numpy()
    has = dominant.notna()
    hit = dominant[has]
    if id_column:
        # As text, as the registry types an id: an integer row id
        # would otherwise turn float wherever an entity has none.
        evidence.loc[hit.index, id_column] = hit.astype(str).to_numpy()
    withheld = pd.Series(False, index=hit.index)
    if withhold:
        gate = withhold['column']
        if gate in nearby.columns:
            flagged = nearby[gate].isin(list(withhold['values']))
            withheld = hit.map(flagged).fillna(False).astype(bool)
    for ref_col, out_col in columns.items():
        if ref_col not in nearby.columns:
            continue
        values = hit.map(nearby[ref_col])
        if withhold and out_col in (withhold.get('columns') or []):
            values = values.mask(withheld)
        evidence.loc[hit.index, out_col] = values.to_numpy()
    if state.timer:
        state.timer.mark('overlay reference polygons')
    if state.verbose:
        print(
            f'  {int(share.gt(0).sum()):,d} of {len(evidence):,d} entities '
            f'overlap {reference_recipe_id}.'
        )
    return _finish()


def class_shares(
    pairs: pd.DataFrame,
    own: pd.Series,
    ref_classes: pd.Series,
    shares: dict[str, list],
    share_of: str = 'entity',
) -> pd.DataFrame:
    """Share of each entity's area in each group of reference classes.

    Parameters
    ----------
    pairs : pandas.DataFrame
        Columns entity, ref, area, from `overlay_shares(...,
        return_pairs=True)`.
    own : pandas.Series
        Each entity's own area, indexed by entity id.
    ref_classes : pandas.Series
        Class of each reference polygon, indexed by its id.
    shares : dict
        `{column: [class values]}`.
    share_of : {'entity', 'covered'}
        The denominator: the entity's whole area, or the part of it
        that reference polygons of any class cover.

    Returns
    -------
    pandas.DataFrame
        One column per key of *shares*, indexed like *own*: missing for
        an entity no reference polygon touches, 0.0 for a group it
        does not touch, capped at 1.
    """
    if share_of not in ('entity', 'covered'):
        raise ValueError(f"share_of must be 'entity' or 'covered', not {share_of!r}.")
    out = pd.DataFrame(np.nan, index=own.index, columns=list(shares))
    if pairs.empty:
        return out
    covered = pairs.groupby('entity')['area'].sum()
    base = covered if share_of == 'covered' else own.reindex(covered.index)
    classes = pairs['ref'].map(ref_classes)
    for column, values in shares.items():
        area = pairs.loc[classes.isin(list(values))].groupby('entity')['area'].sum()
        area = area.reindex(covered.index, fill_value=0.0)
        out.loc[covered.index, column] = (area / base).clip(upper=1).to_numpy()
    return out


@_register(
    'measure_polygon_class_shares',
    reads=['geometry'],
    writes=['{shares:keys}'],
)
def measure_polygon_class_shares(
    state: EnrichState,
    reference_recipe_id: str,
    class_column: str,
    shares: dict[str, list],
    share_of: str = 'entity',
    no_share_classes: list | None = None,
    max_vertices: int = 256,
) -> EnrichState:
    """Write the share of each entity's area in classes of a polygon layer.

    For a classified layer that covers the ground without gaps and
    without overlaps (soil map units, zoning districts): one overlay of
    the spine with the layer, then one column per group of classes the
    recipe names. It is the polygon counterpart of
    `measure_class_shares`, which reads a classified raster.

    Why not `overlay_reference_polygons` with `where`, once per group:
    that step writes 0 for an entity the selected polygons do not
    touch, and with the layer cut down to one class it cannot tell an
    entity the layer does not reach (no value) from one it covers with
    another class (0). It would also overlay the spine once per group.

    Parameters
    ----------
    state : EnrichState
        The recipe must set `spine_geom: true`.
    reference_recipe_id : str
        Polygon dataset recipe, read at its own save level (the unit
        that holds the admin unit processed).
    class_column : str
        Reference column holding each polygon's class.
    shares : dict
        `{evidence column: [class values]}`. A class may be listed
        under several columns; a class listed under none counts toward
        no column and, with `share_of: covered`, toward the
        denominator.
    share_of : {'entity', 'covered'}
        `entity` (default): the area in the group over the entity's
        whole area. `covered`: over the part of the entity the layer
        covers with any class, missing or not, which leaves out land
        the layer does not reach.
    no_share_classes : list, optional
        Class values the recipe states count toward no column. When
        given, the lists are closed: a class value in the unit's layer
        that is neither here nor under *shares* raises, so a value the
        source adds later cannot count as 0 unnoticed. A missing class
        needs no entry. Without it, an unlisted class counts toward no
        column silently.
    max_vertices : int
        Passed to `overlay_shares`.

    Returns
    -------
    EnrichState
        With the columns of *shares* added: missing for an entity
        without geometry or with no polygon of the layer under it, and
        for every entity where the reference has no saved layer for
        the unit processed; 0.0 for a group the entity does not touch.
        Overlaps between reference polygons are summed and the share
        capped at 1.
    """
    spine = state.spine
    if 'geometry' not in getattr(spine, 'columns', ()):
        raise ValueError(
            "measure_polygon_class_shares needs spine geometry; set 'spine_geom: true'."
        )
    if share_of not in ('entity', 'covered'):
        raise ValueError(f"share_of must be 'entity' or 'covered', not {share_of!r}.")
    values = pd.DataFrame(np.nan, index=spine.index, columns=list(shares))
    found = _nearby_reference(state, reference_recipe_id, None)
    if found is not None:
        entities, nearby = found
        if class_column not in nearby.columns:
            raise ValueError(
                f'measure_polygon_class_shares: column {class_column!r} is not '
                f'in {reference_recipe_id}.'
            )
        if no_share_classes is not None:
            listed = set(no_share_classes).union(*shares.values())
            unlisted = sorted(set(nearby[class_column].dropna().unique()) - listed)
            if unlisted:
                raise ValueError(
                    f'measure_polygon_class_shares: {reference_recipe_id} holds '
                    f'{class_column} values the recipe lists neither under '
                    f"'shares' nor under 'no_share_classes': {unlisted}. Add "
                    'each to the list it belongs to.'
                )
        # The layer's own index is not used: a unit's file gathered
        # from several download partitions can repeat a label.
        nearby = nearby.reset_index(drop=True)
        *_, pairs, own = overlay_shares(
            entities, nearby, max_vertices=max_vertices, return_pairs=True
        )
        measured = class_shares(
            pairs, own, nearby[class_column].astype(object), shares, share_of
        )
        values.loc[measured.index, :] = measured.to_numpy()
        if state.timer:
            state.timer.mark('overlay reference polygons')
        if state.verbose:
            n = int(measured.notna().any(axis=1).sum())
            print(
                f'  {n:,d} of {len(values):,d} entities lie on {reference_recipe_id}.'
            )
    for column in shares:
        state.evidence[column] = values[column].reindex(state.evidence.index)
    return state


@_register('measure_share_in_effect', reads=['geometry'], writes=['{column}'])
def measure_share_in_effect(
    state: EnrichState,
    reference_recipe_id: str,
    column: str,
    year_column: str,
    year: int,
    where: dict | None = None,
    max_vertices: int = 256,
) -> EnrichState:
    """Write the share of each entity covered by areas in effect in *year*.

    The series form of the annual shares of
    `overlay_reference_polygons` (*year_column*, *year_range*,
    *year_share_column*): one column without a year, one call per
    period, for a recipe with `series: true`, whose loop passes *year*.
    The values are the same: the share of the entity covered, at the
    end of *year*, by the reference polygons that took effect in *year*
    or earlier (`yearly_shares`), summed over polygons and capped at 1;
    a polygon without a year counts in no year; an entity is missing
    where the reference has no layer for the unit processed.

    Why a step of its own rather than a `year` on
    `overlay_reference_polygons`: that step also writes the static
    share, the dominant polygon and its attributes, which describe the
    layer as published, not a period, and a series table has no place
    for them. The static columns stay with a wide recipe.

    The intersections of the spine with the reference are computed
    once per unit and kept in `EnrichState.grid_cache`, so a further
    period is one group-by over the intersection areas. Each entity's
    share depends on its own polygon only.

    Parameters
    ----------
    state : EnrichState
        The recipe must set `spine_geom: true`.
    reference_recipe_id : str
        Polygon dataset recipe, read at its own save level.
    column : str
        Evidence column of the share, without a year.
    year_column : str
        Reference column with the year each polygon took effect.
    year : int
        The period, its end year.
    where : dict, optional
        `{column, values}`: overlay only the reference polygons whose
        *column* is one of *values*.
    max_vertices : int
        Passed to `overlay_shares`.

    Returns
    -------
    EnrichState
        With *column* added.
    """
    spine = state.spine
    if 'geometry' not in getattr(spine, 'columns', ()):
        raise ValueError(
            "measure_share_in_effect needs spine geometry; set 'spine_geom: true'."
        )
    key = (
        'measure_share_in_effect',
        reference_recipe_id,
        year_column,
        repr(where),
        max_vertices,
    )
    cached = state.grid_cache.get(key)
    if cached is None:
        found = _nearby_reference(state, reference_recipe_id, where)
        if found is None:
            cached = None, None, None
        else:
            entities, nearby = found
            *_, pairs, own = overlay_shares(
                entities, nearby, max_vertices=max_vertices, return_pairs=True
            )
            ref_years = (
                pd.to_numeric(nearby[year_column], errors='coerce')
                if year_column in nearby.columns
                else pd.Series(np.nan, index=nearby.index)
            )
            cached = pairs, own, ref_years
            if state.timer:
                state.timer.mark('overlay reference polygons')
        state.grid_cache[key] = cached
    pairs, own, ref_years = cached
    values = pd.Series(np.nan, index=spine.index)
    if pairs is not None:
        shares = yearly_shares(pairs, own, ref_years, range(int(year), int(year) + 1))
        values.loc[shares.index] = shares.iloc[:, 0].to_numpy()
    state.evidence[column] = values.reindex(state.evidence.index)
    return state
