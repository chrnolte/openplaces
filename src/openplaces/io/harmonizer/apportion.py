"""Shared apportionment of reference-polygon values across an n:m link.

Single implementation of "spread a reference polygon's values (e.g. a
parcel's improvement value) across the spine entities overlapping it",
following Lochhead et al. (2026, Table 4). Used by both pipeline stages:

- harmonize: :func:`~openplaces.io.harmonizer.attributes.add_source_evidence`
  feeds it the in-memory identity overlay;
- curate: the ``split_curated_values`` step feeds it the link sidecar
  persisted by the harmonize overlay (``save_link: true``), joined to the
  *curated* reference entity's values.

Keeping the two stages on one code path guarantees the apportionment
semantics (overlap-area shares, dwelling-linked suppression, primary-only
columns, secondary handling) can never drift between them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from openplaces.io.harmonizer.dominant_parcel import dominant_overlaps, tie_breakers

__all__ = [
    'APPORTIONED_VALUE_COLUMNS',
    'PROPORTIONAL_SPLIT_COLUMNS',
    'WHOLE_VALUE_COLUMNS',
    'NegativeReferenceValueError',
    'ValueOverAllocationError',
    'SECONDARY_PAIR_SEP',
    'apportion_reference_values',
    'secondary_pairs_from',
]

#: Separator of the parcel ids in a ``{entity}_id_secondary`` column
#: (classify_footprint_priority), the same as in ``parcel_id_all``.
SECONDARY_PAIR_SEP = '|'


def secondary_pairs_from(column: pd.Series | None) -> set[tuple]:
    """The (spine id, parcel id) pairs a ``{entity}_id_secondary`` column lists.

    Parameters
    ----------
    column : pandas.Series or None
        Indexed by spine id; each value the parcel ids on which that
        entity is secondary, joined by `SECONDARY_PAIR_SEP`, or missing.

    Returns
    -------
    set of tuple
        Empty where *column* is None or holds no ids.
    """
    if column is None:
        return set()
    listed = column.dropna().astype(str)
    listed = listed[listed != '']
    return {
        (spine_id, parcel_id)
        for spine_id, ids in listed.items()
        for parcel_id in ids.split(SECONDARY_PAIR_SEP)
        if parcel_id
    }


# Reference columns this module knows how to apportion; anything else is the
# caller's business (e.g. the registry-driven generic aggregation in
# add_source_evidence).
#
# The value columns come in two bases (ruling M40b): the market basis
# and the basis as taxed (`_assessed`). Each column is split from its
# own reference column only, so an assessed figure never reaches a
# market column or the reverse. A roll that states assessed values
# alone thus gives its entities assessed shares and no market ones.
APPORTIONED_VALUE_COLUMNS = (
    'improvement_value_market',
    'n_dwellings',
    'year_built',
    'land_value_market',
    'total_value_market',
    'address',
    'land_value_market_imputed',
    'improvement_value_market_imputed',
    'improvement_value_assessed',
    'land_value_assessed',
    'total_value_assessed',
)

# Columns sharing improvement_value_market's overlap-fraction, secondary-masked,
# dwelling-suppressed treatment (as opposed to land_value_market's whole-value-on-
# principal-entity-only special case below). A shared tuple/loop means the
# equal_area_ref_ids exemption and improvement_value_market_imputed both apply
# uniformly, with no duplicated logic: improvement_value_market_imputed always
# receives the exact same per-entity relative shares improvement_value_market itself
# resolves to.
#
# improvement_value_assessed is the same improvement value stated on
# the basis as taxed, so it takes the same shares as its market
# sibling, in a column of its own.
PROPORTIONAL_SPLIT_COLUMNS = (
    'improvement_value_market',
    'improvement_value_market_imputed',
    'improvement_value_assessed',
)

# Columns sharing land_value_market's whole-value-on-principal-entity-only treatment
# (as opposed to PROPORTIONAL_SPLIT_COLUMNS above). land_value_market_imputed is
# conceptually "land_value_market, gap-filled" -- the same whole-parcel-value concept,
# just with the source's own value passed through where present and a learned
# estimate substituted only where it was genuinely missing -- so it gets the
# identical apportionment treatment, not the area-proportional one meant for
# improvement/structure values.
# total_value_market joins them rather than the proportional split: it is
# land + structures, so spreading it across every footprint would divide the
# land half by building geometry, and a parcel's total is in any case a
# single figure the assessor wrote once.
# "Whole" here means whole *per parcel*, not whole per building: the value
# goes to the principal entities only, and where a parcel has several of
# them it is divided among them rather than repeated on each. Repeating it
# was the original reading, and it inflated regional sums by 1.23x-1.69x on
# the two shipped CHEER bundles, because multi-building parcels are
# disproportionately the high-value commercial tail.
# `_assert_not_over_allocated` enforces the distinction on every call.
# land_value_assessed and total_value_assessed are whole per parcel for
# the same reasons as their market siblings.
WHOLE_VALUE_COLUMNS = (
    'land_value_market',
    'land_value_market_imputed',
    'total_value_market',
    'land_value_assessed',
    'total_value_assessed',
)


def apportion_reference_values(
    pairs: pd.DataFrame,
    ref_values: pd.DataFrame,
    *,
    spine_id_col: str,
    ref_id_col: str = 'parcel_id',
    area_col: str = 'area_intersection_m2',
    priority: pd.Series | None = None,
    secondary_pairs: set | None = None,
    dwelling_linked_ids: set | None = None,
    volume_weight: pd.Series | None = None,
    equal_area_ref_ids: set | None = None,
    ref_built_area: pd.Series | None = None,
    built_area_min_coverage: float = 0.2,
    tie_improvement_value: pd.Series | None = None,
    tie_ref_area: pd.Series | None = None,
    year_built_rule: str = 'mean',
) -> pd.DataFrame:
    """Apportion reference values to spine entities over an n:m link.

    Each value column is split from the reference column of the same
    name only, so the two bases (ruling M40b) stay apart: a market
    column is filled from market values alone and an `_assessed` column
    from assessed values alone. A reference stating assessed values only
    gives its entities assessed shares and leaves their market columns
    missing. The tie between equal overlaps is broken by the market
    improvement value, which ranks the references and is not written.

    Column semantics (only columns present in *ref_values* are produced):

    - ``improvement_value_market``, ``improvement_value_market_imputed``,
      ``improvement_value_assessed``
      (:data:`PROPORTIONAL_SPLIT_COLUMNS`): each multiplied by every pair's
      within-reference overlap fraction and summed per spine entity
      (missing, not 0, where every linked reference lacks the value);
      missing (not 0) on entities whose *priority* is ``'secondary'``,
      whose share the reference's other entities receive in proportion to theirs (a
      reference whose entities are all secondary stays unallocated). A
      reference id in *equal_area_ref_ids* is exempt from both the
      dwelling-linked suppression below and this secondary rule, so
      every one of its linked entities keeps its computed area share;
      see *equal_area_ref_ids*.
    - ``n_dwellings``: 0 on ``'secondary'`` entities (an accessory
      structure contains no dwellings), whose share the reference's other
      entities receive; fraction-split and summed. Unaffected by
      *equal_area_ref_ids*.
    - ``year_built``: 0 treated as missing, reduced over the entity's
      linked references by *year_built_rule* (unweighted).
    - ``land_value_market``, ``land_value_market_imputed``,
      ``total_value_market``, ``land_value_assessed``,
      ``total_value_assessed``
      (:data:`WHOLE_VALUE_COLUMNS`): the dominant (largest-overlap)
      reference's value, kept only on principal entities
      (``priority == 'primary'`` when *priority* is given, else entities
      that are the sole spine entity on their dominant reference) and
      suppressed for entities affected by the dwelling-linked rule below.
      A reference with one qualifying entity gives it the whole value; a
      reference with several **divides** the value among them by overlap
      area (equally, if none has a recorded area), because a parcel's
      assessed value is one figure and must never be repeated per
      building. When *priority* is given, a reference that no principal
      entity draws from (it is no entity's dominant reference, or only
      secondary or suppressed entities hold it as theirs) divides its
      value the same way among its own linked entities that are neither
      secondary nor suppressed on it, so an outline over a townhome row
      takes every lot's land, not only its largest lot's. A reference
      whose linked entities are all secondary keeps its value unallocated,
      and so does every such reference without *priority*. Unaffected by
      *equal_area_ref_ids*.
    - ``address``: the dominant reference's value, unrestricted.

    Parameters
    ----------
    pairs : pandas.DataFrame
        One row per (spine entity, reference) link, with columns
        *spine_id_col*, *ref_id_col*, and *area_col*. Rows with a missing
        reference id are ignored.
    ref_values : pandas.DataFrame
        Reference values indexed by *ref_id_col*. Only columns from
        ``APPORTIONED_VALUE_COLUMNS`` are consumed.
    spine_id_col : str
        Name of the spine-entity id column in *pairs*.
    ref_id_col : str, optional
        Name of the reference id column in *pairs* (default ``parcel_id``).
    area_col : str, optional
        Overlap-area column in *pairs* used for fractions and dominance.
    priority : pandas.Series, optional
        ``priority_on_parcel``-style role per spine id (``'primary'`` /
        ``'secondary'`` / ``'unknown'``). Drives the secondary and
        principal-only rules above.
    secondary_pairs : set of tuple, optional
        (spine id, reference id) pairs on which the entity is secondary
        although its *priority* is not, a building primary on its own
        lot that reaches onto a lot where another building holds the
        role (`secondary_pairs_from`). Such a pair takes the secondary
        rule of the proportional columns and of ``n_dwellings``, and is
        excluded from the whole-value fallback, on that reference only.
    dwelling_linked_ids : set, optional
        Spine ids with dwelling-point evidence. Within references where at
        least one linked entity has such evidence, entities without it get a
        zero share (fractions renormalize over the rest) and their
        ``land_value_market`` is suppressed (Lochhead et al. 2026, Table 4,
        Cases 1–2 vs. Case 3). An entity whose *priority* is
        ``'primary'`` is never suppressed: the priority step keeps a
        large building primary beside a dwelling-point footprint on
        purpose, so that the value splits between them by area.
    volume_weight : pandas.Series, optional
        Story count per spine id; when given, fractions weight by
        ``area × max(n_stories, 1)`` instead of area alone, on each
        reference whose linked entities all have a story count. A
        reference with any entity of unknown height keeps the area
        split: weighting the known ones while the unknown count as one
        floor would hand a tower's value to its podium whenever the
        tower's height is the one missing.
    equal_area_ref_ids : set, optional
        Reference ids (e.g. non-residential parcels, which have no single
        dwelling to anchor a residential-style split to) whose
        :data:`PROPORTIONAL_SPLIT_COLUMNS` entities all keep their computed
        overlap-area share regardless of dwelling-linked or secondary status
        — every real structure on the reference (a warehouse plus its loading
        dock, a retail strip's several units) gets its area-proportional
        piece. Has no effect on ``n_dwellings``, ``year_built``, or
        :data:`WHOLE_VALUE_COLUMNS`.
    ref_built_area : pandas.Series, optional
        Building ground area in m2 that the reference's own record
        states (e.g. a roll's floor area over its story count), indexed
        by reference id. Where the overlap area of the reference's linked
        entities covers less than *built_area_min_coverage* of it, the
        :data:`PROPORTIONAL_SPLIT_COLUMNS` shares are scaled down by
        that coverage: the entities receive the share of the value their
        area holds, and the rest, which belongs to building area the
        spine does not map, is left unallocated. Missing values leave
        the shares unchanged.
    built_area_min_coverage : float, optional
        Coverage below which *ref_built_area* scales the shares (default
        0.2). Floor area over story count is a rough ground area
        (basements, half stories and attics enter the floor area), so a
        moderate gap is noise; only a mapped area far below the stated
        one shows a building the spine lacks.
    tie_improvement_value, tie_ref_area : pandas.Series, optional
        Improvement value and area per reference id, read only to break
        a tie between two equal overlaps when choosing the dominant
        reference (`dominant_parcel.rank_overlaps`). Without
        *tie_improvement_value*, the improvement value of *ref_values* is
        read as `dominant_parcel.tie_breakers` reads it (market where
        stated, else assessed).
    year_built_rule : {'mean', 'min'}, optional
        How the years of an entity's several references combine. 'min'
        takes the earliest stated year, the rule the curate stage uses
        for a lot, an outline and a sale: a mean of 1925 and 1987 is a
        year no record states, and rounding it later makes it look like
        one. Default 'mean', the harmonize stage's rule, kept so no
        harmonized table changes before the ingest wave reviews it
        (plans/year-built-one-deciding-step.md).
        Measured 2026-12-09 on US: 95,549 building years change with 'min'.

    Raises
    ------
    ValueError
        On a *year_built_rule* other than 'mean' or 'min'.

    Returns
    -------
    pandas.DataFrame
        Indexed by spine id (only ids appearing in *pairs*), with one column
        per apportioned value.
    """
    if year_built_rule not in ('mean', 'min'):
        raise ValueError(
            f"year_built_rule is 'mean' or 'min'; got {year_built_rule!r}."
        )
    value_cols = [c for c in APPORTIONED_VALUE_COLUMNS if c in ref_values.columns]
    empty = pd.DataFrame(index=pd.Index([], name=spine_id_col))
    if not value_cols:
        return empty

    pairs = (
        pairs[[spine_id_col, ref_id_col, area_col]]
        .dropna(subset=[ref_id_col])
        .reset_index(drop=True)
    )
    if pairs.empty:
        return empty

    spine_ids = pairs[spine_id_col]
    ref_ids = pairs[ref_id_col]

    weight = pd.to_numeric(pairs[area_col], errors='coerce').astype(float)
    if volume_weight is not None:
        stories = pd.Series(
            pd.to_numeric(volume_weight.reindex(spine_ids), errors='coerce').to_numpy(),
            index=pairs.index,
        )
        all_known = stories.notna().groupby(ref_ids.to_numpy()).transform('all')
        n_eff = stories.where(all_known, 1.0).fillna(1.0).clip(lower=1.0)
        weight = weight * n_eff.to_numpy()
    fraction = weight / weight.groupby(ref_ids).transform('sum')

    def _zero_and_renormalize(base: pd.Series, mask: pd.Series) -> pd.Series:
        if not mask.any():
            return base
        adjusted = base.mask(mask, 0.0)
        adjusted_sum = adjusted.groupby(ref_ids).transform('sum')
        return (adjusted / adjusted_sum.replace(0, np.nan)).fillna(0.0)

    suppressed_ids: set = set()
    suppress = pd.Series(False, index=pairs.index)
    if dwelling_linked_ids:
        has_dwelling = spine_ids.isin(dwelling_linked_ids)
        ref_has_dwelling = has_dwelling.groupby(ref_ids).transform('any')
        suppress = ref_has_dwelling & ~has_dwelling
        if priority is not None:
            # classify_footprint_priority keeps a parcel's largest
            # building primary beside a smaller dwelling-point footprint
            # (dwelling_override_ratio), so that the value splits by
            # area. Suppressing it here undid that choice and handed
            # the whole value to the dwelling-point footprint, which can
            # be a shed or a stair tower.
            suppress = (
                suppress
                & ~priority.reindex(spine_ids).eq('primary').fillna(False).to_numpy()
            )
        if suppress.any():
            suppressed_ids = set(spine_ids[suppress])

    # n_dwellings/land_value_market keep the plain dwelling-linked suppression,
    # unaffected by equal_area_ref_ids (see docstring).
    fraction_suppressed = _zero_and_renormalize(fraction, suppress)

    # PROPORTIONAL_SPLIT_COLUMNS get the equal_area_ref_ids-exempted variant:
    # a pair whose reference is in equal_area_ref_ids is never suppressed,
    # regardless of dwelling-linked status.
    equal_area_pair = (
        ref_ids.isin(equal_area_ref_ids)
        if equal_area_ref_ids
        else pd.Series(False, index=pairs.index)
    )
    fraction_proportional = _zero_and_renormalize(fraction, suppress & ~equal_area_pair)
    equal_area_spine_ids = (
        set(spine_ids[equal_area_pair]) if equal_area_ref_ids else set()
    )
    if priority is not None:
        is_secondary_pair = (
            priority.reindex(spine_ids).eq('secondary').fillna(False).to_numpy()
        )
    else:
        is_secondary_pair = np.zeros(len(pairs), dtype=bool)
    if secondary_pairs:
        listed = pd.MultiIndex.from_arrays(
            [spine_ids.astype(str), ref_ids.astype(str)]
        ).isin([(str(s), str(r)) for s, r in secondary_pairs])
        is_secondary_pair = is_secondary_pair | listed
    # An entity exempt by equal_area_ref_ids keeps its share on every
    # reference it touches, as the per-entity mask below always did.
    secondary_pair = pd.Series(
        is_secondary_pair & ~spine_ids.isin(equal_area_spine_ids).to_numpy(),
        index=pairs.index,
    )
    scale = None
    if ref_built_area is not None:
        # The split above divides a reference's value among the entities
        # the spine maps on it, so a building the footprint layer lacks
        # (newer than the layer, or dropped from it) passes its value to
        # whatever small structure is mapped beside it: a kiosk, a stair
        # tower. The reference's own record states how much building
        # ground area it holds; where the mapped overlap covers only a
        # small part of it, each entity keeps the share its area holds
        # of the stated area, and the unmapped rest stays unallocated
        # (the conservation check accepts under-allocation by design).
        #
        # Measured 2026-10-15 on US-MA-BOS: of 82,469 parcels with an
        # original floor area, story count and a mapped footprint,
        # 59,696 have a coverage of 0.75-1.5 and 85 below 0.2; scaling
        # at any shortfall (no threshold) changed 30,581 footprints and
        # cut the total by 11%, which is roll noise, not missing
        # buildings.
        area = pd.to_numeric(pairs[area_col], errors='coerce').astype(float)
        mapped = area.where(fraction_proportional > 0, 0.0)
        mapped_per_ref = mapped.groupby(ref_ids).transform('sum')
        stated = pd.to_numeric(
            ref_built_area.reindex(ref_ids), errors='coerce'
        ).to_numpy()
        coverage = mapped_per_ref / stated
        scale = coverage.where(coverage < built_area_min_coverage, 1.0)
    # A secondary structure (a garage, a shed) holds none of the
    # reference's improvement value, so its share passes to the other
    # entities on the reference. Masking the secondary's sum alone, as
    # until 2026-10-17, left that share unallocated: a $1,000 lot with a
    # 150 m2 house and a 50 m2 garage gave the house $750. The built-area
    # coverage above is measured before this step, so a garage still
    # counts as mapped building area against the stated figure. A
    # reference whose entities are all secondary keeps its value
    # unallocated, since no entity on it can hold it.
    fraction_proportional = _zero_and_renormalize(fraction_proportional, secondary_pair)
    if scale is not None:
        fraction_proportional = fraction_proportional * scale.fillna(1.0)

    attrs = pairs.join(ref_values[value_cols], on=ref_id_col)

    out: dict[str, pd.Series] = {}

    for col in PROPORTIONAL_SPLIT_COLUMNS:
        if col not in value_cols:
            continue
        split = (attrs[col] * fraction_proportional).round(2)
        # min_count=1: an entity whose linked references all lack the
        # value stays missing. A plain sum wrote 0, which a page prints
        # as "$0" for a building nothing records a value for.
        summed = split.groupby(spine_ids).sum(min_count=1)
        if priority is not None:
            secondary = priority.reindex(summed.index).eq('secondary').fillna(False)
            if equal_area_spine_ids:
                secondary = secondary & ~summed.index.isin(equal_area_spine_ids)
            summed = summed.mask(secondary)
        out[col] = summed

    if 'n_dwellings' in value_cols:
        # Same rule as the improvement value: an accessory structure
        # holds no dwelling, and its share goes to the reference's other
        # entities rather than nowhere. Unlike the value, no entity is
        # exempt by equal_area_ref_ids.
        fraction_dwellings = _zero_and_renormalize(
            fraction_suppressed,
            pd.Series(is_secondary_pair, index=pairs.index),
        )
        out['n_dwellings'] = (
            (attrs['n_dwellings'] * fraction_dwellings)
            .round(2)
            .groupby(spine_ids)
            .sum(min_count=1)
        )

    if 'year_built' in value_cols:
        years = attrs['year_built'].replace(0, np.nan).groupby(spine_ids)
        out['year_built'] = getattr(years, year_built_rule)()

    dominant = None
    whole_allocations: dict[str, pd.DataFrame] = {}
    whole_value_cols = [c for c in WHOLE_VALUE_COLUMNS if c in value_cols]
    if whole_value_cols or 'address' in value_cols:
        if tie_improvement_value is None:
            # Market where the reference states it, else assessed.
            tie_improvement_value, _area = tie_breakers(ref_values)
        dominant = dominant_overlaps(
            attrs,
            spine_id_col=spine_id_col,
            ref_id_col=ref_id_col,
            area_col=area_col,
            improvement_value_market=tie_improvement_value,
            ref_area=tie_ref_area,
        ).set_index(spine_id_col)
        if 'address' in value_cols:
            out['address'] = dominant['address']
        if whole_value_cols:
            if priority is not None:
                is_principal = (
                    priority.reindex(dominant.index).eq('primary').fillna(False)
                )
            else:
                n_per_ref = attrs.groupby(ref_id_col)[spine_id_col].size()
                is_principal = (
                    n_per_ref.reindex(dominant[ref_id_col])
                    .eq(1)
                    .set_axis(dominant.index)
                )
            if suppressed_ids:
                is_principal = is_principal & ~dominant.index.isin(suppressed_ids)
            # A parcel may carry several principal structures (an apartment
            # complex, a school, a refinery), so "the value goes whole to the
            # principal entity" cannot mean "to each of them" -- that prints
            # the same dollar once per building and inflates every regional
            # sum. Where more than one entity qualifies, the parcel's value is
            # divided among them by overlap area, the same weight the
            # proportional columns use; where exactly one qualifies it still
            # receives the whole value, so the single-building case (the
            # overwhelming majority) is unchanged.
            share_weight = (
                pd.to_numeric(dominant[area_col], errors='coerce')
                .astype(float)
                .where(is_principal, 0.0)
                .clip(lower=0.0)
            )
            weight_per_ref = share_weight.groupby(dominant[ref_id_col]).transform('sum')
            share = share_weight / weight_per_ref.replace(0.0, np.nan)
            # Equal division is the fallback when a reference's qualifying
            # entities all have zero recorded overlap area, which a degenerate
            # or point-derived geometry can produce.
            n_principal = (
                is_principal.astype(float)
                .groupby(dominant[ref_id_col])
                .transform('sum')
            )
            share = share.where(
                weight_per_ref > 0, is_principal.astype(float) / n_principal
            )
            principal_ref = dominant[ref_id_col].where(is_principal)
            fallback = None
            if priority is not None:
                fallback = _fallback_shares(
                    pairs,
                    ref_ids=ref_ids,
                    area_col=area_col,
                    paid_refs=set(principal_ref.dropna()),
                    excluded=is_secondary_pair | suppress.to_numpy(),
                )
            for col in whole_value_cols:
                direct = (dominant[col] * share).where(is_principal)
                allocations = [
                    pd.DataFrame({ref_id_col: principal_ref, 'amount': direct}).dropna()
                ]
                if fallback is not None and len(fallback):
                    amount = attrs.loc[fallback.index, col] * fallback
                    indirect = amount.groupby(spine_ids[fallback.index]).sum(
                        min_count=1
                    )
                    direct = pd.concat([direct, indirect], axis=1).sum(
                        axis=1, min_count=1
                    )
                    allocations.append(
                        pd.DataFrame(
                            {
                                ref_id_col: ref_ids[fallback.index],
                                'amount': amount,
                            }
                        ).dropna()
                    )
                out[col] = direct
                whole_allocations[col] = pd.concat(allocations, ignore_index=True)

    result = pd.DataFrame(out)
    result.index.name = spine_id_col
    _assert_not_over_allocated(
        result,
        pairs=pairs,
        ref_values=ref_values,
        value_cols=value_cols,
        ref_id_col=ref_id_col,
        whole_allocations=whole_allocations,
    )
    return result


def _fallback_shares(
    pairs: pd.DataFrame,
    *,
    ref_ids: pd.Series,
    area_col: str,
    paid_refs: set,
    excluded: np.ndarray,
) -> pd.Series:
    """Shares of a whole value for references no principal entity drew.

    A whole value goes to the principal entities of the reference they
    overlap most. A reference that is no principal entity's largest
    overlap therefore passed nothing at all: the lots of a townhome row
    drawn as one outline, of which the outline names only the largest;
    the unit lots under a condominium cluster. Their improvement value,
    split over every link, did reach the outlines.

    Measured 2026-10-18 on US-NC-DUR: 17,516 parcels, $7.0B total, passed none.

    The fallback divides such a reference's value among its own linked
    entities by overlap area, leaving out secondary entities and those
    the dwelling-linked rule suppresses on it. It runs only for
    references nothing else drew from, so a lot that already pays its
    own house keeps paying it alone. Dropping dominance for every
    reference instead would hand part of a lot's land to a neighbor's
    outline reaching over the line.

    Measured 2026-10-19 on US-MA-SOM: 5 lots would lose 10 to 35% of their land.

    Returns
    -------
    pandas.Series
        Share per eligible pair, indexed like *pairs*; shares sum to 1
        per reference (equal division where no pair has a positive area).
    """
    eligible = ~ref_ids.isin(paid_refs).to_numpy() & ~excluded
    if not eligible.any():
        return pd.Series(dtype=float)
    refs = ref_ids[eligible]
    weight = (
        pd.to_numeric(pairs.loc[eligible, area_col], errors='coerce')
        .astype(float)
        .fillna(0.0)
        .clip(lower=0.0)
    )
    total = weight.groupby(refs).transform('sum')
    count = weight.groupby(refs).transform('size')
    return (weight / total.replace(0.0, np.nan)).where(total > 0, 1.0 / count)


class ValueOverAllocationError(AssertionError):
    """More value was handed to spine entities than the reference holds.

    Raised by :func:`apportion_reference_values` when a reference's value
    reaches its overlapping entities more than once -- the failure mode where
    a parcel with several principal buildings pays its assessed value to each
    of them, so the column looks right per building and over-counts in every
    sum. An `AssertionError` subclass because it reports a broken invariant
    in this module, not a bad argument from the caller.
    """


class NegativeReferenceValueError(AssertionError):
    """A linked reference holds a negative value for a money column.

    The conservation check assumes non-negative references: a negative
    share that lands on a masked entity leaves the allocated total while
    staying in the source total, which reads as over-allocation and sends
    a reader hunting for a duplicated link that does not exist. A negative
    assessed value is not a value; treat it as unknown upstream.
    """


def _assert_not_over_allocated(
    result: pd.DataFrame,
    *,
    pairs: pd.DataFrame,
    ref_values: pd.DataFrame,
    value_cols: list[str],
    ref_id_col: str,
    whole_allocations: dict[str, pd.DataFrame],
) -> None:
    """Fail if any reference's value was allocated more than once.

    The invariant every apportioned money column must satisfy: what the
    entities receive from a reference never exceeds what that reference
    holds. Under-allocation is legitimate and unchecked -- a parcel with no
    buildings, or one whose only buildings are secondary, and mapped
    outlines far short of the stated building area all leave value
    unassigned on purpose.

    Checked here, in the one function both the harmonize and the curate
    stage apportion through, so the guarantee covers every recipe and every
    dataset rather than one pipeline's configuration.

    Whole-value columns are checked per reference, which is exact: the
    apportionment records every (reference, amount) it hands out in
    *whole_allocations*, one row per principal entity's dominant
    reference and one per fallback pair, and the amounts must add up to
    the column in *result*. Proportional
    columns are checked on the total instead, because an entity sums shares
    from several references and no per-reference attribution survives into
    *result*; duplication still shows up there as a total above the sum of
    the references actually linked.

    Raises
    ------
    ValueOverAllocationError
        Naming the column, the worst-offending reference, and both amounts.
    """
    if result.empty:
        return

    linked_refs = pairs[ref_id_col].dropna().unique()
    available = ref_values.reindex(linked_refs)

    for col in value_cols:
        if col not in result.columns or col not in available.columns:
            continue
        if col == 'address' or col == 'year_built':
            continue  # not money, and not divided
        allocated = pd.to_numeric(result[col], errors='coerce')
        source = pd.to_numeric(available[col], errors='coerce')
        negative = source < 0
        if negative.any():
            raise NegativeReferenceValueError(
                f"'{col}': {int(negative.sum()):,} of "
                f'{int(source.notna().sum()):,} linked references hold a '
                f'negative value (min {source.min():,.2f}). A negative '
                'assessed value is not a value and the conservation check '
                'assumes non-negative references; treat it as unknown '
                "upstream (curate step 'null_out_of_range')."
            )
        if col in WHOLE_VALUE_COLUMNS and col in whole_allocations:
            pieces = whole_allocations[col]
            recorded = pieces['amount'].sum()
            if (
                abs(allocated.sum() - recorded)
                > 0.005 * len(pieces) + abs(recorded) * 1e-9
            ):
                raise ValueOverAllocationError(
                    f"'{col}': the entities hold {allocated.sum():,.2f} but the "
                    f'allocations recorded per reference sum to {recorded:,.2f}; '
                    'a value reached an entity outside the recorded split.'
                )
            grouped = pieces.groupby(ref_id_col)['amount']
            per_ref = grouped.sum()
            source_per_ref = source.reindex(per_ref.index)
            # Per-pair rounding can add at most half a cent per entity.
            tolerance = 0.005 * grouped.size() + source_per_ref.abs() * 1e-9
            excess = per_ref - source_per_ref - tolerance
            if (excess > 0).any():
                worst = excess.idxmax()
                raise ValueOverAllocationError(
                    f"'{col}' was over-allocated: reference {worst!r} holds "
                    f'{source_per_ref[worst]:,.2f} but {per_ref[worst]:,.2f} '
                    "was distributed to its entities. A reference's value "
                    'must be split among the entities that share it, never '
                    'repeated on each of them.'
                )
        else:
            total_allocated = allocated.sum()
            total_source = source.sum()
            tolerance = 0.005 * len(allocated) + abs(total_source) * 1e-9
            if total_allocated - total_source > tolerance:
                raise ValueOverAllocationError(
                    f"'{col}' was over-allocated: the linked references hold "
                    f'{total_source:,.2f} in total but {total_allocated:,.2f} '
                    'was distributed to spine entities.'
                )
