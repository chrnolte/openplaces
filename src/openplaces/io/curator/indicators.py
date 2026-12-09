"""Shared voting vocabulary and scoring cores for the curation steps.

A single predicate language reused by every step that tallies weighted
evidence toward a class (:func:`evaluate_indicator`), plus the two scoring
cores that consume it. Every classification in the curate stage resolves
through one of exactly two mechanisms, both living here:

- :func:`score_decisions` -- an *enumerated* vote: the recipe lists the
  candidate classes, each with its own weighted indicators, ``min_score``,
  and optional hard-veto ``require`` list.
- :func:`vote_dynamic_values` -- an *open-vocabulary* vote: the candidate
  classes are whatever values the evidence columns happen to hold, so they
  cannot be enumerated in the recipe; weight is pooled at an optional
  coarser bucket granularity.

Both share one tie-break rule -- strict ``>``, so the earliest-listed
candidate wins a tie and recipe order is precedence.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from openplaces.core.bracket_phrases import check_bracket_phrase

# Lives in core beside the ruleset matcher that needs it; the curate
# steps keep importing it from here.
from openplaces.core.rulesets import as_matchable_text  # noqa: F401
from openplaces.core.value_basis import (
    ASSESSED_VALUES,
    EVIDENCE_BASES,
    name_basis,
    read_value_parts_on_one_basis,
)

#: Indicator keys that name a column, and those that name a list of
#: columns (value_share_* totals). `value` names a column only in the
#: value_share types; elsewhere (`equals`) it is the literal compared.
_COLUMN_KEYS = ('column', 'other', 'label_column', 'class_column')
_COLUMN_LIST_KEYS = ('total',)
_SHARE_TYPES = ('value_share_below', 'value_share_at_least')
_NUMERIC_TYPES = (
    'numeric_at_least',
    'count_at_least',
    'numeric_at_most',
    'numeric_below',
)
#: Indicator keys that nest further indicators.
_NESTED_KEYS = ('indicators', 'require')


def indicator_columns(items) -> list[str]:
    """The column names a list of indicators or decisions reads.

    Walks nested indicators (`any_of`, `all_of`, `none_of`), a
    decision's `indicators` and `require`, its `class_column`, and the
    `where` of each `insufficient_alone` guard, so a step that votes
    can declare what it reads (`openplaces.io.steps`).

    Parameters
    ----------
    items : list of dict or dict or None
        Indicators, or decisions holding them.

    Returns
    -------
    list of str
        Each column once, in the order first met.
    """
    found: dict[str, None] = {}

    def walk(item) -> None:
        if isinstance(item, list | tuple):
            for sub in item:
                walk(sub)
            return
        if not isinstance(item, dict):
            return
        keys = _COLUMN_KEYS
        if item.get('type') in _SHARE_TYPES:
            keys = keys + ('value',)
        for key in keys:
            if isinstance(item.get(key), str):
                found.setdefault(item[key], None)
        for key in _COLUMN_LIST_KEYS:
            names = item.get(key)
            if isinstance(names, list | tuple):
                for name in names:
                    if isinstance(name, str):
                        found.setdefault(name, None)
        for key in _NESTED_KEYS:
            walk(item.get(key))
        guards = item.get('insufficient_alone')
        for guard in guards if isinstance(guards, list) else [guards]:
            if isinstance(guard, dict):
                walk(guard.get('where'))

    walk(items)
    return list(found)


def _share_parts(
    curated: pd.DataFrame, indicator: dict
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """A share indicator's value, total and the basis each row read."""
    value_col = indicator['value']
    total_cols = list(indicator['total'])
    parts, basis = read_value_parts_on_one_basis(curated, [value_col, *total_cols])
    total = sum(parts[c] for c in total_cols)
    return parts[value_col], total, basis


def _numeric_reading(
    curated: pd.DataFrame, column: str
) -> tuple[pd.Series | None, pd.Series | None]:
    """The numbers a numeric test reads, and the basis of each row.

    A value column whose name states the market or assessed basis is
    read as a threshold test: market where the row states it, else
    assessed. Any other column is read as it is, with no basis; an
    absent one gives None.
    """
    if name_basis(str(column)) in EVIDENCE_BASES:
        read, basis = read_value_parts_on_one_basis(curated, [column])
        return read[column], basis
    if column not in curated.columns:
        return None, None
    number = pd.to_numeric(curated[column], errors='coerce')
    return number, pd.Series(pd.NA, index=curated.index, dtype='string')


def _read_assessed(curated: pd.DataFrame, indicator: dict) -> pd.Series:
    """Rows where a value test in *indicator* matched on assessed values.

    Nested `any_of` and `all_of` groups are read through; `none_of`
    is not, since a test it holds speaks against the decision.
    """
    false = pd.Series(False, index=curated.index)
    kind = indicator.get('type')
    if kind in _SHARE_TYPES:
        _value, _total, basis = _share_parts(curated, indicator)
        assessed = basis.eq('assessed').fillna(False).astype(bool)
        return assessed & evaluate_indicator(curated, indicator)
    if kind in _NUMERIC_TYPES and indicator.get('column') is not None:
        _number, basis = _numeric_reading(curated, indicator['column'])
        if basis is None:
            return false
        assessed = basis.eq('assessed').fillna(False).astype(bool)
        return assessed & evaluate_indicator(curated, indicator)
    if kind in ('any_of', 'all_of'):
        found = false
        for sub in indicator.get('indicators', []):
            found = found | _read_assessed(curated, sub)
        return found
    return false


def evaluate_indicator(curated: pd.DataFrame, indicator: dict) -> pd.Series:
    """Return a boolean Series marking rows that satisfy one voting indicator.

    Indicators reference columns by name; any referenced column that is absent
    yields an all-False result, so the indicator simply contributes no votes.

    Supported ``type`` values:

    - ``value_share_below``: ``value / sum(total) < max_ratio``. With
      ``include_zero`` true, a zero ``value`` beside a positive total also
      matches. A zero or missing total never matches: a parcel with no
      assessed value at all says nothing about the share, and letting it
      match voted Condominium on 77% of Sampson County NC (2026-09-13).
      "This row carries no value" is a different question from "this
      row's share is small", and is asked as one: ``numeric_at_most``
      with ``max: 0`` on the value column (False on a missing value),
      inside an ``all_of`` with whatever presence test the row needs,
      pooled with the share test through ``any_of`` when both readings
      should count once. The footprint recipe's ``no_improvement_value``
      indicator is the worked example.
    - ``value_share_at_least``: ``value / sum(total) >= min_ratio``, the mirror
      of ``value_share_below``. No ``include_zero`` option: a zero ``value``
      can never satisfy ``>= min_ratio`` for any positive ``min_ratio``.

      Both share types read ``value`` and ``total`` on one basis per
      row (:func:`openplaces.core.value_basis.read_value_parts_on_one_basis`):
      the market values where the row states them all, else the
      assessed values where it states them all, else the row does not
      match. The recipe names the market columns. On land assessed at
      its use value the assessed share overstates the improvement's
      share; a winning decision's label says where the assessed values
      were read (`rule (assessed values)`).
    - ``keyword``: case-insensitive ``str.contains(pattern)`` on ``column``
      (``regex`` defaults to true; set false for a literal substring match).
    - ``equals``: ``column`` equals ``value``.
    - ``in_set``: ``column`` value is in ``values``.
    - ``not_null``: ``column`` has any value at all. The presence test --
      "an observation exists" as evidence in its own right, e.g. a story
      count being recorded at all qualifying a row for a height band.
    - ``is_null``: ``column`` holds no value. The absence test, typically
      inside an ``any_of`` next to an ``in_set`` allow-list to express
      "one of these values, or nothing known" -- the closest the
      vocabulary comes to negation. An absent column still yields
      all-False like every other type, not all-True.
    - ``numeric_at_least`` (alias ``count_at_least``): ``column >= min``.
    - ``numeric_at_most``: ``column <= max``.
    - ``numeric_below``: ``column < max``, the strict bound, for a cutoff
      stated as "under" (a footprint under 40 m2 is not one of 40 m2),
      and for a band that must stop short of a cutoff another indicator
      starts at, so a value on the cutoff scores once (the footprint
      recipe's ``shape_band`` below the ``morphology`` aspect cutoff).

      On a value column that names the market or assessed basis, the
      three numeric types read the market value where the row states
      one, else the assessed value, against the same number; in a state
      assessing at a fraction of market value the test is that much
      stricter there.
    - ``column_greater_than``: ``column > other``, two columns of the same
      row compared numerically; False where either is missing. For a
      rank read against a count (the third-largest home on a parcel
      whose record lists two).
    - ``has_token``: the ``+``-separated parts of ``column`` include one
      of ``values``. Matches whole parts only, the way
      ``provenance.is_imputed`` reads its marker, so a provenance token
      ``keyword_probability+morphology`` has the part
      ``keyword_probability`` and not ``keyword``. For a later vote that
      asks which labeled indicators carried an earlier one.
    - ``any_of``: true where any of the nested ``indicators`` matches. Lets a
      backing signal corroborate an existing indicator (e.g. an independent
      source agreeing with a generic column) without contributing an extra
      weighted vote of its own -- the whole group counts once.
    - ``all_of``: true only where every nested indicator matches, again
      counting once. For a composite signal whose parts mean nothing apart --
      an elongation ratio is evidence of a manufactured home only together
      with a small footprint area, since a long warehouse satisfies the
      ratio alone.
    - ``none_of``: true where none of the nested ``indicators`` matches,
      the vocabulary's one negation. A nested indicator over an absent
      column matches nowhere, so ``none_of`` over it holds everywhere:
      "no evidence of X" is read as not X, which is what an exception
      list wants and what a positive claim must not rely on.
    """
    false = pd.Series(False, index=curated.index)
    kind = indicator['type']

    if kind == 'any_of':
        matched = false
        for sub in indicator.get('indicators', []):
            matched = matched | evaluate_indicator(curated, sub)
        return matched

    if kind == 'none_of':
        matched = false
        for sub in indicator.get('indicators', []):
            matched = matched | evaluate_indicator(curated, sub)
        return ~matched

    if kind == 'column_greater_than':
        col = indicator.get('column')
        other = indicator.get('other')
        if col not in curated.columns or other not in curated.columns:
            return false
        left = pd.to_numeric(curated[col], errors='coerce')
        right = pd.to_numeric(curated[other], errors='coerce')
        return (left > right).fillna(False).astype(bool)

    if kind == 'all_of':
        nested = indicator.get('indicators', [])
        if not nested:
            return false
        matched = pd.Series(True, index=curated.index)
        for sub in nested:
            matched = matched & evaluate_indicator(curated, sub)
        return matched

    if kind == 'value_share_below':
        value, total, _basis = _share_parts(curated, indicator)
        max_ratio = float(indicator['max_ratio'])
        ratio = value.where(total > 0) / total.where(total > 0)
        matched = (ratio < max_ratio).fillna(False)
        if indicator.get('include_zero'):
            matched = matched | ((value == 0) & (total > 0)).fillna(False)
        return matched.astype(bool)

    if kind == 'value_share_at_least':
        value, total, _basis = _share_parts(curated, indicator)
        min_ratio = float(indicator['min_ratio'])
        ratio = value.where(total > 0) / total.where(total > 0)
        return (ratio >= min_ratio).fillna(False).astype(bool)

    if kind in _NUMERIC_TYPES and indicator.get('column') is not None:
        number, _basis = _numeric_reading(curated, indicator['column'])
        if number is None:
            return false
        if kind in ('numeric_at_least', 'count_at_least'):
            return (number >= float(indicator['min'])).fillna(False).astype(bool)
        if kind == 'numeric_at_most':
            return (number <= float(indicator['max'])).fillna(False).astype(bool)
        return (number < float(indicator['max'])).fillna(False).astype(bool)

    col = indicator.get('column')
    if col is None or col not in curated.columns:
        return false

    if kind == 'keyword':
        return (
            as_matchable_text(curated[col])
            .str.contains(
                indicator['pattern'],
                case=False,
                na=False,
                regex=bool(indicator.get('regex', True)),
            )
            .astype(bool)
        )

    if kind == 'equals':
        return (curated[col].astype(object) == indicator['value']).fillna(False)

    if kind == 'in_set':
        return curated[col].astype(object).isin(set(indicator['values'])).fillna(False)

    if kind == 'not_null':
        return curated[col].notna()

    if kind == 'is_null':
        return curated[col].isna()

    if kind == 'has_token':
        wanted = {str(v) for v in indicator['values']}
        text = curated[col].astype(object)
        present = text.notna()
        matched = pd.Series(False, index=curated.index)
        if present.any():
            # Decided once per distinct token, not once per row: a
            # provenance column holds a few dozen tokens over millions
            # of rows.
            tokens = text[present].astype(str)
            lookup = {
                token: not wanted.isdisjoint(token.split('+'))
                for token in tokens.unique()
            }
            matched.loc[present] = tokens.map(lookup).astype(bool)
        return matched.astype(bool)

    raise ValueError(f'Unknown voting indicator type: {kind!r}.')


def score_decisions(
    curated: pd.DataFrame,
    decisions: list[dict],
    score_classes: set[str] | None = None,
    default_source: str | None = None,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, dict[str, pd.Series]]:
    """Score every row against each ordered *decision* and pick a winner.

    The enumerated-vote core shared by every curate step that chooses among
    recipe-listed candidate classes. For each row a decision's score is the
    sum of the weights of its matched indicators; the decision is eligible
    where that score reaches its ``min_score`` and every one of its
    ``require`` indicators also holds. Among the eligible decisions the
    highest score wins, ties broken by recipe order.

    Reads *curated* and never writes to it -- a pure scoring core, so a
    trained model could replace it behind the same seam.

    Parameters
    ----------
    curated : pandas.DataFrame
        Frame the indicators reference by column name.
    decisions : list of dict
        Ordered candidates, each ``{class, min_score, indicators, require,
        source}``. ``min_score`` defaults to 1 and each indicator's
        ``weight`` to 1. ``require`` is a hard AND-gate applied on top of
        ``min_score``, for evidence that should veto a decision outright
        however strongly its other indicators score. A decision may name
        ``class_column`` instead of ``class``: it then proposes each
        row's own value of that column, and is eligible only where that
        value is present. For a correction that hands a row back the
        class it held before an earlier vote (a snapshot taken with
        ``base_output``), which no fixed class could express. A
        decision may also name ``insufficient_alone``, a mapping of
        ``labels`` (indicator labels) and an optional ``where``
        indicator: on rows where ``where`` holds (every row when it is
        omitted), the decision is eligible only where at least one
        indicator outside ``labels`` fired too. The listed indicators
        still add their weight beside such a partner; they just cannot
        carry the decision by themselves there. An unlabeled indicator
        counts as a partner. ``insufficient_alone`` may also be a list
        of such mappings, each with its own ``labels`` and ``where``:
        every one applies, and each finds its partner outside its own
        ``labels``.
    score_classes : set of str, optional
        Classes whose raw weighted score should be returned in *scores*.
        Deliberately ungated by ``min_score`` and by whether the decision
        won, so a later step can use the graded signal (e.g. a vacancy
        likelihood) even where the class lost.

    Returns
    -------
    winner : pandas.Series
        Winning class per row, missing where no decision was eligible.
    token : pandas.Series
        How the winning decision was carried: the ``label`` of every one of
        its indicators that actually fired for that row, joined with ``+``
        in recipe order. An indicator may name a ``label_column`` instead
        (or as well), whose own per-row value is used as the label, so a
        decision relaying an earlier vote's answer can report that vote's
        recorded evidence; a missing value there adds nothing. Falls back
        to the decision's declared ``source`` where it labeled no
        indicators (or none of them matched), and is missing where it
        set neither -- callers apply their own default. Labeling
        indicators is therefore opt-in per recipe, and an unannotated
        recipe keeps its previous behavior.
    best_score, second_score : pandas.Series
        Winning and runner-up scores among decisions that individually
        reached their own ``min_score``. ``second_score`` is missing where
        no runner-up was eligible, so the ``best - second`` margin exists
        only for genuinely contested rows -- an uncorroborated lone winner
        reports no margin rather than a large one.
    scores : dict of {class: pandas.Series}
        Raw weighted score per row for each requested *score_classes* entry
        that appears among *decisions*.
    default_source : str, optional
        The token of a winning decision that names neither fired
        labels nor a `source`. Where a share test of the winning
        decision read assessed values (`value_share_*`), the token says
        so: the test's own label carries `(assessed values)`, and a
        token without that label (`rule`) gets it as its bracket.
    """
    phrase = check_bracket_phrase(ASSESSED_VALUES)
    winner = pd.Series(pd.NA, index=curated.index, dtype=object)
    token = pd.Series(pd.NA, index=curated.index, dtype=object)
    best_score = pd.Series(-1.0, index=curated.index)
    second_score = pd.Series(-1.0, index=curated.index)
    has_second = pd.Series(False, index=curated.index)
    scores: dict[str, pd.Series] = {}

    for decision in decisions:
        score = pd.Series(0.0, index=curated.index)
        # Which labeled indicators actually fired, per row. A decision's
        # declared `source` names the decision; this names the evidence that
        # carried it, which is what a reader of a `{col}_source` sidecar is
        # asking for.
        fired = pd.Series('', index=curated.index, dtype=object)
        # Indicators that may only support this decision in some
        # context, and whether anything else fired beside them. A
        # helper is a different thing from a lower weight: footprint
        # shape is strong evidence for a manufactured home where no
        # source has spoken, and no weight can say "strong, but not
        # against two sources that name a site-built class". Cutting
        # its weight everywhere would lose the first; dropping it in
        # that context would lose its corroborating role. This keeps
        # both.
        #
        # Several guards may apply, each in its own context and with its
        # own helpers: shape needs a partner where the roll and NSI name
        # a site-built class, and shape and value need one where the
        # outline shares a wall. A single mapping is a list of one.
        guards = decision.get('insufficient_alone') or []
        if isinstance(guards, dict):
            guards = [guards]
        guards = [
            (set(guard.get('labels') or ()), guard.get('where'))
            for guard in guards
            if guard.get('labels')
        ]
        partners = [pd.Series(False, index=curated.index) for _ in guards]
        # Rows where a share test read assessed values, and where one
        # without a label did (its basis then goes on the whole token).
        assessed = pd.Series(False, index=curated.index)
        assessed_unlabeled = pd.Series(False, index=curated.index)
        for indicator in decision.get('indicators', []):
            weight = float(indicator.get('weight', 1.0))
            matched = evaluate_indicator(curated, indicator)
            score = score + matched.astype(float) * weight
            label = indicator.get('label')
            read_assessed = _read_assessed(curated, indicator) & matched
            assessed = assessed | read_assessed
            for k, (helpers, _) in enumerate(guards):
                if label not in helpers:
                    partners[k] = partners[k] | matched
            if label:
                piece = np.where(
                    read_assessed.to_numpy(), f'{label} ({phrase})+', f'{label}+'
                )
                fired = fired + np.where(matched.to_numpy(), piece, '')
            else:
                assessed_unlabeled = assessed_unlabeled | read_assessed
            label_column = indicator.get('label_column')
            if label_column and label_column in curated.columns:
                # The evidence an earlier vote recorded, carried forward
                # so a decision that only relays that vote names what
                # actually decided it rather than the relay.
                carried = curated[label_column].astype('string')
                usable = matched & carried.notna() & carried.str.len().gt(0)
                usable = usable.fillna(False).astype(bool)
                fired = fired.where(~usable, fired + carried.fillna('') + '+')
        class_column = decision.get('class_column')
        if score_classes and decision.get('class') in score_classes:
            scores[decision['class']] = score
        fired = fired.str.rstrip('+')

        eligible = score >= float(decision.get('min_score', 1))
        for req in decision.get('require', []):
            eligible = eligible & evaluate_indicator(curated, req)
        for (_, where_spec), partner in zip(guards, partners, strict=True):
            where = (
                evaluate_indicator(curated, where_spec)
                if where_spec
                else pd.Series(True, index=curated.index)
            )
            eligible = eligible & (~where | partner)
        if class_column is not None:
            proposed = (
                curated[class_column].astype(object)
                if class_column in curated.columns
                else pd.Series(pd.NA, index=curated.index, dtype=object)
            )
            eligible = eligible & proposed.notna().to_numpy()

        # Strict > keeps the earlier decision on ties (recipe order).
        take = eligible & (score > best_score)
        # The decision this one displaces becomes the new runner-up (a
        # real one only where a previous winner actually existed).
        second_score.loc[take] = best_score.loc[take]
        has_second.loc[take] = winner.notna().loc[take]
        # An eligible decision that doesn't win outright may still beat
        # the current runner-up.
        runner_up = eligible & ~take & (score > second_score)
        second_score.loc[runner_up] = score.loc[runner_up]
        has_second.loc[runner_up] = True

        if class_column is not None:
            winner.loc[take] = proposed.loc[take]
        else:
            winner.loc[take] = decision['class']
        source = decision.get('source')
        # Prefer the evidence that fired; fall back to the decision's own
        # name only where it labeled no indicators, so a recipe that has
        # not been annotated keeps its previous provenance rather than
        # losing it.
        decided = fired.loc[take].replace('', pd.NA)
        from_fired = decided.notna()
        if source is not None:
            decided = decided.fillna(source)
        if default_source is not None:
            decided = decided.fillna(default_source)
        bracket = (assessed & ~from_fired.reindex(curated.index, fill_value=False)) | (
            assessed_unlabeled
        )
        bracket = bracket.loc[take] & decided.notna()
        decided = decided.where(~bracket, decided.astype(object) + f' ({phrase})')
        token.loc[take] = decided
        best_score.loc[take] = score.loc[take]

    return winner, token, best_score, second_score.where(has_second), scores


def _cell_key(value) -> tuple:
    """A hashable key equal for two cells only when they are the same.

    The type is part of the key, so 1, 1.0 and True stay apart (Python
    finds them equal), and so do None, NaN and pd.NA, which all read as
    missing but are different values to return.
    """
    if value is None or value is pd.NA or value is pd.NaT:
        return (type(value), None)
    if isinstance(value, float):
        # NaN equals nothing, and 0.0 equals -0.0: the bits decide.
        return (type(value), None) if value != value else (type(value), value.hex())
    return (type(value), value)


def _vote_distinct_rows(rows: pd.DataFrame, vote) -> pd.Series:
    """``rows.apply(vote, axis=1)``, voting once per distinct row.

    *vote* reads nothing but the row's values, so equal rows get equal
    results. A county's evidence columns hold a few hundred distinct
    combinations over a few hundred thousand rows, and the call per row
    was most of the occupancy step. Rows count as equal under
    :func:`_cell_key`, cell by cell.
    """
    codes: dict = {}
    row_codes = np.fromiter(
        (
            codes.setdefault(tuple(_cell_key(v) for v in row), len(codes))
            for row in rows.itertuples(index=False, name=None)
        ),
        dtype=np.int64,
        count=len(rows),
    )
    _, firsts = np.unique(row_codes, return_index=True)
    results = rows.iloc[firsts].apply(vote, axis=1).to_numpy(dtype=object)
    voted = np.empty(len(rows), dtype=object)
    for position, code in enumerate(row_codes):
        voted[position] = results[code]
    return pd.Series(voted, index=rows.index)


def vote_dynamic_values(
    values: dict[str, pd.Series],
    weights: dict[str, float] | None = None,
    *,
    buckets: dict[str, pd.Series] | None = None,
    tiebreaker: pd.Series | None = None,
) -> tuple[pd.Series, pd.Series]:
    """Row-wise weighted vote across labeled columns of an open vocabulary.

    The counterpart to :func:`score_decisions` for the case where the
    candidate classes cannot be listed in the recipe because they are
    whatever values the evidence columns hold. Each label casts its weight
    for its own value, or for its entry in *buckets* when given --
    letting two differing values pool their weight at a coarser
    granularity while the reported winner stays a concrete value.

    Parameters
    ----------
    values : dict of {label: pandas.Series}
        Evidence columns keyed by label, in precedence order. Must be
        non-empty; callers skip this function when no evidence is present.
    weights : dict of {label: float}, optional
        Per-label vote weight (default 1.0), tuning each source's say.
    buckets : dict of {label: pandas.Series}, optional
        Coarser value each label actually votes for. The winning bucket
        decides, but the returned value is the earliest winning label's own
        concrete value -- so a pooled win still names a specific class.
    tiebreaker : pandas.Series, optional
        Breaks a tie when its own value is among the tied ones. Without it
        (or when its value is not tied) the earliest-listed label wins.

    Returns
    -------
    winner : pandas.Series
        Winning concrete value per row, missing where nothing voted.
    token : pandas.Series
        Winning labels joined with '/' (e.g. ``'nsi/parcel'``).
    """
    labels = list(values)
    weights = weights or {}
    keyed = buckets if buckets is not None else values

    frames: dict[tuple[str, str], pd.Series] = {}
    for label in labels:
        frames[('key', label)] = keyed[label].astype(object)
        frames[('value', label)] = values[label].astype(object)
    if tiebreaker is not None:
        frames[('tiebreak', '')] = tiebreaker.astype(object)
    stacked = pd.concat(frames, axis=1)

    def _row_vote(row) -> tuple:
        totals: dict[str, float] = {}
        for label in labels:
            key = row[('key', label)]
            if pd.notna(key):
                totals[key] = totals.get(key, 0.0) + float(weights.get(label, 1.0))
        best = max(totals.values())
        # dict preserves first-vote order, so ties fall to the earliest
        # listed label unless the tiebreaker claims one of the tied values.
        tied = [key for key, total in totals.items() if total == best]
        winning_key = tied[0]
        if len(tied) > 1 and tiebreaker is not None:
            tiebreak_value = row[('tiebreak', '')]
            if pd.notna(tiebreak_value) and tiebreak_value in tied:
                winning_key = tiebreak_value
        voters = [
            label
            for label in labels
            if pd.notna(row[('key', label)]) and row[('key', label)] == winning_key
        ]
        return (row[('value', voters[0])], '/'.join(voters))

    index = stacked.index
    winner = pd.Series(pd.NA, index=index, dtype=object)
    token = pd.Series(pd.NA, index=index, dtype=object)
    has_vote = pd.concat([keyed[label].notna() for label in labels], axis=1).any(axis=1)
    if has_vote.any():
        voted = _vote_distinct_rows(stacked.loc[has_vote], _row_vote)
        winner.loc[has_vote] = voted.str[0]
        token.loc[has_vote] = voted.str[1]
    return winner, token
