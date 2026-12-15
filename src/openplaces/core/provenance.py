"""The provenance-label vocabulary shared by every pipeline stage.

A ``{column}_source`` sidecar records what determined a column's value. The
labels themselves are stage-agnostic, so the words that say openplaces
filled a cell (rather than reading it off a source) are spelled here, at
layer 0, and every stage above uses these functions rather than its own
copy: the guarantee rests on the writer and the reader agreeing.

A cell openplaces filled reads, in plain words (maintainer, 2026-11-27)::

    imputed from <phrase>
    imputed from <phrase> (<source>, <detail>, via <lane>, open values only)

The phrase says how (`imputed from different year`, `imputed from zip`),
or names the column a rule read (`imputed from occupancy type`, the
method `column_rule`); a cell filled two ways names both
(`imputed from value share and area rate`). The bracket names the source
where there is one, then what qualifies the fill: the peer group a rate
was learned on, the entity it was carried through, and whether it was
learned from open values only. A source the phrase already says (the
ZIP table behind `imputed from zip`) is left out of the bracket. Every
bracket item that is not a source is a phrase of
:data:`openplaces.core.bracket_phrases.BRACKET_PHRASES`.
Every method, its phrase and its one-line definition are one list,
:data:`IMPUTATION_METHODS`; :func:`mark_imputed` refuses any other method
and is the only writer of the word `imputed`.

A label of an observed value is unchanged (`fldor`, `parcel.massgis`,
`nsi/fema/parcel`), except that it may carry a bracket of phrases from
the same list: `wiscedu (basis inferred)`, `parcel.nconemap (basis
inferred)` (ruling M42, :func:`mark_basis_inferred`). Readers find the
source before the bracket exactly as without one, and read the bracket
items as a filled cell's: phrases are details, an item without a space
a source. A filled cell whose route is such a label keeps its phrases
as bracket items (`imputed from account total (wiscedu, basis
inferred)`). Files curated or exported before 2026-11-27 carry
the earlier form, the marker as the last `+` part
(`fldor+imputed`, `<version>+open+imputed`, a bare `imputed`).
:func:`is_imputed` and :func:`read_label` read both forms, by one rule:
a label is imputed when one of its `+` parts is `imputed` or starts with
`imputed `. A `+` still joins whole labels where a step unions the labels
of several rows (`parcel.massgis+imputed from zip`).

:mod:`openplaces.io.curator.provenance` re-exports these and documents the
rule they encode, including why a modeled dataset's own value is not
marked and an estimated one is.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import NamedTuple

import numpy as np
import pandas as pd

from openplaces.core.bracket_phrases import check_bracket_phrase
from openplaces.core.value_basis import BASIS_INFERRED

# The marker word, and the separator of the earlier form's parts, which
# also joins whole labels in a union of several rows.
IMPUTED_MARKER = 'imputed'
TOKEN_SEPARATOR = '+'
# What a filled cell's label starts with (one of its `+` parts, in a
# union).
LABEL_PREFIX = f'{IMPUTED_MARKER} '
# Qualifiers: `clipped` (a structure value held to its bound by the
# delivery's imputation) and `open` (an estimate learned only from
# values a public bundle may carry; io.delivery.redaction.OPEN). In the
# earlier form they are `+` parts; in a label, bracket items.
CLIPPED_MARKER = 'clipped'
OPEN_MARKER = 'open'
_OPEN_ITEM = 'open values only'
# Stands for the column a rule read in a method's phrase.
COLUMN_PLACEHOLDER = '<column>'
_CLIPPED_ITEM = 'clipped to bound'
_VIA = 'via '
# The token a harmonize step leaves on a value cell it emptied because
# the unit's roll does not carry that parcel's account, so an empty
# cell says why it is empty rather than looking unreported (see
# io/harmonizer/links/roll_values.py). Not a source and not a value:
# readers that look for a source in a token find none here.
NOT_ON_ROLL = 'not_on_roll'
# Phrases a `_source` sidecar holds beside a class left empty, saying
# why no class was written. A reviewed stop row of a translation table
# writes the first on the cell it read (io.curator.translation); a
# building whose class stays empty carries one of the other three
# (io.curator.classless). Not sources: readers that look for a source
# in a token find none here.
STOP_ROW_PHRASE = 'names no class'
LABEL_NOT_READ = 'label not read'
LABEL_NAMES_NO_CLASS = 'label names no class'
NO_LABEL = 'no label'
EMPTY_CLASS_PHRASES = frozenset(
    {STOP_ROW_PHRASE, LABEL_NOT_READ, LABEL_NAMES_NO_CLASS, NO_LABEL}
)
# A connector (a spoke package writing evidence back into the hub) names
# itself and its model in one route token, joined by this separator:
# `openplaces-valuation:et_v2`. It is a source in a label's bracket
# (`imputed from model (openplaces-valuation:et_v2)`).
CONNECTOR_SEPARATOR = ':'
# The earlier form's parts: `parcel.massgis` (a lane crossing),
# `nsi/fema` (a vote of agreeing sources).
_OLD_PART_SEPARATORS = re.compile(r'[./]')


class ImputationMethod(StrEnum):
    """The methods by which openplaces fills a cell.

    Each member's value is the method's internal name, which code and
    the earlier label form use; its label phrase and definition are in
    :data:`IMPUTATION_METHODS`. A name must not be a source id, an
    entity name, a place reference (`zipcodes`), a qualifier (`open`,
    `clipped`), `withheld`, or a token a recipe's `has_token` indicator
    looks for, since readers of the earlier form find sources and lanes
    by whole parts (a test checks this).
    """

    CLASS_LOOKUP = 'class_lookup'
    GROUP_STATISTIC = 'group_statistic'
    OVERRIDE = 'override'
    AREA_RATE = 'area_rate'
    VALUE_SHARE = 'value_share'
    TOTAL_MINUS_IMPROVEMENT = 'total_minus_improvement'
    TOTAL_MINUS_LAND = 'total_minus_land'
    SUM_OF_PARTS = 'sum_of_parts'
    ASSESSMENT_RATIO = 'assessment_ratio'
    ASSESSED_VALUE = 'assessed_value'
    CLASSIFIED_USE = 'classified_use'
    OTHER_YEAR = 'other_year'
    NEXT_YEAR = 'next_year'
    CURRENT_VALUE = 'current_value'
    PLACE_LOOKUP = 'place_lookup'
    COLUMN_RULE = 'column_rule'
    MODEL = 'model'


@dataclass(frozen=True)
class MethodText:
    """How a method reads in a label, and what it means.

    Parameters
    ----------
    phrase : str
        The words after `imputed` in a label (`from different year`),
        starting with its preposition (`from` or `as`), lowercase, at
        most four words. `<column>` stands for the column a rule read,
        named in words when the label is written (`from occupancy
        type`).
    definition : str
        One sentence for a documentation or fact page.
    implied_sources : frozenset of str, optional
        Sources the phrase already names, left out of the bracket
        (`zipcodes` behind `from zip`). Readers of the earlier form
        still see them as parts (:func:`label_parts`).
    """

    phrase: str
    definition: str
    implied_sources: frozenset[str] = field(default_factory=frozenset)


#: Every method: its label phrase and its one-line definition. A method
#: is added here before any step writes it; :func:`mark_imputed` raises
#: on a name that is not a key. Phrases ruled by the maintainer on
#: 2026-11-27 (the column rule's generic form on 2026-11-28; current
#: value with ruling D1, 2026-12-10), except those of
#: group_statistic, override and classified_use, which are proposed
#: and await the ruling.
IMPUTATION_METHODS: dict[ImputationMethod, MethodText] = {
    ImputationMethod.CLASS_LOOKUP: MethodText(
        'from class',
        "A typical value for the record's class, read from a fixed published table.",
    ),
    ImputationMethod.GROUP_STATISTIC: MethodText(
        'from group value',
        'The most common value (or mean, median, minimum, maximum) among '
        'records of the same group in the same table.',
    ),
    ImputationMethod.OVERRIDE: MethodText(
        'from manual correction',
        "A correction entered by hand for the record's group.",
    ),
    ImputationMethod.AREA_RATE: MethodText(
        'from area rate',
        'A value per unit of area learned from peer records of the same '
        "group, times the record's own area.",
    ),
    ImputationMethod.VALUE_SHARE: MethodText(
        'from value share',
        "A share of the record's own stated value, learned from peer "
        'records of the same group.',
    ),
    ImputationMethod.TOTAL_MINUS_IMPROVEMENT: MethodText(
        'from total minus improvement',
        "The record's stated total less its stated improvement value.",
    ),
    ImputationMethod.TOTAL_MINUS_LAND: MethodText(
        'from total minus land',
        "The record's stated total less its land value.",
    ),
    ImputationMethod.SUM_OF_PARTS: MethodText(
        'from account total',
        "The sum of the account's stated parts, where it states no total.",
    ),
    ImputationMethod.ASSESSMENT_RATIO: MethodText(
        'from assessment ratio',
        "A market part: the record's assessed part divided by its own "
        'assessment ratio, its stated market total over its assessed total.',
    ),
    # Phrase proposed 2026-12-15 with ruling "YB2 method ok"; it awaits
    # the maintainer's reading like the three named above.
    ImputationMethod.ASSESSED_VALUE: MethodText(
        'from assessed value',
        "A market value: the record's own assessed value of the same part, "
        'times a fixed ratio measured where rolls state both.',
    ),
    ImputationMethod.CLASSIFIED_USE: MethodText(
        'from classified use value',
        "Market land: the record's land value with its classified-use part "
        'replaced by the stated market value of that classified land.',
    ),
    ImputationMethod.OTHER_YEAR: MethodText(
        'from different year',
        "The same record's value from the nearest other year of a dated source.",
    ),
    ImputationMethod.NEXT_YEAR: MethodText(
        'from next year',
        "The same record's value from the next year of a dated source, where "
        'that year first states a building finished by the sale.',
    ),
    ImputationMethod.CURRENT_VALUE: MethodText(
        'from current value',
        "The record's value as of the run, carried to an earlier date where no "
        'record states a change since then.',
    ),
    ImputationMethod.PLACE_LOOKUP: MethodText(
        'from zip',
        'A value read from a reference table keyed on where the record is '
        '(its ZIP code).',
        frozenset({'zipcodes'}),
    ),
    ImputationMethod.COLUMN_RULE: MethodText(
        f'from {COLUMN_PLACEHOLDER}',
        "A rule on another of the record's columns, named in the label, "
        'sets the value (a Secondary building has 0 dwellings).',
    ),
    ImputationMethod.MODEL: MethodText(
        'from model',
        'A prediction of a statistical model trained on other records; the '
        'bracket names the model and its version.',
    ),
}

_METHOD_NAMES = frozenset(str(method) for method in ImputationMethod)
_BY_PHRASE = {text.phrase: str(m) for m, text in IMPUTATION_METHODS.items()}
_COLUMN_METHODS = frozenset(
    str(m)
    for m, text in IMPUTATION_METHODS.items()
    if COLUMN_PLACEHOLDER in text.phrase
)
_ORDER = {str(m): i for i, m in enumerate(ImputationMethod)}


def _column_words(column: str) -> str:
    """A column's name in words: `occupancy_type` reads `occupancy type`.

    The attribute registry holds no readable name for a column, so the
    name itself is used, its underscores read as spaces.
    """
    return ' '.join(str(column).replace('_', ' ').split())


class UnknownImputationMethodError(ValueError):
    """A label was to be written with a method not in the vocabulary."""


class MethodDescription(NamedTuple):
    """A method's label and definition, as a page prints them."""

    label: str
    definition: str


def describe_imputation_methods() -> dict[str, MethodDescription]:
    """Return every imputation method's label and one-line definition.

    For pages that list the methods (fact pages, documentation): the
    order is the vocabulary's, and the text is the one place each
    method is described.

    Returns
    -------
    dict of str to MethodDescription
        Internal method name to its label (`imputed from zip`) and
        definition.
    """
    return {
        str(method): MethodDescription(f'{LABEL_PREFIX}{text.phrase}', text.definition)
        for method, text in IMPUTATION_METHODS.items()
    }


def check_imputation_method(method) -> str:
    """Return *method* as its internal name.

    Parameters
    ----------
    method : ImputationMethod or str
        A method of :data:`IMPUTATION_METHODS`.

    Returns
    -------
    str
        The method's internal name.

    Raises
    ------
    UnknownImputationMethodError
        If *method* is not in the vocabulary.
    """
    try:
        return str(ImputationMethod(method))
    except ValueError:
        raise UnknownImputationMethodError(
            f'{method!r} is not an imputation method. Add it, with its '
            'phrase and definition, to '
            'openplaces.core.provenance.IMPUTATION_METHODS first; known: '
            f'{", ".join(sorted(_METHOD_NAMES))}.'
        ) from None


@dataclass(frozen=True)
class ProvenanceLabel:
    """What a `{column}_source` label says, in either form.

    Parameters
    ----------
    imputed : bool
        openplaces filled the cell.
    methods : tuple of str
        Internal names of the methods named, in vocabulary order; empty
        for an observed value or an earlier-form label that names none.
    sources : tuple of str
        Sources and routes named (`fldor`, `massgis`; in the earlier
        form every part that is not a lane, method or qualifier).
    details : tuple of str
        Other bracket items, in words (`peers by street and city`).
    lanes : tuple of str
        Entities the value was carried through (`parcel`).
    open : bool
        Learned from open values only.
    clipped : bool
        Held to a bound.
    columns : tuple of str
        The columns a column rule read, in words (`occupancy type` in
        `imputed from occupancy type`).
    """

    imputed: bool = False
    methods: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    details: tuple[str, ...] = ()
    lanes: tuple[str, ...] = ()
    open: bool = False
    clipped: bool = False
    columns: tuple[str, ...] = ()


def _unique(items) -> tuple:
    return tuple(dict.fromkeys(i for i in items if i))


def _split_bracket(text: str) -> tuple[str, str]:
    """A label part's text before its bracket, and the bracket's items."""
    if text.endswith(')') and ' (' in text:
        head, items = text[:-1].split(' (', 1)
        return head, items
    return text, ''


class _Items(NamedTuple):
    sources: tuple[str, ...]
    details: tuple[str, ...]
    lanes: tuple[str, ...]
    open: bool
    clipped: bool


def _read_items(items: str) -> _Items:
    """A bracket's items: sources, phrases, lanes and the qualifiers."""
    sources, details, lanes = [], [], []
    is_open = clipped = False
    for item in (i.strip() for i in items.split(',')) if items else ():
        if item == _OPEN_ITEM:
            is_open = True
        elif item == _CLIPPED_ITEM:
            clipped = True
        elif item.startswith(_VIA):
            lanes.append(item[len(_VIA) :])
        elif ' ' in item:
            details.append(item)
        elif item:
            sources.append(item)
    return _Items(tuple(sources), tuple(details), tuple(lanes), is_open, clipped)


def _read_new(part: str) -> ProvenanceLabel:
    """One label of the form `imputed <phrase>[ (<items>)]`."""
    head, items = _split_bracket(part[len(LABEL_PREFIX) :])
    methods, columns, preposition = [], [], ''
    for phrase in head.split(' and '):
        first = phrase.split(' ', 1)[0]
        if first in ('from', 'as'):
            preposition = first
        else:
            phrase = f'{preposition} {phrase}'
        if phrase in _BY_PHRASE:
            methods.append(_BY_PHRASE[phrase])
        elif preposition == 'from':
            # Any other `from <words>` names the column a rule read.
            methods.append(str(ImputationMethod.COLUMN_RULE))
            columns.append(phrase[len('from ') :])
    read = _read_items(items)
    return ProvenanceLabel(
        True,
        _unique(methods),
        read.sources,
        read.details,
        read.lanes,
        read.open,
        read.clipped,
        tuple(columns),
    )


def _read_old(part: str) -> ProvenanceLabel:
    """One `+` part of the earlier form, or an observed label.

    An observed label's bracket (`wiscedu (basis inferred)`) is read as
    a filled cell's; the text before it as without one.
    """
    head, items = _split_bracket(part)
    if items:
        base = _read_old(head)
        read = _read_items(items)
        return replace(
            base,
            sources=_unique([*base.sources, *read.sources]),
            details=_unique([*base.details, *read.details]),
            lanes=_unique([*base.lanes, *read.lanes]),
            open=base.open or read.open,
            clipped=base.clipped or read.clipped,
        )
    if part == IMPUTED_MARKER:
        return ProvenanceLabel(imputed=True)
    if part == OPEN_MARKER:
        return ProvenanceLabel(open=True)
    if part == CLIPPED_MARKER:
        return ProvenanceLabel(clipped=True)
    if part in _METHOD_NAMES:
        return ProvenanceLabel(methods=(part,))
    lane, dot, rest = part.partition('.')
    if dot and lane and rest:
        return ProvenanceLabel(sources=(rest,), lanes=(lane,))
    return ProvenanceLabel(sources=(part,))


def _merge(labels) -> ProvenanceLabel:
    labels = list(labels)
    methods = _unique(m for label in labels for m in label.methods)
    return ProvenanceLabel(
        imputed=any(label.imputed for label in labels),
        methods=tuple(sorted(methods, key=_ORDER.__getitem__)),
        sources=_unique(s for label in labels for s in label.sources),
        details=_unique(d for label in labels for d in label.details),
        lanes=_unique(lane for label in labels for lane in label.lanes),
        open=any(label.open for label in labels),
        clipped=any(label.clipped for label in labels),
        columns=_unique(c for label in labels for c in label.columns),
    )


def read_label(label) -> ProvenanceLabel:
    """Return what a `{column}_source` label says, in either form.

    Readers that need more than whether a cell was filled (its methods,
    its sources, whether it is open) use this, never the string itself.

    Parameters
    ----------
    label : str or None
        A label of a filled cell (`imputed from different year
        (fldor)`), an observed value (`parcel.massgis`), the earlier
        form (`fldor+imputed`), or a union of several joined by `+`.

    Returns
    -------
    ProvenanceLabel
        Empty for a missing label.
    """
    if label is None or (not isinstance(label, str) and pd.isna(label)):
        return ProvenanceLabel()
    parts = [p for p in str(label).split(TOKEN_SEPARATOR) if p]
    return _merge(
        _read_new(p) if p.startswith(LABEL_PREFIX) else _read_old(p) for p in parts
    )


def label_parts(label) -> frozenset[str]:
    """Return a label's parts as readers of the earlier form test them.

    The marker (`imputed`) where the cell was filled, its method names,
    its sources (with those its phrase implies, so `imputed from zip`
    has `zipcodes`), its lanes (`parcel`), and `open` and `clipped`.
    An earlier-form label gives its parts split on `+`, `.` and `/`,
    exactly as before, so a test such as "names this source" or "is
    marked open" reads both forms alike. An observed label's bracket
    is read as a filled cell's, its phrases left out:
    `wiscedu (basis inferred)` gives `wiscedu`.

    Parameters
    ----------
    label : str or None
        A provenance label.

    Returns
    -------
    frozenset of str
    """
    if label is None or (not isinstance(label, str) and pd.isna(label)):
        return frozenset()
    out: set[str] = set()
    for part in (p for p in str(label).split(TOKEN_SEPARATOR) if p):
        if not part.startswith(LABEL_PREFIX):
            head, items = _split_bracket(part)
            out.update(t for t in _OLD_PART_SEPARATORS.split(head) if t)
            read = _read_items(items)
            out.update(read.sources, read.lanes)
        else:
            read = _read_new(part)
            out.add(IMPUTED_MARKER)
            out.update(read.methods, read.sources, read.lanes)
            for method in read.methods:
                text = IMPUTATION_METHODS[ImputationMethod(method)]
                out.update(text.implied_sources)
        if read.open:
            out.add(OPEN_MARKER)
        if read.clipped:
            out.add(CLIPPED_MARKER)
    return frozenset(out)


def find_route_tokens(label) -> list[str]:
    """Return the tokens a label names its sources by, part by part.

    Per `+` part: an observed part's text before its bracket, as
    written (`parcel.massgis` in `parcel.massgis (basis inferred)`),
    and a filled part's bracket sources (`wiscedu` in `imputed from
    account total (wiscedu)`). A marker part (`imputed`, `open`) is
    kept as written, as before. For readers that compare a label's
    tokens with known source ids, so a bracket of phrases never hides
    the source.

    Parameters
    ----------
    label : str or None
        A provenance label.

    Returns
    -------
    list of str
        In label order, each once; empty for a missing label.
    """
    if label is None or (not isinstance(label, str) and pd.isna(label)):
        return []
    tokens: list[str] = []
    for part in (p for p in str(label).split(TOKEN_SEPARATOR) if p):
        if part.startswith(LABEL_PREFIX):
            tokens.extend(_read_new(part).sources)
        else:
            tokens.append(_split_bracket(part)[0])
    return list(dict.fromkeys(tokens))


# Parts of a union that name no source, left as they are by
# mark_basis_inferred.
_NOT_SOURCE_PARTS = frozenset(
    {IMPUTED_MARKER, OPEN_MARKER, CLIPPED_MARKER, NOT_ON_ROLL}
)


def mark_basis_inferred(label):
    """Return *label* with the phrase `basis inferred` in its bracket.

    Ruling M42: where a source does not state a value's basis (market,
    assessed or taxable), the likeliest one is mapped and the value's
    `_source` label says so, without a new column. Each `+` part that
    names a source gets the phrase as a bracket item, appended to a
    bracket it has (`wiscedu` reads `wiscedu (basis inferred)`,
    `imputed from account total (wiscedu)` reads `imputed from account
    total (wiscedu, basis inferred)`). Marking twice changes nothing.

    Parameters
    ----------
    label : str or None
        A provenance label.

    Returns
    -------
    str or None
        The marked label; a missing or empty label unchanged.
    """
    phrase = check_bracket_phrase(BASIS_INFERRED)
    if label is None or (not isinstance(label, str) and pd.isna(label)):
        return label
    text = str(label)
    if not text:
        return label
    marked = []
    for part in text.split(TOKEN_SEPARATOR):
        if not part or part in _NOT_SOURCE_PARTS or part in _METHOD_NAMES:
            marked.append(part)
            continue
        head, items = _split_bracket(part)
        listed = [i.strip() for i in items.split(',')] if items else []
        if phrase not in listed:
            listed.append(phrase)
        marked.append(f'{head} ({", ".join(listed)})')
    return TOKEN_SEPARATOR.join(marked)


def find_imputation_methods(label) -> list[str]:
    """Return the internal names of the methods a label names.

    Parameters
    ----------
    label : str or None
        A provenance label, in either form.

    Returns
    -------
    list of str
        Empty for a missing label, an observed value, or an earlier-form
        label that names no method (`fldor+imputed`).
    """
    return list(read_label(label).methods)


def _format_label(label: ProvenanceLabel) -> str:
    """Write a filled cell's label from its parts (for mark_imputed).

    Parameters
    ----------
    label : ProvenanceLabel
        Must be imputed and name at least one method.

    Returns
    -------
    str
        `imputed <phrases>[ (<items>)]`.

    Raises
    ------
    ValueError
        If the label is not imputed or names no method.
    """
    if not label.imputed or not label.methods:
        raise ValueError('Only a filled cell with a method gets a label.')
    phrases, previous = [], ''
    implied: set[str] = set()
    for method in sorted(label.methods, key=_ORDER.__getitem__):
        text = IMPUTATION_METHODS[ImputationMethod(method)]
        implied |= text.implied_sources
        filled = (
            [text.phrase.replace(COLUMN_PLACEHOLDER, c) for c in label.columns]
            if method in _COLUMN_METHODS
            else [text.phrase]
        )
        for phrase in filled:
            preposition, _, rest = phrase.partition(' ')
            phrases.append(rest if preposition == previous else phrase)
            previous = preposition
    items = [
        *(s for s in label.sources if s not in implied),
        *label.details,
        *(f'{_VIA}{lane}' for lane in label.lanes),
        *((_OPEN_ITEM,) if label.open else ()),
        *((_CLIPPED_ITEM,) if label.clipped else ()),
    ]
    text = f'{LABEL_PREFIX}{" and ".join(phrases)}'
    return f'{text} ({", ".join(items)})' if items else text


def mark_imputed(
    route=None,
    method: ImputationMethod | str | None = None,
    *,
    detail: str | None = None,
    lane: str | None = None,
    open_only: bool = False,
    column: str | None = None,
) -> str:
    """Return the label of a cell openplaces filled.

    The only writer of the word `imputed`. *route* is what the value
    came from: a source (`fldor`), a union of sources
    (`massgis+otherroll`), or a label already marked, whose methods and
    bracket items are kept and to which *method* is added (a value built
    from parts filled two ways names both). Marking a marked label again
    with a method it names, or with none, returns it unchanged.

    Parameters
    ----------
    route : str, ProvenanceLabel or None
        The source or label the value came from, or a label already
        read (:func:`read_label`) and changed by the caller.
    method : ImputationMethod or str, optional
        How the value was filled. Omitted only where no method is known
        (a value carried from references curated before methods were
        named): a route that is not a label then keeps the earlier
        form, `<route>+imputed`. Every writer of a new fill names one.
    detail : str, optional
        A bracket item in words (`peers by street and city`), one of
        :data:`openplaces.core.bracket_phrases.BRACKET_PHRASES`.
    lane : str, optional
        An entity the value was carried through (`parcel`).
    open_only : bool, optional
        Learned from open values only (default False).
    column : str, optional
        The column a column rule read (`occupancy_type`); required with
        that method, which names it in words (`imputed from occupancy
        type`).

    Returns
    -------
    str
        The label.

    Raises
    ------
    UnknownImputationMethodError
        If *method* is not a vocabulary name.
    UnknownBracketPhraseError
        If *detail* is not a listed bracket phrase.
    ValueError
        If neither a route nor a method is given, which would write the
        marker alone.
    """
    name = None if method is None else check_imputation_method(method)
    if detail is not None:
        detail = check_bracket_phrase(detail)
    if (name in _COLUMN_METHODS) != (column is not None):
        raise ValueError(
            'A column rule names the column it read (column=), and only '
            f'a column rule does; got method {name!r}, column {column!r}.'
        )
    if isinstance(route, ProvenanceLabel):
        read, empty = route, route == ProvenanceLabel()
    else:
        empty = route is None or (not isinstance(route, str) and pd.isna(route))
        empty = empty or str(route) == ''
        read = ProvenanceLabel() if empty else read_label(str(route))
    if empty and name is None:
        raise ValueError(
            'mark_imputed needs a route or a method: a label of the marker '
            'alone does not say how the cell was filled.'
        )
    extra = not (name is None and detail is None and lane is None and not open_only)
    if read.imputed and not extra and isinstance(route, str):
        return route
    if name is None and not read.methods:
        if not isinstance(route, str):
            raise ValueError('A read label without a method needs one.')
        # The earlier form, kept where no method is known: a value
        # carried from references curated before methods were named
        # (io/curator/evidence.py, _cross_label).
        return f'{route}{TOKEN_SEPARATOR}{IMPUTED_MARKER}'
    return _format_label(
        replace(
            read,
            imputed=True,
            methods=_unique([*read.methods, *((name,) if name else ())]),
            details=_unique([*read.details, detail]),
            lanes=_unique([*read.lanes, lane]),
            open=read.open or open_only,
            columns=_unique(
                [*read.columns, None if column is None else _column_words(column)]
            ),
        )
    )


def mark_open(label) -> str:
    """Return a filled cell's label marked as learned from open values.

    Parameters
    ----------
    label : str
        A label from :func:`mark_imputed`.

    Returns
    -------
    str
    """
    return mark_imputed(label, open_only=True)


def connector_token(connector: str, model: str | None = None) -> str:
    """Return the route token for a value a connector produced.

    Decided once here rather than per connector, so every spoke spells
    its provenance the same way and the hub can tell a connector's token
    from a source's. The connector name is its distribution name
    (``openplaces-valuation``); the model part is the connector's own
    identifier for the specification that produced the value.

    Parameters
    ----------
    connector : str
        The connector's distribution name.
    model : str, optional
        The connector's identifier for the producing model. Omitted for
        a connector with a single output.

    Returns
    -------
    str
        ``{connector}:{model}``, or ``{connector}`` alone.

    Raises
    ------
    ValueError
        If either part contains a token separator.
    """
    for part in (connector, model):
        if part and (TOKEN_SEPARATOR in part or CONNECTOR_SEPARATOR in part):
            raise ValueError(
                f'{part!r} may not contain {TOKEN_SEPARATOR!r} or '
                f'{CONNECTOR_SEPARATOR!r}, which the token grammar reserves.'
            )
    if not connector:
        raise ValueError('A connector token needs a connector name.')
    return f'{connector}{CONNECTOR_SEPARATOR}{model}' if model else connector


def _is_imputed_text(text: str) -> bool:
    return any(
        part == IMPUTED_MARKER or part.startswith(LABEL_PREFIX)
        for part in text.split(TOKEN_SEPARATOR)
    )


def _carried_through(text: str, lane: str) -> bool:
    first = text.split(TOKEN_SEPARATOR, 1)[0]
    if first.startswith(LABEL_PREFIX):
        return lane in read_label(first).lanes
    return text.startswith(lane)


def is_carried_through(values, lane: str) -> pd.Series:
    """Return a boolean Series flagging values carried from an entity.

    True for a label of the earlier form that starts with *lane*
    (`parcel.massgis`, `parcel+usaddress`, `parcel.<tier>+imputed`) and
    for a filled cell's label whose bracket says `via <lane>`
    (`imputed from area rate (massgis, via parcel)`): the test readers
    made with `startswith('parcel')` before filled cells were labeled
    in words. Each distinct label is read once.

    Parameters
    ----------
    values : array-like
        Provenance labels.
    lane : str
        An entity name (`parcel`).

    Returns
    -------
    pandas.Series
    """
    series = pd.Series(values)
    codes, uniques = pd.factorize(series.astype(object))
    flags = np.array(
        [_carried_through(str(u), lane) for u in uniques] + [False], dtype=bool
    )
    return pd.Series(flags[codes], index=series.index, dtype=bool)


def is_imputed(values) -> pd.Series:
    """Return a boolean Series flagging labels of cells openplaces filled.

    One rule for both forms: a `+` part is `imputed` (the earlier form,
    `fldor+imputed`) or starts with `imputed ` (`imputed from zip`).
    Never a substring, so a source legitimately named e.g.
    `imputed_rates` is not mistaken for one. Missing labels are False:
    unknown provenance is not a claim that the value was derived. Each
    distinct label is read once.

    Parameters
    ----------
    values : array-like
        Provenance labels.

    Returns
    -------
    pandas.Series
        True where the label marks a filled cell.
    """
    series = pd.Series(values)
    codes, uniques = pd.factorize(series.astype(object))
    flags = np.array([_is_imputed_text(str(u)) for u in uniques] + [False], dtype=bool)
    return pd.Series(flags[codes], index=series.index, dtype=bool)
