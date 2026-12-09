"""The phrases a provenance label's bracket may hold.

A filled cell's label reads `imputed <phrase> (<items>)`
(:mod:`openplaces.core.provenance`); an observed value's label may
carry a bracket of phrases too (`wiscedu (basis inferred)`). An item
without a space is a
source (`fldor`, `openplaces-valuation:et_v2`); every other item is a
phrase from :data:`BRACKET_PHRASES`, the one list of them, each with a
one-line meaning (ruling M35, 2026-11-30). A fixed list keeps the
phrases comparable across units and tables: the same words always mean
the same thing, and a reader can filter on them.

A phrase is fixed (`open values only`) or a template whose last part
names what a step fills in (`peers by <columns>`: `peers by street and
city`). :func:`check_bracket_phrase` refuses any other, and
`provenance.mark_imputed` calls it on every `detail` it writes. A new
phrase is added here, with its meaning, before any step writes it.

A phrase is lowercase words and never holds a comma (the bracket's item
separator), a `+` (which joins whole labels), a bracket, or a score.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BracketPhrase:
    """One phrase a label's bracket may hold, and what it means.

    Parameters
    ----------
    phrase : str
        The words, or a template whose last part is a placeholder in
        angle brackets (`peers by <columns>`).
    meaning : str
        One sentence for a documentation or fact page.
    """

    phrase: str
    meaning: str

    @property
    def head(self) -> str:
        """The fixed words before a template's placeholder."""
        return self.phrase.split('<', 1)[0] if self.is_template else self.phrase

    @property
    def is_template(self) -> bool:
        """Whether the phrase ends in a placeholder a step fills in."""
        return self.phrase.endswith('>') and '<' in self.phrase


#: Every phrase a label's bracket may hold, with its meaning.
BRACKET_PHRASES: tuple[BracketPhrase, ...] = (
    BracketPhrase(
        'peers by <columns>',
        'The rate or share was learned from records sharing these columns '
        '(street, city, use, class, lot size, coverage).',
    ),
    BracketPhrase(
        'other-class peers by <columns>',
        "As peers by, but from records of other classes than the record's own.",
    ),
    BracketPhrase(
        'address point on another building of the lot',
        "The lot's home is counted on another building, which holds the "
        "lot's address point.",
    ),
    BracketPhrase(
        'via <entity>',
        'The value was carried to this record through the named entity '
        '(a parcel, a building).',
    ),
    BracketPhrase(
        'open values only',
        'The estimate was learned only from values a public bundle may carry.',
    ),
    BracketPhrase(
        'clipped to bound',
        "The estimate was held to the delivery's bound for its class.",
    ),
    BracketPhrase(
        'basis inferred',
        'The source does not state whether the value is market, assessed or '
        'taxable; the likeliest basis was inferred (ruling M42).',
    ),
    BracketPhrase(
        'assessed values',
        'The evidence test read the assessed values, the record stating no '
        'market values for it (core.value_basis.read_value_parts_on_one_basis).',
    ),
)

_FORBIDDEN = (',', '+', '(', ')')


class UnknownBracketPhraseError(ValueError):
    """A label was to carry a bracket phrase not in the list."""


def check_bracket_phrase(phrase: str) -> str:
    """Return *phrase* if :data:`BRACKET_PHRASES` lists it.

    Parameters
    ----------
    phrase : str
        A fixed phrase, or a template's words with its placeholder
        filled (`peers by street and city`).

    Returns
    -------
    str
        The phrase, unchanged.

    Raises
    ------
    UnknownBracketPhraseError
        If the phrase is not listed, fills a template with nothing, or
        holds a comma, a `+` or a bracket.
    """
    text = str(phrase)
    if not any(char in text for char in _FORBIDDEN):
        for entry in BRACKET_PHRASES:
            if not entry.is_template and text == entry.phrase:
                return text
            if entry.is_template and text.startswith(entry.head):
                if text[len(entry.head) :].strip():
                    return text
    raise UnknownBracketPhraseError(
        f'{text!r} is not a bracket phrase. Add it, with its meaning, to '
        'openplaces.core.bracket_phrases.BRACKET_PHRASES first; known: '
        f'{", ".join(e.phrase for e in BRACKET_PHRASES)}.'
    )


def describe_bracket_phrases() -> dict[str, str]:
    """Return every bracket phrase and its meaning, in list order.

    Returns
    -------
    dict of str to str
        Phrase (a template keeps its placeholder) to meaning.
    """
    return {entry.phrase: entry.meaning for entry in BRACKET_PHRASES}
