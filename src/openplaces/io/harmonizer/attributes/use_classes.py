"""The combined land-use label the parcel classifier votes
on (derive_use_classes).
"""

from __future__ import annotations

import pandas as pd

from openplaces.core.tax_class import TAX_CLASS_PARTS, TAX_SUBCLASS_PARTS
from openplaces.io.harmonizer import HarmonizeState, _register

#: The label's parts when the recipe names none: each part's text
#: columns (the source's words, then a crosswalk's translation), then
#: its raw code.
DEFAULT_USE_COLUMNS = (
    (list(TAX_CLASS_PARTS), 'tax_class_code'),
    (list(TAX_SUBCLASS_PARTS), 'tax_subclass_code'),
)


def _flatten(entry) -> list[str]:
    """The column names of one part, text alternatives first."""
    if isinstance(entry, str):
        return [entry]
    names = []
    for item in entry:
        names += [item] if isinstance(item, str) else list(item)
    return names


def _use_columns(arguments) -> list[str]:
    """Every column the label's parts may read, alternatives included."""
    return [
        column
        for entry in (arguments.get('columns') or DEFAULT_USE_COLUMNS)
        for column in _flatten(entry)
    ]


# Both labels are rebuilt whole from their parts, so the step decides
# them.
@_register(
    'derive_use_classes',
    reads=[_use_columns],
    writes=['{combined_column}', '{labeled_column}'],
    decides=['{combined_column}', '{labeled_column}'],
)
def derive_use_classes(
    state: HarmonizeState,
    combined_column: str = 'tax_class_label',
    columns: list[str] | None = None,
    labeled_column: str | None = 'tax_class_text',
) -> HarmonizeState:
    """Build the tax_class_label label from the assessor's class and subclass.

    Source-specific raw codes are translated into the openplaces
    tax_class_group and tax_subclass_group vocabulary upstream, via a
    ``*-remap.csv`` crosswalk that ``link_by_id``'s auto-discovery
    applies automatically when joining a source that ships one (see
    :func:`~openplaces.io.harmonizer.links._apply_remap_csvs`); a source
    that states its class in words brings tax_class_description and
    tax_subclass_description. This step only combines them into the
    label the parcel land-use classifier groups and votes on, so it
    holds no code vocabulary of its own.

    Falls back to whichever of the class and the subclass reached the
    spine when only one did (e.g. a source, like Florida's DOR use code, with
    no subgroup taxonomy to crosswalk) rather than skipping the whole column
    -- per-row as well as per-column, so a row with one field blank (empty or
    whitespace-only, not just ``NaN``) falls back to the other alone instead
    of producing a degenerate ``' | '`` label.

    Parameters
    ----------
    combined_column : str, optional
        Output combined-label column (default ``tax_class_label``).
    labeled_column : str or None, optional
        Second output carrying the same label built from the crosswalked
        columns alone -- the first name in each group -- and left missing
        where only a raw code was available. Pass None to skip it.

        This is what a keyword ruleset should read. Such rulesets match
        English text, so a raw source code reaching one is inert at best
        and a false match at worst; the coalesced column keeps the codes
        because a code is a sound grouping key for cohort statistics even
        when it is meaningless to a text rule.

    columns : list, optional
        The label's parts, joined in order. Each entry is either a column
        name, or a list of alternative column names coalesced per row --
        the first of them that has a value wins, and the rest are ignored
        for that row. The first item of such a list may itself be a list:
        the part's text columns, coalesced in their order, which
        `labeled_column` reads; the items after it are its raw codes.
        Where the first item is a name, it alone is the text. Defaults
        to ``[[['tax_class_description', 'tax_class_group'],
        'tax_class_code'], [['tax_subclass_description',
        'tax_subclass_group'], 'tax_subclass_code']]``.

        The source's words come before a crosswalk's translation: until
        ruling M38 (2026-11-30) split them, they were one column that a
        crosswalk filled only where the source stated no words.

        The alternative groups exist because land use arrives in whichever
        column the source happens to populate. A source that ships a raw
        code has it crosswalked into the tax_class_group /
        tax_subclass_group vocabulary upstream, so the code contributes
        nothing extra and is
        skipped; but a source whose code has *no* crosswalk (or whose
        crosswalk does not cover that code) would otherwise contribute
        nothing at all, even though the code is perfectly good grouping
        and voting evidence. Galveston County, TX is the measured case:
        no state category code and no crosswalk for its local codes, but
        98% coverage of ``tax_subclass_code``. Coalescing rather than
        appending is what keeps this from fragmenting cohorts -- where the
        crosswalk did fire, the code adds no new label values.

        Listing ``building_style`` alongside them lets counties whose
        land-use text carries no occupancy signal contribute one from
        their structure description -- Sampson County, NC is the
        motivating case: its land-use column is a *land segment* type
        (homesite / cropland / woodland) that matches no land-use keyword,
        while its style column names the structure and identifies
        thousands of manufactured homes the classifier would otherwise
        never see. Note that the combined label is also the grouping key
        for cohort statistics such as ``footprint_area_log_zscore``, so
        adding a high-cardinality column fragments those cohorts; add one
        only where it earns its place.
    """
    if state.spine is None:
        return state
    spine = state.spine

    def _split(entry) -> tuple[list[str], list[str]]:
        """A part's text columns and its fallback columns."""
        if isinstance(entry, str):
            return [entry], []
        entry = list(entry)
        head = entry[0]
        text = [head] if isinstance(head, str) else list(head)
        return text, [c for c in entry[1:] if isinstance(c, str)]

    groups = [_split(entry) for entry in (columns or DEFAULT_USE_COLUMNS)]
    present = []
    for text, fallback in groups:
        text = [c for c in text if c in spine.columns]
        fallback = [c for c in fallback if c in spine.columns]
        if not text and fallback:
            # A part whose text columns are all absent reads its first
            # code as text, as the label did before the text was split.
            text, fallback = fallback[:1], fallback[1:]
        if text:
            present.append((text, fallback))
    if not present:
        if state.verbose:
            flat = [c for text, fallback in groups for c in (*text, *fallback)]
            print(f'  derive_use_classes: none of {flat} on spine; skipping.')
        return state

    def _clean(column: str) -> pd.Series:
        cleaned = spine[column].astype('string').str.strip()
        return cleaned.mask(cleaned.eq(''))

    filled: dict[str, int] = {}

    def _first(columns: list[str]) -> pd.Series:
        """First of *columns* with a value, per row."""
        part = _clean(columns[0])
        for column in columns[1:]:
            part = part.mask(part.isna(), _clean(column))
        return part

    def _coalesce(text: list[str], fallback: list[str]) -> tuple[pd.Series, pd.Series]:
        """First column of the part with a value, per row.

        Returns the coalesced part and the part restricted to its text
        columns, before any raw-code fallback.
        """
        primary = _first(text)
        part = primary
        for column in fallback:
            alternative = _clean(column)
            gap = part.isna() & alternative.notna()
            if gap.any():
                filled[column] = int(gap.sum())
            part = part.mask(gap, alternative)
        return part, primary

    # Join whichever parts a row actually has, so a row missing one field
    # falls back to the others alone rather than producing a degenerate
    # ' | ' label -- per row, not just per column.
    def _join(label, part):
        if label is None:
            return part
        both = label.notna() & part.notna()
        only_part = label.isna() & part.notna()
        label = label.mask(both, label.fillna('') + ' | ' + part.fillna(''))
        return label.mask(only_part, part)

    label = None
    labeled = None
    for text, fallback in present:
        part, primary = _coalesce(text, fallback)
        label = _join(label, part)
        labeled = _join(labeled, primary)

    spine[combined_column] = pd.Categorical(label)
    if labeled_column:
        # The same label with the raw-code fallback withheld. Keyword
        # rulesets match English text ('SINGLE WIDE', 'DUPLEX'), so a raw
        # code reaching them is at best inert and at worst a false match:
        # measured across 45 Eastern NC counties, 17 of 1,941 distinct
        # codes hit a rule, and `03-MFR-CONST(04-COND/TWN/DUP-SFR)` -- a
        # *multi-family* code -- matched the Single-Family rule on its
        # trailing '-SFR', on 9,221 parcels. None fire today only because
        # every county carrying such codes also has a populated crosswalk.
        # Cohort statistics keep the coalesced column: there a code is a
        # perfectly good grouping key, which is what it is good for.
        spine[labeled_column] = pd.Categorical(labeled)
    state.spine = spine
    if state.verbose:
        mapped = int(label.notna().sum())
        print(f'  derive_use_classes: combined {mapped:,d}/{len(spine):,d} parcels')
        for column, count in filled.items():
            print(
                f'    fell back to {column} for {count:,d} row(s) with no '
                f'crosswalked value'
            )
    return state
