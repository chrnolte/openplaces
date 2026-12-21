"""Registered curation step that marks a building attached to another.

A building's `is_attached` says that it is joined to a neighbor: a
rowhouse, a townhouse, one half of a semi-detached pair (maintainer's
ruling TH1, 2026-12-09, plans/land-use-class-one-deciding-step.md,
section "Attached houses"). Two pieces of evidence decide it, in order,
and neither carries a threshold of its own:

1. The roll states it: the lot's use label or structure description
   names an attached house, read through a table of words
   (`attached-house-keywords` beside the building curate recipe, and
   any table a state's or county's patch adds for its own words).
2. The outline lies on two or more lots: the building's outline, as
   the building geospine overlaid it on the lots, is linked to two or
   more of them.

Why true or nothing, never false. No source states that a house is
detached, and an outline that touches no lot line is no observation
of one: a row drawn as one outline on one lot looks the same. A
building neither piece of evidence reaches has no value.

Why the outline and not the building. The building geospine cuts an
outline over several lots into one building per lot piece where each
piece shows a structure of its own (`split_outlines_at_parcel_lines`),
which is what a row of houses on their own lots looks like. Each piece
then lies on one lot, and its own `n_parcels_per_building` is 1. The
outline still lies on all of them: its pieces stand on two or more
distinct lots. Both counts are read, so a cut row and an uncut one
read alike.

Why no shared-wall test. A wall along an outline on another lot would
find rows drawn on one lot each without crossing a lot line (most of
Washington DC's), but in Florida and Texas it does not tell those from
detached houses drawn close together (measured in the plan); the
ruling leaves it out.
"""

from __future__ import annotations

import pandas as pd

from openplaces.io.curator import CurateState, _register
from openplaces.recipe import NATIONAL_RECIPE, resolve_national_recipe_id

#: The values `{output}_source` takes, one per piece of evidence.
ROLL_STATES_IT = 'roll states it'
OUTLINE_ON_TWO_LOTS = 'outline lies on two or more lots'


#: The national word table, beside the building curate of the unit's
#: country (`recipe: national`, resolved by `load_attached_words`).
NATIONAL_WORDS = {
    'recipe': NATIONAL_RECIPE,
    'table': 'attached-house-keywords',
}


def load_attached_words(tables: list[dict], admin_id=None) -> list[tuple]:
    """Each word table's rules, in reading order.

    Parameters
    ----------
    tables : list of dict
        Each `{recipe: <recipe id>, table: <suffix>}`, the file
        `<recipe>_<suffix>.csv` beside that recipe. A patch's own
        tables come first, the national table last. The recipe
        `national` (`NATIONAL_WORDS`) is the building curate of
        *admin_id*'s country.
    admin_id : str or AdminId, optional
        The unit being curated; needed only for a `national` entry.

    Returns
    -------
    list of tuple of TranslationRule
        One entry per table, in reading order.

    Raises
    ------
    ValueError
        If an entry names no recipe or no table, or names `national`
        for a unit whose country has no building curate.
    FileNotFoundError
        If a table is not beside the recipe its entry names.
    """
    from openplaces.io.curator.translation import (
        load_translation_table,
        source_override_path,
    )

    rule_sets = []
    for spec in tables:
        if not isinstance(spec, dict) or not {'recipe', 'table'} <= set(spec):
            raise ValueError(
                f'attached-house word tables: each entry needs a recipe and '
                f'a table; got {spec!r}.'
            )
        recipe_id = resolve_national_recipe_id(
            spec['recipe'], admin_id, 'building', 'curate', 'openplaces'
        )
        path = source_override_path(recipe_id, spec['table'])
        if path is None:
            raise FileNotFoundError(
                f'attached-house word tables: no table {spec["table"]!r} '
                f'beside recipe {recipe_id!r}.'
            )
        rule_sets.append(load_translation_table(str(path), 'is_attached'))
    return rule_sets


def roll_states_attached(words: pd.DataFrame, rule_sets: list[tuple]) -> pd.Series:
    """Per row, whether a word table reads one of its texts as attached.

    The tables are read in order, each over every column of *words*;
    the first row that reads a text decides it. A row with a class
    reads it as attached; a stop row (empty class) reads it as saying
    nothing, and no later row is consulted for that text.
    """
    from openplaces.core.rulesets import as_matchable_text
    from openplaces.io.curator.translation import first_match

    def reads_attached(text: str) -> bool:
        for rules in rule_sets:
            rule = first_match(text, rules)
            if rule is not None:
                return rule.target is not None
        return False

    stated = pd.Series(False, index=words.index)
    for column in words.columns:
        text = as_matchable_text(words[column])
        present = text.notna()
        if not present.any():
            continue
        values = text[present]
        lookup = {v: reads_attached(v) for v in values.unique()}
        stated.loc[values.index] |= values.map(lookup).astype(bool)
    return stated


def outline_lies_on_two_lots(
    frame: pd.DataFrame,
    outline_column: str = 'footprint_id',
    count_column: str = 'n_parcels_per_building',
    lot_column: str = 'parcel_id',
) -> pd.Series:
    """Per building, whether its outline is linked to two or more lots.

    True where the building's own lot count (*count_column*, the
    building spine's links to lots) is 2 or more, or where the
    buildings cut from its outline (*outline_column*) stand on two or
    more distinct lots (*lot_column*). Both are read off the stored
    links; no geometry is matched here.
    """
    own = pd.Series(False, index=frame.index)
    if count_column in frame.columns:
        count = pd.to_numeric(frame[count_column], errors='coerce')
        own = count.ge(2).fillna(False).astype(bool)
    if outline_column not in frame.columns or lot_column not in frame.columns:
        return own
    outline = frame[outline_column].astype('string')
    lot = frame[lot_column].astype('string')
    known = outline.notna() & lot.notna()
    lots_per_outline = (
        pd.DataFrame({'outline': outline[known], 'lot': lot[known]})
        .groupby('outline')['lot']
        .nunique()
    )
    cut = outline.map(lots_per_outline).fillna(0).ge(2).astype(bool)
    return own | cut


def decide_attached(stated: pd.Series, spans: pd.Series) -> tuple[pd.Series, pd.Series]:
    """`is_attached` and its source from the two pieces of evidence.

    The roll's statement comes first; the outline decides where the
    roll states nothing. Rows neither reaches stay missing.
    """
    value = pd.Series(pd.NA, index=stated.index, dtype='boolean')
    source = pd.Series(pd.NA, index=stated.index, dtype=object)
    value[spans] = True
    source[spans] = OUTLINE_ON_TWO_LOTS
    value[stated] = True
    source[stated] = ROLL_STATES_IT
    return value, source


def _attached_reads(args) -> list[str]:
    return [
        *(args.get('words') or ()),
        args.get('outline_column') or 'footprint_id',
        args.get('count_column') or 'n_parcels_per_building',
        args.get('lot_column') or 'parcel_id',
    ]


# Writes the flag on every row (true, or missing), so it decides the
# column: the building chain's one decider of is_attached.
@_register(
    'flag_attached_buildings',
    phase='infer',
    reads=[_attached_reads],
    writes=['{output}', '{output}_source'],
    decides=['{output}'],
)
def flag_attached_buildings(
    state: CurateState,
    output: str = 'is_attached',
    words: list[str] = ('tax_class_text_parcel', 'building_style_parcel'),
    tables: list[dict] = (NATIONAL_WORDS,),
    outline_column: str = 'footprint_id',
    count_column: str = 'n_parcels_per_building',
    lot_column: str = 'parcel_id',
) -> CurateState:
    """Mark the buildings joined to a neighbor (`is_attached`).

    The first piece of evidence that holds decides:

    1. The roll states it: a word table reads one of *words* (the
       lot's use label in words and its structure description, as the
       building copied them from its lot) as an attached house. Source
       `roll states it`.
    2. The outline lies on two or more lots
       (:func:`outline_lies_on_two_lots`). Source `outline lies on two
       or more lots`.

    Every other building has no value: no source states "detached".

    The outline's lots are the building geospine's links, which keep a
    lot only where the overlap is at least 10 m2 and at least 1/6 of
    the outline's largest overlap, and which snap an outline that
    merely straddles its neighbor's lot in a displaced layer back to
    its own lot (`link_to_reference` in the footprint geospine,
    `snap_chained_links`). Those are the links' thresholds, inherited
    here; this step adds none.

    Parameters
    ----------
    output : str, optional
        The flag column (default `is_attached`). Replaced whole.
    words : list of str, optional
        The roll's texts to read (default the lot's label in words and
        its structure description, as copied onto the building). A
        column the frame lacks is skipped.
    tables : list of dict, optional
        The word tables in reading order, each `{recipe: <recipe id>,
        table: <suffix>}`, the file `<recipe>_<suffix>.csv` beside that
        recipe (default the national `attached-house-keywords` beside
        the building curate of the unit's country, `NATIONAL_WORDS`).
        Columns `pattern`, `match_type`
        (contains, regex, exact; case is ignored) and `is_attached`
        (`true`, or empty for a stop row). A state's or county's patch
        lists its own table before the national one, so its words stay
        in its own folder.
    outline_column, count_column, lot_column : str, optional
        The building's outline id, its count of linked lots and its
        dominant lot.

    Raises
    ------
    ValueError
        If a tables entry names no recipe or no table.
    FileNotFoundError
        If a word table is not where its entry says.
    """
    from openplaces.io.curator.provenance import source_column

    curated = state.curated
    rule_sets = load_attached_words(list(tables), state.admin_id)
    present = [c for c in words if c in curated.columns]
    stated = roll_states_attached(curated[present], rule_sets)
    spans = outline_lies_on_two_lots(curated, outline_column, count_column, lot_column)
    value, source = decide_attached(stated, spans)
    curated[output] = value
    curated[source_column(output)] = pd.Categorical(source)
    state.curated = curated

    if state.verbose:
        print(
            f'  flag_attached_buildings: {int(stated.sum()):,} the roll states, '
            f'{int((spans & ~stated).sum()):,} by the outline alone, of '
            f'{len(curated):,} buildings'
        )
    return state


def attached_lots(
    lots: pd.DataFrame,
    words: list[str],
    rule_sets: list[tuple],
    buildings: pd.DataFrame,
    pairs: pd.DataFrame,
) -> pd.Series:
    """Per lot, whether a building linked to it is attached.

    The lot reads `is_attached` from its buildings: true where any
    building the overlay links to the lot is attached by
    :func:`flag_attached_buildings`' two rules. The parcel curate runs
    before the building curate, so it applies the same two rules to
    the same inputs here: a building's roll texts are its dominant
    lot's (*words* on *lots*), its outline's lots are read off the
    building spine.

    Parameters
    ----------
    lots : pandas.DataFrame
        The curated lots, indexed by lot id.
    words : list of str
        The lot's roll texts (its label in words, its structure
        description).
    rule_sets : list of tuple
        :func:`load_attached_words`' result.
    buildings : pandas.DataFrame
        The building spine, indexed by building id, with `footprint_id`,
        `n_parcels_per_building` and `parcel_id`.
    pairs : pandas.DataFrame
        The overlay's link-labeled pairs, columns `building` and `lot`.

    Returns
    -------
    pandas.Series
        Boolean, on *lots*' index.
    """
    lot_index = pd.Index(lots.index).astype(str)
    present = [c for c in words if c in lots.columns]
    stated_lot = pd.Series(
        roll_states_attached(lots[present], rule_sets).to_numpy(), index=lot_index
    )
    stated_lot = stated_lot[~stated_lot.index.duplicated()]
    dominant = buildings['parcel_id'].astype('string')
    stated = dominant.map(stated_lot).fillna(False).astype(bool)
    spans = outline_lies_on_two_lots(buildings)
    attached = stated | spans
    hit = attached[attached].index.astype(str)
    linked = pairs[pairs['building'].astype(str).isin(hit)]
    lots_hit = set(linked['lot'].astype(str))
    return pd.Series(lot_index.isin(list(lots_hit)), index=lots.index)
