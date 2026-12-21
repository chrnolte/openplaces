"""Registered curation step that decides a lot's land-use class.

A lot's `land_use_class` is the use its assessor states, read through
one ordered table to the common vocabulary (maintainer's ruling L1,
2026-12-09, plans/land-use-class-one-deciding-step.md). The statement
itself stays on the lot, unaltered, in the `tax_class_*` columns the
harmonize stage carries from the roll (`tax_class_code`,
`tax_class_description`, and their combined label `tax_class_text`).

Why a table and nothing else. The class used to be voted from the
label, NSI points, FEMA outlines, footprint shapes and value shares,
then filled by a second vote over modeled occupancy groups; the
result mixed stated use, modeled occupancy and built form under one
name. A table row is a fixed statement about a word ("RESIDENTIAL
CONDO means Condominium"), applied in order, first match wins, as the
translation tables of `translate_descriptions` are. A lot whose
assessor states nothing has no class; its buildings keep their own
`occupancy_type`, which the building curate decides from its own
evidence.

Why the lot also reads its own attached statement. A lot whose label
states a house or only a residential use takes Townhome where a
building linked to it is attached (ruling TH1, 2026-12-09), and also
where its own roll texts state an attached house (ruling LU1,
2026-12-10). A roll states townhouses on lots that have no building
of their own in the building spine (none whose dominant lot they
are), so the building reading alone cannot reach them.
Measured 2026-12-09 on US-MD-MO: 62,073 lots state a townhouse, 177 have a building.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from openplaces.core.provenance import LABEL_NOT_READ, STOP_ROW_PHRASE
from openplaces.io.curator import CurateState, _register, get_entities
from openplaces.io.curator.attached import (
    NATIONAL_WORDS,
    load_attached_words,
    roll_states_attached,
)
from openplaces.io.curator.indicators import as_matchable_text
from openplaces.io.curator.translation import (
    KEYWORDS_TOKEN,
    OVERRIDE_TOKEN,
    TranslationRule,
    _keywords_path,
    first_match,
    load_translation_table,
)

#: The separator between the labels of a lot's several properties, as
#: the parcel spine joins them. Each label is read on its own, and the
#: lot takes a class only where every label that a row reads agrees.
LABEL_SEPARATOR = ' + '

#: The columns whose `_source` sidecars name the roll a label came
#: from, so a delivery can withhold a class a restricted roll stated.
STATED_USE_COLUMNS = ('tax_class_description', 'tax_class_group', 'tax_class_code')

#: The lot's roll texts the attached reading takes: its label in words
#: and its structure description, which the building curate copies
#: onto each building as `tax_class_text_parcel` and
#: `building_style_parcel`.
ATTACHED_WORDS = ('tax_class_text', 'building_style')

#: The classes a lot keeps as Townhome where a building on it is
#: attached or its own roll texts state an attached house: the label
#: states a house, or only that the use is residential, and does not
#: say which kind.
ATTACHED_CLASSES = ('Single-Family', 'Residential')

#: The class such a lot takes, and the token its sidecar adds.
ATTACHED_CLASS = 'Townhome'
ATTACHED_TOKEN = 'attached'

# A row's reading: a class, a stop (no class), or nothing read.
_STOP = object()


def _code_specs(codes) -> list[dict]:
    """The code tables in order, each `{column, table, recipe}`."""
    if not codes:
        return []
    specs = [codes] if isinstance(codes, dict) else list(codes)
    for spec in specs:
        if not isinstance(spec, dict) or not {'column', 'table', 'recipe'} <= set(spec):
            raise ValueError(
                f'classify_land_use: each codes entry needs a column, a table '
                f'and the recipe beside which the table lies; got {spec!r}.'
            )
    return specs


def _code_table_path(spec: dict) -> str:
    """`<recipe>_<table>.csv` beside the patch recipe that sets it.

    A state's code table lies in the state's own patch folder, never
    beside the national recipe, which names no place
    (`tests/recipe/test_national_recipes_name_no_place.py`).
    """
    from openplaces.io.curator.translation import source_override_path

    path = source_override_path(spec['recipe'], spec['table'])
    if path is None:
        raise FileNotFoundError(
            f'classify_land_use: no table {spec["table"]!r} beside recipe '
            f'{spec["recipe"]!r}.'
        )
    return str(path)


def _land_use_reads(args) -> list[str]:
    """The stated-use columns, the code columns and the gate columns."""
    from openplaces.io.curator.indicators import indicator_columns

    columns = [args.get('column') or 'tax_class_text']
    columns += [spec['column'] for spec in _code_specs(args.get('codes'))]
    for group in args.get('unread_where') or ():
        columns += indicator_columns([{'indicators': list(group)}])
    columns += [f'{c}_source' for c in STATED_USE_COLUMNS]
    columns += list(args.get('attached_words') or ATTACHED_WORDS)
    return columns


def _building_reads(args) -> list[str]:
    """The building spine columns the attached reading takes."""
    if not args.get('building_recipe_id'):
        return []
    return ['footprint_id', 'n_parcels_per_building', 'parcel_id']


def _attached_lots(
    state: CurateState, building_recipe_id: str, words, rule_sets
) -> pd.Series:
    """Per lot, whether a building linked to it is attached."""
    from openplaces.io.curator.account_values import _building_overlaps
    from openplaces.io.curator.attached import attached_lots

    curated = state.curated
    pairs = _building_overlaps(state, building_recipe_id)
    if pairs is None or pairs.empty:
        return pd.Series(False, index=curated.index)
    buildings = get_entities(
        building_recipe_id,
        state.admin_id,
        columns=_building_reads({'building_recipe_id': building_recipe_id}),
    )
    buildings.index = pd.Index(buildings.index).astype(str)
    buildings = buildings[~buildings.index.duplicated()]
    return attached_lots(curated, list(words), rule_sets, buildings, pairs)


def _read_label(value: str, rules: tuple[TranslationRule, ...]):
    """One label's reading: its class, `_STOP`, or None where no row reads it.

    A label joined from several properties' labels is read part by
    part. Parts no row reads say nothing; the parts that are read must
    agree, as `aggregate_from_entities`' `agree` reduction does. Parts
    that disagree read as a stop: the lot states two uses, and the
    table does not choose between them.
    """
    readings = []
    for part in str(value).split(LABEL_SEPARATOR):
        rule = first_match(part, rules)
        if rule is not None:
            readings.append(_STOP if rule.target is None else rule.target)
    distinct = list(dict.fromkeys(readings))
    if not distinct:
        return None
    if len(distinct) > 1:
        return _STOP
    return distinct[0]


def _unread_rows(curated: pd.DataFrame, unread_where) -> pd.Series:
    """Rows where any group of indicators holds in full."""
    from openplaces.io.curator.indicators import evaluate_indicator

    unread = pd.Series(False, index=curated.index)
    for group in unread_where or ():
        holds = pd.Series(True, index=curated.index)
        for indicator in group:
            holds &= evaluate_indicator(curated, indicator)
        unread |= holds
    return unread


def _source_ids(curated: pd.DataFrame) -> pd.Series:
    """The roll ids the stated-use sidecars name, joined with `+`, per row."""
    ids = pd.Series('', index=curated.index, dtype=object)
    for column in STATED_USE_COLUMNS:
        side = f'{column}_source'
        if side not in curated.columns:
            continue
        values = curated[side].astype('string')
        present = (values.notna() & values.ne('')).to_numpy(dtype=bool, na_value=False)
        # A sidecar with no id on any row adds nothing. It is skipped
        # because adding an empty selection fails: pandas types the
        # empty left side as null, which has no string join.
        if not present.any():
            continue
        joined = ids[present].where(ids[present].eq(''), ids[present] + '+')
        ids.loc[present] = joined + values[present].astype(object)

    def unique(label: str) -> str:
        return '+'.join(dict.fromkeys(p for p in label.split('+') if p))

    lookup = {label: unique(label) for label in ids.unique()}
    return ids.map(lookup)


# Writes the class on every row (a class, or empty), so it decides the
# column: the lot chain's one decider of land_use_class.
@_register(
    'classify_land_use',
    phase='infer',
    reads=[_land_use_reads],
    writes=['{output}', '{output}_source'],
    decides=['{output}'],
    reads_from={'building_recipe_id': [_building_reads]},
)
def classify_land_use(
    state: CurateState,
    output: str = 'land_use_class',
    column: str = 'tax_class_text',
    keywords: str = 'land-use-class-keywords',
    codes: dict | list[dict] | None = None,
    unread_where: list[list[dict]] | None = None,
    building_recipe_id: str | None = None,
    attached_words: list[str] = ATTACHED_WORDS,
    attached_tables: list[dict] = (NATIONAL_WORDS,),
    attached_classes: list[str] = ATTACHED_CLASSES,
) -> CurateState:
    """Write a lot's land-use class from the use its assessor states.

    Each lot's stated use is read through one ordered table, and the
    first row that reads it decides:

    1. *codes*: a state's code tables, in order, each against its own
       column (`tax_class_code` in New Jersey, the property class list
       in `tax_class_description` in Wisconsin). A state patch sets
       them; a source whose codes the harmonize stage already
       translated into words has none here, so no code is read twice.
    2. *keywords*: the national keyword table, against *column*, the
       label in words with raw codes withheld (`tax_class_text`).

    A row with a class writes it: a building type where the label
    names one (Single-Family, Townhome, Retail), else the group the
    label names (Residential, Commercial, Agricultural). A row with an
    empty class is a stop row: the label is read and states no use
    (an exemption, an owners' association), and no later row is
    consulted. A label nothing reads leaves the class empty.

    3. *Attached houses*: a lot whose class is one of
       *attached_classes* (the label states a house, or only a
       residential use) takes Townhome where either holds:

       a. A building linked to it is attached (maintainer's ruling
          TH1, 2026-12-09): any building the building geospine's
          overlay links to the lot is attached by the two rules of
          :func:`~openplaces.io.curator.attached.flag_attached_buildings`
          (the roll states it; the outline lies on two or more lots).
          This curate runs before the building curate, so it applies
          those same rules, through the same function and word
          tables, to the same inputs: the building spine's links and
          each building's dominant lot's texts. Set by
          *building_recipe_id*.
       b. The lot's own roll texts (*attached_words*) state an
          attached house, read through the same word tables
          (maintainer's ruling LU1, 2026-12-10). This route needs no
          building spine: a roll states townhouses on lots that have
          no building of their own there.

       A lot of any other class (Vacant, Multi-Family, Condominium,
       or none) is never turned.

    Nothing else is read: no modeled occupancy, value or count. A lot
    whose assessor states nothing has no class, attached or not.

    A lot's label joins its properties' labels with " + ". Each part is
    read on its own and the lot takes the class only where every part
    that a row reads agrees (`_read_label`). The reduction runs on the
    lot because the lot carries every property's label; property
    spines in several units carry codes only, or no rows, so a
    property-level class reduced with `agree` would leave most lots
    there without one (measured in the plan).

    `{output}_source` names the rolls the label came from (the
    `tax_class_*_source` sidecars) and the kind of table that decided:
    `override` for a state's code table, `keywords` for the national
    table (`wiscedu+override`), followed by `attached` where either
    attached route made the class Townhome (`srca+keywords+attached`;
    one token for both routes). Where a stop row read the label, the
    class is empty and the sidecar reads `names no class`; where a
    label was there and no row read it, `label not read`. A lot with
    no label gets no sidecar.

    Parameters
    ----------
    output : str, optional
        The class column (default `land_use_class`). Replaced whole.
    column : str, optional
        The stated use in words (default `tax_class_text`).
    keywords : str, optional
        The national table beside the curate recipe, by its suffix
        (default `land-use-class-keywords`): columns `pattern`,
        `match_type` (contains, regex, exact; case is ignored) and the
        class column named *output*; an empty class is a stop row.
    codes : dict or list of dict, optional
        A state's code tables, each `{column: <stated-use column>,
        table: <suffix>, recipe: <id of the state's patch recipe>}`,
        read in order before *keywords*. The table is
        `<recipe>_<suffix>.csv` beside that patch recipe, so a state's
        codes stay in the state's own folder.
    unread_where : list of list of dict, optional
        Rows whose label is not read: each entry a list of indicators
        (:func:`~openplaces.io.curator.indicators.evaluate_indicator`)
        that must all hold. A state patch sets it for polygons that are
        not tax lots (a road or water polygon with no roll record).
    building_recipe_id : str, optional
        The building spine whose links and outlines the building route
        (3a) takes (`US_building-spine-2026`). None skips that route;
        the lot's own statement (3b) is read either way.
    attached_words : list of str, optional
        The lot's roll texts both attached routes read (default its
        label in words and its structure description). A column the
        frame lacks is skipped.
    attached_tables : list of dict, optional
        The attached-house word tables, as
        :func:`~openplaces.io.curator.attached.flag_attached_buildings`
        reads them (default the national table of the unit's
        country). A patch that gives
        the building curate its own words gives them here too.
    attached_classes : list of str, optional
        The classes an attached reading turns into Townhome (default
        Single-Family and Residential).

    Raises
    ------
    ValueError
        If a codes entry names no column, table or recipe, or an
        *attached_tables* entry names no recipe or table.
    FileNotFoundError
        If a table is not where its entry says.
    """
    from openplaces.io.curator.provenance import source_column

    curated = state.curated
    tables = [
        (
            spec['column'],
            load_translation_table(_code_table_path(spec), output),
            OVERRIDE_TOKEN,
        )
        for spec in _code_specs(codes)
    ]
    national = load_translation_table(str(_keywords_path(state, keywords)), output)
    tables.append((column, national, KEYWORDS_TOKEN))

    result = pd.Series(pd.NA, index=curated.index, dtype=object)
    kinds = pd.Series(pd.NA, index=curated.index, dtype=object)
    stopped = pd.Series(False, index=curated.index)
    has_label = pd.Series(False, index=curated.index)
    unread = _unread_rows(curated, unread_where)
    for input_column, rules, kind in tables:
        if input_column not in curated.columns:
            continue
        text = as_matchable_text(curated[input_column])
        has_label |= text.notna()
        open_rows = result.isna() & ~stopped & ~unread & text.notna()
        if not open_rows.any():
            continue
        values = text[open_rows]
        lookup = {v: _read_label(v, rules) for v in values.unique()}
        readings = values.map(lookup)
        is_stop = readings.map(lambda r: r is _STOP).astype(bool)
        is_class = readings.notna() & ~is_stop
        result.loc[readings.index[is_class]] = readings[is_class]
        kinds.loc[readings.index[is_class]] = kind
        stopped.loc[readings.index[is_stop]] = True

    # Two routes to an attached lot, one token: the lot's own roll
    # texts (ruling LU1), and a building linked to it (ruling TH1).
    rule_sets = load_attached_words(list(attached_tables), state.admin_id)
    present = [c for c in attached_words if c in curated.columns]
    stated = roll_states_attached(curated[present], rule_sets).to_numpy()
    linked = np.zeros(len(curated), dtype=bool)
    if building_recipe_id:
        linked = _attached_lots(
            state, building_recipe_id, attached_words, rule_sets
        ).to_numpy()
    to_townhome = result.isin(list(attached_classes)) & (stated | linked)
    result.loc[to_townhome] = ATTACHED_CLASS
    kinds.loc[to_townhome] = kinds[to_townhome].astype(str) + f'+{ATTACHED_TOKEN}'
    n_attached = int(to_townhome.sum())
    n_stated_only = int((to_townhome & stated & ~linked).sum())

    curated[output] = pd.Categorical(result)
    ids = _source_ids(curated)
    side = pd.Series(pd.NA, index=curated.index, dtype=object)
    labelled = has_label & ~unread
    not_read = labelled & result.isna() & ~stopped
    for mask, token in (
        (result.notna(), kinds),
        (stopped, pd.Series(STOP_ROW_PHRASE, index=curated.index)),
        (not_read, pd.Series(LABEL_NOT_READ, index=curated.index)),
    ):
        prefix = ids[mask].where(ids[mask].eq(''), ids[mask] + '+')
        side.loc[mask] = prefix + token[mask].astype(str)
    curated[source_column(output)] = pd.Categorical(side)
    state.curated = curated

    if state.verbose:
        print(
            f'  classify_land_use: {int(result.notna().sum()):,} classes, '
            f'{int(stopped.sum()):,} stop rows, {int(not_read.sum()):,} '
            f'labels not read, of {len(curated):,} lots; {n_attached:,} '
            f"Townhome as attached, {n_stated_only:,} by the lot's own "
            f'statement alone'
        )
    return state
