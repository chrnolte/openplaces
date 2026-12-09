"""The national US recipes name no state or county.

Target architecture 2.7 (plans/target-architecture-and-audit-order.md):
the general rule sits in the national recipe, state and county
exceptions in patch recipes at their scope (recipes/README.md). Until a
global recipe layer exists, nothing under `recipes/US/_all/` may name a
state or county, which this test checks against an allowlist of
today's violations that only shrinks
(plans/national-recipes-name-no-place.md).

What counts as naming a place, in parsed YAML (comments are not read)
and in the sidecar files beside the national recipes:

- an admin id below the country (`US-NC`, `US-NC-CUR`) in a key or a
  value, outside prose keys (`description`, `notes`, `license`);
- a state postal code or a state name as a whole value or key (a
  filter value such as `values: [TX]`), never inside a longer string;
- a comparison of a FIPS column with a literal
  (`admin2_id_admin1 in ['37']`); a range bound such as `<= '56'`,
  which separates the states from the territories, is not one;
- a file in the national tree whose name ends in a place token
  (`..._occupancy-group-tax-nc-wak.csv`);
- a sidecar whose rows are keyed by a place (a column such as
  `admin_id`, `scope` or `county_fips`, or a cell that is an admin id,
  a postal code or a state name).

What does not, because the place there is the identity of a source or
data a generic step selects by unit, not a branch of a rule:

- a value equal to the id of an existing, non-patch recipe whose own
  `admin_id` is the place it names (`US-NC_footprint_building-cheer-v0`
  in a list of enrichments: the source exists only there, and the step
  reads it wherever it exists);
- a dataset address, a mapping with `admin_id`, `entity_type` and
  `source` (the validation survey that exists only in North Carolina);
  its `admin_id` and `filename` are the address;
- delivery region ids (`madison-wi`): a coverage declaration, read by
  no rule above;
- a sidecar in `_SCOPED_SIDECARS`, keyed by place and read by a generic
  step that takes the rows covering the unit it runs on (the id
  overrides, the party-type scopes), and the sidecars of the admin
  recipes, which define the place ids themselves.
"""

from __future__ import annotations

import csv
import fnmatch
import re
from functools import cache
from pathlib import Path

import pytest
import yaml

from openplaces.path import BUNDLED_RECIPES_DIR

NATIONAL = BUNDLED_RECIPES_DIR / 'US' / '_all'
_STATES_CSV = (
    BUNDLED_RECIPES_DIR / '_all' / 'admin' / 'spine' / '2026'
) / 'admin-spine-2026_admin2.csv'

#: Patterns .gitignore keeps out of git in the national tree. The
#: files are held under licence review (AGENTS.md, restricted-licence
#: sources) and exist on some machines only, so they are not read.
_UNTRACKED = ('*shovels*', '*validation-references*')

#: Keys whose values are prose, where a place is a measurement's scope
#: or a citation, not a rule.
_PROSE_KEYS = frozenset(
    {
        'description',
        'notes',
        'note',
        'license',
        'regenerate_hint',
        'attribution',
        'citation',
    }
)

_ADMIN_ID = re.compile(r'(?<![A-Za-z0-9])US-[A-Z]{2}(?:-[A-Z0-9]{1,4})?(?![A-Za-z0-9])')
_RECIPE_REFERENCE = re.compile(r'(US-[A-Z]{2}(?:-[A-Z0-9]+)?)_\S+')
_FIPS_FILTER = re.compile(
    r'\b(admin\d_id_admin1|\w*fips\w*|statefp|countyfp|geoid)\s*'
    r'(==|!=|\bnot\s+in\b|\bin\b)\s*'
    r'(\[[^\]]*\]|\([^)]*\)|\'[^\']*\'|"[^"]*")',
    re.IGNORECASE,
)
_PLACE_KEY_COLUMN = re.compile(
    r'admin\d?_id(_admin1)?|scope|state(_code|_fips|_name)?'
    r'|county(_fips|_name)?|fips|statefp|countyfp|geoid'
)

#: Sidecars beside a national recipe whose rows are keyed by a place,
#: with the key column and the generic step that reads them. Each step
#: takes only the rows covering the unit it runs on, so the place is a
#: row's key, as in a patch, and no rule branches on it. A new
#: place-keyed sidecar fails the test until it is listed here with the
#: step that reads it.
_SCOPED_SIDECARS = {
    'US_parcel_id-overrides': (
        'admin_id',
        'io.ingester.table_ids reads the rows of the unit it ingests',
    ),
    'US_property_id-overrides': (
        'admin_id',
        'io.ingester.table_ids reads the rows of the unit it ingests',
    ),
    'US_transaction_id-overrides': (
        'admin_id',
        'io.ingester.table_ids reads the rows of the unit it ingests',
    ),
    'US_parcel-openplaces-2026_party-type-name-rules': (
        'scope',
        'classify_party_type applies a rule where its scope covers the unit',
    ),
    'US_parcel-openplaces-2026_party-type-organizations': (
        'scope',
        'classify_party_type applies a name where its scope covers the unit',
    ),
    'US_parcel-openplaces-2026_party-type-registered-nonprofits': (
        'scope',
        'classify_party_type applies a name where its scope covers the unit',
    ),
    'US_footprint-cheer-2026_appraisal-years': (
        'county_fips',
        'the delivery imputation joins each county to its roll year',
    ),
}

#: Values that look like a place but are reviewed codes of a source
#: (a class code that equals a postal code), keyed by (file stem,
#: value), with why. Empty today.
_NOT_A_PLACE: dict[tuple[str, str], str] = {}

_NEW_ENGLAND_FILTER = "admin2_id_admin1 not in ['09', '23', '25', '33', '44', '50']"
_GROUP_TAX = 'US_parcel-openplaces-2026_occupancy-group-tax'

#: Today's violations, (file stem, kind, text) with why. Only shrinks:
#: an entry that no longer matches fails the test as a new violation
#: does. Where each should move is in
#: plans/national-recipes-name-no-place.md.
_ALLOWLIST = {
    ('US_footprint-fema-2023', 'admin id', 'US-DC'): (
        'ingest: DC pinned to the 2025-06-06 release (FEMA heights)'
    ),
    ('US_footprint-fema-2023', 'admin id', 'US-WI'): (
        'ingest: WI pinned to the 2025-06-06 release (FEMA heights)'
    ),
    ('US_footprint-cheer-2026', 'postal code', 'NC'): (
        'curate validation: notebook reference key of the NC permit table'
    ),
    ('US_footprint-cheer-2026', 'postal code', 'TX'): (
        'curate validation: notebook reference key of the TX permit table'
    ),
    **{
        (stem, 'fips filter', _NEW_ENGLAND_FILTER): (
            'admin ingest: New England towns are level 3, so its six '
            'states are left out by FIPS code'
        )
        for stem in (
            'US_admin-census-2021_admin3',
            'US_admin-census-2021_admin4',
            'US_admin-census-2025_admin3',
            'US_admin-census-2025_admin4',
            'US_admin-census-carto20m2025_admin3',
            'US_admin-census-carto500k2025_admin3',
            'US_admin-census-carto500k2025_admin4',
            'US_admin-census-carto5m2025_admin3',
        )
    },
    **{
        (f'{_GROUP_TAX}-{place}', 'place-named file', f'{_GROUP_TAX}-{place}.csv'): (
            f'curate: read only by the US-{place.upper()} patch'
        )
        for place in ('ma', 'ma-bos', 'nc', 'nc-wak', 'tx-har', 'wi')
    },
}


@cache
def _states() -> tuple[frozenset, frozenset]:
    """The US postal codes and state names of the admin spine."""
    codes, names = set(), set()
    with _STATES_CSV.open(encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            admin_id = row['admin2_id']
            if admin_id.startswith('US-'):
                codes.add(admin_id.removeprefix('US-'))
                names.add(row['name'].casefold())
    return frozenset(codes), frozenset(names)


@cache
def _place_token() -> re.Pattern:
    codes = '|'.join(sorted(code.lower() for code in _states()[0]))
    return re.compile(rf'-(?:{codes})(?:-[a-z]{{2,4}})?$')


def _names_a_place_in_file_name(stem: str) -> bool:
    """Whether a file's own part of its name ends in a place token."""
    return bool(_place_token().search(stem.rsplit('_', 1)[-1]))


@cache
def _recipe_paths() -> dict[str, Path]:
    return {path.stem: path for path in BUNDLED_RECIPES_DIR.rglob('*.yaml')}


@cache
def _is_source_reference(value: str) -> bool:
    """Whether a value is the id of a place's own, non-patch recipe."""
    match = _RECIPE_REFERENCE.fullmatch(value)
    path = _recipe_paths().get(value)
    if not match or path is None:
        return False
    recipe = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    return recipe.get('admin_id') == match.group(1) and 'patches' not in recipe


def _is_address(node: dict) -> bool:
    return {'admin_id', 'entity_type', 'source'} <= node.keys()


def _place_kinds(text: str) -> list[tuple[str, str]]:
    """The (kind, text) a whole key or value names, if any."""
    codes, names = _states()
    if _is_source_reference(text):
        return []
    found = [('admin id', match) for match in _ADMIN_ID.findall(text)]
    if text in codes:
        found.append(('postal code', text))
    if text.casefold() in names:
        found.append(('state name', text))
    found.extend(('fips filter', m.group(0)) for m in _FIPS_FILTER.finditer(text))
    return found


def _yaml_findings(stem: str, node, key=None) -> set[tuple[str, str, str]]:
    """Every place a parsed recipe names, as (stem, kind, text)."""
    found = set()
    if key in _PROSE_KEYS:
        return found
    if isinstance(node, dict):
        address = _is_address(node)
        for child_key, value in node.items():
            if isinstance(child_key, str):
                found |= {(stem, k, t) for k, t in _place_kinds(child_key)}
            if address and child_key in ('admin_id', 'filename'):
                continue
            found |= _yaml_findings(stem, value, child_key)
    elif isinstance(node, list):
        for item in node:
            found |= _yaml_findings(stem, item, key)
    elif isinstance(node, str):
        found |= {(stem, k, t) for k, t in _place_kinds(node)}
    return {f for f in found if (f[0], f[2]) not in _NOT_A_PLACE}


def _csv_rows(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as handle:
        lines = [line for line in handle if not line.startswith('#')]
    return list(csv.DictReader(lines))


def _place_keyed(rows: list[dict]) -> bool:
    """Whether a sidecar's rows are keyed by a place."""
    if not rows:
        return False
    codes, names = _states()
    if any(_PLACE_KEY_COLUMN.fullmatch(str(c).strip().lower()) for c in rows[0]):
        return True
    for row in rows:
        for cell in row.values():
            cell = str(cell or '').strip()
            if _ADMIN_ID.fullmatch(cell) or cell in codes or cell.casefold() in names:
                return True
    return False


def _tracked(path: Path) -> bool:
    return not any(fnmatch.fnmatch(path.name, pattern) for pattern in _UNTRACKED)


def _findings() -> set[tuple[str, str, str]]:
    found = set()
    for path in sorted(NATIONAL.rglob('*')):
        if not path.is_file() or not _tracked(path):
            continue
        if path.suffix not in ('.yaml', '.csv'):
            continue
        if _names_a_place_in_file_name(path.stem):
            found.add((path.stem, 'place-named file', path.name))
        if path.suffix == '.yaml':
            data = yaml.safe_load(path.read_text(encoding='utf-8'))
            found |= _yaml_findings(path.stem, data)
        elif path.stem not in _SCOPED_SIDECARS and '_admin-' not in path.stem:
            if _place_keyed(_csv_rows(path)):
                found.add((path.stem, 'place-keyed rows', path.name))
    return found


def test_national_recipes_name_no_place():
    found = _findings()
    new = sorted(found - _ALLOWLIST.keys())
    resolved = sorted(_ALLOWLIST.keys() - found)
    assert not new, (
        'a national recipe names a state or county; move the rule to a '
        f'patch recipe at that scope (recipes/README.md): {new}'
    )
    assert not resolved, f'resolved, remove from the allowlist: {resolved}'


def test_scoped_sidecars_are_keyed_by_place():
    # A registered sidecar that is gone, or no longer keyed by its
    # column, leaves the list.
    for stem, (column, _) in _SCOPED_SIDECARS.items():
        (path,) = NATIONAL.rglob(f'{stem}.csv')
        rows = _csv_rows(path)
        assert column in rows[0], stem
        assert _place_keyed(rows), stem


def test_a_rule_branch_on_a_place_is_found():
    recipe = {
        'admin_id': 'US',
        'description': 'Measured on US-NC-CUR: prose is not read.',
        'pipeline': [
            {
                'step': 'exclude_by_value',
                'where': {'column': 'admin2_id', 'values': ['US-NC']},
            },
            {'step': 'exclude_by_value', 'values': ['TX', 'Texas', 'TXT']},
            {'step': 'filter', 'query': "admin2_id_admin1 in ['37']"},
            {'step': 'filter', 'query': "admin2_id_admin1 <= '56'"},
            {'step': 'set', 'by_unit': {'US-WI-DA': 3}},
        ],
    }
    assert _yaml_findings('fabricated', recipe) == {
        ('fabricated', 'admin id', 'US-NC'),
        ('fabricated', 'postal code', 'TX'),
        ('fabricated', 'state name', 'Texas'),
        ('fabricated', 'fips filter', "admin2_id_admin1 in ['37']"),
        ('fabricated', 'admin id', 'US-WI-DA'),
    }


def test_a_source_of_one_place_is_no_branch():
    recipe = {
        'pipeline': [
            {
                'step': 'merge_enrichments',
                'recipes': [
                    {'recipe_id': 'US-NC_footprint_building-cheer-v0'},
                    {'recipe_id': 'US-NC_footprint_no-such-recipe'},
                ],
            }
        ],
        'validation': {
            'ground_truth': {
                'entity_type': 'footprint',
                'source': 'cheer',
                'admin_id': 'US-NC',
                'filename': 'US-NC_footprint-cheer-fabricated.csv',
            }
        },
        'share': {'delivery': {'regions': ['madison-wi', 'florida-statewide']}},
    }
    # Only the id that names no recipe is a place.
    assert _yaml_findings('fabricated', recipe) == {
        ('fabricated', 'admin id', 'US-NC'),
    }
    assert not _is_source_reference('US-NC_footprint_no-such-recipe')


@pytest.mark.parametrize(
    ('stem', 'expected'),
    [
        ('US_parcel-openplaces-2026_occupancy-group-tax-nc-wak', True),
        ('US_parcel-openplaces-2026_occupancy-group-tax-wi', True),
        ('US_parcel-openplaces-2026_land-use-class-map', False),
        ('US_admin-census-2025_admin3-ids', False),
        ('US_water-waterbody-usgs-nhdhr2023_great-lakes', False),
    ],
)
def test_a_place_token_in_a_file_name(stem, expected):
    assert _names_a_place_in_file_name(stem) is expected


def test_a_sidecar_keyed_by_place():
    assert _place_keyed([{'admin_id': 'US-XX', 'value': '1'}])
    assert _place_keyed([{'code': 'NC', 'label': 'fabricated'}])
    assert not _place_keyed([{'pattern': 'CONDO', 'occupancy_type': 'x'}])
