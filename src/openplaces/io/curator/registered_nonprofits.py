"""Build the registered non-profit list that `classify_party_type` reads.

The list holds only names found in the IRS exempt-organizations
register: its 501(c)(3) public charities with an NTEE code in
`LAND_TRUST_NTEE` (C34) or a land-trust word in the name, and the
organizations PAD-US names as non-profit (NGO) owners of fee land whose
name the register holds under any code, less any name the register
marks as a private foundation and any PAD-US placeholder value. A row
reads `nonprofit_conservation` where its register code in its state
lies in `CONSERVATION_NTEE` (C30, C32, C34, C36), or where it is a PAD-US fee
owner whose register code lies in major group C or D or whose name
holds one of `CONSERVATION_WORDS`, and `nonprofit_other` otherwise.
Each row keeps the state that lists it, so a name matches owners in
that state only (maintainer's rulings M34 x and M34 q2, 2026-11-29).

Why the register decides what enters: a PAD-US owner value can be a
person's name, and a name the register does not hold cannot be shown
to belong to an organization, so it never enters the file.

NTEE codes, as the IRS lists them ("Exempt Organizations Business
Master File Extract (EO BMF)" information sheet, November 2023,
irs.gov/pub/irs-soi/eo-info.pdf, read 2026-11-29): C30 Natural
Resources Conservation and Protection; C32 Water Resource, Wetlands
Conservation and Management; C34 Land Resources Conservation; C35
Energy Resources Conservation and Development; C36 Forest
Conservation. C31 and C33 are not listed. C35 is energy, not land or
natural-resources conservation, so it is left out (architect's
decision, 2026-11-29, for the maintainer to confirm). Major group C is
Environment, D Animal-Related.

Sources, both US government works in the public domain:

- the IRS Exempt Organizations Business Master File extract
  (`eo1.csv` to `eo4.csv`, irs.gov/charities-non-profits/exempt-
  organizations-business-master-file-extract-eo-bmf), read as of the
  posting date given to the build; only `NAME`, `STATE`, `SUBSECTION`,
  `NTEE_CD` and `FOUNDATION` are read, never the in-care-of name or an
  address;
- the USGS PAD-US 4.1 Fee feature class (release of 2025-03-31, DOI
  10.5066/P96WBCHS), from the geodatabase the recipe
  `US_rules-protectedarea-usgs-padus41_fee` downloads; only `Own_Type`,
  `Loc_Own` and `State_Nm` are read. The ingested layer carries no
  owner name (its recipe leaves `Loc_Own` unmapped), so the build reads
  the downloaded file.

Why fixed codes and words and a committed file, and not a score or a
similarity match: a name is matched exactly, after
`normalize_organization_name`, against a list anyone can rebuild from
the two public sources. The list holds the normalized name, the state,
the category and the source phrase only, with no register id, no
PAD-US row and no canonical name, so an owner is never linked to
another owner through it (design limit L11; L14, L17 and L28 for the
matching).

Nothing here has to run for the package to work; it exists so the
sidecar can be reproduced::

    python -m openplaces.io.curator.registered_nonprofits <bmf_folder> <posted>

where *posted* is the IRS posting date of the files (YYYY-MM-DD).
"""

from __future__ import annotations

import datetime as dt
import re
import sys
from pathlib import Path

import pandas as pd

from openplaces.io.curator.party_type import normalize_organization_name

#: The sidecar id; the file sits beside the hand-written organization
#: list of the national parcel recipe.
SIDECAR_ID = 'US_parcel-openplaces-2026_party-type-registered-nonprofits'
#: The sidecar's columns, and the only ones it may ever hold.
COLUMNS = ('name', 'scope', 'party_type', 'source')

#: The register's columns the build reads. Never ICO (the in-care-of
#: name, often a person) or the street address.
REGISTER_COLUMNS = ('NAME', 'STATE', 'SUBSECTION', 'NTEE_CD', 'FOUNDATION')
#: PAD-US Fee columns the build reads.
PROTECTED_AREA_COLUMNS = ('Own_Type', 'Loc_Own', 'State_Nm')

#: Section 501(c)(3), as the register writes it.
CHARITY_SUBSECTION = '03'
#: NTEE code that admits a register name with no land-trust word:
#: C34, Land Resources Conservation.
LAND_TRUST_NTEE = 'C34'
#: NTEE codes (first three characters) that make a row conservation:
#: the listed codes C30, C32, C34 and C36 (IRS EO BMF sheet; C31 and
#: C33 are not codes).
# C35 is left out: the IRS sheet lists it as Energy Resources
# Conservation and Development, not land conservation.
CONSERVATION_NTEE = ('C30', 'C32', 'C34', 'C36')
#: NTEE major groups that make a PAD-US fee owner conservation:
#: C Environment, D Animal-Related.
CONSERVATION_NTEE_GROUPS = ('C', 'D')
#: Foundation codes of a public charity (IRS EO BMF information sheet):
#: 170(b)(1)(A)(i) to (vi), 509(a)(2), 509(a)(3), 509(a)(4), the
#: 509(a)(3) types and 170(b)(1)(A)(ix).
PUBLIC_CHARITY_CODES = frozenset(
    f'{code:02d}' for code in (*range(10, 19), *range(21, 26))
)
#: Foundation codes of a private foundation: private operating (02,
#: 03) and private non-operating (04).
PRIVATE_FOUNDATION_CODES = frozenset({'02', '03', '04'})
#: PAD-US owner type of a non-governmental organization.
NONPROFIT_OWNER_TYPE = 'NGO'
#: Whole words in a normalized name that admit a register name with
#: another NTEE code.
LAND_TRUST_WORDS = (
    'LAND TRUST',
    'CONSERVANCY',
    'LAND CONSERVATION',
    'CONSERVATION TRUST',
    'OPEN SPACE',
    'OPEN LAND',
    'LAND FOUNDATION',
    'LANDS FOUNDATION',
    'NATURAL LANDS',
    'LAND PRESERVATION',
)
#: The ten conservation words that make a registered PAD-US fee owner
#: conservation, as whole words; LAND TRUST only where COMMUNITY does
#: not precede it (a community land trust holds housing).
CONSERVATION_WORDS = (
    'LAND TRUST',
    'CONSERVANCY',
    'CONSERVATION',
    'AUDUBON',
    'NATURE',
    'WILDLIFE',
    'PRESERVE',
    'WATERSHED',
    'FOREST',
    'OPEN SPACE',
)
#: PAD-US fills `Loc_Own` with a placeholder where it knows no owner
#: name ("UNKNOWN", "PRIVATE LANDOWNER", "UNSPECIFIED"). A PAD-US value
#: holding one of these words names no organization and is left out;
#: a roll writes the same words for an unknown owner.
PLACEHOLDER_WORDS = ('UNKNOWN', 'UNSPECIFIED', 'PRIVATE')
#: A PAD-US value made of these words only names a kind of owner, not
#: an organization ("NON PROFIT", "NGO", "LAND TRUST"), and is left out.
GENERIC_WORDS = frozenset(
    {
        'NGO',
        'NON',
        'PROFIT',
        'NONPROFIT',
        'GOVERNMENTAL',
        'NONGOVERNMENTAL',
        'ORGANIZATION',
        'LAND',
        'TRUST',
        'LT',
        'CONSERVANCY',
        'CONSERVATION',
        'CHURCH',
        'COMMUNITY',
        'GROUP',
        'OWNER',
    }
)

CONSERVATION = 'nonprofit_conservation'
OTHER = 'nonprofit_other'
REGISTER_SOURCE = 'IRS exempt organizations register'
PROTECTED_AREA_SOURCE = 'USGS PAD-US non-profit fee owner'
BOTH_SOURCES = f'{REGISTER_SOURCE} and {PROTECTED_AREA_SOURCE}'


def _words(words) -> re.Pattern:
    return re.compile(r'\b(?:' + '|'.join(re.escape(w) for w in words) + r')\b')


_LAND_TRUST_PATTERN = _words(LAND_TRUST_WORDS)
_PLACEHOLDER_PATTERN = _words(PLACEHOLDER_WORDS)
_CONSERVATION_PATTERN = re.compile(
    r'(?<!COMMUNITY )\bLAND TRUST\b|'
    + _words(w for w in CONSERVATION_WORDS if w != 'LAND TRUST').pattern
)
_STATE_CODE = re.compile(r'[A-Z]{2}')


def _names_no_organization(name: str) -> bool:
    """Whether a PAD-US owner value is a placeholder or a kind of owner."""
    return bool(_PLACEHOLDER_PATTERN.search(name)) or set(name.split()) <= GENERIC_WORDS


def _keyed(names: pd.Series, states: pd.Series) -> pd.DataFrame:
    """Normalized name and two-letter state, rows without either dropped."""
    out = pd.DataFrame(
        {
            'name': names.fillna('').astype(str).map(normalize_organization_name),
            'state': states.fillna('').astype(str).str.strip().str.upper(),
        },
        index=names.index,
    )
    keep = out['name'].ne('') & out['state'].str.fullmatch(_STATE_CODE.pattern)
    return out[keep]


def _most_common_code(rows: pd.DataFrame, keys: list[str]) -> pd.Series:
    """The most common non-empty NTEE code per key; ties to the lowest."""
    coded = rows[rows['ntee'].ne('')]
    counts = coded.groupby([*keys, 'ntee']).size().rename('n').reset_index()
    counts = counts.sort_values(
        [*keys, 'n', 'ntee'], ascending=[True] * len(keys) + [False, True]
    )
    return counts.drop_duplicates(keys).set_index(keys)['ntee']


def select_registered_nonprofits(
    register: pd.DataFrame, protected_fee: pd.DataFrame
) -> pd.DataFrame:
    """Return the list's rows: normalized name, state, category, source.

    Parameters
    ----------
    register : pandas.DataFrame
        Rows of the IRS register with the columns `REGISTER_COLUMNS`,
        every cell as text.
    protected_fee : pandas.DataFrame
        Rows of the PAD-US Fee layer with the columns
        `PROTECTED_AREA_COLUMNS`.

    Returns
    -------
    pandas.DataFrame
        The columns `COLUMNS`, one row per name and state, sorted by
        name and scope. `scope` is the state's admin id (`US-FL`);
        `party_type` is `nonprofit_conservation` or `nonprofit_other`.

    Raises
    ------
    KeyError
        If an input lacks one of its columns.
    """
    for frame, required in (
        (register, REGISTER_COLUMNS),
        (protected_fee, PROTECTED_AREA_COLUMNS),
    ):
        missing = [c for c in required if c not in frame.columns]
        if missing:
            raise KeyError(f'missing column(s) {missing}')

    rows = _keyed(register['NAME'], register['STATE'])
    cell = register.loc[rows.index]
    rows['subsection'] = cell['SUBSECTION'].fillna('').str.strip()
    rows['ntee'] = cell['NTEE_CD'].fillna('').str.strip().str.upper()
    rows['foundation'] = cell['FOUNDATION'].fillna('').str.strip().str.zfill(2)

    chosen = (
        rows['subsection'].eq(CHARITY_SUBSECTION)
        & rows['foundation'].isin(PUBLIC_CHARITY_CODES)
        & (
            rows['ntee'].str.startswith(LAND_TRUST_NTEE)
            | rows['name'].str.contains(_LAND_TRUST_PATTERN)
        )
    )
    from_register = rows.loc[chosen, ['name', 'state']].drop_duplicates()
    from_register['register'] = True

    fee = protected_fee[protected_fee['Own_Type'].eq(NONPROFIT_OWNER_TYPE)]
    from_padus = _keyed(fee['Loc_Own'], fee['State_Nm']).drop_duplicates()
    from_padus = from_padus[~from_padus['name'].map(_names_no_organization)]
    from_padus['padus'] = True

    listed = from_register.merge(from_padus, on=['name', 'state'], how='outer')
    listed[['register', 'padus']] = (
        listed[['register', 'padus']].astype('boolean').fillna(False).astype(bool)
    )

    # Only names the register holds, in any state under any code.
    listed = listed[listed['name'].isin(set(rows['name']))]

    # A name the register marks as a private foundation leaves the
    # list: by its rows in the same state where it has any, else by
    # its rows in every state.
    private = rows[rows['foundation'].isin(PRIVATE_FOUNDATION_CODES)]
    private_here = set(zip(private['name'], private['state'], strict=True))
    private_anywhere = set(private['name'])
    registered_here = set(zip(rows['name'], rows['state'], strict=True))
    pairs = list(zip(listed['name'], listed['state'], strict=True))
    dropped = [
        pair in private_here
        or (pair not in registered_here and pair[0] in private_anywhere)
        for pair in pairs
    ]
    listed = listed[~pd.Series(dropped, index=listed.index, dtype=bool)]

    # The row's NTEE code: the most common in its state, else in any.
    here = _most_common_code(rows, ['name', 'state'])
    anywhere = _most_common_code(rows, ['name'])
    pairs = pd.MultiIndex.from_frame(listed[['name', 'state']])
    code_here = pd.Series(here.reindex(pairs).to_numpy(), index=listed.index)
    code_here = code_here.fillna('')
    code_any = listed['name'].map(anywhere).fillna('')
    code_best = code_here.where(code_here.ne(''), code_any)
    conservation = (
        listed['register'] & code_here.str.slice(0, 3).isin(CONSERVATION_NTEE)
    ) | (
        listed['padus']
        & (
            code_best.str.slice(0, 1).isin(CONSERVATION_NTEE_GROUPS)
            | listed['name'].str.contains(_CONSERVATION_PATTERN)
        )
    )

    source = pd.Series(REGISTER_SOURCE, index=listed.index)
    source[listed['padus'] & ~listed['register']] = PROTECTED_AREA_SOURCE
    source[listed['padus'] & listed['register']] = BOTH_SOURCES
    out = pd.DataFrame(
        {
            'name': listed['name'],
            'scope': 'US-' + listed['state'],
            'party_type': conservation.map({True: CONSERVATION, False: OTHER}),
            'source': source,
        }
    )
    return out.sort_values(['name', 'scope']).reset_index(drop=True)


def read_register(folder) -> pd.DataFrame:
    """Read the register's files `eo*.csv` in *folder*, five columns only."""
    files = sorted(Path(folder).glob('eo*.csv'))
    if not files:
        raise FileNotFoundError(f'no eo*.csv in {folder}')
    return pd.concat(
        [
            pd.read_csv(
                f, dtype=str, usecols=list(REGISTER_COLUMNS), keep_default_na=False
            )
            for f in files
        ],
        ignore_index=True,
    )


def default_geodatabase() -> str:
    """The PAD-US 4.1 geodatabase where its recipe's download leaves it."""
    from openplaces.path import external_dir

    folder = external_dir('US', dataset='rules-protectedarea-usgs-padus41')
    return (
        f'/vsizip/{Path(folder).as_posix()}/PADUS4_1Geodatabase.zip'
        '/PADUS4_1Geodatabase.gdb'
    )


def read_protected_fee(geodatabase: str | None = None) -> pd.DataFrame:
    """Read the PAD-US 4.1 Fee layer, three columns, no geometry."""
    import pyogrio

    return pyogrio.read_dataframe(
        geodatabase or default_geodatabase(),
        layer='PADUS4_1Fee',
        read_geometry=False,
        columns=list(PROTECTED_AREA_COLUMNS),
    )


def sidecar_path() -> Path:
    """Where the sidecar is committed, beside the organization list."""
    package = Path(__file__).resolve().parents[2]
    folder = package / 'recipes' / 'US' / '_all' / 'parcel' / 'openplaces' / '2026'
    return folder / f'{SIDECAR_ID}.csv'


def _header(posted: str, built: str) -> str:
    lines = [
        'Registered non-profit list read by classify_party_type',
        '(maintainer rulings M34 x and M34 q2, 2026-11-29). Generated; do not',
        f'edit. Built {built} by openplaces.io.curator.registered_nonprofits',
        'from the IRS Exempt Organizations Business Master File extract',
        f'(posted {posted}; US government work) and the USGS PAD-US 4.1 Fee',
        'layer (2025-03-31 release; public domain).',
        'Rule: names the register holds only. 501(c)(3) public charities with',
        'NTEE C34 or a land-trust word, plus PAD-US NGO fee owners the register',
        'holds; private foundations (02, 03, 04) and PAD-US placeholders left',
        'out. party_type: nonprofit_conservation for NTEE C30, C32, C34, C36, or a',
        'PAD-US fee owner with NTEE group C or D or a conservation word;',
        'nonprofit_other otherwise. Names normalized; scope is the state.',
        'Rebuild: python -m openplaces.io.curator.registered_nonprofits',
        '<folder of eo1.csv to eo4.csv> <posting date>',
    ]
    return ''.join(f'# {line}\n' for line in lines)


def write_registered_nonprofit_list(
    register_folder,
    posted: str,
    geodatabase: str | None = None,
    out: Path | None = None,
    built: str | None = None,
) -> Path:
    """Write the sidecar from the two sources, sorted and stable.

    Parameters
    ----------
    register_folder : str or Path
        Folder holding the register's `eo1.csv` to `eo4.csv`.
    posted : str
        The IRS posting date of those files (YYYY-MM-DD), for the header.
    geodatabase : str, optional
        The PAD-US 4.1 geodatabase (a GDAL path); default where its
        recipe's download leaves it.
    out : Path, optional
        The file to write; default the committed sidecar.
    built : str, optional
        The build date for the header; default today.

    Returns
    -------
    Path
        The file written.
    """
    listed = select_registered_nonprofits(
        read_register(register_folder), read_protected_fee(geodatabase)
    )
    target = Path(out) if out else sidecar_path()
    text = _header(posted, built or dt.date.today().isoformat())
    text += listed.to_csv(index=False, lineterminator='\n')
    target.write_text(text, encoding='utf-8', newline='\n')
    return target


if __name__ == '__main__':
    if len(sys.argv) not in (3, 4):
        raise SystemExit(__doc__)
    written = write_registered_nonprofit_list(
        sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) == 4 else None
    )
    print(f'{written.name}: {written.stat().st_size:,} bytes')
