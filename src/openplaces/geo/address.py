"""Address parsing, normalization, and harmonization utilities.

Parsing of one-line address strings is delegated to pluggable backends
via `parse_address`: the CRF-based usaddress library (for US addresses,
with a regex fallback for strings it cannot tag unambiguously) or a
pass-through 'none' backend that preserves the raw string. Heavyweight
backends (libpostal, deepparse) are documented placeholders only, so the
base installation stays lightweight and cross-platform.

Component keys follow the conventions of dwelling-overture-2025 and the
attribute registry: address_number, address_street, unit_number, city,
state, postal_code. US normalization follows USPS Publication 28
abbreviations; display formatting produces title-cased street lines with
uppercase state codes (e.g. '1200 Seagrass Ln, Coastal City, NC 28500').

All abbreviation and equivalence tables live in address_equivalences.csv
next to this module (case-insensitive, country-scoped via the admin1_id
column; kind=match rows apply only when comparing streets, so notation
variants like 'HIGHWAY 94' and 'HWY 94' match without changing display
output). Per-country display syntax (segment order, postal-code rewrites)
is declared in address_formats.csv (render-only, never used for parsing).

The country is the caller's to state, as admin1_id. No country means no
country: with admin1_id=None no equivalence table applies (nothing is
abbreviated, and streets compare on their cleaned text alone), the
'default' row of address_formats.csv renders the line, no state code is
validated, no postal code is looked up, and the 'auto' backend preserves
the raw string unparsed. A string of unknown origin is never read as a
US address.
"""

from __future__ import annotations

import csv
import importlib.metadata
import re
import unicodedata
import warnings
from dataclasses import dataclass, field
from functools import cache, lru_cache
from pathlib import Path

import usaddress
from rapidfuzz import fuzz

#: Distinct strings `clean_text` remembers. Its result depends on the
#: string alone, and one county's addresses repeat the same street,
#: city and state words millions of times; 65,536 entries of
#: address-length text hold a few tens of MB, whatever the unit.
#: Measured 2026-11-21 on US-TX-GAL: 4.3 million calls for 161,012 rows
CLEAN_TEXT_CACHE_SIZE = 65_536


def clean_text(text: str) -> str:
    """Normalize casing, unicode accents, punctuation, and whitespace."""
    if not isinstance(text, str):
        return ''
    # Only an exact str is remembered: a subclass compares equal to a
    # str of the same characters and would be served that str's entry.
    if type(text) is str:
        return _clean_str(text)
    return _clean_uncached(text)


@lru_cache(maxsize=CLEAN_TEXT_CACHE_SIZE)
def _clean_str(text: str) -> str:
    """`clean_text` of a str, remembered (see CLEAN_TEXT_CACHE_SIZE)."""
    return _clean_uncached(text)


def _clean_uncached(text: str) -> str:
    """The normalization `clean_text` applies to a string."""
    # Unicode normalization (NFKD decomposes characters, e.g. é -> e + accent),
    # then strip the non-spacing (accent) marks
    text = unicodedata.normalize('NFKD', text)
    text = ''.join(c for c in text if not unicodedata.combining(c))

    text = text.upper().strip()

    # Punctuation removal (keep alphanumeric, space, and # for units), then
    # collapse repeated whitespace
    text = re.sub(r'[^\w\s#]', '', text)
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


_NUMBER_RANGE = re.compile(r'^\s*(\d+[A-Z]?)\s*-\s*(\d+[A-Z]?)\s*$', re.IGNORECASE)


def _clean_number(text: str) -> str:
    """Like `clean_text`, but preserves a hyphen joining two number-like
    groups (e.g. '704-706', '36-36A' -- standard multi-unit range notation,
    each side optionally carrying a single trailing letter) that
    `clean_text`'s generic punctuation stripping would otherwise squash into
    an unmatchable concatenated number, and compresses a list of numbers
    into one range (see `compress_number_list`).
    """
    match = _NUMBER_RANGE.fullmatch(text.strip()) if text else None
    if match:
        return f'{match.group(1).upper()}-{match.group(2).upper()}'
    compressed = compress_number_list(text)
    if compressed is not None:
        return compressed
    return clean_text(text)


_NUMBER_TOKEN = re.compile(r'^(\d+)[A-Z]?$', re.IGNORECASE)
# No '/': '12 1/2' is one half-numbered address, not a list.
_LIST_SEPARATORS = re.compile(r'[\s;,&+]+')


def compress_number_list(text: str | None) -> str | None:
    """Compress several house numbers into one range, lowest to highest.

    Address points falling on one building, or the accounts on one lot,
    each carry their own number, and joining them gave a single number
    field such as '241; 217; 215', which the cleaning then flattened to
    '241 217 215': read as one number, it matched nothing and looked like
    a typo (Quincy, MA: '1245 1253 1229 1227 1247 1259 1233 1237 1241 1255
    Hancock St', measured 2026-10-16 on US-MA-QUI). The range keeps every
    number's extent in the notation the rest of the pipeline already
    understands ('704-706'; `split_number_range` tries each end against a
    reference).

    Returns None unless *text* holds at least two number tokens and
    nothing else, so a single number, a unit or a street passes through.
    Letter suffixes are dropped from the range ends ('716A 706 716B' ->
    '706-716'); a list of one repeated number collapses to that number.
    """
    if not isinstance(text, str):
        return None
    tokens = [t for t in _LIST_SEPARATORS.split(text.strip().upper()) if t]
    if len(tokens) < 2:
        return None
    bases = []
    for token in tokens:
        match = _NUMBER_TOKEN.fullmatch(token)
        if not match:
            return None
        bases.append(int(match.group(1)))
    low, high = min(bases), max(bases)
    return str(low) if low == high else f'{low}-{high}'


_ADDRESS_LIST_SEPARATOR = re.compile(r'\s*(?:\s\+\s|;)\s*')


def split_address_list(addr_str: str | None) -> list[str]:
    """Split a joined list of one-line addresses into its parts.

    Rolls and point layers join several addresses of one lot or building
    with ' + ' (`table.join_nonnull_addresses`) or '; '. A parser handed
    the joined string tags every house number and every street word and
    concatenates them ('53 55 102 31 33 Vale Street Mill Rd', Everett, MA,
    measured 2026-10-16 on US-MA-EVE). Returns [addr_str] when there is
    nothing to split.
    """
    if not isinstance(addr_str, str):
        return []
    parts = [p.strip() for p in _ADDRESS_LIST_SEPARATOR.split(addr_str) if p.strip()]
    return parts or [addr_str]


_LEADING_NUMBER_RANGE = re.compile(
    r'^\s*(\d+[A-Z]?)\s*-\s*(\d+[A-Z]?)(?=\s|$)', re.IGNORECASE
)


def _leading_number_range(addr_str: str) -> str | None:
    """Return a preserved range string if *addr_str* starts with one.

    Used by `_parse_fallback` to rescue a multi-unit range (e.g.
    '704-706 BROADWAY') before its own whole-string `clean_text` call
    strips the hyphen -- unlike `_NUMBER_RANGE`, this only anchors the
    start, since the fallback parser sees the full address string, not an
    already-isolated number.
    """
    match = _LEADING_NUMBER_RANGE.match(addr_str) if addr_str else None
    if not match:
        return None
    return f'{match.group(1).upper()}-{match.group(2).upper()}'


def split_number_range(text: str) -> tuple[str, str] | None:
    """Split a multi-unit address-number range into its two numbers.

    E.g. ``'704-706'`` -> ``('704', '706')``, ``'36-36A'`` -> ``('36', '36A')``.
    Returns ``None`` if *text* isn't range-shaped. Shares `_clean_number`'s
    pattern so range detection stays in sync with how
    `normalize_address_components` preserves such numbers -- used by the
    harmonizer's `link_address_ranges` step to try each individual number
    against a parcel reference when the combined range has no direct match.
    """
    match = _NUMBER_RANGE.fullmatch(text.strip()) if text else None
    if not match:
        return None
    return match.group(1).upper(), match.group(2).upper()


_EQUIVALENCES_PATH = Path(__file__).parent / 'address_equivalences.csv'
_FORMATS_PATH = Path(__file__).parent / 'address_formats.csv'

# Country of the address_equivalences.csv rows whose admin1_id column is
# empty. It scopes those rows only: a caller that states no country gets
# no country's tables, never this one's.
DEFAULT_ADMIN1_ID = 'US'


@cache
def _equivalence_tables(admin1_id: str | None) -> dict[str, dict[str, str]]:
    """Load one country's phrase equivalence tables, one dict per kind.

    Rows with an empty admin1_id column belong to `DEFAULT_ADMIN1_ID`. There
    is no cross-country fallback: USPS abbreviations must not leak into
    other countries' matching, and no country (None) has no tables. Every
    phrase and replacement passes through `clean_text`, so CSV entries are
    case- and accent-insensitive.
    """
    tables: dict[str, dict[str, str]] = {}
    if not admin1_id:
        return tables
    with open(_EQUIVALENCES_PATH, encoding='utf8', newline='') as handle:
        for row in csv.DictReader(handle):
            scope = (row.get('admin1_id') or '').strip() or DEFAULT_ADMIN1_ID
            if scope != admin1_id:
                continue
            phrase = clean_text(row['phrase'])
            replacement = clean_text(row['replacement'])
            tables.setdefault(row['kind'].strip(), {})[phrase] = replacement
    return tables


def _tables(kind: str, admin1_id: str | None) -> dict[str, str]:
    """One kind's equivalence table for a country (empty if None)."""
    return _equivalence_tables(admin1_id).get(kind, {})


# US (USPS Publication 28) tables, bound at import for direct consumers;
# country-aware code paths use _tables(kind, admin1_id) instead
STREET_SUFFIXES = _tables('street_suffix', DEFAULT_ADMIN1_ID)
DIRECTIONALS = _tables('directional', DEFAULT_ADMIN1_ID)
SECONDARY_UNITS = _tables('unit', DEFAULT_ADMIN1_ID)


@cache
def _match_maps(
    admin1_id: str | None,
) -> tuple[tuple[tuple[str, str], ...], dict[str, str]]:
    """Country's match-time maps: (multi-word phrases longest-first, token map).

    kind=match rows apply only at comparison time (see canonicalize_for_match):
    multi-word phrases are substituted first, and an empty replacement drops
    the token entirely (noise like literal 'NULL'). Both maps are empty
    for no country (None).
    """
    tables = _equivalence_tables(admin1_id)
    match = tables.get('match', {})
    phrases = tuple(
        sorted(
            ((phrase, repl) for phrase, repl in match.items() if ' ' in phrase),
            key=lambda item: len(item[0]),
            reverse=True,
        )
    )
    token_map = {
        **tables.get('street_suffix', {}),
        **tables.get('directional', {}),
        **{p: r for p, r in match.items() if ' ' not in p},
    }
    return phrases, token_map


@cache
def get_address_format(admin1_id: str | None = None) -> dict[str, str]:
    """The country's display-syntax row from address_formats.csv.

    Render-only declaration (never compiled into a parse regex): the format
    lists comma-separated segments of {component} fields, with '( ... )?'
    optional groups that drop unless every field inside is non-empty.
    Falls back to the 'default' row for countries without one, and for
    no country (None).
    """
    with open(_FORMATS_PATH, encoding='utf8', newline='') as handle:
        rows = {row['admin1_id'].strip(): row for row in csv.DictReader(handle)}
    return rows.get(admin1_id, rows['default'])


@cache
def get_admin2_codes(admin1_id: str | None) -> frozenset[str]:
    """Within-country level-2 codes (e.g. 'NC', 'BY') from ISO 3166-2.

    Backed by the admin-iso recipe table shipped with the package (the same
    data io.admin.get_admin2_iso reads), so state/region validation needs no
    hand-maintained lists and works for any country. No country (None) has
    no codes.
    """
    if not admin1_id:
        return frozenset()

    from openplaces.recipe import get_recipe

    table = get_recipe(
        None,
        'admin-iso-20210301',
        filename='admin2-iso3166-2',
        keep_default_na=False,
    )
    codes = table.loc[table['country_code'] == admin1_id, 'code']
    prefix = f'{admin1_id}-'
    return frozenset(
        code[len(prefix) :]
        for code in codes
        if isinstance(code, str) and code.startswith(prefix)
    )


# Postal-lookup backend capabilities, mirrors PARSER_BACKENDS below: backend
# -> admin1 ids it supports. zipcodes is a US-only ZIP database; other
# countries degrade to None rather than raising.
POSTAL_CITY_BACKENDS = {'zipcodes': frozenset({'US'})}


@dataclass(frozen=True)
class PostalCityMatch:
    """USPS-preferred and alternate city names for a 5-digit ZIP code.

    Attributes
    ----------
    city : str
        USPS-preferred city name.
    acceptable_cities : tuple of str
        USPS-acceptable alternate city names.
    unacceptable_cities : tuple of str
        City names USPS does not accept for this ZIP code.
    state : str
        Two-letter state code.
    county : str
        County name.
    source : str
        Provenance label for the backing lookup table.
    """

    city: str
    acceptable_cities: tuple[str, ...] = ()
    unacceptable_cities: tuple[str, ...] = ()
    state: str = ''
    county: str = ''
    source: str = ''


@cache
def lookup_postal_city(
    zip5: str, admin1_id: str | None = None
) -> PostalCityMatch | None:
    """USPS-preferred/acceptable city names for a 5-digit ZIP code.

    Backed by the `zipcodes` package, gated to admin1_id == 'US' via
    POSTAL_CITY_BACKENDS the same way PARSER_BACKENDS gates usaddress:
    unsupported countries, and no country, degrade to None rather than
    raising.

    Parameters
    ----------
    zip5 : str
        Five-digit ZIP code.
    admin1_id : str, optional
        Country code of the run. With None nothing is looked up: five
        digits are a ZIP code only where the caller says the country is
        the US.

    Returns
    -------
    PostalCityMatch or None
        None for no country, unsupported countries, or unknown/invalid
        ZIP codes.
    """
    if admin1_id not in POSTAL_CITY_BACKENDS['zipcodes']:
        return None

    import zipcodes  # lazy import: keeps `postal` an optional extra

    matches = zipcodes.matching(zip5)
    if not matches:
        return None
    m = matches[0]
    return PostalCityMatch(
        city=m['city'],
        acceptable_cities=tuple(m['acceptable_cities']),
        unacceptable_cities=tuple(m['unacceptable_cities']),
        state=m['state'],
        county=m['county'],
        source='zipcodes',
    )


# usaddress label -> component key used throughout this module
_TAG_MAPPING = {
    'AddressNumberPrefix': 'address_number',
    'AddressNumber': 'address_number',
    'AddressNumberSuffix': 'address_number',
    'StreetNamePreModifier': 'address_street',
    'StreetNamePreDirectional': 'address_street',
    'StreetNamePreType': 'address_street',
    'StreetName': 'address_street',
    'StreetNamePostType': 'address_street',
    'StreetNamePostDirectional': 'address_street',
    'StreetNamePostModifier': 'address_street',
    'USPSBoxType': 'address_street',
    'USPSBoxID': 'address_street',
    'USPSBoxGroupType': 'address_street',
    'USPSBoxGroupID': 'address_street',
    'OccupancyType': 'unit_number',
    'OccupancyIdentifier': 'unit_number',
    'SubaddressType': 'unit_number',
    'SubaddressIdentifier': 'unit_number',
    'PlaceName': 'city',
    'StateName': 'state',
    'ZipCode': 'postal_code',
}

# Component keys, in the order used for cache tuples and merge frames
ADDRESS_COMPONENTS = (
    'address_number',
    'address_street',
    'unit_number',
    'city',
    'state',
    'postal_code',
)

# Components the street-agreement check consumes (reconcile_addresses); the
# remaining ADDRESS_COMPONENTS are fillable from agreeing sources
MATCH_COMPONENTS = ('address_number', 'address_street')

# Parser backend capabilities: backend -> admin1 ids it supports (None = any
# country). 'auto' resolves to the first non-'none' backend supporting the
# effective country, else degrades to 'none'. Placeholders are documented but
# not bundled (heavy native builds / model downloads break the cross-platform,
# lightweight-install policy) and gracefully fall back to 'auto' resolution.
PARSER_BACKENDS = {
    'auto': None,
    'usaddress': frozenset({'US'}),
    'none': None,
}
_PLACEHOLDER_BACKENDS = ('libpostal', 'deepparse')

try:
    _USADDRESS_VERSION = importlib.metadata.version('usaddress')
except importlib.metadata.PackageNotFoundError:
    _USADDRESS_VERSION = None

_UNIT_PREFIXES = r'APT|STE|UNIT|SUITE|APARTMENT|DEPT|RM|ROOM|FL|FLOOR|BLDG|BUILDING|#'


# Not simply `\b({_UNIT_PREFIXES})\b` (as used inside _parse_fallback's own
# regex below): '#' is a non-word character, so a trailing `\b` never
# matches right after it (`\b` only fires at a word/non-word transition,
# and both sides of a lone '#' are non-word) -- '#' is matched as a literal
# preceded by whitespace/start instead, while the word-based prefixes keep
# their `\b` boundary.
_UNIT_SUFFIX_RE = re.compile(
    rf'(?:^|\s)(?:#|(?:{_UNIT_PREFIXES.replace("|#", "")})\b)',
    flags=re.IGNORECASE,
)


def strip_unit_suffix(addr_str: str) -> str:
    """Return *addr_str* with a trailing unit designator removed.

    Matches the same unit vocabulary :func:`_parse_fallback` peels off
    (``APT``, ``UNIT``, ``#``, ...), so a caller can compare two address
    strings for "same building, different unit" (e.g. deduplicating a
    condo building's per-unit addresses down to one base address) without
    a full parse.

    Parameters
    ----------
    addr_str : str
        A one-line address string.

    Returns
    -------
    str
        *addr_str* truncated just before its first unit designator, or the
        original (whitespace-trimmed) string when none is found.
    """
    match = _UNIT_SUFFIX_RE.search(addr_str)
    return (addr_str[: match.start()] if match else addr_str).strip()


@dataclass(frozen=True)
class ParsedAddress:
    """Structured result of `parse_address`.

    Attributes
    ----------
    components : dict
        Parsed values keyed by :data:`ADDRESS_COMPONENTS` (None if absent).
    address_raw : str
        The original input string, always preserved.
    address_normalized : str
        Uppercase USPS Publication 28 canonical string.
    address_formatted : str
        Title-cased display string (see `harmonize_address_case`).
    metadata : dict
        Parser provenance: {'parser', 'version', 'status'} where status is
        'success' or 'fallback'.
    """

    components: dict[str, str | None] = field(default_factory=dict)
    address_raw: str = ''
    address_normalized: str = ''
    address_formatted: str = ''
    metadata: dict[str, str | None] = field(default_factory=dict)


def _normalize_postal_code(postal_code: str, admin1_id: str | None = None) -> str:
    """Normalize a postal code per the country's declared rewrite rule.

    The rewrite (e.g. US nine digits -> ZIP+4) comes from address_formats.csv;
    codes that do not match the pattern pass through unchanged.
    """
    postal_code = clean_text(postal_code).replace(' ', '')
    spec = get_address_format(admin1_id)
    pattern = (spec.get('postal_rewrite_pattern') or '').strip()
    if pattern:
        postal_code = re.sub(pattern, spec['postal_rewrite_replacement'], postal_code)
    return postal_code


def normalize_address_components(
    address_street: str,
    address_number: str | None = None,
    unit_number: str | None = None,
    postal_code: str | None = None,
    city: str | None = None,
    state: str | None = None,
    admin1_id: str | None = None,
) -> dict[str, str]:
    """Standardize address components to the country's abbreviations.

    Returns a dict keyed by :data:`ADDRESS_COMPONENTS` with cleaned, uppercase
    values; missing components come back as empty strings. Street suffixes,
    directionals and unit designators are abbreviated per the equivalence
    tables of *admin1_id* (USPS Publication 28 for 'US'). State codes are
    validated against the ISO 3166-2 level-2 codes of *admin1_id*; invalid
    codes are dropped.

    With admin1_id=None no table applies and no state code is validated:
    the components come back cleaned and otherwise as given.
    """
    suffixes = _tables('street_suffix', admin1_id)
    directionals = _tables('directional', admin1_id)
    units = _tables('unit', admin1_id)

    street_clean = clean_text(address_street)
    number_clean = _clean_number(address_number or '')
    unit_clean = clean_text(unit_number or '')
    city_clean = clean_text(city or '')
    state_clean = clean_text(state or '')
    postal_clean = _normalize_postal_code(postal_code or '', admin1_id)

    # No country, no code list to hold the state against: it is kept
    # as given, never dropped for failing another country's list.
    if state_clean and admin1_id and state_clean not in get_admin2_codes(admin1_id):
        state_clean = ''

    # Abbreviate directionals anywhere, but the street type only in suffix
    # position (last token, or before a trailing directional): 'MILL CREEK
    # ROAD' -> 'MILL CREEK RD', never 'ML CRK RD'
    tokens = [directionals.get(t, t) for t in street_clean.split()]
    pos = len(tokens) - 1
    if pos > 0 and tokens[pos] in directionals.values():
        pos -= 1
    if pos > 0 and tokens[pos] in suffixes:
        tokens[pos] = suffixes[tokens[pos]]
    street_norm = ' '.join(tokens)

    # Normalize the unit designator prefix
    unit_norm = ''
    if unit_clean:
        unit_tokens = unit_clean.split()
        if unit_tokens and unit_tokens[0] in units:
            unit_tokens[0] = units[unit_tokens[0]]
        unit_norm = ' '.join(unit_tokens)

    return {
        'address_number': number_clean,
        'address_street': street_norm,
        'unit_number': unit_norm,
        'city': city_clean,
        'state': state_clean,
        'postal_code': postal_clean,
    }


_FORMAT_GROUP = re.compile(r'\(([^()]*)\)\?')
_FORMAT_FIELD = re.compile(r'\{(\w+)\}')


def _assemble(components: dict[str, str], admin1_id: str | None = None) -> str:
    """Render components in the country's declared segment layout.

    The single definition of the output layout, shared by the normalized and
    the title-cased formatted strings, driven by address_formats.csv:
    optional '( ... )?' groups drop unless every field inside is non-empty,
    empty comma segments drop, whitespace collapses.
    """
    template = get_address_format(admin1_id)['format']

    def render_group(match: re.Match) -> str:
        inner = match.group(1)
        fields = _FORMAT_FIELD.findall(inner)
        if fields and all(components.get(field) for field in fields):
            return inner
        return ''

    text = _FORMAT_GROUP.sub(render_group, template)
    text = _FORMAT_FIELD.sub(lambda m: components.get(m.group(1)) or '', text)
    segments = (' '.join(segment.split()) for segment in text.split(','))
    return ', '.join(segment for segment in segments if segment)


def _parse_fallback(addr_str: str, admin1_id: str | None) -> dict[str, str | None]:
    """Regex fallback used when usaddress cannot tag a string unambiguously.

    With no country (None) no trailing token is read as a state code.
    """
    # Captured before the whole-string clean_text below strips a leading
    # range's hyphen (e.g. '704-706 BROADWAY' -> '704706 BROADWAY').
    leading_range = _leading_number_range(addr_str)
    addr_str = clean_text(addr_str)
    parsed: dict[str, str | None] = dict.fromkeys(ADDRESS_COMPONENTS)
    if not addr_str:
        return parsed

    # Peel postal code, then a valid state code, off the right end
    zip_match = re.search(r'\b(\d{5}(?:-\d{4})?|\d{9})$', addr_str)
    if zip_match:
        parsed['postal_code'] = zip_match.group(1)
        addr_str = addr_str[: zip_match.start()].strip()
    tokens = addr_str.split()
    if tokens and tokens[-1] in get_admin2_codes(admin1_id) and len(tokens) > 1:
        parsed['state'] = tokens[-1]
        addr_str = ' '.join(tokens[:-1])

    # Peel a trailing unit designator
    unit_match = re.search(rf'\b({_UNIT_PREFIXES})\b\s*(.*)$', addr_str)
    if unit_match:
        parsed['unit_number'] = unit_match.group(0).strip()
        addr_str = addr_str[: unit_match.start()].strip()

    words = addr_str.split()
    if not words:
        return parsed
    if any(c.isdigit() for c in words[0]):
        # Use the preserved range only if it's still consistent with this
        # token (guards against the rare case where an earlier peeling step
        # -- zip/state/unit -- already consumed what looked like a leading
        # range, so it no longer corresponds to the address number here).
        if leading_range and leading_range.replace('-', '') == words[0]:
            parsed['address_number'] = leading_range
        else:
            parsed['address_number'] = words[0]
        parsed['address_street'] = ' '.join(words[1:]) or None
    else:
        parsed['address_street'] = addr_str
    return parsed


@lru_cache(maxsize=200_000)
def _parse_cached(
    addr_str: str, admin1_id: str | None
) -> tuple[tuple[str | None, ...], str]:
    """Tag one unique address string; returns (component tuple, parser used)."""
    try:
        tagged, _ = usaddress.tag(addr_str, tag_mapping=_TAG_MAPPING)
    except usaddress.RepeatedLabelError:
        parsed = _parse_fallback(addr_str, admin1_id)
        return tuple(parsed[c] for c in ADDRESS_COMPONENTS), 'regex'
    parsed = {
        c: (_clean_number if c == 'address_number' else clean_text)(tagged[c]) or None
        for c in tagged
    }
    return tuple(parsed.get(c) for c in ADDRESS_COMPONENTS), 'usaddress'


def _resolve_backend(backend: str, admin1_id: str | None) -> tuple[str, str]:
    """Resolve the requested backend; returns (resolved backend, status)."""
    status = 'success'
    if backend in _PLACEHOLDER_BACKENDS:
        warnings.warn(
            f'Address parser backend {backend!r} is a documented placeholder '
            'and is not bundled with openplaces (heavy native builds or model '
            'downloads would break the lightweight cross-platform install); '
            'falling back to automatic backend resolution.',
            stacklevel=3,
        )
        backend, status = 'auto', 'fallback'
    elif backend not in PARSER_BACKENDS:
        raise ValueError(
            f'Unknown address parser backend {backend!r}; supported: '
            f'{tuple(PARSER_BACKENDS) + _PLACEHOLDER_BACKENDS}'
        )
    if backend == 'auto':
        # First real backend whose capability set covers the country; when
        # none does, or no country is given, preserve the raw string via
        # the 'none' pass-through
        backend = next(
            (
                name
                for name, supported in PARSER_BACKENDS.items()
                if name not in ('auto', 'none')
                and (supported is None or admin1_id in supported)
            ),
            'none',
        )
        if backend == 'none':
            status = 'fallback'
    return backend, status


def parse_address(
    addr_str: str,
    backend: str = 'auto',
    admin1_id: str | None = None,
) -> ParsedAddress:
    """Parse a one-line address into a structured `ParsedAddress`.

    Parameters
    ----------
    addr_str : str
        The raw address string; always preserved in address_raw.
    backend : str
        'auto' (default) resolves to 'usaddress' for US addresses and
        degrades to 'none' otherwise, also where no country is given;
        'usaddress' forces the cached CRF parser; 'none' skips parsing and
        preserves the raw string. 'libpostal' and 'deepparse' are unbundled
        placeholders that warn and resolve like 'auto'.
    admin1_id : str, optional
        Level-1 admin (country) id providing routing context for 'auto',
        the equivalence tables, the display format and state-code
        validation. None is no country: 'auto' preserves the raw string,
        and a forced 'usaddress' tags it but abbreviates nothing and
        validates no state code.
    """
    raw = addr_str if isinstance(addr_str, str) else ''
    resolved, status = _resolve_backend(backend, admin1_id)
    metadata = {'parser': resolved, 'version': None, 'status': status}

    if resolved == 'none' or not raw.strip():
        cleaned = clean_text(raw)
        formatted = ' '.join(w.capitalize() for w in cleaned.split())
        return ParsedAddress(
            components=dict.fromkeys(ADDRESS_COMPONENTS),
            address_raw=raw,
            address_normalized=cleaned,
            address_formatted=formatted,
            metadata=metadata,
        )

    values, parser = _parse_cached(raw.strip(), admin1_id)
    components = dict(zip(ADDRESS_COMPONENTS, values))
    if parser == 'regex':
        metadata.update(parser='regex', status='fallback')
    else:
        metadata.update(version=_USADDRESS_VERSION)

    norm = normalize_address_components(
        address_street=components['address_street'] or '',
        address_number=components['address_number'],
        unit_number=components['unit_number'],
        postal_code=components['postal_code'],
        city=components['city'],
        state=components['state'],
        admin1_id=admin1_id,
    )
    return ParsedAddress(
        components=components,
        address_raw=raw,
        address_normalized=_assemble(norm, admin1_id),
        address_formatted=harmonize_address_case(
            **{k: v or None for k, v in norm.items()},
            admin1_id=admin1_id,
        ),
        metadata=metadata,
    )


def parse_address_components(
    addr_str: str,
    backend: str = 'auto',
    admin1_id: str | None = None,
) -> dict[str, str | None]:
    """The components `parse_address` returns, without its rendered lines.

    Equal to ``parse_address(addr_str, backend, admin1_id).components``
    for every input. A caller that normalizes the components itself
    reads nothing else, and the normalized and formatted lines
    `parse_address` also builds cost a third of a county's address
    reconciliation.
    """
    raw = addr_str if isinstance(addr_str, str) else ''
    resolved, _ = _resolve_backend(backend, admin1_id)
    if resolved == 'none' or not raw.strip():
        return dict.fromkeys(ADDRESS_COMPONENTS)
    values, _ = _parse_cached(raw.strip(), admin1_id)
    return dict(zip(ADDRESS_COMPONENTS, values, strict=True))


def parse_address_string(
    addr_str: str, admin1_id: str | None = None
) -> dict[str, str | None]:
    """Parse a one-line address into components via `parse_address`.

    Thin convenience wrapper returning only the components dict, keyed by
    :data:`ADDRESS_COMPONENTS`. Results are cached per unique input string.
    With no country (admin1_id=None) the string is not parsed and every
    component is None.
    """
    return parse_address(addr_str, admin1_id=admin1_id).components


def get_address_similarity(addr1: str, addr2: str) -> float:
    """Fuzzy similarity between two normalized address strings (0-100)."""
    return fuzz.ratio(addr1, addr2)


def canonicalize_for_match(street: str, admin1_id: str | None = None) -> str:
    """Collapse a street string to its comparison form.

    Applies the country's multi-word match phrases first (longest first),
    then maps every token through the union of its suffix, directional, and
    match tables (position-independent, unlike display normalization), so
    'HIGHWAY 94' and 'HWY 94' compare equal for 'US'. Tokens with an empty
    replacement are dropped. With no country (admin1_id=None) no table
    applies and the result is the cleaned street text.
    """
    phrases, token_map = _match_maps(admin1_id)
    text = clean_text(street)
    for phrase, replacement in phrases:
        text = re.sub(rf'\b{re.escape(phrase)}\b', replacement, text)
    tokens = (token_map.get(t, t) for t in text.split())
    return ' '.join(t for t in tokens if t)


def match_streets(
    street1: str,
    street2: str,
    threshold: float = 80,
    admin1_id: str | None = None,
) -> bool:
    """Decide whether two street strings refer to the same street.

    Both sides are canonicalized via `canonicalize_for_match` (with the
    country's tables) and compared with `get_address_similarity`. A dangling
    trailing directional on one side only ('HWY 94 S' vs 'HWY 94') is
    tolerated: the longer side is retried with it trimmed. With no country
    (admin1_id=None) the cleaned strings are compared as they are, so
    only spelling similarity can make two streets match.
    """
    a = canonicalize_for_match(street1, admin1_id)
    b = canonicalize_for_match(street2, admin1_id)
    if not a or not b:
        return False
    if get_address_similarity(a, b) >= threshold:
        return True
    directionals = set(_tables('directional', admin1_id).values())
    for x, y in ((a, b), (b, a)):
        tokens = x.split()
        if len(tokens) > 1 and tokens[-1] in directionals:
            trimmed = ' '.join(tokens[:-1])
            if get_address_similarity(trimmed, y) >= threshold:
                return True
    return False


def format_address_components(
    address_street: str,
    address_number: str | None = None,
    unit_number: str | None = None,
    city: str | None = None,
    state: str | None = None,
    postal_code: str | None = None,
    admin1_id: str | None = None,
) -> dict[str, str]:
    """Case-format address components without assembling them into a line.

    Applies title casing while preserving uppercase directionals (N, S, NE),
    state codes (NC, MA), Roman numerals, and unit alphanumerics (4B), and
    standardizing suffixes (St, Ave) and ordinals (1st, 2nd). Units keep their
    designator ('Apt 4B'); bare identifiers render as '#4B'. Returns a dict
    keyed by :data:`ADDRESS_COMPONENTS`. Shared by :func:`harmonize_address_case`
    (which assembles the result into a single line) and any caller that wants
    to persist formatted components individually rather than a rendered
    string, e.g. :func:`openplaces.io.harmonizer.addresses.reconcile_addresses_df`.

    The directionals, suffixes and unit designators are those of
    *admin1_id*. With no country (None) none is known: every street word
    is title-cased, nothing is abbreviated, and a unit is written as given
    with no '#' added.
    """
    norm = normalize_address_components(
        address_street,
        address_number,
        unit_number,
        postal_code,
        city,
        state,
        admin1_id=admin1_id,
    )
    directionals = set(_tables('directional', admin1_id).values())
    designators = {v.capitalize() for v in _tables('unit', admin1_id).values()}

    street_words = []
    for word in norm['address_street'].split():
        if word in directionals:
            street_words.append(word)
        elif re.match(r'^\d+(ST|ND|RD|TH)$', word):
            street_words.append(word.lower())
        elif re.match(r'^(II|III|IV|VI{0,3}|IX|XI{0,3})$', word):
            street_words.append(word)
        else:
            street_words.append(word.capitalize())
    street_harmonized = ' '.join(street_words)

    unit_harmonized = ''
    if norm['unit_number']:
        unit_words = []
        for word in norm['unit_number'].split():
            if word == '#':
                unit_words.append(word)
            elif re.match(r'^\d+[A-Z]?$', word):
                unit_words.append(word)
            else:
                unit_words.append(word.capitalize())
        unit_harmonized = ' '.join(unit_words)
        # A bare identifier can be told from a designator only by a
        # country's unit table; with no country the unit stays as given.
        if (
            admin1_id
            and not unit_harmonized.startswith('#')
            and unit_harmonized.split()[0] not in designators
        ):
            unit_harmonized = f'#{unit_harmonized}'

    city_harmonized = ' '.join(w.capitalize() for w in norm['city'].split())

    # State code stays uppercase
    return {
        'address_number': norm['address_number'],
        'address_street': street_harmonized,
        'unit_number': unit_harmonized,
        'city': city_harmonized,
        'state': norm['state'],
        'postal_code': norm['postal_code'],
    }


def harmonize_address_case(
    address_street: str,
    address_number: str | None = None,
    unit_number: str | None = None,
    city: str | None = None,
    state: str | None = None,
    postal_code: str | None = None,
    admin1_id: str | None = None,
) -> str:
    """Format address components into a single harmonized address line.

    Thin wrapper around :func:`format_address_components`: applies the same
    case formatting, then assembles the result per the country's segment
    layout (``address_formats.csv``), e.g. the default '1200 Seagrass Ln,
    Coastal City, NC 28500' and DE's 'Hauptstrasse 12, 80331 Munich'.
    """
    return assemble_formatted_components(
        format_address_components(
            address_street,
            address_number,
            unit_number,
            city,
            state,
            postal_code,
            admin1_id=admin1_id,
        ),
        admin1_id,
    )


def assemble_formatted_components(
    components: dict[str, str], admin1_id: str | None = None
) -> str:
    """One address line from `format_address_components`' result.

    The second half of :func:`harmonize_address_case`, for a caller that
    keeps the formatted components as well as the line, so the
    components are formatted once.
    """
    return _assemble(components, admin1_id)
