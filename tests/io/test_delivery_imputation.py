"""Which delivery regions get their primary columns imputed."""

import subprocess

import pytest

from openplaces.io.delivery import _code_revision, imputation_spec
from openplaces.io.delivery.terms import bundle_terms, format_notice

RECIPE = {
    'recipe_id': 'US_footprint-example-2026',
    'share': {
        'columns': ['lat', 'long'],
        'delivery': {
            'admin_level': 2,
            'regions': ['cheer-eastern-nc', 'western-nc'],
            'team_regions': ['cheer-eastern-nc'],
            'impute': {'regions': ['cheer-eastern-nc'], 'version': 'm'},
        },
    },
}


def test_only_listed_regions_are_imputed():
    assert imputation_spec(RECIPE, 'cheer-eastern-nc')['version'] == 'm'
    assert imputation_spec(RECIPE, 'western-nc') is None


def test_a_team_twin_follows_its_base_region():
    assert imputation_spec(RECIPE, 'cheer-eastern-nc.team')['version'] == 'm'


def test_no_block_means_no_imputation():
    recipe = {
        **RECIPE,
        'share': {
            **RECIPE['share'],
            'delivery': {
                k: v for k, v in RECIPE['share']['delivery'].items() if k != 'impute'
            },
        },
    }
    assert imputation_spec(recipe, 'cheer-eastern-nc') is None


@pytest.fixture
def no_git(monkeypatch):
    """Run as from a `git archive`: every git call fails."""

    def fail(command, **kwargs):
        return subprocess.CompletedProcess(command, 128, stdout='', stderr='')

    monkeypatch.setattr(subprocess, 'run', fail)


@pytest.mark.parametrize(
    ('stated', 'expected'),
    [
        ('main@2e55b58c', {'branch': 'main', 'commit': '2e55b58c', 'dirty': False}),
        ('2e55b58c', {'branch': None, 'commit': '2e55b58c', 'dirty': False}),
        ('', None),
    ],
)
def test_an_archive_run_takes_its_revision_from_the_job(
    no_git, monkeypatch, stated, expected
):
    monkeypatch.setenv('OPENPLACES_CODE_REVISION', stated)
    assert _code_revision() == expected


def test_the_notice_names_a_commit_without_a_branch():
    terms = bundle_terms('US_footprint-cheer-2026', None)
    terms['imputation'] = {
        'version': 'm',
        'common_year': 2025,
        'filled': {},
        'code': {'branch': None, 'commit': '2e55b58c', 'dirty': False},
    }
    notice = format_notice('US_footprint-cheer-2026', terms)
    assert 'Model code: openplaces commit 2e55b58c.' in notice


def test_the_notice_states_the_park_factor_and_its_totals():
    # Fabricated counts.
    terms = bundle_terms('US_footprint-cheer-2026', None)
    terms['imputation'] = {
        'version': 'm',
        'common_year': 2025,
        'filled': {},
        'park_factor': 0.6,
        'park_factor_fit_homes': 2345,
        'park_factor_fit_counties': 7,
        'park_factor_homes': 12345,
    }
    notice = format_notice('US_footprint-cheer-2026', terms)
    flat = ' '.join(notice.split())
    assert (
        'Each of the 12,345 manufactured homes in parks is valued at the model '
        'value times one factor for the region, 0.60, also where the roll lists '
        'a value. The factor is the middle ratio of roll value to model value '
        'over 2,345 park homes the assessors list in 7 counties: mostly rentals '
        'owned by the park, while most park homes are owner-occupied on a '
        'rented lot and were never compared.'
    ) in flat


def test_a_notice_from_an_older_cache_goes_without_the_totals():
    terms = bundle_terms('US_footprint-cheer-2026', None)
    terms['imputation'] = {
        'version': 'm',
        'common_year': 2025,
        'filled': {},
        'park_factor': 0.6,
    }
    flat = ' '.join(format_notice('US_footprint-cheer-2026', terms).split())
    assert 'Every manufactured home in a park is valued' in flat
    assert 'over the park homes the assessors list: mostly' in flat
