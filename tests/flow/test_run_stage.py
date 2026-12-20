"""Tests for the run_stage CLI dispatcher."""

import pytest

import openplaces.io.harmonizer as harmonizer_mod
from openplaces.flow import run_stage


@pytest.fixture
def no_orchestrated_env(monkeypatch):
    monkeypatch.delenv('OPENPLACES_ORCHESTRATED', raising=False)


def test_dispatch_and_orchestrated_env(monkeypatch, no_orchestrated_env):
    import os

    calls = {}

    def _fake_harmonize(recipe_id, **kwargs):
        calls['recipe_id'] = recipe_id
        calls['kwargs'] = kwargs
        calls['env'] = os.environ.get('OPENPLACES_ORCHESTRATED')

    monkeypatch.setattr(harmonizer_mod, 'harmonize', _fake_harmonize)
    run_stage.main(['harmonize', 'US_footprint-spine-2026', 'US-NC-BR', '--verbose'])

    assert calls['recipe_id'] == 'US_footprint-spine-2026'
    assert calls['kwargs'] == {
        'admin_ids': ['US-NC-BR'],
        'reprocess': False,
        'verbose': True,
    }
    assert calls['env'] == '1'


def test_no_orchestrated_flag(monkeypatch, no_orchestrated_env):
    import os

    monkeypatch.setattr(harmonizer_mod, 'harmonize', lambda *a, **k: None)
    run_stage.main(
        ['harmonize', 'US_footprint-spine-2026', 'US-NC-BR', '--no-orchestrated']
    )
    assert os.environ.get('OPENPLACES_ORCHESTRATED') is None


def test_exclude_recipe_ids_reach_the_jobs_discovery(monkeypatch, no_orchestrated_env):
    """The run's excluded ids are in the job's environment before it runs.

    The graph prunes them, and the job's own discovery reads them from
    there (core.held_recipes), so an excluded recipe's output left on
    disk by an earlier run is not joined.
    """
    import os

    from openplaces.core.held_recipes import EXCLUDE_ENV, run_excluded_recipe_ids

    # Recorded so monkeypatch restores the variable's absence.
    monkeypatch.setenv(EXCLUDE_ENV, '')
    seen = {}
    monkeypatch.setattr(
        harmonizer_mod,
        'harmonize',
        lambda *a, **k: seen.update(env=os.environ.get(EXCLUDE_ENV)),
    )
    run_stage.main(
        [
            'harmonize',
            'US_parcel-geospine-2026',
            'US-NC-BR',
            '--exclude-recipe-ids',
            'US-XX_property-b-2026,US-XX_property-a-2026,',
        ]
    )
    assert seen['env'] == 'US-XX_property-a-2026,US-XX_property-b-2026'
    assert run_excluded_recipe_ids() == {
        'US-XX_property-a-2026',
        'US-XX_property-b-2026',
    }


def test_enrich_forwards_entity_recipe(monkeypatch, no_orchestrated_env):
    import openplaces.io.enricher as enricher_mod

    calls = {}
    monkeypatch.setattr(
        enricher_mod,
        'enrich',
        lambda recipe_id, **kwargs: calls.update(recipe_id=recipe_id, **kwargs),
    )
    run_stage.main(
        [
            'enrich',
            'US_building_built-n-stories-brails-2026',
            'US-NC-BR',
            '--entity-recipe-id',
            'US_footprint-spine-2026',
        ]
    )
    assert calls['entity_recipe_id'] == 'US_footprint-spine-2026'


def test_audit_runs_the_stage_in_audit_mode(monkeypatch, no_orchestrated_env):
    calls = {}
    monkeypatch.setattr(
        harmonizer_mod, 'harmonize', lambda recipe_id, **kw: calls.update(kw)
    )
    run_stage.main(['harmonize', 'US_footprint-spine-2026', 'US-NC-BR', '--audit'])
    assert calls['audit_steps'] is True
    calls.clear()
    # Off, the stage gets no audit argument at all.
    run_stage.main(['harmonize', 'US_footprint-spine-2026', 'US-NC-BR'])
    assert 'audit_steps' not in calls


def test_audit_is_refused_for_an_ingest(no_orchestrated_env):
    with pytest.raises(SystemExit):
        run_stage.main(['ingest', 'US_footprint-spine-2026', 'US-NC-BR', '--audit'])


def test_a_series_enrich_runs_without_audit(monkeypatch, no_orchestrated_env):
    import openplaces.io.enricher as enricher_mod
    import openplaces.recipe as recipe_mod

    fabricated = {
        'XX_series-test-1': {'stage': 'enrich', 'series': {'x': 1}},
        'XX_wide-test-1': {'stage': 'enrich'},
    }
    monkeypatch.setattr(recipe_mod, 'get_recipe_by_id', fabricated.get)
    calls = {}
    monkeypatch.setattr(
        enricher_mod, 'enrich', lambda recipe_id, **kw: calls.update({recipe_id: kw})
    )
    for recipe_id in fabricated:
        run_stage.main(['enrich', recipe_id, 'XX-AA', '--audit'])
    assert 'audit_steps' not in calls['XX_series-test-1']
    assert calls['XX_wide-test-1']['audit_steps'] is True


def test_unknown_stage_rejected():
    with pytest.raises(SystemExit):
        run_stage.main(['transmogrify', 'US_footprint-spine-2026'])


def test_deliver_dispatch(monkeypatch, no_orchestrated_env):
    """deliver takes the region, and forwards it as `region=`.

    Not as the second positional, which is `export_delivery`'s
    `admin_id`: that left `region` unset, and a recipe declaring more
    than one region refuses to guess which bundle is meant, so every
    multi-region delivery failed at job time.
    """
    import os

    import openplaces.io.delivery as delivery_mod

    calls = {}

    def _fake_export(recipe, admin_id=None, **kwargs):
        calls.update(recipe=recipe, admin_id=admin_id, kwargs=kwargs)
        calls['env'] = os.environ.get('OPENPLACES_ORCHESTRATED')

    monkeypatch.setattr(delivery_mod, 'export_delivery', _fake_export)
    graph = _fake_graph(monkeypatch)
    run_stage.main(
        ['deliver', 'US_footprint-cheer-2026', 'cheer-eastern-nc', '--verbose']
    )

    assert calls['recipe'] == 'US_footprint-cheer-2026'
    assert calls['admin_id'] is None
    assert calls['kwargs'] == {
        'region': 'cheer-eastern-nc',
        'verbose': True,
        'allow_stale': False,
        'graph': graph.return_value,
    }
    graph.assert_called_once_with(
        'US_footprint-cheer-2026',
        region='cheer-eastern-nc',
        exclude_recipe_ids=set(),
    )
    assert calls['env'] == '1'


def _fake_graph(monkeypatch):
    """Stand in for the region's RecipeDAG, which reads the recipe tree."""
    from unittest.mock import Mock

    from openplaces.flow import freshness

    graph = Mock(return_value=object())
    monkeypatch.setattr(freshness, 'delivery_graph', graph)
    return graph


def test_deliver_graph_takes_the_run_exclusions(monkeypatch, no_orchestrated_env):
    import openplaces.io.delivery as delivery_mod
    from openplaces.core.held_recipes import EXCLUDE_ENV

    # Set first so that monkeypatch restores what run_stage overwrites
    monkeypatch.setenv(EXCLUDE_ENV, '')
    monkeypatch.setattr(delivery_mod, 'export_delivery', lambda recipe, **kw: None)
    graph = _fake_graph(monkeypatch)
    run_stage.main(
        [
            'deliver',
            'US_footprint-cheer-2026',
            '--exclude-recipe-ids',
            'ZZ_lane-a-2026,ZZ_lane-b-2026',
        ]
    )

    assert graph.call_args.kwargs['exclude_recipe_ids'] == {
        'ZZ_lane-a-2026',
        'ZZ_lane-b-2026',
    }


def test_deliver_allow_stale_skips_the_graph(monkeypatch, no_orchestrated_env):
    import openplaces.io.delivery as delivery_mod

    calls = {}
    monkeypatch.setattr(
        delivery_mod, 'export_delivery', lambda recipe, **kw: calls.update(kw)
    )
    graph = _fake_graph(monkeypatch)
    run_stage.main(['deliver', 'US_footprint-cheer-2026', '--allow-stale'])

    assert calls['allow_stale'] is True
    assert calls['graph'] is None
    graph.assert_not_called()


def test_deliver_without_admin_id_leaves_it_to_the_recipe(
    monkeypatch, no_orchestrated_env
):
    import openplaces.io.delivery as delivery_mod

    calls = {}
    monkeypatch.setattr(
        delivery_mod,
        'export_delivery',
        lambda recipe, admin_id=None, **kw: calls.update(admin_id=admin_id),
    )
    _fake_graph(monkeypatch)
    run_stage.main(['deliver', 'US_footprint-cheer-2026'])

    assert calls['admin_id'] is None
