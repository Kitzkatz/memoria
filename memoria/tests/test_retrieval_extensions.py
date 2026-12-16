from blackboard.core import Blackboard
from blackboard.scheduler import AllCompletePolicy, Scheduler
from blackboard.worker_plugins import load_worker_plugins
from retrieval.profiles import load_profiles
from retrieval.profiles.context import (
    get_active_query_profile,
    reset_active_query_profile,
    set_active_query_profile,
)
from routing.router import Router


def test_empty_profile_selection_is_a_true_empty_registry():
    assert load_profiles([]) == {}


def test_named_profiles_load_from_separate_modules_and_compose_in_order():
    profiles = load_profiles(["change_of_control", "change_of_control"])
    assert list(profiles) == ["change_of_control"]
    assert len(profiles["change_of_control"]["weighted_phrases"]) == 17


def test_query_profile_context_is_resettable_and_context_local():
    assert get_active_query_profile() is None
    token = set_active_query_profile({"name": "cuad_test", "keywords": []})
    try:
        assert get_active_query_profile()["name"] == "cuad_test"
    finally:
        reset_active_query_profile(token)
    assert get_active_query_profile() is None


def test_selected_worker_plugin_registers_without_legacy_worker_changes():
    scheduler = Scheduler(Blackboard(), max_workers=1)
    try:
        plugins = load_worker_plugins(["example_keyword_worker"], scheduler)
        assert list(plugins) == ["example_keyword_worker"]
        assert "example_keyword_worker" in scheduler.handlers
        assert scheduler.handlers["example_keyword_worker"]({"tokens": []}) == {
            "source": "example_keyword_worker",
            "candidates": [],
            "count": 0,
        }
        task_specs = plugins["example_keyword_worker"].build_tasks(
            {"tokens": ["contract"], "shard_id": 0, "num_shards": 1}
        )
        assert task_specs[0]["payload"]["tokens"] == ["contract"]
        task_id = scheduler.submit("example_keyword_worker", {"tokens": []})
        execution = scheduler.execute(
            [task_id], policy=AllCompletePolicy(), deadline=1.0
        )
        assert execution.completed_ids == [task_id]
        assert execution.results[0]["source"] == "example_keyword_worker"
    finally:
        scheduler.executor.shutdown(wait=True)


def test_router_preserves_explicit_worker_selection_order():
    router = Router()
    assert router.resolve_workers(
        "general", configured_workers=["fusion", "example_keyword_worker", "fusion"]
    ) == ["fusion", "example_keyword_worker"]
    assert router.resolve_workers("general") == router.get_workers("general")


def test_unknown_plugin_names_are_not_silently_ignored():
    scheduler = Scheduler(Blackboard(), max_workers=1)
    try:
        try:
            load_worker_plugins(["does_not_exist"], scheduler)
        except ModuleNotFoundError:
            pass
        else:
            raise AssertionError("unknown selected plugin should fail loudly")
    finally:
        scheduler.executor.shutdown(wait=True)


def test_retrieval_profiles_setting_is_declared_so_config_toml_can_enable_it():
    # Undeclared keys in config.toml are silently ignored by the settings model,
    # which would make RETRIEVAL_PROFILES impossible to enable from config.
    from cache.config import Settings

    assert "RETRIEVAL_PROFILES" in Settings.model_fields
    assert Settings().RETRIEVAL_PROFILES == []
