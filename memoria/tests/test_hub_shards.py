"""The hub's Shards tab: saved settings, status and confirmed cleanup."""
import json
import tomllib
from pathlib import Path

import pytest

from hub import shards
from hub.configview import ConfigService
from test_shard_commands import env  # noqa: F401  (fixture)

REPO = Path(__file__).resolve().parent.parent


def service(tmp_path, environ=None):
    return ConfigService(REPO, user_config_path=tmp_path / "config.toml", environ=environ or {})


def test_save_writes_only_the_named_keys_and_keeps_a_backup(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("# mine\nVECTOR_DIM = 8\nSHARD_MMAP = true\n\n[table]\nkeep = 1\n")
    shards.save_settings(service(tmp_path), {"SHARD_MMAP": False, "SHARD_MEMORY_CLAMP_MIB": "900"})
    saved = tomllib.loads(path.read_text())
    assert saved["SHARD_MMAP"] is False and saved["SHARD_MEMORY_CLAMP_MIB"] == 900
    assert saved["VECTOR_DIM"] == 8 and saved["table"] == {"keep": 1} and "# mine" in path.read_text()
    assert (tmp_path / "config.toml.bak").read_text().startswith("# mine")


@pytest.mark.parametrize("values", [{"VECTOR_DIM": 4}, {"SHARD_MEMORY_CLAMP_MIB": -1}])
def test_save_refuses_other_keys_and_bad_values(tmp_path, values):
    with pytest.raises(Exception):
        shards.save_settings(service(tmp_path), values)
    assert not (tmp_path / "config.toml").exists()


def test_an_unreadable_config_is_left_alone(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("not = = toml\n")
    with pytest.raises(tomllib.TOMLDecodeError):
        shards.save_settings(service(tmp_path), {"SHARD_MMAP": False})
    assert path.read_text() == "not = = toml\n"


def test_view_shows_when_the_environment_overrides_a_saved_value(tmp_path):
    shards.save_settings(service(tmp_path), {"SHARD_DELETION_ENABLED": False})
    view = {s["name"]: s for s in shards.settings_view(service(tmp_path, {"MEMORY_SHARD_DELETION_ENABLED": "true"}))}
    assert view["SHARD_DELETION_ENABLED"]["overridden"] and view["SHARD_DELETION_ENABLED"]["value"] is True
    assert set(view) == set(shards.SETTINGS)


def test_status_and_cleanup_run_the_real_commands(tmp_path, monkeypatch):
    calls = []

    def fake(config, argv, timeout=900):
        calls.append(argv)
        if "shard-status" in argv:
            return {"ok": True, "output": "noise\n" + json.dumps({"consolidation": "idle"})}
        return {"ok": True, "output": "add: --confirm abc123def456"}

    monkeypatch.setattr(shards, "_run", fake)
    body = {"source": "/data/x.tsv", "cache_dir": "/tmp/c"}
    assert shards.status(service(tmp_path), body)["status"] == {"consolidation": "idle"}
    assert shards.cleanup(service(tmp_path), body)["token"] == "abc123def456"
    assert "--confirm" not in " ".join(calls[1])
    with pytest.raises(ValueError):
        shards.status(service(tmp_path), {})


def test_thread_limit_is_applied_and_restored(monkeypatch):
    faiss = pytest.importorskip("faiss")
    from cache.config import settings
    from retrieval.dataset_shards.index_manager import _limited_threads

    monkeypatch.setattr(settings, "SHARD_CONSOLIDATION_THREADS", 1)
    before = faiss.omp_get_max_threads()
    assert _limited_threads(faiss.omp_get_max_threads)() == 1
    assert faiss.omp_get_max_threads() == before


def test_the_server_routes_and_page_are_wired(tmp_path):
    text = (REPO / "hub" / "static" / "index.html").read_text(encoding="utf-8")
    server = (REPO / "hub" / "server.py").read_text(encoding="utf-8")
    for name in ("settings", "status", "cleanup", "clamp", "consolidate", "log"):
        assert f"/api/shards/{name}" in server
    assert "function viewShards" in text and "shards: viewShards" in text


def test_hub_actions_against_a_really_ingested_dataset(env, tmp_path):  # noqa: F811
    """Status, clamp, preview and confirmed cleanup, each through a real child process."""
    import os
    import time

    assert env.ingest("--consolidate") == 0
    environ = dict(os.environ, MEMORY_VECTOR_DIM="4", MEMORY_SHARD_MEMORY_CLAMP_MIN_MIB="1")
    environ.pop("MEMORY_SHARD_DELETION_ENABLED", None)
    body = {"source": str(env.work.parent / "source.tsv"), "cache_dir": str(env.work)}

    def config(**extra):
        return service(tmp_path, dict(environ, **extra))

    assert shards.status(config(), body)["status"]["consolidation"] == "published"
    assert shards.clamp(config(), dict(body, set=700))["ok"]
    assert shards.status(config(), body)["status"]["memory_clamp_mib"] == 700
    blocked = shards.cleanup(config(), body)
    assert blocked["token"] is None and "Preview only" in blocked["output"]

    allowed = config(MEMORY_SHARD_DELETION_ENABLED="true")
    token = shards.cleanup(allowed, body)["token"]
    assert len(env.files("embeddings.journal")) == 3
    assert shards.cleanup(allowed, dict(body, confirm=token))["ok"]
    assert env.files("embeddings.journal") == [] and len(env.files("vectors.faiss")) == 4

    started = shards.consolidate(config(), body, tmp_path)
    assert started["ok"] and started["log"].startswith("consolidate-")
    time.sleep(8)
    assert shards.log_tail(tmp_path, started["log"])["output"]
