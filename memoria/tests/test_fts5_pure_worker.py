"""The pure FTS5 worker (`fts5_sparse`): real SQLite FTS5, no dense, no graph, no fusion."""
import ast
import importlib
import json
import sqlite3
import threading
import types
from pathlib import Path

import pytest

from _massingest_helpers import load_runtime

REPO = Path(__file__).resolve().parent.parent

DOCS = {
    1: "the quick brown fox jumps over the lazy dog",
    2: "a quick brown dog sleeps all day",
    3: "brown bread and butter",
    4: "fox hunting is a quick sport",
    5: "completely unrelated text about databases",
    6: "quick quick quick brown fox",
}


class DB:
    def __init__(self, docs=DOCS):
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.execute("CREATE TABLE memories (id INTEGER PRIMARY KEY, text TEXT, tokens TEXT, tombstone INTEGER)")
        for mem_id, text in docs.items():
            self.conn.execute("INSERT INTO memories VALUES (?,?,?,0)", (mem_id, text, json.dumps(text.split())))
        self.conn.commit()


@pytest.fixture
def mods(monkeypatch):
    load_runtime(monkeypatch)          # installs light stubs (settings etc.) the shard tests also rely on
    fts5_index = importlib.import_module("retrieval.fts5_index")
    pure = importlib.import_module("blackboard.fts5_pure")
    return types.SimpleNamespace(index=fts5_index, pure=pure)


@pytest.fixture
def worker(mods):
    db = DB()
    mods.index.ensure_fts5(db.conn, db.lock)
    return mods.pure.PureFts5Worker(db)


def ids(result):
    return [m for m, _ in result["candidates"]]


def run(worker, tokens, **kw):
    return worker.process({"tokens": tokens, **kw})


# ------------------------------------------------------------------ or mode

def test_or_mode_matches_any_term_best_first(worker):
    result = run(worker, ["quick", "fox"], limit=10)
    assert result["source"] == "fts5" and result["count"] == len(result["candidates"])
    assert set(ids(result)) == {1, 2, 4, 6}
    scores = [s for _, s in result["candidates"]]
    assert scores == sorted(scores, reverse=True) and all(s > 0 for s in scores)
    assert ids(result)[0] == 6                                   # most "quick"/"fox" mass ranks first
    assert result["diagnostics"]["engine"] == "fts5" and result["diagnostics"]["mode"] == "or"


def test_or_mode_is_identical_to_the_fusion_workers_sparse_head(worker, mods):
    head, _ = worker.index.search(["quick", "fox"], 10, [])
    assert run(worker, ["quick", "fox"], limit=10)["candidates"] == head


def test_limit_precedence_payload_then_settings(worker, mods, monkeypatch):
    assert len(run(worker, ["brown"], limit=2)["candidates"]) == 2
    assert len(run(worker, ["brown"], top_k=1)["candidates"]) == 1
    monkeypatch.setattr(mods.pure.settings, "FTSW_LIMIT", 3, raising=False)
    assert len(run(worker, ["brown", "quick", "fox", "dog"])["candidates"]) == 3
    monkeypatch.setattr(mods.pure.settings, "FTSW_LIMIT", 0, raising=False)
    monkeypatch.setattr(mods.pure.settings, "TOP_K", 2, raising=False)
    assert len(run(worker, ["brown", "quick", "fox", "dog"])["candidates"]) == 2


def test_empty_and_unmatched_queries(worker):
    assert run(worker, [])["candidates"] == []
    assert run(worker, ["zzzz-no-such-term"])["candidates"] == []
    assert run(worker, ["   ", ""])["candidates"] == []


def test_tombstoned_documents_never_match(mods):
    db = DB()
    mods.index.ensure_fts5(db.conn, db.lock)
    db.conn.execute("UPDATE memories SET tombstone = 1 WHERE id = 6")
    db.conn.commit()
    result = mods.pure.PureFts5Worker(db).process({"tokens": ["quick"], "limit": 10})
    assert 6 not in ids(result)


# ------------------------------------------------------------------ and / and_fallback

def test_and_mode_requires_every_term(worker):
    result = run(worker, ["quick", "brown", "fox"], limit=10, mode="and")
    assert set(ids(result)) == {1, 6} and result["diagnostics"]["all_terms_hits"] == 2
    assert run(worker, ["quick", "databases"], limit=10, mode="and")["candidates"] == []


def test_and_fallback_ranks_all_term_matches_above_the_fill(worker):
    result = run(worker, ["quick", "brown", "fox"], limit=5, mode="and_fallback")
    got = ids(result)
    assert set(got[:2]) == {1, 6}                                  # all three terms
    assert len(got) == 5 and set(got) <= {1, 2, 3, 4, 6}
    scores = [s for _, s in result["candidates"]]
    assert scores == sorted(scores, reverse=True)                  # fill is strictly below the strict matches
    assert result["diagnostics"]["filled"] == 3


def test_and_fallback_with_no_strict_match_is_just_or(worker):
    strict = run(worker, ["quick", "databases"], limit=5, mode="and_fallback")
    assert set(ids(strict)) == set(ids(run(worker, ["quick", "databases"], limit=5, mode="or")))


def test_and_fallback_does_not_fill_when_the_limit_is_met(worker):
    result = run(worker, ["quick", "brown", "fox"], limit=2, mode="and_fallback")
    assert set(ids(result)) == {1, 6} and "filled" not in result["diagnostics"]


def test_mode_defaults_from_settings_and_is_validated(worker, mods, monkeypatch):
    monkeypatch.setattr(mods.pure.settings, "FTSW_QUERY_MODE", "and", raising=False)
    assert set(ids(run(worker, ["quick", "brown", "fox"], limit=10))) == {1, 6}
    with pytest.raises(ValueError, match="FTSW_QUERY_MODE"):
        run(worker, ["quick"], mode="fuzzy")


def test_term_cap_and_dedup(worker, mods, monkeypatch):
    monkeypatch.setattr(mods.pure.settings, "FTSW_MAX_TERMS", 1, raising=False)
    result = run(worker, ["databases", "quick", "quick"], limit=10, mode="or")
    assert set(ids(result)) == {5} and result["diagnostics"]["terms"] == 1
    monkeypatch.setattr(mods.pure.settings, "FTSW_MAX_TERMS", 0, raising=False)
    assert run(worker, ["quick", "quick"], limit=10)["diagnostics"]["terms"] == 1


def test_hostile_terms_are_quoted_not_executed(worker):
    for term in ['quick" OR "x', "NEAR(", "*", 'a"b', "col:quick", "-quick", "quick AND"]:
        run(worker, [term, "brown"], limit=5, mode="and")          # must not raise an FTS5 syntax error
        run(worker, [term, "brown"], limit=5, mode="or")


def test_weighted_phrases_work_in_or_mode(worker):
    plain = ids(run(worker, ["quick", "brown"], limit=10))
    boosted = run(worker, ["quick", "brown"], limit=10, weighted_phrases=[{"tokens": ["quick", "brown", "fox"], "proximity": 2, "boost": 5.0}])
    assert set(ids(boosted)) >= set(plain) and boosted["diagnostics"]["phrase_clauses"] == 1


# ------------------------------------------------------------------ plugin + modes

def test_plugin_is_discoverable_and_builds_one_global_task(mods):
    plugin_mod = importlib.import_module("blackboard.worker_plugins.fts5_sparse")
    plugin = plugin_mod.WORKER
    assert plugin.name == "fts5_sparse" and plugin.name.startswith("fts5_")           # fts5_index.ensure_for_system keys on this prefix
    tasks = plugin.build_tasks({"tokens": ["a", "b"], "top_k": 25, "shard_id": 0, "vector": [0.1]})
    assert len(tasks) == 1 and tasks[0]["source"] == "fts5_sparse"
    payload = tasks[0]["payload"]
    assert payload["tokens"] == ["a", "b"] and payload["limit"] == 25 and "vector" not in payload
    assert plugin.build_tasks({"tokens": ["a"], "shard_id": 3}) == []


def test_plugin_runs_through_a_bound_system(mods):
    plugin_mod = importlib.import_module("blackboard.worker_plugins.fts5_sparse")
    plugin = plugin_mod.Fts5SparsePlugin("fts5_sparse", lambda system: mods.pure.build_sparse(system))
    db = DB()
    plugin.bind(types.SimpleNamespace(db=db))                         # creates the FTS5 index + sync triggers
    out = plugin.process({"tokens": ["databases"], "limit": 5})
    assert ids(out) == [5] and out["source"] == "fts5"
    db.conn.execute("INSERT INTO memories VALUES (7,'databases and more databases',?,0)", (json.dumps(["databases", "and", "more", "databases"]),))
    db.conn.commit()
    assert set(ids(plugin.process({"tokens": ["databases"], "limit": 5}))) == {5, 7}      # triggers keep it current


def test_mode_tables_know_the_new_worker(mods):
    wm = importlib.import_module("benchmark.worker_modes")
    s = types.SimpleNamespace(WORKERS_TO_USE=[], RANKING_ENABLED=True, USE_BM25=True, USE_INVERTED_INDEX=True)
    assert wm.apply_mode(s, "fts5_sparse", include_standard=True)
    assert s.WORKERS_TO_USE == ["fts5_sparse"] and s.RANKING_ENABLED is False and s.USE_BM25 is False and s.USE_INVERTED_INDEX is False
    assert wm.apply_mode(s, "worker:fts5_sparse")
    assert s.WORKERS_TO_USE == ["fts5_sparse"] and s.USE_BM25 is False
    for spelling in ("fts5_sparse", "worker:fts5_sparse", "workers:fts5_sparse"):
        assert wm.mode_requires_fts5(spelling)
        assert wm.mode_is_sparse_only(spelling) and not wm.mode_needs_faiss_index(spelling, include_standard=True)
        assert not wm.mode_requires_bm25(spelling)
    for other in ("dense", "bm25", "fusion", "hydra", None, "worker:faiss"):
        assert not wm.mode_requires_fts5(other)
    for existing in ("fts5_fusion", "fts5_hydra", "worker:fts5_hydra"):
        assert wm.mode_requires_fts5(existing)
    assert wm.mode_requires_fts5("dual_pass", settings=types.SimpleNamespace(DUAL_PASS_BASE="fts5_hydra", WORKERS_TO_USE=["dual_pass"]))
    assert not wm.mode_requires_fts5("dual_pass", settings=types.SimpleNamespace(DUAL_PASS_BASE="hydra", WORKERS_TO_USE=["dual_pass"]))


def test_adapter_configures_the_pure_fts5_mode(monkeypatch):
    load_runtime(monkeypatch)
    from benchmark import cuad_adapter
    from cache.config import settings
    cuad_adapter.configure_retrieval_mode("fts5_sparse")
    assert settings.WORKERS_TO_USE == ["fts5_sparse"] and settings.USE_BM25 is False


def test_other_adapters_accept_the_mode():
    for name in ("cuad_adapter", "longmemeval_adapter"):
        src = (REPO / "benchmark" / f"{name}.py").read_text()
        assert '"fts5_sparse"' in src, name


def test_settings_declare_the_fts_worker_knobs():
    from hub.configview import load_schema
    by = {f.name: f for f in load_schema(REPO)}
    assert by["FTSW_QUERY_MODE"].default == "or" and by["FTSW_LIMIT"].default == 0 and by["FTSW_MAX_TERMS"].default == 0
    assert by["FTSW_QUERY_MODE"].section.startswith("Pure FTS5 worker")
