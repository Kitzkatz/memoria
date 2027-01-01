"""Regression tests for benchmark isolation, worker selection and release fixes."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from blackboard.core import Blackboard
from blackboard.scheduler import Scheduler
from blackboard.worker_plugins import load_worker_plugins
from benchmark import worker_modes
from db import crud, schema
from graph.numpy_graph import NumpyGraph
from ranking.tfidf import TFIDF
from retrieval.inverted_index import InvertedIndex


ROOT = Path(__file__).resolve().parents[1]


def _load_memory_submodule(name):
    """Load a small memory helper without importing the FAISS-heavy package root."""
    import importlib.util
    import sys
    import types
    package = sys.modules.get("memory")
    if package is None or not hasattr(package, "__path__"):
        package = types.ModuleType("memory")
        package.__path__ = [str(ROOT / "memory")]
        sys.modules["memory"] = package
    full_name = f"memory.{name}"
    if full_name in sys.modules:
        return sys.modules[full_name]
    spec = importlib.util.spec_from_file_location(full_name, ROOT / "memory" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    return module


def _record(text="memory", memory_type="general"):
    return SimpleNamespace(
        text=text,
        normalized_text=text.lower(),
        tokens=text.lower().split(),
        token_count=len(text.split()),
        memory_type=memory_type,
        metadata={},
        entities=[],
        relationships=[],
        importance=0.5,
    )


def test_tfidf_empty_rebuild_clears_previous_scope():
    ranker = TFIDF()
    ranker.build([["old", "scope"]], doc_ids=[10])
    assert ranker.score("old", ["old"]) > 0
    ranker.build([], doc_ids=[])
    assert ranker.corpus_size == 0
    assert ranker.num_terms == 0
    assert ranker.score("old", ["old"]) == 0


def test_tfidf_incremental_add_replace_and_remove():
    ranker = TFIDF()
    ranker.build([["alpha", "beta"]], doc_ids=[1])
    ranker.add_documents([2], [["alpha", "gamma"]])
    assert ranker.corpus_size == 2
    assert ranker.get_idf("alpha") < ranker.get_idf("gamma")
    ranker.add_documents([2], [["delta"]])
    assert ranker.corpus_size == 2
    assert ranker.get_idf("gamma") == 0
    assert ranker.get_idf("delta") > 0
    ranker.remove_document(2)
    assert ranker.corpus_size == 1
    assert ranker.get_idf("delta") == 0


def test_inverted_index_json_round_trip_preserves_integer_memory_ids(tmp_path):
    class DB:
        def fetch_all(self):
            return [
                {"id": 41, "normalized_text": "alpha beta alpha"},
                {"id": 99, "normalized_text": "alpha gamma"},
            ]

    index = InvertedIndex(DB())
    index.build()
    path = tmp_path / "index.json"
    index.save(str(path))
    restored = InvertedIndex(DB())
    restored.load(str(path))
    assert restored.positional_index["alpha"] == {41: [0, 2], 99: [0]}
    assert restored.term_frequency("alpha", 41) == 2
    assert restored.proximity_search(["alpha", "beta"], 0) == {41: 0}
    assert restored.remove_memory(41)
    assert 41 not in restored._indexed_ids


def test_general_type_fetch_is_bounded_and_supported():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    lock = threading.RLock()
    try:
        schema.init_schema(conn, lock)
        ids = crud.insert_many(conn, lock, [_record("general one"), _record("general two")])
        rows = crud.fetch_many_by_type(conn, "general", limit=1)
        assert len(rows) == 1
        assert rows[0]["memory_type"] == "general"
        assert rows[0]["id"] in ids
    finally:
        conn.close()


def test_crud_insert_rolls_back_main_row_when_type_shadow_insert_fails():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    lock = threading.RLock()
    try:
        schema.init_schema(conn, lock)
        conn.execute("DROP TABLE memories_semantic")
        conn.commit()
        with pytest.raises(sqlite3.OperationalError):
            crud.insert(conn, lock, _record("semantic text", "semantic"))
        assert conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
        assert not conn.in_transaction
    finally:
        conn.close()


def test_crud_id_allocation_is_serialized_across_connections(tmp_path):
    path = tmp_path / "concurrent.sqlite"
    setup = sqlite3.connect(path)
    setup.row_factory = sqlite3.Row
    schema.init_schema(setup, threading.RLock())
    setup.close()
    barrier = threading.Barrier(2)
    ids = []
    errors = []

    def writer(label):
        conn = sqlite3.connect(path, timeout=5, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000")
        try:
            barrier.wait(timeout=5)
            ids.append(crud.insert(conn, threading.RLock(), _record(label)))
        except Exception as exc:  # surfaced in the assertion below
            errors.append(exc)
        finally:
            conn.close()

    threads = [threading.Thread(target=writer, args=(f"writer-{i}",)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not errors
    assert len(ids) == 2 and len(set(ids)) == 2


def test_worker_selection_supports_new_plugins_and_explicit_sets():
    settings = SimpleNamespace(
        WORKERS_TO_USE=["fusion", "configured_plugin"],
        RANKING_ENABLED=True,
        USE_BM25=True,
        USE_INVERTED_INDEX=True,
        USE_PHRASE_SEARCH=True,
        DUAL_PASS_BASE="hydra",
        RRF_K=60,
    )
    assert worker_modes.apply_mode(settings, "worker:example_keyword_worker")
    assert settings.WORKERS_TO_USE == ["example_keyword_worker"]
    assert settings.RANKING_ENABLED is False
    assert not worker_modes.mode_requires_dense("worker:example_keyword_worker")
    assert worker_modes.mode_needs_faiss_index("worker:example_keyword_worker")

    assert worker_modes.apply_mode(settings, "workers:faiss,bm25,example_keyword_worker")
    assert settings.WORKERS_TO_USE == ["faiss", "bm25", "example_keyword_worker"]
    assert worker_modes.mode_requires_dense("workers:faiss,bm25,example_keyword_worker")
    assert worker_modes.mode_requires_bm25("workers:faiss,bm25,example_keyword_worker")
    assert worker_modes.mode_is_sparse_only("worker:bm25")
    assert not worker_modes.mode_is_sparse_only("worker:example_keyword_worker")


def test_disabled_legacy_workers_are_not_imported_as_plugins():
    scheduler = Scheduler(Blackboard(), max_workers=1)
    try:
        loaded = load_worker_plugins(["phrase", "temporal", "fusion"], scheduler)
        assert loaded == {}
    finally:
        scheduler.shutdown(wait=True)


def test_dual_pass_remains_a_plugin_not_a_reserved_legacy_handler():
    scheduler = Scheduler(Blackboard(), max_workers=1)
    try:
        loaded = load_worker_plugins(["dual_pass"], scheduler)
        assert "dual_pass" in loaded
        assert "dual_pass" in scheduler.handlers
    finally:
        scheduler.shutdown(wait=True)


def test_scheduler_clear_completed_uses_blackboard_api():
    scheduler = Scheduler(Blackboard(), max_workers=1)
    try:
        task_id = scheduler.submit("noop", {})
        scheduler.blackboard.update_task(task_id, status="completed")
        assert scheduler.clear_completed() == 1
        assert scheduler.blackboard.get_task(task_id) is None
    finally:
        scheduler.shutdown(wait=True)


def test_fts5_defer_setting_is_declared():
    from cache.config import Settings
    assert "DEFER_FTS5_BUILD" in Settings.model_fields
    assert Settings().DEFER_FTS5_BUILD is False


def test_tfidf_builder_never_fetches_the_entire_corpus():
    import ast
    source = (ROOT / "system/_initializer.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    builder = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_build_tfidf"
    )
    calls = [
        node.func.attr for node in ast.walk(builder)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    ]
    assert "fetch_many_by_type" in calls
    assert "fetch_all" not in calls

    from ranking.tfidf import TFIDF

    class DB:
        def __init__(self):
            self.requested = []

        def fetch_all(self):
            raise AssertionError("TF-IDF builder must not materialize the full DB")

        def fetch_many_by_type(self, memory_type, limit):
            self.requested.append((memory_type, limit))
            return [{"id": len(self.requested), "tokens": [memory_type]}]

    db = DB()
    # Exercise the bounded sampling contract independently of FAISS/LLM imports.
    from ranking.tfidf import TFIDF
    ranker = TFIDF()
    rows = []
    for memory_type in ("general", "semantic", "episodic", "procedural", "code", "science", "relevance"):
        rows.extend(db.fetch_many_by_type(memory_type, limit=17))
    ranker.build([row["tokens"] for row in rows], doc_ids=[row["id"] for row in rows])
    assert "general" in [name for name, _ in db.requested]
    assert all(limit == 17 for _, limit in db.requested)
    assert ranker.corpus_size == len(db.requested)


def test_benchmark_adapters_allow_custom_worker_mode_syntax():
    lme = (ROOT / "benchmark/longmemeval_adapter.py").read_text(encoding="utf-8")
    locomo = (ROOT / "benchmark/locomoeval_adapter.py").read_text(encoding="utf-8")
    cuad = (ROOT / "benchmark/cuad_adapter.py").read_text(encoding="utf-8")
    assert 'worker:<name>' in lme
    assert 'worker:<name>' in locomo
    assert 'worker:<name>' in cuad
    locomo_arg = locomo.split('"--retrieval-mode"', 1)[1].split("parser.add_argument", 1)[0]
    lme_arg = lme.split('"--retrieval-mode"', 1)[1].split("parser.add_argument", 1)[0]
    assert "choices=" not in locomo_arg
    assert "choices=" not in lme_arg


def test_conversation_adapters_clear_cache_misses_and_rebuild_graph_from_active_db():
    lme = (ROOT / "benchmark/longmemeval_adapter.py").read_text(encoding="utf-8")
    locomo = (ROOT / "benchmark/locomoeval_adapter.py").read_text(encoding="utf-8")
    assert "if not skip_db_insert:\n            clear_db_fast(controller)" in lme
    assert "if not db_cache_exists:\n            clear_db_fast(controller)" in locomo
    assert "refresh_graph(" in lme
    assert "refresh_graph(" in locomo
    assert "numpy_graph.load(" not in lme
    assert "cache_identity_valid" in locomo
    assert "dataset_hash" in locomo


def test_graph_refresh_skips_dual_pass_when_base_is_sparse_fusion():
    calls = []
    system = SimpleNamespace(numpy_graph=SimpleNamespace(rebuild=lambda: calls.append(True)))
    assert not worker_modes.refresh_graph(system, ["dual_pass"], "fts5_fusion")
    assert calls == []
    assert worker_modes.refresh_graph(system, ["dual_pass"], "hydra")
    assert calls == [True]


def test_faiss_chunk_dedup_keeps_nearest_parent_distance():
    from blackboard.workers import FAISSWorker

    class VectorStore:
        def search(self, query, k):
            return [7, 7, 8], [0.1, 0.9, 0.3]

    result = FAISSWorker(VectorStore()).process({
        "vector": [0.0], "top_k": 5, "num_shards": 1, "shard_id": 0,
    })
    assert result["candidates"] == [(7, 0.1), (8, 0.3)]


def test_fusion_degrades_to_healthy_source_and_reports_raised_worker():
    from blackboard.workers import FusionWorker

    class Broken:
        def process(self, payload):
            raise RuntimeError("dense index unavailable")

    class Healthy:
        def process(self, payload):
            return {"source": "bm25", "candidates": [(23, 4.0)], "count": 1}

    worker = FusionWorker(Broken(), Healthy())
    worker._parallel = False
    result = worker.process({"top_k": 5, "tokens": ["alpha"]})
    assert result["candidates"][0][0] == 23
    assert result["candidates"][0][1] == pytest.approx(
        1 / (1 + result["diagnostics"]["rrf_k"])
    )
    assert "dense index unavailable" in result["diagnostics"]["source_errors"]["faiss"]
    worker.shutdown()


def test_explicit_worker_mode_enables_its_builtin_prerequisites():
    settings = SimpleNamespace(
        WORKERS_TO_USE=["fusion"], RANKING_ENABLED=True,
        USE_BM25=False, USE_INVERTED_INDEX=False, USE_PHRASE_SEARCH=False,
        DUAL_PASS_BASE="hydra", RRF_K=60,
    )
    assert worker_modes.apply_mode(settings, "worker:bm25")
    assert settings.USE_BM25 is True
    assert settings.USE_INVERTED_INDEX is True
    assert worker_modes.apply_mode(settings, "worker:phrase")
    assert settings.USE_PHRASE_SEARCH is True
    assert settings.USE_INVERTED_INDEX is True
    assert worker_modes.apply_mode(settings, "worker:graph")
    assert settings.USE_BM25 is False
    assert settings.USE_INVERTED_INDEX is False


def test_temporal_and_second_pass_are_not_standalone_modes():
    with pytest.raises(ValueError, match="not a standalone"):
        worker_modes.workers_for_mode("worker:temporal")
    with pytest.raises(ValueError, match="not standalone"):
        worker_modes.workers_for_mode("workers:faiss,second_pass")


def test_scope_clear_resets_all_corpus_local_caches():
    from benchmark.scope import clear_scope_state

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    lock = threading.RLock()
    schema.init_schema(conn, lock)
    crud.insert(conn, lock, _record("scope alpha"))

    class Counter:
        def __init__(self):
            self.calls = 0

        def clear(self):
            self.calls += 1

        def reset(self):
            self.calls += 1

        def build(self, *args, **kwargs):
            self.calls += 1

        def rebuild(self):
            self.calls += 1

    tfidf = TFIDF()
    tfidf.build([["old"]], doc_ids=[1])
    resolver = SimpleNamespace(clear_cache=Counter().clear)
    relationship_builder = SimpleNamespace(_entity_cache={"old": 1})
    feedback = Counter()
    relevance = Counter()
    feedback.clear_scope = feedback.clear
    relevance.clear_scope = relevance.clear
    vector = Counter()
    embeddings = Counter()
    bm25 = Counter()
    inverted = Counter()
    temporal = Counter()
    graph = Counter()
    system = SimpleNamespace(
        db=SimpleNamespace(conn=conn, lock=lock),
        vector_store=vector,
        embedding_cache=embeddings,
        bm25_ranker=bm25,
        inverted_index=inverted,
        temporal_index=temporal,
        numpy_graph=graph,
        tfidf=tfidf,
        entity_resolver=resolver,
        relationship_builder=relationship_builder,
        feedback=feedback,
        relevance_manager=relevance,
    )
    try:
        clear_scope_state(SimpleNamespace(system=system), label="test")
        assert conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
        assert tfidf.corpus_size == 0
        assert vector.calls == embeddings.calls == bm25.calls == 1
        assert inverted.calls == temporal.calls == graph.calls == 1
        assert feedback.calls == relevance.calls == 1
        assert relationship_builder._entity_cache == {}
    finally:
        conn.close()


def test_longmemeval_empty_graph_rebuild_clears_previous_graph():
    source = (ROOT / "benchmark/longmemeval_adapter.py").read_text(encoding="utf-8")
    assert 'No memories to rebuild; cleared active graph' in source
    block = source.split("def rebuild_graph_from_db", 1)[1].split("def save_bm25_cache", 1)[0]
    assert "numpy_graph.rebuild()" in block
    assert block.index("if not rows:") < block.index("return 0")


def test_gui_protects_every_data_route_and_supports_browser_api_key():
    import re
    gui_source = (ROOT / "gui.py").read_text(encoding="utf-8")
    app_source = (ROOT / "app.py").read_text(encoding="utf-8")
    html = (ROOT / "templates/index.html").read_text(encoding="utf-8")
    routes = re.findall(r'^@app\.(?:get|post)\("([^"]+)"([^\n]*)\)', gui_source, re.MULTILINE)
    for path, decorator_tail in routes:
        if path in {"/", "/health"}:
            continue
        assert "require_api_key" in decorator_tail, f"unprotected GUI route: {path}"
    assert "MEMORIA_AUTH_REQUIRED" in gui_source
    assert "MEMORIA_AUTH_REQUIRED" in app_source
    assert "sessionStorage.getItem('memoria_api_key')" in html
    assert "headers.set('X-API-Key', key)" in html
    assert "await apiFetch(" in html
    assert "memoriaApiKey" not in html


def test_release_metadata_and_packaged_entrypoint_assets_are_consistent():
    import tomllib
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["version"] == "2.0.0"
    scripts = project["project"]["scripts"]
    for command, target in scripts.items():
        module_name, function_name = target.split(":", 1)
        module_path = ROOT.joinpath(*module_name.split(".")).with_suffix(".py")
        assert module_path.is_file(), (command, target)
        assert function_name == "main"
    assert "app" in project["tool"]["setuptools"]["py-modules"]
    assert "gui" in project["tool"]["setuptools"]["py-modules"]
    assert "main" in project["tool"]["setuptools"]["py-modules"]
    assert (ROOT / "templates/index.html").is_file()
    assert not [p for p in project["tool"]["setuptools"]["package-data"]["memory"] if p.startswith("models")]


def test_default_model_is_external_and_chat_template_paths_resolve(tmp_path):
    from cache.config import settings
    from ingestion.embedding_worker import _require_local_model
    with pytest.raises(FileNotFoundError, match="does not ship model weights"):
        _require_local_model(str(tmp_path / "absent-model"))
    _require_local_model(str(tmp_path))                              # an existing folder is accepted
    _require_local_model("sentence-transformers/all-MiniLM-L6-v2")   # hub names are left alone
    assert Path(settings.CHAT_TEMPLATE_DIR).is_dir()
    assert (Path(settings.CHAT_TEMPLATE_DIR) / settings.CHAT_TEMPLATE_FILE).is_file()


def test_hydra_reports_error_dictionaries_from_sources():
    from blackboard.hydra import HydraFusionWorker

    class Broken:
        def process(self, payload):
            return {"error": "sparse backend unavailable", "candidates": [], "count": 0}

    class Healthy:
        def process(self, payload):
            return {"candidates": [(17, 0.2)], "count": 1}

    worker = HydraFusionWorker(Healthy(), Broken(), graph_worker=None, second_pass=None)
    worker._parallel = False
    result = worker.process({"vector": [0.0], "tokens": ["x"], "top_k": 3})
    assert "sparse backend unavailable" in result["diagnostics"]["source_errors"]["bm25"]
    worker.shutdown()


def test_graph_worker_does_not_query_stale_graph_after_refresh_failure():
    from blackboard.workers import GraphWorker

    class BrokenGraph:
        def refresh_if_dirty(self):
            raise RuntimeError("database scope unavailable")

        def multi_hop_search(self, *args, **kwargs):
            raise AssertionError("stale graph must not be queried")

    result = GraphWorker(BrokenGraph()).process({"entities": ["entity"], "top_k": 5})
    assert result["candidates"] == []
    assert "Graph refresh failed" in result["error"]


def test_explicit_scope_graph_refresh_clears_dirty_flag():
    calls = []
    graph = SimpleNamespace(_dirty=True, rebuild=lambda: calls.append(True))
    system = SimpleNamespace(numpy_graph=graph)
    assert worker_modes.refresh_graph(system, ["graph"])
    assert calls == [True]
    assert graph._dirty is False


def test_feedback_and_relevance_scope_reset_does_not_overwrite_user_state(tmp_path):
    FeedbackLoop = _load_memory_submodule("feedback").FeedbackLoop
    RelevanceManager = _load_memory_submodule("relevance_manager").RelevanceManager

    feedback_path = tmp_path / "feedback.json"
    relevance_path = tmp_path / "relevance.json"
    feedback_path.write_text(json.dumps({
        "memory_feedback": {"1": 0.8},
        "query_history": {"old query": [{"mem_id": 1}]},
        "last_update": {"1": 1.0},
    }), encoding="utf-8")
    relevance_path.write_text(json.dumps({
        "query_counts": {"1": 4},
        "last_accessed": {"1": 1.0},
        "user_feedback": {"1": 3},
    }), encoding="utf-8")

    feedback = FeedbackLoop(None, str(feedback_path))
    relevance = RelevanceManager(None, str(relevance_path))
    feedback.clear_scope()
    relevance.clear_scope()
    feedback._maybe_save()
    relevance._maybe_save()

    assert not feedback.memory_feedback and not feedback.query_history
    assert not relevance.query_counts and not relevance.user_feedback
    assert json.loads(feedback_path.read_text(encoding="utf-8"))["memory_feedback"] == {"1": 0.8}
    assert json.loads(relevance_path.read_text(encoding="utf-8"))["query_counts"] == {"1": 4}


def test_relevance_persistence_path_is_a_real_setting():
    from cache.config import Settings
    assert "RELEVANCE_PERSIST_PATH" in Settings.model_fields
    assert Settings().RELEVANCE_PERSIST_PATH == "relevance_data.json"


def test_benchmark_adapters_isolate_active_database_and_feedback_paths():
    for name in ("longmemeval_adapter.py", "locomoeval_adapter.py"):
        source = (ROOT / "benchmark" / name).read_text(encoding="utf-8")
        assert '"active.sqlite"' in source
        assert '"feedback_data.json"' in source
        assert '"relevance_data.json"' in source
    cuad = (ROOT / "benchmark/cuad_adapter.py").read_text(encoding="utf-8")
    assert 'cache_root / "feedback_data.json"' in cuad
    assert 'cache_root / "relevance_data.json"' in cuad


def test_persisted_feedback_and_relevance_ids_restore_as_integers(tmp_path):
    FeedbackLoop = _load_memory_submodule("feedback").FeedbackLoop
    RelevanceManager = _load_memory_submodule("relevance_manager").RelevanceManager

    feedback_path = tmp_path / "feedback.json"
    relevance_path = tmp_path / "relevance.json"
    feedback_path.write_text(json.dumps({
        "memory_feedback": {"17": 0.75},
        "query_history": {},
        "last_update": {},
    }), encoding="utf-8")
    relevance_path.write_text(json.dumps({
        "query_counts": {"17": 4},
        "last_accessed": {"17": 1.0},
        "user_feedback": {"17": 2},
    }), encoding="utf-8")
    feedback = FeedbackLoop(None, str(feedback_path))
    relevance = RelevanceManager(None, str(relevance_path))
    assert feedback.get_boost(17) > 0
    assert relevance.get_relevance_score(17) > 0
    assert 17 in feedback.memory_feedback
    assert 17 in relevance.query_counts


def test_crud_preserves_autoincrement_high_water_after_hard_delete():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    lock = threading.RLock()
    try:
        schema.init_schema(conn, lock)
        first = crud.insert(conn, lock, _record("first"))
        conn.execute("DELETE FROM memories WHERE id=?", (first,))
        conn.commit()
        second = crud.insert(conn, lock, _record("second"))
        assert second > first
        conn.execute("DELETE FROM memories WHERE id=?", (second,))
        conn.commit()
        third, fourth = crud.insert_many(
            conn, lock, [_record("third"), _record("fourth")]
        )
        assert third > second
        assert fourth == third + 1
    finally:
        conn.close()
