"""dual_pass: base fuser + optional second-embedder filter/rerank."""

import json
import sqlite3
import threading
from types import SimpleNamespace

import numpy as np

from blackboard.dual_pass import (
    DualPassConfig,
    DualPassWorker,
    SecondEmbedder,
    cascade_rescore,
    validate_base,
)
from blackboard.worker_plugins import load_worker_plugins
from db.schema import init_schema
from retrieval import dual_pass_store as store


class _DB:
    def __init__(self):
        self.lock = threading.RLock()
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        init_schema(self._conn, threading.RLock())

    @property
    def conn(self):
        return self._conn

    def add(self, text):
        tokens = text.lower().split()
        cur = self._conn.execute(
            "INSERT INTO memories(text, normalized_text, tokens, token_count, tombstone) "
            "VALUES (?,?,?,?,0)",
            (text, text.lower(), json.dumps(tokens), len(tokens)),
        )
        self._conn.commit()
        return cur.lastrowid


class _FakeModel:
    """Domain model stand-in: 'legal' texts point one way, 'cooking' another."""

    def __init__(self):
        self.doc_calls = 0
        self.query_calls = 0

    def encode(self, texts, batch_size=8, show_progress_bar=False,
               convert_to_numpy=True, normalize_embeddings=True):
        out = []
        for text in texts:
            low = text.lower()
            if low.startswith("q:"):
                self.query_calls += 1
            else:
                self.doc_calls += 1
            vec = np.array(
                [
                    3.0 if "contract" in low or "legal" in low else 0.0,
                    3.0 if "recipe" in low or "cooking" in low else 0.0,
                    1.0,
                    0.0,
                ],
                dtype=np.float32,
            )
            out.append(vec / np.linalg.norm(vec))
        return np.stack(out)


class _Base:
    def __init__(self, candidates, diagnostics=None):
        self.candidates = candidates
        self.diagnostics = diagnostics or {"source_timings_ms": {"faiss": 1.0}, "source_scores": {}}
        self.payloads = []

    def process(self, payload):
        self.payloads.append(dict(payload))
        return {
            "source": "hydra",
            "candidates": list(self.candidates),
            "diagnostics": json.loads(json.dumps(self.diagnostics)),
        }


def _embedder(model=None, **kw):
    kw.setdefault("query_prefix", "q: ")
    return SecondEmbedder("fake-domain-model", model=model or _FakeModel(), **kw)


def _setup(alpha=1.0, **cfg_kw):
    db = _DB()
    ids = {
        "cook": db.add("a cooking recipe for dinner"),
        "legal": db.add("the contract governs legal liability"),
        "misc": db.add("some unrelated memo"),
        "legal2": db.add("another legal contract clause"),
    }
    # base fuser prefers cooking first, then misc, legal2, legal
    base = _Base([(ids["cook"], 1.0), (ids["misc"], 0.8), (ids["legal2"], 0.6), (ids["legal"], 0.5)])
    cfg = DualPassConfig(alpha=alpha, min_keep=1, protect_top=0, **cfg_kw)
    return db, ids, base, cfg


def _run(worker, text="legal contract", top_k=4):
    return worker.process({"text": text, "top_k": top_k, "vector": [0.0], "tokens": ["x"]})


# ----------------------------------------------------------------------
# pure scoring
# ----------------------------------------------------------------------


def test_alpha_zero_is_a_pure_filter_that_keeps_base_order():
    cands = [(1, 1.0), (2, 0.9), (3, 0.8), (4, 0.7)]
    sims = {1: 0.9, 2: 0.1, 3: 0.8, 4: 0.7}
    cfg = DualPassConfig(alpha=0.0, min_rel_sim=0.5, min_keep=1, protect_top=0)
    out, info = cascade_rescore(cands, sims, cfg, 10)
    assert [i for i, _ in out] == [1, 3, 4]  # id 2 dropped, order untouched
    assert info["dropped"] == 1


def test_alpha_one_orders_by_second_embedder():
    cands = [(1, 1.0), (2, 0.9), (3, 0.8)]
    sims = {1: 0.1, 2: 0.5, 3: 0.9}
    out, _ = cascade_rescore(cands, sims, DualPassConfig(alpha=1.0, min_keep=1, protect_top=0), 10)
    assert [i for i, _ in out] == [3, 2, 1]


def test_protect_top_and_min_keep_limit_what_the_filter_can_remove():
    cands = [(1, 1.0), (2, 0.9), (3, 0.8), (4, 0.7)]
    sims = {1: 0.0, 2: 0.0, 3: 0.9, 4: 0.9}
    cfg = DualPassConfig(alpha=0.0, min_sim=0.5, min_keep=1, protect_top=1)
    out, _ = cascade_rescore(cands, sims, cfg, 10)
    assert [i for i, _ in out] == [1, 3, 4]  # base #1 protected, #2 dropped
    cfg = DualPassConfig(alpha=0.0, min_sim=0.5, min_keep=4, protect_top=0)
    out, _ = cascade_rescore(cands, sims, cfg, 10)
    assert len(out) == 4  # min_keep wins over the floor


def test_unscored_candidates_are_never_filtered_and_scores_stay_comparable():
    cands = [(1, 1.0), (2, 0.9), (3, 0.8)]
    sims = {1: 0.9, 2: 0.2}  # 3 has no vector
    cfg = DualPassConfig(alpha=0.5, min_rel_sim=0.9, min_keep=1, protect_top=0)
    out, info = cascade_rescore(cands, sims, cfg, 10)
    assert 3 in [i for i, _ in out]
    assert 2 not in [i for i, _ in out]
    assert all(0.0 <= s <= 1.0 for _, s in out)


def test_flat_similarities_carry_no_ranking_signal():
    cands = [(1, 1.0), (2, 0.5)]
    out, info = cascade_rescore(cands, {1: 0.4, 2: 0.4}, DualPassConfig(alpha=0.5, min_keep=1), 10)
    assert not info["informative"]
    assert [i for i, _ in out] == [1, 2]


# ----------------------------------------------------------------------
# worker
# ----------------------------------------------------------------------


def test_without_a_second_embedder_it_is_a_transparent_passthrough():
    db, ids, base, cfg = _setup()
    result = _run(DualPassWorker(base, db, None, cfg), top_k=3)
    assert [i for i, _ in result["candidates"]] == [ids["cook"], ids["misc"], ids["legal2"]]
    assert result["source"] == "dual_pass"
    assert result["diagnostics"]["dual_pass"] == {
        "applied": False, "base": "hydra", "reason": "no_second_embedder",
    }
    assert base.payloads[0]["top_k"] == 3  # no over-fetch when nothing will use it


def test_second_pass_promotes_domain_matches_and_caches_vectors():
    db, ids, base, cfg = _setup(alpha=1.0)
    model = _FakeModel()
    worker = DualPassWorker(base, db, _embedder(model), cfg)

    first = _run(worker)
    order = [i for i, _ in first["candidates"]]
    assert set(order[:2]) == {ids["legal"], ids["legal2"]}
    assert order[-1] == ids["cook"]
    info = first["diagnostics"]["dual_pass"]
    assert info["applied"] and info["new_embeds"] == 4 and info["cached"] == 0
    assert "_sims" not in info
    assert model.doc_calls == 4
    assert first["diagnostics"]["source_scores"][str(order[0])]["dual_rank"] == 1
    assert "dual_sim" in first["diagnostics"]["source_scores"][str(order[0])]
    assert "dual_query_embed" in first["diagnostics"]["source_timings_ms"]
    assert "faiss" in first["diagnostics"]["source_timings_ms"]  # base timings survive

    second = _run(worker)
    assert second["diagnostics"]["dual_pass"]["new_embeds"] == 0
    assert second["diagnostics"]["dual_pass"]["cached"] == 4
    assert model.doc_calls == 4  # nothing re-embedded
    assert model.query_calls == 1  # query embedding served from the LRU


def test_base_is_overfetched_to_the_pool_size_when_the_second_pass_will_run():
    db, ids, base, cfg = _setup(pool=25)
    _run(DualPassWorker(base, db, _embedder(), cfg), top_k=3)
    assert base.payloads[0]["top_k"] == 25


def test_new_embeds_per_query_are_capped_and_the_rest_stay_neutral():
    db, ids, base, cfg = _setup(alpha=0.5, max_new_embeds=2)
    model = _FakeModel()
    result = _run(DualPassWorker(base, db, _embedder(model), cfg))
    info = result["diagnostics"]["dual_pass"]
    assert info["new_embeds"] == 2 and info["unscored"] == 2
    assert len(result["candidates"]) == 4  # unscored candidates survive


def test_changing_the_model_discards_the_old_vector_space():
    db, ids, base, cfg = _setup()
    worker = DualPassWorker(base, db, _embedder(), cfg)
    _run(worker)
    assert store.count(db.conn) == 4

    other = SecondEmbedder("a-different-domain-model", model=_FakeModel(), query_prefix="q: ")
    worker2 = DualPassWorker(base, db, other, cfg)
    result = _run(worker2)
    assert result["diagnostics"]["dual_pass"]["new_embeds"] == 4  # recomputed, not reused


def test_vectors_follow_memory_edits_and_deletes():
    db, ids, base, cfg = _setup()
    _run(DualPassWorker(base, db, _embedder(), cfg))
    assert store.count(db.conn) == 4

    db.conn.execute("UPDATE memories SET text='changed text', normalized_text='changed text' WHERE id=?", (ids["misc"],))
    db.conn.execute("DELETE FROM memories WHERE id=?", (ids["cook"],))
    db.conn.commit()
    assert store.count(db.conn) == 2
    assert ids["misc"] not in store.get_vectors(db.conn, [ids["misc"]])


def test_generic_table_wipe_clears_the_vectors_safely():
    db, ids, base, cfg = _setup()
    _run(DualPassWorker(base, db, _embedder(), cfg))
    for (name,) in db.conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall():
        db.conn.execute(f'DELETE FROM "{name}"')
    db.conn.commit()
    assert store.count(db.conn) == 0


def test_a_missing_model_degrades_to_the_base_result_and_is_not_retried():
    db, ids, base, cfg = _setup()
    broken = SecondEmbedder("/definitely/not/a/model")
    worker = DualPassWorker(base, db, broken, cfg)

    first = _run(worker)
    assert [i for i, _ in first["candidates"]] == [ids["cook"], ids["misc"], ids["legal2"], ids["legal"]]
    assert first["diagnostics"]["dual_pass"]["reason"].startswith("embedder_load_failed")
    assert worker._disabled
    again = _run(worker)
    assert again["diagnostics"]["dual_pass"]["reason"].startswith("embedder_load_failed")
    assert base.payloads[1]["top_k"] == 4  # no over-fetch once disabled


def test_encode_errors_never_break_retrieval():
    class Exploding(_FakeModel):
        def encode(self, *a, **k):
            raise RuntimeError("boom")

    db, ids, base, cfg = _setup()
    result = _run(DualPassWorker(base, db, _embedder(Exploding()), cfg))
    assert len(result["candidates"]) == 4
    assert result["diagnostics"]["dual_pass"]["reason"].startswith("error: RuntimeError")


def test_confidence_gate_skips_the_second_pass():
    db, ids, _, cfg = _setup(skip_base_lead=0.3)
    base = _Base([(ids["cook"], 1.0), (ids["misc"], 0.2), (ids["legal"], 0.1)])
    model = _FakeModel()
    result = _run(DualPassWorker(base, db, _embedder(model), cfg))
    assert result["diagnostics"]["dual_pass"]["reason"] == "base_confident"
    assert model.doc_calls == 0 and model.query_calls == 0


def test_empty_query_or_single_candidate_skips_cleanly():
    db, ids, base, cfg = _setup()
    worker = DualPassWorker(base, db, _embedder(), cfg)
    assert _run(worker, text="  ")["diagnostics"]["dual_pass"]["reason"] == "empty_query"
    one = DualPassWorker(_Base([(ids["cook"], 1.0)]), db, _embedder(), cfg)
    assert _run(one)["diagnostics"]["dual_pass"]["reason"] == "too_few_candidates"


def test_precompute_embeds_everything_once():
    db, ids, base, cfg = _setup()
    model = _FakeModel()
    worker = DualPassWorker(base, db, _embedder(model), cfg)
    assert worker.precompute() == 4
    assert store.missing_ids(db.conn) == []
    assert worker.precompute() == 0
    assert model.doc_calls == 4
    result = _run(worker)
    assert result["diagnostics"]["dual_pass"]["new_embeds"] == 0


def test_prefixes_and_truncation_are_applied_before_encoding():
    seen = []

    class Spy(_FakeModel):
        def encode(self, texts, **kw):
            seen.extend(texts)
            return super().encode(texts, **kw)

    emb = SecondEmbedder("m", model=Spy(), query_prefix="q: ", doc_prefix="passage: ", max_chars=10)
    emb.embed_query("legal contract question that is long")
    emb.embed_docs(["x" * 50])
    assert seen[0] == "q: legal cont"
    assert seen[1] == "passage: " + "x" * 10


# ----------------------------------------------------------------------
# configuration / plugin
# ----------------------------------------------------------------------


def test_second_embedder_is_none_unless_a_path_is_configured():
    from cache.config import settings

    original = getattr(settings, "SECOND_EMBEDDER_PATH", None)
    try:
        for value in (None, "", "   "):
            settings.SECOND_EMBEDDER_PATH = value
            assert SecondEmbedder.from_settings() is None
        settings.SECOND_EMBEDDER_PATH = "memory/models/domain"
        assert SecondEmbedder.from_settings().path == "memory/models/domain"
    finally:
        settings.SECOND_EMBEDDER_PATH = original


def test_invalid_base_is_rejected_loudly():
    import pytest

    with pytest.raises(ValueError):
        validate_base("bm25")
    assert validate_base("fts5_hydra") == "fts5_hydra"


def test_plugin_loads_binds_and_emits_one_task_with_query_text():
    from cache.config import settings

    class _Scheduler:
        def __init__(self, db):
            self.handlers = {"faiss": lambda p: {"candidates": []}, "hydra": lambda p: {"candidates": []}}
            self.worker_plugins = {}

        def register_worker_plugin(self, worker):
            self.handlers[worker.name] = worker.process
            self.worker_plugins[worker.name] = worker

    db = _DB()
    scheduler = _Scheduler(db)
    system = SimpleNamespace(db=db, scheduler=scheduler)
    original = getattr(settings, "DUAL_PASS_BASE", "hydra")
    settings.DUAL_PASS_BASE = "hydra"
    try:
        plugins = load_worker_plugins(["dual_pass"], scheduler, system=system)
    finally:
        settings.DUAL_PASS_BASE = original
    plugin = plugins["dual_pass"]
    context = {"vector": [0.0], "tokens": ["a"], "text": "hello", "top_k": 7, "shard_id": 0, "num_shards": 3}
    tasks = plugin.build_tasks(context)
    assert len(tasks) == 1 and tasks[0]["payload"]["text"] == "hello"
    assert plugin.build_tasks({**context, "shard_id": 1}) == []
    result = scheduler.handlers["dual_pass"](tasks[0]["payload"])
    assert result["source"] == "dual_pass"
    assert result["diagnostics"]["dual_pass"]["reason"] in {"no_second_embedder", "too_few_candidates"}


def test_bad_base_name_fails_at_load_time():
    import pytest
    from cache.config import settings

    class _Scheduler:
        handlers = {}

        def register_worker_plugin(self, worker):
            self.handlers[worker.name] = worker.process

    original = getattr(settings, "DUAL_PASS_BASE", "hydra")
    settings.DUAL_PASS_BASE = "nonsense"
    try:
        with pytest.raises(ValueError):
            load_worker_plugins(["dual_pass"], _Scheduler(), system=SimpleNamespace(db=_DB()))
    finally:
        settings.DUAL_PASS_BASE = original
