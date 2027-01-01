"""FTS5 lexical index + fts5_fusion / fts5_hydra worker twins."""

import json
import sqlite3
import threading
from types import SimpleNamespace

from blackboard.fts5_workers import (
    Fts5FusionWorker,
    Fts5HydraWorker,
    Fts5SparseWorker,
)
from blackboard.hydra import HydraFusionWorker, SecondPassWorker
from blackboard.worker_plugins import load_worker_plugins
from blackboard.worker_plugins._fts5_base import Fts5Plugin
from blackboard.workers import FusionWorker
from db import crud
from db.schema import init_schema
from retrieval.fts5_index import (
    FTS_TABLE,
    Fts5Index,
    drop_fts5,
    ensure_fts5,
    is_fts5_internal_table,
)


class _DB:
    """Minimal MemoryDB stand-in: a connection, its lock, and fetch_many."""

    def __init__(self):
        self.lock = threading.RLock()
        self._conn = self._open()

    @staticmethod
    def _open():
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        conn.row_factory = sqlite3.Row
        init_schema(conn, threading.RLock())
        return conn

    @property
    def conn(self):
        return self._conn

    def swap(self):
        self._conn = self._open()

    def fetch_many(self, ids):
        return crud.fetch_many(self._conn, ids)

    def add(self, text, tokens=None):
        tokens = tokens if tokens is not None else text.lower().split()
        cur = self._conn.execute(
            "INSERT INTO memories(text, normalized_text, tokens, token_count, tombstone) "
            "VALUES (?,?,?,?,0)",
            (text, text.lower(), json.dumps(tokens), len(tokens)),
        )
        self._conn.commit()
        return cur.lastrowid


def _corpus(db, extra=0):
    ids = {
        "apple": db.add("apple pie recipe with cinnamon"),
        "rare": db.add("zyzzyva mating habits observed"),
        "snake": db.add("config snake_case naming", ["config", "snake_case", "naming"]),
        "korean": db.add("한글 검색", ["한글", "글검", "검색"]),
    }
    for i in range(extra):
        db.add(f"the filler document number {i} about the thing")
    return ids


def _search(db, tokens, limit=10, phrases=None):
    return Fts5Index(db).search(tokens, limit, phrases)[0]


def test_ensure_backfills_and_is_idempotent():
    db = _DB()
    ids = _corpus(db)
    first = ensure_fts5(db.conn, db.lock)
    assert first["created"] and first["indexed"] == 4
    second = ensure_fts5(db.conn, db.lock)
    assert not second["created"] and not second["rebuilt"]


def test_tokens_match_project_tokenizer_exactly():
    db = _DB()
    ids = _corpus(db)
    ensure_fts5(db.conn, db.lock)
    assert _search(db, ["snake_case"])[0][0] == ids["snake"]
    assert _search(db, ["snake"]) == []  # underscore is not a split point
    assert _search(db, ["글검"])[0][0] == ids["korean"]


def test_triggers_keep_index_in_sync():
    db = _DB()
    ids = _corpus(db)
    ensure_fts5(db.conn, db.lock)

    new_id = db.add("quokka sightings")
    assert _search(db, ["quokka"])[0][0] == new_id

    db.conn.execute("UPDATE memories SET tombstone=1 WHERE id=?", (new_id,))
    db.conn.commit()
    assert _search(db, ["quokka"]) == []

    db.conn.execute(
        "UPDATE memories SET tombstone=0, tokens=? WHERE id=?",
        (json.dumps(["wombat"]), new_id),
    )
    db.conn.commit()
    assert _search(db, ["wombat"])[0][0] == new_id
    assert _search(db, ["quokka"]) == []

    db.conn.execute("DELETE FROM memories WHERE id=?", (new_id,))
    db.conn.commit()
    assert _search(db, ["wombat"]) == []


def test_drift_is_repaired_when_triggers_were_absent():
    db = _DB()
    _corpus(db)
    ensure_fts5(db.conn, db.lock)
    index = Fts5Index(db)
    index.search(["apple"], 3)  # binds this index to the current connection
    db.conn.execute("DROP TRIGGER memories_fts_ai")
    late = db.add("late arriving pangolin")
    assert index.search(["pangolin"], 3)[0] == []
    result = ensure_fts5(db.conn, db.lock)
    assert result["rebuilt"]
    assert index.search(["pangolin"], 3)[0][0][0] == late


def test_new_connection_is_indexed_automatically():
    db = _DB()
    index = Fts5Index(db)
    _corpus(db)
    assert index.search(["zyzzyva"], 5)[0]
    db.swap()  # what the CUAD/LongMemEval adapters do between corpora
    other = db.add("completely different aardvark text")
    hits = index.search(["aardvark"], 5)[0]
    assert hits and hits[0][0] == other
    assert index.search(["zyzzyva"], 5)[0] == []


def test_rare_term_outranks_and_pruning_preserves_top_hit():
    db = _DB()
    ids = _corpus(db, extra=40)
    ensure_fts5(db.conn, db.lock)
    query = ["the", "about", "thing", "zyzzyva"]

    from cache.config import settings

    original = getattr(settings, "FTS5_PRUNE_COMMON_TERMS", False)
    try:
        settings.FTS5_PRUNE_COMMON_TERMS = False
        unpruned, info = Fts5Index(db).search(query, 5)
        assert info["pruned_terms"] == 0  # off by default
        assert unpruned[0][0] == ids["rare"]

        settings.FTS5_PRUNE_COMMON_TERMS = True
        ranked, info = Fts5Index(db).search(query, 5)
    finally:
        settings.FTS5_PRUNE_COMMON_TERMS = original
    assert ranked[0][0] == ids["rare"]
    assert info["pruned_terms"] == 3  # the / about / thing are in >= half the docs


def test_all_common_terms_are_kept_rather_than_returning_nothing():
    db = _DB()
    _corpus(db, extra=40)
    ensure_fts5(db.conn, db.lock)
    from cache.config import settings

    original = getattr(settings, "FTS5_PRUNE_COMMON_TERMS", False)
    settings.FTS5_PRUNE_COMMON_TERMS = True
    try:
        ranked, info = Fts5Index(db).search(["the", "about"], 5)
    finally:
        settings.FTS5_PRUNE_COMMON_TERMS = original
    assert ranked and info["pruned_terms"] == 0


def test_phrase_clause_boosts_adjacent_match():
    db = _DB()
    near = db.add("payment shall be made within thirty days")
    far = db.add("payment is separate and many other words appear before days")
    ensure_fts5(db.conn, db.lock)

    base = dict(_search(db, ["payment", "days"]))
    boosted = dict(
        _search(
            db,
            ["payment", "days"],
            phrases=[{"tokens": ["payment", "days"], "proximity": 5, "boost": 3.0}],
        )
    )
    assert boosted[near] - base[near] > 0.4
    assert boosted[far] == base[far]


def test_phrase_boost_can_promote_a_candidate_across_top_k_cutoff():
    db = _DB()
    repeated = db.add("payment payment payment payment payment days days days days", ["payment"]*5+["days"]*4)
    exact = db.add("payment days", ["payment", "days"])
    for i in range(20): db.add(f"payment other words filler {i} days", ["payment","other","words","filler",str(i),"days"])
    ensure_fts5(db.conn, db.lock)
    base = _search(db, ["payment", "days"], limit=1)
    boosted = _search(db, ["payment", "days"], limit=1, phrases=[{"tokens":["payment","days"],"proximity":0,"boost":100.0}])
    assert base[0][0] == repeated and boosted[0][0] == exact


def test_phrase_boost_preserves_order():
    db = _DB(); reverse = db.add("days then payment", ["days","then","payment"]); ordered = db.add("payment then days", ["payment","then","days"])
    ensure_fts5(db.conn, db.lock)
    ranked = dict(_search(db,["payment","days"],phrases=[{"tokens":["payment","days"],"proximity":1,"boost":10.0}]))
    assert ranked[ordered] > ranked[reverse]


def test_internal_table_detection_covers_shadow_tables():
    for name in (FTS_TABLE, f"{FTS_TABLE}_data", f"{FTS_TABLE}_idx", f"{FTS_TABLE}_docsize", f"{FTS_TABLE}_config"):
        assert is_fts5_internal_table(name)
    assert not is_fts5_internal_table("memories")
    assert not is_fts5_internal_table("memories_semantic")


def test_wipe_helper_skipping_internal_tables_keeps_index_usable():
    db = _DB()
    _corpus(db)
    ensure_fts5(db.conn, db.lock)
    names = [
        r[0]
        for r in db.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )
        if not is_fts5_internal_table(r[0])
    ]
    for name in names:
        db.conn.execute(f'DELETE FROM "{name}"')
    db.conn.commit()
    assert db.conn.execute(f"SELECT COUNT(*) FROM {FTS_TABLE}").fetchone()[0] == 0
    db.add("fresh unicorn")
    assert Fts5Index(db).search(["unicorn"], 3)[0]
    db.conn.execute(f"INSERT INTO {FTS_TABLE}({FTS_TABLE}) VALUES('integrity-check')")


# ----------------------------------------------------------------------
# Worker twins reuse the legacy fusion code, so parity is checkable.
# ----------------------------------------------------------------------


class _Fake:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def process(self, payload):
        self.calls.append(payload)
        return self.result


def test_fusion_twin_matches_legacy_rrf_for_the_same_sparse_ranking():
    db = _DB()
    ids = _corpus(db)
    ensure_fts5(db.conn, db.lock)

    sparse = Fts5SparseWorker(db)
    tokens = ["apple", "zyzzyva"]
    sparse_candidates = sparse.process({"tokens": tokens, "limit": 20})["candidates"]
    dense = {"candidates": [(ids["rare"], 0.1), (ids["apple"], 0.4), (ids["snake"], 0.9)]}

    twin = Fts5FusionWorker(_Fake(dense), sparse, 0.5).process(
        {"vector": [0.0], "tokens": tokens, "top_k": 10}
    )
    legacy = FusionWorker(
        _Fake(dense), _Fake({"candidates": sparse_candidates}), 0.5
    ).process({"vector": [0.0], "tokens": tokens, "top_k": 10})

    assert twin["source"] == "fts5_fusion"
    assert twin["candidates"] == legacy["candidates"]
    timings = twin["diagnostics"]["source_timings_ms"]
    assert "fts5" in timings and "bm25" not in timings
    top = str(twin["candidates"][0][0])
    assert "fts5_rank" in twin["diagnostics"]["source_scores"][top]
    assert "bm25_rank" not in twin["diagnostics"]["source_scores"][top]


def test_hydra_twin_matches_legacy_hydra_for_the_same_sparse_ranking():
    db = _DB()
    ids = _corpus(db)
    ensure_fts5(db.conn, db.lock)

    sparse = Fts5SparseWorker(db)
    tokens = ["apple", "zyzzyva"]
    sparse_candidates = sparse.process({"tokens": tokens, "limit": 20})["candidates"]
    dense = {"candidates": [(ids["rare"], 0.1), (ids["apple"], 0.4), (ids["snake"], 0.9)]}
    graph = {"candidates": [(ids["apple"], 2.0), (ids["rare"], 1.0)]}
    payload = {"vector": [0.0], "tokens": tokens, "entities": ["x"], "top_k": 10}

    twin = Fts5HydraWorker(
        _Fake(dense), sparse, _Fake(graph), SecondPassWorker(db)
    ).process(dict(payload))
    legacy = HydraFusionWorker(
        _Fake(dense), _Fake({"candidates": sparse_candidates}), _Fake(graph), SecondPassWorker(db)
    ).process(dict(payload))

    assert twin["source"] == "fts5_hydra"
    assert twin["candidates"] == legacy["candidates"]
    assert "fts5" in twin["diagnostics"]["source_timings_ms"]
    assert twin["diagnostics"]["source_counts"] == legacy["diagnostics"]["source_counts"]


def test_plugin_emits_a_single_global_task_and_loads_through_the_loader():
    db = _DB()
    _corpus(db)

    class _Scheduler:
        def __init__(self):
            self.handlers = {"faiss": lambda payload: {"candidates": []}}
            self.worker_plugins = {}

        def register_worker_plugin(self, worker):
            self.handlers[worker.name] = worker.process
            self.worker_plugins[worker.name] = worker

    scheduler = _Scheduler()
    system = SimpleNamespace(db=db, scheduler=scheduler)
    plugins = load_worker_plugins(["fts5_fusion", "fts5_hydra"], scheduler, system=system)
    assert set(plugins) == {"fts5_fusion", "fts5_hydra"}
    # bind() made the index current before any query ran
    assert db.conn.execute(f"SELECT COUNT(*) FROM {FTS_TABLE}").fetchone()[0] == 4

    plugin = plugins["fts5_fusion"]
    assert isinstance(plugin, Fts5Plugin)
    context = {"vector": [0.0], "tokens": ["apple"], "top_k": 5, "shard_id": 0, "num_shards": 3}
    assert len(plugin.build_tasks(context)) == 1
    assert plugin.build_tasks({**context, "shard_id": 2}) == []

    task = plugin.build_tasks(context)[0]["payload"]
    assert task["num_shards"] == 1 and task["shard_id"] == 0
    result = scheduler.handlers["fts5_fusion"](task)
    assert result["source"] == "fts5_fusion"
    assert result["candidates"]


def test_drop_fts5_removes_index_and_triggers():
    db = _DB()
    _corpus(db)
    ensure_fts5(db.conn, db.lock)
    drop_fts5(db.conn, db.lock)
    left = [r[0] for r in db.conn.execute("SELECT name FROM sqlite_master WHERE name LIKE 'memories_fts%'")]
    assert left == []
    db.add("inserts still work after the index is gone")
    assert ensure_fts5(db.conn, db.lock)["created"]


def test_compressed_view_mode_backfills_only_new_committed_rows():
    from retrieval.fts5_index import backfill_fts5

    db = _DB()
    conn = db.conn
    conn.execute("ALTER TABLE memories RENAME TO memories_compressed")
    conn.execute("CREATE VIEW memories AS SELECT * FROM memories_compressed")
    state = ensure_fts5(conn, db.lock, backfill=False)
    assert state["view"] is True
    assert state["triggered"] is False
    assert state["indexed"] == 0

    def insert_compressed(memory_id, text, tokens, tombstone=0):
        conn.execute(
            "INSERT INTO memories_compressed "
            "(id,text,normalized_text,tokens,token_count,tombstone) "
            "VALUES (?,?,?,?,?,?)",
            (memory_id, text, text.lower(), json.dumps(tokens), len(tokens), tombstone),
        )
        conn.commit()

    insert_compressed(101, "first pangolin", ["first", "pangolin"])
    assert backfill_fts5(conn, db.lock, batch_size=1) == 1
    assert _search(db, ["pangolin"])[0][0] == 101

    insert_compressed(102, "second wombat", ["second", "wombat"])
    assert backfill_fts5(conn, db.lock, batch_size=1) == 1
    assert _search(db, ["wombat"])[0][0] == 102
    assert backfill_fts5(conn, db.lock, batch_size=1) == 0

    insert_compressed(103, "hidden kiwi", ["hidden", "kiwi"], tombstone=1)
    assert backfill_fts5(conn, db.lock, batch_size=1) == 0
    assert _search(db, ["kiwi"]) == []
