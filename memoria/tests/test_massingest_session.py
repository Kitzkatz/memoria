"""Layouts, and the rule for when an ingestion may be recorded as complete."""
import sqlite3

import pytest

from massingest import session as S
from retrieval.dataset_shards import attach as A
from test_massingest_pipeline import DATASET, Rig, runtime  # noqa: F401


def entry_of(rig, layout):
    return S.registry_entry(layout, rig.backend, fingerprint=rig.runtime.source_fingerprint(rig.source),
                            source_path=str(rig.source), status="partial")


def layout_of(rig, tmp_path):
    return S.resolve_layout(DATASET, str(rig.source), mode="isolated", settings_db_path="memory.db",
                            cache_dir=str(tmp_path / "work"))


# ------------------------------------------------------------------ layouts

def test_main_store_uses_the_configured_database(tmp_path):
    lay = S.resolve_layout("docs", str(tmp_path / "docs.jsonl"), mode="main", settings_db_path=str(tmp_path / "store" / "memory.db"))
    assert lay.db_path == (tmp_path / "store" / "memory.db").resolve() and lay.store_dir == lay.db_path.parent
    assert lay.cache_dir == lay.store_dir / "ingest" / "docs"
    assert lay.ledger_id.startswith("docs:")


def test_isolated_store_keeps_a_private_database(tmp_path):
    lay = S.resolve_layout("docs", str(tmp_path / "d.jsonl"), mode="isolated", settings_db_path=str(tmp_path / "memory.db"),
                           cache_dir=str(tmp_path / "work"))
    assert lay.db_path == (tmp_path / "work" / "ingest.sqlite").resolve() and lay.store_dir == lay.cache_dir
    assert lay.memo_path.name == "fingerprints.json" and lay.count_index_path.name == "shard_counts.json"


def test_resolving_a_layout_creates_nothing_and_is_deterministic(tmp_path):
    kw = dict(mode="main", settings_db_path=str(tmp_path / "s" / "memory.db"))
    a = S.resolve_layout("d", str(tmp_path / "x"), **kw)
    assert a == S.resolve_layout("d", str(tmp_path / "x"), **kw) and not (tmp_path / "s").exists()
    assert a.ledger_id != S.resolve_layout("d", str(tmp_path / "y"), **kw).ledger_id


def test_unknown_store_mode_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="store must be one of"):
        S.resolve_layout("d", "x", mode="elsewhere", settings_db_path="m.db")


def test_readonly_database_cannot_be_written(tmp_path):
    path = tmp_path / "m.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE t (a)")
    conn.commit()
    conn.close()
    db = S.open_readonly_db(path)
    assert db.conn.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 0
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        db.conn.execute("INSERT INTO t VALUES (1)")
    with pytest.raises(FileNotFoundError):
        S.open_readonly_db(tmp_path / "missing.db")


# ------------------------------------------------------------------ completion rule

def test_natural_end_with_consistent_counts_is_recorded_complete(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=25)
    report = rig.run()
    lay = layout_of(rig, tmp_path)
    assert S.finish(rig.db, rig.backend, entry_of(rig, lay), report, tmp_path / "reg") == "complete"
    entry = A.load_registry(tmp_path / "reg")["datasets"][lay.ledger_id]
    assert entry["status"] == "complete" and entry["total_records"] == 25 and "completed_at" in entry


def test_a_limited_run_is_recorded_partial_never_complete(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=25)
    report = rig.run(cfg={"limit_docs": 12})
    lay = layout_of(rig, tmp_path)
    assert S.finish(rig.db, rig.backend, entry_of(rig, lay), report, tmp_path / "reg") == "partial"
    entry = A.load_registry(tmp_path / "reg")["datasets"][lay.ledger_id]
    assert entry["status"] == "partial" and entry["committed_records"] == 12 and "total_records" not in entry


def test_a_cancelled_run_is_partial(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=25)
    calls = {"n": 0}
    report = rig.run(should_stop=lambda: (calls.__setitem__("n", calls["n"] + 1) or calls["n"] > 2))
    assert S.finish(rig.db, rig.backend, entry_of(rig, layout_of(rig, tmp_path)), report, tmp_path / "reg") == "partial"


def test_inconsistent_counts_block_the_complete_marker(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=25)
    report = rig.run()
    lay = layout_of(rig, tmp_path)
    with rig.db.lock:
        rig.db.conn.execute("DELETE FROM ingestion_documents WHERE rowid = (SELECT MIN(rowid) FROM ingestion_documents)")
        rig.db.conn.commit()
    A.register_dataset(tmp_path / "reg", dict(entry_of(rig, lay), status="partial"))
    with pytest.raises(A.AttachError, match="not in a consistent state"):
        S.finish(rig.db, rig.backend, entry_of(rig, lay), report, tmp_path / "reg")
    assert A.load_registry(tmp_path / "reg")["datasets"][lay.ledger_id]["status"] == "partial"   # not upgraded


def test_duplicate_count_is_recorded(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=25)
    report = rig.run()
    report.duplicates_skipped = 3
    S.finish(rig.db, rig.backend, entry_of(rig, layout_of(rig, tmp_path)), report, tmp_path / "reg")
    entry = next(iter(A.load_registry(tmp_path / "reg")["datasets"].values()))
    assert entry["duplicates_skipped"] == 3
