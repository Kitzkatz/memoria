"""Read-only status/verify: classification and detection of damage, with zero side effects."""
import hashlib
import os

import pytest

from massingest import verify as V
from retrieval.dataset_shards import attach as A
from test_massingest_pipeline import DATASET, Rig, runtime  # noqa: F401


def entry_for(rig, status="complete", total=None):
    ledger_id = rig.runtime.checkpoint_dataset_id(DATASET, rig.source)
    return {
        "dataset": DATASET, "ledger_id": ledger_id, "dataset_id": "mass_ds", "dimension": 8,
        "shard_size": rig.shard_size, "source_fingerprint": rig.runtime.source_fingerprint(rig.source),
        "status": status, "total_records": total,
    }


def inspect(rig, entry, **kw):
    kw.setdefault("ledger_id", entry["ledger_id"] if entry else rig.runtime.checkpoint_dataset_id(DATASET, rig.source))
    return V.inspect_dataset(rig.db, rig.backend, entry, dataset=DATASET, **kw)


def codes(report):
    return {f.code for f in report.findings}


def snapshot(root):
    """Every file under root with its content hash and mtime: proves a call changed nothing."""
    out = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            out[str(path)] = (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
    return out


def tear_journal(rig, size):
    """Append a partial frame header to the open shard's journal, as a crash mid-append would."""
    manifests = sorted(rig.backend.catalog.list_shards(), key=lambda m: m["shard_id"])
    target = next((m for m in manifests if m["status"] != "sealed"), manifests[-1])
    path = rig.backend.journal.path_for(target["shard_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "ab") as handle:
        handle.write(b"\x01" * size)
    return path


# ------------------------------------------------------------------ states

def test_never_started(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=5)
    report = V.inspect_dataset(rig.db, None, None, dataset=DATASET,
                               ledger_id=runtime.checkpoint_dataset_id(DATASET, rig.source))
    assert report.state == V.NOT_STARTED and report.ok


def test_completed_ingestion_is_verified_complete(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=25)
    rig.run()
    report = inspect(rig, entry_for(rig, "complete", total=25), deep=True,
                     current_fingerprint=runtime.source_fingerprint(rig.source))
    assert report.state == V.COMPLETE and report.ok, [f.__dict__ for f in report.findings]
    assert report.facts["committed"] == report.facts["ledger"] == report.facts["shard_records"] == report.facts["vectors"] == 25


def test_interrupted_ingestion_is_partial_never_complete(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=25)
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] > 3
    first = rig.run(should_stop=stop)
    assert first.cancelled
    report = inspect(rig, entry_for(rig, "partial"))
    assert report.state == V.PARTIAL and 0 < report.facts["committed"] < 25
    # even if something wrongly claims completion, verification refuses to agree
    lying = inspect(rig, entry_for(rig, "complete", total=25))
    assert lying.state == V.INCONSISTENT and "false_complete" in codes(lying)


def test_registry_total_must_match_what_is_committed(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=25)
    rig.run()
    report = inspect(rig, entry_for(rig, "complete", total=30))
    assert report.state == V.INCONSISTENT and "false_complete" in codes(report)


def test_checkpoint_without_registration_is_flagged(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=25)
    rig.run()
    report = inspect(rig, None)
    assert "not_registered" in codes(report)


# ------------------------------------------------------------------ damage detection

def test_ledger_and_checkpoint_disagreement_is_an_error(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=25)
    rig.run()
    with rig.db.lock:
        rig.db.conn.execute("DELETE FROM ingestion_documents WHERE rowid = (SELECT MIN(rowid) FROM ingestion_documents)")
        rig.db.conn.commit()
    report = inspect(rig, entry_for(rig, "complete", total=25))
    assert report.state == V.INCONSISTENT and "ledger_mismatch" in codes(report)


def test_missing_index_file_is_detected_cheaply(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=25)
    rig.run()
    shard = next(m for m in rig.backend.catalog.list_shards() if m["status"] == "sealed")
    (rig.backend.catalog._shard_path(shard["shard_id"]) / rig.backend.manager.index_filename).unlink()
    report = inspect(rig, entry_for(rig, "complete", total=25))
    assert report.state == V.INCONSISTENT and "index_missing" in codes(report)


def test_tampered_index_is_caught_only_by_the_deep_check(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=25)
    rig.run()
    shard = next(m for m in rig.backend.catalog.list_shards() if m["status"] == "sealed")
    path = rig.backend.catalog._shard_path(shard["shard_id"]) / rig.backend.manager.index_filename
    path.write_bytes(path.read_bytes() + b"tampered")
    quick = inspect(rig, entry_for(rig, "complete", total=25))
    deep = inspect(rig, entry_for(rig, "complete", total=25), deep=True)
    assert "index_corrupt" not in codes(quick)
    assert deep.state == V.INCONSISTENT and "index_corrupt" in codes(deep)


def test_a_missing_shard_leaves_a_detectable_gap(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=25)
    rig.run()
    shards = sorted(rig.backend.catalog.list_shards(), key=lambda m: m["shard_id"])
    marker_path = rig.backend.catalog._shard_path(shards[0]["shard_id"])
    victim = next(p for p in marker_path.iterdir() if "retire" in p.name.lower())
    original = rig.backend._load_retirement

    def fake(shard_id):
        marker = original(shard_id)
        if marker is not None and shard_id == shards[1]["shard_id"]:
            marker = dict(marker, start_offset=int(marker["start_offset"]) + 1)
        return marker
    rig.backend._load_retirement = fake
    report = inspect(rig, entry_for(rig, "complete", total=25))
    assert victim and "shard_gap" in codes(report) and report.state == V.INCONSISTENT


def test_vector_count_mismatch_is_caught_by_deep(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=25)
    rig.run()
    rig.backend.manager.count = lambda: 24
    report = inspect(rig, entry_for(rig, "complete", total=25), deep=True)
    assert "vector_count_mismatch" in codes(report)


def test_missing_memory_rows_are_reported(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=25)
    rig.run()
    with rig.db.lock:
        rig.db.conn.execute("DELETE FROM memories WHERE id = 3")
        rig.db.conn.commit()
    report = inspect(rig, entry_for(rig, "complete", total=25), deep=True)
    assert "memories_missing" in codes(report)


def test_a_changed_source_blocks_resume_but_not_a_finished_dataset(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=25)
    rig.run()
    done = inspect(rig, entry_for(rig, "complete", total=25), current_fingerprint="different")
    assert done.state == V.COMPLETE and "source_changed" in codes(done)           # a warning only
    partial = inspect(rig, entry_for(rig, "partial"), current_fingerprint="different")
    assert partial.state == V.INCONSISTENT and "source_changed" in codes(partial)


def test_torn_journal_tail_after_a_crash_is_not_an_error(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=25)
    calls = {"n": 0}
    rig.run(should_stop=lambda: (calls.__setitem__("n", calls["n"] + 1) or calls["n"] > 3))
    tear_journal(rig, 7)                                                           # a half-written header
    report = inspect(rig, entry_for(rig, "partial"))
    assert report.ok and report.state == V.PARTIAL and "journal_torn_tail" in codes(report)


# ------------------------------------------------------------------ read-only guarantee

def test_inspection_never_modifies_anything(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=25)
    calls = {"n": 0}
    rig.run(should_stop=lambda: (calls.__setitem__("n", calls["n"] + 1) or calls["n"] > 3))
    tear_journal(rig, 5)                                                           # a torn tail that scan() would truncate
    before = snapshot(tmp_path / "a" / "shards")
    inspect(rig, entry_for(rig, "partial"))
    inspect(rig, entry_for(rig, "partial"), deep=True)
    assert snapshot(tmp_path / "a" / "shards") == before


def test_attach_and_verify_agree_on_what_is_consistent(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=25)
    rig.run()
    assert A.check_consistency(rig.db, rig.backend, entry_for(rig))["vectors"] == 25
    assert inspect(rig, entry_for(rig, "complete", total=25), deep=True).state == V.COMPLETE


# ------------------------------------------------------------------ stranded (sealed, never retired) shards

def test_a_stranded_shard_is_named_and_blocks_a_complete_claim(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=35)
    original = rig.backend._retire_shard
    rig.backend._retire_shard = lambda db, ledger, shard_id: None if shard_id == "shard_000000" else original(db, ledger, shard_id)
    rig.run()
    report = inspect(rig, entry_for(rig, "complete", total=35))
    assert "shard_unretired" in codes(report) and "shard_gap" not in codes(report)      # no false 'gap' through it
    assert report.state == V.INCONSISTENT and "false_complete" in codes(report)
    partial = inspect(rig, entry_for(rig, "partial"))
    assert partial.state == V.PARTIAL and partial.ok                                      # a warning, not an error
