"""Source fingerprints and durable checkpoints.

A checkpoint is only honoured when the source it was written for is provably
the same source: path, content fingerprint and a sane committed count.
"""
import hashlib
import json
import os
import sqlite3
import threading

import pytest

from _massingest_helpers import FakeDB
from massingest import fingerprint as F
from massingest.checkpoint import CheckpointError, CheckpointStore


def make_shards(root, shards=12):
    d = root / "shards"
    d.mkdir(parents=True)
    for n in range(shards):
        (d / f"part_{n:02d}.jsonl").write_text(json.dumps({"id": f"s{n}_0", "text": f"p{n}"}) + "\n")
    return d


# ------------------------------------------------------------------ single-file fingerprints

def test_single_file_fingerprint_is_deterministic_and_content_sensitive(tmp_path):
    p = tmp_path / "c.tsv"
    p.write_text("a\tb\n" * 50)
    first = F.source_fingerprint(p)
    assert first == F.source_fingerprint(p) == F.edge_sample_fingerprint(p)
    p.write_text("a\tc\n" * 50)
    assert F.source_fingerprint(p) != first


def test_large_file_fingerprint_covers_head_and_tail(tmp_path):
    p = tmp_path / "big.tsv"
    p.write_bytes(b"x\ty\n" * 700_000)                      # > 2 MiB
    first = F.source_fingerprint(p)
    with p.open("r+b") as handle:                           # change the last byte...
        stat = p.stat()
        handle.seek(-2, 2)
        handle.write(b"Z")
    os.utime(p, ns=(stat.st_atime_ns, stat.st_mtime_ns))    # ...and hide it from size/mtime
    assert F.source_fingerprint(p) != first


def test_edge_content_change_is_detected_even_with_preserved_stat(tmp_path):
    source = tmp_path / "corpus.jsonl"
    source.write_bytes(b"A" * (2 * 1024 * 1024))
    stat = source.stat()
    first = F.source_fingerprint(source)
    with source.open("r+b") as handle:
        handle.seek(-1, 2)
        handle.write(b"B")
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert F.source_fingerprint(source) != first


def test_checkpoint_dataset_id_is_stable_and_path_scoped(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert F.checkpoint_dataset_id("ds", tmp_path / "a") == F.checkpoint_dataset_id("ds", tmp_path / "a")
    assert F.checkpoint_dataset_id("ds", tmp_path / "a") != F.checkpoint_dataset_id("ds", tmp_path / "b")
    assert F.checkpoint_dataset_id("ds", tmp_path / "a").startswith("ds:")


# ------------------------------------------------------------------ memo + shard directories

def test_memo_skips_rehash_and_persists(tmp_path):
    make_shards(tmp_path)
    root = tmp_path / "shards"
    memo_path = tmp_path / "memo.json"
    memo = F.FingerprintMemo(memo_path)
    seen = []
    first = F.source_fingerprint(root, memo=memo, progress=lambda i, n, name, cached: seen.append(cached))
    assert memo.misses == 12 and memo.hits == 0 and not any(seen)

    memo2 = F.FingerprintMemo(memo_path)
    seen2 = []
    second = F.source_fingerprint(root, memo=memo2, progress=lambda i, n, name, cached: seen2.append(cached))
    assert second == first and memo2.hits == 12 and all(seen2)


def test_directory_fingerprint_notices_a_changed_shard(tmp_path):
    make_shards(tmp_path)
    root = tmp_path / "shards"
    memo = F.FingerprintMemo()
    first = F.source_fingerprint(root, memo=memo)
    (root / "part_07.jsonl").write_text(json.dumps({"id": "s7_0", "text": "CHANGED CONTENT"}) + "\n")
    assert F.source_fingerprint(root, memo=memo) != first


def test_memo_rehashes_changed_file(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"one")
    memo = F.FingerprintMemo()
    a, cached = memo.sha256(f)
    assert not cached and a == hashlib.sha256(b"one").hexdigest()
    f.write_bytes(b"two!")
    b, cached = memo.sha256(f)
    assert not cached and b == hashlib.sha256(b"two!").hexdigest()


def test_memo_ignores_corrupt_sidecar(tmp_path):
    p = tmp_path / "m.json"
    p.write_text("{nope")
    assert F.FingerprintMemo(p)._entries == {}


def test_generic_directory_fingerprint_changes_with_content(tmp_path):
    (tmp_path / "a.jsonl").write_text('{"id":"1","text":"a"}\n')
    first = F.source_fingerprint(tmp_path)
    assert first == F.source_fingerprint(tmp_path)
    (tmp_path / "a.jsonl").write_text('{"id":"1","text":"b"}\n')
    assert F.source_fingerprint(tmp_path) != first


# ------------------------------------------------------------------ checkpoints

def seed(db, dataset_id, path, fingerprint, committed, last="x"):
    with db.lock:
        db.conn.execute("INSERT INTO ingestion_checkpoints VALUES (?,?,?,?,?,CURRENT_TIMESTAMP)",
                        (dataset_id, str(path.resolve()), fingerprint, committed, last))
        db.conn.commit()


def test_get_and_committed(tmp_path):
    db = FakeDB()
    p = tmp_path / "c.tsv"
    p.write_text("a\tb\n")
    store = CheckpointStore(db)
    assert store.get("x") is None and store.committed("x") == 0
    seed(db, "x", p, "fp", 12)
    cp = store.get("x")
    assert cp["committed_records"] == 12 and cp["source_fingerprint"] == "fp"
    assert store.committed("x") == 12


def test_validate_accepts_a_matching_checkpoint_and_rejects_bad_ones(tmp_path):
    p = tmp_path / "c.tsv"
    p.write_text("a\tb\n")
    fp = F.source_fingerprint(p)
    good = {"source_path": str(p.resolve()), "source_fingerprint": fp, "committed_records": 3}
    CheckpointStore.validate(good, p, fp)
    assert CheckpointStore.validate(None, p, fp) is None

    bad_path = dict(good, source_path="/elsewhere")
    bad_fp = dict(good, source_fingerprint="different")
    bad_count = dict(good, committed_records=-1)
    for case, msg in ((bad_path, "path mismatch"), (bad_fp, "fingerprint mismatch"), (bad_count, "Invalid checkpoint")):
        with pytest.raises(CheckpointError, match=msg):
            CheckpointStore.validate(case, p, fp)


def test_legacy_metadata_fingerprint_is_accepted_once(tmp_path):
    p = tmp_path / "c.tsv"
    p.write_text("a\tb\n")
    cp = {"source_path": str(p.resolve()), "source_fingerprint": F.legacy_fingerprint(p), "committed_records": 5}
    CheckpointStore.validate(cp, p, F.source_fingerprint(p))


def test_load_validated_round_trip(tmp_path):
    db = FakeDB()
    p = tmp_path / "c.tsv"
    p.write_text("a\tb\n")
    fp = F.source_fingerprint(p)
    seed(db, "ds", p, fp, 9)
    assert CheckpointStore(db).load_validated("ds", p, fp)["committed_records"] == 9
    with pytest.raises(CheckpointError):
        CheckpointStore(db).load_validated("ds", p, "tampered")


def test_ensure_schema_creates_a_compatible_table():
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    db = type("D", (), {"conn": conn, "lock": threading.RLock()})()
    store = CheckpointStore(db)
    store.ensure_schema()
    store.ensure_schema()                                   # idempotent
    conn.execute("INSERT INTO ingestion_checkpoints VALUES ('a','/p','fp',3,'z','now')")
    assert store.committed("a") == 3
