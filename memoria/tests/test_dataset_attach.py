"""Attaching ingested dataset shards to the normal search path, behind a consistency gate."""
import json
import types

import numpy as np
import pytest

from _massingest_helpers import DIM, text_vector
from retrieval.dataset_shards import attach as A
from test_massingest_pipeline import DATASET, Rig, runtime  # noqa: F401  (runtime is a fixture)


class PrimaryStore:
    """Stand-in for the primary VectorStore: returns canned (ids, distances)."""

    def __init__(self, ids=(), distances=()):
        self.canned = (list(ids), list(distances))
        self.calls = []

    def search(self, vector, k=None):
        self.calls.append(k)
        return self.canned


def make_system(rig, store=None):
    return types.SimpleNamespace(db=rig.db, vector_store=store or PrimaryStore())


def entry_for(rig, status="complete"):
    ledger_id = rig.runtime.checkpoint_dataset_id(DATASET, rig.source)
    return {
        "dataset": DATASET, "ledger_id": ledger_id, "dataset_id": "mass_ds", "dimension": DIM,
        "shard_size": rig.shard_size, "source_fingerprint": rig.runtime.source_fingerprint(rig.source),
        "status": status,
    }


# ------------------------------------------------------------------ merging

def test_merge_orders_by_distance_dedupes_ids_and_truncates():
    ids, dist = A.merge_results([([1, 2, 3], [0.3, 0.1, 0.5]), ([3, 4], [0.2, 0.4])], 4)
    assert ids == [2, 3, 1, 4] and dist == [0.1, 0.2, 0.3, 0.4]          # id 3 keeps its best (0.2) distance
    assert A.merge_results([([], [])], 5) == ([], [])


def test_merge_is_deterministic_on_distance_ties():
    ids, _ = A.merge_results([([9, 5], [0.5, 0.5])], 2)
    assert ids == [5, 9]


# ------------------------------------------------------------------ registry

def test_registry_roundtrip_is_atomic_and_updates_in_place(tmp_path):
    entry = {"dataset": "d", "ledger_id": "d:abc", "dataset_id": "d_1", "dimension": 4, "shard_size": 10,
             "source_fingerprint": "fp", "status": "partial"}
    A.register_dataset(tmp_path, entry)
    A.register_dataset(tmp_path, dict(entry, status="complete"))
    registry = A.load_registry(tmp_path)
    assert list(registry["datasets"]) == ["d:abc"] and registry["datasets"]["d:abc"]["status"] == "complete"
    assert not list(tmp_path.glob("*.tmp"))
    assert A.unregister_dataset(tmp_path, "d:abc") and not A.unregister_dataset(tmp_path, "d:abc")


def test_registry_validates_entries_and_rejects_corruption(tmp_path):
    with pytest.raises(ValueError, match="missing"):
        A.register_dataset(tmp_path, {"dataset": "d"})
    with pytest.raises(ValueError, match="status"):
        A.register_dataset(tmp_path, {"dataset": "d", "ledger_id": "l", "dataset_id": "x", "dimension": 1,
                                      "shard_size": 1, "source_fingerprint": "f", "status": "done"})
    (tmp_path / A.REGISTRY_FILENAME).write_text("{not json")
    with pytest.raises(A.AttachError, match="unreadable"):
        A.load_registry(tmp_path)
    (tmp_path / A.REGISTRY_FILENAME).write_text(json.dumps({"datasets": []}))
    with pytest.raises(A.AttachError, match="malformed"):
        A.load_registry(tmp_path)
    assert A.load_registry(tmp_path / "nowhere")["datasets"] == {}


# ------------------------------------------------------------------ consistency gate

def test_consistent_dataset_passes_the_gate(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=12)
    rig.run()
    counts = A.check_consistency(rig.db, rig.backend, entry_for(rig))
    assert counts == {"committed": 12, "ledger": 12, "vectors": 12}


def test_gate_rejects_vectors_that_do_not_match_the_checkpoint(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=12)
    rig.run()
    entry = entry_for(rig)
    with rig.db.lock:
        rig.db.conn.execute("UPDATE ingestion_checkpoints SET committed_records = 11 WHERE dataset_id = ?", (entry["ledger_id"],))
        rig.db.conn.commit()
    with pytest.raises(A.AttachError, match="not in a consistent state"):
        A.check_consistency(rig.db, rig.backend, entry)


def test_gate_rejects_a_ledger_that_disagrees(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=12)
    rig.run()
    entry = entry_for(rig)
    with rig.db.lock:
        rig.db.conn.execute("DELETE FROM ingestion_documents WHERE dataset_id = ? AND source_id IN (SELECT source_id FROM ingestion_documents WHERE dataset_id = ? LIMIT 1)", (entry["ledger_id"], entry["ledger_id"]))
        rig.db.conn.commit()
    with pytest.raises(A.AttachError, match="ledger=11"):
        A.check_consistency(rig.db, rig.backend, entry)


# ------------------------------------------------------------------ routing

def test_attached_search_merges_primary_and_shard_results(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=12)
    rig.run()
    primary = PrimaryStore(ids=[900], distances=[-1.0])
    system = make_system(rig, primary)
    handle = A.attach_dataset_shards(system, [rig.backend])
    ids, dists = system.vector_store.search(text_vector("doc number 3"), 5)
    assert ids[0] == 900 and 0 < len(ids) <= 5 and dists == sorted(dists)
    assert primary.calls == [5]
    handle.detach()
    handle.detach()                                   # idempotent
    assert system.vector_store.search(text_vector("x"), 5) == ([900], [-1.0])


def test_attached_search_handles_degenerate_inputs(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=12)
    rig.run()
    system = make_system(rig)
    A.attach_dataset_shards(system, [rig.backend])
    assert system.vector_store.search(None, 5) == ([], [])
    assert system.vector_store.search(text_vector("x"), 0) == ([], [])
    with pytest.raises(A.AttachError):
        A.attach_dataset_shards(system, [])


def test_registered_datasets_attach_only_when_consistent(runtime, tmp_path, monkeypatch):
    good = Rig(runtime, tmp_path, monkeypatch, n=12, name="good")
    good.run()
    root = tmp_path / "registry"
    A.register_dataset(root, entry_for(good))
    system = make_system(good, PrimaryStore(ids=[1], distances=[0.5]))
    results = A.attach_registered_datasets(system, root, build_backend=lambda entry, r: good.backend)
    assert results[0]["attached"] and results[0]["vectors"] == 12 and hasattr(system, "dataset_attach")

    bad_system = make_system(good)
    with good.db.lock:
        good.db.conn.execute("UPDATE ingestion_checkpoints SET committed_records = 3")
        good.db.conn.commit()
    results = A.attach_registered_datasets(bad_system, root, build_backend=lambda entry, r: good.backend)
    assert not results[0]["attached"] and "not in a consistent state" in results[0]["reason"]
    assert not hasattr(bad_system, "dataset_attach")                       # nothing half-attached


def test_partial_datasets_can_be_refused(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=12)
    rig.run()
    root = tmp_path / "registry"
    A.register_dataset(root, entry_for(rig, status="partial"))
    system = make_system(rig)
    refused = A.attach_registered_datasets(system, root, build_backend=lambda e, r: rig.backend, allow_partial=False)
    assert not refused[0]["attached"] and "partial" in refused[0]["reason"]
    allowed = A.attach_registered_datasets(system, root, build_backend=lambda e, r: rig.backend)
    assert allowed[0]["attached"]


def test_one_bad_dataset_does_not_hide_the_others(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=12)
    rig.run()
    root = tmp_path / "registry"
    A.register_dataset(root, entry_for(rig))
    A.register_dataset(root, dict(entry_for(rig), ledger_id="zzz:broken", dataset="broken"))

    def builder(entry, r):
        if entry["dataset"] == "broken":
            raise RuntimeError("shard files missing")
        return rig.backend

    results = {r["dataset"]: r for r in A.attach_registered_datasets(make_system(rig), root, build_backend=builder)}
    assert results[DATASET]["attached"] and not results["broken"]["attached"]
    assert "shard files missing" in results["broken"]["reason"]
