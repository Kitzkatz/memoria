"""DatasetShardBackend: crash recovery, orphan journal frames, legacy migration, rollover, codebook sampling.

Everything runs against isolated temporary storage; FAISS is replaced by a small
persistent stand-in so the recovery *protocol* (journal -> SQLite -> index -> manifest)
is what is under test.
"""
import sqlite3
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest

from test_massingest_pipeline import runtime  # noqa: F401  (fixture)


class _FakeVectorStore:
    """Small persistent FAISS stand-in for recovery protocol tests."""

    _persisted = {}

    def __init__(self, dim, index_path=None, autosave=True, mmap=False):
        self.dim = dim
        self.index_path = index_path
        self.rows = {
            key: value.copy()
            for key, value in self._persisted.get(index_path, {}).items()
        }
        self.last_save_error = None

    def stats(self):
        return {"total": len(self.rows), "train_buffer_size": 0}

    def ids(self):
        return list(self.rows)

    def store_many(self, ids, vectors, persist=False, **kwargs):
        for memory_id, vector in zip(ids, vectors):
            self.rows[int(memory_id)] = np.asarray(
                vector, dtype=np.float32
            ).copy()

    def reset_and_delete(self):
        self.rows.clear()
        self._persisted.pop(self.index_path, None)

        if self.index_path is not None:
            Path(self.index_path).unlink(missing_ok=True)

    def save(self):
        self._persisted[self.index_path] = {
            key: value.copy() for key, value in self.rows.items()
        }

        if self.index_path is not None:
            path = Path(self.index_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fake-faiss-index")

        return True

    def finalize_training(self, force_flat_fallback=False):
        return True

    def search(self, vector, k=None):
        ids = sorted(self.rows)
        if k is not None:
            ids = ids[:k]
        return ids, [0.0] * len(ids)



def _backend_cls(monkeypatch):
    shared = sys.modules.get("shared")
    if shared is None:
        shared = types.ModuleType("shared")
        shared.__path__ = []
        sys.modules["shared"] = shared
    interface = types.ModuleType("shared.memory_interface")
    interface.MemoryInterface = object
    monkeypatch.setitem(sys.modules, "shared.memory_interface", interface)
    vector_store = types.ModuleType("retrieval.vector_store")
    vector_store.VectorStore = _FakeVectorStore
    monkeypatch.setitem(sys.modules, "retrieval.vector_store", vector_store)
    from retrieval.dataset_shards.backend import DatasetShardBackend
    return DatasetShardBackend


class _FakeDB:
    def __init__(self):
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(
            "CREATE TABLE ingestion_documents "
            "(dataset_id TEXT, source_id TEXT, memory_id INTEGER)"
        )
        self.conn.execute(
            "CREATE TABLE memories "
            "(id INTEGER PRIMARY KEY, text TEXT, normalized_text TEXT)"
        )
        self.conn.commit()

    def add(self, dataset_id, source_ids, memory_ids):
        with self.lock:
            self.conn.executemany(
                "INSERT INTO ingestion_documents VALUES (?, ?, ?)",
                [
                    (dataset_id, source_id, memory_id)
                    for source_id, memory_id in zip(source_ids, memory_ids)
                ],
            )
            self.conn.executemany(
                "INSERT INTO memories VALUES (?, ?, ?)",
                [
                    (memory_id, f"text-{source_id}", f"text-{source_id}")
                    for source_id, memory_id in zip(source_ids, memory_ids)
                ],
            )
            self.conn.commit()

    def fetch_many(self, memory_ids):
        with self.lock:
            placeholders = ",".join("?" for _ in memory_ids)
            rows = self.conn.execute(
                f"SELECT * FROM memories WHERE id IN ({placeholders})",
                list(memory_ids),
            ).fetchall()

        return {int(row["id"]): dict(row) for row in rows}


def test_reconcile_rebuilds_faiss_from_committed_journal_after_crash(
    tmp_path, monkeypatch
):
    backend_cls = _backend_cls(monkeypatch)
    db = _FakeDB()
    ledger_id = "ledger-source"
    vectors = np.arange(8, dtype=np.float32).reshape(2, 4)

    first = backend_cls(
        tmp_path, "shard_test", 10, 4, "fingerprint-v1"
    )
    shard = first.ensure_active_shard(2)["shard_id"]
    first.append_batch(shard, 0, ["doc-a", "doc-b"], vectors)
    db.add(ledger_id, ["doc-a", "doc-b"], [101, 102])

    # Simulate a process stop after SQLite committed but before FAISS and the
    # lifecycle manifest were updated.
    recovered = backend_cls(
        tmp_path, "shard_test", 10, 4, "fingerprint-v1"
    )
    orphan = recovered.reconcile(db, ledger_id, 2)

    assert orphan is None
    assert recovered.count() == 2
    rebuilt = recovered.manager.open_shard(shard)
    assert rebuilt.stats()["total"] == 2
    assert set(rebuilt.rows) == {101, 102}
    assert recovered.catalog.get_shard(shard)["record_count"] == 2


def test_reconcile_preserves_uncommitted_journal_frame_for_retry(
    tmp_path, monkeypatch
):
    backend_cls = _backend_cls(monkeypatch)
    db = _FakeDB()
    backend = backend_cls(
        tmp_path, "shard_orphan", 10, 4, "fingerprint-v1"
    )
    shard = backend.ensure_active_shard(2)["shard_id"]
    vectors = np.arange(8, dtype=np.float32).reshape(2, 4)
    backend.append_batch(shard, 0, ["doc-a", "doc-b"], vectors)

    orphan = backend.reconcile(db, "ledger-source", 0)
    assert orphan is not None
    assert orphan.start_offset == 0

    found = backend.find_batch_any(0, ["doc-a", "doc-b"])
    assert found is not None
    assert found[0] == shard
    np.testing.assert_array_equal(found[2], vectors)


class _FakeEmbedder:
    def embed_many_array(self, texts):
        return np.asarray(
            [
                [float(len(text)), float(index), 0.25, 0.5]
                for index, text in enumerate(texts)
            ],
            dtype=np.float32,
        )


def test_legacy_migration_regenerates_vectors_when_faiss_cannot_reconstruct(
    tmp_path, monkeypatch
):
    backend_cls = _backend_cls(monkeypatch)
    db = _FakeDB()
    ledger_id = "legacy-source"
    db.add(ledger_id, ["doc-a", "doc-b"], [201, 202])
    backend = backend_cls(
        tmp_path, "shard_legacy", 10, 4, "fingerprint-v1"
    )

    backend.migrate_legacy_index(
        db,
        ledger_id,
        2,
        legacy_vector_store=None,
        legacy_embedder=_FakeEmbedder(),
    )

    assert backend.count() == 2
    frames = backend.journal.list_frames()
    assert len(frames) == 1
    metadata, vectors = backend.journal.read_frame(frames[0])
    assert metadata["source_ids"] == ["doc-a", "doc-b"]
    assert vectors.shape == (2, 4)




def test_backend_rolls_to_next_physical_shard_at_target_size(
    tmp_path, monkeypatch
):
    backend_cls = _backend_cls(monkeypatch)
    backend = backend_cls(
        tmp_path, "shard_rollover", 2, 4, "fingerprint-v1"
    )

    db = _FakeDB()
    ledger_id = "ledger-rollover"

    first = backend.ensure_active_shard(2)
    shard_id = first["shard_id"]
    vectors = np.ones((2, 4), dtype=np.float32)

    backend.append_batch(shard_id, 0, ["a", "b"], vectors)
    db.add(ledger_id, ["a", "b"], [1, 2])

    backend.manager.store(
        shard_id,
        np.asarray([1, 2], dtype=np.int64),
        vectors,
        persist=False,
    )

    backend.commit_batch(
        shard_id,
        0,
        2,
        db=db,
        ledger_dataset_id=ledger_id,
    )

    assert backend.catalog.get_shard(shard_id)["status"] == "sealed"
    assert backend.journal.list_frames() == []

    retired = backend.retired_shards()
    assert len(retired) == 1
    assert retired[0][0]["shard_id"] == shard_id

    second = backend.ensure_active_shard(1)

    assert second["shard_id"] != shard_id
    assert second["record_count"] == 0


class _FakeEmbedder:
    def embed_many_array(self, texts):
        return np.asarray([[float(len(t)), float(i), 0.25, 0.5] for i, t in enumerate(texts)], dtype=np.float32)


def test_legacy_migration_regenerates_vectors_when_faiss_cannot_reconstruct(tmp_path, monkeypatch):
    backend_cls = _backend_cls(monkeypatch)
    db = _FakeDB()
    ledger_id = "legacy-source"
    db.add(ledger_id, ["doc-a", "doc-b"], [201, 202])
    backend = backend_cls(tmp_path, "shard_legacy", 10, 4, "fingerprint-v1")
    backend.migrate_legacy_index(db, ledger_id, 2, legacy_vector_store=None, legacy_embedder=_FakeEmbedder())
    assert backend.count() == 2
    frames = backend.journal.list_frames()
    assert len(frames) == 1
    metadata, vectors = backend.journal.read_frame(frames[0])
    assert metadata["source_ids"] == ["doc-a", "doc-b"]
    assert vectors.shape == (2, 4)


# ------------------------------------------------------------------ naming helpers

def test_shard_dataset_id_is_deterministic_and_identity_sensitive(tmp_path):
    from retrieval.dataset_shards.backend import shard_dataset_id
    a = shard_dataset_id("My Data!", tmp_path / "c.tsv", "fp1", 500_000)
    assert a == shard_dataset_id("My Data!", tmp_path / "c.tsv", "fp1", 500_000)
    assert a != shard_dataset_id("My Data!", tmp_path / "c.tsv", "fp2", 500_000)      # source changed
    assert a != shard_dataset_id("My Data!", tmp_path / "c.tsv", "fp1", 250_000)      # layout changed
    assert a != shard_dataset_id("My Data!", tmp_path / "other.tsv", "fp1", 500_000)  # different file
    assert a.startswith("My_Data_") and "!" not in a


# ------------------------------------------------------------------ codebook sampling (no FAISS needed)

class _SeqEmbedder:
    """Embeds each text to a vector carrying its numeric suffix, so the sample is checkable."""

    def __init__(self):
        self.seen = []

    def embed_many_array(self, texts, batch_size=None):
        self.seen.extend(texts)
        return np.asarray([[float(t.rsplit("-", 1)[1]), 0.0, 0.0, 0.0] for t in texts], dtype=np.float32)


def _source(label, start, count):
    from retrieval.dataset_shards.backend import CodebookSource
    return CodebookSource(count, lambda: iter(f"{label}-{start + i}" for i in range(count)), label=label)


class _RecordingManager:
    def __init__(self):
        self.training = None

    def has_full_corpus_codebook(self, n):
        return False

    def _preflight_memory(self, reserve, what):
        pass

    def prepare_shared_codebook(self, memory_reserve_mib=None, training_vectors=None, training_scope=None,
                                whole_corpus=False):
        self.training = (np.array(training_vectors), training_scope)
        return {"migrated_or_validated_shards": 0}


def _backend_with_manager(tmp_path, monkeypatch, expected_total=None):
    backend_cls = _backend_cls(monkeypatch)
    backend = backend_cls(tmp_path, "cb", 10, 4, "fp", expected_total_count=expected_total, enable_consolidation=True)
    backend.manager = _RecordingManager()
    return backend


def test_codebook_sample_is_deterministic_spread_across_sources_and_scope_is_generic(tmp_path, monkeypatch):
    backend = _backend_with_manager(tmp_path, monkeypatch, expected_total=40)
    emb = _SeqEmbedder()
    backend.prepare_shared_codebook(emb, [_source("a", 0, 20), _source("b", 100, 20)], sample_size=8)
    vectors, scope = backend.manager.training
    assert scope == "all_sources" and vectors.shape == (8, 4)
    firsts = [int(v) for v in vectors[:, 0]]
    assert firsts[:4] == [2, 7, 12, 17] and firsts[4:] == [102, 107, 112, 117]    # evenly spaced, per source, in order
    again = _backend_with_manager(tmp_path / "again", monkeypatch, expected_total=40)
    again.prepare_shared_codebook(_SeqEmbedder(), [_source("a", 0, 20), _source("b", 100, 20)], sample_size=8)
    np.testing.assert_array_equal(vectors, again.manager.training[0])


def test_codebook_sample_never_exceeds_the_corpus(tmp_path, monkeypatch):
    backend = _backend_with_manager(tmp_path, monkeypatch, expected_total=5)
    backend.prepare_shared_codebook(_SeqEmbedder(), [_source("a", 0, 5)], sample_size=1_000_000)
    assert backend.manager.training[0].shape == (5, 4)


def test_codebook_refuses_a_source_that_yields_the_wrong_count(tmp_path, monkeypatch):
    backend = _backend_with_manager(tmp_path, monkeypatch)
    from retrieval.dataset_shards.backend import CodebookSource
    short = CodebookSource(10, lambda: iter(f"a-{i}" for i in range(7)), label="shard-a")
    with pytest.raises(RuntimeError, match="shard-a yielded 7 records"):
        backend.prepare_shared_codebook(_SeqEmbedder(), [short], sample_size=4)
    assert backend.manager.training is None                         # nothing was trained on bad data


def test_codebook_refuses_sources_that_disagree_with_the_expected_total(tmp_path, monkeypatch):
    backend = _backend_with_manager(tmp_path, monkeypatch, expected_total=100)
    with pytest.raises(RuntimeError, match="expected corpus size"):
        backend.prepare_shared_codebook(_SeqEmbedder(), [_source("a", 0, 20)], sample_size=4)


def test_codebook_requires_an_embedder_and_sources(tmp_path, monkeypatch):
    backend = _backend_with_manager(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="requires the embedder and every source"):
        backend.prepare_shared_codebook(None, None)


# ------------------------------------------------------------------ shard index persistence schedule (found by profiling)

class _CountingStore(_FakeVectorStore):
    """Fake store that behaves like VectorStore for scheduling: `pending` counts unsaved vectors; saves are counted."""
    saves = 0

    def __init__(self, dim, index_path=None, autosave=True, mmap=False):
        super().__init__(dim, index_path, autosave)
        self.pending = 0

    def store_many(self, ids, vectors, persist=True):
        super().store_many(ids, vectors, persist=persist)
        self.pending += len(ids)

    def save(self):
        type(self).saves += 1
        self.pending = 0
        return super().save()


def _scheduled_backend(tmp_path, monkeypatch, min_mib):
    monkeypatch.setitem(sys.modules, "retrieval.vector_store", types.SimpleNamespace(VectorStore=_CountingStore))
    from cache.config import settings
    monkeypatch.setattr(settings, "DATASET_SHARD_PERSIST_MIN_MIB", min_mib)
    from retrieval.dataset_shards.backend import DatasetShardBackend
    _CountingStore.saves = 0
    return DatasetShardBackend(tmp_path, "sched", 10 ** 9, 4, "fp")


def _drive(backend, batches, size):
    """Append `batches` batches of `size` vectors the way the pipeline does, calling the schedule after each."""
    shard_id = backend.catalog.get_active_shard()["shard_id"] if backend.catalog.get_active_shard() else backend.catalog.allocate_shard()["shard_id"]
    store = backend.manager.open_shard(shard_id)
    saves_at = []
    total = 0
    for b in range(batches):
        ids = np.arange(total + 1, total + size + 1, dtype=np.int64)
        store.store_many(ids, np.ones((size, 4), dtype=np.float32), persist=False)
        total += size
        backend.catalog.update_shard(shard_id, record_count=total)
        assert backend.catalog.get_shard(shard_id)["record_count"] == total          # the schedule reads this: it must be real
        before = _CountingStore.saves
        if backend._persist_on_schedule(shard_id):
            saves_at.append(total)
        assert (_CountingStore.saves - before) == (1 if saves_at and saves_at[-1] == total else 0)
    return saves_at, total


def test_persist_schedule_is_a_doubling_one_with_linear_total_writes(tmp_path, monkeypatch):
    backend = _scheduled_backend(tmp_path, monkeypatch, min_mib=0)               # 0 means every batch (old behaviour)
    every, total = _drive(backend, 20, 100)
    assert every == [100 * i for i in range(1, 21)]
    backend2 = _scheduled_backend(tmp_path / "b", monkeypatch, min_mib=1)
    # 1 MiB with dim 4 (16 bytes/vector) = 65,536 vectors; batches of 10,000
    saves, total = _drive(backend2, 60, 10_000)
    assert saves, "a long run must persist at least once"
    assert all(b > a * 1.4 for a, b in zip(saves, saves[1:])), saves            # roughly doubling, not every batch
    written_vectors = sum(saves)
    assert written_vectors <= 3.5 * total, (written_vectors, total)             # linear: O(n), not the O(n^2) of per-batch saves
    assert len(saves) < 12


def test_a_stale_index_is_rebuilt_from_the_journal_on_resume(runtime, tmp_path, monkeypatch):
    """The index file may lag by design; recovery must produce the same dataset as an uninterrupted run."""
    from test_massingest_pipeline import Rig
    rig = Rig(runtime, tmp_path, monkeypatch, n=25)
    first = rig.run(cfg={"limit_docs": 15})                                       # stops mid-shard: one shard stays open
    assert not first.natural_eof and first.stored == 15
    open_shards = [m["shard_id"] for m in rig.backend.catalog.list_shards() if rig.backend._load_retirement(m["shard_id"]) is None
                   and m.get("status") != "sealed"]
    assert open_shards, "the interrupted run must have left an open shard"
    for shard_id in open_shards:                                                  # only the ACTIVE shard's index may lag; retired ones are persisted
        _FakeVectorStore._persisted.pop(str(rig.backend.manager._index_path(shard_id)), None)
        _FakeVectorStore._persisted.pop(rig.backend.manager._index_path(shard_id), None)
    resumed = rig.run(backend=rig.new_backend())
    assert resumed.natural_eof and len(rig.db.ledger()) == 25
