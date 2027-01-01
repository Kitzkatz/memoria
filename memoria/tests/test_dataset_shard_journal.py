import numpy as np
import pytest

from retrieval.dataset_shards import (
    DatasetShardCatalog,
    DatasetShardJournal,
    DatasetShardLifecycle,
)


def _setup(tmp_path, shard_size=4):
    catalog = DatasetShardCatalog(
        root=tmp_path,
        dataset_id="journal_test",
        shard_size=shard_size,
    )
    catalog.initialize()
    shard_id = catalog.allocate_shard()["shard_id"]
    return catalog, shard_id, DatasetShardJournal(catalog)


def test_journal_round_trip_and_idempotent_retry(tmp_path):
    catalog, shard_id, journal = _setup(tmp_path)
    source_ids = ["doc-1", "doc-2"]
    vectors = np.arange(8, dtype=np.float32).reshape(2, 4)

    frame, saved, reused = journal.append_batch(
        shard_id,
        0,
        source_ids,
        vectors,
        source_fingerprint="fingerprint-v1",
    )

    assert not reused
    np.testing.assert_array_equal(saved, vectors)

    metadata, loaded = journal.read_frame(frame)
    assert metadata["source_ids"] == source_ids
    np.testing.assert_array_equal(loaded, vectors)

    replayed_frame, replayed, reused = journal.append_batch(
        shard_id,
        0,
        source_ids,
        vectors,
        source_fingerprint="fingerprint-v1",
    )
    assert reused
    assert replayed_frame.file_offset == frame.file_offset
    np.testing.assert_array_equal(replayed, vectors)
    assert len(journal.scan(shard_id)) == 1


def test_journal_rejects_conflicting_retry(tmp_path):
    _, shard_id, journal = _setup(tmp_path)
    vectors = np.ones((2, 4), dtype=np.float32)
    journal.append_batch(
        shard_id, 0, ["a", "b"], vectors,
        source_fingerprint="fingerprint-v1",
    )

    with pytest.raises(RuntimeError, match="Conflicting"):
        journal.append_batch(
            shard_id, 0, ["a", "different"], vectors,
            source_fingerprint="fingerprint-v1",
        )


def test_journal_truncates_only_a_partial_tail(tmp_path):
    _, shard_id, journal = _setup(tmp_path)
    vectors = np.arange(8, dtype=np.float32).reshape(2, 4)
    frame, _, _ = journal.append_batch(
        shard_id, 0, ["a", "b"], vectors,
        source_fingerprint="fingerprint-v1",
    )
    path = journal.path_for(shard_id)
    valid_size = path.stat().st_size

    with path.open("ab") as handle:
        handle.write(b"MSJ1partial-frame")

    assert len(journal.scan(shard_id)) == 1
    assert path.stat().st_size == valid_size
    assert frame.end_offset == 2


def test_journal_detects_payload_corruption(tmp_path):
    _, shard_id, journal = _setup(tmp_path)
    vectors = np.arange(8, dtype=np.float32).reshape(2, 4)
    frame, _, _ = journal.append_batch(
        shard_id, 0, ["a", "b"], vectors,
        source_fingerprint="fingerprint-v1",
    )
    path = journal.path_for(shard_id)
    with path.open("r+b") as handle:
        handle.seek(frame.file_offset + 52 + frame.metadata_bytes)
        byte = handle.read(1)
        handle.seek(-1, 1)
        handle.write(bytes([byte[0] ^ 0x01]))

    with pytest.raises(RuntimeError, match="checksum"):
        journal.read_frame(frame)


def test_sealed_shard_commit_replay_remains_idempotent(tmp_path):
    catalog, shard_id, _ = _setup(tmp_path, shard_size=2)
    lifecycle = DatasetShardLifecycle(catalog)

    lifecycle.commit_shard(shard_id, "batch-0", 2)
    assert catalog.get_shard(shard_id)["status"] == "sealed"

    # A crash after sealing must not make replay of the same commit fail.
    replayed = lifecycle.commit_shard(shard_id, "batch-0", 2)
    assert replayed["record_count"] == 2

    with pytest.raises(RuntimeError, match="Conflicting"):
        lifecycle.commit_shard(shard_id, "batch-0", 1)


def test_index_manager_lru_is_a_hard_loaded_index_bound(tmp_path, monkeypatch):
    import sys
    import types

    from retrieval.dataset_shards import DatasetShardIndexManager

    class FakeVectorStore:
        active = 0
        peak = 0
        saves = 0

        def __init__(self, dim, index_path=None, autosave=True, mmap=False):
            self.index_path = index_path
            type(self).active += 1
            type(self).peak = max(type(self).peak, type(self).active)

        def __del__(self):
            type(self).active -= 1

        def search(self, vector, k=None):
            return [], []

        def save(self):
            type(self).saves += 1
            return True

    vector_store_module = types.ModuleType("retrieval.vector_store")
    vector_store_module.VectorStore = FakeVectorStore
    monkeypatch.setitem(sys.modules, "retrieval.vector_store", vector_store_module)

    catalog = DatasetShardCatalog(
        root=tmp_path,
        dataset_id="lru_test",
        shard_size=1,
    )
    catalog.initialize()
    shard_ids = [catalog.allocate_shard()["shard_id"] for _ in range(3)]
    manager = DatasetShardIndexManager(
        catalog,
        dim=4,
        max_loaded_shards=1,
    )

    assert manager.search(np.zeros(4, dtype=np.float32), k=1, shard_ids=shard_ids) == ([], [])
    assert len(manager._stores) == 1
    assert FakeVectorStore.peak == 1
    assert FakeVectorStore.saves == 0
