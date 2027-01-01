"""VectorStore multi-vector (chunk) behaviour, against an in-test fake faiss."""

import os
import sys
import tempfile
import types

import numpy as np
import pytest

try:  # real faiss when installed; the tests swap in a fake either way
    import faiss  # noqa: F401
    _HAS_REAL_FAISS = True
except ImportError:
    _HAS_REAL_FAISS = False
    sys.modules["faiss"] = types.ModuleType("faiss")

import retrieval.vector_store as vs_module
from cache.config import settings

# Do not leave the import placeholder in sys.modules: other tests use
# find_spec/importorskip to distinguish a real FAISS installation.
if not _HAS_REAL_FAISS:
    sys.modules.pop("faiss", None)
from _helpers import override, require
from retrieval.chunk_ids import CHUNK_ID_STRIDE, chunk_vector_id, parent_memory_id


class _IDMap:
    def __init__(self):
        self.ids = np.zeros(0, dtype=np.int64)


class FakeIndex:
    """Brute-force L2 index with the slice of the IndexIDMap2 API we use."""

    def __init__(self, dim):
        self.d = dim
        self.vecs = np.zeros((0, dim), dtype=np.float32)
        self.id_map = np.zeros(0, dtype=np.int64)

    @property
    def ntotal(self):
        return len(self.id_map)

    def add_with_ids(self, arr, ids):
        self.vecs = np.vstack([self.vecs, arr])
        self.id_map = np.concatenate([self.id_map, ids])

    def remove_ids(self, ids):
        keep = ~np.isin(self.id_map, ids)
        removed = int((~keep).sum())
        self.vecs, self.id_map = self.vecs[keep], self.id_map[keep]
        return removed

    def reconstruct(self, mem_id):
        hits = np.where(self.id_map == mem_id)[0]
        if not len(hits):
            raise RuntimeError("id not found")
        return self.vecs[hits[0]]

    def search(self, arr, k):
        distances = ((self.vecs - arr[0]) ** 2).sum(axis=1)
        order = np.argsort(distances, kind="stable")[:k]
        ids = np.full((1, k), -1, dtype=np.int64)
        dist = np.full((1, k), np.inf, dtype=np.float32)
        ids[0, : len(order)] = self.id_map[order]
        dist[0, : len(order)] = distances[order]
        return dist, ids


class FakeIndexIDMap2(FakeIndex):
    def __init__(self, base):
        super().__init__(base.d)


def _fake_faiss():
    module = types.ModuleType("faiss")
    module.IndexFlatL2 = lambda dim: types.SimpleNamespace(d=dim)
    module.IndexIDMap2 = FakeIndexIDMap2
    module.vector_to_array = lambda index_or_map: np.asarray(index_or_map)
    module.write_index = lambda index, path: open(path, "wb").write(b"x")
    module.read_index = lambda path: None
    return module


@pytest.fixture(autouse=True)
def isolate_vector_store_test_state():
    original_faiss = vs_module.faiss
    original_index_type = settings.FAISS_INDEX_TYPE

    settings.FAISS_INDEX_TYPE = "flat"
    try:
        yield
    finally:
        settings.FAISS_INDEX_TYPE = original_index_type
        vs_module.faiss = original_faiss


def make_store(dim=3):
    vs_module.faiss = _fake_faiss()
    path = os.path.join(tempfile.mkdtemp(), "v.index")
    with override(
        VECTOR_INDEX_PATH=path,
        TOP_K=5,
        CHUNK_SEARCH_OVERSAMPLE=4,
        FAISS_INDEX_TYPE="flat",
    ):
        store = vs_module.VectorStore(dim)
    store._path = path
    # Tests must never write an index file into the working directory.
    store.save = lambda *args, **kwargs: True
    return store


def test_chunk_id_helpers_round_trip():
    for mem_id in (1, 99, 2 ** 31):
        for k in range(5):
            vid = chunk_vector_id(mem_id, k)
            require(vid >= CHUNK_ID_STRIDE, "chunk IDs live above the stride")
            require(parent_memory_id(vid) == mem_id, "and decode to the parent")
    require(parent_memory_id(7) == 7, "plain IDs decode to themselves")


def test_unchunked_store_behaves_exactly_as_before():
    store = make_store()
    store.store(1, [1.0, 0.0, 0.0])
    store.store(2, [0.0, 1.0, 0.0])
    store.store_many([3, 4], [[0.0, 0.0, 1.0], [1.0, 1.0, 0.0]])

    with override(TOP_K=5):
        ids, dists = store.search([1.0, 0.0, 0.0], 3)

    require(ids[0] == 1 and dists[0] == 0.0, "nearest first")
    require(store.count() == 4 and store.index.ntotal == 4, "count == ntotal when nothing is chunked")
    require(store._maybe_chunked is False, "no chunk mode was ever switched on")
    store.store_with_chunks(5, [1.0, 0.0, 0.0], [[1.0, 0.0, 0.0]])  # single chunk -> plain store
    require(store.index.ntotal == 5 and store._maybe_chunked is False, "single chunk degrades to a plain store")


def test_store_many_fresh_insert_skips_existence_checks_and_can_replace_explicitly():
    store = make_store()
    reconstruct_calls = []
    original_reconstruct = store.index.reconstruct

    def tracked_reconstruct(mem_id):
        reconstruct_calls.append(int(mem_id))
        return original_reconstruct(mem_id)

    store.index.reconstruct = tracked_reconstruct

    store.store_many([10, 11], [[1.0, 0, 0], [0, 1.0, 0]])
    require(reconstruct_calls == [], "fresh bulk inserts must not probe FAISS IDs")
    require(store.index.ntotal == 2, "fresh batch inserted")

    # Explicit replacement retains the old safety behavior.
    store.store_many([10], [[0, 0, 1.0]], replace_existing=True)
    require(reconstruct_calls == [10], "replacement checks only the requested existing ID")
    require(store.index.ntotal == 2, "replacement must not leave a duplicate vector")
    require(np.allclose(store.index.reconstruct(10), [0, 0, 1.0]), "replacement vector is stored")


def test_store_with_chunks_search_returns_parent_ids_best_chunk_wins():
    store = make_store()
    store.store(1, [0.0, 0.0, 1.0])
    # memory 2: representative far from the query, but one chunk is an exact hit
    store.store_with_chunks(
        2, [0.5, 0.5, 0.5],
        [[0.0, 0.0, 1.0 + 5], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )

    with override(TOP_K=5, CHUNK_SEARCH_OVERSAMPLE=4):
        ids, dists = store.search([1.0, 0.0, 0.0], 2)

    require(ids[0] == 2 and dists[0] == 0.0, "memory 2 wins through its best chunk (max-sim)")
    require(all(i < CHUNK_ID_STRIDE for i in ids), "only parent IDs are ever returned")
    require(len(ids) == len(set(ids)), "one entry per memory (chunks de-duplicated)")
    require(set(ids) == {1, 2}, "both memories are returned")


def test_search_oversamples_so_chunk_duplicates_do_not_crowd_out_other_memories():
    store = make_store()
    # memory 1 has 6 chunks all near the query; memories 2..4 are further away singles
    store.store_with_chunks(1, [1.0, 0.0, 0.0], [[1.0, 0.0, 0.0]] * 3 + [[0.9, 0.0, 0.0]] * 3)
    store.store(2, [0.6, 0.0, 0.0])
    store.store(3, [0.4, 0.0, 0.0])
    store.store(4, [0.2, 0.0, 0.0])

    with override(TOP_K=5, CHUNK_SEARCH_OVERSAMPLE=4):
        ids, _ = store.search([1.0, 0.0, 0.0], 3)

    require(ids == [1, 2, 3], f"3 distinct memories despite 6 near-identical chunks, got {ids}")


def test_remove_drops_chunk_vectors_too():
    store = make_store()
    store.store_with_chunks(2, [0.5, 0.5, 0.5], [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    store.store(3, [9.0, 9.0, 9.0])
    require(store.index.ntotal == 5, "representative + 3 chunks + 1 plain")

    store.remove(2)
    require(store.index.ntotal == 1, "all four vectors of memory 2 are gone")
    require(store.contains(3) and not store.contains(2), "other memories untouched")


def test_restore_replaces_stale_chunks():
    store = make_store()
    store.store_with_chunks(2, [0.5] * 3, [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    store.store_with_chunks(2, [0.1] * 3, [[0.2, 0, 0], [0, 0.2, 0]])
    require(store.index.ntotal == 3, "old chunks removed: rep + 2 chunks")

    store.store(2, [0.7] * 3)  # plain re-store after having chunks
    require(store.index.ntotal == 1, "a plain store also clears stale chunk vectors")


def test_count_reports_memories_not_vectors():
    store = make_store()
    store.store(1, [1.0, 0, 0])
    store.store_with_chunks(2, [0.5] * 3, [[1.0, 0, 0], [0, 1.0, 0]])
    require(store.index.ntotal == 4, "raw vectors")
    require(store.count() == 2, "two memories")


def test_store_chunk_vectors_for_batch_ingestion():
    store = make_store()
    store.store_many([5, 6], [[1.0, 0, 0], [0, 1.0, 0]])
    store.store_chunk_vectors(6, [[0, 1.0, 0], [0, 0.9, 0]])
    require(store.index.ntotal == 4 and store.count() == 2, "chunks added without touching the representative")
    store.store_chunk_vectors(6, [[0, 1.0, 0], [0, 0.9, 0]])
    require(store.index.ntotal == 4, "re-adding does not duplicate")


def test_replace_all_with_chunk_vectors():
    store = make_store()
    n = store.replace_all(
        [1, 2], [[1.0, 0, 0], [0, 1.0, 0]],
        persist=False,
        chunk_vectors={2: [[0, 1.0, 0], [0, 0.5, 0], [0, 0.1, 0]]},
    )
    require(n == 2 and store.index.ntotal == 5 and store.count() == 2, "swapped in representatives + chunks")
    require(store._maybe_chunked is True, "chunk mode on")

    store.replace_all([1], [[1.0, 0, 0]], persist=False)
    require(store._maybe_chunked is False and store.index.ntotal == 1, "a plain replace turns chunk mode off")


def test_rebuild_from_db_restores_chunks_from_the_cache():
    store = make_store()

    class Cache:
        def __init__(self, data):
            self.data = data
        def keys(self):
            return list(self.data)
        def get(self, key):
            return self.data.get(key)

    class DB:
        def fetch_all(self):
            return [{"id": 1}, {"id": 2}]

    data = {
        1: [1.0, 0, 0],
        2: [0, 1.0, 0],
        chunk_vector_id(2, 0): [0, 1.0, 0],
        chunk_vector_id(2, 1): [0, 0.5, 0],
    }
    store.rebuild_from_db(DB(), Cache(data))
    require(store.index.ntotal == 4 and store.count() == 2, "representatives + 2 restored chunks")
    require(store._maybe_chunked is True, "chunk mode detected")


def test_verify_ignores_chunk_ids():
    store = make_store()
    store.store(1, [1.0, 0, 0])
    store.store_with_chunks(2, [0.5] * 3, [[1.0, 0, 0], [0, 1.0, 0]])

    class DB:
        def fetch_all(self):
            return [{"id": 1}, {"id": 2}]

    require(store.verify(DB()) is True, "chunk vectors must not look like orphans")

    class DBWithExtra:
        def fetch_all(self):
            return [{"id": 1}, {"id": 2}, {"id": 3}]

    require(store.verify(DBWithExtra()) is False, "a genuinely missing memory is still reported")
