import importlib
import sys
import types

import numpy as np


class _FakeInnerIndex:
    def __init__(self, dim, trained):
        self.d = dim
        self.is_trained = trained
        self.ids = []
        self.vectors = []

    @property
    def ntotal(self):
        return len(self.ids)

    def train(self, vectors):
        self.is_trained = True

    def add_with_ids(self, vectors, ids):
        self.vectors.extend(np.asarray(vectors, dtype=np.float32).copy())
        self.ids.extend(int(value) for value in ids)

    def remove_ids(self, ids):
        remove = {int(value) for value in ids}
        keep = [i for i, value in enumerate(self.ids) if value not in remove]
        self.ids = [self.ids[i] for i in keep]
        self.vectors = [self.vectors[i] for i in keep]

    def reconstruct(self, memory_id):
        index = self.ids.index(int(memory_id))
        return np.asarray(self.vectors[index], dtype=np.float32)

    def search(self, vectors, k):
        return np.zeros((1, k), dtype=np.float32), np.full((1, k), -1, dtype=np.int64)


class _FakeIDMap:
    def __init__(self, inner):
        self.inner = inner
        self.d = inner.d
        self.id_map = np.asarray([], dtype=np.int64)

    @property
    def ntotal(self):
        return self.inner.ntotal

    @property
    def is_trained(self):
        return self.inner.is_trained

    def add_with_ids(self, vectors, ids):
        self.inner.add_with_ids(vectors, ids)
        self.id_map = np.asarray(self.inner.ids, dtype=np.int64)

    def remove_ids(self, ids):
        self.inner.remove_ids(ids)
        self.id_map = np.asarray(self.inner.ids, dtype=np.int64)

    def search(self, vectors, k):
        return self.inner.search(vectors, k)

    def reconstruct(self, memory_id):
        return self.inner.reconstruct(memory_id)


class _FakeFaiss(types.ModuleType):
    def __init__(self):
        super().__init__("faiss")
        self.IndexFlatL2 = lambda dim: _FakeInnerIndex(dim, True)
        self.IndexIVFPQ = lambda quantizer, dim, nlist, m, nbits: _FakeInnerIndex(dim, False)
        self.IndexIDMap2 = _FakeIDMap
        self.vector_to_array = lambda values: np.asarray(values)

    def read_index(self, path):
        raise RuntimeError("index does not exist")

    def write_index(self, index, path):
        raise AssertionError("underfilled buffer should not write a FAISS index")


def test_ivfpq_training_buffer_is_durable_before_training(tmp_path, monkeypatch):
    import cache.config as config_module

    monkeypatch.setattr(config_module.settings, "FAISS_INDEX_TYPE", "ivfpq")
    monkeypatch.setattr(config_module.settings, "FAISS_NLIST", 1)
    monkeypatch.setattr(config_module.settings, "FAISS_M", 1)
    monkeypatch.setattr(config_module.settings, "FAISS_NBITS", 8)
    monkeypatch.setattr(config_module.settings, "FAISS_TRAIN_SAMPLE_SIZE", 10)
    monkeypatch.setattr(config_module.settings, "FAISS_SAVE_EVERY", 10000)
    monkeypatch.setattr(config_module.settings, "BULK_INGEST", False)
    monkeypatch.setattr(config_module.settings, "DEBUG", False)

    original_vector_store = sys.modules.pop("retrieval.vector_store", None)
    monkeypatch.setitem(sys.modules, "faiss", _FakeFaiss())
    try:
        module = importlib.import_module("retrieval.vector_store")
        path = tmp_path / "vectors.faiss"
        store = module.VectorStore(4, index_path=str(path))
        ids = np.asarray([11, 12, 13], dtype=np.int64)
        vectors = np.arange(12, dtype=np.float32).reshape(3, 4)

        store.store_many(ids, vectors, persist=False)
        assert store.stats()["train_buffer_size"] == 3
        assert store.save() is True
        assert (tmp_path / "vectors.faiss.training.npz").is_file()

        # A fresh process has an empty, untrained index but restores all rows.
        recovered = module.VectorStore(4, index_path=str(path))
        assert recovered.stats()["train_buffer_size"] == 3
        assert recovered.pending == 3
        assert recovered.count() == 3
        assert recovered.ids() == [11, 12, 13]
        np.testing.assert_array_equal(
            recovered._train_buffer_ids[:3], ids
        )
        np.testing.assert_array_equal(
            recovered._train_buffer_vectors[:3], vectors
        )
        np.testing.assert_array_equal(recovered.fetch(12), vectors[1])
        recovered.remove(12)
        assert recovered.ids() == [11, 13]
        assert recovered.count() == 2
        assert recovered.save() is True
    finally:
        sys.modules.pop("retrieval.vector_store", None)
        if original_vector_store is not None:
            sys.modules["retrieval.vector_store"] = original_vector_store
