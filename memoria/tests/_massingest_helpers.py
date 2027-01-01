"""Shared fakes for the mass-ingestion tests.

The shard backend used here is the REAL ``DatasetShardBackend`` (journal, catalog,
lifecycle, retirement); only FAISS and the embedding model are faked.
"""
import hashlib
import sqlite3
import sys
import threading
import types
from pathlib import Path

import numpy as np

DIM = 4


class FakeVectorStore:
    _persisted = {}

    def __init__(self, dim, index_path=None, autosave=True, mmap=False):
        self.dim = dim
        self.index_path = index_path
        self.rows = {k: v.copy() for k, v in self._persisted.get(index_path, {}).items()}
        self.last_save_error = None

    def stats(self):
        return {"total": len(self.rows), "train_buffer_size": 0}

    def ids(self):
        return list(self.rows)

    def store_many(self, ids, vectors, persist=False, **kwargs):
        for memory_id, vector in zip(ids, vectors):
            self.rows[int(memory_id)] = np.asarray(vector, dtype=np.float32).copy()

    def reset_and_delete(self):
        self.rows.clear()
        self._persisted.pop(self.index_path, None)
        if self.index_path is not None:
            Path(self.index_path).unlink(missing_ok=True)

    def save(self):
        self._persisted[self.index_path] = {k: v.copy() for k, v in self.rows.items()}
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


def load_runtime(monkeypatch):
    """Real shard backend / checkpoint / fingerprint code with FAISS and the model faked."""
    shared = sys.modules.get("shared")
    if shared is None:
        shared = types.ModuleType("shared")
        shared.__path__ = []
        sys.modules["shared"] = shared
    interface = types.ModuleType("shared.memory_interface")
    interface.MemoryInterface = object
    monkeypatch.setitem(sys.modules, "shared.memory_interface", interface)
    vector_store = types.ModuleType("retrieval.vector_store")
    vector_store.VectorStore = FakeVectorStore
    monkeypatch.setitem(sys.modules, "retrieval.vector_store", vector_store)

    from db import crud
    from massingest import fingerprint
    from massingest.checkpoint import CheckpointStore
    from retrieval.dataset_shards.backend import DatasetShardBackend

    return types.SimpleNamespace(
        crud=crud,
        DatasetShardBackend=DatasetShardBackend,
        source_fingerprint=fingerprint.source_fingerprint,
        checkpoint_dataset_id=fingerprint.checkpoint_dataset_id,
        get_checkpoint=lambda db, ledger_id: CheckpointStore(db).get(ledger_id),
    )


def text_vector(text):
    """Deterministic, order/batch independent embedding of a text."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return np.frombuffer(digest[: DIM * 4], dtype=np.uint32).astype(np.float32) / 4294967295.0


class RecordingEmbedder:
    """Embeds deterministically per text and remembers every call."""

    model = "fake-embedder"

    def __init__(self):
        self.calls = []

    def embed_many_array(self, texts, batch_size=None):
        self.calls.append(list(texts))
        return np.stack([text_vector(t) for t in texts]).astype(np.float32)

    @property
    def embedded_texts(self):
        return [t for call in self.calls for t in call]


class FakeDB:
    def __init__(self):
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("CREATE TABLE ingestion_documents (dataset_id TEXT, source_id TEXT, memory_id INTEGER)")
        self.conn.execute("CREATE TABLE memories (id INTEGER PRIMARY KEY, text TEXT, normalized_text TEXT)")
        self.conn.execute(
            "CREATE TABLE ingestion_checkpoints (dataset_id TEXT PRIMARY KEY, source_path TEXT, "
            "source_fingerprint TEXT, committed_records INTEGER, last_source_id TEXT, updated_at TEXT)"
        )
        self.conn.commit()

    def memories(self):
        with self.lock:
            return [dict(r) for r in self.conn.execute("SELECT * FROM memories ORDER BY id")]

    def ledger(self):
        with self.lock:
            return [dict(r) for r in self.conn.execute("SELECT * FROM ingestion_documents ORDER BY memory_id")]

    def count(self):
        with self.lock:
            return self.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]


class FakeCrud:
    """Stands in for ``db.crud.insert_many_with_checkpoint`` (same contract)."""

    def __init__(self, fail_first=False):
        self.next_id = 1
        self.fail_first = fail_first
        self.failed = False
        self.calls = 0

    def __call__(self, conn, lock, records, dataset_id, source_ids, source_path, fingerprint,
                 absolute_count, last_source_id=None, **_):
        self.calls += 1
        if self.fail_first and not self.failed:
            self.failed = True
            raise RuntimeError("simulated SQLite commit failure")
        ids = []
        with lock:
            conn.execute("BEGIN IMMEDIATE")
            for source_id, record in zip(source_ids, records):
                memory_id = self.next_id
                self.next_id += 1
                ids.append(memory_id)
                conn.execute("INSERT INTO memories VALUES (?, ?, ?)", (memory_id, record.text, record.normalized_text))
                conn.execute("INSERT INTO ingestion_documents VALUES (?, ?, ?)", (dataset_id, source_id, memory_id))
            conn.execute(
                "INSERT INTO ingestion_checkpoints VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP) "
                "ON CONFLICT(dataset_id) DO UPDATE SET source_path=excluded.source_path, "
                "source_fingerprint=excluded.source_fingerprint, committed_records=excluded.committed_records, "
                "last_source_id=excluded.last_source_id, updated_at=CURRENT_TIMESTAMP",
                (dataset_id, source_path, fingerprint, absolute_count, last_source_id),
            )
            conn.commit()
        return ids


def write_tsv(path, n, start=0, words=lambda i: 1 + (i * 7) % 23):
    """TSV corpus with deliberately varied lengths (so length-sorting reorders)."""
    lines = []
    for i in range(start, start + n):
        text = " ".join(f"w{i}x{j}" for j in range(words(i)))
        lines.append(f"doc-{i:04d}\t{text}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [(f"doc-{i:04d}", " ".join(f"w{i}x{j}" for j in range(words(i)))) for i in range(start, start + n)]
