"""
Embedding cache — NumPy-native in-memory cache for embeddings with pickle persistence.

Vectors are stored as float32 NumPy arrays. add_many() accepts a 2-D NumPy
matrix directly, avoiding conversion to Python lists during bulk ingestion.

LRU eviction prevents memory bloat at scale.
"""

from collections import OrderedDict
from threading import RLock
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any
import pickle
from cache.pickle_integrity import verify_pickle, write_checksum
import tempfile
import os
import time
import sys

import numpy as np

from core.logger import debug
from cache.config import settings
from retrieval.chunk_ids import chunk_vector_id, parent_memory_id


# Version 4: NumPy-native float32 storage and packed persistence.
CACHE_VERSION = 5


class EmbeddingCache:

    def __init__(self, cache_path=None):
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._lock = RLock()
        self.cache_path = Path(cache_path or settings.CACHE_PATH)
        self._dirty = False
        self.last_save_error = None
        self._last_save = time.time()
        self._save_threshold = 5.0
        self._max_size = getattr(settings, "EMBEDDING_CACHE_MAX_SIZE", 100000)
        self._version = CACHE_VERSION
        self._hit_count = 0
        self._miss_count = 0
        self._bulk = False
        self._load()

    # ------------------------
    # Vector normalization
    # ------------------------

    @staticmethod
    def _as_vector(vector: Any) -> Optional[np.ndarray]:
        """Return a one-dimensional float32 vector, or None."""
        if vector is None:
            return None

        array = np.asarray(vector, dtype=np.float32)

        if array.ndim != 1:
            raise ValueError(
                f"Embedding vector must be 1-D; received shape {array.shape}"
            )

        return array

    @staticmethod
    def _as_matrix(vectors: Any) -> Tuple[np.ndarray, np.ndarray]:
        """
        Normalize a batch to a 2-D float32 matrix and validity mask.

        Already-contiguous float32 NumPy input is preserved without copying.
        Cache entries can therefore reference individual rows directly.
        """
        if isinstance(vectors, np.ndarray):
            matrix = np.asarray(vectors, dtype=np.float32)

            if matrix.ndim != 2:
                raise ValueError(
                    f"Embedding batch must be 2-D; received shape {matrix.shape}"
                )

            if not matrix.flags.c_contiguous:
                matrix = np.ascontiguousarray(matrix, dtype=np.float32)

            valid = np.ones(matrix.shape[0], dtype=bool)

            return matrix, valid

        # Compatibility path for existing list-based callers.
        rows = list(vectors)

        valid = np.fromiter(
            (row is not None for row in rows),
            dtype=bool,
            count=len(rows),
        )

        if not rows:
            return np.empty((0, 0), dtype=np.float32), valid

        present = [
            np.asarray(row, dtype=np.float32)
            for row in rows
            if row is not None
        ]

        if not present:
            return np.empty((len(rows), 0), dtype=np.float32), valid

        dimensions = {row.shape for row in present}

        if len(dimensions) != 1 or len(next(iter(dimensions))) != 1:
            raise ValueError(
                "Embedding rows must be 1-D and have matching dimensions"
            )

        matrix = np.zeros(
            (len(rows), present[0].shape[0]),
            dtype=np.float32,
        )

        matrix[valid] = np.stack(present, axis=0)

        return matrix, valid

    # ------------------------
    # Add / Update
    # ------------------------

    def add(self, mem_id: int, vector):
        array = self._as_vector(vector)

        if array is None:
            return

        with self._lock:
            if mem_id in self._cache:
                self._cache.move_to_end(mem_id)

            self._cache[mem_id] = array

            self._dirty = True
            self._trim_if_needed()
            self._maybe_save()

    def add_many(self, ids: List[int], vectors):
        """
        Add a batch of vectors.

        Preferred input:
            NumPy float32 matrix shaped (len(ids), dimensions).

        Matrix rows are stored as NumPy views rather than converted to lists.
        """
        ids = list(ids)
        matrix, valid = self._as_matrix(vectors)

        if len(ids) != matrix.shape[0]:
            raise ValueError(
                f"Embedding batch row count ({matrix.shape[0]}) "
                f"does not match ID count ({len(ids)})"
            )

        with self._lock:
            for index, mem_id in enumerate(ids):
                if not valid[index]:
                    continue

                if mem_id in self._cache:
                    self._cache.move_to_end(mem_id)

                self._cache[mem_id] = matrix[index]

            if ids:
                self._dirty = True
                self._trim_if_needed()
                self._maybe_save()

    # ------------------------
    # Retrieve
    # ------------------------

    def get(self, mem_id: int) -> Optional[np.ndarray]:
        with self._lock:
            if mem_id in self._cache:
                self._cache.move_to_end(mem_id)
                self._hit_count += 1
                return self._cache[mem_id]

            self._miss_count += 1
            return None

    def get_many(self, ids: List[int]) -> Dict[int, Optional[np.ndarray]]:
        with self._lock:
            result = {}

            for mem_id in ids:
                if mem_id in self._cache:
                    self._cache.move_to_end(mem_id)
                    self._hit_count += 1
                    result[mem_id] = self._cache[mem_id]
                else:
                    self._miss_count += 1
                    result[mem_id] = None

            return result

    # ------------------------
    # Exists
    # ------------------------

    def contains(self, mem_id: int) -> bool:
        with self._lock:
            return mem_id in self._cache

    # ------------------------
    # Delete
    # ------------------------

    def remove(self, mem_id: int):
        with self._lock:
            if mem_id in self._cache:
                del self._cache[mem_id]
                self._dirty = True
                self._maybe_save()

    def remove_chunks(self, mem_id: int) -> int:
        """Drop cached chunk vectors of a memory (composite IDs)."""
        removed = 0

        with self._lock:
            k = 0

            while True:
                chunk_id = chunk_vector_id(mem_id, k)

                if chunk_id not in self._cache:
                    break

                del self._cache[chunk_id]
                removed += 1
                k += 1

            if removed:
                self._dirty = True

        return removed

    def remove_many(self, ids: List[int]):
        with self._lock:
            changed = False

            for mem_id in ids:
                if mem_id in self._cache:
                    del self._cache[mem_id]
                    changed = True

            if changed:
                self._dirty = True
                self._maybe_save()

    # ------------------------
    # Diagnostics
    # ------------------------

    def count(self) -> int:
        with self._lock:
            return len(self._cache)

    def hit_rate(self) -> float:
        with self._lock:
            total = self._hit_count + self._miss_count

            if total == 0:
                return 0.0

            return self._hit_count / total

    def size_bytes(self) -> int:
        """Approximate memory usage, counting shared NumPy buffers once."""
        with self._lock:
            total = sys.getsizeof(self._cache)
            seen_bases = set()

            for key, value in self._cache.items():
                total += sys.getsizeof(key)

                base = value

                while isinstance(getattr(base, "base", None), np.ndarray):
                    base = base.base

                identity = id(base)

                if identity not in seen_bases:
                    seen_bases.add(identity)
                    total += sys.getsizeof(base)
                    total += int(base.nbytes)

            return total

    # ------------------------
    # Clear
    # ------------------------

    def clear(self):
        with self._lock:
            self._cache.clear()
            self._dirty = True
            self._maybe_save()

    # ------------------------
    # Iterate
    # ------------------------

    def items(self) -> List[Tuple[int, np.ndarray]]:
        with self._lock:
            return list(self._cache.items())

    def keys(self) -> List[int]:
        with self._lock:
            return list(self._cache.keys())

    def values(self) -> List[np.ndarray]:
        with self._lock:
            return list(self._cache.values())

    # ------------------------
    # Size Management (LRU)
    # ------------------------

    def _trim_if_needed(self):
        if len(self._cache) <= self._max_size:
            return

        to_remove = len(self._cache) - self._max_size

        for _ in range(to_remove):
            self._cache.popitem(last=False)

        debug(
            f"[EMBEDDING CACHE] Trimmed to {len(self._cache)} entries (LRU)",
            category="cache",
        )

    # ------------------------
    # Persistence
    # ------------------------

    def set_bulk_mode(self, enabled: bool):
        """Suppress periodic pickle writes during bulk ingestion."""
        with self._lock:
            self._bulk = bool(enabled)

    def _maybe_save(self):
        if self._bulk:
            return

        now = time.time()

        if now - self._last_save >= self._save_threshold and self._dirty:
            self.save()

    def save(self) -> bool:
        """Atomically persist IDs and one packed float32 matrix using pickle."""
        with self._lock:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary_path = tempfile.mkstemp(
                prefix=f".{self.cache_path.name}.",
                suffix=".tmp",
                dir=str(self.cache_path.parent),
            )

            try:
                ids = list(self._cache.keys())

                if ids:
                    vectors = np.stack(
                        [self._cache[mem_id] for mem_id in ids]
                    ).astype(np.float32, copy=False)
                else:
                    vectors = np.empty((0, 0), dtype=np.float32)

                data = {
                    "version": self._version,
                    "timestamp": time.time(),
                    "count": len(ids),
                    "ids": ids,
                    "vectors": vectors,
                    "model_signature": self._model_signature(),
                }

                with os.fdopen(fd, "wb") as handle:
                    pickle.dump(
                        data,
                        handle,
                        protocol=pickle.HIGHEST_PROTOCOL,
                    )
                    handle.flush()
                    os.fsync(handle.fileno())

                os.replace(temporary_path, self.cache_path)
                write_checksum(self.cache_path)
                try:
                    directory_fd = os.open(
                        str(self.cache_path.parent), os.O_RDONLY
                    )
                    try:
                        os.fsync(directory_fd)
                    finally:
                        os.close(directory_fd)
                except OSError:
                    pass

                self._dirty = False
                self._last_save = time.time()
                self.last_save_error = None

                debug(
                    f"[EMBEDDING CACHE] Saved {len(ids)} vectors "
                    f"to {self.cache_path}",
                    category="cache",
                )
                return True

            except Exception as exc:
                self.last_save_error = str(exc)
                debug(
                    f"[EMBEDDING CACHE] Save error: {exc}",
                    category="cache",
                )
                try:
                    os.close(fd)
                except OSError:
                    pass
                try:
                    os.unlink(temporary_path)
                except OSError:
                    pass
                return False

    @staticmethod
    def _model_signature():
        import hashlib, json
        model = str(getattr(settings, "EMBEDDING_MODEL", "")); backend = str(getattr(settings, "EMBEDDER_BACKEND", "torch"))
        onnx_path = str(getattr(settings, "EMBEDDER_ONNX_PATH", "")); onnx_model = str(getattr(settings, "EMBEDDER_ONNX_MODEL", ""))
        files = []
        for raw in (model, onnx_path):
            path = Path(raw).expanduser() if raw else None
            if path is None or not path.is_dir(): continue
            for name in ("model.safetensors", "pytorch_model.bin", "model.onnx", "config.json"):
                try:
                    item = path / name; stat = item.stat(); files.append((str(item.resolve()), stat.st_size, stat.st_mtime_ns))
                except OSError: pass
        payload = {"model": model, "backend": backend, "onnx_path": onnx_path, "onnx_model": onnx_model,
                   "dimension": int(getattr(settings, "VECTOR_DIM", 0)), "files": files}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def _load(self):
        """Load v4 packed format or migrate older dictionary formats."""
        if not self.cache_path.exists():
            debug(
                "[EMBEDDING CACHE] No cache file found, starting empty",
                category="cache",
            )
            return

        try:
            verify_pickle(self.cache_path)
            with open(self.cache_path, "rb") as handle:
                data = pickle.load(handle)

            # Current packed format.
            if (
                isinstance(data, dict)
                and "vectors" in data
                and "ids" in data
            ):
                version = data.get("version", 0)
                vectors = np.asarray(
                    data["vectors"],
                    dtype=np.float32,
                )
                ids = list(data["ids"])

                if vectors.ndim != 2 or vectors.shape[0] != len(ids):
                    raise ValueError(
                        "Invalid packed embedding cache dimensions"
                    )

                if version != self._version or data.get("model_signature") != self._model_signature():
                    debug(
                        f"[EMBEDDING CACHE] Packed cache version mismatch "
                        f"(file={version}, expected={self._version}), "
                        "rebuilding",
                        category="cache",
                    )
                    return

                self._cache = OrderedDict(
                    (mem_id, vectors[index])
                    for index, mem_id in enumerate(ids)
                )

                self._trim_if_needed()

                debug(
                    f"[EMBEDDING CACHE] Loaded {len(self._cache)} vectors "
                    f"(v{version}) from {self.cache_path}",
                    category="cache",
                )

                return

            debug("[EMBEDDING CACHE] Legacy cache has no model signature; starting empty", category="cache")
            return

        except Exception as exc:
            debug(
                f"[EMBEDDING CACHE] Load error: {exc}, starting empty",
                category="cache",
            )
            self._cache = OrderedDict()

    # ------------------------
    # Verification
    # ------------------------

    def verify(self, db):
        with self._lock:
            db_rows = db.fetch_all()
            db_ids = {row["id"] for row in db_rows}

            cache_ids = {
                parent_memory_id(key)
                for key in self._cache.keys()
            }

            missing = db_ids - cache_ids
            orphaned = cache_ids - db_ids

            debug(
                f"[EMBEDDING CACHE] DB={len(db_ids)} "
                f"Cache={len(cache_ids)} "
                f"Missing={len(missing)} "
                f"Orphaned={len(orphaned)}",
                category="cache",
            )

            return {
                "db_count": len(db_ids),
                "cache_count": len(cache_ids),
                "missing": missing,
                "orphaned": orphaned,
                "in_sync": not missing and not orphaned,
                "hit_rate": self.hit_rate(),
            }

    # ------------------------
    # Rebuild
    # ------------------------

    def rebuild(self, db, vector_store, force: bool = False):
        with self._lock:
            if (
                not force
                and self.cache_path.exists()
                and self.count() > 0
            ):
                debug(
                    "[EMBEDDING CACHE] Cache already exists, skipping "
                    "rebuild (use force=True to override)",
                    category="cache",
                )
                return

            self._cache.clear()
            rows = db.fetch_all()

            if not rows:
                debug(
                    "[EMBEDDING CACHE] No rows in database, cache remains empty",
                    category="cache",
                )
                return

            debug(
                f"[EMBEDDING CACHE] Rebuilding {len(rows)} vectors "
                "from database...",
                category="cache",
            )

            for row in rows:
                mem_id = row["id"]
                vector = vector_store.fetch(mem_id)

                if vector is not None:
                    self._cache[mem_id] = self._as_vector(vector)

                    # Restore chunk vectors of chunked memories.
                    k = 0

                    while True:
                        chunk_id = chunk_vector_id(mem_id, k)
                        chunk_vec = vector_store.fetch(chunk_id)

                        if chunk_vec is None:
                            break

                        self._cache[chunk_id] = self._as_vector(chunk_vec)
                        k += 1

            self._trim_if_needed()
            self._dirty = True
            self.save()

    # ------------------------
    # Stats
    # ------------------------

    def stats(self) -> dict:
        with self._lock:
            return {
                "count": len(self._cache),
                "max_size": self._max_size,
                "dirty": self._dirty,
                "cache_path": str(self.cache_path),
                "file_exists": self.cache_path.exists(),
                "file_size_bytes": (
                    self.cache_path.stat().st_size
                    if self.cache_path.exists()
                    else 0
                ),
                "size_bytes": self.size_bytes(),
                "hit_rate": self.hit_rate(),
                "hits": self._hit_count,
                "misses": self._miss_count,
                "version": self._version,
            }

    # ------------------------
    # Magic Methods
    # ------------------------

    def __len__(self) -> int:
        return self.count()

    def __contains__(self, mem_id: int) -> bool:
        return self.contains(mem_id)

    def __repr__(self) -> str:
        return (
            f"EmbeddingCache(count={self.count()}, "
            f"max_size={self._max_size}, "
            f"hit_rate={self.hit_rate():.2f})"
        )
