from core.logger import debug, error
import os
import time
import json
import hashlib
import tempfile
import warnings
from pathlib import Path
import faiss
import numpy as np
import threading
from typing import Optional, List, Tuple, Dict

from cache.config import settings
from retrieval.chunk_ids import (
    CHUNK_ID_STRIDE,
    chunk_vector_id,
    parent_memory_id,
)


class VectorStore:

    def __init__(self, dim, index_path=None, autosave=True, mmap=False):
        self._mmap = mmap
        self.read_only = False
        self.dim = dim
        # Dataset shards pass autosave=False: they persist explicitly (see DatasetShardBackend), because an
        # embedding journal -- not the index file -- is what makes an interrupted batch recoverable.
        self.autosave = bool(autosave)
        self.index_path = os.fspath(
            index_path if index_path is not None else settings.VECTOR_INDEX_PATH
        )
        self.training_path = f"{self.index_path}.training.npz"
        self.pending = 0
        self.needs_rebuild = False
        self.last_save_error = None
        self._maybe_chunked = False
        self._lock = threading.RLock()

        # IVF-PQ training buffer: numpy arrays, not Python lists.
        # Sized to _train_target(); _train_fill tracks how many rows are live.
        self._train_buffer_ids = None
        self._train_buffer_vectors = None
        self._train_fill = 0

        self._load()

    # --------------------------------------------------
    # Index configuration
    # --------------------------------------------------

    def _index_config(self) -> dict:
        return {
            "type": str(getattr(settings, "FAISS_INDEX_TYPE", "flat")).lower(),
            "nlist": int(getattr(settings, "FAISS_NLIST", 4096)),
            "m": int(getattr(settings, "FAISS_M", 96)),
            "nbits": int(getattr(settings, "FAISS_NBITS", 8)),
            "nprobe": int(getattr(settings, "FAISS_NPROBE", 32)),
            "train_sample_size": int(getattr(settings, "FAISS_TRAIN_SAMPLE_SIZE", 200000)),
            "save_every": int(getattr(settings, "FAISS_SAVE_EVERY", 100)),
            "bulk_ingest": str(getattr(settings, "BULK_INGEST", "0")).lower()
                           in ("1", "true", "yes"),
        }

    def _inner_index(self):
        if hasattr(self.index, "index"):
            return self.index.index
        return self.index

    def _is_trained(self) -> bool:
        try:
            return bool(getattr(self._inner_index(), "is_trained", True))
        except Exception:
            return True

    def _maybe_set_nprobe(self) -> None:
        inner = self._inner_index()
        if not hasattr(inner, "nprobe"):
            return
        try:
            inner.nprobe = self._index_config()["nprobe"]
        except Exception:
            pass

    # --------------------------------------------------
    # Training buffer (numpy)
    # --------------------------------------------------

    def _train_target(self) -> int:
        """
        Minimum rows to buffer before training the coarse quantizer.

        FAISS recommends ~39 training points per centroid. Training on only
        `nlist` points leaves most centroids with 1-2 members and degrades
        recall. Use the larger of:
          - 39 * nlist
          - FAISS_TRAIN_SAMPLE_SIZE
          - nlist
        """
        cfg = self._index_config()
        nlist = max(1, cfg["nlist"])
        return max(nlist * 39, cfg["train_sample_size"], nlist)

    def _ensure_train_buffer(self) -> None:
        if self._train_buffer_vectors is not None:
            return
        cap = self._train_target()
        self._train_buffer_ids = np.empty(cap, dtype=np.int64)
        self._train_buffer_vectors = np.empty((cap, self.dim), dtype=np.float32)
        self._train_fill = 0

    def _reset_train_buffer(self) -> None:
        self._train_buffer_ids = None
        self._train_buffer_vectors = None
        self._train_fill = 0

    def _buffer_append(self, ids, vectors) -> int:
        """Append to the training buffer. Returns rows accepted."""
        self._ensure_train_buffer()
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        vectors = np.asarray(vectors, dtype=np.float32).reshape(-1, self.dim)
        n = ids.shape[0]
        if n == 0:
            return 0
        cap = self._train_buffer_ids.shape[0]
        room = cap - self._train_fill
        take = min(n, room)
        self._train_buffer_ids[self._train_fill:self._train_fill + take] = ids[:take]
        self._train_buffer_vectors[self._train_fill:self._train_fill + take] = vectors[:take]
        self._train_fill += take
        return take

    # --------------------------------------------------
    # Internal
    # --------------------------------------------------

    def _new_index(self):
        cfg = self._index_config()
        index_type = cfg["type"]

        if index_type == "flat":
            return faiss.IndexIDMap2(faiss.IndexFlatL2(self.dim))

        if index_type == "ivfpq":
            if cfg["m"] <= 0 or self.dim % cfg["m"] != 0:
                raise ValueError(
                    f"FAISS_M ({cfg['m']}) must divide FAISS dimension "
                    f"({self.dim}) evenly"
                )
            quantizer = faiss.IndexFlatL2(self.dim)
            inner = faiss.IndexIVFPQ(
                quantizer, self.dim, cfg["nlist"], cfg["m"], cfg["nbits"],
            )
            return faiss.IndexIDMap2(inner)

        raise ValueError(f"Unknown FAISS_INDEX_TYPE: {index_type}")

    def _flush_and_train(self) -> None:
        if self._is_trained():
            if self._train_fill > 0:
                self.index.add_with_ids(
                    self._train_buffer_vectors[:self._train_fill],
                    self._train_buffer_ids[:self._train_fill],
                )
                self._reset_train_buffer()
            return

        if self._train_fill == 0:
            return

        cfg = self._index_config()
        nlist = cfg["nlist"]
        target = self._train_target()

        if self._train_fill < target:
            raise RuntimeError(
                f"Cannot train {cfg['type']} index: only {self._train_fill} "
                f"vectors buffered, need at least {target} "
                f"(39*nlist={nlist * 39}, train_sample_size={cfg['train_sample_size']})."
            )

        sample = self._train_buffer_vectors[:self._train_fill]

        debug(
            f"[FAISS] Training {cfg['type']} on {self._train_fill} vectors "
            f"(nlist={nlist}, m={cfg['m']}, nbits={cfg['nbits']})"
        )

        inner = self._inner_index()
        inner.train(sample)

        n = self._train_fill
        self.index.add_with_ids(
            self._train_buffer_vectors[:n],
            self._train_buffer_ids[:n],
        )
        self._reset_train_buffer()
        debug(f"[FAISS] Trained and flushed {n} vectors")

    def _add_with_ids(self, ids, vectors) -> int:
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        vectors = np.asarray(vectors, dtype=np.float32).reshape(-1, self.dim)

        if ids.shape[0] == 0:
            return 0

        if self._is_trained():
            self.index.add_with_ids(vectors, ids)
            return ids.shape[0]

        target = self._train_target()
        accepted = self._buffer_append(ids, vectors)

        if accepted < ids.shape[0]:
            self._flush_and_train()
            rest_ids = ids[accepted:]
            rest_vectors = vectors[accepted:]
            if rest_ids.shape[0] and self._is_trained():
                self.index.add_with_ids(rest_vectors, rest_ids)
            return accepted + (rest_ids.shape[0] if self._is_trained() else 0)

        if self._train_fill >= target:
            self._flush_and_train()

        # Buffered vectors are accepted work too. They must participate in
        # autosave accounting so FAISS_SAVE_EVERY can persist the training
        # buffer before the index is trainable.
        return accepted

    def _model_signature(self) -> str:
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
        payload = {"model": model, "backend": backend, "onnx_path": onnx_path, "onnx_model": onnx_model, "dimension": int(self.dim), "files": files}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def _metadata_path(filepath: str) -> str: return f"{filepath}.meta.json"

    def _write_index_metadata(self, filepath: str) -> None:
        if getattr(self, "_unverified", False):
            return          # never stamp the current model onto an index nobody checked
        path = self._metadata_path(filepath); directory = os.path.dirname(os.path.abspath(path)); os.makedirs(directory, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".faiss-meta-", dir=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump({"version": 1, "dimension": int(self.dim), "model_signature": self._model_signature()}, handle, sort_keys=True)
                handle.flush(); os.fsync(handle.fileno())
            os.replace(tmp, path); self._fsync_directory(directory)
        except Exception:
            try: os.unlink(tmp)
            except OSError: pass
            raise

    def _validate_index_metadata(self, filepath: str) -> None:
        if settings.SKIP_INDEX_INTEGRITY_CHECK:
            try:
                self._unverified = False
                self._check_index_metadata(filepath)
            except (ValueError, OSError, TypeError) as exc:
                self._unverified = True
                warnings.warn(f"SKIP_INDEX_INTEGRITY_CHECK: loading {filepath} unverified ({exc})",
                              RuntimeWarning, stacklevel=2)
            return
        self._check_index_metadata(filepath)

    def _check_index_metadata(self, filepath: str) -> None:
        path = self._metadata_path(filepath)
        if not os.path.isfile(path): raise ValueError("FAISS index has no embedding-model metadata; rebuild required")
        with open(path, "r", encoding="utf-8") as handle: metadata = json.load(handle)
        if metadata.get("version") != 1 or int(metadata.get("dimension", -1)) != int(self.dim) or metadata.get("model_signature") != self._model_signature():
            raise ValueError("FAISS embedding-model identity mismatch; rebuild required")

    def _load(self):
        try:
            self._validate_index_metadata(self.index_path)
            flag = getattr(faiss, "IO_FLAG_MMAP_IFC", None) if self._mmap else None
            loaded = faiss.read_index(self.index_path) if flag is None else faiss.read_index(self.index_path, flag)
            self.read_only = flag is not None

            if loaded.d != self.dim:
                raise ValueError(
                    f"FAISS index dimension {loaded.d} does not match expected {self.dim}"
                )

            self.index = loaded
            self._detect_chunks()
            self._maybe_set_nprobe()
            debug(f"[FAISS] Loaded {self.index.ntotal} vectors from {self.index_path}")

        except Exception as e:
            if settings.SKIP_INDEX_INTEGRITY_CHECK and os.path.exists(self.index_path):
                raise           # the file cannot be used at all: say so and leave it where it is
            if os.path.exists(self.index_path):
                backup = f"{self.index_path}.corrupt-{int(time.time())}"
                try:
                    os.replace(self.index_path, backup)
                except OSError:
                    backup = None

                error(
                    f"[FAISS] Existing index unusable ({e}); "
                    f"preserved as {backup}; rebuild required"
                )
                self.needs_rebuild = True
            else:
                debug(f"[FAISS] Creating new index ({e}) at {self.index_path}")

            self.index = self._new_index()

        self._load_training_buffer()

    def _detect_chunks(self) -> None:
        try:
            ids = faiss.vector_to_array(self.index.id_map)
            self._maybe_chunked = bool(ids.size and int(ids.max()) >= CHUNK_ID_STRIDE)
        except Exception:
            self._maybe_chunked = False

    def _chunk_ids_of(self, mem_id) -> List[int]:
        found = []
        k = 0
        while self._has_id(chunk_vector_id(mem_id, k)):
            found.append(chunk_vector_id(mem_id, k))
            k += 1
        return found

    def _has_id(self, mem_id) -> bool:
        if self.index.ntotal == 0:
            return False
        try:
            self.index.reconstruct(int(mem_id))
            return True
        except Exception:
            return False

    def _drop_existing(self, ids):
        existing = [int(i) for i in ids if self._has_id(i)]
        if self._maybe_chunked:
            for i in ids:
                existing.extend(self._chunk_ids_of(int(i)))
        if existing:
            self.index.remove_ids(np.asarray(existing, dtype=np.int64))
            debug(f"[FAISS] Replacing {len(existing)} existing vector(s)")

    @staticmethod
    def _fsync_directory(path: str) -> None:
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass

    def _write_index(self, index, path) -> None:
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        tmp_path = (
            f"{path}.tmp-{os.getpid()}-{threading.get_ident()}"
        )
        try:
            faiss.write_index(index, tmp_path)
            with open(tmp_path, "rb+") as handle:
                os.fsync(handle.fileno())
            os.replace(tmp_path, path)
            self._fsync_directory(directory)
        except BaseException:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            raise

    def _publish_index(self, filepath: str) -> None:
        """Write the index and its identity sidecar so a crash cannot strand a new index without one.

        The sidecar describes the model and dimension, not the contents, so on a first save it is
        safe to publish it before the index. An existing index keeps the old order: its sidecar must
        not change until the index it describes has actually been replaced.
        """
        if not os.path.exists(filepath):
            self._write_index_metadata(filepath)
        self._write_index(self.index, filepath)
        self._write_index_metadata(filepath)

    def _persist_training_buffer(self, path: Optional[str] = None) -> bool:
        """Atomically persist vectors waiting for IVF-PQ training."""
        path = path or self.training_path
        if self._train_fill <= 0:
            try:
                os.remove(path)
                self._fsync_directory(os.path.dirname(os.path.abspath(path)))
            except FileNotFoundError:
                pass
            except OSError as exc:
                self.last_save_error = str(exc)
                return False
            self.last_save_error = None
            return True

        tmp_path = (
            f"{path}.tmp-{os.getpid()}-{threading.get_ident()}"
        )
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        try:
            with open(tmp_path, "wb") as handle:
                np.savez(
                    handle,
                    version=np.asarray([2], dtype=np.int32),
                    dim=np.asarray([self.dim], dtype=np.int32),
                    model_signature=np.asarray([self._model_signature()]),
                    ids=self._train_buffer_ids[:self._train_fill],
                    vectors=self._train_buffer_vectors[:self._train_fill],
                )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, path)
            self._fsync_directory(directory)
            self.last_save_error = None
            return True
        except Exception as exc:
            self.last_save_error = str(exc)
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            return False

    def _load_training_buffer(self) -> None:
        """Restore a persisted IVF training buffer, deduplicating saved IDs."""
        path = self.training_path
        if not os.path.isfile(path):
            return

        try:
            with np.load(path, allow_pickle=False) as data:
                version = int(np.asarray(data["version"]).reshape(-1)[0])
                dim = int(np.asarray(data["dim"]).reshape(-1)[0])
                model_signature = str(np.asarray(data["model_signature"]).reshape(-1)[0])
                ids = np.asarray(data["ids"], dtype=np.int64).reshape(-1)
                vectors = np.asarray(data["vectors"], dtype=np.float32)

            if version != 2 or dim != self.dim or model_signature != self._model_signature():
                raise ValueError("Training buffer version/dimension/model mismatch")
            if vectors.ndim != 2 or vectors.shape != (len(ids), self.dim):
                raise ValueError("Training buffer dimensions are invalid")
            if len(ids) > self._train_target():
                raise ValueError("Training buffer exceeds configured capacity")
            if len(set(ids.tolist())) != len(ids):
                raise ValueError("Training buffer contains duplicate IDs")

            existing = set()
            try:
                existing = set(
                    int(value)
                    for value in faiss.vector_to_array(self.index.id_map)
                )
            except Exception as exc:
                debug(f"[VECTOR STORE] could not read id_map for duplicate check: {exc}")

            keep = np.fromiter(
                (int(value) not in existing for value in ids),
                dtype=bool,
                count=len(ids),
            )
            ids = ids[keep]
            vectors = vectors[keep]

            if len(ids) == 0:
                os.remove(path)
                self._fsync_directory(os.path.dirname(os.path.abspath(path)))
                return

            if self._is_trained():
                self.index.add_with_ids(vectors, ids)
                self.pending += len(ids)
            else:
                self._ensure_train_buffer()
                self._train_buffer_ids[:len(ids)] = ids
                self._train_buffer_vectors[:len(ids)] = vectors
                self._train_fill = len(ids)
                self.pending += len(ids)

        except Exception as exc:
            backup = f"{path}.corrupt-{int(time.time())}"
            try:
                os.replace(path, backup)
            except OSError:
                backup = path
            self.needs_rebuild = True
            error(
                f"[FAISS] Training buffer unusable ({exc}); preserved as {backup}"
            )
            return

        # Keep the durable sidecar if training or index persistence fails.
        # A subsequent process can retry from the same source vectors.
        if not self._is_trained() and self._train_fill >= self._train_target():
            if not self.save():
                error(
                    f"[FAISS] Restored training buffer but could not finalize "
                    f"index; recovery data remains at {path}"
                )

    def _maybe_autosave(self, persist: bool) -> None:
        """
        Single decision point for whether to save after an insert.

        persist=True  -> always save
        bulk ingest   -> never save
        otherwise     -> save every configured interval or in DEBUG
        """
        if persist:
            if not self.save():
                raise RuntimeError(
                    f"FAISS persistence failed: {self.last_save_error or self.index_path}"
                )
            return

        if not self.autosave:
            return
        cfg = self._index_config()
        if cfg["bulk_ingest"]:
            return
        if self.pending >= max(1, cfg["save_every"]):
            self.save()
            return
        if settings.DEBUG:
            self.save()

    # --------------------------------------------------
    # Insert
    # --------------------------------------------------

    def store(self, mem_id, vector, persist=False):
        with self._lock:
            if vector is None:
                debug(f"[FAISS] Warning: vector is None for id {mem_id}")
                return

            if len(vector) != self.dim:
                raise ValueError(
                    f"Vector dimension {len(vector)} does not match index dimension {self.dim}"
                )

            self._drop_existing([int(mem_id)])
            added = self._add_with_ids(
                np.asarray([int(mem_id)], dtype=np.int64),
                np.asarray([vector], dtype=np.float32),
            )
            self.pending += added
            self._maybe_autosave(persist)

    def store_many(self, ids, vectors, persist=False, *, replace_existing=False):
        with self._lock:
            if ids is None or vectors is None:
                return

            if isinstance(vectors, np.ndarray) and isinstance(ids, np.ndarray):
                if vectors.shape[0] == 0:
                    return
                if vectors.ndim != 2 or vectors.shape[1] != self.dim:
                    raise ValueError(
                        f"Vector dimension {vectors.shape} does not match "
                        f"index dimension {self.dim}"
                    )
                vectors = np.ascontiguousarray(vectors, dtype=np.float32)
                ids = np.ascontiguousarray(ids, dtype=np.int64).reshape(-1)

                if replace_existing:
                    self._drop_existing(ids.tolist())

                added = self._add_with_ids(ids, vectors)
                self.pending += added
                self._maybe_autosave(persist)
                return

            if len(ids) == 0 or len(vectors) == 0:
                return

            valid_ids = []
            valid_vectors = []
            for mid, vec in zip(ids, vectors):
                if vec is None:
                    continue
                if len(vec) != self.dim:
                    raise ValueError(
                        f"Vector dimension {len(vec)} does not match index dimension {self.dim}"
                    )
                valid_ids.append(int(mid))
                valid_vectors.append(vec)

            if not valid_ids:
                return

            if replace_existing:
                self._drop_existing(valid_ids)

            added = self._add_with_ids(valid_ids, valid_vectors)
            self.pending += added
            self._maybe_autosave(persist)

    def store_with_chunks(self, mem_id, vector, chunk_vectors, persist=False):
        if not chunk_vectors or len(chunk_vectors) <= 1:
            return self.store(mem_id, vector, persist=persist)

        with self._lock:
            for vec in [vector, *chunk_vectors]:
                if len(vec) != self.dim:
                    raise ValueError(
                        f"Vector dimension {len(vec)} does not match index dimension {self.dim}"
                    )

            self._drop_existing([int(mem_id)])

            ids = [int(mem_id)] + [
                chunk_vector_id(mem_id, k) for k in range(len(chunk_vectors))
            ]
            vectors = [vector, *chunk_vectors]

            added = self._add_with_ids(ids, vectors)
            if added:
                self._maybe_chunked = True
                self.pending += added

            self._maybe_autosave(persist)

    def store_chunk_vectors(self, mem_id, chunk_vectors):
        if not chunk_vectors or len(chunk_vectors) <= 1:
            return

        with self._lock:
            ids = [chunk_vector_id(mem_id, k) for k in range(len(chunk_vectors))]
            self._drop_existing_chunks(mem_id)

            added = self._add_with_ids(ids, chunk_vectors)
            if added:
                self._maybe_chunked = True
                self.pending += added

    def _drop_existing_chunks(self, mem_id) -> None:
        if not self._maybe_chunked:
            return
        existing = self._chunk_ids_of(int(mem_id))
        if existing:
            self.index.remove_ids(np.asarray(existing, dtype=np.int64))

    def search(self, vector, k=None) -> Tuple[List[int], List[float]]:
        with self._lock:
            if self.index.ntotal == 0 or vector is None:
                return [], []

            self._maybe_set_nprobe()

            k = min(k or settings.TOP_K, self.index.ntotal)
            if k <= 0:
                return [], []

            wanted = k
            if self._maybe_chunked:
                oversample = max(1, int(getattr(settings, "CHUNK_SEARCH_OVERSAMPLE", 4) or 1))
                k = min(k * oversample, self.index.ntotal)

            arr = np.asarray([vector], dtype=np.float32)
            distances, ids = self.index.search(arr, k)

            valid = []
            for mem_id, dist in zip(ids[0], distances[0]):
                if mem_id == -1:
                    continue
                valid.append((int(mem_id), float(dist)))

            if not valid:
                return [], []

            if self._maybe_chunked:
                seen = set()
                collapsed = []
                for vector_id, dist in valid:
                    parent = parent_memory_id(vector_id)
                    if parent in seen:
                        continue
                    seen.add(parent)
                    collapsed.append((parent, dist))
                valid = collapsed[:wanted]

            return [x[0] for x in valid], [x[1] for x in valid]

    # --------------------------------------------------
    # Retrieve stored embedding
    # --------------------------------------------------

    def fetch(self, mem_id) -> Optional[List[float]]:
        with self._lock:
            mem_id = int(mem_id)
            if self._train_fill > 0 and self._train_buffer_ids is not None:
                matches = np.flatnonzero(
                    self._train_buffer_ids[:self._train_fill] == mem_id
                )
                if len(matches):
                    return self._train_buffer_vectors[int(matches[0])].tolist()
            try:
                if self.index.ntotal == 0:
                    return None
                vector = self.index.reconstruct(mem_id)
                return vector.tolist()
            except (KeyError, ValueError, RuntimeError):
                return None
            except Exception as e:
                debug(f"[FAISS] reconstruct failed for {mem_id}: {e}")
                return None

    def fetch_many(self, mem_ids: List[int]) -> Dict[int, Optional[List[float]]]:
        with self._lock:
            result = {}
            if not mem_ids:
                return result
            for mem_id in mem_ids:
                result[int(mem_id)] = self.fetch(int(mem_id))
            return result

    def ids(self) -> List[int]:
        """Return indexed IDs plus any vectors waiting in the training buffer."""
        with self._lock:
            values = []
            try:
                values = [
                    int(value)
                    for value in faiss.vector_to_array(self.index.id_map)
                ]
            except Exception as exc:
                debug(f"[VECTOR STORE] could not read id_map: {exc}")
            if self._train_fill > 0 and self._train_buffer_ids is not None:
                values.extend(
                    int(value)
                    for value in self._train_buffer_ids[:self._train_fill]
                )
            return values

    def contains(self, mem_id) -> bool:
        return self.fetch(mem_id) is not None

    # --------------------------------------------------
    # Remove stale vectors
    # --------------------------------------------------

    def remove(self, mem_id):
        with self._lock:
            targets = {int(mem_id)}
            if self._maybe_chunked:
                targets.update(self._chunk_ids_of(int(mem_id)))

            removed_buffer = 0
            if self._train_fill > 0 and self._train_buffer_ids is not None:
                current_ids = self._train_buffer_ids[:self._train_fill]
                keep = ~np.isin(current_ids, np.fromiter(targets, dtype=np.int64))
                removed_buffer = int((~keep).sum())
                if removed_buffer:
                    kept_ids = current_ids[keep].copy()
                    kept_vectors = self._train_buffer_vectors[:self._train_fill][keep].copy()
                    self._train_fill = len(kept_ids)
                    if self._train_fill:
                        self._train_buffer_ids[:self._train_fill] = kept_ids
                        self._train_buffer_vectors[:self._train_fill] = kept_vectors
                    else:
                        self._reset_train_buffer()

            ids = np.asarray(sorted(targets), dtype=np.int64)
            removed_index = int(self.index.remove_ids(ids)) if self.index.ntotal else 0
            removed = removed_buffer + removed_index
            if removed:
                self.pending += removed
                self._maybe_autosave(False)
                debug(f"[FAISS] Removed vector {mem_id}")
            else:
                debug(f"[FAISS] Vector {mem_id} not found")

    def replace_all(self, ids, vectors, persist=True, chunk_vectors=None) -> int:
        new_index = self._new_index()
        cfg = self._index_config()
        inner_new = new_index.index if hasattr(new_index, "index") else new_index
        needs_training = not bool(getattr(inner_new, "is_trained", True))

        valid_ids = []
        valid_vectors = []
        for mid, vec in zip(ids, vectors):
            if vec is None or len(vec) == 0:
                continue
            if len(vec) != self.dim:
                raise ValueError(
                    f"Vector dimension {len(vec)} does not match index dimension {self.dim}"
                )
            valid_ids.append(int(mid))
            valid_vectors.append(vec)

        if needs_training:
            target = self._train_target()
            if len(valid_vectors) < target:
                raise RuntimeError(
                    f"Cannot build {cfg['type']} index: only "
                    f"{len(valid_vectors)} vectors, need at least "
                    f"{target} (39*nlist={cfg['nlist'] * 39}, "
                    f"train_sample_size={cfg['train_sample_size']})"
                )
            sample = np.asarray(valid_vectors[:target], dtype=np.float32)
            debug(f"[FAISS] Training {cfg['type']} on {len(sample)} vectors (replace_all)")
            inner_new.train(sample)

        if valid_ids:
            new_index.add_with_ids(
                np.asarray(valid_vectors, dtype=np.float32),
                np.asarray(valid_ids, dtype=np.int64),
            )

        has_chunks = False
        for mem_id, chunks in (chunk_vectors or {}).items():
            if not chunks or len(chunks) <= 1:
                continue
            new_index.add_with_ids(
                np.asarray(chunks, dtype=np.float32),
                np.asarray(
                    [chunk_vector_id(mem_id, k) for k in range(len(chunks))],
                    dtype=np.int64,
                ),
            )
            has_chunks = True

        with self._lock:
            self._maybe_chunked = has_chunks
            self.index = new_index
            self.pending = 0
            self.needs_rebuild = False
            self._reset_train_buffer()
            self._maybe_set_nprobe()
            if persist:
                self.save()

        debug(f"[FAISS] Replaced index with {len(valid_ids)} vectors")
        return len(valid_ids)

    def rebuild_from_db(self, db, embedding_cache):
        with self._lock:
            debug("[FAISS] Rebuilding index from DB...")
            start = time.perf_counter()

            memories = db.fetch_all()

            new_index = self._new_index()
            cfg = self._index_config()
            inner_new = new_index.index if hasattr(new_index, "index") else new_index
            needs_training = not bool(getattr(inner_new, "is_trained", True))

            if not memories:
                self.index = new_index
                self.pending = 0
                debug("[FAISS] Rebuild complete: 0 vectors")
                return

            ids = []
            vectors = []
            missing = []

            for memory in memories:
                mem_id = int(memory["id"])
                vector = embedding_cache.get(mem_id)

                if vector is None:
                    missing.append(mem_id)
                    continue

                if len(vector) != self.dim:
                    raise ValueError(
                        f"Embedding dimension {len(vector)} for memory {mem_id} "
                        f"does not match index dimension {self.dim}"
                    )

                ids.append(mem_id)
                vectors.append(vector)

            if missing:
                # Skipping them would publish an index that silently no longer finds those
                # memories. Leave the current index alone so the caller can re-embed.
                raise RuntimeError(
                    f"{len(missing)} of {len(memories)} memories have no cached embedding; "
                    "index left unchanged"
                )

            if needs_training:
                target = self._train_target()
                if len(vectors) < target:
                    raise RuntimeError(
                        f"Cannot rebuild {cfg['type']} index: only "
                        f"{len(vectors)} vectors, need at least "
                        f"{target} (39*nlist={cfg['nlist'] * 39}, "
                        f"train_sample_size={cfg['train_sample_size']})"
                    )
                sample = np.asarray(vectors[:target], dtype=np.float32)
                debug(f"[FAISS] Training {cfg['type']} on {len(sample)} vectors (rebuild_from_db)")
                inner_new.train(sample)

            if ids:
                new_index.add_with_ids(
                    np.asarray(vectors, dtype=np.float32),
                    np.asarray(ids, dtype=np.int64),
                )

            chunk_ids = []
            chunk_vecs = []
            if any(
                int(key) >= CHUNK_ID_STRIDE
                for key in embedding_cache.keys()
            ):
                for mem_id in ids:
                    k = 0
                    while True:
                        vec = embedding_cache.get(chunk_vector_id(mem_id, k))
                        if vec is None:
                            break
                        chunk_ids.append(chunk_vector_id(mem_id, k))
                        chunk_vecs.append(vec)
                        k += 1

            if chunk_ids:
                new_index.add_with_ids(
                    np.asarray(chunk_vecs, dtype=np.float32),
                    np.asarray(chunk_ids, dtype=np.int64),
                )

            self.index = new_index
            self._maybe_chunked = bool(chunk_ids)
            self.pending = 0
            self._reset_train_buffer()
            self._maybe_set_nprobe()
            self.save()

            elapsed = (time.perf_counter() - start) * 1000

            debug(
                f"[FAISS] Rebuild complete: "
                f"{len(ids)} vectors, "
                f"{len(missing)} missing embeddings, "
                f"{elapsed:.2f}ms"
            )

            if missing:
                debug(
                    f"[FAISS] Missing embeddings for IDs: "
                    f"{sorted(missing)[:20]}"
                )

    # --------------------------------------------------
    # Persistence
    # --------------------------------------------------

    def save(self):
        with self._lock:
            if self.read_only:
                return True                     # mapped from an immutable retired shard: nothing to write
            if not self._is_trained():
                cfg = self._index_config()
                target = self._train_target()
                if self._train_fill == 0:
                    if not self._persist_training_buffer():
                        error(
                            f"[FAISS] Could not clear stale training buffer "
                            f"{self.training_path}: {self.last_save_error}"
                        )
                        return False
                    return True
                if self._train_fill < target:
                    if not self._persist_training_buffer():
                        error(
                            f"[FAISS] Training buffer save FAILED "
                            f"({self.training_path}): {self.last_save_error}"
                        )
                        return False
                    self.pending = 0
                    debug(
                        f"[FAISS] Persisted training buffer "
                        f"{self._train_fill}/{target} for {cfg['type']}"
                    )
                    return True
                try:
                    self._flush_and_train()
                except Exception as e:
                    self.last_save_error = str(e)
                    error(f"[FAISS] Training during save FAILED: {e}")
                    return False

            try:
                self._publish_index(self.index_path)
                try:
                    os.remove(self.training_path)
                except FileNotFoundError:
                    pass
                self._fsync_directory(
                    os.path.dirname(os.path.abspath(self.training_path))
                )
                self.pending = 0
                self.last_save_error = None
                debug(f"[FAISS] Saved {self.index.ntotal} vectors to {self.index_path}")
                return True
            except Exception as e:
                self.last_save_error = str(e)
                error(f"[FAISS] Save FAILED ({self.index_path}): {e}")
                return False

    def finalize_training(self, force_flat_fallback: bool = False) -> bool:
        """Make buffered IVF vectors searchable at the end of ingestion.

        When the final physical shard is too small to meet the IVF-PQ
        training target, an exact Flat index is used for that shard rather
        than leaving its committed records invisible to retrieval.
        """
        with self._lock:
            if self._is_trained() or self._train_fill == 0:
                return self.save()

            if not force_flat_fallback:
                return self.save()

            ids = self._train_buffer_ids[:self._train_fill].copy()
            vectors = self._train_buffer_vectors[:self._train_fill].copy()
            fallback = faiss.IndexIDMap2(faiss.IndexFlatL2(self.dim))
            fallback.add_with_ids(vectors, ids)
            self.index = fallback
            self._reset_train_buffer()
            self._maybe_chunked = bool(
                ids.size and int(ids.max()) >= CHUNK_ID_STRIDE
            )
            self.pending = len(ids)
            debug(
                f"[FAISS] Using exact Flat fallback for underfilled shard "
                f"({len(ids)} vectors; IVF-PQ target={self._train_target()})"
            )
            return self.save()

    def save_to_file(self, filepath: str) -> bool:
        with self._lock:
            if not self._is_trained():
                ok = self._persist_training_buffer(f"{filepath}.training.npz")
                if not ok:
                    error(
                        f"[FAISS] Training buffer save FAILED "
                        f"({filepath}): {self.last_save_error}"
                    )
                cfg = self._index_config()
                error(
                    f"[FAISS] No trained {cfg['type']} index to save to "
                    f"{filepath}; durable training buffer is stored beside it."
                )
                return False

            try:
                self._publish_index(filepath)
                self.last_save_error = None
                try:
                    os.remove(f"{filepath}.training.npz")
                except FileNotFoundError:
                    pass
                debug(f"[FAISS] Saved index to {filepath} (ntotal={self.index.ntotal})")
                return True
            except Exception as e:
                self.last_save_error = str(e)
                error(f"[FAISS] Save to file FAILED ({filepath}): {e}")
                return False

    def load_from_file(self, filepath: str) -> None:
        with self._lock:
            if not os.path.exists(filepath):
                raise FileNotFoundError(f"Index file not found: {filepath}")
            try:
                self._validate_index_metadata(filepath)
                self._validate_index_metadata(filepath)
                loaded = faiss.read_index(filepath)

                if loaded.d != self.dim:
                    raise ValueError(
                        f"FAISS index dimension {loaded.d} does not match expected {self.dim}"
                    )

                self.index = loaded
                self._detect_chunks()
                self._maybe_set_nprobe()
                self.pending = 0
                self._reset_train_buffer()
                if os.path.abspath(filepath) == os.path.abspath(self.index_path):
                    self._load_training_buffer()
                debug(f"[FAISS] Loaded index from {filepath} (ntotal={self.index.ntotal})")
            except Exception as e:
                debug(f"[FAISS] Load from file error: {e}")
                raise

    def cache_exists(self, filepath: str) -> bool:
        return os.path.exists(filepath)

    # --------------------------------------------------
    # Maintenance
    # --------------------------------------------------

    def reset(self):
        with self._lock:
            self.index = self._new_index()
            self._maybe_chunked = False
            self.pending = 0
            self._reset_train_buffer()
            debug("[FAISS] Reset complete")

    def delete_file(self):
        with self._lock:
            if os.path.exists(self.index_path):
                try:
                    os.remove(self.index_path)
                    debug(f"[FAISS] Index file deleted: {self.index_path}")
                except Exception as e:
                    debug(f"[FAISS] Could not delete index file {self.index_path}: {e}")

    def reset_and_delete(self):
        with self._lock:
            self.reset()
            self.delete_file()
            try:
                os.remove(self.training_path)
            except FileNotFoundError:
                pass

    # --------------------------------------------------
    # Diagnostics
    # --------------------------------------------------

    def count(self) -> int:
        with self._lock:
            ids = self.ids()
            if not ids:
                return int(self.index.ntotal) + int(self._train_fill)
            if self._maybe_chunked:
                return len({parent_memory_id(int(mem_id)) for mem_id in ids})
            return len(ids)

    def verify(self, db) -> bool:
        with self._lock:
            db_memories = db.fetch_all()
            db_ids = {int(memory["id"]) for memory in db_memories}

            if not isinstance(self.index, faiss.IndexIDMap2):
                debug("[VERIFY] FAISS index is not an IndexIDMap2")
                return False

            faiss_ids = set(
                parent_memory_id(int(mem_id))
                for mem_id in self.ids()
            )

            if db_ids == faiss_ids:
                debug(
                    f"[VERIFY] DB={len(db_ids)}  FAISS={len(faiss_ids)}  IDs match"
                )
                return True

            missing_from_faiss = db_ids - faiss_ids
            stale_in_faiss = faiss_ids - db_ids

            debug(
                f"[VERIFY] Mismatch: "
                f"DB={len(db_ids)} FAISS={len(faiss_ids)} "
                f"missing_from_faiss={len(missing_from_faiss)} "
                f"stale_in_faiss={len(stale_in_faiss)}"
            )

            if missing_from_faiss:
                debug(
                    f"[VERIFY] Missing FAISS IDs: "
                    f"{sorted(missing_from_faiss)[:20]}"
                )

            if stale_in_faiss:
                debug(
                    f"[VERIFY] Stale FAISS IDs: "
                    f"{sorted(stale_in_faiss)[:20]}"
                )

            return False

    def stats(self) -> dict:
        with self._lock:
            cfg = self._index_config()
            return {
                "total": self.index.ntotal,
                "dim": self.dim,
                "pending": self.pending,
                "index_path": self.index_path,
                "index_type": cfg["type"],
                "effective_index_class": type(self._inner_index()).__name__,
                "is_trained": self._is_trained(),
                "train_buffer_size": self._train_fill,
                "train_buffer_target": self._train_target(),
                "nlist": cfg["nlist"] if cfg["type"] == "ivfpq" else None,
                "m": cfg["m"] if cfg["type"] == "ivfpq" else None,
                "nprobe": cfg["nprobe"] if cfg["type"] == "ivfpq" else None,
                "bulk_ingest": cfg["bulk_ingest"],
            }
