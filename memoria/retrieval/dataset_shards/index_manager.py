"""
Physical dataset shard FAISS index manager.

Maintains independent VectorStore instances and index files for each
physical dataset shard.

All FAISS IDs remain globally meaningful memory IDs.
"""

import functools
import json
import os
import shutil
import threading

from pathlib import Path
from typing import Dict, List, Optional, TYPE_CHECKING

from cache.config import settings
from retrieval.dataset_shards.loading import is_mapped, load_index

if TYPE_CHECKING:
    from retrieval.vector_store import VectorStore
from retrieval.dataset_shards.catalog import DatasetShardCatalog


def _limited_threads(method):
    """Run ``method`` with at most ``SHARD_CONSOLIDATION_THREADS`` FAISS threads (0: FAISS default)."""
    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        limit = int(getattr(settings, "SHARD_CONSOLIDATION_THREADS", 0))
        if limit <= 0:
            return method(*args, **kwargs)
        import faiss
        previous = faiss.omp_get_max_threads()
        faiss.omp_set_num_threads(limit)
        try:
            return method(*args, **kwargs)
        finally:
            faiss.omp_set_num_threads(previous)
    return wrapper


class DatasetShardIndexManager:
    """Manage independent FAISS indexes for physical dataset shards."""

    def __init__(
        self,
        catalog: DatasetShardCatalog,
        dim: Optional[int] = None,
        index_filename: str = "vectors.faiss",
        max_loaded_shards: Optional[int] = None,
    ):
        if not isinstance(catalog, DatasetShardCatalog):
            raise TypeError("catalog must be a DatasetShardCatalog")

        if (
            not isinstance(index_filename, str)
            or not index_filename
            or Path(index_filename).name != index_filename
        ):
            raise ValueError("index_filename must be a plain filename")

        self.catalog = catalog
        self.catalog.initialize()

        self.dim = int(dim if dim is not None else settings.VECTOR_DIM)

        if self.dim <= 0:
            raise ValueError("dim must be greater than zero")

        self.index_filename = index_filename
        configured_limit = getattr(settings, "DATASET_SHARD_MAX_LOADED", 2)
        self.max_loaded_shards = int(
            configured_limit if max_loaded_shards is None else max_loaded_shards
        )
        if self.max_loaded_shards <= 0:
            raise ValueError("max_loaded_shards must be greater than zero")

        self._stores: Dict[str, VectorStore] = {}
        self._consolidated_index = None
        self._budget = None
        # Successful full-file validation is cached for this manager instance.
        # The cache is invalidated automatically if either published file's
        # inode, size, or modification time changes.
        self._published_integrity_cache = None
        self._lock = threading.RLock()

    # ---------------------------------------------------------
    # Paths and validation
    # ---------------------------------------------------------

    def _index_path(self, shard_id: str) -> str:
        return str(
            self.catalog._shard_path(shard_id) / self.index_filename
        )

    def _validate_shard(self, shard_id: str) -> Dict:
        manifest = self.catalog.get_shard(shard_id)

        if manifest is None:
            raise KeyError(f"Unknown shard: {shard_id}")

        return manifest

    # ---------------------------------------------------------
    # Lifecycle
    # ---------------------------------------------------------

    def open_shard(self, shard_id: str) -> "VectorStore":
        """Open an existing shard index or create an empty one."""
        from retrieval.vector_store import VectorStore

        with self._lock:
            self._validate_shard(shard_id)

            existing = self._stores.get(shard_id)

            if existing is not None:
                self._stores.pop(shard_id)
                self._stores[shard_id] = existing
                return existing

            options = {}
            # Only a retired shard is immutable, so only it may be mapped read-only.
            if (getattr(settings, "SHARD_MMAP", True)
                    and (self.catalog._shard_path(shard_id) / "retired.json").is_file()):
                options["mmap"] = True
            store = VectorStore(
                dim=self.dim,
                index_path=self._index_path(shard_id),
                autosave=False,       # persisted explicitly by DatasetShardBackend (journal makes this safe)
                **options,
            )

            self._stores[shard_id] = store
            return store

    def close_shard(
        self,
        shard_id: str,
        save: bool = True,
    ) -> bool:
        """Optionally persist and unload one shard index."""
        with self._lock:
            store = self._stores.get(shard_id)

            if store is None:
                return True

            if save and not store.save():
                return False

            del self._stores[shard_id]
            return True

    def loaded_shards(self) -> List[str]:
        with self._lock:
            return sorted(self._stores)

    # ---------------------------------------------------------
    # Insert
    # ---------------------------------------------------------

    def store(
        self,
        shard_id: str,
        ids,
        vectors,
        persist: bool = False,
        replace_existing: bool = False,
    ) -> "VectorStore":
        """Insert globally identified vectors into one physical shard."""
        with self._lock:
            manifest = self._validate_shard(shard_id)

            if manifest.get("status") != "open":
                raise RuntimeError(
                    f"Cannot insert into sealed dataset shard: {shard_id}"
                )

            store = self.open_shard(shard_id)

            store.store_many(
                ids,
                vectors,
                persist=persist,
                replace_existing=replace_existing,
            )

            return store

    # ---------------------------------------------------------
    # Search
    # ---------------------------------------------------------

    def search(
        self,
        vector,
        k: Optional[int] = None,
        shard_ids: Optional[List[str]] = None,
    ):
        """
        Search selected physical shards and merge by ascending L2 distance.

        Returns:
            (memory_ids, distances)

        IDs are actual globally meaningful FAISS IDs, not local offsets.
        """
        with self._lock:
            consolidated = self._load_consolidated() if shard_ids is None else None
            if consolidated is not None:
                if k is None:
                    k = int(settings.TOP_K)
                if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
                    return [], []
                import numpy as np
                q = np.asarray(vector, dtype=np.float32).reshape(1, self.dim)
                distances, labels = consolidated.search(q, k)
                pairs = sorted(
                    ((int(i), float(d)) for i, d in zip(labels[0], distances[0]) if int(i) >= 0),
                    key=lambda x: (x[1], x[0]),
                )[:k]
                return [x[0] for x in pairs], [x[1] for x in pairs]
            if shard_ids is None:
                shard_ids = [
                    item["shard_id"]
                    for item in self.catalog.list_shards()
                ]

            if not shard_ids:
                return [], []

            # Remove duplicate shard references while preserving order.
            shard_ids = list(dict.fromkeys(shard_ids))

            if k is None:
                k = int(settings.TOP_K)

            if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
                return [], []

            candidates = []

            # Searching each shard for k candidates is sufficient
            # to produce the global top-k across those shards.
            for shard_id in shard_ids:
                # Evict before opening the next index so the configured limit
                # is a hard resident-memory bound, not a post-open target.
                if shard_id not in self._stores:
                    # Drop the previous loop's local reference before opening
                    # another index; otherwise CPython keeps it alive until
                    # the right-hand side of the next assignment completes.
                    store = None
                    while len(self._stores) >= self.max_loaded_shards:
                        oldest = next(iter(self._stores))
                        self.close_shard(oldest, save=False)

                retired = self.catalog._shard_path(shard_id) / "retired.json"
                if retired.is_file() and not Path(self._index_path(shard_id)).is_file():
                    raise RuntimeError(
                        f"{shard_id}: its Flat source has been removed, so it cannot be searched on its own; "
                        "search all shards to use the published index."
                    )
                store = self.open_shard(shard_id)
                ids, distances = store.search(vector, k=k)

                candidates.extend(
                    (int(mem_id), float(distance))
                    for mem_id, distance in zip(ids, distances)
                )

            # Deterministic tie-breaking by global memory ID.
            candidates.sort(key=lambda item: (item[1], item[0]))

            selected = candidates[:k]

            return (
                [item[0] for item in selected],
                [item[1] for item in selected],
            )

    def count(self) -> int:
        """Return the catalog's committed record count across all shards."""
        return sum(
            int(item.get("record_count", 0))
            for item in self.catalog.list_shards()
        )

    # ---------------------------------------------------------
    # Persistence
    # ---------------------------------------------------------

    def save_all(self) -> bool:
        """Persist all currently loaded shard indexes."""
        with self._lock:
            success = True

            for shard_id, store in self._stores.items():
                if not store.save():
                    success = False

            return success

    def finalize_all(self, force_flat_fallback: bool = True) -> bool:
        """Persist every shard and make underfilled training buffers searchable."""
        with self._lock:
            success = True
            for manifest in self.catalog.list_shards():
                shard_id = manifest["shard_id"]
                store = self.open_shard(shard_id)
                finalize = getattr(store, "finalize_training", None)
                if callable(finalize):
                    ok = finalize(force_flat_fallback=force_flat_fallback)
                else:
                    ok = store.save()
                success = bool(ok) and success
                if not self.close_shard(shard_id, save=False):
                    success = False
            return success

    def unload_all(self, save: bool = True) -> bool:
        """Save if requested, then unload all indexes."""
        with self._lock:
            if save and not self.save_all():
                return False

            self._stores.clear()
            self._consolidated_index = None      # releases the published mapping
            return True

    # ---------------------------------------------------------
    # Full-corpus shared-codebook consolidation
    # ---------------------------------------------------------

    def _consolidation_root(self) -> Path:
        return self.catalog.dataset_path / "consolidated"

    def _stage_path(self, shard_id: str) -> Path:
        return self._consolidation_root() / "staged" / f"{shard_id}.ivfpq.faiss"

    def _stage_meta_path(self, shard_id: str) -> Path:
        return self._consolidation_root() / "staged" / f"{shard_id}.json"

    @staticmethod
    def _atomic_json(path: Path, value: Dict) -> None:
        import json, tempfile
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(value, f, sort_keys=True)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
            DatasetShardIndexManager._fsync_dir(path.parent)
        except BaseException:
            try: os.unlink(tmp)
            except OSError: pass
            raise

    @staticmethod
    def _fsync_dir(path: Path) -> None:
        try:
            fd = os.open(str(path), os.O_RDONLY)
            try: os.fsync(fd)
            finally: os.close(fd)
        except OSError:
            pass

    @staticmethod
    def _sha256(path: Path, chunk: int = 4 * 1024 * 1024) -> str:
        import hashlib
        h = hashlib.sha256()
        with path.open("rb") as f:
            while True:
                b = f.read(chunk)
                if not b: break
                h.update(b)
        return h.hexdigest()

    @staticmethod
    def _id_digest(ids) -> str:
        import hashlib
        import numpy as np
        a = np.sort(np.asarray(ids, dtype=np.int64).reshape(-1))
        return hashlib.sha256(a.astype("<i8", copy=False).tobytes()).hexdigest()

    def _published_file_signature(self, index_path: Path, data_path: Path):
        """Return cheap file identity metadata for the integrity cache."""
        index_stat = index_path.stat()
        data_stat = data_path.stat()
        return (
            index_stat.st_dev, index_stat.st_ino, index_stat.st_size, index_stat.st_mtime_ns,
            data_stat.st_dev, data_stat.st_ino, data_stat.st_size, data_stat.st_mtime_ns,
        )

    def _verify_published_integrity(self, marker: Optional[Dict] = None) -> bool:
        """Verify published bytes once per unchanged file pair per manager.

        Structural checks are intentionally kept separate in
        has_valid_consolidated_index(), which is called frequently during
        shard reconciliation. This method performs the expensive sequential
        SHA-256 reads only at publication/load boundaries and caches success
        against inode, size, and mtime for the lifetime of this manager.
        """
        import json

        root = self._consolidation_root()
        marker_path = root / "published.json"
        index_path = root / "vectors.faiss"
        data_path = root / "vectors.ivfdata"

        if marker is None:
            try:
                marker = json.loads(marker_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                return False

        expected_index = marker.get("index_sha256")
        expected_data = marker.get("data_sha256")
        if not (
            isinstance(expected_index, str) and len(expected_index) == 64
            and isinstance(expected_data, str) and len(expected_data) == 64
        ):
            return False

        try:
            signature = self._published_file_signature(index_path, data_path)
        except OSError:
            return False

        cached = self._published_integrity_cache
        if cached is not None and cached == (signature, expected_index, expected_data):
            return True

        try:
            actual_index = self._sha256(index_path)
            actual_data = self._sha256(data_path)
        except OSError:
            return False

        if actual_index != expected_index or actual_data != expected_data:
            self._published_integrity_cache = None
            return False

        # Re-stat after hashing. If a file changed while being read, do not
        # cache a result that may describe a mixed/obsolete file state.
        try:
            if self._published_file_signature(index_path, data_path) != signature:
                self._published_integrity_cache = None
                return False
        except OSError:
            self._published_integrity_cache = None
            return False

        self._published_integrity_cache = (signature, expected_index, expected_data)
        return True

    @staticmethod
    def _available_memory_mib():
        try:
            with open("/proc/meminfo", "r", encoding="ascii") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) / 1024.0
        except (OSError, ValueError, IndexError):
            return None
        return None

    def _clamp_available(self, reserve_mib: float):
        """Available memory per the memclamp policy (default: system MemAvailable, as before)."""
        try:
            from memclamp import get_clamp
            clamp = get_clamp("dataset_shards", settings)
        except Exception:
            return self._available_memory_mib(), "MemAvailable"
        if not clamp.active:
            return float("inf"), "MemAvailable"
        label = "MemAvailable" if clamp.policy.strategy == "meminfo" else f"available memory ({clamp.policy.strategy})"
        return clamp.measure(reserve_mib), label

    def _preflight_memory(self, reserve_mib: float, shard_id: str):
        # RSS is the wrong guard here: it measures the entire long-lived ingest
        # process and can be large even when the OS has ample reclaimable RAM.
        # Gate on system-wide MemAvailable so the conversion's ~1 GiB working
        # set does not compete with SQLite/FAISS for the last pages.
        # (The measurement strategy, waiting and reserve are configurable via the
        # MEMCLAMP_* settings; the defaults are exactly the behaviour above.)
        available, label = self._clamp_available(reserve_mib)
        if reserve_mib > 0 and available is None:
            raise RuntimeError(
                f"Cannot read {label} before converting {shard_id}; "
                "refusing an unbounded-memory conversion. The Flat source is retained."
            )
        if reserve_mib > 0 and available < reserve_mib:
            raise RuntimeError(
                f"Rolling conversion paused before {shard_id}: {label} "
                f"{available:.0f} MiB is below the {reserve_mib:.0f} MiB reserve. "
                "The Flat source and journal retirement marker are retained; "
                "resume after freeing memory."
            )

    def _faiss_config(self):
        return {
            "nlist": int(getattr(settings, "FAISS_NLIST", 4096)),
            "m": int(getattr(settings, "FAISS_M", 96)),
            "nbits": int(getattr(settings, "FAISS_NBITS", 8)),
            "nprobe": int(getattr(settings, "FAISS_NPROBE", 32)),
            "train_sample_size": int(getattr(settings, "FAISS_TRAIN_SAMPLE_SIZE", 200000)),
        }

    @property
    def budget(self):
        if self._budget is None:
            from memclamp.budget import WorkingMemory
            self._budget = WorkingMemory(settings, self._consolidation_root().parent)
        return self._budget

    def _encode_in_batches(self, flat, ids, dest, count: int) -> None:
        """Add ``flat`` to ``dest``; each batch is sized from the clamp in force at that moment."""
        start = 0
        while start < count:
            n = min(self.budget.batch_rows(self.dim * 4 + 8), count - start)
            dest.add_with_ids(flat.reconstruct_n(start, n), ids[start:start + n])
            start += n
        self.budget.sample()

    def _read_flat(self, shard_id: str):
        import faiss
        import numpy as np
        path = self._index_path(shard_id)
        index = load_index(path, self.budget, f"flat source {shard_id}")
        if not hasattr(index, "id_map") or not hasattr(index, "index"):
            raise RuntimeError(f"{shard_id}: expected IndexIDMap2 Flat source")
        inner = faiss.downcast_index(index.index)
        if not isinstance(inner, faiss.IndexFlat):
            raise RuntimeError(f"{shard_id}: source is not Flat; refusing lossy/incompatible conversion")
        ids = faiss.vector_to_array(index.id_map).astype(np.int64, copy=False)
        if len(ids) != int(index.ntotal) or inner.ntotal != index.ntotal:
            raise RuntimeError(f"{shard_id}: Flat index ID/vector count mismatch")
        if int(index.d) != self.dim:
            raise RuntimeError(f"{shard_id}: dimension mismatch")
        return index, inner, ids

    def _template_identity(self, template_path: Path) -> str:
        return self._sha256(template_path)

    def check_sample_size(self, count: int) -> None:
        nlist = int(self._faiss_config()["nlist"])
        if count < 39 * nlist:
            raise RuntimeError(
                f"Codebook sample is {count:,} vectors, but FAISS_NLIST={nlist:,} needs at least "
                f"{39 * nlist}. Raise SHARD_CODEBOOK_SAMPLE_SIZE, use a larger corpus or lower FAISS_NLIST."
            )

    def has_full_corpus_codebook(self, target_sample_count: Optional[int] = None) -> bool:
        """Return true only for a checksum-valid full-corpus codebook."""
        import json
        if target_sample_count is None:
            target_sample_count = int(getattr(settings, "SHARD_CODEBOOK_SAMPLE_SIZE", 1_000_000))
        root = self._consolidation_root()
        template_path = root / "shared_template.faiss"
        meta_path = root / "shared_template.json"
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            return (
                template_path.is_file()
                and meta.get("dimension") == self.dim
                and meta.get("config") == self._faiss_config()
                and meta.get("training_strategy") == "full_corpus_stratified_sample_v1"
                and str(meta.get("training_scope", "")).startswith("all_")
                # A corpus smaller than the target is trained on every record.
                and (meta.get("whole_corpus") is True
                     or int(meta.get("sample_count", 0)) >= int(target_sample_count))
                and meta.get("template_sha256") == self._sha256(template_path)
            )
        except (OSError, ValueError, TypeError):
            return False

    def _load_or_train_template(self, manifests, training_vectors=None, training_scope=None,
                                whole_corpus=False):
        """Load a valid template or train from an explicitly supplied corpus sample.

        Full-corpus training vectors are generated by the shard backend by
        streaming every source of the corpus. This manager never silently
        substitutes a sample from whichever historical Flat shards happen to
        remain on disk.
        """
        import faiss
        import numpy as np
        import json

        root = self._consolidation_root()
        root.mkdir(parents=True, exist_ok=True)
        template_path = root / "shared_template.faiss"
        meta_path = root / "shared_template.json"
        cfg = self._faiss_config()

        if self.has_full_corpus_codebook():
            template = faiss.read_index(str(template_path))
            if hasattr(template, "id_map"):
                raise RuntimeError("Shared template is an IDMap wrapper; refusing incompatible template")
            ivf = faiss.extract_index_ivf(template)
            if int(template.ntotal) == 0 and bool(ivf.is_trained):
                return template
            raise RuntimeError("Full-corpus shared FAISS template failed structural validation")

        if training_vectors is None:
            raise RuntimeError(
                "A full-corpus IVF-PQ training sample is required. Refusing to train "
                "from a partial set of historical Flat shards."
            )

        nlist, m, nbits = cfg["nlist"], cfg["m"], cfg["nbits"]
        if nlist <= 0 or m <= 0 or self.dim % m:
            raise ValueError(f"Invalid shared IVF-PQ configuration: {cfg}")
        sample = np.asarray(training_vectors, dtype=np.float32)
        if sample.ndim != 2 or sample.shape[1] != self.dim:
            raise ValueError(
                f"Full-corpus training sample must have shape (N, {self.dim}); got {sample.shape}"
            )
        minimum = max(39 * nlist, nlist)
        if sample.shape[0] < minimum:
            raise RuntimeError(
                f"Insufficient full-corpus training vectors: {sample.shape[0]} < {minimum}"
            )
        if not np.isfinite(sample).all():
            raise RuntimeError("Full-corpus training sample contains NaN or infinite values")

        reserve_mib = float(getattr(
            settings, "DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB", 4096
        ))
        self._preflight_memory(reserve_mib, "full-corpus shared codebook training")
        self.budget.begin("train codebook")
        self.budget.require(sample.nbytes / (1024 * 1024), "Codebook training")
        quantizer = faiss.IndexFlatL2(self.dim)
        ivf = faiss.IndexIVFPQ(quantizer, self.dim, nlist, m, nbits)
        ivf.train(sample)
        self.budget.sample()
        ivf.nprobe = cfg["nprobe"]
        template = ivf

        tmp_path = template_path.with_suffix(".faiss.tmp")
        faiss.write_index(template, str(tmp_path))
        with tmp_path.open("rb+") as handle:
            os.fsync(handle.fileno())
        check = faiss.read_index(str(tmp_path))
        try:
            check_ivf = faiss.extract_index_ivf(check)
            if int(check.ntotal) != 0 or not bool(check_ivf.is_trained):
                raise RuntimeError("New full-corpus shared FAISS codebook failed training validation")
        finally:
            del check
        os.replace(tmp_path, template_path)
        self._fsync_dir(root)
        template_sha256 = self._sha256(template_path)
        self._atomic_json(meta_path, {
            "version": 3,
            "dimension": self.dim,
            "config": cfg,
            "training_strategy": "full_corpus_stratified_sample_v1",
            "training_scope": training_scope or "all_sources",
            "sample_count": int(sample.shape[0]),
            "whole_corpus": bool(whole_corpus),
            "template_sha256": template_sha256,
        })
        print(
            "[shards] Shared IVF-PQ codebook trained from a full-corpus sample: "
            f"{sample.shape[0]:,} vectors across all 70 source shards.",
            flush=True,
        )
        del sample
        return template

    def _quarantine_damaged_stage(self, shard_id: str, source_path: Path, retirement: Dict) -> None:
        """Set a damaged or half-present stage aside so it can be rebuilt from the Flat source.

        Only when that source still matches its retirement checksum; otherwise nothing is
        touched and the validation that follows stops the run. Nothing is deleted.
        """
        stage, meta = self._stage_path(shard_id), self._stage_meta_path(shard_id)
        try:
            recorded = json.loads(meta.read_text(encoding="utf-8")).get("stage_sha256")
        except (OSError, ValueError, AttributeError):
            recorded = None
        damaged = (bool(recorded) and self._sha256(stage) != recorded) if stage.is_file() else meta.is_file()
        if not damaged or not source_path.is_file():
            return
        if self._sha256(source_path) != retirement.get("index_sha256"):
            return
        for path in (meta, stage):
            if path.is_file():
                os.replace(path, path.with_name(path.name + ".corrupt"))
        self._fsync_dir(stage.parent)
        print(f"[shards] {shard_id}: damaged staged file set aside; rebuilding from the Flat source.", flush=True)

    def _finish_interrupted_reencode(self, shard_id: str) -> None:
        """Complete a re-encode that was killed between swapping the stage and its metadata."""
        stage, meta = self._stage_path(shard_id), self._stage_meta_path(shard_id)
        pending = meta.with_name(meta.name + ".pending")
        if not pending.is_file():
            return
        try:
            expected = json.loads(pending.read_text(encoding="utf-8")).get("stage_sha256")
        except (OSError, ValueError, AttributeError):
            expected = None
        if expected and stage.is_file() and self._sha256(stage) == expected:
            os.replace(pending, meta)          # the new stage landed: publish its metadata
        else:
            pending.unlink()                   # the old stage and metadata are still in place
        self._fsync_dir(stage.parent)

    def _preserve_stage(self, shard_id: str, stage_path: Path) -> None:
        """Keep the current stage and metadata before an approximate re-encode.

        This path runs only when the Flat source is already gone. Hard links
        cost no extra data I/O; filesystems without them get a copy.
        """
        tag = self._sha256(stage_path)[:12]
        for path in (stage_path, self._stage_meta_path(shard_id)):
            backup = path.with_name(f"{path.name}.{tag}.prev")
            if not path.is_file() or backup.exists():
                continue
            try:
                os.link(path, backup)
            except OSError:
                partial = backup.with_name(backup.name + ".tmp")
                shutil.copy2(path, partial)
                with partial.open("rb+") as handle:
                    os.fsync(handle.fileno())
                os.replace(partial, backup)
        self._fsync_dir(stage_path.parent)

    def _reencode_existing_stage(
        self, shard_id: str, stage_path: Path, template, count: int,
        expected_ids_hash: str, template_sha256: str, cfg: Dict,
    ) -> Dict:
        """Re-encode an old-codebook IVF-PQ shard into the current codebook.

        The old IVF-PQ index contains its own coarse quantizer and PQ tables.
        Reconstructed vectors are approximate by definition; this path is used
        only for staged shards whose original Flat source is already gone.
        """
        import faiss
        import numpy as np
        import json

        old_index = faiss.read_index(str(stage_path))
        old_ivf = faiss.extract_index_ivf(old_index)
        dest = None
        ids = None
        if int(old_index.ntotal) != count or int(old_index.d) != self.dim:
            raise RuntimeError(f"{shard_id}: old staged index count/dimension mismatch")
        old_ids = []
        for list_no in range(int(old_ivf.nlist)):
            size = int(old_ivf.invlists.list_size(list_no))
            if size:
                raw = faiss.rev_swig_ptr(old_ivf.invlists.get_ids(list_no), size)
                old_ids.append(np.asarray(raw, dtype=np.int64).copy())
        ids = np.concatenate(old_ids) if old_ids else np.empty(0, dtype=np.int64)
        if len(ids) != count or self._id_digest(ids) != expected_ids_hash:
            raise RuntimeError(f"{shard_id}: old staged index IDs do not match retirement marker")

        # The IDs are global memory IDs, not shard-local 0..N-1 offsets.
        # Hashtable is required; the default Array map assumes sequential IDs.
        old_ivf.set_direct_map_type(faiss.DirectMap.Hashtable)
        dest = faiss.clone_index(template)
        tmp_path = stage_path.with_suffix(stage_path.suffix + ".recode.tmp")
        try:
            order = np.argsort(ids, kind="stable")
            ids = ids[order]
            self.budget.begin(f"re-encode {shard_id}")
            start = 0
            while start < count:
                batch_rows = self.budget.batch_rows(self.dim * 4 + 8, maximum=1024)
                batch_ids = ids[start:start + batch_rows]
                vectors = np.empty((len(batch_ids), self.dim), dtype=np.float32)
                for offset, memory_id in enumerate(batch_ids):
                    vectors[offset] = old_ivf.reconstruct(int(memory_id))
                dest.add_with_ids(vectors, batch_ids)
                start += len(batch_ids)
            self.budget.sample()
            if (
                int(dest.ntotal) != count
                or self._ivf_ids_digest(dest) != expected_ids_hash
            ):
                raise RuntimeError(f"{shard_id}: re-encoded IVF-PQ count/IDs failed validation")

            faiss.write_index(dest, str(tmp_path))
            with tmp_path.open("rb+") as handle:
                os.fsync(handle.fileno())
            check = faiss.read_index(str(tmp_path))
            try:
                if (
                    int(check.ntotal) != count
                    or int(check.d) != self.dim
                    or self._ivf_ids_digest(check) != expected_ids_hash
                ):
                    raise RuntimeError(f"{shard_id}: durable recoded stage failed validation")
            finally:
                del check

            stage_hash = self._sha256(tmp_path)
            stage_size = tmp_path.stat().st_size
            record = {
                "version": 3,
                "shard_id": shard_id,
                "count": count,
                "ids_sha256": expected_ids_hash,
                "stage_sha256": stage_hash,
                "size": stage_size,
                "stage_mtime_ns": tmp_path.stat().st_mtime_ns,
                "config": cfg,
                "template_sha256": template_sha256,
                "reencoded_from_previous_codebook": True,
            }
            # Say what is about to appear before it appears: this stage can be the only copy,
            # and a new file beside old metadata would otherwise be refused forever.
            meta_path = self._stage_meta_path(shard_id)
            pending = meta_path.with_name(meta_path.name + ".pending")
            self._preserve_stage(shard_id, stage_path)
            self._atomic_json(pending, record)
            os.replace(tmp_path, stage_path)
            self._fsync_dir(stage_path.parent)
            os.replace(pending, meta_path)
            self._fsync_dir(stage_path.parent)
            print(
                f"[shards] Re-encoded legacy staged shard {shard_id} "
                "against the replacement shared codebook.",
                flush=True,
            )
            return {
                "shard_id": shard_id, "count": count,
                "ids_sha256": expected_ids_hash, "staged": True,
                "reencoded_from_previous_codebook": True,
            }
        finally:
            del old_index, old_ivf
            if ids is not None:
                del ids
            if dest is not None:
                del dest
            try:
                tmp_path.unlink()
            except FileNotFoundError:
                pass

    @_limited_threads
    def prepare_shared_codebook(self, memory_reserve_mib: float = 4096, training_vectors=None, training_scope=None,
                                whole_corpus: bool = False) -> Dict:
        """Train/validate the shared codebook and migrate retired shards serially."""
        import json
        manifests = self.catalog.list_shards()
        retired = [
            item for item in manifests
            if item.get("status") == "sealed"
            and int(item.get("record_count", 0)) > 0
            and (self.catalog._shard_path(item["shard_id"]) / "retired.json").is_file()
        ]
        if not retired and training_vectors is None:
            return {
                "template_sha256": None,
                "migrated_or_validated_shards": 0,
                "deferred": True,
            }
        template_path = self._consolidation_root() / "shared_template.faiss"
        template_meta_path = self._consolidation_root() / "shared_template.json"
        if not self.has_full_corpus_codebook():
            flat_candidates = [
                item for item in manifests
                if item.get("status") == "sealed"
                and int(item.get("record_count", 0)) > 0
                and (self.catalog._shard_path(item["shard_id"]) / "retired.json").is_file()
                and Path(self._index_path(item["shard_id"])).is_file()
            ]
            if training_vectors is None:
                raise RuntimeError(
                    "Full-corpus training vectors were not supplied; refusing partial-shard training."
                )
        template = self._load_or_train_template(
            manifests, training_vectors=training_vectors, training_scope=training_scope,
            whole_corpus=whole_corpus,
        )
        template_sha256 = self._sha256(template_path)
        migrated = 0
        for manifest in manifests:
            shard_id = manifest["shard_id"]
            if manifest.get("status") != "sealed" or int(manifest.get("record_count", 0)) <= 0:
                continue
            retirement_path = self.catalog._shard_path(shard_id) / "retired.json"
            if not retirement_path.is_file():
                continue
            retirement = json.loads(retirement_path.read_text(encoding="utf-8"))
            stage_path = self._stage_path(shard_id)
            self._finish_interrupted_reencode(shard_id)
            stage_meta_path = self._stage_meta_path(shard_id)
            if stage_path.is_file() and stage_meta_path.is_file():
                try:
                    stage_meta = json.loads(
                        stage_meta_path.read_text(encoding="utf-8")
                    )
                    stage_stat = stage_path.stat()
                    already_current = (
                        stage_meta.get("template_sha256") == template_sha256
                        and stage_meta.get("config") == self._faiss_config()
                        and int(stage_meta.get("count", -1))
                            == int(manifest.get("record_count", 0))
                        and stage_meta.get("ids_sha256")
                            == retirement.get("ids_sha256")
                        and int(stage_meta.get("size", -1)) == stage_stat.st_size
                        and int(stage_meta.get("stage_mtime_ns", -1))
                            == stage_stat.st_mtime_ns
                    )
                    if already_current:
                        migrated += 1
                        continue
                except (OSError, ValueError, TypeError):
                    pass
            result = self.stage_retired_shard(
                shard_id,
                retirement_marker=retirement,
                memory_reserve_mib=memory_reserve_mib,
            )
            if result.get("staged") or result.get("reencoded_from_previous_codebook"):
                migrated += 1
        return {
            "template_sha256": template_sha256,
            "migrated_or_validated_shards": migrated,
        }

    def _ivf_ids_digest(self, index) -> str:
        return self._id_digest(self._ivf_ids(index))

    @staticmethod
    def _ivf_ids(index):
        import faiss
        import numpy as np
        ivf = faiss.extract_index_ivf(index)
        ids = []
        for list_no in range(int(ivf.nlist)):
            size = int(ivf.invlists.list_size(list_no))
            if size:
                raw = faiss.rev_swig_ptr(ivf.invlists.get_ids(list_no), size)
                ids.append(np.asarray(raw, dtype=np.int64).copy())
        return np.concatenate(ids) if ids else np.empty(0, dtype=np.int64)

    @_limited_threads
    def stage_retired_shard(
        self, shard_id: str, retirement_marker: Optional[Dict] = None,
        memory_reserve_mib: float = 4096,
    ) -> Dict:
        """Durably stage one retired Flat shard as shared-codebook IVF-PQ.

        The original Flat index is never removed or modified here.
        Safe to call repeatedly after a crash.
        """
        import faiss
        import json
        manifests = self.catalog.list_shards()
        by_id = {m["shard_id"]: m for m in manifests}
        manifest = by_id.get(shard_id)
        if manifest is None or manifest.get("status") != "sealed":
            raise RuntimeError(f"Cannot stage non-sealed shard {shard_id}")
        count = int(manifest.get("record_count", 0))
        if count <= 0:
            raise RuntimeError(f"Cannot stage empty shard {shard_id}")
        retirement_path = self.catalog._shard_path(shard_id) / "retired.json"
        if retirement_marker is None:
            if not retirement_path.is_file():
                raise RuntimeError(f"Cannot stage {shard_id}: retirement marker is missing")
            retirement_marker = json.loads(retirement_path.read_text(encoding="utf-8"))
        expected_ids_hash = retirement_marker.get("ids_sha256")
        if int(retirement_marker.get("record_count", -1)) != count or not expected_ids_hash:
            raise RuntimeError(f"Retirement marker does not match shard {shard_id}")
        # A shard already covered by a checksum-valid published index needs no
        # new stage.
        if (
            self.has_valid_consolidated_index()
            and self._verify_published_integrity()
            and self.is_shard_consolidated(
                shard_id, count=count, ids_sha256=expected_ids_hash
            )
        ):
            return {"shard_id": shard_id, "count": count, "ids_sha256": expected_ids_hash, "published": True}

        root = self._consolidation_root()
        staged = root / "staged"
        staged.mkdir(parents=True, exist_ok=True)
        stage_path = self._stage_path(shard_id)
        meta_path = self._stage_meta_path(shard_id)
        source_path = Path(self._index_path(shard_id))
        cfg = self._faiss_config()

        self.budget.begin(f"stage {shard_id}")
        # Establish the current codebook before accepting any staged shard.
        # On a fresh corpus, leave early retired Flat shards untouched until
        # four are available, so training is not accidentally based on shard 0.
        template_path = self._consolidation_root() / "shared_template.faiss"
        template_meta_path = self._consolidation_root() / "shared_template.json"
        if not (template_path.is_file() and template_meta_path.is_file()):
            flat_candidates = [
                item for item in manifests
                if item.get("status") == "sealed"
                and int(item.get("record_count", 0)) > 0
                and (self.catalog._shard_path(item["shard_id"]) / "retired.json").is_file()
                and Path(self._index_path(item["shard_id"])).is_file()
            ]
            if len(flat_candidates) < 4:
                return {
                    "shard_id": shard_id,
                    "count": count,
                    "ids_sha256": expected_ids_hash,
                    "staged": False,
                    "deferred": True,
                }
        template = self._load_or_train_template(manifests)
        template_path = self._consolidation_root() / "shared_template.faiss"
        template_sha256 = self._sha256(template_path)

        self._finish_interrupted_reencode(shard_id)
        self._quarantine_damaged_stage(shard_id, source_path, retirement_marker)

        # Existing staged files may have been encoded with the old
        # first-shard-only codebook. Upgrade them in place, one shard at a time.
        if stage_path.is_file():
            old_meta = {}
            if meta_path.is_file():
                try:
                    old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except (OSError, ValueError, TypeError):
                    old_meta = {}

            stage_hash = self._sha256(stage_path)
            recorded_stage_hash = old_meta.get("stage_sha256")
            if recorded_stage_hash and recorded_stage_hash != stage_hash:
                raise RuntimeError(
                    f"{shard_id}: existing staged FAISS checksum differs from its metadata"
                )
            current_generation = (
                old_meta.get("template_sha256") == template_sha256
                and old_meta.get("config") == cfg
                and int(old_meta.get("count", -1)) == count
                and old_meta.get("ids_sha256") == expected_ids_hash
                and int(old_meta.get("size", -1)) == stage_path.stat().st_size
                and old_meta.get("stage_sha256") == stage_hash
            )

            check = faiss.read_index(str(stage_path))
            try:
                valid_index = (
                    int(check.ntotal) == count
                    and int(check.d) == self.dim
                    and self._ivf_ids_digest(check) == expected_ids_hash
                )
            finally:
                del check
            if not valid_index:
                raise RuntimeError(
                    f"Existing staged shard failed FAISS/ID validation: {shard_id}"
                )

            if not current_generation:
                self._preflight_memory(float(memory_reserve_mib), shard_id)
                if source_path.is_file():
                    # Prefer the exact Flat source when it still exists.
                    if self._sha256(source_path) != retirement_marker.get("index_sha256"):
                        raise RuntimeError(
                            f"{shard_id}: Flat source checksum changed; retaining both sources"
                        )
                    src, flat, ids = self._read_flat(shard_id)
                    try:
                        if len(ids) != count or self._id_digest(ids) != expected_ids_hash:
                            raise RuntimeError(
                                f"{shard_id}: Flat source IDs/count do not match retirement marker"
                            )
                        dest = faiss.clone_index(template)
                        self._encode_in_batches(flat, ids, dest, count)
                        if (
                            int(dest.ntotal) != count
                            or self._ivf_ids_digest(dest) != expected_ids_hash
                        ):
                            raise RuntimeError(
                                f"{shard_id}: replacement IVF-PQ count/IDs failed validation"
                            )
                        tmp_path = stage_path.with_suffix(stage_path.suffix + ".recode.tmp")
                        faiss.write_index(dest, str(tmp_path))
                        with tmp_path.open("rb+") as handle:
                            os.fsync(handle.fileno())
                        check = faiss.read_index(str(tmp_path))
                        try:
                            if (
                                int(check.ntotal) != count
                                or self._ivf_ids_digest(check) != expected_ids_hash
                            ):
                                raise RuntimeError(
                                    f"{shard_id}: durable replacement stage failed validation"
                                )
                        finally:
                            del check
                        new_hash = self._sha256(tmp_path)
                        new_size = tmp_path.stat().st_size
                        os.replace(tmp_path, stage_path)
                        self._fsync_dir(staged)
                        self._atomic_json(meta_path, {
                            "version": 3, "shard_id": shard_id, "count": count,
                            "ids_sha256": expected_ids_hash,
                            "stage_sha256": new_hash, "size": new_size,
                            "stage_mtime_ns": stage_path.stat().st_mtime_ns,
                            "config": cfg, "template_sha256": template_sha256,
                        })
                    finally:
                        del src, flat, ids
                        if "dest" in locals():
                            del dest
                else:
                    # An earlier release removed the Flat source. Reconstruct
                    # approximate vectors from the old stage and encode them
                    # using the new shared codebook.
                    self._reencode_existing_stage(
                        shard_id, stage_path, template, count,
                        expected_ids_hash, template_sha256, cfg,
                    )

            return {
                "shard_id": shard_id, "count": count,
                "ids_sha256": expected_ids_hash, "staged": True,
            }

        if meta_path.exists():
            raise RuntimeError(
                f"Staged metadata exists but FAISS file is missing for {shard_id}; retaining source"
            )
        if not source_path.is_file():
            raise RuntimeError(
                f"Missing Flat source and valid staged replacement for {shard_id}"
            )
        self._preflight_memory(float(memory_reserve_mib), shard_id)

        # The shared codebook is committed before any stage is derived from it.
        src, flat, ids = self._read_flat(shard_id)
        if len(ids) != count or self._id_digest(ids) != expected_ids_hash:
            raise RuntimeError(f"Flat source IDs/count do not match retirement marker for {shard_id}")
        dest = faiss.clone_index(template)
        try:
            self._encode_in_batches(flat, ids, dest, count)
            if int(dest.ntotal) != count or self._ivf_ids_digest(dest) != expected_ids_hash:
                raise RuntimeError(f"Encoded IVF-PQ count/IDs failed validation for {shard_id}")
            tmp_path = stage_path.with_suffix(stage_path.suffix + ".tmp")
            faiss.write_index(dest, str(tmp_path))
            with tmp_path.open("rb+") as f:
                os.fsync(f.fileno())
            check = faiss.read_index(str(tmp_path))
            try:
                if (int(check.ntotal) != count or int(check.d) != self.dim
                        or self._ivf_ids_digest(check) != expected_ids_hash):
                    raise RuntimeError(f"Durable staged index failed validation for {shard_id}")
            finally:
                del check
            os.replace(tmp_path, stage_path)
            self._fsync_dir(staged)
            meta = {
                "version": 2, "shard_id": shard_id, "count": count,
                "ids_sha256": expected_ids_hash,
                "stage_sha256": self._sha256(stage_path),
                "size": stage_path.stat().st_size,
                "stage_mtime_ns": stage_path.stat().st_mtime_ns,
                "config": cfg,
                "template_sha256": template_sha256,
            }
            self._atomic_json(meta_path, meta)
            # The source must be unchanged, or the stage does not describe it.
            if self._sha256(source_path) != retirement_marker.get("index_sha256"):
                raise RuntimeError(f"Flat source checksum changed during conversion for {shard_id}; retained")
            return {"shard_id": shard_id, "count": count, "ids_sha256": expected_ids_hash, "staged": True}
        finally:
            del src, flat, ids, dest
            try:
                import gc
                gc.collect()
                import ctypes
                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception:
                pass

    def is_shard_consolidated(self, shard_id: str, count: int, ids_sha256: str) -> bool:
        import json
        p = self._stage_meta_path(shard_id)
        stage = self._stage_path(shard_id)
        if p.is_file() and stage.is_file():
            try:
                v = json.loads(p.read_text(encoding="utf-8"))
                if (
                    int(v.get("count", -1)) == int(count)
                    and v.get("ids_sha256") == ids_sha256
                    and int(v.get("size", -1)) == stage.stat().st_size
                    and v.get("stage_sha256") == self._sha256(stage)
                    and v.get("config") == self._faiss_config()
                    and v.get("template_sha256") == self._sha256(
                        self._consolidation_root() / "shared_template.faiss"
                    )
                ):
                    import faiss
                    idx = faiss.read_index(str(stage))
                    try:
                        if (
                            int(idx.ntotal) == int(count)
                            and int(idx.d) == self.dim
                            and self._ivf_ids_digest(idx) == ids_sha256
                        ):
                            return True
                    finally:
                        del idx
            except Exception:
                pass  # fall through to the published index
        final = self._consolidation_root() / "published.json"
        if final.is_file():
            try:
                v = json.loads(final.read_text(encoding="utf-8"))
                item = v.get("shards", {}).get(shard_id, {})
                return (
                    v.get("dataset_id") == self.catalog.dataset_id
                    and int(item.get("count", -1)) == int(count)
                    and item.get("ids_sha256") == ids_sha256
                    and self.has_valid_consolidated_index()
                    and self._verify_published_integrity(v)
                )
            except Exception:
                return False
        return False

    def has_valid_consolidated_index(self) -> bool:
        """Perform cheap structural checks; content hashes are checked separately."""
        import json
        root = self._consolidation_root()
        marker = root / "published.json"
        index = root / "vectors.faiss"
        data = root / "vectors.ivfdata"
        template = root / "shared_template.faiss"
        if not (
            marker.is_file() and index.is_file() and data.is_file()
            and template.is_file()
        ):
            return False
        try:
            v = json.loads(marker.read_text(encoding="utf-8"))
            return (
                v.get("dataset_id") == self.catalog.dataset_id
                and v.get("template_sha256") == self._sha256(template)
                and int(v.get("count", -1)) == self.count()
                and int(v.get("dimension", -1)) == self.dim
                and int(v.get("data_size", -1)) == data.stat().st_size
                and int(v.get("index_size", -1)) == index.stat().st_size
            )
        except Exception:
            return False

    @_limited_threads
    def build_consolidated_index(self, memory_reserve_mib: float = 4096, expected_total_count: Optional[int] = None):
        """Stage compact shared-codebook IVF-PQ shards, then merge once.

        Crash strategy: the final OnDisk merge is disposable until publication;
        if interrupted, replay it from the staged PQ files. Neither the Flat
        sources nor the stages are deleted by building or publishing.
        """
        import faiss
        import numpy as np
        import json
        manifests = self.catalog.list_shards()
        total = sum(int(x.get("record_count", 0)) for x in manifests)
        if expected_total_count is not None and total != int(expected_total_count):
            raise RuntimeError(f"Consolidation count mismatch: {total} != {expected_total_count}")
        if not manifests or any(x.get("status") != "sealed" for x in manifests):
            raise RuntimeError("Consolidation requires every catalog shard sealed")
        if self.has_valid_consolidated_index():
            published = json.loads((self._consolidation_root() / "published.json").read_text())
            if not self._verify_published_integrity(published):
                # Do not discard staged recovery inputs if the published files
                # fail their checksums. Rebuild only when every source stage is
                # still present and has its metadata.
                missing = [
                    m["shard_id"] for m in manifests
                    if int(m.get("record_count", 0)) > 0
                    and not (self._stage_path(m["shard_id"]).is_file()
                             and self._stage_meta_path(m["shard_id"]).is_file())
                ]
                if missing:
                    raise RuntimeError(
                        "Published consolidated files failed SHA-256 validation, "
                        "and staged recovery inputs are missing for: "
                        + ", ".join(missing[:8])
                    )
            else:
                return published

        root = self._consolidation_root()
        root.mkdir(parents=True, exist_ok=True)
        staged = root / "staged"
        staged.mkdir(parents=True, exist_ok=True)
        template = self._load_or_train_template(manifests)
        cfg = self._faiss_config()
        template_sha256 = self._sha256(
            self._consolidation_root() / "shared_template.faiss"
        )
        shard_records = {}

        # Stage each source exactly once. This same operation also runs at
        # shard retirement, so the full-corpus path normally finds all stages
        # already present and only performs final merge/publication here.
        for manifest in manifests:
            sid = manifest["shard_id"]
            count = int(manifest.get("record_count", 0))
            if count <= 0:
                continue
            retirement_path = self.catalog._shard_path(sid) / "retired.json"
            if not retirement_path.is_file():
                raise RuntimeError(f"Cannot consolidate unretired shard {sid}")
            retirement = json.loads(retirement_path.read_text(encoding="utf-8"))
            self.stage_retired_shard(
                sid, retirement_marker=retirement,
                memory_reserve_mib=float(memory_reserve_mib),
            )
            stage_meta = json.loads(
                self._stage_meta_path(sid).read_text(encoding="utf-8")
            )
            if stage_meta.get("template_sha256") != template_sha256:
                raise RuntimeError(
                    f"{sid}: staged shard belongs to a different shared codebook"
                )
            shard_records[sid] = {
                "count": count,
                "ids_sha256": retirement["ids_sha256"],
                "template_sha256": template_sha256,
            }

        if sum(v["count"] for v in shard_records.values()) != total:
            raise RuntimeError("Staged shard total does not equal catalog total")

        # Refuse an impossible merge while the old publication is still intact.
        self.budget.begin("merge")
        largest = max(self._stage_path(sid).stat().st_size for sid in shard_records)
        self.budget.require(largest / (1024 * 1024), "Merging the largest staged shard")

        # Every input now exists, so the old publication may be invalidated:
        # its marker must never validate a partially rebuilt data/index pair.
        # Failing before this point leaves it untouched.
        old_marker = root / "published.json"
        if old_marker.exists():
            old_marker.unlink()
            self._fsync_dir(root)

        # Final merge is deliberately disposable. A crash never requires
        # re-embedding or re-encoding the original Flat sources.
        template_for_final = faiss.clone_index(template)
        final_ivf = faiss.extract_index_ivf(template_for_final)
        data_path = root / "vectors.ivfdata"
        try:
            if data_path.exists(): data_path.unlink()
            on_disk = faiss.OnDiskInvertedLists(final_ivf.nlist, final_ivf.code_size, str(data_path))
            final_ivf.replace_invlists(on_disk, True)
            # The index owns the lists now. Without this, Python frees them a
            # second time and any failure during the merge segfaults.
            on_disk.this.disown()
            merged = 0
            merged_ids = []
            self.budget.begin("merge")
            # Two copies of every ID are held to check the published set.
            self.budget.require(total * 24 / (1024 * 1024), "Verifying the published IDs")
            for manifest in manifests:
                sid = manifest["shard_id"]
                if sid not in shard_records: continue
                staged_path = self._stage_path(sid)
                self.budget.require(staged_path.stat().st_size / (1024 * 1024), f"Merging {sid}")
                # Never mapped: merge_from empties the source lists, and writing to a
                # read-only mapping aborts the process.
                src_idx = faiss.read_index(str(staged_path))
                self.budget.load_modes[f"stage {sid}"] = "memory (consumed by the merge)"
                src_ivf = faiss.extract_index_ivf(src_idx)
                before = int(src_ivf.ntotal)
                if before != shard_records[sid]["count"]:
                    raise RuntimeError(f"Staged IVF count mismatch for {sid}")
                source_ids = self._ivf_ids(src_idx)
                if self._id_digest(source_ids) != shard_records[sid]["ids_sha256"]:
                    raise RuntimeError(f"Staged ID validation failed for {sid}")
                merged_ids.append(source_ids)
                on_disk.merge_from(src_ivf.invlists, 0)
                if int(src_ivf.invlists.compute_ntotal()) != 0:
                    raise RuntimeError(f"FAISS merge did not consume source lists for {sid}")
                merged += before
                del src_idx, src_ivf
            if merged != total:
                raise RuntimeError(f"Merged total mismatch: {merged} != {total}")
            final_ivf.ntotal = merged
            template_for_final.ntotal = merged
            final_ivf.nprobe = cfg["nprobe"]
            # OnDiskInvertedLists is now owned by final_ivf.
            on_disk.this.disown()
            data_fd = os.open(str(data_path), os.O_RDONLY)
            try: os.fsync(data_fd)
            finally: os.close(data_fd)
            final_index = root / "vectors.faiss"
            tmp_index = root / "vectors.faiss.tmp"
            faiss.write_index(template_for_final, str(tmp_index))
            with tmp_index.open("rb+") as f: os.fsync(f.fileno())
            os.replace(tmp_index, final_index)
            self._fsync_dir(root)
            # One metadata-level reopen at publication, not on every query.
            published_check = faiss.read_index(str(final_index))
            if int(published_check.ntotal) != total or int(published_check.d) != self.dim:
                raise RuntimeError("Published FAISS index failed count/dimension verification")
            import numpy as np
            if self._ivf_ids_digest(published_check) != self._id_digest(np.concatenate(merged_ids)):
                raise RuntimeError("Published FAISS index failed ID validation")
            del published_check, merged_ids
        except BaseException:
            # Staged PQ sources are the recovery point. Incomplete final output
            # is removed and can be rebuilt without touching original data.
            try:
                if (root / "vectors.faiss.tmp").exists(): (root / "vectors.faiss.tmp").unlink()
            except OSError: pass
            raise

        # Hash each final file once, after fsync and before committing the marker.
        # These hashes are subsequently checked once per manager instance.
        index_path = root / "vectors.faiss"
        marker = {
            "version": 2, "dataset_id": self.catalog.dataset_id,
            "count": total, "dimension": self.dim,
            "data_size": data_path.stat().st_size,
            "index_size": index_path.stat().st_size,
            "data_sha256": self._sha256(data_path),
            "index_sha256": self._sha256(index_path),
            "template_sha256": template_sha256,
            "shards": shard_records,
        }
        self._atomic_json(root / "published.json", marker)
        # Seed the current manager's integrity cache using the exact committed
        # bytes, avoiding an immediate second full-file read.
        try:
            signature = self._published_file_signature(index_path, data_path)
            self._published_integrity_cache = (
                signature, marker["index_sha256"], marker["data_sha256"]
            )
        except OSError:
            self._published_integrity_cache = None

        return marker

    def _load_consolidated(self):
        if getattr(self, "_consolidated_index", None) is not None:
            return self._consolidated_index
        import faiss
        if not self.has_valid_consolidated_index():
            return None
        if not settings.SKIP_INDEX_INTEGRITY_CHECK and not self._verify_published_integrity():
            raise RuntimeError(
                "Published consolidated FAISS files failed SHA-256 validation "
                "or use an older marker without checksums. Refusing to load them."
            )
        path = self._consolidation_root() / "vectors.faiss"
        self._consolidated_index = faiss.read_index(str(path))
        # The merged inverted lists are on disk and always mapped; SHARD_MMAP cannot change that.
        data = self._consolidation_root() / "vectors.ivfdata"
        self.budget.load_modes["published inverted lists"] = "mmap" if is_mapped(data) else "memory"
        self.budget.write()
        return self._consolidated_index


    # ---------------------------------------------------------
    # Diagnostics
    # ---------------------------------------------------------

    def stats(self) -> Dict:
        with self._lock:
            result = {}

            for shard in self.catalog.list_shards():
                shard_id = shard["shard_id"]
                store = self._stores.get(shard_id)

                result[shard_id] = {
                    "manifest": shard,
                    "loaded": store is not None,
                    "index_path": self._index_path(shard_id),
                    "index": store.stats() if store is not None else None,
                    "index_exists": os.path.isfile(
                        self._index_path(shard_id)
                    ),
                }

            return {
                "dataset_id": self.catalog.dataset_id,
                "dimension": self.dim,
                "loaded_shards": len(self._stores),
                "shards": result,
            }


