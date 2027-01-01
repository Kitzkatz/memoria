"""Generic durable dataset-shard backend.

Coordinates the shard journal, catalog, lifecycle and FAISS indexes for
checkpointed ingestion: write-ahead journal frames, orphan reconciliation
after interrupted commits, shard sealing and verified retirement, and
consolidation once the expected record count is committed.

Extracted from the benchmark-specific adapter so that ordinary ingestion does
not depend on any benchmark code.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Iterator, Optional, Sequence
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from cache.config import settings
from retrieval.dataset_shards.catalog import DatasetShardCatalog
from retrieval.dataset_shards.index_manager import DatasetShardIndexManager
from retrieval.dataset_shards.journal import DatasetShardJournal
from retrieval.dataset_shards.lifecycle import DatasetShardLifecycle


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def merge_reserve_mib():
    """Free memory the rolling shard merge must keep (MEMCLAMP_* settings)."""
    from memclamp import reserve_mib
    return reserve_mib(settings, adapter="shards")


def full_sha256_file(path, chunk_size=1024 * 1024):
    """Hash every compressed source byte; used for full source identity."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def shard_root(cache_dir):
    configured = Path(str(getattr(settings, "DATASET_SHARD_ROOT", "dataset_shards")))
    if not configured.is_absolute():
        configured = Path(cache_dir) / configured
    return configured.resolve()


def shard_dataset_id(dataset, corpus_path, fingerprint, shard_size):
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(dataset)).strip("_.-") or "dataset"
    identity = "\0".join((
        str(Path(corpus_path).resolve()),
        str(fingerprint),
        str(int(shard_size)),
    )).encode("utf-8")
    return f"{slug[:32]}_{hashlib.sha256(identity).hexdigest()[:16]}"


@dataclass(frozen=True)
class CodebookSource:
    """One ordered input of the corpus used to sample codebook training vectors.

    ``count`` is the exact number of records ``iter_texts`` yields. The count is
    what makes the sample deterministic: row positions are chosen from it, and
    the pass fails loudly when the stream disagrees with it.
    """

    count: int
    iter_texts: Callable[[], Iterator[str]]
    label: str = ""


class DatasetShardBackend:
    RETIREMENT_FILENAME = "retired.json"

    @staticmethod
    def _sha256_file(path, chunk_size=1024 * 1024):
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            while True:
                chunk = handle.read(chunk_size)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _ids_digest(ids):
        values = np.sort(np.asarray(ids, dtype=np.int64).reshape(-1))
        return hashlib.sha256(values.astype("<i8", copy=False).tobytes()).hexdigest()

    def _retirement_path(self, shard_id):
        return self.catalog._shard_path(shard_id) / self.RETIREMENT_FILENAME

    def _load_retirement(self, shard_id):
        path = self._retirement_path(shard_id)
        if not path.is_file():
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Invalid retirement marker for {shard_id}: {exc}") from exc
        if not isinstance(value, dict) or value.get("marker_version") != 1:
            raise RuntimeError(f"Unsupported retirement marker for {shard_id}")
        if value.get("shard_id") != shard_id:
            raise RuntimeError(f"Retirement marker shard mismatch for {shard_id}")
        if value.get("source_fingerprint") != self.source_fingerprint:
            raise RuntimeError(f"Retirement marker source fingerprint mismatch for {shard_id}")
        if int(value.get("dimension", -1)) != self.dimension:
            raise RuntimeError(f"Retirement marker dimension mismatch for {shard_id}")
        return value

    def _verify_retired_shard(self, manifest, marker=None):
        shard_id = manifest["shard_id"]
        marker = marker or self._load_retirement(shard_id)
        if marker is None:
            return False
        count = int(manifest.get("record_count", 0))
        if manifest.get("status") != "sealed" or count <= 0:
            raise RuntimeError(f"Retired shard {shard_id} is not a nonempty sealed shard")
        if int(marker.get("record_count", -1)) != count:
            raise RuntimeError(f"Retirement record count mismatch for {shard_id}")
        start = int(marker.get("start_offset", -1))
        end = int(marker.get("end_offset", -1))
        if start < 0 or end - start != count:
            raise RuntimeError(f"Retirement source range is invalid for {shard_id}")
        index_path = self.catalog._shard_path(shard_id) / self.manager.index_filename
        if not index_path.is_file():
            absorbed = getattr(self.manager, "is_shard_consolidated", None)
            if callable(absorbed) and absorbed(
                shard_id, count=count, ids_sha256=marker.get("ids_sha256")
            ):
                return marker
            raise RuntimeError(
                f"Retired FAISS index is missing for {shard_id} and no durable "
                "rolling-consolidation checkpoint proves it was absorbed"
            )
        skip = settings.SKIP_INDEX_INTEGRITY_CHECK      # counts below are still enforced
        if not skip and self._sha256_file(index_path) != marker.get("index_sha256"):
            raise RuntimeError(f"Retired FAISS index checksum mismatch for {shard_id}")
        store = self.manager.open_shard(shard_id)
        try:
            stats = store.stats()
            total = int(stats.get("total", 0))
            buffered = int(stats.get("train_buffer_size", 0))
            ids_method = getattr(store, "ids", None)
            if not callable(ids_method):
                raise RuntimeError("VectorStore.ids() is required to verify retired shards")
            actual_ids = np.asarray(ids_method(), dtype=np.int64).reshape(-1)
            if total != count or buffered != 0 or len(actual_ids) != count:
                raise RuntimeError(
                    f"Retired shard {shard_id} count mismatch: index={total}, "
                    f"buffer={buffered}, ids={len(actual_ids)}, expected={count}"
                )
            if not skip and self._ids_digest(actual_ids) != marker.get("ids_sha256"):
                raise RuntimeError(f"Retired FAISS ID checksum mismatch for {shard_id}")
        finally:
            self.manager.close_shard(shard_id, save=False)
        return marker

    @staticmethod
    def _auto_cleanup_enabled():
        # Required confirmation means every deletion is authorised by hand (shard-cleanup).
        return bool(getattr(settings, "SHARD_DELETION_ENABLED", False)
                    and getattr(settings, "SHARD_AUTO_CLEANUP", False)
                    and not getattr(settings, "SHARD_CLEANUP_CONFIRMATION", True))

    def _auto_cleanup(self):
        """After publication: remove redundant files only, never Flat sources."""
        if not self._auto_cleanup_enabled():
            return
        from retrieval.dataset_shards import cleanup
        removed = cleanup.apply_cleanup(self, cleanup.plan_cleanup(self), reason="automatic")
        if removed:
            print(f"[shards] Automatic cleanup removed {removed} redundant file(s).", flush=True)

    def _release_journal(self, shard_id):
        """Remove a just-verified shard's journal if automatic cleanup is allowed."""
        journal_path = self.catalog._shard_path(shard_id) / self.journal.filename
        if self._auto_cleanup_enabled() and journal_path.exists():
            journal_path.unlink()
            self._fsync_directory(journal_path.parent)
        self.journal.forget(shard_id)

    def _retire_shard(self, db, ledger_dataset_id, shard_id):
        manifest = self.catalog.get_shard(shard_id)
        if manifest is None or manifest.get("status") != "sealed":
            raise RuntimeError(f"Cannot retire unsealed shard {shard_id}")
        existing = self._load_retirement(shard_id)
        if existing is not None:
            self._verify_retired_shard(manifest, existing)
            self._release_journal(shard_id)
            if self.enable_consolidation:
                self.manager.stage_retired_shard(
                    shard_id, existing,
                    memory_reserve_mib=merge_reserve_mib(),
                )
            return existing

        frames = sorted(
            [f for f in self.journal.list_frames() if f.shard_id == shard_id],
            key=lambda f: int(f.start_offset),
        )
        if not frames:
            raise RuntimeError(f"Cannot retire {shard_id}: embedding journal is missing")
        cursor = int(frames[0].start_offset)
        start_offset = cursor
        expected_ids = []
        for frame in frames:
            if int(frame.start_offset) != cursor:
                raise RuntimeError(f"Journal gap/overlap while retiring {shard_id}")

            # list_frames() has already parsed the durable frame header/metadata.
            # Do not call read_frame() here: that would reread and checksum every
            # embedding payload immediately before deleting the journal. The
            # payloads have already been applied to FAISS during ingestion; the
            # persisted FAISS index is independently checked below by count,
            # exact ID-set digest, and file checksum.
            metadata = frame.metadata
            if metadata.get("source_fingerprint") != self.source_fingerprint:
                raise RuntimeError(f"Journal fingerprint mismatch while retiring {shard_id}")
            source_ids = metadata.get("source_ids")
            if not isinstance(source_ids, list) or len(source_ids) != int(frame.record_count):
                raise RuntimeError(f"Invalid source IDs while retiring {shard_id}")

            mapping = self._lookup_source_ids(
                db, ledger_dataset_id, [str(x) for x in source_ids]
            )
            if len(mapping) != int(frame.record_count):
                raise RuntimeError(f"SQLite ledger is incomplete while retiring {shard_id}")
            expected_ids.extend(mapping[str(source_id)] for source_id in source_ids)
            cursor = int(frame.end_offset)
        if len(expected_ids) != int(manifest["record_count"]):
            raise RuntimeError(f"Journal count does not match sealed shard {shard_id}")

        store = self.manager.open_shard(shard_id)
        try:
            finalize = getattr(store, "finalize_training", None)
            if callable(finalize):
                result = finalize(force_flat_fallback=True)
                if result is False:
                    raise RuntimeError(f"FAISS training finalization failed for {shard_id}")
            if not store.save():
                raise RuntimeError(
                    f"Could not persist FAISS shard {shard_id}: {store.last_save_error}"
                )
            stats = store.stats()
            ids_method = getattr(store, "ids", None)
            if not callable(ids_method):
                raise RuntimeError("VectorStore.ids() is required before journal retirement")
            actual_ids = np.asarray(ids_method(), dtype=np.int64).reshape(-1)
            count = int(manifest["record_count"])
            expected_ids_digest = self._ids_digest(expected_ids)
            actual_ids_digest = self._ids_digest(actual_ids)
            if (
                int(stats.get("total", 0)) != count
                or int(stats.get("train_buffer_size", 0)) != 0
                or len(actual_ids) != count
                or actual_ids_digest != expected_ids_digest
            ):
                raise RuntimeError(f"FAISS/SQLite ID verification failed for {shard_id}")
        finally:
            self.manager.close_shard(shard_id, save=False)

        index_path = self.catalog._shard_path(shard_id) / self.manager.index_filename
        marker = {
            "marker_version": 1,
            "shard_id": shard_id,
            "record_count": int(manifest["record_count"]),
            "start_offset": start_offset,
            "end_offset": cursor,
            "dimension": self.dimension,
            "source_fingerprint": self.source_fingerprint,
            "ids_sha256": expected_ids_digest,
            "index_sha256": self._sha256_file(index_path),
            "retired_at": utc_now(),
        }
        marker_path = self._retirement_path(shard_id)
        tmp_path = marker_path.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(marker, handle, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, marker_path)
        self._fsync_directory(marker_path.parent)

        self._release_journal(shard_id)
        if self.enable_consolidation:
            self.manager.stage_retired_shard(
                shard_id, marker,
                memory_reserve_mib=merge_reserve_mib(),
            )
        return marker

    @staticmethod
    def _fsync_directory(path):
        try:
            fd = os.open(str(path), os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass

    def retired_shards(self):
        retired = []
        for manifest in self.catalog.list_shards():
            marker = self._load_retirement(manifest["shard_id"])
            if marker is not None:
                self._verify_retired_shard(manifest, marker)
                retired.append((manifest, marker))
        return retired
    """Persistence/recovery coordinator over physical dataset shards."""

    def __init__(
        self,
        root,
        dataset_id,
        shard_size,
        dimension,
        source_fingerprint_value,
        expected_total_count=None,
        enable_consolidation=False,
    ):
        self.catalog = DatasetShardCatalog(
            root=root,
            dataset_id=dataset_id,
            shard_size=int(shard_size),
        )
        self.catalog.initialize()
        self.lifecycle = DatasetShardLifecycle(self.catalog)
        self.manager = DatasetShardIndexManager(
            self.catalog,
            dim=int(dimension),
        )
        self.journal = DatasetShardJournal(self.catalog)
        self.dimension = int(dimension)
        self.source_fingerprint = str(source_fingerprint_value)
        self.expected_total_count = (
            None if expected_total_count is None else int(expected_total_count)
        )
        self.enable_consolidation = bool(enable_consolidation)
        if self.expected_total_count is not None and self.expected_total_count <= 0:
            raise ValueError("expected_total_count must be positive")

    def ensure_active_shard(self, record_count=1):
        manifest = self.catalog.get_active_shard()
        if manifest is None:
            manifest = self.catalog.allocate_shard()
        remaining = int(manifest["target_size"]) - int(manifest["record_count"])
        if record_count > remaining:
            raise RuntimeError(
                f"Batch of {record_count} records exceeds remaining "
                f"capacity {remaining} in {manifest['shard_id']}"
            )
        return manifest

    def next_batch_limit(
        self,
        requested,
        pending_shard_id=None,
        pending_count=0,
    ):
        manifest = self.ensure_active_shard(1)
        remaining = int(manifest["target_size"]) - int(manifest["record_count"])
        if pending_shard_id == manifest["shard_id"]:
            remaining -= int(pending_count)
        if remaining <= 0:
            # The pending batch will seal this shard; the next batch belongs
            # to a fresh shard after that transaction is finalized.
            remaining = self.catalog.shard_size
        return max(1, min(int(requested), remaining))

    def find_batch(self, shard_id, start_offset, source_ids):
        return self.journal.find_batch(
            shard_id,
            start_offset,
            source_ids,
            source_fingerprint=self.source_fingerprint,
        )

    def find_batch_any(self, start_offset, source_ids):
        found = None
        for manifest in self.catalog.list_shards():
            result = self.find_batch(
                manifest["shard_id"], start_offset, source_ids
            )
            if result is not None:
                if found is not None:
                    raise RuntimeError(
                        f"Duplicate journal frames at source offset {start_offset}"
                    )
                frame, vectors = result
                found = (frame.shard_id, frame, vectors)
        return found

    def append_batch(self, shard_id, start_offset, source_ids, vectors):
        return self.journal.append_batch(
            shard_id,
            start_offset,
            source_ids,
            vectors,
            source_fingerprint=self.source_fingerprint,
        )

    def commit_batch(self, shard_id, start_offset, record_count, db=None, ledger_dataset_id=None):
        manifest = self.lifecycle.commit_shard(
            shard_id,
            f"offset:{int(start_offset):012d}",
            int(record_count),
        )
        if manifest.get("status") == "sealed":
            if db is None or not ledger_dataset_id:
                raise RuntimeError("Sealed shards require SQLite verification before retirement")
            self._retire_shard(db, ledger_dataset_id, shard_id)
        else:
            self._persist_on_schedule(shard_id)
        return manifest

    def _persist_on_schedule(self, shard_id) -> bool:
        """Rewrite the open shard's FAISS file only when enough is unsaved (doubling schedule).

        Rewriting the whole index after every batch costs O(shard size) per batch -- quadratic overall, and the
        dominant ingestion cost beyond ~100k vectors when measured. The journal already makes every committed batch
        recoverable, so the index file only needs to be refreshed often enough to bound recovery work: save when the
        unsaved bytes reach max(DATASET_SHARD_PERSIST_MIN_MIB, bytes already saved). Total bytes written stay within
        ~2x the final index, and a crash leaves at most about half of the active shard to rebuild from the journal.
        Sealing, retirement, finalization and cancellation always persist regardless of this schedule.
        """
        store = self.manager.open_shard(shard_id)
        unsaved = getattr(store, "pending", None)
        if unsaved is None:
            return False
        min_bytes = int(getattr(settings, "DATASET_SHARD_PERSIST_MIN_MIB", 64)) * 1024 * 1024
        record_count = int(self.catalog.get_shard(shard_id).get("record_count", 0))
        bytes_per_vector = self.dimension * 4
        saved = max(0, record_count - int(unsaved))
        if min_bytes > 0 and int(unsaved) * bytes_per_vector < max(min_bytes, saved * bytes_per_vector):
            return False
        if not store.save():
            raise RuntimeError(f"Could not persist FAISS shard {shard_id}: {store.last_save_error}")
        return True

    @staticmethod
    def _lookup_source_ids(db, ledger_dataset_id, source_ids):
        found = {}
        with db.lock:
            # Stay below SQLite's common 999-variable limit while reducing
            # per-query overhead for 500K-record shard retirement.
            lookup_batch_size = 900
            for start in range(0, len(source_ids), lookup_batch_size):
                batch = source_ids[start:start + lookup_batch_size]
                if not batch:
                    continue
                placeholders = ",".join("?" for _ in batch)
                rows = db.conn.execute(
                    f"""
                    SELECT source_id, memory_id
                    FROM ingestion_documents
                    WHERE dataset_id=? AND source_id IN ({placeholders})
                    """,
                    [ledger_dataset_id] + list(batch),
                ).fetchall()
                for row in rows:
                    found[str(row["source_id"])] = int(row["memory_id"])
        return found

    def migrate_legacy_index(
        self,
        db,
        ledger_dataset_id,
        committed_records,
        legacy_vector_store,
        legacy_embedder=None,
        batch_size=1000,
        start_offset=0,
    ):
        """One-time migration from the former monolithic legacy.faiss index."""
        if legacy_vector_store is None and legacy_embedder is None:
            raise RuntimeError(
                "This cache has committed SQLite checkpoints but no embedding "
                "journal. Neither a legacy FAISS index nor an embedder is "
                "available to migrate the committed vectors. Restore the "
                "legacy index or use --rebuild-cache."
            )

        with db.lock:
            cursor = db.conn.execute(
                """
                SELECT source_id, memory_id
                FROM ingestion_documents
                WHERE dataset_id=?
                ORDER BY rowid
                LIMIT ? OFFSET ?
                """,
                (
                    ledger_dataset_id,
                    max(0, int(committed_records) - int(start_offset)),
                    int(start_offset),
                ),
            )

        offset = int(start_offset)
        pending_sources = []
        pending_ids = []
        try:
            while True:
                with db.lock:
                    rows = cursor.fetchmany(max(1, int(batch_size)))
                if not rows:
                    break
                for row in rows:
                    pending_sources.append(str(row["source_id"]))
                    pending_ids.append(int(row["memory_id"]))
                    if len(pending_sources) >= self.next_batch_limit(batch_size):
                        self._migrate_legacy_batch(
                            db, ledger_dataset_id, legacy_vector_store, legacy_embedder,
                            pending_sources, pending_ids, offset,
                        )
                        offset += len(pending_sources)
                        pending_sources = []
                        pending_ids = []

            if pending_sources:
                self._migrate_legacy_batch(
                    db, ledger_dataset_id, legacy_vector_store, legacy_embedder,
                    pending_sources, pending_ids, offset,
                )
                offset += len(pending_sources)
        finally:
            with db.lock:
                cursor.close()

        if offset != int(committed_records):
            raise RuntimeError(
                "Legacy source ledger count does not match checkpoint: "
                f"{offset} != {committed_records}"
            )
        self.finalize_indexes()

    def _migrate_legacy_batch(
        self,
        db,
        ledger_dataset_id,
        legacy_vector_store,
        legacy_embedder,
        source_ids,
        memory_ids,
        offset,
    ):
        shard = self.ensure_active_shard(len(source_ids))
        vectors = None

        if legacy_vector_store is not None:
            try:
                vectors_by_id = legacy_vector_store.fetch_many(memory_ids)
                candidate_vectors = [
                    vectors_by_id.get(memory_id) for memory_id in memory_ids
                ]
                if all(vector is not None for vector in candidate_vectors):
                    vectors = candidate_vectors
            except Exception:
                vectors = None

        if vectors is None:
            if legacy_embedder is None:
                raise RuntimeError(
                    "Legacy FAISS could not reconstruct a committed batch and "
                    "no embedder is available to regenerate it."
                )
            memories = db.fetch_many(memory_ids)
            missing = [memory_id for memory_id in memory_ids if memory_id not in memories]
            if missing:
                raise RuntimeError(
                    "Committed source ledger references missing memories: "
                    f"{missing[:10]}"
                )
            texts = [
                memories[memory_id].get("normalized_text")
                or memories[memory_id].get("text", "")
                for memory_id in memory_ids
            ]
            embed_many_array = getattr(legacy_embedder, "embed_many_array", None)
            if callable(embed_many_array):
                vectors = embed_many_array(texts)
            else:
                vectors = legacy_embedder.embed_many(texts)

        matrix = np.asarray(vectors, dtype=np.float32)
        if (
            matrix.ndim != 2
            or matrix.shape[0] != len(source_ids)
            or matrix.shape[1] != self.dimension
            or not np.isfinite(matrix).all()
        ):
            raise RuntimeError(
                "Legacy migration produced an invalid embedding matrix: "
                f"shape={matrix.shape}, expected=({len(source_ids)}, {self.dimension})"
            )
        matrix = np.ascontiguousarray(matrix, dtype=np.float32)
        shard_id = shard["shard_id"]
        self.append_batch(shard_id, offset, source_ids, matrix)
        self.manager.store(
            shard_id,
            np.asarray(memory_ids, dtype=np.int64),
            matrix,
            persist=False,
        )
        self.commit_batch(shard_id, offset, len(source_ids), db, ledger_dataset_id)

    def _rebuild_shard_from_journal(self, db, ledger_dataset_id, shard_id, frames):
        """Recreate a shard's FAISS index from its (checksummed) journal frames."""
        store = self.manager.open_shard(shard_id)
        store.reset_and_delete()
        for frame in frames:
            metadata, vectors = self.journal.read_frame(frame)
            mapping = self._lookup_source_ids(db, ledger_dataset_id, metadata["source_ids"])
            ids = [mapping[source_id] for source_id in metadata["source_ids"]]
            store.store_many(np.asarray(ids, dtype=np.int64), vectors, persist=False)
        if not store.save():
            raise RuntimeError(
                f"Could not persist rebuilt FAISS shard {shard_id}: {store.last_save_error}"
            )

    def complete_pending_retirements(self, db, ledger_dataset_id, committed_records):
        """Finish retirement of shards that were sealed but not retired when a run stopped.

        A crash between sealing a shard and writing its retirement marker (or recovery
        itself sealing a shard from the journal) leaves a *sealed, unretired* shard.  Left
        alone it blocks later recovery (a retired shard after an unretired one looks like a
        coverage gap) and keeps its journal forever.  Retirement is the existing
        verify-before-delete path (journal vs SQLite ledger vs FAISS id digest and checksum):
        nothing is removed unless the shard is proven intact, and a stale index is rebuilt
        from the journal first.  Shards whose records are not all committed are left to the
        normal reconcile logic.  Returns the shard ids that were retired.
        """
        committed_records = int(committed_records)
        retired_now = []
        for manifest in sorted(self.catalog.list_shards(), key=lambda m: m["shard_id"]):
            shard_id = manifest["shard_id"]
            if manifest.get("status") != "sealed" or int(manifest.get("record_count", 0)) <= 0:
                continue
            if self._load_retirement(shard_id) is not None:
                continue
            frames = sorted(
                (f for f in self.journal.list_frames() if f.shard_id == shard_id),
                key=lambda f: int(f.start_offset),
            )
            if not frames:
                raise RuntimeError(
                    f"Sealed shard {shard_id} has no retirement marker and no embedding journal, "
                    "so it cannot be verified automatically. Nothing was deleted; run "
                    "`memory ingest-verify --deep` and keep its output."
                )
            if max(int(f.end_offset) for f in frames) > committed_records:
                continue
            try:
                self._retire_shard(db, ledger_dataset_id, shard_id)
            except RuntimeError as exc:
                if not any(word in str(exc) for word in ("FAISS", "persist", "training")):
                    raise
                self._rebuild_shard_from_journal(db, ledger_dataset_id, shard_id, frames)
                self._retire_shard(db, ledger_dataset_id, shard_id)
            retired_now.append(shard_id)
        return retired_now

    def reconcile(
        self,
        db,
        ledger_dataset_id,
        committed_records,
        legacy_vector_store=None,
        legacy_embedder=None,
    ):
        """Reconcile journal frames, SQLite source ledger, and FAISS indexes."""
        committed_records = int(committed_records)
        # Shards stranded by an earlier interruption must be retired before the coverage check.
        self.complete_pending_retirements(db, ledger_dataset_id, committed_records)
        frames = sorted(
            self.journal.list_frames(),
            key=lambda frame: (int(frame.start_offset), str(frame.shard_id)),
        )
        retired = self.retired_shards()
        retired_by_shard = {m["shard_id"]: marker for m, marker in retired}
        retired_ranges = sorted(
            (int(marker["start_offset"]), int(marker["end_offset"]), m["shard_id"])
            for m, marker in retired
        )
        retired_cursor = 0
        for start, end, shard_id in retired_ranges:
            if start != retired_cursor:
                raise RuntimeError(
                    f"Retired shard source coverage gap/overlap at {start}; expected {retired_cursor}"
                )
            retired_cursor = end
        if retired_cursor > committed_records:
            raise RuntimeError("Retired shard coverage exceeds SQLite checkpoint")

        if not frames and committed_records and retired_cursor == 0:
            self.migrate_legacy_index(
                db,
                ledger_dataset_id,
                committed_records,
                legacy_vector_store,
                legacy_embedder=legacy_embedder,
            )
            frames = self.journal.list_frames()

        committed_frames = []
        expected_by_shard = defaultdict(int)
        expected_ids_by_shard = defaultdict(list)
        orphan = None
        cursor = retired_cursor

        for frame in frames:
            metadata = frame.metadata
            if metadata.get("source_fingerprint") != self.source_fingerprint:
                raise RuntimeError(
                    f"Embedding journal source fingerprint mismatch in {frame.shard_id}"
                )
            if frame.dimension != self.dimension:
                raise RuntimeError(
                    f"Embedding journal dimension mismatch in {frame.shard_id}"
                )

            source_ids = metadata.get("source_ids")
            if (
                not isinstance(source_ids, list)
                or len(source_ids) != int(frame.record_count)
                or len({str(source_id) for source_id in source_ids}) != len(source_ids)
            ):
                raise RuntimeError(
                    f"Invalid source ID list in embedding journal frame {frame.shard_id}"
                )
            source_ids = [str(source_id) for source_id in source_ids]
            mapping = self._lookup_source_ids(db, ledger_dataset_id, source_ids)

            if len(mapping) == frame.record_count:
                if frame.start_offset != cursor:
                    raise RuntimeError(
                        "Committed embedding journal has a gap or overlap at "
                        f"offset {frame.start_offset}; expected {cursor}"
                    )
                if frame.end_offset > committed_records:
                    raise RuntimeError(
                        "Source ledger is ahead of its SQLite checkpoint: "
                        f"{frame.end_offset} > {committed_records}"
                    )
                cursor = frame.end_offset
                committed_frames.append(frame)
                expected_by_shard[frame.shard_id] += frame.record_count
                expected_ids_by_shard[frame.shard_id].extend(
                    mapping[source_id] for source_id in source_ids
                )
                self.lifecycle.commit_shard(
                    frame.shard_id,
                    f"offset:{frame.start_offset:012d}",
                    frame.record_count,
                )
            elif not mapping:
                if frame.start_offset < committed_records:
                    raise RuntimeError(
                        "Committed checkpoint is missing source-ledger rows "
                        f"for journal offset {frame.start_offset}"
                    )
                if frame.start_offset != committed_records or orphan is not None:
                    raise RuntimeError(
                        "Unexpected uncommitted embedding journal frame at "
                        f"offset {frame.start_offset}; checkpoint={committed_records}"
                    )
                orphan = frame
            else:
                raise RuntimeError(
                    "Partial source-ledger commit detected for journal frame "
                    f"at offset {frame.start_offset}"
                )

        if cursor < committed_records and (
            legacy_vector_store is not None or legacy_embedder is not None
        ):
            # A one-time migration from the old monolithic index may itself
            # have been interrupted. Continue after the last journaled source
            # record rather than duplicating earlier shard vectors.
            self.migrate_legacy_index(
                db,
                ledger_dataset_id,
                committed_records,
                legacy_vector_store,
                legacy_embedder=legacy_embedder,
                start_offset=cursor,
            )
            return self.reconcile(
                db,
                ledger_dataset_id,
                committed_records,
                legacy_vector_store=None,
                legacy_embedder=None,
            )

        if cursor != committed_records:
            raise RuntimeError(
                "SQLite checkpoint has no matching durable embedding journal "
                f"coverage: journal={cursor}, checkpoint={committed_records}"
            )

        committed_by_shard = defaultdict(list)
        for frame in committed_frames:
            committed_by_shard[frame.shard_id].append(frame)

        for manifest in self.catalog.list_shards():
            shard_id = manifest["shard_id"]
            if shard_id in retired_by_shard:
                continue
            expected = expected_by_shard.get(shard_id, 0)
            store = self.manager.open_shard(shard_id)
            stats = store.stats()
            actual = int(stats.get("total", 0)) + int(
                stats.get("train_buffer_size", 0)
            )
            expected_ids = expected_ids_by_shard.get(shard_id, [])
            ids_method = getattr(store, "ids", None)
            actual_ids = ids_method() if callable(ids_method) else None
            ids_match = (
                actual_ids is None
                or (
                    len(actual_ids) == len(expected_ids)
                    and set(actual_ids) == set(expected_ids)
                )
            )

            if actual != expected or not ids_match:
                self._rebuild_shard_from_journal(
                    db, ledger_dataset_id, shard_id, committed_by_shard.get(shard_id, [])
                )

            self.manager.close_shard(shard_id, save=False)

        # Recovery may itself have sealed a shard (its last batch committed before the crash).
        self.complete_pending_retirements(db, ledger_dataset_id, committed_records)
        return orphan

    def seal_and_retire_active(self, db, ledger_dataset_id):
        manifest = self.catalog.get_active_shard()
        if manifest is None:
            return
        if int(manifest.get("record_count", 0)) <= 0:
            return
        shard_id = manifest["shard_id"]
        self.lifecycle.seal_shard(shard_id)
        self._retire_shard(db, ledger_dataset_id, shard_id)


    def prepare_shared_codebook(
        self,
        embedder=None,
        sources: Optional[Sequence[CodebookSource]] = None,
        embed_batch_size: int = 4,
        sample_size: int = None,
        training_scope: str = "all_sources",
    ):
        """Train the shared IVF-PQ codebook from a deterministic sample.

        The sample spans every source in order: source ``i`` contributes
        ``floor(sample_size * (i + 1) / n) - floor(sample_size * i / n)`` vectors
        taken at evenly spaced row positions, so the same corpus always yields
        the same training set. The pass is streaming; nothing is written to disk
        and no shard data is modified. When a validated codebook already exists
        the sample is skipped and retired-shard conversion resumes.
        """
        if not self.enable_consolidation:
            return None
        reserve_mib = merge_reserve_mib()
        if sample_size is None:
            sample_size = int(getattr(settings, "SHARD_CODEBOOK_SAMPLE_SIZE", 1_000_000))
        if self.manager.has_full_corpus_codebook(sample_size):
            print(
                "[shards] Full-corpus IVF-PQ codebook already validated; "
                "resuming retired-shard conversion.", flush=True,
            )
            result = self.manager.prepare_shared_codebook(memory_reserve_mib=reserve_mib)
        else:
            if embedder is None or not sources:
                raise RuntimeError(
                    "Full-corpus codebook training requires the embedder and every source."
                )
            n_sources = len(sources)
            declared_total = sum(int(src.count) for src in sources)
            if self.expected_total_count is not None and declared_total != self.expected_total_count:
                raise RuntimeError(
                    f"Codebook sources declare {declared_total:,} records but the "
                    f"expected corpus size is {self.expected_total_count:,}."
                )
            target_sample_count = min(int(sample_size), declared_total)
            if target_sample_count <= 0:
                raise RuntimeError("Codebook training needs at least one record.")
            # Fail before the embedding pass if this sample could never train.
            check = getattr(self.manager, "check_sample_size", None)
            if callable(check):
                check(target_sample_count)
            print(
                f"[shards] Building a deterministic {target_sample_count:,}-vector training "
                f"sample across {n_sources} source(s). This is a streaming pass; "
                "no source is decompressed to disk.", flush=True,
            )
            self.manager._preflight_memory(reserve_mib, "full-corpus training sample")
            budget = getattr(self.manager, "budget", None)
            if budget is not None:
                # The sample plus the copy that training makes of it.
                budget.begin("training sample")
                budget.require(2 * target_sample_count * self.dimension * 4 / (1024 * 1024),
                               f"A {target_sample_count:,}-vector codebook sample")
            sample = np.empty((target_sample_count, self.dimension), dtype=np.float32)
            written = 0
            total_seen = 0
            batch_texts = []
            embed_fn = getattr(embedder, "embed_many_array", None)
            if not callable(embed_fn):
                embed_fn = embedder.embed_many

            def flush_sample_batch():
                nonlocal written, batch_texts
                if not batch_texts:
                    return
                vectors = np.asarray(
                    embed_fn(batch_texts, batch_size=embed_batch_size), dtype=np.float32
                )
                if vectors.ndim != 2 or vectors.shape != (len(batch_texts), self.dimension):
                    raise RuntimeError(
                        f"Training embedder returned {vectors.shape}; expected "
                        f"({len(batch_texts)}, {self.dimension})."
                    )
                sample[written:written + len(vectors)] = vectors
                written += len(vectors)
                batch_texts = []

            for source_number, source in enumerate(sources):
                expected_rows = int(source.count)
                cumulative_before = (target_sample_count * source_number) // n_sources
                cumulative_after = (target_sample_count * (source_number + 1)) // n_sources
                take = min(cumulative_after - cumulative_before, expected_rows)
                if take > 0:
                    positions = np.floor(
                        (np.arange(take, dtype=np.float64) + 0.5) * expected_rows / take
                    ).astype(np.int64)
                    wanted = set(int(x) for x in positions)
                else:
                    wanted = set()
                seen = 0
                selected = 0
                for text in source.iter_texts():
                    if seen in wanted:
                        batch_texts.append(text)
                        selected += 1
                        if len(batch_texts) >= 512:
                            flush_sample_batch()
                    seen += 1
                flush_sample_batch()
                if seen != expected_rows or selected != take:
                    name = source.label or f"source {source_number:02d}"
                    raise RuntimeError(
                        f"{name} yielded {seen:,} records and {selected:,} samples; "
                        f"expected {expected_rows:,} and {take:,}. "
                        "No existing shard data has been modified."
                    )
                total_seen += seen
                print(
                    f"[shards] Training sample: source {source_number + 1:02d}/{n_sources} "
                    f"| {written:,}/{target_sample_count:,} vectors embedded.",
                    flush=True,
                )
            if written != target_sample_count or total_seen != declared_total:
                raise RuntimeError(
                    f"Full-corpus sample validation failed: {written:,} vectors, "
                    f"{total_seen:,} records."
                )
            result = self.manager.prepare_shared_codebook(
                memory_reserve_mib=reserve_mib,
                training_vectors=sample,
                training_scope=training_scope,
                whole_corpus=target_sample_count == declared_total,
            )
            del sample

        print(
            "[shards] Full-corpus shared codebook ready; "
            f"{int(result.get('migrated_or_validated_shards', 0)):,} "
            "retired shards migrated/validated.", flush=True,
        )
        return result

    def declare_complete(self, total: int) -> int:
        """Record that the source ended naturally after ``total`` committed records.

        Consolidation only runs once the committed count equals the expected total.  When no
        total was declared up front, the verified end-of-source count becomes the expected
        total.  When one was declared, a different count is an error: the source is shorter or
        longer than promised, so the dataset must not be finalized as if it were whole.
        """
        total = int(total)
        if self.expected_total_count is None:
            self.expected_total_count = total
        elif total != int(self.expected_total_count):
            raise RuntimeError(
                f"The source ended after {total:,} records but {int(self.expected_total_count):,} were expected. "
                "Nothing was finalized or deleted; the committed records are intact and the ingestion stays "
                "partial. Check the source or the --expected-records value."
            )
        return total

    def finalize_indexes(self):
        # Retired shards are immutable: rewriting their FAISS files would
        # invalidate the retirement checksum. Only persist/finalize live shards.
        for manifest in self.catalog.list_shards():
            shard_id = manifest["shard_id"]
            retirement = self._load_retirement(shard_id)
            if retirement is not None:
                self._verify_retired_shard(manifest, retirement)
                if self.enable_consolidation:
                    self.manager.stage_retired_shard(
                        shard_id, retirement,
                        memory_reserve_mib=merge_reserve_mib(),
                    )
                continue
            store = self.manager.open_shard(shard_id)
            try:
                finalize = getattr(store, "finalize_training", None)
                if callable(finalize):
                    result = finalize(force_flat_fallback=True)
                    if result is False:
                        raise RuntimeError(f"FAISS finalization failed for {shard_id}")
                if not store.save():
                    raise RuntimeError(
                        f"Could not persist dataset-shard index {shard_id}: "
                        f"{store.last_save_error}"
                    )
            finally:
                self.manager.close_shard(shard_id, save=False)

        # Consolidation is allowed only for the explicitly
        # designated full-corpus prepare run, and only after the exact expected
        # source count has been committed and every physical shard is sealed
        # and retired. A merely sealed current catalog is NOT proof that the
        # 100M+ record source has finished ingesting.
        manifests = self.catalog.list_shards()
        catalog_count = sum(int(item.get("record_count", 0)) for item in manifests)
        all_sealed = bool(manifests) and all(
            item.get("status") == "sealed" for item in manifests
        )
        all_retired = all(
            self._load_retirement(item["shard_id"]) is not None
            for item in manifests
        )
        exact_target_reached = (
            self.expected_total_count is not None
            and catalog_count == self.expected_total_count
            and self.manager.count() == self.expected_total_count
        )
        if self.enable_consolidation and exact_target_reached and all_sealed and all_retired:
            valid = getattr(self.manager, "has_valid_consolidated_index", None)
            already_published = bool(valid()) if callable(valid) else False
            if not already_published:
                reserve_mib = merge_reserve_mib()
                print(
                    "[shards] Full corpus verified: "
                    f"{catalog_count:,}/{self.expected_total_count:,}. "
                    "Starting rolling shared-codebook consolidation...",
                    flush=True,
                )
                marker = self.manager.build_consolidated_index(
                    memory_reserve_mib=reserve_mib,
                    expected_total_count=self.expected_total_count,
                )
                print(
                    "[shards] Consolidated FAISS index published: "
                    f"{int(marker['count']):,} vectors across "
                    f"{len(marker['shards'])} physical shards.",
                    flush=True,
                )
        elif self.enable_consolidation and catalog_count:
            print(
                "[shards] Consolidation held: "
                f"{catalog_count:,}/{self.expected_total_count:,} committed; "
                "physical shard indexes will be retained.",
                flush=True,
            )
        self._auto_cleanup()

    def manifest_data(self):
        return {
            "root": str(self.catalog.root),
            "dataset_id": self.catalog.dataset_id,
            "shard_size": self.catalog.shard_size,
            "dimension": self.dimension,
            "index_filename": self.manager.index_filename,
            "journal_filename": self.journal.filename,
            "enabled": bool(getattr(settings, "DATASET_SHARDING_ENABLED", False)),
        }

    def count(self):
        return self.manager.count()
