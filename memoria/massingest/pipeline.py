"""The bounded, journaled, pipelined ingestion loop.

This is the architecture proven on 100M+ record ingestion, made source-agnostic.  Per batch:

    1. embed (main thread; length-sorted, then un-permuted back to source order)
    2. finish the *previous* batch: wait for its SQLite commit, add vectors to
       the shard FAISS index, record the shard lifecycle commit, FTS5 catch-up
    3. append + fsync (source ids, embeddings) to the write-ahead shard journal
    4. hand the batch to the single SQLite writer thread, which atomically
       commits memories + source ledger + checkpoint while the main thread
       embeds the next batch

Invariants preserved from ``fast_ingest``:

* at most ONE uncommitted journal frame exists at any time, so ``reconcile``
  only ever has a single orphan to recover;
* the SQLite checkpoint can never advance past the last durable embedding batch;
* memory is bounded: one batch being embedded + one batch being committed;
* source order is never changed (so source-position checkpoints stay valid).

Everything external is injected (embedder, shard backend, SQLite writer, FTS5
catch-up, source), which is also what makes the loop unit-testable without
FAISS, ONNX or a real database.
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .dedupe import DuplicateRecordError
from .timing import StageTimer, format_critical_path, format_duration, format_eta, format_window

Event = Dict[str, Any]
EventSink = Callable[[Event], None]


# ----------------------------------------------------------------------
# records / configuration / report
# ----------------------------------------------------------------------

class PassageRecord:
    """Duck-typed record matching what ``db.insert_many`` expects."""

    def __init__(self, text, normalized_text, tokens, token_count, metadata, importance=0.5):
        self.text = text
        self.normalized_text = normalized_text
        self.tokens = tokens
        self.token_count = token_count
        self.memory_type = "general"
        self.metadata = metadata
        self.entities = []
        self.relationships = []
        self.importance = importance


def default_record_factory(text: str, metadata: dict) -> PassageRecord:
    lowered = text.lower()          # lowercased once; tokens come from the same string
    tokens = lowered.split()
    return PassageRecord(
        text=text,
        normalized_text=lowered,
        tokens=json.dumps(tokens),
        token_count=len(tokens),
        metadata=metadata,
    )


@dataclass
class IngestConfig:
    dataset: str = "dataset"
    batch_size: int = 512
    embed_batch_size: Optional[int] = 4
    progress_every: int = 10
    limit_docs: Optional[int] = None
    read_past_limit: bool = True      # False: never read the record after the limit (shard-limited runs)
    embed_length_sort: bool = True
    fts5_backfill_interval: int = 8
    fts5_target_docs: int = 4096
    total_hint: Optional[int] = None
    journal_lookup_always: bool = False

    def validate(self) -> "IngestConfig":
        if int(self.batch_size) < 1:
            raise ValueError("batch_size must be at least 1")
        if self.embed_batch_size is not None and int(self.embed_batch_size) < 1:
            raise ValueError("embed_batch_size must be at least 1")
        if int(self.fts5_backfill_interval) < 1:
            raise ValueError("fts5_backfill_interval must be at least 1")
        if self.limit_docs is not None and int(self.limit_docs) < 0:
            raise ValueError("limit_docs cannot be negative")
        self.progress_every = max(1, int(self.progress_every))
        return self

    @property
    def effective_fts5_interval(self) -> int:
        return min(int(self.fts5_backfill_interval), max(1, int(self.fts5_target_docs) // int(self.batch_size)))


@dataclass
class IngestReport:
    stored: int = 0
    committed_total: int = 0
    committed_base: int = 0
    elapsed_s: float = 0.0
    replay_s: float = 0.0
    batches: int = 0
    embedded_docs: int = 0
    journal_reused_docs: int = 0
    faiss_docs: int = 0
    db_committed_docs: int = 0
    fts5_indexed_docs: int = 0
    fts5_backfill_calls: int = 0
    natural_eof: bool = False
    cancelled: bool = False
    duplicates_skipped: int = 0
    docs_per_s: float = 0.0
    seconds: Dict[str, float] = field(default_factory=dict)
    critical_path: Dict[str, Any] = field(default_factory=dict)
    compute: Dict[str, Any] = field(default_factory=dict)       # perf.EmbedMeter snapshot (FLOPs/GOPS)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


class IngestCancelled(Exception):
    """Raised internally only; ``run`` returns a report with ``cancelled=True``."""


# ----------------------------------------------------------------------
# the ingestor
# ----------------------------------------------------------------------

class MassIngestor:
    """Run one checkpointed ingestion pass. See module docstring for the contract.

    Parameters
    ----------
    source_factory : ``skip -> iterator of (source_id, text)``; must skip exactly
        ``skip`` valid records (``massingest.sources.iter_source`` does).
    embedder : object with ``embed_many_array`` or ``embed_many``.
    shard_backend : the durable shard coordinator (``DatasetShardBackend`` interface).
    writer : ``(records, source_ids, absolute_count, last_source_id) -> [memory ids]``;
        must atomically commit memories + source ledger + checkpoint.
    committed_base : records already committed (from the validated checkpoint).
    orphan : the single durable-but-uncommitted batch reported by ``reconcile``.
    db, ledger_dataset_id : passed through to shard commit / retirement checks.
    fts5_catchup : optional zero-arg callable returning the number of rows indexed.
    clamp : optional ``memclamp.MemoryClamp``; its per-batch gate (``MEMCLAMP_BATCH_RESERVE_MIB``)
        runs before each embed, waiting or raising per policy; ``release`` (gc + malloc_trim) runs
        at shard boundaries.
    perf : optional ``perf.EmbedMeter``; every embedded batch is accounted (useful vs executed FLOPs,
        padding efficiency, achieved GFLOP/s or GOPS) and reported in progress events and the report.
    """

    def __init__(
        self,
        *,
        config: IngestConfig,
        source_factory: Callable[[int], Iterator[Tuple[str, str]]],
        embedder,
        shard_backend,
        writer: Callable[[list, list, int, str], Sequence[int]],
        committed_base: int = 0,
        orphan=None,
        db=None,
        ledger_dataset_id: Optional[str] = None,
        fts5_catchup: Optional[Callable[[], int]] = None,
        clamp=None,
        perf=None,
        on_event: Optional[EventSink] = None,
        should_stop: Optional[Callable[[], bool]] = None,
        record_factory: Callable[[str, dict], Any] = default_record_factory,
        clock: Callable[[], float] = time.perf_counter,
        duplicate_check: Optional[Callable[[Sequence[str]], Iterable[str]]] = None,
    ):
        self.cfg = config.validate()
        self.duplicate_check = duplicate_check
        self._pending_ids: set = set()
        self.source_factory = source_factory
        self.embedder = embedder
        self.backend = shard_backend
        self.writer = writer
        self.committed_base = int(committed_base)
        self.orphan = orphan
        self._db = db
        self._ledger_id = ledger_dataset_id
        self.fts5_catchup = fts5_catchup
        self.clamp = clamp                  # optional memclamp.MemoryClamp (per-batch gate)
        self.perf = perf                    # optional perf.EmbedMeter (FLOPs / GOPS accounting)
        self.on_event = on_event
        self.should_stop = should_stop
        self.record_factory = record_factory
        self.clock = clock

        self.timer = StageTimer()
        self.report = IngestReport(committed_base=self.committed_base)

        # state
        self._pending = None            # (future, vectors, count, shard_id, start_offset)
        self._submitted = 0
        self._stored = 0
        self._started: Optional[float] = None
        self._texts: List[str] = []
        self._metas: List[dict] = []
        self._ids: List[str] = []
        self._journal_lookup_pending = orphan is not None
        self._fts_batches = 0
        self._fts_docs = 0
        self._retired = 0
        self._executor: Optional[ThreadPoolExecutor] = None
        self._lookup_always = bool(config.journal_lookup_always) or (
            os.environ.get("MEMORIA_JOURNAL_LOOKUP", "auto").strip().lower() == "always"
        )

    # ---- events -------------------------------------------------------
    def _emit(self, type_: str, **data) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event({"type": type_, "ts": time.time(), **data})
        except Exception:
            pass    # observers must never be able to break ingestion

    # ---- DB writer thread ---------------------------------------------
    def _insert(self, records, source_ids, absolute_count, last_source_id):
        t0 = time.perf_counter()
        ids = self.writer(records, source_ids, absolute_count, last_source_id)
        return list(ids), time.perf_counter() - t0

    # ---- FTS5 ---------------------------------------------------------
    def _run_fts5(self, reason: str) -> int:
        if self.fts5_catchup is None or self._fts_docs <= 0:
            return 0
        pending = self._fts_docs
        t0 = time.perf_counter()
        indexed = int(self.fts5_catchup() or 0)
        elapsed = time.perf_counter() - t0
        self.timer.add("fts5", elapsed)
        self.report.fts5_indexed_docs += indexed
        self.report.fts5_backfill_calls += 1
        self._fts_batches = 0
        self._fts_docs = 0
        self._emit("fts5", reason=reason, indexed=indexed, pending_before=pending, elapsed_s=elapsed,
                   rate=indexed / elapsed if elapsed else 0.0)
        return indexed

    # ---- finishing the in-flight batch --------------------------------
    def _finish_pending(self) -> None:
        if self._pending is None:
            return
        future, vectors, record_count, shard_id, start_offset = self._pending
        wait_started = time.perf_counter()
        ids, db_elapsed = future.result()
        self.timer.add("db_wait", time.perf_counter() - wait_started)
        self.timer.add("db", db_elapsed)
        self.report.db_committed_docs += len(ids)

        if len(ids) != record_count:
            raise RuntimeError(f"Database returned {len(ids)} IDs for {record_count} records")

        vector_ids = np.asarray(ids, dtype=np.int64)
        matrix = np.ascontiguousarray(vectors, dtype=np.float32)

        t0 = time.perf_counter()
        self.backend.manager.store(shard_id, vector_ids, matrix, persist=False)
        self.timer.add("faiss_store", time.perf_counter() - t0)
        self.report.faiss_docs += len(vector_ids)

        t0 = time.perf_counter()
        manifest = self.backend.commit_batch(shard_id, start_offset, record_count, self._db, self._ledger_id)
        self.timer.add("shard_commit", time.perf_counter() - t0)

        self._stored += record_count
        self.timer.count("batches")
        if manifest.get("status") == "sealed":
            self._retired += 1
        self._pending = None
        self._pending_ids = set()

        sealed = manifest.get("status") == "sealed"
        if sealed and self.clamp is not None:
            self.clamp.release()
        # SQLite + journal + FAISS are durable here; FTS5 may lag and is caught
        # up at bounded intervals, shard boundaries and end of ingestion.
        if self.fts5_catchup is not None:
            self._fts_batches += 1
            self._fts_docs += record_count
            if self._fts_batches >= self.cfg.effective_fts5_interval or sealed:
                self._run_fts5("shard boundary" if sealed else f"{self._fts_batches} committed batches")

        self._progress(record_count, manifest, shard_id)

    # ---- progress -----------------------------------------------------
    def _progress(self, record_count: int, manifest: dict, shard_id: str) -> None:
        absolute = self.committed_base + self._stored
        step = max(1, self.cfg.batch_size * self.cfg.progress_every)
        if not (absolute % step == 0 or record_count < self.cfg.batch_size):
            return
        now = self.clock()
        elapsed = now - self._started if self._started is not None else 0.0
        rate = self._stored / elapsed if elapsed > 0 else 0.0
        total = self.cfg.total_hint
        remaining = max(0, total - absolute) if total else None
        eta_s = (remaining / rate) if (remaining is not None and rate > 0) else None
        embed_s = self.timer["embed"]
        db_s = self.timer["db"]
        faiss_s = self.timer["faiss_store"]
        counters = {"stored": self._stored, "embedded": self.report.embedded_docs}
        window = self.timer.window_report(now, counters)
        self.timer.reset_window(now, counters, {})
        shard_target = int(manifest.get("target_size", 0))
        shard_count = int(manifest.get("record_count", 0))
        self._emit(
            "progress",
            committed=absolute,
            total=total,
            pct=(absolute * 100.0 / total) if total else None,
            stored=self._stored,
            rate=rate,
            eta_s=eta_s,
            eta=format_eta(eta_s) if eta_s is not None else "calculating",
            completed_shards=self._retired,
            shard_id=manifest.get("shard_id", shard_id),
            shard_status=manifest.get("status", "unknown"),
            shard_count=shard_count,
            shard_target=shard_target,
            shard_pct=(shard_count * 100.0 / shard_target) if shard_target else 0.0,
            embedded_docs=self.report.embedded_docs,
            embed_s=embed_s,
            embed_rate=self.report.embedded_docs / embed_s if embed_s > 0 else 0.0,
            journal_reused_docs=self.report.journal_reused_docs,
            db_docs=self.report.db_committed_docs,
            db_s=db_s,
            db_rate=self.report.db_committed_docs / db_s if db_s > 0 else 0.0,
            db_wait_s=self.timer["db_wait"],
            faiss_docs=self.report.faiss_docs,
            faiss_s=faiss_s,
            faiss_rate=self.report.faiss_docs / faiss_s if faiss_s > 0 else 0.0,
            fts5_s=self.timer["fts5"],
            fts5_indexed=self.report.fts5_indexed_docs,
            fts5_calls=self.report.fts5_backfill_calls,
            fts5_pending=self._fts_docs,
            seconds=self.timer.snapshot(),
            window=window,
            compute=self.perf.window().as_dict() if self.perf is not None else None,
        )

    # ---- one batch ----------------------------------------------------
    def _reject_duplicates(self) -> None:
        """Refuse a batch containing an id seen before, *before* anything is embedded or journaled."""
        ids = self._ids
        seen, repeated = set(), []
        for doc_id in ids:
            if doc_id in seen:
                repeated.append(doc_id)
            seen.add(doc_id)
        clash = [i for i in ids if i in self._pending_ids]
        if self.duplicate_check is not None:
            clash += [i for i in self.duplicate_check(ids) if i not in clash]
        found = list(dict.fromkeys(repeated + clash))
        if found:
            raise DuplicateRecordError(
                f"Duplicate record id(s) in the source, e.g. {found[:5]!r} ({len(found)} in this batch). "
                "Nothing from this batch was written. De-duplicate the source, or re-run with "
                "--on-duplicate skip to keep the first occurrence of each id."
            )

    def _wave_size(self) -> int:
        """``batch_size``, rounded up by a distributed embedder so no live worker sits idle."""
        grow = getattr(self.embedder, "wave_size", None)
        size = grow(self.cfg.batch_size) if callable(grow) else None
        return size if isinstance(size, int) and size > self.cfg.batch_size else self.cfg.batch_size

    def _flush(self) -> None:
        if not self._texts:
            return
        self._reject_duplicates()
        timer = self.timer

        t0 = time.perf_counter()
        records = [self.record_factory(text, meta) for text, meta in zip(self._texts, self._metas)]
        timer.add("prepare", time.perf_counter() - t0)

        source_ids = list(self._ids)
        last_source_id = source_ids[-1]
        texts = [r.normalized_text for r in records]
        start_offset = self.committed_base + self._submitted
        self._texts.clear()
        self._metas.clear()
        self._ids.clear()

        if self.clamp is not None:
            t0 = time.perf_counter()
            self.clamp.checkpoint("embedding the next batch")
            timer.add("clamp", time.perf_counter() - t0)

        existing = None
        if self._journal_lookup_pending or self._lookup_always:
            t0 = time.perf_counter()
            existing = self.backend.find_batch_any(start_offset, source_ids)
            timer.add("journal_lookup", time.perf_counter() - t0)
            self._journal_lookup_pending = False

        if existing is not None:
            shard_id, _frame, vectors = existing
            self.report.journal_reused_docs += len(records)
        else:
            order = None
            embed_texts = texts
            if self.cfg.embed_length_sort and len(texts) > 1:
                t0 = time.perf_counter()
                lengths = np.fromiter((r.token_count for r in records), dtype=np.int64, count=len(records))
                order = np.argsort(-lengths, kind="stable")
                embed_texts = [texts[i] for i in order]
                timer.add("embed_sort", time.perf_counter() - t0)

            t0 = time.perf_counter()
            kwargs = {"batch_size": self.cfg.embed_batch_size} if self.cfg.embed_batch_size else {}
            fn = getattr(self.embedder, "embed_many_array", None)
            vectors = fn(embed_texts, **kwargs) if callable(fn) else self.embedder.embed_many(embed_texts, **kwargs)
            vectors = np.asarray(vectors, dtype=np.float32)
            embed_seconds = time.perf_counter() - t0
            timer.add("embed", embed_seconds)
            self.report.embedded_docs += len(records)
            if self.perf is not None:
                fed = [records[i].token_count for i in order] if order is not None else [r.token_count for r in records]
                self.perf.record_words(fed, self.cfg.embed_batch_size, embed_seconds)

            if vectors.ndim != 2 or vectors.shape[0] != len(records):
                raise RuntimeError(
                    f"Embedder returned matrix with shape {vectors.shape}; expected ({len(records)}, embedding_dimension)"
                )
            if vectors.shape[1] != self.backend.dimension:
                raise RuntimeError(
                    f"Embedding dimension {vectors.shape[1]} does not match configured dimension {self.backend.dimension}"
                )
            finite = np.isfinite(vectors).all(axis=1)
            if not finite.all():
                first = int(np.flatnonzero(~finite)[0])
                bad_id = source_ids[int(order[first]) if order is not None else first]
                raise RuntimeError(
                    f"Embedder returned NaN or infinite values for {int((~finite).sum())} record(s), "
                    f"first id {bad_id!r}. Nothing from this batch was written."
                )
            if order is not None:
                t0 = time.perf_counter()
                restored = np.empty_like(vectors)
                restored[order] = vectors
                vectors = restored
                timer.add("embed_sort", time.perf_counter() - t0)
            vectors = np.ascontiguousarray(vectors, dtype=np.float32)

            # Previous batch must be fully committed before a new frame is
            # journaled: only one uncommitted frame may ever exist.
            if self._pending is not None:
                self._finish_pending()

            shard = self.backend.ensure_active_shard(len(records))
            shard_id = shard["shard_id"]
            t0 = time.perf_counter()
            self.backend.append_batch(shard_id, start_offset, source_ids, vectors)
            timer.add("journal_write", time.perf_counter() - t0)

        if self._pending is not None:
            self._finish_pending()

        t0 = time.perf_counter()
        shard = self.backend.catalog.get_shard(shard_id)
        timer.add("catalog", time.perf_counter() - t0)
        if shard is None or shard.get("status") != "open":
            raise RuntimeError(f"Cannot resume into non-open shard {shard_id}")

        absolute = self.committed_base + self._submitted + len(records)
        future = self._executor.submit(self._insert, records, source_ids, absolute, last_source_id)
        self._pending = (future, vectors, len(records), shard_id, start_offset)
        self._pending_ids = set(source_ids)
        self._submitted += len(records)

    # ---- the run ------------------------------------------------------
    def run(self) -> IngestReport:
        cfg = self.cfg
        limit = cfg.limit_docs
        base = self.committed_base

        if limit is not None and base > limit:
            raise RuntimeError(
                f"Existing checkpoint has {base:,} records, exceeding the requested limit_docs={limit:,}. "
                "Use the original limit or rebuild the cache."
            )
        if limit is not None and base == limit:
            if self.orphan is not None:
                raise RuntimeError(
                    "An uncommitted journal frame exists beyond the requested document limit; "
                    "refusing to leave it silently uncommitted."
                )
            self.backend.finalize_indexes()
            self.report.committed_total = base
            self._emit("done", **self.report.as_dict(), already_complete=True)
            return self.report

        self._retired = sum(
            1 for m in self.backend.catalog.list_shards()
            if getattr(self.backend, "_load_retirement", lambda _s: None)(m["shard_id"]) is not None
        )
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mass-db-writer")
        self._emit("start", committed_base=base, limit_docs=limit, total=cfg.total_hint,
                   batch_size=cfg.batch_size, embed_batch_size=cfg.embed_batch_size,
                   length_sort=cfg.embed_length_sort, resumed=base > 0, orphan=self.orphan is not None)

        natural_eof = False
        cancelled = False
        batch_limit: Optional[int] = None
        try:
            replay_started = time.perf_counter()
            source_iter = iter(self.source_factory(base))
            self.report.replay_s = time.perf_counter() - replay_started if base else 0.0
            self._started = self.clock()
            self.timer.reset_window(self._started, {"stored": 0, "embedded": 0}, {})
            self._emit("replay_done", replay_s=self.report.replay_s, skipped=base)

            while True:
                if (not cfg.read_past_limit and limit is not None
                        and base + self._submitted + len(self._texts) >= limit):
                    break
                t0 = time.perf_counter()
                try:
                    doc_id, text = next(source_iter)
                except StopIteration:
                    self.timer.add("source", time.perf_counter() - t0)
                    natural_eof = True
                    break
                self.timer.add("source", time.perf_counter() - t0)

                if limit is not None and base + self._submitted + len(self._texts) >= limit:
                    break

                if not self._texts and self.should_stop is not None and self.should_stop():
                    cancelled = True
                    break

                doc_id = str(doc_id)
                self._texts.append(text)
                self._metas.append({"dataset": cfg.dataset, "doc_id": doc_id, "source": cfg.dataset})
                self._ids.append(doc_id)

                if batch_limit is None:
                    t0 = time.perf_counter()
                    pending_shard = self._pending[3] if self._pending is not None else None
                    pending_count = self._pending[2] if self._pending is not None else 0
                    batch_limit = self.backend.next_batch_limit(
                        self._wave_size(), pending_shard_id=pending_shard, pending_count=pending_count)
                    self.timer.add("catalog", time.perf_counter() - t0)
                if len(self._texts) >= batch_limit:
                    self._flush()
                    batch_limit = None

            if self._texts and not cancelled:
                self._flush()
            elif cancelled:
                # Buffered-but-unembedded records carry no durable state; drop them.
                self._texts.clear(); self._metas.clear(); self._ids.clear()
            self._finish_pending()

            if self.fts5_catchup is not None and self._fts_docs:
                self._run_fts5("end of ingestion")

            if natural_eof and not cancelled:
                self.backend.seal_and_retire_active(self._db, self._ledger_id)
                if self.clamp is not None:
                    self.clamp.release()
                declare = getattr(self.backend, "declare_complete", None)
                if callable(declare):
                    declare(base + self._stored)

            t0 = time.perf_counter()
            self.backend.finalize_indexes()
            self.timer.add("finalize", time.perf_counter() - t0)
        except BaseException as exc:
            if self._pending is not None:
                try:
                    self._finish_pending()
                except Exception:
                    pass    # still recoverable from the embedding journal
            self._emit("error", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            self._executor.shutdown(wait=True)

        elapsed = self.clock() - (self._started or self.clock())
        r = self.report
        r.stored = self._stored
        r.committed_total = base + self._stored
        r.elapsed_s = elapsed
        r.batches = self.timer.counters.get("batches", 0)
        r.natural_eof = natural_eof and not cancelled
        r.cancelled = cancelled
        r.docs_per_s = self._stored / elapsed if elapsed > 0 else 0.0
        r.seconds = self.timer.snapshot()
        r.critical_path = self.timer.critical_path(elapsed)
        if self.perf is not None:
            r.compute = self.perf.snapshot().as_dict()
        self._emit("done", **r.as_dict())
        return r


# ----------------------------------------------------------------------
# console rendering
# ----------------------------------------------------------------------

class ConsoleReporter:
    """Render pipeline events as the familiar ``COMMIT CONFIRMED`` blocks."""

    def __init__(self, printer: Callable[[str], None] = None):
        self.print = printer or (lambda s: print(s, flush=True))

    def __call__(self, ev: Event) -> None:
        kind = ev["type"]
        if kind == "start":
            self.print(f"[INGEST] Checkpoint: {ev['committed_base']:,} committed source records")
        elif kind == "replay_done":
            self.print(f"[INGEST] Active ingestion clock started (source replay excluded: {format_duration(ev['replay_s'])}).")
        elif kind == "fts5":
            self.print(
                f"[INGEST] FTS5 catch-up ({ev['reason']}): indexed={ev['indexed']:,}, "
                f"pending_before={ev['pending_before']:,}, elapsed={ev['elapsed_s']:.2f}s, rate={ev['rate']:.1f} docs/sec"
            )
        elif kind == "progress":
            total = ev["total"]
            overall = f"{ev['committed']:,}/{total:,} ({ev['pct']:.2f}%)" if total else f"{ev['committed']:,}"
            lines = [
                f"\n[INGEST] COMMIT CONFIRMED | {time.strftime('%H:%M:%S')}",
                f"       Overall progress : {overall}",
                f"       Completed shards : {ev['completed_shards']:,}",
                f"       Shard progress   : {ev['shard_count']:,}/{ev['shard_target']:,} ({ev['shard_pct']:.2f}%) [{ev['shard_status']}]",
                f"       Active throughput: {ev['rate']:.1f} committed docs/sec",
                f"       Estimated remain : {ev['eta']}",
                f"       Embedded         : {ev['embedded_docs']:,} docs / {ev['embed_s']:.2f}s / {ev['embed_rate']:.1f} docs/sec",
                f"       SQLite committed : {ev['db_docs']:,} docs / {ev['db_s']:.2f}s (wait {ev['db_wait_s']:.2f}s)",
                f"       FAISS stored     : {ev['faiss_docs']:,} vectors / {ev['faiss_s']:.2f}s",
            ]
            lines += [f"       {line}" for line in format_window(ev.get("window"))]
            if ev.get("compute"):
                from perf import MeterSnapshot, format_snapshot
                lines += [f"       {line}" for line in format_snapshot(MeterSnapshot(**ev["compute"]))]
            self.print("\n".join(lines))
        elif kind == "done":
            cp = ev.get("critical_path") or {}
            if cp:
                self.print("\n".join(["", "=" * 60, "[INGEST] STAGE PROFILE", "=" * 60, *format_critical_path(cp)]))
            if ev.get("compute"):
                from perf import MeterSnapshot, format_snapshot
                self.print("\n".join(format_snapshot(MeterSnapshot(**ev["compute"]), label="[INGEST] Compute")))
            self.print(
                f"[INGEST] New documents: {ev.get('stored', 0):,} | total committed: {ev.get('committed_total', 0):,} | "
                f"throughput: {ev.get('docs_per_s', 0.0):.2f} docs/sec"
                + (" | CANCELLED (resumable)" if ev.get("cancelled") else "")
            )
        elif kind == "error":
            self.print(f"[INGEST] ERROR: {ev['error']}")


__all__ = [
    "MassIngestor", "IngestConfig", "IngestReport", "PassageRecord",
    "default_record_factory", "ConsoleReporter",
]
