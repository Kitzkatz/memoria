"""Wiring between :class:`MassIngestor` and Memoria's real storage layers.

Kept separate from ``pipeline`` so the loop stays testable with fakes.  All heavy
imports (``db``, ``retrieval.dataset_shards.backend``, ``retrieval.fts5_index``)
are lazy: importing this module costs nothing and works without FAISS installed.

There is exactly one durable-shard implementation:
``retrieval.dataset_shards.backend.DatasetShardBackend``.
"""
from __future__ import annotations

import itertools
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from . import fingerprint as _fp
from .checkpoint import CheckpointStore
from . import dedupe as _dedupe
from .pipeline import ConsoleReporter, IngestConfig, IngestReport, MassIngestor
from .sources import SourceSpec, iter_source


# ----------------------------------------------------------------------
# lazy loaders
# ----------------------------------------------------------------------

def load_shard_backend_class():
    """The durable shard coordinator (journal + catalog + lifecycle + FAISS)."""
    try:
        from retrieval.dataset_shards.backend import DatasetShardBackend
    except Exception as exc:  # pragma: no cover - depends on the full runtime
        raise RuntimeError(
            f"The durable shard backend (retrieval/dataset_shards/backend.py) could not be imported: {exc}"
        ) from exc
    return DatasetShardBackend


def codebook_sources(spec):
    """``CodebookSource`` list (one per file) for deterministic codebook training samples."""
    from retrieval.dataset_shards.backend import CodebookSource
    from . import sources as _sources

    files = spec.shard_files() if spec.is_directory else [Path(spec.path)]
    out = []
    for index, path in enumerate(files):
        count = _sources.count_shard_records(path, spec)
        out.append(CodebookSource(
            count=count,
            iter_texts=lambda i=index: (text for _, text in _sources.iter_shard_records(spec, i)),
            label=Path(path).name,
        ))
    return out


def construct_memory():
    """Build a ``MemoryInterface`` with BM25/FTS5 index builds deferred.

    Bulk ingestion builds the lexical indexes once at the end (or incrementally
    via the FTS5 catch-up hook) instead of on every insert.
    """
    from cache.config import settings
    from shared.memory_interface import MemoryInterface

    previous = {name: getattr(settings, name, None)
                for name in ("DEFER_BM25_BUILD", "DEFER_FTS5_BUILD", "DATASET_AUTO_ATTACH")}
    settings.DEFER_BM25_BUILD = True
    settings.DEFER_FTS5_BUILD = True
    settings.DATASET_AUTO_ATTACH = False        # the ingesting process must not route search to its own shards
    try:
        return MemoryInterface()
    finally:
        for name, value in previous.items():
            setattr(settings, name, value)


def make_sqlite_writer(db, dataset_id: str, source_path: str, fingerprint: str) -> Callable:
    """Writer that commits memories + source ledger + checkpoint in one transaction."""
    from db import crud

    def write(records, source_ids, absolute_count, last_source_id):
        return crud.insert_many_with_checkpoint(
            db.conn, db.lock, records, dataset_id, source_ids,
            source_path, fingerprint, absolute_count, last_source_id=last_source_id,
        )

    return write


def make_fts5_catchup(db) -> Optional[Callable[[], int]]:
    """Incremental FTS5 backfill callable, or ``None`` when FTS5 is unavailable."""
    try:
        from retrieval.fts5_index import backfill_fts5
    except Exception:
        return None
    return lambda: int(backfill_fts5(db.conn, db.lock))


# ----------------------------------------------------------------------
# planning (everything that must be decided before the first batch)
# ----------------------------------------------------------------------

@dataclass
class IngestPlan:
    dataset: str
    source_path: str
    fingerprint: str
    ledger_dataset_id: str
    committed_base: int
    orphan: object = None
    checkpoint: Optional[dict] = None


def plan_ingest(
    *,
    spec: SourceSpec,
    dataset: str,
    db,
    shard_backend,
    memo: Optional[_fp.FingerprintMemo] = None,
    fingerprint_progress=None,
    legacy_vector_store=None,
    legacy_embedder=None,
) -> IngestPlan:
    """Fingerprint the source, validate the checkpoint and reconcile durable state."""
    source_path = str(Path(spec.path).resolve())
    fingerprint = _fp.source_fingerprint(spec.path, memo=memo, progress=fingerprint_progress)
    ledger_id = _fp.checkpoint_dataset_id(dataset, spec.path)
    store = CheckpointStore(db)
    checkpoint = store.load_validated(ledger_id, spec.path, fingerprint)
    committed = int(checkpoint["committed_records"]) if checkpoint else 0
    orphan = shard_backend.reconcile(
        db, ledger_id, committed,
        legacy_vector_store=legacy_vector_store, legacy_embedder=legacy_embedder,
    )
    return IngestPlan(dataset, source_path, fingerprint, ledger_id, committed, orphan, checkpoint)


# ----------------------------------------------------------------------
# one-call orchestration
# ----------------------------------------------------------------------

def run_ingest(
    *,
    spec: SourceSpec,
    config: IngestConfig,
    db,
    embedder,
    shard_backend,
    fts5: bool = False,
    clamp=None,
    perf=None,
    on_event=None,
    should_stop: Optional[Callable[[], bool]] = None,
    memo: Optional[_fp.FingerprintMemo] = None,
    legacy_vector_store=None,
    legacy_embedder=None,
    on_duplicate: str = "error",
    dedupe_text: bool = False,
    dedupe_max_keys: int = 10_000_000,
) -> IngestReport:
    """Plan + run one checkpointed ingestion pass against already-built backends.

    ``on_duplicate``: ``error`` stops before writing a batch that repeats an id; ``skip`` keeps the
    first occurrence (see ``massingest.dedupe``).
    """
    if on_duplicate not in _dedupe.POLICIES:
        raise ValueError(f"on_duplicate must be one of {_dedupe.POLICIES}")
    emit = on_event or (lambda _e: None)
    plan = plan_ingest(
        spec=spec, dataset=config.dataset, db=db, shard_backend=shard_backend, memo=memo,
        fingerprint_progress=lambda i, n, name, cached: emit(
            {"type": "fingerprint", "ts": time.time(), "index": i, "total": n, "name": name, "cached": cached}),
        legacy_vector_store=legacy_vector_store, legacy_embedder=legacy_embedder,
    )
    writer = make_sqlite_writer(db, plan.ledger_dataset_id, plan.source_path, plan.fingerprint)
    stats = _dedupe.DedupeStats()
    if on_duplicate == "skip":
        def source_factory(skip):
            # Replay the whole deduplicated stream; the checkpoint counts *emitted* records.
            stream = _dedupe.dedupe_stream(iter_source(spec, skip=0), stats=stats, by_text=dedupe_text,
                                           max_entries=dedupe_max_keys)
            return itertools.islice(stream, skip, None)
        duplicate_check = None
    else:
        source_factory = lambda skip: iter_source(spec, skip=skip)
        duplicate_check = _dedupe.make_ledger_duplicate_check(db, plan.ledger_dataset_id)
    ingestor = MassIngestor(
        config=config,
        source_factory=source_factory,
        duplicate_check=duplicate_check,
        embedder=embedder,
        shard_backend=shard_backend,
        writer=writer,
        committed_base=plan.committed_base,
        orphan=plan.orphan,
        db=db,
        ledger_dataset_id=plan.ledger_dataset_id,
        fts5_catchup=make_fts5_catchup(db) if fts5 else None,
        clamp=clamp,
        perf=perf,
        on_event=on_event,
        should_stop=should_stop,
    )
    report = ingestor.run()
    report.duplicates_skipped = stats.dropped
    return report


def write_report(report: IngestReport, path) -> Path:
    """Persist the final report so UIs can show it after the process exits."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(report.as_dict(), indent=2, sort_keys=True, default=str), encoding="utf-8")
    tmp.replace(path)
    return path


__all__ = [
    "IngestPlan", "plan_ingest", "run_ingest", "make_sqlite_writer",
    "make_fts5_catchup", "load_shard_backend_class", "write_report", "ConsoleReporter",
]
