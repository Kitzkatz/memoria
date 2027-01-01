"""Where an ingestion lives, and what it means for it to be finished.

The CLI is deliberately thin; the decisions that protect the user's data live here so
they can be tested without loading an embedding model:

* :func:`resolve_layout` -- *store mode*.  ``main`` ingests into the user's regular
  Memoria store (so recall and MCP search find the data); ``isolated`` keeps a private
  database per dataset (what benchmark-style runs want).
* :func:`registry_entry` / :func:`finish` -- the dataset registry is updated to
  ``complete`` **only** when the source ended naturally, the declared total matched and
  checkpoint, source ledger and vector count all agree.  Anything else stays ``partial``.
* :func:`open_readonly_db` -- ``status`` and ``verify`` open SQLite read-only.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
import json
from types import SimpleNamespace
from typing import Any, Dict, Optional

STORE_MODES = ("main", "isolated")


@dataclass
class Layout:
    dataset: str
    mode: str
    store_dir: Path          # directory holding the database; the shard root lives beside it
    cache_dir: Path          # working files: fingerprint memo, shard-count index
    db_path: Path
    ledger_id: str

    @property
    def memo_path(self) -> Path:
        return self.cache_dir / "fingerprints.json"

    @property
    def count_index_path(self) -> Path:
        return self.cache_dir / "shard_counts.json"


def resolve_layout(dataset: str, source: str, *, mode: str, settings_db_path: str,
                   cache_dir: Optional[str] = None, checkpoint_dataset_id=None) -> Layout:
    """Pure path resolution (creates nothing).

    ``main``     database = the configured store (``DB_PATH``); working files in ``<store>/ingest/<dataset>``.
    ``isolated`` database = ``<cache_dir>/ingest.sqlite`` (default ``cache/massingest/<dataset>``).
    """
    if mode not in STORE_MODES:
        raise ValueError(f"store must be one of {STORE_MODES}")
    if checkpoint_dataset_id is None:
        from .fingerprint import checkpoint_dataset_id
    if mode == "main":
        db_path = Path(settings_db_path).resolve()
        store_dir = db_path.parent
        work = Path(cache_dir).resolve() if cache_dir else store_dir / "ingest" / dataset
    else:
        work = Path(cache_dir or Path("cache") / "massingest" / dataset).resolve()
        store_dir = work
        db_path = work / "ingest.sqlite"
    return Layout(dataset=dataset, mode=mode, store_dir=store_dir, cache_dir=work, db_path=db_path,
                  ledger_id=checkpoint_dataset_id(dataset, Path(source)))


def open_readonly_db(path):
    """A minimal ``db`` (``conn`` + ``lock``) over a read-only SQLite connection."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Database not found: {path}")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return SimpleNamespace(conn=conn, lock=threading.RLock())


def existing_shard_sizes(root, dataset: str, source_path, fingerprint: str) -> list:
    """Shard sizes this exact source already has data under, the fullest first.

    The dataset's folder name includes the shard size, and the default size depends on the memory free
    at start-up. A resume has to take the size from disk, or it looks in a new, empty folder.
    """
    from retrieval.dataset_shards.backend import shard_dataset_id

    found = []
    for catalog_path in Path(root).glob("*/catalog.json"):
        try:
            catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
            size, dataset_id = int(catalog["shard_size"]), catalog["dataset_id"]
            if dataset_id != shard_dataset_id(dataset, source_path, fingerprint, size):
                continue
            records = sum(int(json.loads(m.read_text(encoding="utf-8")).get("record_count", 0))
                          for m in catalog_path.parent.glob("*/manifest.json"))
        except (OSError, ValueError, KeyError, TypeError):
            continue
        journaled = any(j.stat().st_size for j in catalog_path.parent.glob("*/embeddings.journal"))
        if records or journaled:
            found.append((records, size))
    return [size for _, size in sorted(found, reverse=True)]


# ----------------------------------------------------------------------
# registry bookkeeping
# ----------------------------------------------------------------------

def registry_entry(layout: Layout, backend, *, fingerprint: str, source_path: str, status: str,
                   **extra: Any) -> Dict[str, Any]:
    entry = {
        "dataset": layout.dataset,
        "ledger_id": layout.ledger_id,
        "dataset_id": backend.catalog.dataset_id,
        "dimension": int(backend.dimension),
        "shard_size": int(backend.catalog.shard_size),
        "source_fingerprint": fingerprint,
        "source_path": str(source_path),
        "status": status,
    }
    entry.update(extra)
    return entry


def finish(db, backend, entry: Dict[str, Any], report, root) -> str:
    """Record the outcome of a run and return the status that was written.

    ``complete`` requires a natural end of source *and* checkpoint == ledger == vectors
    (the same gate that decides whether the dataset may be attached to search).
    """
    from retrieval.dataset_shards import attach

    status = "partial"
    extra: Dict[str, Any] = {"committed_records": int(report.committed_total),
                             "duplicates_skipped": int(getattr(report, "duplicates_skipped", 0))}
    if report.natural_eof and not report.cancelled:
        attach.check_consistency(db, backend, entry)          # raises AttachError on any disagreement
        status = "complete"
        extra["total_records"] = int(report.committed_total)
        extra["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    attach.register_dataset(root, dict(entry, status=status, **extra))
    return status


__all__ = ["Layout", "STORE_MODES", "finish", "open_readonly_db", "registry_entry", "resolve_layout"]
