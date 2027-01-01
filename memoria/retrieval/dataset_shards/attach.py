"""Make ingested dataset shards retrievable through the normal Memoria search path.

Bulk ingestion (``massingest``) builds its FAISS data as physical *dataset shards*
(or a consolidated index) next to the store.  Those are not the store's primary
vector index, so something has to route dense search to them.  This module is that
bridge:

* a small **registry** (``datasets.json`` in the shard root) records every ingested
  dataset and whether it is ``complete`` or ``partial``;
* :func:`check_consistency` refuses to attach a dataset whose checkpoint, source
  ledger and vector count disagree (an interrupted commit, an ingestion still in
  progress, or damaged files) instead of serving a silently wrong view;
* :func:`attach_dataset_shards` wraps ``system.vector_store.search`` so results from
  the primary index and every attached dataset are merged by distance.

Attaching is read-only: it never reconciles, rewrites or deletes shard files, so a
query process can never interfere with an ingestion that is running or resuming.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from core.logger import debug

REGISTRY_FILENAME = "datasets.json"
REGISTRY_VERSION = 1


class AttachError(RuntimeError):
    """A dataset cannot be attached safely."""


# ----------------------------------------------------------------------
# registry
# ----------------------------------------------------------------------

def registry_path(root) -> Path:
    return Path(root) / REGISTRY_FILENAME


def load_registry(root) -> Dict[str, Any]:
    """Return ``{"version": 1, "datasets": {ledger_id: entry}}`` (empty if absent)."""
    path = registry_path(root)
    if not path.exists():
        return {"version": REGISTRY_VERSION, "datasets": {}}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AttachError(f"Dataset registry {path} is unreadable: {exc}") from exc
    if not isinstance(value, dict) or not isinstance(value.get("datasets"), dict):
        raise AttachError(f"Dataset registry {path} is malformed")
    return value


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def register_dataset(root, entry: Dict[str, Any]) -> Path:
    """Insert or update one dataset entry atomically (write temp, fsync, rename)."""
    required = ("ledger_id", "dataset_id", "dataset", "dimension", "shard_size", "source_fingerprint", "status")
    missing = [key for key in required if key not in entry]
    if missing:
        raise ValueError(f"Registry entry is missing {missing}")
    if entry["status"] not in ("partial", "complete"):
        raise ValueError("status must be 'partial' or 'complete'")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    registry = load_registry(root)
    record = dict(entry)
    record["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    registry["datasets"][str(entry["ledger_id"])] = record
    path = registry_path(root)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(registry, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    _fsync_dir(root)
    return path


def unregister_dataset(root, ledger_id: str) -> bool:
    """Remove an entry (the registry only; no data is touched)."""
    registry = load_registry(root)
    if registry["datasets"].pop(str(ledger_id), None) is None:
        return False
    path = registry_path(root)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(registry, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return True


# ----------------------------------------------------------------------
# consistency
# ----------------------------------------------------------------------

def ledger_counts(db, ledger_id: str) -> Tuple[int, int]:
    """``(checkpoint committed_records, source-ledger rows)`` for a dataset."""
    with db.lock:
        row = db.conn.execute(
            "SELECT committed_records FROM ingestion_checkpoints WHERE dataset_id = ?", (ledger_id,)
        ).fetchone()
        ledger = db.conn.execute(
            "SELECT COUNT(*) FROM ingestion_documents WHERE dataset_id = ?", (ledger_id,)
        ).fetchone()
    return (int(row[0]) if row else 0, int(ledger[0]) if ledger else 0)


def check_consistency(db, backend, entry: Dict[str, Any]) -> Dict[str, int]:
    """Raise :class:`AttachError` unless checkpoint == ledger == vectors."""
    committed, ledger = ledger_counts(db, str(entry["ledger_id"]))
    vectors = int(backend.count())
    if not (committed == ledger == vectors):
        raise AttachError(
            f"Dataset {entry.get('dataset')!r} is not in a consistent state: "
            f"checkpoint={committed:,}, ledger={ledger:,}, vectors={vectors:,}. "
            "An ingestion may be running or was interrupted (the shard index file lags the database until the "
            "ingestion completes or is resumed); run `memory ingest-verify` and resume the ingestion with the same command."
        )
    return {"committed": committed, "ledger": ledger, "vectors": vectors}


# ----------------------------------------------------------------------
# search routing
# ----------------------------------------------------------------------

def merge_results(parts: Sequence[Tuple[Sequence[int], Sequence[float]]], k: int) -> Tuple[List[int], List[float]]:
    """Merge ``(ids, distances)`` lists by ascending distance, de-duplicating ids."""
    best: Dict[int, float] = {}
    for ids, distances in parts:
        for memory_id, distance in zip(ids, distances):
            memory_id = int(memory_id)
            distance = float(distance)
            if memory_id not in best or distance < best[memory_id]:
                best[memory_id] = distance
    ordered = sorted(best.items(), key=lambda item: (item[1], item[0]))[:k]
    return [i for i, _ in ordered], [d for _, d in ordered]


@dataclass
class AttachHandle:
    """Returned by :func:`attach_dataset_shards`; ``detach()`` restores the original search."""

    system: Any
    original_search: Callable
    datasets: List[Dict[str, Any]] = field(default_factory=list)
    attached: bool = True

    def detach(self) -> None:
        if self.attached:
            self.system.vector_store.search = self.original_search
            self.attached = False


def attach_dataset_shards(system, backends: Sequence[Any], default_k: Optional[int] = None) -> AttachHandle:
    """Route ``system.vector_store.search`` across the primary index and ``backends``.

    ``backends`` expose ``manager.search(vector, k)`` (a :class:`DatasetShardBackend`).
    """
    if not backends:
        raise AttachError("No dataset backends to attach")
    store = system.vector_store
    original = store.search
    lock = threading.Lock()

    def search(vector, k=None):
        if vector is None:
            return [], []
        if k is None:
            k = default_k
        if k is None:
            from cache.config import settings
            k = int(settings.TOP_K)
        k = int(k)
        if k <= 0:
            return [], []
        parts = [original(vector, k)]
        for backend in backends:
            with lock:
                parts.append(backend.manager.search(vector, k))
        return merge_results(parts, k)

    store.search = search
    return AttachHandle(system=system, original_search=original)


def attach_registered_datasets(system, root=None, *, build_backend: Optional[Callable] = None,
                               allow_partial: bool = True) -> List[Dict[str, Any]]:
    """Attach every registered dataset that passes the consistency gate.

    Returns one result dict per registry entry: ``{"dataset", "status", "attached",
    "reason"?}``.  Entries that fail the gate are *skipped with a reason* (never
    attached half-way); the rest are attached.  ``build_backend(entry, root)`` is
    injectable for tests.
    """
    if root is None:
        from retrieval.dataset_shards.backend import shard_root
        from cache.config import settings
        root = shard_root(Path(settings.DB_PATH).resolve().parent)
    root = Path(root)
    registry = load_registry(root)
    results: List[Dict[str, Any]] = []
    backends = []
    for ledger_id, entry in sorted(registry["datasets"].items()):
        outcome = {"dataset": entry.get("dataset"), "ledger_id": ledger_id, "status": entry.get("status"), "attached": False}
        results.append(outcome)
        try:
            if entry.get("status") == "partial" and not allow_partial:
                raise AttachError("dataset is partial and partial attach is disabled")
            builder = build_backend or _default_backend
            backend = builder(entry, root)
            counts = check_consistency(system.db, backend, entry)
            backends.append(backend)
            outcome.update(attached=True, **counts)
            if entry.get("status") == "partial":
                debug(f"[attach] dataset {entry.get('dataset')!r} is PARTIAL ({counts['committed']:,} records); resume its ingestion to complete it")
        except Exception as exc:                       # one bad dataset must not hide the others
            outcome["reason"] = f"{type(exc).__name__}: {exc}"
            debug(f"[attach] skipped {entry.get('dataset')!r}: {outcome['reason']}")
    if backends:
        handle = attach_dataset_shards(system, backends)
        system.dataset_attach = handle
    return results


def _default_backend(entry: Dict[str, Any], root: Path):
    from retrieval.dataset_shards.backend import DatasetShardBackend
    return DatasetShardBackend(
        root=root,
        dataset_id=str(entry["dataset_id"]),
        shard_size=int(entry["shard_size"]),
        dimension=int(entry["dimension"]),
        source_fingerprint_value=str(entry["source_fingerprint"]),
    )


__all__ = [
    "AttachError", "AttachHandle", "REGISTRY_FILENAME", "attach_dataset_shards", "attach_registered_datasets",
    "check_consistency", "ledger_counts", "load_registry", "merge_results", "register_dataset",
    "registry_path", "unregister_dataset",
]
