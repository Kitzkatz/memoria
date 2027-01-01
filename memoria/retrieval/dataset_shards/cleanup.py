"""Shard cleanup: preview, validate, delete and record. The only place shard data is removed.

Kinds of file, per shard:

``journal``  embedding journal of a retired shard. Removable while the Flat source
             still matches its retirement checksum, or once the published index covers it.
``stage``    staged IVF-PQ file that duplicates a kept Flat source.
``source``   a Flat index, an only-remaining stage, or a preserved ``.prev`` stage.
             Never removed automatically.

``stage`` and ``source`` require a checksum-verified published index covering the shard.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

from cache.config import settings
from memclamp.budget import OVERRIDE_NAME, REPORT_NAME

LOCK_NAME = ".maintenance.lock"
RECORD_NAME = "deletions.jsonl"


class CleanupError(RuntimeError):
    pass


def dataset_dir(backend) -> Path:
    return backend.manager._consolidation_root().parent


# ----------------------------------------------------------------- locking

def _try_lock(handle) -> bool:
    try:
        try:
            import fcntl
        except ImportError:                      # Windows
            import msvcrt
            handle.seek(1024)                    # lock a byte past the label so it stays readable
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


@contextmanager
def maintenance_lock(backend, activity: str):
    """One writer at a time per dataset. The OS releases the lock if the process dies."""
    path = dataset_dir(backend) / LOCK_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+", encoding="utf-8") as handle:
        if not _try_lock(handle):
            raise CleanupError(f"Dataset is busy ({running_activity(backend) or 'another process'}); try again later.")
        handle.seek(0)
        handle.truncate()
        handle.write(activity)
        handle.flush()
        yield


def running_activity(backend):
    """The activity holding the lock, or ``None``."""
    path = dataset_dir(backend) / LOCK_NAME
    if not path.is_file():
        return None
    with open(path, "r+", encoding="utf-8") as handle:
        if _try_lock(handle):
            return None
        handle.seek(0)
        return handle.read(64) or "busy"


# ----------------------------------------------------------------- planning

def published_marker(backend, *, verify: bool = True):
    """The published marker if the index passes structural (and, with ``verify``, checksum) checks."""
    manager = backend.manager
    if not manager.has_valid_consolidated_index():
        return None
    try:
        marker = json.loads((manager._consolidation_root() / "published.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return marker if not verify or manager._verify_published_integrity(marker) else None


def plan_cleanup(backend, *, include_sources: bool = False, verify: bool = True) -> dict:
    """Read-only. Returns ``{"items", "kept", "bytes", "token"}``.

    ``verify=False`` skips content hashes for a cheap estimate; never delete from such a plan.
    """
    manager = backend.manager
    marker = published_marker(backend, verify=verify)
    items, kept = [], []

    def add(kind, shard_id, path):
        stat = path.stat()
        items.append({"kind": kind, "shard_id": shard_id, "path": str(path),
                      "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})

    for manifest in backend.catalog.list_shards():
        shard_id = manifest["shard_id"]
        retirement = backend._load_retirement(shard_id)
        if retirement is None:
            continue                                    # live shard: nothing is removable
        count = int(manifest.get("record_count", 0))
        span = int(retirement.get("end_offset", -1)) - int(retirement.get("start_offset", -1))
        if (not backend.lifecycle.verify_shard(shard_id)["valid"] or manifest.get("status") != "sealed"
                or int(retirement.get("record_count", -1)) != count or span != count):
            kept.append(f"{shard_id}: catalog manifest and retirement record disagree; keeping this shard's files")
            continue
        shard = backend.catalog._shard_path(shard_id)
        flat = shard / manager.index_filename
        flat_ok = flat.is_file() and (not verify or manager._sha256(flat) == retirement.get("index_sha256"))
        item = (marker or {}).get("shards", {}).get(shard_id, {})
        covered = (bool(item)
                   and int(item.get("count", -1)) == int(manifest.get("record_count", 0))
                   and item.get("ids_sha256") == retirement.get("ids_sha256"))
        if flat.is_file() and not flat_ok:
            kept.append(f"{shard_id}: Flat index differs from its retirement checksum; keeping this shard's files")
            continue

        journal = shard / backend.journal.filename
        if journal.is_file():
            if flat_ok or covered:
                add("journal", shard_id, journal)
            else:
                kept.append(f"{shard_id}: journal kept (no verified copy of its vectors)")

        stage, meta = manager._stage_path(shard_id), manager._stage_meta_path(shard_id)
        previous = sorted(stage.parent.glob(f"{shard_id}*.prev")) if stage.parent.is_dir() else []
        if not covered:
            if stage.is_file() or flat.is_file():
                kept.append(f"{shard_id}: no verified published index covers this shard")
            continue
        for path in (meta, stage):          # a stage without metadata is recoverable; the reverse is not
            if path.is_file():
                if flat_ok:
                    add("stage", shard_id, path)
                elif include_sources:
                    add("source", shard_id, path)
        if include_sources:
            for path in previous + ([flat] if flat_ok else []):
                add("source", shard_id, path)

    digest = hashlib.sha256(json.dumps(
        [(i["path"], i["size"], i["mtime_ns"]) for i in items]).encode()).hexdigest()[:12]
    return {"verified": verify, "items": items, "kept": kept, "bytes": sum(i["size"] for i in items), "token": digest}


# ----------------------------------------------------------------- deletion

def _record(path: Path, value: dict) -> None:
    value = dict(value, time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def apply_cleanup(backend, plan: dict, *, reason: str) -> int:
    """Delete exactly the files in ``plan``. The caller holds the maintenance lock."""
    if not getattr(settings, "SHARD_DELETION_ENABLED", False):
        raise CleanupError("Deletion is disabled (SHARD_DELETION_ENABLED = false). Nothing was removed.")
    if not plan["verified"]:
        raise CleanupError("Refusing to delete from an unverified plan.")
    if not plan["items"]:
        return 0
    record = dataset_dir(backend) / RECORD_NAME
    _record(record, {"event": "intent", "reason": reason, "token": plan["token"],
                     "files": [{"path": i["path"], "size": i["size"]} for i in plan["items"]]})
    removed = 0
    for item in plan["items"]:
        path = Path(item["path"])
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (item["size"], item["mtime_ns"]):
            raise CleanupError(f"{path} changed since the preview; stopped after {removed} file(s).")
        path.unlink()
        backend._fsync_directory(path.parent)
        _record(record, {"event": "deleted", "token": plan["token"], "path": str(path), "size": item["size"]})
        removed += 1
    return removed


def set_clamp(backend, mib):
    """Persist (``None`` removes) the dataset's clamp; a running job reads it at its next batch boundary."""
    path = dataset_dir(backend) / OVERRIDE_NAME
    if mib is None:
        path.unlink(missing_ok=True)
        return
    if mib <= 0:
        raise CleanupError("The clamp must be a positive number of MiB.")
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(f"{int(mib)}\n", encoding="ascii")
    os.replace(partial, path)


# ----------------------------------------------------------------- status

def shard_status(backend, *, complete: bool) -> dict:
    manager = backend.manager
    manifests = backend.catalog.list_shards()
    marker = published_marker(backend, verify=False)
    covered = set((marker or {}).get("shards", {}))
    retired = [m["shard_id"] for m in manifests if backend._load_retirement(m["shard_id"]) is not None]
    activity = running_activity(backend)
    auto = bool(getattr(settings, "SHARD_AUTO_CONSOLIDATION", False))
    manual = bool(getattr(settings, "SHARD_MANUAL_CONSOLIDATION", True))
    staged = any(manager._stage_path(s).is_file() for s in retired)
    if activity:
        state = f"running ({activity})"
    elif marker:
        state = "published"
    elif staged:
        state = "paused (unfinished; run shard-consolidate to resume)"
    elif not (auto or manual):
        state = "disabled"
    elif complete and len(retired) > 1:
        state = "recommended"
    else:
        state = "idle"
    redundant = plan_cleanup(backend, verify=False)
    everything = plan_cleanup(backend, include_sources=True, verify=False)
    sources = [i for i in everything["items"] if i["kind"] == "source"]
    try:
        report = json.loads((dataset_dir(backend) / REPORT_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        report = None
    clamp_mib, clamp_source = manager.budget.configured()
    return {
        "memory_clamp_mib": clamp_mib,
        "memory_clamp_source": clamp_source,
        "mmap_enabled": bool(getattr(settings, "SHARD_MMAP", True)),
        "last_memory_report": report,
        "consolidation": state,
        "automatic_consolidation": auto,
        "manual_consolidation": manual,
        "automatic_cleanup": bool(getattr(settings, "SHARD_AUTO_CLEANUP", False)),
        "deletion_enabled": bool(getattr(settings, "SHARD_DELETION_ENABLED", False)),
        "cleanup_confirmation": bool(getattr(settings, "SHARD_CLEANUP_CONFIRMATION", True)),
        "shards": len(manifests),
        "eligible_for_consolidation": len([s for s in retired if s not in covered]),
        "sources_retained": sum((backend.catalog._shard_path(m["shard_id"]) / manager.index_filename).is_file()
                                for m in manifests),
        "eligible_for_cleanup": len({i["shard_id"] for i in redundant["items"]}),
        "cleanup_bytes": redundant["bytes"],
        "shards_with_removable_sources": len({i["shard_id"] for i in sources}),
        "removable_source_bytes": sum(i["size"] for i in sources),
    }
