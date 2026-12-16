"""Source identity and checkpoint namespaces.

A source is identified by content, not by path or timestamp alone: a single file
by size, mtime and the SHA-256 of its head and tail, a shard directory by the
full SHA-256 of every shard in natural order. A checkpoint is only honoured when
the fingerprint it was written under still matches.

    * ``FingerprintMemo``: per-file SHA-256 results are reused when a file's
      ``(size, mtime_ns)`` is unchanged, so resuming a many-shard run does not
      re-read every byte (optionally persisted to a JSON sidecar).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

from . import sources as _sources

GENERIC_KIND = "shard_set_full_sha256_v1"
EDGE_SAMPLE_BYTES = 1024 * 1024
HASH_CHUNK_BYTES = 8 * 1024 * 1024


def _digest_json(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def edge_sample_fingerprint(path) -> str:
    """Fast identity for a single file: size, mtime and SHA-256 of head+tail 1 MiB."""
    path = Path(path).resolve()
    stat = path.stat()
    with path.open("rb") as handle:
        head = handle.read(EDGE_SAMPLE_BYTES)
        if stat.st_size > EDGE_SAMPLE_BYTES:
            handle.seek(max(0, stat.st_size - EDGE_SAMPLE_BYTES))
        tail = handle.read(EDGE_SAMPLE_BYTES)
    return _digest_json({
        "path": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "edge_sample_sha256": hashlib.sha256(head + tail).hexdigest(),
    })


def legacy_fingerprint(path) -> str:
    """Version-1 metadata-only fingerprint used by pre-journal checkpoints."""
    path = Path(path).resolve()
    stat = path.stat()
    return _digest_json({"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})


def full_sha256_file(path, chunk_size: int = HASH_CHUNK_BYTES) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class FingerprintMemo:
    """Remember full-file hashes keyed by ``(resolved path, size, mtime_ns)``."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self._entries: Dict[str, dict] = {}
        self.hits = 0
        self.misses = 0
        if self.path and self.path.is_file():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("version") == 1:
                    self._entries = dict(data.get("files", {}))
            except (OSError, ValueError):
                self._entries = {}

    def sha256(self, path, hasher: Callable[[Path], str] = full_sha256_file) -> Tuple[str, bool]:
        path = Path(path).resolve()
        stat = path.stat()
        key = str(path)
        entry = self._entries.get(key)
        if entry and entry.get("size") == stat.st_size and entry.get("mtime_ns") == stat.st_mtime_ns:
            self.hits += 1
            return entry["sha256"], True
        digest = hasher(path)
        self.misses += 1
        self._entries[key] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": digest}
        return digest, False

    def save(self) -> None:
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(json.dumps({"version": 1, "files": self._entries}, sort_keys=True), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            pass


def source_fingerprint(
    path,
    *,
    memo: Optional[FingerprintMemo] = None,
    progress: Optional[Callable[[int, int, str, bool], None]] = None,
) -> str:
    """Fingerprint one file or an ordered shard directory.

    ``progress(index, total, name, from_cache)`` is called once per shard so a
    UI can show the current source-shard verification progress.
    """
    path = Path(path).resolve()
    if not path.is_dir():
        return edge_sample_fingerprint(path)

    memo = memo or FingerprintMemo()
    files = _sources.resolve_generic_shards(path)

    payloads = []
    for index, item in enumerate(files, start=1):
        stat = item.stat()
        digest, cached = memo.sha256(item)
        if progress:
            progress(index, len(files), item.name, cached)
        payloads.append({"name": item.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": digest})
    memo.save()

    return _digest_json({"kind": GENERIC_KIND, "directory": str(path), "files": payloads})


def checkpoint_dataset_id(dataset: str, corpus_path) -> str:
    """Stable checkpoint namespace for a file or shard directory."""
    resolved = str(Path(corpus_path).resolve())
    return f"{dataset}:{hashlib.sha256(resolved.encode('utf-8')).hexdigest()[:16]}"


__all__ = [
    "FingerprintMemo", "source_fingerprint", "edge_sample_fingerprint",
    "legacy_fingerprint", "full_sha256_file", "checkpoint_dataset_id",
]
