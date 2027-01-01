"""Crash-recoverable append-only embedding journal for physical dataset shards.

Each committed ingestion batch is written and fsynced before its database
checkpoint is committed. Frames are independently checksummed. A partial tail
left by a process crash is truncated on the next open; corruption in the middle
of a journal is reported rather than silently discarded.

The journal stores source IDs rather than database IDs because the database
allocates memory IDs inside its transaction. The source ledger resolves those
IDs during recovery.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np

from retrieval.dataset_shards.catalog import DatasetShardCatalog


JOURNAL_VERSION = 1
_MAGIC = b"MSJ1"
_HEADER = struct.Struct(">4sQQ32s")


@dataclass(frozen=True)
class JournalFrame:
    shard_id: str
    start_offset: int
    record_count: int
    dimension: int
    file_offset: int
    metadata_bytes: int
    vector_bytes: int
    metadata: Dict

    @property
    def end_offset(self) -> int:
        return self.start_offset + self.record_count


class DatasetShardJournal:
    """Append-only, checksummed vector journal for a DatasetShardCatalog."""

    def __init__(
        self,
        catalog: DatasetShardCatalog,
        filename: str = "embeddings.journal",
    ):
        if not isinstance(catalog, DatasetShardCatalog):
            raise TypeError("catalog must be a DatasetShardCatalog")
        if (
            not isinstance(filename, str)
            or not filename
            or Path(filename).name != filename
        ):
            raise ValueError("filename must be a plain filename")

        self.catalog = catalog
        self.catalog.initialize()
        self.filename = filename
        self._frames: Dict[str, List[JournalFrame]] = {}
        self._scan_sizes: Dict[str, int] = {}

    def path_for(self, shard_id: str) -> Path:
        manifest = self.catalog.get_shard(shard_id)
        if manifest is None:
            raise KeyError(f"Unknown shard: {shard_id}")
        return self.catalog._shard_path(shard_id) / self.filename

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        try:
            fd = os.open(str(path), os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass

    @staticmethod
    def _validate_metadata(metadata: Dict, shard_id: str) -> Tuple[int, int, int]:
        if not isinstance(metadata, dict):
            raise RuntimeError("Embedding journal metadata is not an object")
        if metadata.get("journal_version") != JOURNAL_VERSION:
            raise RuntimeError("Unsupported embedding journal version")
        if metadata.get("shard_id") != shard_id:
            raise RuntimeError("Embedding journal shard identity mismatch")

        start = metadata.get("start_offset")
        count = metadata.get("record_count")
        dimension = metadata.get("dimension")
        source_ids = metadata.get("source_ids")

        for name, value, minimum in (
            ("start_offset", start, 0),
            ("record_count", count, 1),
            ("dimension", dimension, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise RuntimeError(f"Invalid embedding journal {name}: {value!r}")

        if not isinstance(source_ids, list) or len(source_ids) != count:
            raise RuntimeError("Embedding journal source ID count mismatch")
        if any(not isinstance(value, str) or not value for value in source_ids):
            raise RuntimeError("Embedding journal contains an invalid source ID")
        if len(set(source_ids)) != len(source_ids):
            raise RuntimeError("Embedding journal contains duplicate source IDs")

        return start, count, dimension

    @staticmethod
    def _is_zero_from(handle, offset: int) -> bool:
        handle.seek(offset)
        while chunk := handle.read(1 << 20):
            if chunk.count(0) != len(chunk):
                return False
        return True

    def scan(self, shard_id: str, *, truncate_partial_tail: bool = True) -> List[JournalFrame]:
        """Read frame metadata without loading vector payloads or hashing them."""
        path = self.path_for(shard_id)
        if not path.exists():
            self._frames[shard_id] = []
            self._scan_sizes[shard_id] = 0
            return []

        current_size = path.stat().st_size
        if self._scan_sizes.get(shard_id) == current_size and shard_id in self._frames:
            return list(self._frames[shard_id])

        mode = "r+b" if truncate_partial_tail else "rb"
        frames: List[JournalFrame] = []
        file_size = path.stat().st_size
        offset = 0
        last_start = -1

        with path.open(mode) as handle:
            while offset < file_size:
                handle.seek(offset)
                header = handle.read(_HEADER.size)

                if len(header) < _HEADER.size:
                    if truncate_partial_tail:
                        handle.truncate(offset)
                        handle.flush()
                        os.fsync(handle.fileno())
                        file_size = offset
                        break
                    raise RuntimeError(f"Truncated journal header: {path} at {offset}")

                magic, metadata_len, vector_len, digest = _HEADER.unpack(header)
                if magic != _MAGIC:
                    # A power cut can extend the file without its data reaching disk. An all-zero
                    # tail holds nothing, so it is the same case as a short tail.
                    if truncate_partial_tail and self._is_zero_from(handle, offset):
                        handle.truncate(offset)
                        handle.flush()
                        os.fsync(handle.fileno())
                        file_size = offset
                        break
                    raise RuntimeError(f"Invalid journal frame marker: {path} at {offset}")
                if metadata_len <= 0 or vector_len <= 0:
                    raise RuntimeError(f"Invalid journal frame lengths: {path} at {offset}")

                frame_end = offset + _HEADER.size + metadata_len + vector_len
                if frame_end > file_size:
                    if truncate_partial_tail:
                        handle.truncate(offset)
                        handle.flush()
                        os.fsync(handle.fileno())
                        file_size = offset
                        break
                    raise RuntimeError(f"Truncated journal payload: {path} at {offset}")

                metadata_bytes = handle.read(metadata_len)
                try:
                    metadata = json.loads(metadata_bytes.decode("utf-8"))
                except Exception as exc:
                    raise RuntimeError(
                        f"Invalid journal metadata: {path} at {offset}"
                    ) from exc

                start, count, dimension = self._validate_metadata(metadata, shard_id)
                if vector_len != count * dimension * np.dtype(np.float32).itemsize:
                    raise RuntimeError(f"Journal vector length mismatch: {path} at {offset}")
                if start <= last_start:
                    raise RuntimeError(f"Journal offsets are not strictly increasing: {path}")

                frames.append(JournalFrame(
                    shard_id=shard_id,
                    start_offset=start,
                    record_count=count,
                    dimension=dimension,
                    file_offset=offset,
                    metadata_bytes=metadata_len,
                    vector_bytes=vector_len,
                    metadata=metadata,
                ))

                last_start = start
                offset = frame_end
                handle.seek(offset)

        self._frames[shard_id] = frames
        self._scan_sizes[shard_id] = path.stat().st_size
        return list(frames)

    def append_batch(
        self,
        shard_id: str,
        start_offset: int,
        source_ids,
        vectors,
        *,
        source_fingerprint: str,
    ) -> Tuple[JournalFrame, np.ndarray, bool]:
        """Durably append a batch, or reuse an identical existing frame.

        Returns ``(frame, vectors, reused)``. Existing data at the same source
        offset is reused only when its source IDs, fingerprint, and dimensions
        match exactly.
        """
        if isinstance(start_offset, bool) or not isinstance(start_offset, int) or start_offset < 0:
            raise ValueError("start_offset must be a non-negative integer")
        if not isinstance(source_fingerprint, str) or not source_fingerprint:
            raise ValueError("source_fingerprint is required")

        ids = [str(value) for value in source_ids]
        if not ids or any(not value for value in ids) or len(set(ids)) != len(ids):
            raise ValueError("source_ids must be non-empty and unique")

        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(ids) or matrix.shape[1] <= 0:
            raise ValueError("vectors must be a 2-D matrix matching source_ids")
        matrix = np.ascontiguousarray(matrix, dtype=np.float32)

        existing_frames = self.scan(shard_id)
        for existing in existing_frames:
            if existing.start_offset != start_offset:
                continue
            metadata = existing.metadata
            if (
                metadata.get("source_ids") != ids
                or metadata.get("source_fingerprint") != source_fingerprint
                or existing.dimension != matrix.shape[1]
            ):
                raise RuntimeError(
                    "Conflicting embedding journal batch at source offset "
                    f"{start_offset} in {shard_id}"
                )
            loaded_metadata, loaded_vectors = self.read_frame(existing)
            return existing, loaded_vectors, True

        if existing_frames:
            previous = existing_frames[-1]
            if start_offset < previous.end_offset:
                raise RuntimeError(
                    f"Overlapping embedding journal batch at offset {start_offset}"
                )

        metadata = {
            "journal_version": JOURNAL_VERSION,
            "shard_id": shard_id,
            "start_offset": start_offset,
            "record_count": len(ids),
            "dimension": int(matrix.shape[1]),
            "source_fingerprint": source_fingerprint,
            "source_ids": ids,
        }
        metadata_bytes = json.dumps(
            metadata,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        vector_bytes = matrix.tobytes(order="C")
        digest = hashlib.sha256(metadata_bytes + vector_bytes).digest()
        header = _HEADER.pack(_MAGIC, len(metadata_bytes), len(vector_bytes), digest)

        path = self.path_for(shard_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("ab") as handle:
            offset = handle.tell()
            handle.write(header)
            handle.write(metadata_bytes)
            handle.write(vector_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        self._fsync_directory(path.parent)

        frame = JournalFrame(
            shard_id=shard_id,
            start_offset=start_offset,
            record_count=len(ids),
            dimension=int(matrix.shape[1]),
            file_offset=offset,
            metadata_bytes=len(metadata_bytes),
            vector_bytes=len(vector_bytes),
            metadata=metadata,
        )
        self._frames.setdefault(shard_id, []).append(frame)
        self._scan_sizes[shard_id] = path.stat().st_size
        return frame, matrix, False

    def find_batch(
        self,
        shard_id: str,
        start_offset: int,
        source_ids,
        *,
        source_fingerprint: str,
    ):
        """Load a previously journaled batch for safe retry after a crash."""
        expected_ids = [str(value) for value in source_ids]
        for frame in self.scan(shard_id):
            if frame.start_offset != start_offset:
                continue
            metadata = frame.metadata
            if (
                metadata.get("source_ids") != expected_ids
                or metadata.get("source_fingerprint") != source_fingerprint
            ):
                raise RuntimeError(
                    "Conflicting retry for durable embedding batch at "
                    f"source offset {start_offset}"
                )
            loaded_metadata, vectors = self.read_frame(frame)
            return frame, vectors
        return None

    def read_frame(self, frame: JournalFrame) -> Tuple[Dict, np.ndarray]:
        path = self.path_for(frame.shard_id)
        with path.open("rb") as handle:
            handle.seek(frame.file_offset)
            header = handle.read(_HEADER.size)
            if len(header) != _HEADER.size:
                raise RuntimeError(f"Truncated journal frame in {path}")
            magic, metadata_len, vector_len, expected_digest = _HEADER.unpack(header)
            if magic != _MAGIC:
                raise RuntimeError(f"Invalid journal frame marker in {path}")

            metadata_bytes = handle.read(metadata_len)
            vector_bytes = handle.read(vector_len)
            if len(metadata_bytes) != metadata_len or len(vector_bytes) != vector_len:
                raise RuntimeError(f"Truncated journal frame payload in {path}")

        actual_digest = hashlib.sha256(metadata_bytes + vector_bytes).digest()
        if actual_digest != expected_digest:
            raise RuntimeError(
                f"Embedding journal checksum mismatch: {path} at {frame.file_offset}"
            )

        metadata = json.loads(metadata_bytes.decode("utf-8"))
        self._validate_metadata(metadata, frame.shard_id)
        vectors = np.frombuffer(vector_bytes, dtype=np.float32).reshape(
            metadata["record_count"], metadata["dimension"]
        ).copy()
        return metadata, vectors

    def iter_frames(self, shard_id: str) -> Iterator[Tuple[JournalFrame, Dict, np.ndarray]]:
        for frame in self.scan(shard_id):
            metadata, vectors = self.read_frame(frame)
            yield frame, metadata, vectors

    def forget(self, shard_id: str) -> None:
        """Drop cached frame metadata for a shard."""
        self._frames.pop(shard_id, None)
        self._scan_sizes.pop(shard_id, None)

    def list_frames(self) -> List[JournalFrame]:
        """Frames of unretired shards; a retired shard's journal is never replayed."""
        frames = []
        for manifest in self.catalog.list_shards():
            if (self.catalog._shard_path(manifest["shard_id"]) / "retired.json").is_file():
                continue
            frames.extend(self.scan(manifest["shard_id"]))
        return sorted(frames, key=lambda item: item.start_offset)


__all__ = ["DatasetShardJournal", "JournalFrame", "JOURNAL_VERSION"]
