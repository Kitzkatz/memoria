"""Durable resume points.

A checkpoint is the count of source records whose memories, source-ledger rows
and embedding journal frame are *all* committed.  The table layout matches
``db/schema.py`` (``ingestion_checkpoints``).  Validation is strict: a checkpoint is
honoured only when its dataset namespace and source fingerprint still match
(one legacy metadata-only fingerprint form is still accepted for older state).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from . import fingerprint as _fp

CHECKPOINT_COLUMNS = (
    "dataset_id", "source_path", "source_fingerprint",
    "committed_records", "last_source_id", "updated_at",
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ingestion_checkpoints (
    dataset_id TEXT PRIMARY KEY,
    source_path TEXT NOT NULL,
    source_fingerprint TEXT NOT NULL,
    committed_records INTEGER NOT NULL,
    last_source_id TEXT,
    updated_at TEXT NOT NULL
)
"""


class CheckpointError(RuntimeError):
    """Resuming would be unsafe (wrong source, changed file, corrupt value)."""


class CheckpointStore:
    """Read/validate checkpoints through an object exposing ``.conn`` and ``.lock``."""

    def __init__(self, db):
        self.db = db

    def ensure_schema(self) -> None:
        """Create the table if absent (the real DB layer already does this)."""
        with self.db.lock:
            self.db.conn.execute(SCHEMA_SQL)
            self.db.conn.commit()

    def get(self, dataset_id: str) -> Optional[dict]:
        with self.db.lock:
            row = self.db.conn.execute(
                f"SELECT {', '.join(CHECKPOINT_COLUMNS)} FROM ingestion_checkpoints WHERE dataset_id = ?",
                (dataset_id,),
            ).fetchone()
        if row is None:
            return None
        if hasattr(row, "keys"):
            return dict(row)
        return dict(zip(CHECKPOINT_COLUMNS, row))

    @staticmethod
    def validate(checkpoint: Optional[dict], source_path, fingerprint: str) -> None:
        """Reject a checkpoint that belongs to a different (or changed) source."""
        if checkpoint is None:
            return
        expected_path = str(Path(source_path).resolve())
        if checkpoint["source_path"] != expected_path:
            raise CheckpointError(
                "Ingestion checkpoint source path mismatch.\n"
                f"  Checkpoint: {checkpoint['source_path']}\n"
                f"  Current:    {expected_path}"
            )
        if checkpoint["source_fingerprint"] != fingerprint:
            # Older checkpoints stored the metadata-only fingerprint; accept that
            # exact identity once (the next committed batch upgrades it).
            if checkpoint["source_fingerprint"] != _fp.legacy_fingerprint(source_path):
                raise CheckpointError(
                    "Ingestion checkpoint source fingerprint mismatch.\n"
                    "The corpus file may have changed since the previous run.\n"
                    "Do not resume against a different source file."
                )
        committed = checkpoint["committed_records"]
        if not isinstance(committed, int) or committed < 0:
            raise CheckpointError(f"Invalid checkpoint committed_records value: {committed!r}")

    def load_validated(self, dataset_id: str, source_path, fingerprint: str) -> Optional[dict]:
        checkpoint = self.get(dataset_id)
        self.validate(checkpoint, source_path, fingerprint)
        return checkpoint

    def committed(self, dataset_id: str) -> int:
        checkpoint = self.get(dataset_id)
        return int(checkpoint["committed_records"]) if checkpoint else 0


__all__ = ["CheckpointStore", "CheckpointError", "SCHEMA_SQL", "CHECKPOINT_COLUMNS"]
