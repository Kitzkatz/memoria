"""Duplicate handling for ingestion.

Two policies, chosen with ``--on-duplicate``:

``error`` (default)
    A duplicate source id is a data problem, not something to guess about.  The
    pipeline checks every batch *before* it is embedded or journaled -- against the
    batch itself, the still-uncommitted in-flight batch and the committed source
    ledger -- and stops with :class:`DuplicateRecordError`.  Nothing partial is
    written, and a resumed run does not get stuck on an orphan journal frame.

``skip``
    :func:`dedupe_stream` drops later occurrences of an id (and, with
    ``--dedupe-text``, of identical text).  It is a pure function of the source, so a
    resumed run replays the same stream and the checkpoint position stays exact.
    Memory is bounded by ``max_entries`` (derived from available RAM); a source with
    more distinct keys than that fails loudly rather than silently letting
    duplicates through.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable, Iterator, Optional, Tuple

POLICIES = ("error", "skip")
BYTES_PER_ENTRY = 120          # conservative size of one hashed key in a Python set


class DuplicateRecordError(RuntimeError):
    """A source contains a duplicate record id and the policy is ``error``."""


class DedupeCapacityError(RuntimeError):
    """The skip-duplicates memory budget was exhausted."""


@dataclass
class DedupeStats:
    seen: int = 0
    dropped_ids: int = 0
    dropped_text: int = 0

    @property
    def dropped(self) -> int:
        return self.dropped_ids + self.dropped_text


def _key(value: str) -> int:
    return int.from_bytes(hashlib.blake2b(value.encode("utf-8", "surrogatepass"), digest_size=16).digest(), "big")


def dedupe_stream(
    records: Iterable[Tuple[str, str]],
    *,
    stats: Optional[DedupeStats] = None,
    by_text: bool = False,
    max_entries: int = 10_000_000,
) -> Iterator[Tuple[str, str]]:
    """Yield each ``(id, text)`` record once, dropping later duplicates deterministically."""
    stats = stats if stats is not None else DedupeStats()
    seen_ids = set()
    seen_text = set()
    for doc_id, text in records:
        stats.seen += 1
        doc_id = str(doc_id)
        key = _key(doc_id)
        if key in seen_ids:
            stats.dropped_ids += 1
            continue
        if by_text:
            text_key = _key(text.strip())
            if text_key in seen_text:
                stats.dropped_text += 1
                continue
            seen_text.add(text_key)
        seen_ids.add(key)
        if len(seen_ids) + len(seen_text) > max_entries:
            raise DedupeCapacityError(
                f"More than {max_entries:,} distinct keys: --on-duplicate skip would exceed its memory "
                "budget. De-duplicate the source first, raise --dedupe-max-keys, or use --on-duplicate error "
                "on a source that is already unique."
            )
        yield doc_id, text


def max_entries_for_memory(available_mib: float, fraction: float = 0.05) -> int:
    """Key budget that stays within ``fraction`` of available memory (at least 100k)."""
    return max(100_000, int(available_mib * 1024 * 1024 * fraction / BYTES_PER_ENTRY))


def make_ledger_duplicate_check(db, ledger_dataset_id: str, chunk: int = 500):
    """``ids -> set of ids already committed to this dataset's source ledger``."""
    def check(ids):
        ids = list(ids)
        found = set()
        for start in range(0, len(ids), chunk):
            part = ids[start:start + chunk]
            marks = ",".join("?" * len(part))
            with db.lock:
                rows = db.conn.execute(
                    f"SELECT source_id FROM ingestion_documents WHERE dataset_id = ? AND source_id IN ({marks})",
                    (ledger_dataset_id, *part),
                ).fetchall()
            found.update(row[0] for row in rows)
        return found
    return check


__all__ = [
    "BYTES_PER_ENTRY", "DedupeCapacityError", "DedupeStats", "DuplicateRecordError", "POLICIES",
    "dedupe_stream", "make_ledger_duplicate_check", "max_entries_for_memory",
]
