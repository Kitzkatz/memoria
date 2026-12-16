"""Memoria mass-ingestion subsystem.

The checkpointed, journaled, sharded, pipelined ingestion architecture that was
proven on a 138-million-record ingestion, packaged as a reusable,
source-agnostic subsystem:

    sources      -- streaming readers (TSV / JSONL / JSON array, plain/gz/bz2/xz,
                    ordered shard directories)
    fingerprint  -- source identity (edge-sample / full SHA-256 / legacy) and
                    checkpoint namespaces
    checkpoint   -- durable resume points + validation
    timing       -- stage timers, rolling windows, critical-path reports
    pipeline     -- the bounded embed/journal/SQLite/FAISS/FTS5 pipeline
    profiles     -- default settings-profile selection (bulk_ingest for large sources)

Submodules are imported lazily so that ``import massingest`` stays cheap and so
``massingest.profiles`` can run before ``cache.config`` exists.
"""
from __future__ import annotations

import importlib

__all__ = [
    "profiles", "sources", "fingerprint", "checkpoint", "timing", "pipeline",
    "backends", "cli",
]


def __getattr__(name):
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(name)
