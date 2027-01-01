"""
FTS5-backed twins of the ``fusion`` and ``hydra`` workers.

The legacy workers are not modified. These classes reuse them wholesale and
only swap the sparse head:

    legacy:   FAISS + BM25Worker(in-memory BM25 + InvertedIndex)
    here:     FAISS + Fts5SparseWorker(SQLite FTS5, disk resident)

Because ``Fts5FusionWorker`` is a ``FusionWorker`` and ``Fts5HydraWorker`` is a
``HydraFusionWorker``, the fusion maths (RRF; Hydra's dense/sparse/graph early
fusion + second pass), settings (``RRF_K``, ``HYDRA_*``, ``SECOND_PASS_*``) and
diagnostics shape are identical. A/B runs differ only in the lexical head.
Diagnostics label the sparse head ``fts5`` instead of ``bm25``.

Sharding is intentionally ignored: FAISS and FTS5 are single global indexes, so
one task per query returns the global top-k. Running one task per shard only
repeats the same search.
"""

from __future__ import annotations

import time
from typing import Any, Dict

from cache.config import settings
from core.logger import debug

from retrieval.fts5_index import Fts5Index

from .hydra import HydraFusionWorker, SecondPassWorker
from .workers import FusionWorker, Worker

_RENAMES = {
    "bm25": "fts5",
    "bm25_rank": "fts5_rank",
    "bm25_score": "fts5_score",
    "bm25_raw": "fts5_raw",
    "bm25_count": "fts5_count",
}


class _Callable:
    """Adapt a registered scheduler handler to the ``.process`` interface."""

    def __init__(self, resolver):
        self._resolver = resolver

    def process(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._resolver()(payload)


def _relabel(value: Any) -> Any:
    """Rename sparse-head keys bm25* -> fts5* throughout a diagnostics tree."""
    if isinstance(value, dict):
        return {_RENAMES.get(k, k): _relabel(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_relabel(v) for v in value]
    return value


class Fts5SparseWorker(Worker):
    """Drop-in for ``BM25Worker`` on top of SQLite FTS5."""

    def __init__(self, db):
        self.index = Fts5Index(db)

    def process(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        start = time.perf_counter()
        tokens = payload.get("tokens") or []

        try:
            limit = int(payload.get("limit", settings.TOP_K))
        except (TypeError, ValueError):
            limit = int(settings.TOP_K)

        if limit <= 0 or not tokens:
            return {"source": "fts5", "candidates": [], "count": 0}

        candidates, info = self.index.search(
            tokens,
            limit,
            payload.get("weighted_phrases") or [],
        )

        elapsed = (time.perf_counter() - start) * 1000.0
        debug(f"Fts5SparseWorker: {elapsed:.2f}ms, count={len(candidates)}")

        return {
            "source": "fts5",
            "candidates": candidates,
            "count": len(candidates),
            "diagnostics": {**info, "elapsed_ms": round(elapsed, 3)},
        }


class Fts5FusionWorker(FusionWorker):
    """RRF over FAISS + FTS5. Same behaviour as ``FusionWorker``."""

    def process(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        result = super().process(payload)
        result["source"] = "fts5_fusion"
        if "diagnostics" in result:
            result["diagnostics"] = _relabel(result["diagnostics"])
        return result


class Fts5HydraWorker(HydraFusionWorker):
    """Hydra early fusion over FAISS + FTS5 + graph. Same behaviour as ``HydraFusionWorker``."""

    def process(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        result = super().process(payload)
        result["source"] = "fts5_hydra"
        if "diagnostics" in result:
            result["diagnostics"] = _relabel(result["diagnostics"])
        return result


def build_fusion(system) -> Fts5FusionWorker:
    handlers = system.scheduler.handlers
    return Fts5FusionWorker(
        _Callable(lambda: handlers["faiss"]),
        Fts5SparseWorker(system.db),
        getattr(settings, "FUSION_SEMANTIC_WEIGHT", 0.5),
    )


def build_hydra(system) -> Fts5HydraWorker:
    handlers = system.scheduler.handlers
    graph = (
        _Callable(lambda: handlers["graph"]) if "graph" in handlers else None
    )
    return Fts5HydraWorker(
        _Callable(lambda: handlers["faiss"]),
        Fts5SparseWorker(system.db),
        graph,
        SecondPassWorker(system.db),
    )


__all__ = [
    "Fts5SparseWorker",
    "Fts5FusionWorker",
    "Fts5HydraWorker",
    "build_fusion",
    "build_hydra",
]
