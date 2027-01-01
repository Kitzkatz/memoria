"""Shared plumbing for the FTS5 worker plugins (not itself a plugin).

The loader builds plugins before the scheduler is attached to the system, so
the real worker (which needs the scheduler's FAISS/graph handlers) is created
lazily on first use. The FTS5 index itself is made current at bind time so the
sync triggers exist before any ingestion.
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, List


class Fts5Plugin:
    def __init__(self, name: str, factory: Callable[[Any], Any]):
        self.name = name
        self._factory = factory
        self._system = None
        self._worker = None
        self._lock = threading.Lock()

    def bind(self, system) -> None:
        from retrieval.fts5_index import ensure_fts5

        self._system = system
        self._worker = None
        db = system.db
        ensure_fts5(db.conn, db.lock)

    def _get_worker(self):
        worker = self._worker
        if worker is None:
            if self._system is None:
                raise RuntimeError(f"Worker plugin '{self.name}' was not bound to a system")
            with self._lock:
                if self._worker is None:
                    self._worker = self._factory(self._system)
                worker = self._worker
        return worker

    def shutdown(self) -> None:
        worker = self._worker
        shutdown = getattr(worker, "shutdown", None)
        if callable(shutdown):
            shutdown()
        self._worker = None

    def build_tasks(self, context: Dict[str, Any]) -> List[Dict[str, Any]]:
        # FAISS and FTS5 are single global indexes: one task per query, not
        # one per shard.
        if int(context.get("shard_id", 0) or 0) != 0:
            return []
        top_k = context.get("top_k", 50)
        return [{
            "source": self.name,
            "payload": {
                "vector": context.get("vector"),
                "tokens": list(context.get("tokens") or []),
                "weighted_phrases": list(context.get("weighted_phrases") or []),
                "entities": list(context.get("entities") or []),
                "depth": context.get("graph_depth", 2),
                "graph_limit": context.get("graph_limit"),
                "top_k": top_k,
                "shard_id": 0,
                "num_shards": 1,
            },
        }]

    def process(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._get_worker().process(payload)
