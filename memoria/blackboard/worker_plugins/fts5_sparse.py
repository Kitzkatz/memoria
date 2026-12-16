"""``fts5_sparse``: pure SQLite-FTS5 retrieval (no dense, no graph, no fusion).

Enable with ``WORKERS_TO_USE = ["fts5_sparse"]`` or, in any adapter,
``--retrieval-mode worker:fts5_sparse``. Tune with ``FTSW_QUERY_MODE`` / ``FTSW_LIMIT`` /
``FTSW_MAX_TERMS``.
"""

from typing import Any, Dict, List

from blackboard.worker_plugins._fts5_base import Fts5Plugin


class Fts5SparsePlugin(Fts5Plugin):
    def build_tasks(self, context: Dict[str, Any]) -> List[Dict[str, Any]]:
        # FTS5 is one global index: one task per query, not one per shard.
        if int(context.get("shard_id", 0) or 0) != 0:
            return []
        return [{
            "source": self.name,
            "payload": {
                "tokens": list(context.get("tokens") or []),
                "weighted_phrases": list(context.get("weighted_phrases") or []),
                "limit": context.get("top_k", 50),
                "shard_id": 0,
                "num_shards": 1,
            },
        }]


def _factory(system):
    from blackboard.fts5_pure import build_sparse

    return build_sparse(system)


WORKER = Fts5SparsePlugin("fts5_sparse", _factory)
