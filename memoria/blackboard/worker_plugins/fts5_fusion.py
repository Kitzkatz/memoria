"""``fts5_fusion``: FAISS + SQLite FTS5 fused with RRF.

Twin of the built-in ``fusion`` worker with the BM25 head replaced by FTS5.
Enable with ``WORKERS_TO_USE = ["fts5_fusion"]`` (requires USE_BLACKBOARD).
"""

from blackboard.worker_plugins._fts5_base import Fts5Plugin


def _factory(system):
    from blackboard.fts5_workers import build_fusion

    return build_fusion(system)


WORKER = Fts5Plugin("fts5_fusion", _factory)
