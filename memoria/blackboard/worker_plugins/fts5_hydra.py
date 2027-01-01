"""``fts5_hydra``: Hydra early fusion with SQLite FTS5 as the sparse head.

Twin of the built-in ``hydra`` worker (dense + sparse + graph early fusion,
then the turn-level second pass). Enable with
``WORKERS_TO_USE = ["fts5_hydra"]`` (requires USE_BLACKBOARD).
"""

from blackboard.worker_plugins._fts5_base import Fts5Plugin


def _factory(system):
    from blackboard.fts5_workers import build_hydra

    return build_hydra(system)


WORKER = Fts5Plugin("fts5_hydra", _factory)
