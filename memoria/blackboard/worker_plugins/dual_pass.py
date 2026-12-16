"""``dual_pass``: base fuser (hydra by default) + optional domain-embedder filter.

Enable with ``WORKERS_TO_USE = ["dual_pass"]`` and point
``SECOND_EMBEDDER_PATH`` at the second (domain) model. With the path unset the
worker is a transparent pass-through of ``DUAL_PASS_BASE``. List only
``dual_pass`` (not its base) so the base fuser runs once.
"""

from blackboard.worker_plugins._fts5_base import Fts5Plugin


class DualPassPlugin(Fts5Plugin):
    def bind(self, system) -> None:
        from blackboard.dual_pass import DualPassConfig, validate_base

        # Fail loudly at startup on a bad base name instead of at first query.
        base = validate_base(DualPassConfig.from_settings().base)
        self._system = system
        self._worker = None
        if base.startswith("fts5_"):
            from retrieval.fts5_index import ensure_fts5

            ensure_fts5(system.db.conn, system.db.lock)

    def build_tasks(self, context):
        tasks = super().build_tasks(context)
        for task in tasks:
            task["payload"]["text"] = context.get("text") or ""
        return tasks


def _factory(system):
    from blackboard.dual_pass import build_dual_pass

    return build_dual_pass(system)


WORKER = DualPassPlugin("dual_pass", _factory)
