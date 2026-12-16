"""Opt-in retrieval worker plugins.

A plugin module lives beside this package and exports ``WORKER``.  A worker
implements ``process(payload)`` and ``build_tasks(context)``.  The latter
returns one or more ``{"payload": ..., "source": ...}`` task descriptors.

Legacy workers remain registered by the initializer and are intentionally
not migrated through this package.
"""

from __future__ import annotations

import importlib
import re
from typing import Any

from core.logger import debug


_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")

# These names belong to the built-in/legacy worker registry even when a
# feature flag prevents a particular handler from being registered.  They
# must never be interpreted as third-party plugin module names.
LEGACY_WORKER_NAMES = frozenset({
    "faiss", "bm25", "graph", "phrase", "attribute", "fusion",
    "temporal", "hydra", "second_pass",
})


def load_worker_plugins(names, scheduler, system=None):
    """Load only selected non-legacy plugins and register them with scheduler.

    A plugin may define ``bind(system)``; it is called once after registration
    when ``system`` is supplied (used by plugins that need the database).
    """
    names = list(names or [])
    plugins = {}
    legacy_names = set(scheduler.handlers) | LEGACY_WORKER_NAMES
    for raw_name in names:
        name = str(raw_name).strip()
        if not name or name in legacy_names or name in plugins:
            continue
        if not _NAME_RE.fullmatch(name):
            raise ValueError(f"Invalid worker plugin name: {name!r}")

        module = importlib.import_module(f"blackboard.worker_plugins.{name}")
        if name == "dual_pass":
            from blackboard.dual_pass import DualPassConfig, validate_base
            validate_base(DualPassConfig.from_settings().base)
        worker = getattr(module, "WORKER", None)
        if worker is None:
            factory = getattr(module, "create_worker", None)
            if not callable(factory):
                raise TypeError(
                    f"Worker plugin '{name}' must export WORKER or create_worker()"
                )
            worker = factory()

        if getattr(worker, "name", None) != name:
            raise ValueError(
                f"Worker plugin module '{name}' must expose a worker named '{name}'"
            )
        if not callable(getattr(worker, "process", None)):
            raise TypeError(f"Worker plugin '{name}' has no callable process(payload)")
        if not callable(getattr(worker, "build_tasks", None)):
            raise TypeError(
                f"Worker plugin '{name}' has no callable build_tasks(context)"
            )

        scheduler.register_worker_plugin(worker)
        plugins[name] = worker

        bind = getattr(worker, "bind", None)
        if system is not None and callable(bind):
            bind(system)

    return plugins


__all__ = ["load_worker_plugins"]
