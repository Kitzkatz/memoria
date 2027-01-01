"""Adapter hook: bring the active database's optional indexes up to date.

Adapters that swap or load a database call this once the DB is in place and
before they snapshot it to a cache, so FTS5 indexes and second-embedding
vectors are cached with the data. Everything is a no-op unless the matching
plugin worker is enabled.
"""

from __future__ import annotations

from typing import Any


def prepare_active_database(system) -> bool:
    """Returns True if anything was created/rebuilt/embedded (DB file changed)."""
    changed = False
    plugins = getattr(system, "worker_plugins", None) or {}

    from retrieval.fts5_index import ensure_for_system

    state = ensure_for_system(system)
    if state and (state["created"] or state["rebuilt"]):
        changed = True

    worker = plugins.get("dual_pass")
    if worker is not None:
        from cache.config import settings

        if getattr(settings, "DUAL_PASS_PRECOMPUTE", False):
            changed = bool(worker._get_worker().precompute()) or changed

    return changed
