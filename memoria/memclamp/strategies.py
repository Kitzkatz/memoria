"""Pluggable ways of answering "how much memory may I still use?".

A strategy returns ``available_mib()`` -- MiB the run may still allocate -- or ``None`` when it
cannot tell.  ``inf`` means "unconstrained".  Strategies that manage memory themselves (an
adapter's own merge-and-flush system) register their own class, or use ``external``/``none``.
"""
from __future__ import annotations

import threading
from typing import Callable, Dict, Optional

from . import sources


class Strategy:
    name = "base"
    #: True for strategies that never restrict anything (the clamp short-circuits).
    passive = False

    def available_mib(self) -> Optional[float]:          # pragma: no cover - interface
        raise NotImplementedError

    def describe(self) -> str:
        return self.name

    def on_release(self) -> None:
        """Hook called by ``MemoryClamp.release`` (e.g. an adapter's flush)."""


class MeminfoStrategy(Strategy):
    """System-wide ``MemAvailable`` -- the original shard-ingestion behaviour (RSS is the wrong guard
    for a long-lived ingest process: it can be large while the OS has ample reclaimable RAM)."""

    name = "meminfo"

    def __init__(self, path: str = sources.MEMINFO):
        self.path = path

    def available_mib(self) -> Optional[float]:
        return sources.meminfo_mib(self.path).get("MemAvailable")

    def describe(self) -> str:
        return "system MemAvailable (/proc/meminfo)"


class CgroupStrategy(Strategy):
    """Container-aware: ``min(host MemAvailable, cgroup limit - cgroup usage)``."""

    name = "cgroup"

    def __init__(self, meminfo_path: str = sources.MEMINFO, root: str = sources.CGROUP_V2, v1_root: str = sources.CGROUP_V1):
        self.meminfo_path, self.root, self.v1_root = meminfo_path, root, v1_root

    def available_mib(self) -> Optional[float]:
        host = sources.meminfo_mib(self.meminfo_path).get("MemAvailable")
        cg = sources.cgroup_limits_mib(self.root, self.v1_root)
        room = None
        if cg and cg["limit"] is not None:
            room = max(0.0, cg["limit"] - cg["usage"])
        values = [v for v in (host, room) if v is not None]
        return min(values) if values else None

    def describe(self) -> str:
        return "min(MemAvailable, cgroup limit - usage)"


class RssStrategy(Strategy):
    """Per-process cap: ``rss_cap - RSS`` (for shared hosts where MemAvailable is not yours)."""

    name = "rss"

    def __init__(self, cap_mib: int = 0, reader: Callable[[], Optional[float]] = sources.process_rss_mib):
        self.cap_mib = int(cap_mib)
        self._reader = reader

    def available_mib(self) -> Optional[float]:
        if self.cap_mib <= 0:
            return float("inf")
        rss = self._reader()
        return None if rss is None else max(0.0, self.cap_mib - rss)

    def describe(self) -> str:
        return f"process RSS cap {self.cap_mib} MiB"


class NoneStrategy(Strategy):
    """The clamp is off: nothing is ever gated and nothing is trimmed."""

    name = "none"
    passive = True

    def available_mib(self) -> Optional[float]:
        return float("inf")

    def describe(self) -> str:
        return "disabled"


class ExternalStrategy(NoneStrategy):
    """The adapter owns memory policy (its own merge/flush); memclamp stays out of the way."""

    name = "external"

    def describe(self) -> str:
        return "managed by the adapter (memclamp inactive)"


_REGISTRY: Dict[str, Callable[..., Strategy]] = {}
_LOCK = threading.Lock()


def register_strategy(name: str, factory: Callable[..., Strategy], *, replace: bool = False) -> None:
    """Register a custom strategy. ``factory(policy)`` must return a :class:`Strategy`."""
    if not name or not name.replace("_", "").isalnum() or not name[0].isalpha() or name != name.lower():
        raise ValueError(f"strategy names are lower-case identifiers, got {name!r}")
    with _LOCK:
        if name in _BUILTIN or (name in _REGISTRY and not replace):
            raise ValueError(f"strategy {name!r} already registered")
        _REGISTRY[name] = factory


def unregister_strategy(name: str) -> None:
    with _LOCK:
        _REGISTRY.pop(name, None)


_BUILTIN: Dict[str, Callable[..., Strategy]] = {
    "meminfo": lambda policy=None: MeminfoStrategy(),
    "cgroup": lambda policy=None: CgroupStrategy(),
    "rss": lambda policy=None: RssStrategy(getattr(policy, "rss_cap_mib", 0)),
    "none": lambda policy=None: NoneStrategy(),
    "external": lambda policy=None: ExternalStrategy(),
}


def registered_strategies() -> Dict[str, str]:
    """``{name: "builtin"|"plugin"}`` for UIs and error messages."""
    with _LOCK:
        return {**{n: "builtin" for n in _BUILTIN}, **{n: "plugin" for n in _REGISTRY}}


def build_strategy(name: str, policy=None) -> Strategy:
    with _LOCK:
        factory = _BUILTIN.get(name) or _REGISTRY.get(name)
    if factory is None:
        raise ValueError(f"Unknown memclamp strategy {name!r}; known: {sorted(registered_strategies())}")
    strategy = factory(policy)
    if not isinstance(strategy, Strategy):
        raise TypeError(f"strategy factory for {name!r} must return a memclamp.Strategy")
    return strategy
