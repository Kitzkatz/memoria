"""The clamp itself: measure, wait or refuse, release."""
from __future__ import annotations

import gc
import threading
import time
from typing import Any, Callable, Dict, Optional

from . import sources
from .policy import ClampPolicy, policy_from_settings
from .strategies import Strategy, build_strategy


class ClampLowMemory(RuntimeError):
    """Free memory is below the reserve (the run is safe to resume after freeing memory)."""


class ClampUnreadable(RuntimeError):
    """The strategy could not measure memory and a reserve is required."""


def _malloc_trim() -> bool:
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
        return True
    except Exception:
        return False


class MemoryClamp:
    def __init__(
        self,
        policy: Optional[ClampPolicy] = None,
        strategy: Optional[Strategy] = None,
        *,
        adapter: Optional[str] = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        trim: Callable[[], bool] = _malloc_trim,
    ):
        base = (policy or ClampPolicy()).validate()
        self.adapter = adapter
        self.policy = base.for_adapter(adapter)
        self.strategy = strategy or build_strategy(self.policy.strategy, self.policy)
        self._sleep, self._clock, self._trim = sleep, clock, trim
        self._lock = threading.Lock()
        self.stats = {"checks": 0, "low": 0, "waits": 0, "waited_s": 0.0, "releases": 0, "trims": 0}

    # ---- state ---------------------------------------------------------
    @property
    def active(self) -> bool:
        return bool(self.policy.enabled) and not self.strategy.passive

    @property
    def reserve_mib(self) -> int:
        return self.policy.effective_reserve_mib

    def available_mib(self) -> Optional[float]:
        return self.strategy.available_mib()

    # ---- gating --------------------------------------------------------
    def measure(self, reserve_mib: Optional[float] = None) -> Optional[float]:
        """Available MiB, first *waiting* for ``reserve_mib`` when ``on_low == "wait"``.

        Never raises: callers keep their own error wording (the shard code does).
        Returns ``inf`` when the clamp is inactive.
        """
        if not self.active:
            return float("inf")
        reserve = float(self.reserve_mib if reserve_mib is None else reserve_mib)
        with self._lock:
            self.stats["checks"] += 1
        available = self.strategy.available_mib()
        if available is None or reserve <= 0 or available >= reserve:
            return available
        with self._lock:
            self.stats["low"] += 1
        if self.policy.on_low != "wait":
            return available
        deadline = self._clock() + int(self.policy.wait_seconds)
        started = self._clock()
        with self._lock:
            self.stats["waits"] += 1
        while available is not None and available < reserve and self._clock() < deadline:
            self._sleep(int(self.policy.poll_seconds))
            available = self.strategy.available_mib()
        with self._lock:
            self.stats["waited_s"] += max(0.0, self._clock() - started)
        return available

    def ensure(self, reserve_mib: Optional[float] = None, label: str = "this step") -> float:
        """Like :meth:`measure` but raises: for code with no wording of its own."""
        reserve = float(self.reserve_mib if reserve_mib is None else reserve_mib)
        available = self.measure(reserve)
        if available is None:
            if reserve > 0 and self.active:
                raise ClampUnreadable(f"Cannot read available memory before {label}; refusing an unbounded-memory step.")
            return float("inf")
        if reserve > 0 and available < reserve:
            raise ClampLowMemory(
                f"{label}: available memory {available:.0f} MiB is below the {reserve:.0f} MiB reserve "
                f"(strategy {self.policy.strategy}, on_low={self.policy.on_low}); free memory and resume.")
        return available

    def checkpoint(self, label: str = "next batch") -> Optional[float]:
        """Per-batch gate for ingestion loops; a no-op unless ``MEMCLAMP_BATCH_RESERVE_MIB`` > 0."""
        reserve = int(self.policy.batch_reserve_mib)
        if reserve <= 0 or not self.active:
            return None
        return self.ensure(reserve, label)

    # ---- release -------------------------------------------------------
    def release(self) -> Dict[str, Any]:
        """``gc.collect`` + ``malloc_trim`` after a heavy step (honours the policy)."""
        if not self.active:
            return {"released": False, "trimmed": False}
        self.strategy.on_release()
        with self._lock:
            self.stats["releases"] += 1
        collected = None
        trimmed = False
        if self.policy.trim_after_release:
            try:
                collected = gc.collect()
            except Exception:
                collected = None
            trimmed = bool(self._trim())
            if trimmed:
                with self._lock:
                    self.stats["trims"] += 1
        return {"released": True, "trimmed": trimmed, "collected": collected}

    # ---- reporting -----------------------------------------------------
    def status(self) -> Dict[str, Any]:
        mem = sources.meminfo_mib()
        cg = sources.cgroup_limits_mib()
        try:
            available = self.strategy.available_mib()
        except Exception:
            available = None
        finite = available if (available is not None and available != float("inf")) else None
        return {
            "adapter": self.adapter,
            "active": self.active,
            "strategy": self.policy.strategy,
            "strategy_description": self.strategy.describe(),
            "policy": self.policy.as_dict(),
            "available_mib": finite,
            "unconstrained": available == float("inf"),
            "reserve_mib": self.reserve_mib,
            "below_reserve": bool(finite is not None and self.reserve_mib and finite < self.reserve_mib),
            "system": {"total_mib": mem.get("MemTotal"), "available_mib": mem.get("MemAvailable"),
                       "swap_total_mib": mem.get("SwapTotal")},
            "cgroup": cg,
            "process_rss_mib": sources.process_rss_mib(),
            "stats": dict(self.stats),
        }


# ---- process-wide access ---------------------------------------------------

_CLAMPS: Dict[Optional[str], MemoryClamp] = {}
_GLOBAL_LOCK = threading.Lock()


def _load_settings():
    try:
        from cache.config import settings
        return settings
    except Exception:
        return None


def get_clamp(adapter: Optional[str] = None, settings: Any = None) -> MemoryClamp:
    """The shared clamp for ``adapter`` (built once from settings; ``reset_clamps`` clears it)."""
    if settings is not None:
        return MemoryClamp(policy_from_settings(settings), adapter=adapter)
    with _GLOBAL_LOCK:
        clamp = _CLAMPS.get(adapter)
        if clamp is None:
            loaded = _load_settings()
            policy = policy_from_settings(loaded) if loaded is not None else ClampPolicy()
            clamp = _CLAMPS[adapter] = MemoryClamp(policy, adapter=adapter)
        return clamp


def reset_clamps() -> None:
    with _GLOBAL_LOCK:
        _CLAMPS.clear()


def reserve_mib(settings: Any = None, adapter: Optional[str] = None) -> float:
    """The reserve heavy steps must keep free (0 when the clamp is off). Replaces the scattered
    ``getattr(settings, "DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB", 4096)`` reads."""
    return float(get_clamp(adapter, settings).reserve_mib)


def release(adapter: Optional[str] = None) -> Dict[str, Any]:
    return get_clamp(adapter).release()


def status(adapter: Optional[str] = None) -> Dict[str, Any]:
    return get_clamp(adapter).status()
