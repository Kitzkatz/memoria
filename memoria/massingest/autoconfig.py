"""Resource-aware ingestion defaults.

Ordinary users should not have to tune batch sizes or shard sizes.  This module
looks at the machine (CPU threads, available memory, container limits) and picks
conservative values; every choice can be overridden on the command line, and
nothing here ever *raises* a value the user or a profile configured -- it only
lowers defaults that would not fit.

Pure standard library; probing never raises (unknown values fall back to a small
machine so the result is always safe).
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import List, Optional

from .dedupe import max_entries_for_memory

#: Settings default values that mean "the user has not chosen" (from ``cache.config``).
DEFAULT_SHARD_SIZE = 500_000
DEFAULT_SHARD_MAX_LOADED = 2
MIN_SHARD_SIZE = 100_000
SHARD_STEP = 50_000
MIB = 1024 * 1024
FALLBACK_MEMORY_MIB = 4096


@dataclass
class SystemProbe:
    cpu_count: int
    memory_total_mib: float
    memory_available_mib: float
    source: str = "probe"          # where the memory numbers came from


@dataclass
class Recommendation:
    batch_size: int
    embed_batch_size: int
    shard_size: int
    shard_max_loaded: int
    dedupe_max_keys: int
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


# ----------------------------------------------------------------------
# probing
# ----------------------------------------------------------------------

def _cpu_count() -> int:
    try:
        counter = getattr(os, "process_cpu_count", None)
        if counter is not None:
            value = counter()
            if value:
                return int(value)
        if hasattr(os, "sched_getaffinity"):
            return max(1, len(os.sched_getaffinity(0)))
    except Exception:
        pass
    return max(1, os.cpu_count() or 1)


def _meminfo_linux():
    values = {}
    with open("/proc/meminfo", encoding="ascii", errors="ignore") as handle:
        for line in handle:
            key, _, rest = line.partition(":")
            parts = rest.split()
            if parts:
                values[key] = float(parts[0]) / 1024.0          # kB -> MiB
    total = values.get("MemTotal")
    available = values.get("MemAvailable", values.get("MemFree"))
    return total, available


def _cgroup_limit_mib() -> Optional[float]:
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = open(path, encoding="ascii").read().strip()
            if raw and raw != "max":
                value = float(raw) / MIB
                if value < 1 << 40:                 # ignore "unlimited" sentinels
                    return value
        except (OSError, ValueError):
            continue
    return None


def probe_system() -> SystemProbe:
    cpus = _cpu_count()
    total = available = None
    source = "probe"
    try:
        import psutil                                           # optional
        info = psutil.virtual_memory()
        total, available = info.total / MIB, info.available / MIB
        source = "psutil"
    except Exception:
        pass
    if total is None and sys.platform.startswith("linux"):
        try:
            total, available = _meminfo_linux()
            source = "/proc/meminfo"
        except OSError:
            pass
    if total is None:
        try:
            total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / MIB
            available = total * 0.5                              # unknown: assume half is free
            source = "sysconf"
        except (ValueError, OSError, AttributeError):
            pass
    if total is None and sys.platform == "win32":
        try:
            import ctypes

            class _Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                            ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                            ("tpf", ctypes.c_ulonglong), ("apf", ctypes.c_ulonglong),
                            ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong),
                            ("ext", ctypes.c_ulonglong)]
            status = _Status()
            status.length = ctypes.sizeof(_Status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            total, available, source = status.total / MIB, status.avail / MIB, "GlobalMemoryStatusEx"
        except Exception:
            pass
    if total is None or not available:
        total, available, source = float(FALLBACK_MEMORY_MIB), float(FALLBACK_MEMORY_MIB) * 0.5, "fallback"
    limit = _cgroup_limit_mib()
    if limit is not None and limit < total:
        available = min(available, limit * 0.9)
        total = limit
        source += "+cgroup"
    return SystemProbe(cpus, float(total), float(available), source)


# ----------------------------------------------------------------------
# recommendation
# ----------------------------------------------------------------------

def _round_down(value: int, step: int) -> int:
    return max(step, (int(value) // step) * step)


def recommend(probe: SystemProbe, *, dimension: int = 384) -> Recommendation:
    """Conservative defaults for ``probe``'s machine."""
    avail = max(256.0, float(probe.memory_available_mib))
    notes: List[str] = []

    # Records held at once: two batches (embedding + the in-flight commit) of text, tokens and vectors.
    if avail < 2048:
        batch = 64
    elif avail < 4096:
        batch = 128
    elif avail < 8192:
        batch = 256
    else:
        batch = 512
    notes.append(f"batch_size={batch} for {avail / 1024:.1f} GiB available")

    embed_batch = 2 if probe.cpu_count <= 2 else 4
    notes.append(f"embed_batch_size={embed_batch} for {probe.cpu_count} CPU thread(s)")

    # Live (not yet quantized) shard indexes must fit in a quarter of available memory.
    max_loaded = DEFAULT_SHARD_MAX_LOADED if avail < 16384 else 4
    bytes_per_vector = int(dimension) * 4
    budget = avail * MIB * 0.25
    fit = int(budget / (max_loaded * bytes_per_vector))
    shard = min(DEFAULT_SHARD_SIZE, max(MIN_SHARD_SIZE, _round_down(fit, SHARD_STEP)))
    notes.append(f"shard_size={shard:,} x {max_loaded} loaded (about {max_loaded * shard * bytes_per_vector / MIB:,.0f} MiB of vectors)")

    return Recommendation(
        batch_size=batch, embed_batch_size=embed_batch, shard_size=shard,
        shard_max_loaded=max_loaded, dedupe_max_keys=max_entries_for_memory(avail), notes=notes,
    )


def apply_to_settings(settings, rec: Recommendation, *, defaults=(DEFAULT_SHARD_SIZE, DEFAULT_SHARD_MAX_LOADED)) -> List[str]:
    """Lower shard settings that are still at their defaults to fit this machine.

    A value the user (or a profile) chose is never changed; a warning is returned if
    it looks larger than the machine can hold.  Returns human-readable messages.
    """
    messages: List[str] = []
    default_size, default_loaded = defaults
    for name, recommended, default in (
        ("DATASET_SHARD_SIZE", rec.shard_size, default_size),
        ("DATASET_SHARD_MAX_LOADED", rec.shard_max_loaded, default_loaded),
    ):
        current = int(getattr(settings, name))
        if current == default and recommended < current:
            setattr(settings, name, recommended)
            messages.append(f"{name} lowered from {current:,} to {recommended:,} to fit available memory")
        elif current > recommended and current != default:
            messages.append(f"warning: {name}={current:,} is above the {recommended:,} recommended for this machine")
    return messages


__all__ = ["Recommendation", "SystemProbe", "apply_to_settings", "probe_system", "recommend"]
