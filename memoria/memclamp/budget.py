"""Working-memory budget for consolidation.

The budget limits the *private* memory one consolidation step adds to the process, checked at
step and batch boundaries. It is not a kernel limit: FAISS allocates internally, so an overrun
inside a single call is detected afterwards and reported. File-backed (mmap) pages are
reported separately because the OS can reclaim them.

Pure standard library; importing it never imports ``cache.config``.
"""
from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

from .sources import meminfo_mib

MIB = 1024 * 1024
OVERRIDE_NAME = "memory_clamp"
REPORT_NAME = "consolidation_memory.json"


class BudgetExceeded(RuntimeError):
    pass


def memory_mib():
    """``(private, file_backed)`` resident MiB.

    Linux separates the two. Elsewhere the whole resident set counts as private (which
    only makes the clamp stricter); ``(None, None)`` if it cannot be read at all.
    """
    try:
        with open("/proc/self/status", encoding="ascii") as handle:
            values = dict(line.split(":", 1) for line in handle)
        return (int(values["RssAnon"].split()[0]) / 1024, int(values["RssFile"].split()[0]) / 1024)
    except (OSError, KeyError, ValueError):
        pass
    resident = _resident_elsewhere()
    return (None, None) if resident is None else (resident, 0.0)


def _resident_elsewhere():
    try:
        import psutil
        return psutil.Process().memory_info().rss / MIB
    except ImportError:
        pass
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    query = ctypes.WinDLL("psapi").GetProcessMemoryInfo
    query.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    if not query(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None
    return counters.WorkingSetSize / MIB


def _counters():
    out = {}
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF)
        out.update(major_faults=usage.ru_majflt, minor_faults=usage.ru_minflt)
    except ImportError:
        pass
    try:
        with open("/proc/self/io", encoding="ascii") as handle:
            io = dict(line.split(":", 1) for line in handle)
        out.update(disk_read_bytes=int(io["read_bytes"]), disk_write_bytes=int(io["write_bytes"]))
    except (OSError, KeyError, ValueError):
        pass
    return out


class WorkingMemory:
    def __init__(self, settings, directory):
        self.settings = settings
        self.directory = Path(directory)
        self.frozen = None
        self.baseline = None
        self.label = "idle"
        self.peak = 0.0
        self.peak_file = 0.0
        self.overruns = 0
        self.batch_rows_used = None
        self.load_modes = {}
        self.started = time.monotonic()
        self.counters = _counters()

    # -- the configured value ------------------------------------------------

    def configured(self):
        """``(MiB, source)``: the per-dataset override if present, else the setting; within min/max."""
        value, source = int(getattr(self.settings, "SHARD_MEMORY_CLAMP_MIB", 4096)), "setting"
        try:
            value = int((self.directory / OVERRIDE_NAME).read_text(encoding="ascii").strip())
            source = "dataset override"
        except (OSError, ValueError):
            pass
        low = int(getattr(self.settings, "SHARD_MEMORY_CLAMP_MIN_MIB", 256))
        high = int(getattr(self.settings, "SHARD_MEMORY_CLAMP_MAX_MIB", 0)) or int(meminfo_mib().get("MemTotal", 0))
        bounded = max(low, min(value, high) if high else value)
        return bounded, source

    def limit(self):
        """The clamp in force now, lowered if the machine has less than that to spare."""
        if getattr(self.settings, "SHARD_RUNTIME_CLAMP_ADJUSTMENT", True):
            value = self.configured()[0]
        else:
            if self.frozen is None:
                self.frozen = self.configured()[0]
            value = self.frozen
        available = meminfo_mib().get("MemAvailable")
        if available is None:
            return value
        headroom = float(getattr(self.settings, "SHARD_MEMORY_HEADROOM_MIB", 1024))
        return int(min(value, self.used() + max(0.0, available - headroom)))

    # -- accounting ------------------------------------------------------------

    def begin(self, label):
        gc.collect()
        self.label = label
        self.baseline = memory_mib()[0]
        self.sample()

    def used(self):
        private = memory_mib()[0]
        if private is None or self.baseline is None:
            return 0.0
        return max(0.0, private - self.baseline)

    def sample(self):
        used, mapped = self.used(), memory_mib()[1] or 0.0
        self.peak, self.peak_file = max(self.peak, used), max(self.peak_file, mapped)
        if used > self.limit():
            self.overruns += 1
        self.write()
        return used

    def require(self, mib, what):
        """Refuse to start work whose estimate does not fit."""
        limit = self.limit()
        if self.used() + mib > limit:
            gc.collect()
        if self.used() + mib > limit:
            raise BudgetExceeded(
                f"{what} cannot start: {self.used():,.1f} MiB of working memory is in use, it needs about "
                f"{mib:,.1f} MiB more, and the clamp is {limit:,} MiB. "
                "Nothing was lost; raise SHARD_MEMORY_CLAMP_MIB (or run shard-clamp) and run again."
            )

    def batch_rows(self, bytes_per_row, maximum=8192, minimum=64):
        """Rows for the next batch: a third of the free budget, since encoding copies the input."""
        self.sample()
        free = (self.limit() - self.used()) * MIB
        rows = int(free // (3 * bytes_per_row))
        if rows < minimum:
            self.require(3 * bytes_per_row * minimum / MIB, f"{self.label}: one batch")
            rows = minimum
        self.batch_rows_used = min(rows, maximum)
        return self.batch_rows_used

    # -- report ------------------------------------------------------------------

    def report(self):
        private, mapped = memory_mib()
        now = _counters()
        return {
            "step": self.label,
            "clamp_mib": self.limit(),
            "working_mib": round(self.used(), 1),
            "peak_working_mib": round(self.peak, 1),
            "budget_overruns": self.overruns,
            "last_batch_rows": self.batch_rows_used,
            "process_private_mib": None if private is None else round(private, 1),
            "file_backed_mib": None if mapped is None else round(mapped, 1),
            "peak_file_backed_mib": round(self.peak_file, 1),
            "load_modes": self.load_modes,
            "seconds": round(time.monotonic() - self.started, 2),
            **{key: now[key] - self.counters.get(key, 0) for key in now},
        }

    def write(self):
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            partial = self.directory / (REPORT_NAME + ".tmp")
            partial.write_text(json.dumps(self.report()), encoding="utf-8")
            os.replace(partial, self.directory / REPORT_NAME)
        except OSError:
            pass                                    # diagnostics must never stop the work
