"""In-process tool metrics, reported by ``memory_stats`` (no data leaves the process)."""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Deque, Dict


class ToolMetrics:
    def __init__(self, window: int = 200) -> None:
        self._lock = threading.Lock()
        self._window = window
        self._durations: Dict[str, Deque[float]] = {}
        self._calls: Dict[str, int] = {}
        self._errors: Dict[str, int] = {}
        self.started = time.time()

    def record(self, name: str, seconds: float, ok: bool) -> None:
        with self._lock:
            self._calls[name] = self._calls.get(name, 0) + 1
            if not ok:
                self._errors[name] = self._errors.get(name, 0) + 1
            self._durations.setdefault(name, deque(maxlen=self._window)).append(seconds)

    def snapshot(self) -> dict:
        with self._lock:
            tools = {}
            for name, calls in sorted(self._calls.items()):
                ds = sorted(self._durations.get(name, ()))
                pick = (lambda q: round(1000 * ds[min(len(ds) - 1, int(q * len(ds)))], 2)) if ds else (lambda q: None)
                tools[name] = {"calls": calls, "errors": self._errors.get(name, 0), "p50_ms": pick(0.5), "p95_ms": pick(0.95),
                               "max_ms": round(1000 * ds[-1], 2) if ds else None}
            return {"uptime_seconds": round(time.time() - self.started, 1), "tools": tools}
