"""Stage timing: cumulative totals, rolling windows and a critical-path report.

The ingestion pipeline runs embedding on the main thread while SQLite commits
happen on a writer thread, so naive stage sums over-count.  ``StageTimer`` keeps
those apart:

* ``main_stages`` are on the critical path and (with an ``unaccounted``
  remainder) add up to wall-clock time;
* anything else (``db``) is reported as overlapped work and as a "hidden
  behind embed" percentage.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_MAIN_STAGES = (
    "source", "catalog", "prepare", "journal_lookup", "clamp", "embed_sort", "embed",
    "journal_write", "db_wait", "faiss_store", "shard_commit", "fts5", "finalize",
)
DEFAULT_SIDE_STAGES = ("db",)


class StageTimer:
    """Thread-safe accumulating timers plus counters."""

    def __init__(
        self,
        main_stages: Sequence[str] = DEFAULT_MAIN_STAGES,
        side_stages: Sequence[str] = DEFAULT_SIDE_STAGES,
    ):
        self.main_stages = tuple(main_stages)
        self.side_stages = tuple(side_stages)
        self._lock = threading.Lock()
        self.seconds: Dict[str, float] = {s: 0.0 for s in (*self.main_stages, *self.side_stages)}
        self.counters: Dict[str, int] = {"batches": 0}
        self._window: Dict[str, object] = {}
        self.reset_window(0.0, {}, {})

    # ---- accumulation -------------------------------------------------
    def add(self, stage: str, seconds: float) -> None:
        with self._lock:
            self.seconds[stage] = self.seconds.get(stage, 0.0) + float(seconds)

    def count(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self.counters[name] = self.counters.get(name, 0) + int(amount)

    @contextmanager
    def measure(self, stage: str):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.add(stage, time.perf_counter() - started)

    def __getitem__(self, stage: str) -> float:
        return self.seconds.get(stage, 0.0)

    def snapshot(self) -> Dict[str, float]:
        with self._lock:
            return dict(self.seconds)

    # ---- rolling windows ---------------------------------------------
    def reset_window(self, now: float, counters: Dict[str, int], extra: Dict[str, float]) -> None:
        self._window = {
            "t": now,
            "seconds": self.snapshot(),
            "counters": dict(counters),
            "extra": dict(extra),
        }

    def window_report(self, now: float, counters: Dict[str, int]) -> Optional[dict]:
        """Deltas since the previous ``reset_window``; ``None`` when nothing happened."""
        wall = now - float(self._window["t"])
        prev_s = self._window["seconds"]
        prev_c = self._window["counters"]
        current = self.snapshot()
        deltas = {s: current.get(s, 0.0) - prev_s.get(s, 0.0) for s in current}
        docs = counters.get("stored", 0) - prev_c.get("stored", 0)
        embedded = counters.get("embedded", 0) - prev_c.get("embedded", 0)
        if wall <= 0 or docs <= 0:
            return None
        main_total = sum(deltas.get(s, 0.0) for s in self.main_stages)
        shares = {s: deltas.get(s, 0.0) / wall for s in self.main_stages}
        shares["other"] = max(0.0, wall - main_total) / wall
        embed_s = deltas.get("embed", 0.0)
        db_s = deltas.get("db", 0.0)
        wait_s = deltas.get("db_wait", 0.0)
        return {
            "docs": docs,
            "wall_s": wall,
            "docs_per_s": docs / wall,
            "embedded": embedded,
            "embed_docs_per_s": embedded / embed_s if embed_s > 0 else 0.0,
            "shares": shares,
            "db_s": db_s,
            "db_wait_s": wait_s,
            "db_hidden_pct": max(0.0, 1.0 - wait_s / db_s) * 100.0 if db_s > 0 else 0.0,
        }

    # ---- final report -------------------------------------------------
    def critical_path(self, elapsed: float) -> dict:
        current = self.snapshot()
        batches = max(1, self.counters.get("batches", 0))
        rows: List[dict] = []
        total = 0.0
        for name in sorted(self.main_stages, key=lambda n: current.get(n, 0.0), reverse=True):
            sec = current.get(name, 0.0)
            total += sec
            rows.append({
                "stage": name, "seconds": sec,
                "wall_pct": sec / elapsed * 100 if elapsed else 0.0,
                "ms_per_batch": sec * 1000 / batches,
            })
        unaccounted = max(0.0, elapsed - total)
        db = current.get("db", 0.0)
        wait = current.get("db_wait", 0.0)
        return {
            "rows": rows,
            "unaccounted_s": unaccounted,
            "unaccounted_pct": unaccounted / elapsed * 100 if elapsed else 0.0,
            "db_hidden_pct": max(0.0, 1.0 - wait / db) * 100.0 if db > 0 else 0.0,
            "db_s": db,
            "db_wait_s": wait,
            "elapsed_s": elapsed,
        }


def format_window(report: Optional[dict], min_share: float = 0.01) -> List[str]:
    """Human lines for one window report."""
    if not report:
        return []
    ranked = sorted(report["shares"].items(), key=lambda kv: kv[1], reverse=True)
    parts = " | ".join(f"{name} {share * 100:.0f}%" for name, share in ranked if share >= min_share)
    return [
        f"Window           : {report['docs']:,} docs in {report['wall_s']:.1f}s = "
        f"{report['docs_per_s']:.1f} docs/sec (embed {report['embed_docs_per_s']:.1f} docs/sec while embedding)",
        f"Main-thread time : {parts}",
        f"DB hidden behind embed: {report['db_hidden_pct']:.0f}% "
        f"(db {report['db_s']:.2f}s, blocked {report['db_wait_s']:.2f}s)",
    ]


def format_critical_path(path: dict) -> List[str]:
    lines = [
        "MAIN-THREAD CRITICAL PATH (sums to active wall time)",
        f"{'Stage':<18}{'Time':>12}{'Wall %':>12}{'ms/batch':>13}",
        "-" * 55,
    ]
    for row in path["rows"]:
        lines.append(f"{row['stage']:<18}{row['seconds']:>10.2f}s{row['wall_pct']:>10.1f}%{row['ms_per_batch']:>12.2f}")
    lines.append(f"{'unaccounted':<18}{path['unaccounted_s']:>10.2f}s{path['unaccounted_pct']:>10.1f}%")
    lines.append("-" * 55)
    lines.append(
        f"DB hidden behind embed: {path['db_hidden_pct']:.0f}% "
        f"(writer thread {path['db_s']:.2f}s, main blocked {path['db_wait_s']:.2f}s)"
    )
    return lines


def format_eta(seconds: float) -> str:
    if seconds <= 0:
        return "calculating"
    seconds = int(seconds)
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes = rem // 60
    if days:
        return f"{days}d {hours}h {minutes}m"
    if hours:
        return f"{hours}h {minutes}m"
    return f"{minutes}m"


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, r = divmod(seconds, 3600)
    m, s = divmod(r, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


__all__ = [
    "StageTimer", "format_window", "format_critical_path", "format_eta",
    "format_duration", "DEFAULT_MAIN_STAGES",
]
