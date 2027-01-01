"""Turn a job's text output (and structured events) into live metrics.

Parsers are deliberately forgiving: an unrecognised line is simply ignored, so a
change in an adapter's wording degrades the dashboard, never the run.
"""
from __future__ import annotations

import re
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, Optional

_NUM = r"([0-9][0-9,]*(?:\.[0-9]+)?)"


def _n(text: str) -> float:
    return float(text.replace(",", ""))


_INGEST_PATTERNS = [
    ("overall", re.compile(rf"Overall progress\s*:\s*{_NUM}\s*/\s*{_NUM}\s*\(([0-9.]+)%\)")),
    ("overall_count", re.compile(rf"Overall progress\s*:\s*{_NUM}\s*$")),
    ("shards_done", re.compile(rf"Completed shards\s*:\s*{_NUM}")),
    ("shard", re.compile(rf"Shard progress\s*:\s*{_NUM}\s*/\s*{_NUM}\s*\(([0-9.]+)%\)")),
    ("rate", re.compile(rf"Active throughput\s*:\s*{_NUM}")),
    ("eta", re.compile(r"Estimated remain\w*\s*:\s*(.+)$")),
    ("embedded", re.compile(rf"Embedded\s*:\s*{_NUM}\s*docs\s*/\s*{_NUM}s\s*/\s*{_NUM}\s*docs/sec")),
    ("sqlite", re.compile(rf"SQLite committed\s*:\s*{_NUM}\s*docs\s*/\s*{_NUM}s")),
    ("faiss", re.compile(rf"FAISS stored\s*:\s*{_NUM}\s*vectors\s*/\s*{_NUM}s")),
    ("window", re.compile(rf"Window\s*:\s*{_NUM}\s*docs in {_NUM}s\s*=\s*{_NUM}\s*docs/sec")),
    ("mainthread", re.compile(r"Main-thread time\s*:\s*(.+)$")),
    ("dbhidden", re.compile(rf"DB hidden behind embed:\s*{_NUM}%")),
    ("compute", re.compile(rf"Compute(?: \(total\))?\s*:\s*{_NUM} (GFLOP/s|GOPS) executed, {_NUM} \S+ useful \| padding efficiency {_NUM}%(?: \| {_NUM}% of {_NUM} \S+ peak)?")),
]
_GENERIC_FRACTION = re.compile(r"\[(\d+)\s*/\s*(\d+)\]|\b(\d+)\s*/\s*(\d+)\b")
_GENERIC_PCT = re.compile(r"\b([0-9]{1,3}(?:\.[0-9]+)?)\s*%")
_METRIC = re.compile(r"\b(Recall@\d+|Top-?\d|MRR(?:@\d+)?|nDCG(?:@\d+)?|MAP|Precision@\d+|F1)\b[^0-9\-]*([0-9]*\.?[0-9]+%?)", re.I)


class ProgressTracker:
    """Thread-safe live state for one job."""

    def __init__(self, parser: str = "generic", series_len: int = 600):
        self.parser = parser
        self._lock = threading.Lock()
        self.state: Dict[str, Any] = {"parser": parser, "lines": 0}
        self.metrics: Dict[str, str] = {}
        self.series: Deque[dict] = deque(maxlen=series_len)
        self.windows: Deque[dict] = deque(maxlen=series_len)
        self.last_line = ""

    # ---- text lines ---------------------------------------------------
    def feed(self, line: str) -> None:
        line = line.rstrip("\r\n")
        with self._lock:
            self.state["lines"] += 1
            if line.strip():
                self.last_line = line.strip()
            if self.parser == "massingest":
                self._feed_ingest(line)
            else:
                self._feed_generic(line)

    def _feed_ingest(self, line: str) -> None:
        s = self.state
        for name, pattern in _INGEST_PATTERNS:
            m = pattern.search(line)
            if not m:
                continue
            g = m.groups()
            if name == "overall":
                s.update(committed=int(_n(g[0])), total=int(_n(g[1])), pct=float(g[2]))
            elif name == "overall_count":
                s["committed"] = int(_n(g[0]))
            elif name == "shards_done":
                s["completed_shards"] = int(_n(g[0]))
            elif name == "shard":
                s.update(shard_count=int(_n(g[0])), shard_target=int(_n(g[1])), shard_pct=float(g[2]))
            elif name == "rate":
                s["rate"] = _n(g[0])
                self.series.append({"t": time.time(), "committed": s.get("committed"), "rate": s["rate"], "pct": s.get("pct")})
            elif name == "eta":
                s["eta"] = g[0].strip()
            elif name == "embedded":
                s.update(embedded_docs=int(_n(g[0])), embed_s=_n(g[1]), embed_rate=_n(g[2]))
            elif name == "sqlite":
                s.update(db_docs=int(_n(g[0])), db_s=_n(g[1]))
            elif name == "faiss":
                s.update(faiss_docs=int(_n(g[0])), faiss_s=_n(g[1]))
            elif name == "window":
                s.update(window_docs=int(_n(g[0])), window_s=_n(g[1]), window_rate=_n(g[2]))
            elif name == "mainthread":
                shares = {}
                for part in g[0].split("|"):
                    mm = re.match(r"\s*([a-z_0-9]+)\s+([0-9.]+)%", part)
                    if mm:
                        shares[mm.group(1)] = float(mm.group(2))
                s["main_thread"] = shares
                self.windows.append({"t": time.time(), "shares": shares, "rate": s.get("window_rate")})
            elif name == "dbhidden":
                s["db_hidden_pct"] = _n(g[0])
            elif name == "compute":
                s.update(compute_rate=_n(g[0]), compute_unit=g[1], compute_useful=_n(g[2]), padding_efficiency=_n(g[3]))
                if g[4] is not None:
                    s.update(compute_utilisation=_n(g[4]), compute_peak=_n(g[5]))
            return

    def _feed_generic(self, line: str) -> None:
        s = self.state
        m = _GENERIC_FRACTION.search(line)
        if m:
            done = int(m.group(1) or m.group(3))
            total = int(m.group(2) or m.group(4))
            if total >= 1 and done <= total and (total >= 3 or m.group(1)):
                s.update(done=done, total=total, pct=round(done * 100.0 / total, 2))
                return
        for mm in _METRIC.finditer(line):
            self.metrics[mm.group(1)] = mm.group(2)
        pct = _GENERIC_PCT.search(line)
        if pct and "pct" not in s:
            value = float(pct.group(1))
            if 0 <= value <= 100:
                s["pct"] = value

    # ---- structured events (massingest --events-jsonl) -----------------
    def feed_event(self, ev: dict) -> None:
        kind = ev.get("type")
        with self._lock:
            if kind == "progress":
                s = self.state
                for key in ("committed", "total", "pct", "rate", "eta", "completed_shards", "shard_pct", "shard_count",
                            "shard_target", "embedded_docs", "embed_rate", "db_docs", "faiss_docs", "db_wait_s", "fts5_indexed"):
                    if ev.get(key) is not None:
                        s[key] = ev[key]
                compute = ev.get("compute") or {}
                if compute:
                    s.update(compute_rate=compute.get("rate_executed"), compute_unit=compute.get("unit"),
                             compute_useful=compute.get("rate_useful"),
                             padding_efficiency=round((compute.get("padding_efficiency") or 0) * 100, 1))
                    if compute.get("utilisation") is not None:
                        s.update(compute_utilisation=round(compute["utilisation"] * 100, 1), compute_peak=compute.get("peak"))
                window = ev.get("window") or {}
                if window:
                    s["window_rate"] = window.get("docs_per_s")
                    s["main_thread"] = {k: round(v * 100, 1) for k, v in (window.get("shares") or {}).items() if v >= 0.01}
                    s["db_hidden_pct"] = window.get("db_hidden_pct")
                    self.windows.append({"t": ev.get("ts"), "shares": s["main_thread"], "rate": window.get("docs_per_s")})
                self.series.append({"t": ev.get("ts"), "committed": ev.get("committed"), "rate": ev.get("rate"), "pct": ev.get("pct")})
            elif kind == "done":
                self.state["done_event"] = {k: ev.get(k) for k in ("stored", "committed_total", "elapsed_s", "docs_per_s", "cancelled")}
                if ev.get("critical_path"):
                    self.state["critical_path"] = ev["critical_path"]
            elif kind == "fingerprint":
                self.state["fingerprint"] = {"index": ev.get("index"), "total": ev.get("total"), "name": ev.get("name")}
            elif kind == "error":
                self.state["error"] = ev.get("error")

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "state": dict(self.state),
                "metrics": dict(self.metrics),
                "series": list(self.series)[-240:],
                "windows": list(self.windows)[-240:],
                "last_line": self.last_line,
            }
