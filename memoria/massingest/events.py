"""Structured event sinks: let a UI follow an ingestion run without scraping logs."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Optional


class JsonlEventSink:
    """Append each pipeline event as one JSON line (flushed, thread-safe)."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._handle = open(self.path, "a", encoding="utf-8")

    def __call__(self, event: dict) -> None:
        line = json.dumps(event, default=str, separators=(",", ":"))
        with self._lock:
            self._handle.write(line + "\n")
            self._handle.flush()

    def close(self) -> None:
        with self._lock:
            if not self._handle.closed:
                self._handle.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_events(path, *, since: int = 0, types: Optional[Iterable[str]] = None, limit: Optional[int] = None) -> List[dict]:
    """Read events back; tolerates a half-written final line."""
    path = Path(path)
    if not path.is_file():
        return []
    wanted = set(types) if types else None
    out: List[dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index < since:
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if wanted and event.get("type") not in wanted:
                continue
            out.append(event)
            if limit is not None and len(out) >= limit:
                break
    return out


def fanout(*sinks: Optional[Callable[[dict], None]]) -> Callable[[dict], None]:
    """Call several sinks; one failing sink never starves the others."""
    active = [s for s in sinks if s is not None]

    def emit(event: dict) -> None:
        for sink in active:
            try:
                sink(event)
            except Exception:
                pass

    return emit


__all__ = ["JsonlEventSink", "read_events", "fanout"]
