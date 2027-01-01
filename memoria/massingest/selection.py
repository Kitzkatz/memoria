"""``--limit-shards``: consume a bounded number of *source* shard files per run.

A source shard is one data file of a ``--source`` directory, in the same natural filename order the
reader uses. It is not an ingestion batch and not a physical vector shard (``--shard-size``).

The selection is saved in the working directory before anything is read. While it is unfinished
(interrupted run), the next limited run finishes that same selection and adds nothing to it, so a
resume never consumes a shard that was not selected.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from . import sources as _sources

STATE_NAME = "shard_selection.json"
COUNTS_NAME = "shard_selection_counts.json"


@dataclass
class Selection:
    """``counts[i]`` is the record count of source shard ``i``; only selected and earlier ones are known."""

    names: List[str]
    counts: List[int] = field(default_factory=list)
    first: int = 0              # index of the first shard this run reads
    through: int = 0            # one past the last selected shard
    resumed: bool = False       # an unfinished earlier selection is being finished

    @property
    def available(self) -> int:
        return len(self.names)

    @property
    def selected(self) -> int:
        return self.through - self.first

    @property
    def record_limit(self) -> int:
        """Committed-record count at which the selection is finished."""
        return sum(self.counts[:self.through])

    @property
    def covers_everything(self) -> bool:
        return self.through >= self.available


def consumed_shards(counts: List[int], committed: int) -> int:
    """How many leading source shards are fully committed."""
    total = done = 0
    for count in counts:
        total += count
        if total > committed:
            break
        done += 1
    return done


def _count(spec, index_cache, number: int, path: Path) -> int:
    known = index_cache.get(path)
    if known is None:
        if spec.strict:
            known = _sources.count_shard_records(path, spec)
        else:           # non-strict readers skip bad lines, so only the reader knows the record count
            known = sum(1 for _ in _sources.iter_shard_records(spec, number))
        index_cache.put(path, known)
    return known


def load_state(cache_dir) -> Optional[dict]:
    try:
        value = json.loads((Path(cache_dir) / STATE_NAME).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def clear_state(cache_dir) -> None:
    (Path(cache_dir) / STATE_NAME).unlink(missing_ok=True)


def save_state(cache_dir, selection: Selection, fingerprint: str) -> None:
    path = Path(cache_dir) / STATE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    with open(partial, "w", encoding="utf-8") as handle:
        json.dump({"version": 1, "fingerprint": fingerprint, "through": selection.through,
                   "available": selection.available, "counts": selection.counts}, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, path)


def select(spec, *, limit: int, committed: int, cache_dir, fingerprint: str, persist: bool = True) -> Selection:
    """Choose the source shards for one run. ``persist=False`` (dry run) writes nothing."""
    if limit < 1:
        raise ValueError("--limit-shards must be at least 1")
    if not spec.is_directory:
        raise ValueError("--limit-shards needs --source to be a directory of shard files")
    files = spec.shard_files()
    cache = _sources.ShardCountIndex(Path(cache_dir) / COUNTS_NAME if persist else None)
    selection = Selection(names=[f.name for f in files])
    counts = selection.counts

    def count_through(end: int) -> None:
        while len(counts) < end:
            counts.append(_count(spec, cache, len(counts), files[len(counts)]))

    # Count forward until the first shard that is not fully committed.
    total = 0
    while len(counts) < len(files):
        count_through(len(counts) + 1)
        total += counts[-1]
        if total > committed:
            break
    selection.first = consumed_shards(counts, committed)

    state = load_state(cache_dir)
    pending = None
    if state and state.get("fingerprint") == fingerprint:
        through = min(int(state.get("through", 0)), len(files))
        count_through(through)
        if through > selection.first and committed < sum(counts[:through]):
            pending = through
    if pending is not None:
        selection.through, selection.resumed = pending, True
    else:
        selection.through = min(selection.first + limit, len(files))
    count_through(selection.through)
    if persist:
        save_state(cache_dir, selection, fingerprint)
    return selection


def describe(selection: Selection) -> str:
    span = f" (#{selection.first + 1}-#{selection.through}: {selection.names[selection.first]} .. " \
           f"{selection.names[selection.through - 1]})" if selection.selected else ""
    note = "; finishing the unfinished earlier selection" if selection.resumed else ""
    return (f"Source shards: available {selection.available} | already consumed {selection.first} | "
            f"selected {selection.selected}{span} | remaining after this run {selection.available - selection.through}{note}")


def progress(counts: List[int], available: int, committed: int) -> dict:
    done = consumed_shards(counts, committed)
    return {"available": available, "consumed": done, "remaining": available - done,
            "partially_consumed": int(done < available and committed > sum(counts[:done]))}


__all__ = ["STATE_NAME", "Selection", "clear_state", "consumed_shards", "describe", "load_state", "progress", "save_state", "select"]
