"""Index loading that honours ``SHARD_MMAP`` and records what actually happened."""
from __future__ import annotations

from pathlib import Path

from cache.config import settings
from core.logger import debug


def is_mapped(path) -> bool:
    """True if this process currently has ``path`` memory-mapped (Linux)."""
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as handle:
            return str(Path(path).resolve()) in handle.read()
    except OSError:
        return False


def load_index(path, budget=None, label=None):
    """``faiss.read_index`` with verified mmap. Falls back to a normal load and says why."""
    import faiss

    path = str(path)
    label = label or Path(path).name
    index, mode = None, "memory (SHARD_MMAP = false)"
    if getattr(settings, "SHARD_MMAP", True):
        # IO_FLAG_MMAP alone leaves Flat codes on the heap; IFC is the flag that maps them.
        flag = getattr(faiss, "IO_FLAG_MMAP_IFC", None)
        if flag is None:
            mode = "memory (this FAISS build cannot mmap)"
        else:
            try:
                index = faiss.read_index(path, flag)
                if not Path("/proc/self/maps").exists():
                    mode = "mmap requested (cannot be verified on this OS)"
                else:
                    mode = "mmap" if is_mapped(path) else "memory (mmap not used for this index type)"
            except RuntimeError as exc:
                mode = f"memory (mmap failed: {str(exc).splitlines()[-1][:120]})"
        if mode != "mmap":
            debug(f"[shards] {label}: {mode}")
    if index is None:
        if budget is not None:
            budget.require(Path(path).stat().st_size / (1024 * 1024), f"Loading {label}")
        index = faiss.read_index(path)
    if budget is not None:
        budget.load_modes[label] = mode
    return index
