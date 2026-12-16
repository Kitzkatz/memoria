"""Raw memory readers (all take optional paths so they are testable with fake /proc files)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

MEMINFO = "/proc/meminfo"
CGROUP_V2 = "/sys/fs/cgroup"
CGROUP_V1 = "/sys/fs/cgroup/memory"
_UNLIMITED = 1 << 60


def meminfo_mib(path: str = MEMINFO) -> Dict[str, float]:
    """``/proc/meminfo`` as MiB (``MemTotal``, ``MemAvailable``, ``SwapTotal`` ...); ``{}`` if unreadable."""
    out: Dict[str, float] = {}
    try:
        with open(path, "r", encoding="ascii") as handle:
            for line in handle:
                key, _, rest = line.partition(":")
                parts = rest.split()
                if parts:
                    try:
                        out[key.strip()] = int(parts[0]) / 1024.0
                    except ValueError:
                        continue
    except OSError:
        return {}
    return out


def _read_int(path: Path) -> Optional[int]:
    try:
        text = path.read_text(encoding="ascii").strip()
    except OSError:
        return None
    if not text or text == "max":
        return _UNLIMITED
    try:
        return int(text)
    except ValueError:
        return None


def cgroup_limits_mib(root: str = CGROUP_V2, v1_root: str = CGROUP_V1) -> Optional[Dict[str, float]]:
    """``{"limit": MiB or None (unlimited), "usage": MiB}`` for this container, v2 first then v1."""
    base = Path(root)
    limit, usage = _read_int(base / "memory.max"), _read_int(base / "memory.current")
    if usage is None:
        v1 = Path(v1_root)
        limit, usage = _read_int(v1 / "memory.limit_in_bytes"), _read_int(v1 / "memory.usage_in_bytes")
    if usage is None:
        return None
    unlimited = limit is None or limit >= _UNLIMITED // 2
    return {"limit": None if unlimited else limit / 1048576.0, "usage": usage / 1048576.0}


def process_rss_mib(pid: Optional[int] = None) -> Optional[float]:
    """Resident set of ``pid`` (default: this process) in MiB. Linux ``/proc`` only."""
    target = pid if pid is not None else os.getpid()
    try:
        with open(f"/proc/{target}/status", "r", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        return None
    return None
