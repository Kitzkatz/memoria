"""Host facts and dependency availability (so the GUI can explain *why* something would fail)."""
from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Dict, Optional

DEPENDENCIES = ("numpy", "faiss", "onnxruntime", "pydantic", "fastapi", "uvicorn", "sentence_transformers",
                "tokenizers", "pytest", "platformdirs", "scipy")


def _meminfo() -> Dict[str, float]:
    out: Dict[str, float] = {}
    try:
        with open("/proc/meminfo", "r", encoding="ascii") as handle:
            for line in handle:
                key, _, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                    out[key] = float(rest.split()[0]) / 1024.0
    except OSError:
        pass
    return out


def proc_rss_mb(pid: Optional[int]) -> Optional[float]:
    """Resident memory of a process in MiB (Linux ``/proc``; ``None`` elsewhere)."""
    if not pid:
        return None
    try:
        with open(f"/proc/{pid}/status", "r", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


def disk_free(path) -> Optional[dict]:
    try:
        usage = shutil.disk_usage(str(path))
        return {"path": str(path), "free_gb": round(usage.free / 1e9, 2), "total_gb": round(usage.total / 1e9, 2)}
    except OSError:
        return None


def system_info(repo_root, hub_home) -> dict:
    mem = _meminfo()
    version = None
    vf = Path(repo_root) / "_version.py"
    if vf.is_file():
        for line in vf.read_text(encoding="utf-8").splitlines():
            if "__version__" in line and "=" in line:
                version = line.split("=", 1)[1].strip().strip("\"'")
                break
    return {
        "python": sys.version.split()[0], "platform": platform.platform(), "cpus": os.cpu_count(),
        "memory_total_mb": round(mem["MemTotal"]) if "MemTotal" in mem else None,
        "memory_available_mb": round(mem["MemAvailable"]) if "MemAvailable" in mem else None,
        "swap_total_mb": round(mem["SwapTotal"]) if "SwapTotal" in mem else None,
        "dependencies": {name: importlib.util.find_spec(name) is not None for name in DEPENDENCIES},
        "disk": [d for d in (disk_free(repo_root), disk_free(hub_home)) if d],
        "memoria_version": version, "repo_root": str(repo_root), "hub_home": str(hub_home),
    }
