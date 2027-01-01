"""Saved run presets (adapter + form values + settings selection)."""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .state import atomic_write_json, read_json

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.\-]{0,63}$")

BUILTIN: Dict[str, dict] = {
    "bulk: ingest a large collection": {
        "adapter": "massingest", "profiles": None, "overrides": {},
        "values": {"batch_size": 512, "progress_interval": 10, "fts5": True},
        "notes": "Pick the corpus file or shard folder; the bulk_ingest settings profile is applied automatically for large sources. Resumable.",
    },
    "ingest: 1k smoke test": {
        "adapter": "massingest", "profiles": [], "overrides": {},
        "values": {"limit_docs": 1000, "dataset": "smoke"},
        "notes": "Tiny end-to-end run with no settings profile; safe on any machine.",
    },
    "longmemeval: fusion": {
        "adapter": "longmemeval", "profiles": None, "overrides": {}, "values": {"retrieval_mode": "fusion"},
        "notes": "Baseline fusion run; compare results with the Results > Compare tool to catch regressions.",
    },
    "inspect before ingest": {
        "adapter": "massingest_inspect", "profiles": None, "overrides": {}, "values": {"preview": 5, "count": False},
        "notes": "Validate a corpus and preview its first records.",
    },
}


class PresetError(ValueError):
    pass


class PresetStore:
    def __init__(self, home):
        self.path = Path(home) / "presets.json"

    def _load(self) -> Dict[str, dict]:
        data = read_json(self.path, {})
        return data if isinstance(data, dict) else {}

    def list(self) -> List[dict]:
        user = self._load()
        rows = [{"name": n, "builtin": True, **p} for n, p in BUILTIN.items()]
        rows += [{"name": n, "builtin": False, **p} for n, p in sorted(user.items())]
        return rows

    def get(self, name: str) -> dict:
        if name in BUILTIN:
            return {"name": name, "builtin": True, **BUILTIN[name]}
        user = self._load()
        if name not in user:
            raise PresetError(f"unknown preset: {name!r}")
        return {"name": name, "builtin": False, **user[name]}

    def save(self, name: str, adapter: str, values: Dict[str, Any], *, profiles: Optional[List[str]] = None,
             overrides: Optional[Dict[str, Any]] = None, notes: str = "") -> dict:
        if name in BUILTIN:
            raise PresetError("cannot overwrite a built-in preset; choose another name")
        if not _NAME_RE.match(name or ""):
            raise PresetError("preset names use letters, digits, spaces, '_', '-', '.' (max 64)")
        from . import registry
        registry.get(adapter)                       # raises KeyError for unknown adapters
        user = self._load()
        user[name] = {"adapter": adapter, "values": values, "profiles": profiles, "overrides": overrides or {},
                      "notes": notes, "saved": time.time()}
        atomic_write_json(self.path, user)
        return self.get(name)

    def delete(self, name: str) -> None:
        if name in BUILTIN:
            raise PresetError("built-in presets cannot be deleted")
        user = self._load()
        if name not in user:
            raise PresetError(f"unknown preset: {name!r}")
        del user[name]
        atomic_write_json(self.path, user)
