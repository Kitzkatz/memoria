"""Where the hub keeps its own files (jobs, presets). Never inside the repo by default."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

ENV_HOME = "MEMORIA_HUB_HOME"


def hub_home(override=None) -> Path:
    if override:
        base = Path(override)
    elif os.environ.get(ENV_HOME):
        base = Path(os.environ[ENV_HOME])
    else:
        try:
            from platformdirs import user_data_path
            base = Path(user_data_path("memoria")) / "hub"
        except Exception:
            base = Path.home() / ".memoria_hub"
    base.mkdir(parents=True, exist_ok=True)
    return base


def atomic_write_json(path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True, default=str)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def read_json(path, default: Optional[Any] = None) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return default
