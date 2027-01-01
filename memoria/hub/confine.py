"""Keeps the paths a Hub request can make Memoria read inside the Hub's authorised folders."""
from __future__ import annotations

import os
from pathlib import Path

from . import registry

#: scanning a dataset folder for links that leave the roots stops (and refuses) beyond this many entries
MAX_SCAN = 200_000
#: free-text fields that also name a folder or file a job reads from and writes to
TEXT_PATH_KEYS = ("cache_dir", "workdir", "output", "output_dir", "report_json")
REFUSED = "Path is not available. Use a location inside a folder listed with --root or MEMORIA_HUB_ROOTS."


class Refused(ValueError):
    def __init__(self):
        super().__init__(REFUSED)


def _inside(path: str, roots) -> bool:
    for root in roots:
        try:
            if os.path.commonpath([path, str(root)]) == str(root):
                return True
        except ValueError:
            continue
    return False


def check(value, roots, base) -> str:
    """The canonical form of ``value`` (relative to ``base``) if it and everything linked below it is allowed."""
    text = str(value)
    if not text or text.startswith("-"):
        raise Refused()
    path = Path(text).expanduser()
    try:
        real = os.path.realpath(path if path.is_absolute() else Path(base) / path)
        if not _inside(real, roots):
            raise Refused()
        if os.path.isdir(real):
            _check_links(real, roots)
    except (ValueError, OSError):
        raise Refused() from None
    return real


def _check_links(folder: str, roots) -> None:
    seen, pending = 0, [folder]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                seen += 1
                if seen > MAX_SCAN:
                    raise Refused()
                if entry.is_symlink():
                    # Both the target and, for a linked folder, its own contents must stay inside.
                    target = os.path.realpath(entry.path)
                    if not _inside(target, roots):
                        raise Refused()
                elif entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)


def check_values(adapter: str, values: dict, roots, base) -> dict:
    """Check every path field of an adapter form, including defaults. Returns the values to launch with."""
    spec = registry.get(adapter)
    out = dict(values)
    for field in spec.fields:
        is_path = field.kind in registry.PATH_KINDS
        if not is_path and field.key not in TEXT_PATH_KEYS:
            continue
        raw = values.get(field.key)
        given = raw not in (None, "", []) and (is_path or str(raw) != str(field.default))
        if not given:
            if not is_path:
                continue                      # a shipped relative default, left exactly as it is
            raw = field.default
        if raw in (None, "", []):
            continue
        items = list(raw) if isinstance(raw, (list, tuple)) else [raw]
        if not given:
            # A shipped default may simply not exist; validation reports that without reading anything.
            for item in items:
                check(item, roots, base)
            continue
        resolved = [check(item, roots, base) for item in items]
        out[field.key] = resolved if isinstance(raw, (list, tuple)) else resolved[0]
    return out
