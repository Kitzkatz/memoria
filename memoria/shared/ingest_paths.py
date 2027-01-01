"""Which files the network-facing servers may read on behalf of a request."""
from __future__ import annotations

import os

ROOTS_VARIABLE = "MEMORIA_INGEST_ROOTS"


def ingest_roots() -> list:
    """Canonical authorised directories. Nothing is authorised until the variable is set.

    Relative entries are ignored, because they would depend on where the server was started.
    """
    roots = []
    for item in os.environ.get(ROOTS_VARIABLE, "").split(os.pathsep):
        item = os.path.expanduser(item.strip())
        if item and os.path.isabs(item):
            roots.append(os.path.realpath(item))
    return roots


def is_within(real_path: str, root: str) -> bool:
    """Both arguments must already be canonical (``os.path.realpath``)."""
    try:
        return os.path.commonpath([real_path, root]) == root
    except ValueError:                        # different drives, or a relative path
        return False


def is_missing_inside_roots(path) -> bool:
    """True only for an authorised location with nothing there. Says nothing about paths outside the roots."""
    if not isinstance(path, str) or not path:
        return False
    try:
        real = os.path.realpath(path)
        return any(is_within(real, root) for root in ingest_roots()) and not os.path.exists(real)
    except (ValueError, OSError):
        return False


def authorised_path(path, kind: str) -> str | None:
    """The canonical form of ``path`` if it is an existing ``"file"`` or ``"dir"`` inside a root, else ``None``."""
    if not isinstance(path, str) or not path:
        return None
    try:
        real = os.path.realpath(path)
        if not any(is_within(real, root) for root in ingest_roots()):
            return None
        exists = os.path.isfile(real) if kind == "file" else os.path.isdir(real)
    except (ValueError, OSError):
        return None
    return real if exists else None
