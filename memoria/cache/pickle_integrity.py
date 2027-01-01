"""
SHA-256 sidecar checksums for pickle-based caches.

Unpickling executes code, so a cache file that was swapped or corrupted on
disk is a real risk.  Every pickle Memoria writes gets a ``<file>.sha256``
sidecar; every load verifies it first and refuses a file that no longer
matches.  Callers already treat a failed load as "rebuild", so a refused file
simply gets regenerated.

Legacy caches written before checksums existed have no sidecar.  By default
the first load adopts the file (writes a sidecar, trust-on-first-use) and logs
a warning.  Set ``PICKLE_CHECKSUM_REQUIRED = true`` to refuse them instead.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

SIDECAR_SUFFIX = ".sha256"
_CHUNK = 1024 * 1024


class PickleIntegrityError(ValueError):
    """Raised when a pickle file does not match its recorded checksum."""


def checksum_path(path) -> Path:
    path = Path(path)
    return path.with_name(path.name + SIDECAR_SUFFIX)


def _digest(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK), b""):
            sha.update(block)
    return sha.hexdigest()


def write_checksum(path) -> str:
    """Record the checksum of ``path`` (call after the file is finalized)."""
    path = Path(path)
    digest = _digest(path)
    sidecar = checksum_path(path)
    temporary = sidecar.with_name(sidecar.name + ".tmp")
    temporary.write_text(digest + "\n", encoding="utf-8")
    os.replace(temporary, sidecar)
    return digest


def _required() -> bool:
    try:
        from cache.config import settings

        return bool(getattr(settings, "PICKLE_CHECKSUM_REQUIRED", False))
    except Exception:
        return False


def verify_pickle(path) -> None:
    """
    Raise PickleIntegrityError unless ``path`` matches its sidecar checksum.

    Call immediately before ``pickle.load``.
    """
    path = Path(path)
    sidecar = checksum_path(path)

    if not sidecar.is_file():
        if _required():
            raise PickleIntegrityError(
                f"{path} has no checksum sidecar and PICKLE_CHECKSUM_REQUIRED is set"
            )
        logger.warning(
            "No checksum for %s; trusting it on first use and recording one.", path
        )
        try:
            write_checksum(path)
        except OSError:
            pass  # read-only location: still allowed to load
        return

    expected = sidecar.read_text(encoding="utf-8").strip().lower()
    actual = _digest(path)
    if expected != actual:
        raise PickleIntegrityError(
            f"Checksum mismatch for {path} (expected {expected[:12]}…, got {actual[:12]}…); "
            "refusing to unpickle. Delete the file to rebuild it."
        )
