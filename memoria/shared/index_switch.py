"""Bring back an index that the integrity check set aside (used by the GUI switch)."""
import os
import time
from pathlib import Path


def set_aside(index_path) -> list:
    """Backups named ``<index>.corrupt-<time>``, newest first."""
    path = Path(index_path)
    found = [p for p in path.parent.glob(path.name + ".corrupt-*") if p.name.rsplit("-", 1)[-1].isdigit()]
    return sorted(found, key=lambda p: int(p.name.rsplit("-", 1)[-1]), reverse=True)


def restore(index_path):
    """Swap the newest backup into place and return an ``undo()``. Nothing is ever deleted."""
    backups = set_aside(index_path)
    if not backups:
        raise FileNotFoundError("there is no set-aside index to restore")
    stamp, moved = time.time_ns(), []
    # The rebuilt index's sidecar must go too, or it would vouch for the restored file.
    for current in (str(index_path), f"{index_path}.meta.json", f"{index_path}.training.npz"):
        if os.path.exists(current):
            os.replace(current, f"{current}.replaced-{stamp}")
            moved.append((current, f"{current}.replaced-{stamp}"))
    os.replace(backups[0], index_path)

    def undo():
        os.replace(index_path, backups[0])
        for original, parked in moved:
            os.replace(parked, original)

    return undo
