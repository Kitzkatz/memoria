"""Sandboxed directory browsing for the dataset picker (read-only, root-restricted)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

DATA_SUFFIXES = (".json", ".jsonl", ".tsv", ".txt", ".csv", ".gz", ".bz2", ".xz", ".db", ".sqlite", ".md", ".qrels")


class BrowseError(ValueError):
    pass


def default_roots(repo_root) -> List[Path]:
    env = os.environ.get("MEMORIA_HUB_ROOTS")
    if env:
        return [Path(p).expanduser().resolve() for p in env.split(os.pathsep) if p.strip()]
    roots = [Path(repo_root), Path.home(), Path.cwd()]
    for extra in ("/mnt", "/media", "/data", "/srv", "/Volumes", "/run/media"):
        if Path(extra).is_dir():
            roots.append(Path(extra))
    if os.name == "nt":
        roots += [Path(f"{c}:/") for c in "CDEFGH" if Path(f"{c}:/").exists()]
    seen, out = set(), []
    for r in roots:
        try:
            rr = r.resolve()
        except OSError:
            continue
        if str(rr) not in seen:
            seen.add(str(rr))
            out.append(rr)
    return out


def _inside(path: Path, roots: Sequence[Path]) -> bool:
    return any(path == r or r in path.parents for r in roots)


def resolve_inside(path, roots: Sequence[Path]) -> Path:
    p = Path(path).expanduser()
    try:
        resolved = p.resolve()
    except OSError as exc:
        raise BrowseError(f"cannot resolve {path}: {exc}") from exc
    if not _inside(resolved, roots):
        raise BrowseError("path is outside the folders the hub may browse (set MEMORIA_HUB_ROOTS to add more)")
    return resolved


def list_dir(path, roots: Sequence[Path], *, show_hidden: bool = False, limit: int = 2000) -> dict:
    target = resolve_inside(path, roots)
    if not target.is_dir():
        raise BrowseError(f"not a directory: {target}")
    entries = []
    try:
        children = sorted(target.iterdir(), key=lambda c: (not c.is_dir(), c.name.lower()))
    except PermissionError as exc:
        raise BrowseError(f"permission denied: {target}") from exc
    for child in children:
        if not show_hidden and child.name.startswith("."):
            continue
        try:
            st = child.stat()
            is_dir = child.is_dir()
        except OSError:
            continue
        entries.append({
            "name": child.name, "path": str(child), "dir": is_dir,
            "size": None if is_dir else st.st_size, "mtime": st.st_mtime,
            "data": (not is_dir) and child.name.lower().endswith(DATA_SUFFIXES),
        })
        if len(entries) >= limit:
            break
    parent = target.parent if _inside(target.parent.resolve(), roots) and target.parent != target else None
    return {"path": str(target), "parent": str(parent) if parent else None, "entries": entries,
            "truncated": len(entries) >= limit}


def places(repo_root, roots: Sequence[Path]) -> List[dict]:
    out = [{"label": "Memoria repo", "path": str(Path(repo_root).resolve())}, {"label": "Home", "path": str(Path.home())}]
    for r in roots:
        if str(r) not in {o["path"] for o in out}:
            out.append({"label": str(r), "path": str(r)})
    return out
