"""Safe, bounded, read-only archive inventory helpers."""
from __future__ import annotations

import hashlib
import re
import stat
import tarfile
import zipfile
from pathlib import PurePosixPath


def inspect_archive(path, *, max_members=10000, max_uncompressed_bytes=512 * 1024 * 1024,
                    max_member_bytes=64 * 1024 * 1024):
    """Inventory archive members and hash bounded regular-file payloads.

    Nothing is extracted to disk. Unsafe paths are inventoried but never read.
    Symlinks and non-regular TAR entries are never followed/read.
    """
    name = str(path).lower()
    members: list[dict] = []
    total = 0
    hashed_total = 0
    warnings: list[str] = []

    def safe_name(member_name: str) -> bool:
        normalized = member_name.replace("\\", "/")
        parts = PurePosixPath(normalized).parts
        return (not PurePosixPath(normalized).is_absolute() and ".." not in parts
                and not normalized.startswith("/") and not normalized.startswith("\\")
                and not re.match(r"^[A-Za-z]:", normalized))

    def digest_stream(handle, limit: int) -> tuple[str | None, int]:
        digest = hashlib.sha256()
        read = 0
        while True:
            chunk = handle.read(min(1024 * 1024, limit - read + 1))
            if not chunk:
                break
            read += len(chunk)
            if read > limit:
                return None, read
            digest.update(chunk)
        return digest.hexdigest(), read

    def append_member(member_name: str, size: int, is_dir: bool, is_regular: bool, opener):
        nonlocal total, hashed_total
        total += max(0, size)
        safe = safe_name(member_name)
        sha = None
        hash_status = "not_applicable" if is_dir else "not_hashed"
        if not is_dir and is_regular and safe and size <= max_member_bytes and hashed_total + size <= max_uncompressed_bytes:
            try:
                with opener() as handle:
                    sha, actual = digest_stream(handle, min(max_member_bytes, max_uncompressed_bytes - hashed_total))
                if sha is not None and actual == size:
                    hashed_total += actual
                    hash_status = "complete"
                else:
                    sha = None
                    hash_status = "size_mismatch_or_limit"
            except (OSError, RuntimeError, ValueError, zipfile.BadZipFile, tarfile.TarError):
                hash_status = "read_error"
        elif not is_dir:
            hash_status = "unsafe_path" if not safe else "size_or_budget_limit"
        members.append({
            "name": member_name, "bytes": size, "directory": is_dir,
            "regular_file": is_regular, "path_safe": safe,
            "supported_format": _extension(member_name),
            "content_sha256": sha, "hash_status": hash_status,
        })

    if name.endswith(".zip"):
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            for info in infos[:max_members]:
                mode = (info.external_attr >> 16) & 0xFFFF
                file_type = stat.S_IFMT(mode)
                is_regular = file_type in (0, stat.S_IFREG)
                append_member(info.filename, info.file_size, info.is_dir(), not info.is_dir() and is_regular,
                              lambda info=info: archive.open(info, "r"))
    elif any(name.endswith(s) for s in (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")):
        with tarfile.open(path, "r:*") as archive:
            for index, info in enumerate(archive):
                if index >= max_members:
                    break
                opener = (lambda info=info: archive.extractfile(info)) if info.isfile() else (lambda: None)
                append_member(info.name, info.size, info.isdir(), info.isfile(), opener)
    else:
        raise ValueError("Unsupported archive format")

    if len(members) >= max_members:
        warnings.append("Archive member limit reached; inventory may be incomplete.")
    if total > max_uncompressed_bytes:
        warnings.append("Total uncompressed size exceeds configured safety limit; some contents were not hashed.")
    if any(m["bytes"] > max_member_bytes for m in members):
        warnings.append("One or more members exceed the per-member read/hash limit.")
    if any(not m["path_safe"] for m in members):
        warnings.append("Unsafe archive member paths were inventoried but not read.")
    return {
        "member_count": len(members), "uncompressed_bytes_listed": total,
        "uncompressed_bytes_hashed": hashed_total, "members": members,
        "safe_to_inspect_with_limits": total <= max_uncompressed_bytes and all(m["path_safe"] for m in members),
        "warnings": warnings,
    }


def _extension(name: str) -> str:
    n = name.lower()
    for ext in (".jsonl.gz", ".ndjson.gz", ".json.gz", ".csv.gz", ".tsv.gz", ".xml.gz", ".txt.gz", ".tar.gz", ".tar.bz2", ".tar.xz"):
        if n.endswith(ext):
            return ext
    return PurePosixPath(n).suffix
