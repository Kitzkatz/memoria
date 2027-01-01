"""Default settings-profile selection for bulk-ingestion runs.

Large ingestions have a known-good configuration that is expensive to get
wrong: a quantized ONNX embedder, an IVF-PQ FAISS index, dataset sharding and
bulk-load SQLite pragmas.  Those settings live in the composable profile
``config_profiles/bulk_ingest.py`` (with ``onnx_embedder`` and ``sqlite_zstd``
available to layer on top).  This module makes ``bulk_ingest`` the *default* for
a large ``--source`` without ever overriding an explicit choice, so small
collections keep the ordinary defaults and large ones get the safe bulk setup
automatically.

Everything here is pure standard library and import-safe: it has to run
**before** ``cache.config`` is imported, because the settings singleton is
built (and ``MEMORY_CONFIG_PROFILES`` read) at that import.

Precedence, highest first:

1. ``--no-default-profile``                      -> never touch anything
2. ``MEMORY_CONFIG_PROFILES`` already in the env -> user decided, respect it
3. ``--config-profile NAME[,NAME]`` / ``none``   -> explicit CLI selection
4. large source detected (>= ``BULK_THRESHOLD_BYTES``) -> ``bulk_ingest``
   (listed first, so any profile already in the user's config.toml still wins)
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Mapping, MutableMapping, Optional, Sequence

BULK_PROFILE = "bulk_ingest"
ENV_VAR = "MEMORY_CONFIG_PROFILES"
BULK_THRESHOLD_BYTES = 1 << 30          # 1 GiB of source data
_DATA_SUFFIXES = (".jsonl", ".json", ".tsv", ".txt", ".ndjson", ".csv",
                  ".gz", ".bz2", ".xz", ".lzma", ".gzip")

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass
class ProfileDecision:
    """What the resolver decided and why (shown in logs and in the hub UI)."""

    profiles: Optional[List[str]] = None     # None => leave the environment alone
    reason: str = ""
    applied: bool = False
    bulk_detected: bool = False
    source_bytes: int = 0
    notes: List[str] = field(default_factory=list)

    @property
    def env_value(self) -> Optional[str]:
        return None if self.profiles is None else ",".join(self.profiles)


# ----------------------------------------------------------------------
# bulk detection
# ----------------------------------------------------------------------

def source_size_bytes(path) -> int:
    """Cheap size of a source: one file, or the data files of a shard directory.

    Only ``stat`` calls are made; nothing is read.  Returns 0 when the path does
    not exist (the caller reports that error later, with better context).
    """
    try:
        p = Path(path).expanduser()
        if p.is_file():
            return p.stat().st_size
        if p.is_dir():
            total = 0
            for item in p.iterdir():
                if item.is_file() and item.name.lower().endswith(_DATA_SUFFIXES):
                    total += item.stat().st_size
            return total
    except OSError:
        pass
    return 0


# ----------------------------------------------------------------------
# argv scanning (argparse is not usable this early)
# ----------------------------------------------------------------------

def _flag_values(argv: Sequence[str], flag: str) -> List[str]:
    """Every value given for ``--flag value`` / ``--flag=value`` (repeatable)."""
    values: List[str] = []
    args = list(argv)
    for index, token in enumerate(args):
        if token == flag:
            if index + 1 < len(args):
                values.append(args[index + 1])
        elif token.startswith(flag + "="):
            values.append(token[len(flag) + 1:])
    return values


def _has_flag(argv: Sequence[str], flag: str) -> bool:
    return any(token == flag or token.startswith(flag + "=") for token in argv)


def parse_profile_names(raw: Iterable[str]) -> List[str]:
    """Split/validate profile names. ``none`` (alone) means: no profiles."""
    names: List[str] = []
    for chunk in raw:
        for piece in str(chunk).split(","):
            piece = piece.strip()
            if not piece or piece.lower() in ("none", "off", "null"):
                continue
            if not _NAME_RE.fullmatch(piece):
                raise ValueError(f"Invalid settings profile name: {piece!r}")
            if piece not in names:
                names.append(piece)
    return names


def user_config_profiles(config_path=None) -> List[str]:
    """CONFIG_PROFILES from the user's config.toml (best effort, never raises)."""
    try:
        import tomllib

        if config_path is None:
            from platformdirs import user_config_path

            config_path = user_config_path("memoria") / "config.toml"
        path = Path(config_path)
        if not path.is_file():
            return []
        with path.open("rb") as handle:
            data = tomllib.load(handle)
        value = data.get("CONFIG_PROFILES", [])
        if isinstance(value, str):
            value = [value]
        return [str(v) for v in value if isinstance(v, str) and _NAME_RE.fullmatch(v)]
    except Exception:
        return []


def profile_available(name: str, profiles_dir=None) -> bool:
    if profiles_dir is None:
        profiles_dir = Path(__file__).resolve().parent.parent / "config_profiles"
    return (Path(profiles_dir) / f"{name}.py").is_file()


# ----------------------------------------------------------------------
# resolution
# ----------------------------------------------------------------------

def detect_bulk_invocation(argv: Sequence[str], threshold: int = BULK_THRESHOLD_BYTES) -> int:
    """Size in bytes of the ``--source`` if it is large enough for bulk defaults, else 0."""
    sources = _flag_values(argv, "--source")
    if not sources:
        return 0
    size = source_size_bytes(sources[-1])
    return size if size >= threshold else 0


def resolve_default_profiles(
    argv: Sequence[str],
    environ: Optional[Mapping[str, str]] = None,
    *,
    user_profiles: Optional[Sequence[str]] = None,
    cwd=None,
    profiles_dir=None,
    threshold: int = BULK_THRESHOLD_BYTES,
) -> ProfileDecision:
    """Pure decision function: returns what to export, mutates nothing."""
    environ = os.environ if environ is None else environ

    if _has_flag(argv, "--no-default-profile"):
        return ProfileDecision(reason="--no-default-profile given")

    if ENV_VAR in environ:
        return ProfileDecision(reason=f"{ENV_VAR} already set; respecting it")

    explicit = _flag_values(argv, "--config-profile")
    if explicit:
        names = parse_profile_names(explicit)
        missing = [n for n in names if not profile_available(n, profiles_dir)]
        if missing:
            raise ValueError(f"Unknown settings profile(s): {missing}")
        return ProfileDecision(
            profiles=names,
            applied=True,
            reason="explicit --config-profile" if names else "explicit --config-profile none",
        )

    size = detect_bulk_invocation(argv, threshold)
    if not size:
        return ProfileDecision(reason="source is below the bulk-ingestion threshold")

    decision = ProfileDecision(bulk_detected=True, source_bytes=size)
    if not profile_available(BULK_PROFILE, profiles_dir):
        decision.reason = f"large source detected but config_profiles/{BULK_PROFILE}.py is missing"
        decision.notes.append(decision.reason)
        return decision

    existing = list(user_profiles) if user_profiles is not None else user_config_profiles()
    names = [BULK_PROFILE] + [p for p in existing if p != BULK_PROFILE]
    decision.profiles = names
    decision.applied = True
    decision.reason = (
        f"large source ({size / (1 << 30):.1f} GiB) -> default profile {BULK_PROFILE!r}"
    )
    if len(names) > 1:
        decision.notes.append(
            "config.toml already lists profiles "
            f"{existing}; they are kept and take precedence over {BULK_PROFILE!r}"
        )
    return decision


def apply_default_profiles(
    argv: Optional[Sequence[str]] = None,
    environ: Optional[MutableMapping[str, str]] = None,
    **kwargs,
) -> ProfileDecision:
    """Resolve and export ``MEMORY_CONFIG_PROFILES``. Call before ``cache.config``."""
    import sys

    argv = sys.argv[1:] if argv is None else argv
    target = os.environ if environ is None else environ
    decision = resolve_default_profiles(argv, target, **kwargs)
    if decision.applied and decision.profiles is not None:
        target[ENV_VAR] = decision.env_value
    return decision


__all__ = [
    "BULK_PROFILE",
    "BULK_THRESHOLD_BYTES",
    "ENV_VAR",
    "ProfileDecision",
    "apply_default_profiles",
    "resolve_default_profiles",
    "detect_bulk_invocation",
    "source_size_bytes",
    "parse_profile_names",
    "user_config_profiles",
    "profile_available",
]
