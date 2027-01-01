"""Composable, opt-in retrieval profiles.

Each profile is a Python module exporting ``PROFILE`` (a mapping).  Profiles
are declarative and are loaded only when named in RETRIEVAL_PROFILES.
"""

from __future__ import annotations

import importlib
import re
from collections import OrderedDict

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def load_profiles(names):
    """Load selected profile modules in configuration order."""
    loaded = OrderedDict()
    for raw_name in names or []:
        name = str(raw_name).strip()
        if not name:
            continue
        if not _NAME_RE.fullmatch(name):
            raise ValueError(f"Invalid retrieval profile name: {name!r}")
        if name in loaded:
            continue
        module = importlib.import_module(f"retrieval.profiles.{name}")
        profile = getattr(module, "PROFILE", None)
        if not isinstance(profile, dict):
            raise TypeError(f"Retrieval profile '{name}' must export PROFILE as a dict")
        if profile.get("name", name) != name:
            raise ValueError(f"Retrieval profile '{name}' has a mismatched PROFILE name")
        clauses = profile.get("weighted_phrases", [])
        if not isinstance(clauses, list):
            raise TypeError(f"Retrieval profile '{name}' weighted_phrases must be a list")
        for clause in clauses:
            if not isinstance(clause, dict) or not str(clause.get("phrase", "")).strip():
                raise ValueError(f"Invalid weighted phrase in retrieval profile '{name}'")
            if int(clause.get("proximity", 0)) < 0 or float(clause.get("boost", 1.0)) < 0:
                raise ValueError(f"Negative proximity/boost in retrieval profile '{name}'")
        loaded[name] = profile
    return loaded


__all__ = ["load_profiles"]
