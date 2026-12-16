"""Composable profiles for system-wide Memoria settings."""
from __future__ import annotations

import importlib
import re
from collections import OrderedDict
from collections.abc import Mapping

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def load_settings_profiles(names, allowed_settings):
    """Load partial settings overlays in selection order. Later profiles win."""
    merged = {}
    loaded = OrderedDict()

    for raw_name in names or []:
        name = str(raw_name).strip()
        if not name:
            continue
        if not _NAME_RE.fullmatch(name):
            raise ValueError(f"Invalid settings profile name: {name!r}")
        if name in loaded:
            continue

        module = importlib.import_module(f"config_profiles.{name}")
        profile = getattr(module, "PROFILE", None)
        if not isinstance(profile, Mapping):
            raise TypeError(f"Settings profile {name!r} must export PROFILE as a mapping")
        if profile.get("name", name) != name:
            raise ValueError(f"Settings profile {name!r} has a mismatched PROFILE name")

        settings = profile.get("settings")
        if not isinstance(settings, Mapping):
            raise TypeError(f"Settings profile {name!r} must contain a settings mapping")
        if "CONFIG_PROFILES" in settings:
            raise ValueError("A settings profile cannot select other settings profiles")

        unknown = set(settings) - set(allowed_settings)
        if unknown:
            raise ValueError(
                f"Settings profile {name!r} contains unknown settings: {sorted(unknown)}"
            )

        merged.update(settings)
        loaded[name] = profile

    return merged


__all__ = ["load_settings_profiles"]
