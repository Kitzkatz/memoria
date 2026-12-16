"""Turn "adapter + form values + settings selection" into a concrete, inspectable launch plan.

The same plan object backs the GUI's *Preview*, a real run, and the exported
shell script, so what you see is exactly what runs.
"""
from __future__ import annotations

import os
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from massingest import profiles as _profiles

from . import registry
from .configview import ConfigError, ConfigService, PROFILES_ENV

#: adapters whose large-source invocations default to the bulk_ingest settings profile
BULK_AWARE = ("massingest",)


@dataclass
class LaunchPlan:
    adapter: str
    title: str
    command: List[str]
    env: Dict[str, str]                      # additions to the inherited environment
    cwd: str
    profiles: Optional[List[str]]            # None => no profile env set by the hub
    profile_reason: str = ""
    bulk_detected: bool = False
    errors: List[str] = field(default_factory=list)
    warnings: List[dict] = field(default_factory=list)
    values: Dict[str, Any] = field(default_factory=dict)
    overrides: Dict[str, Any] = field(default_factory=dict)
    events_path: Optional[str] = None

    @property
    def ok(self) -> bool:
        return not self.errors and not any(w["level"] == "error" for w in self.warnings)

    def shell_line(self, python: str = "python3") -> str:
        cmd = [python] + self.command[1:]
        return " ".join(shlex.quote(p) for p in cmd)

    def as_dict(self) -> dict:
        return {
            "adapter": self.adapter, "title": self.title, "command": self.command,
            "shell": self.shell_line(), "env": self.env, "cwd": self.cwd, "profiles": self.profiles,
            "profile_reason": self.profile_reason, "bulk_detected": self.bulk_detected,
            "errors": self.errors, "warnings": self.warnings, "ok": self.ok,
            "values": self.values, "overrides": self.overrides, "events_path": self.events_path,
        }


def plan_launch(
    adapter_id: str,
    values: Mapping[str, Any],
    *,
    repo_root,
    config: Optional[ConfigService] = None,
    profiles: Optional[Sequence[str]] = None,
    overrides: Optional[Mapping[str, Any]] = None,
    python: Optional[str] = None,
    events_path: Optional[str] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> LaunchPlan:
    """Validate and assemble a launch. ``profiles=None`` means "choose automatically"."""
    repo_root = Path(repo_root)
    environ = os.environ if environ is None else environ
    spec = registry.get(adapter_id)
    config = config or ConfigService(repo_root, environ=environ)
    merged = {**spec.defaults(), **{k: v for k, v in values.items() if v is not None}}
    overrides = dict(overrides or {})

    plan = LaunchPlan(
        adapter=adapter_id, title=spec.title, command=[], env={}, cwd=str(repo_root),
        profiles=None, values=dict(merged), overrides=overrides,
    )
    plan.errors.extend(spec.validate({k: merged[k] for k in merged}, repo_root=repo_root))

    # ---- settings profiles + overrides ----------------------------------
    if spec.settings_aware:
        try:
            if profiles is not None:
                plan.profiles = list(profiles)
                plan.profile_reason = "selected in the hub"
                plan.env.update(config.env_for_job(profiles=plan.profiles, overrides=overrides))
            else:
                plan.env.update(config.env_for_job(profiles=None, overrides=overrides))
                if adapter_id in BULK_AWARE:
                    argv = spec.build_args(merged)
                    decision = _profiles.resolve_default_profiles(
                        argv, environ, user_profiles=config.selected_profiles(None), cwd=repo_root)
                    plan.bulk_detected = decision.bulk_detected
                    plan.profile_reason = decision.reason
                    if decision.applied and decision.profiles is not None:
                        plan.profiles = decision.profiles
                        plan.env[PROFILES_ENV] = decision.env_value or ""
        except (ConfigError, ValueError) as exc:
            plan.errors.append(str(exc))
    elif overrides or profiles:
        plan.warnings.append({"level": "warning", "setting": "", "message": f"{spec.title} ignores settings overrides/profiles."})

    # ---- command ----------------------------------------------------------
    args_values = dict(merged)
    if spec.events_flag and events_path:
        plan.events_path = events_path
    plan.command = spec.build_command(args_values, python=python or sys.executable)
    if plan.events_path:
        plan.command += [spec.events_flag, plan.events_path]

    # ---- preflight against the settings that will actually be in effect -------
    if spec.settings_aware and not plan.errors:
        try:
            effective = config.effective_map(
                profiles=plan.profiles if plan.profiles is not None else None,
                overrides=overrides,
            )
            plan.warnings.extend(config.preflight(effective, adapter=adapter_id, values=merged))
        except ConfigError as exc:
            plan.errors.append(str(exc))
    return plan


__all__ = ["LaunchPlan", "plan_launch", "BULK_AWARE"]
