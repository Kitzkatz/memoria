"""Shard consolidation settings, status and actions for the hub.

Actions run the same ``python -m massingest shard-*`` commands as the terminal, so the two
cannot disagree. Saving is the one place the hub writes ``config.toml``, and only ``SHARD_`` keys.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import uuid
from pathlib import Path

from .configview import coerce, default_user_config_path

SETTINGS = (
    "SHARD_AUTO_CONSOLIDATION", "SHARD_MANUAL_CONSOLIDATION", "SHARD_AUTO_CLEANUP", "SHARD_DELETION_ENABLED",
    "SHARD_CLEANUP_CONFIRMATION", "SHARD_MEMORY_CLAMP_MIB", "SHARD_MEMORY_CLAMP_MIN_MIB",
    "SHARD_MEMORY_CLAMP_MAX_MIB", "SHARD_MEMORY_HEADROOM_MIB", "SHARD_RUNTIME_CLAMP_ADJUSTMENT", "SHARD_MMAP",
    "SHARD_CONSOLIDATION_THREADS", "SHARD_CODEBOOK_SAMPLE_SIZE",
)


def settings_view(config) -> list:
    effective = config.effective_map()
    toml = _read(_path(config))
    profiles_and_env = {name: effective.get(name) for name in SETTINGS}
    out = []
    for name in SETTINGS:
        field = config.by_name[name]
        value = profiles_and_env[name]
        saved = toml.get(name, field.default)
        out.append({"name": name, "value": value, "default": field.default, "saved": saved,
                    "kind": "bool" if isinstance(field.default, bool) else "int",
                    "overridden": value != saved})
    return out


def _path(config) -> Path:
    return Path(config.user_config_path) if config.user_config_path else default_user_config_path()


def _read(path: Path) -> dict:
    if not path.is_file():
        return {}
    with path.open("rb") as handle:
        return tomllib.load(handle)


def save_settings(config, values: dict) -> Path:
    """Persist ``SHARD_`` settings, leaving every other line of ``config.toml`` as it was."""
    unknown = sorted(set(values) - set(SETTINGS))
    if unknown:
        raise ValueError(f"Not a shard setting: {', '.join(unknown)}")
    wanted = {}
    for name, raw in values.items():
        value = coerce(config.by_name[name], raw)
        if not isinstance(value, bool) and (not isinstance(value, int) or value < 0):
            raise ValueError(f"{name} must be a non-negative whole number.")
        wanted[name] = ("true" if value else "false") if isinstance(value, bool) else str(value)

    path = _path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():                       # same first-run behaviour as cache.config
        template = Path(config.repo_root) / "cache" / "config_template.toml"
        if template.is_file():
            shutil.copyfile(template, path)
        else:
            path.touch()
    _read(path)                                 # refuse to edit a file that does not parse
    lines = path.read_text(encoding="utf-8").splitlines()
    end = next((i for i, line in enumerate(lines) if line.lstrip().startswith("[")), len(lines))
    for name, literal in wanted.items():
        pattern = re.compile(rf"^\s*{name}\s*=")
        for i in range(end):
            if pattern.match(lines[i]):
                lines[i] = f"{name} = {literal}"
                break
        else:
            lines.insert(end, f"{name} = {literal}")
            end += 1
    text = "\n".join(lines) + "\n"
    tomllib.loads(text)
    shutil.copyfile(path, path.with_name(path.name + ".bak"))
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)
    return path


def _command(command: str, body: dict) -> list:
    source = str(body.get("source") or "").strip()
    if not source:
        raise ValueError("Enter the source path of an ingested dataset.")
    argv = [sys.executable, "-m", "massingest", command, f"--source={source}"]
    for key, flag in (("dataset", "--dataset"), ("cache_dir", "--cache-dir"), ("store", "--store")):
        if str(body.get(key) or "").strip():
            argv.append(f"{flag}={str(body[key]).strip()}")
    return argv


def _run(config, argv, timeout=900) -> dict:
    done = subprocess.run(argv, cwd=config.repo_root, env=dict(config.environ), capture_output=True,
                          text=True, errors="replace", timeout=timeout)
    return {"ok": done.returncode == 0, "output": (done.stdout + done.stderr)[-20000:]}


def status(config, body: dict) -> dict:
    result = _run(config, _command("shard-status", body) + ["--json"])
    text = result["output"]
    if not result["ok"] or "{" not in text:
        return result
    value, _ = json.JSONDecoder().raw_decode(text[text.index("{"):])
    return {"ok": True, "status": value}


def cleanup(config, body: dict) -> dict:
    argv = _command("shard-cleanup", body)
    if body.get("include_sources"):
        argv.append("--include-sources")
    if body.get("confirm"):
        argv.append(f"--confirm={body['confirm']}")
    result = _run(config, argv)
    match = re.search(r"add: --confirm ([0-9a-f]+)", result["output"])
    result["token"] = match.group(1) if match else None
    return result


def clamp(config, body: dict) -> dict:
    argv = _command("shard-clamp", body)
    if body.get("clear"):
        argv.append("--clear")
    elif body.get("set") not in (None, ""):
        argv.append(f"--set={int(body['set'])}")
    return _run(config, argv)


def consolidate(config, body: dict, home) -> dict:
    """Start consolidation in the background; progress shows in status and in the log file."""
    logs = Path(home) / "shard_logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"consolidate-{uuid.uuid4().hex[:8]}.log"
    with log.open("wb") as handle:
        subprocess.Popen(_command("shard-consolidate", body), cwd=config.repo_root, env=dict(config.environ),
                         stdout=handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=os.name == "posix")
    return {"ok": True, "log": log.name}


def log_tail(home, name: str) -> dict:
    if not re.fullmatch(r"consolidate-[0-9a-f]{8}\.log", name or ""):
        raise ValueError("Unknown log.")
    path = Path(home) / "shard_logs" / name
    return {"output": path.read_text(encoding="utf-8", errors="replace")[-8000:] if path.is_file() else ""}
