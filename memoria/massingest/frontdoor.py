"""The everyday entry points: ``memory ingest``, ``memory ingest-status``, ``memory ingest-verify``.

They run ``python -m massingest`` in a child process, always against the user's regular
Memoria store (``--store main``) so the data is searchable by recall and the MCP server.
A child process (not an in-process call) is required: large-source settings profiles must be
chosen *before* the settings module is imported, and ``memory`` imports it at start-up.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Sequence

COMMANDS = {"ingest": "ingest", "ingest-status": "status", "ingest-verify": "verify",
            "shard-status": "shard-status", "shard-consolidate": "shard-consolidate", "shard-cleanup": "shard-cleanup",
            "shard-clamp": "shard-clamp"}


def build_argv(command: str, source: str, rest: Optional[Sequence[str]] = None, *, python: Optional[str] = None) -> List[str]:
    """Translate ``memory <command> SOURCE [options]`` into the ``massingest`` command line."""
    if command not in COMMANDS:
        raise ValueError(f"Unknown ingest command {command!r}")
    rest = [a for a in (rest or []) if a != "--"]
    argv = [python or sys.executable, "-u", "-m", "massingest", COMMANDS[command], "--source", str(source)]
    if not any(a == "--store" or a.startswith("--store=") for a in rest):
        argv += ["--store", "main"]
    return argv + rest


def child_env(base: Optional[dict] = None) -> dict:
    env = dict(os.environ if base is None else base)
    root = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def run(command: str, source: str, rest: Optional[Sequence[str]] = None) -> int:
    """Run the child and return its exit code; Ctrl-C lets the child stop at a batch boundary."""
    process = subprocess.Popen(build_argv(command, source, rest), env=child_env())
    while True:
        try:
            return process.wait()
        except KeyboardInterrupt:
            continue          # the child received the same SIGINT and is stopping cleanly; keep waiting


__all__ = ["COMMANDS", "build_argv", "child_env", "run"]
