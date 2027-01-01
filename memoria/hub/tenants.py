"""Tenants: one isolated Memoria instance per tenant, managed by the Hub.

A tenant is a folder holding its own database, indexes, embedding cache and dataset shards.
Everything that runs "as" a tenant gets that folder as working directory and ``MEMORY_*`` path
variables pointing into it. The embedding model and all other settings stay the shared ones, so
distributed workers connect exactly as before.

This separates data. A tenant can also be given its own API key, which its GUI then requires.
It is not protection against other users of the same computer account, who can read the files.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Mapping, Optional

NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
FIRST_GUI_PORT = 8100

#: setting -> file or folder inside the tenant folder
DATA_PATHS = {
    "DB_PATH": "memory.db",
    "VECTOR_INDEX_PATH": "memory.index",
    "CACHE_PATH": "cache/embedding_cache.pkl",
    "DATASET_SHARD_ROOT": "dataset_shards",
    "FEEDBACK_PERSIST_PATH": "feedback_data.json",
    "RELEVANCE_PERSIST_PATH": "relevance_data.json",
    "QUERY_HISTORY_PERSIST_PATH": "query_history.json",
    "SIGNAL_REGISTRY_PATH": "ranking/signal_registry.json",
}


class TenantError(ValueError):
    pass


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.3)
        return probe.connect_ex(("127.0.0.1", int(port))) == 0


class TenantStore:
    def __init__(self, home, repo_root):
        self.root = Path(home).resolve() / "tenants"
        self.repo_root = Path(repo_root).resolve()

    # ---- records -----------------------------------------------------
    def path(self, name: str) -> Path:
        if not isinstance(name, str) or not NAME.match(name):
            raise TenantError("tenant name: 1-32 characters, a-z 0-9 _ - (starting with a letter or digit)")
        return self.root / name

    def get(self, name: str) -> dict:
        folder = self.path(name)
        try:
            record = json.loads((folder / "tenant.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise TenantError(f"unknown tenant {name!r}") from None
        return {**record, "name": name, "folder": str(folder), "url": f"http://127.0.0.1:{record['gui_port']}"}

    def list(self) -> List[dict]:
        if not self.root.is_dir():
            return []
        return [self.get(f.name) for f in sorted(self.root.iterdir()) if (f / "tenant.json").is_file()]

    def create(self, name: str, gui_port: Optional[int] = None, dist_port: Optional[int] = None,
               dist_token: str = "", require_key: bool = False) -> dict:
        folder = self.path(name)
        taken = {t["gui_port"] for t in self.list()}
        if gui_port is None:
            gui_port = next(p for p in range(FIRST_GUI_PORT, 65536) if p not in taken and not port_in_use(p))
        gui_port = int(gui_port)
        if not 1 <= gui_port <= 65535 or gui_port in taken:
            raise TenantError(f"GUI port {gui_port} is not usable or already belongs to a tenant")
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            folder.mkdir()
        except FileExistsError:
            raise TenantError(f"tenant {name!r} already exists") from None
        (folder / "cache").mkdir()
        (folder / "ranking").mkdir()
        shipped = self.repo_root / "ranking" / "signal_registry.json"
        if shipped.is_file():
            shutil.copy(shipped, folder / "ranking" / "signal_registry.json")
        record = {"gui_port": gui_port, "dist_port": int(dist_port) if dist_port else None,
                  "dist_token": str(dist_token or ""), "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                  "api_key": secrets.token_urlsafe(18) if require_key else ""}
        target = folder / "tenant.json"
        target.write_text(json.dumps(record, indent=1), encoding="utf-8")
        os.chmod(target, 0o600)
        return self.get(name)

    def delete(self, name: str, confirm: str) -> None:
        """Remove a tenant and all of its data. ``confirm`` must repeat the name."""
        tenant = self.get(name)
        if confirm != name:
            raise TenantError("to delete a tenant and all its data, confirm with the exact tenant name")
        if port_in_use(tenant["gui_port"]):
            raise TenantError(f"port {tenant['gui_port']} is in use: stop the tenant's GUI first")
        shutil.rmtree(self.path(name))

    # ---- running something as a tenant --------------------------------
    def env(self, name: str, base: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
        """Variables that point a process at this tenant. Secrets are in ``secret_env``."""
        tenant = self.get(name)
        folder = self.path(name)
        values = {f"MEMORY_{key}": str(folder / rel) for key, rel in DATA_PATHS.items()}
        values["MEMORIA_TENANT"] = name
        synonyms = self.repo_root / "retrieval" / "synonyms.json"
        if synonyms.is_file():
            values["MEMORY_SYNONYM_PATH"] = str(synonyms)
        if tenant.get("dist_port"):
            values["MEMORY_DIST_BIND_PORT"] = str(tenant["dist_port"])
        if (self.repo_root / "pyproject.toml").is_file():          # a checkout: stay importable from the tenant folder
            old = (os.environ if base is None else base).get("PYTHONPATH", "")
            values["PYTHONPATH"] = os.pathsep.join(p for p in (str(self.repo_root), old) if p)
        return values

    def secret_env(self, name: str) -> Dict[str, str]:
        tenant = self.get(name)
        pairs = (("MEMORY_DIST_TOKEN", tenant.get("dist_token")), ("MEMORIA_API_KEY", tenant.get("api_key")))
        return {variable: value for variable, value in pairs if value}

    def process_env(self, name: str, base: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
        full = dict(os.environ if base is None else base)
        full.update(self.env(name, full))
        full.update(self.secret_env(name))
        return full


class GuiProcesses:
    """The tenant GUIs started by one Hub server; they stop when it stops."""

    def __init__(self, store: TenantStore, environ: Optional[Mapping[str, str]] = None):
        self.store = store
        self.environ = environ
        self._running: Dict[str, subprocess.Popen] = {}

    def status(self, tenant: dict) -> str:
        child = self._running.get(tenant["name"])
        if child is not None and child.poll() is None:
            return "running" if port_in_use(tenant["gui_port"]) else "starting"
        if port_in_use(tenant["gui_port"]):
            return "port busy (not started by this Hub)"
        if child is not None:
            return f"stopped (exit {child.returncode}, see gui.log)"
        return "stopped"

    def start(self, name: str) -> dict:
        tenant = self.store.get(name)
        child = self._running.get(name)
        if child is not None and child.poll() is None:
            return tenant
        if port_in_use(tenant["gui_port"]):
            raise TenantError(f"port {tenant['gui_port']} is already in use")
        with open(Path(tenant["folder"]) / "gui.log", "ab") as log:
            self._running[name] = subprocess.Popen(
                gui_command(tenant), cwd=tenant["folder"], env=self.store.process_env(name, self.environ),
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        return tenant

    def stop(self, name: str) -> None:
        child = self._running.get(name)
        if child is None or child.poll() is not None:
            raise TenantError(f"no GUI for {name!r} was started by this Hub")
        child.terminate()
        try:
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=10)
        self._running.pop(name, None)

    def stop_all(self) -> None:
        for name in list(self._running):
            try:
                self.stop(name)
            except TenantError:
                pass


def gui_command(tenant: dict) -> List[str]:
    return [sys.executable, "-m", "uvicorn", "gui:app", "--host", "127.0.0.1", "--port", str(tenant["gui_port"])]
