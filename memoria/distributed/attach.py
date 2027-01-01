"""Turn on distributed embedding for a running Memoria system (settings-driven, off by default)."""
from __future__ import annotations

import atexit
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from .coordinator import LOOPBACK, Coordinator, CoordinatorServer
from .embedder import DistributedEmbedder
from .protocol import PROBE_TEXTS


@dataclass
class DistributedHandle:
    coordinator: Coordinator
    server: CoordinatorServer
    embedder: DistributedEmbedder
    system: Any
    original_embedder: Any
    token: Optional[str]

    @property
    def url(self) -> str:
        return self.server.url

    def worker_command(self, python: str = "python3") -> str:
        # This line is logged, so it names the variable instead of carrying the secret.
        token = 'MEMORY_DIST_TOKEN="<your DIST_TOKEN>" ' if self.token else ""
        return f"{token}{python} -m distributed worker --coordinator {self.url}"

    def status(self) -> Dict[str, Any]:
        return self.coordinator.status()

    def close(self) -> None:
        try:
            self.embedder.close()
            self.server.stop()
        finally:
            if getattr(self.system, "embedder", None) is self.embedder:
                self.system.embedder = self.original_embedder


def attach_distributed(
    system: Any,
    *,
    host: str = "127.0.0.1",
    port: int = 5200,
    token: Optional[str] = None,
    chunk_size: int = 128,
    lease_seconds: float = 120.0,
    max_attempts: int = 3,
    use_local: bool = True,
    min_workers: int = 0,
    probe_cosine: float = 0.999,
    wait_timeout: float = 300.0,
    stall_timeout: float = 600.0,
    log: Callable[[str], None] = print,
) -> DistributedHandle:
    """Start a coordinator and make ``system.embedder`` share its work with connected workers."""
    local = system.embedder
    if host not in LOOPBACK and not token:
        raise ValueError("DIST_BIND_HOST is not loopback: set DIST_TOKEN (a shared secret) first")
    probe = local.embed_many_array(list(PROBE_TEXTS)) if callable(getattr(local, "embed_many_array", None)) else None
    coordinator = Coordinator(dim=None if probe is None else int(probe.shape[1]), lease_seconds=lease_seconds,
                              max_attempts=max_attempts, probe_vectors=probe, probe_cosine=probe_cosine)
    try:
        server = CoordinatorServer(coordinator, host, port, token).start()
    except OSError as exc:
        raise OSError(exc.errno, f"cannot open the coordinator port {host}:{port} ({exc.strerror}). Is another ingest "
                                 "using it? Run one at a time, or set DIST_BIND_PORT (tenants: --dist-port).") from exc
    embedder = DistributedEmbedder(local, coordinator, chunk_size=chunk_size, use_local=use_local, stall_timeout=stall_timeout)
    system.embedder = embedder
    handle = DistributedHandle(coordinator, server, embedder, system, local, token)
    atexit.register(handle.close)
    log(f"[DIST] coordinator listening on {handle.url} (chunk={chunk_size}, lease={lease_seconds:.0f}s, "
        f"local embedding {'on' if use_local else 'off'})")
    log(f"[DIST] on each other computer run:  {handle.worker_command()}")
    if min_workers > 0:
        deadline = time.monotonic() + wait_timeout
        while coordinator.ready_workers(include_local=False) < min_workers:
            if time.monotonic() >= deadline:
                log(f"[DIST] only {coordinator.ready_workers(include_local=False)}/{min_workers} worker(s) joined in "
                    f"{wait_timeout:.0f}s; continuing" + (" with the local embedder" if use_local else ""))
                break
            time.sleep(0.25)
        else:
            log(f"[DIST] {coordinator.ready_workers(include_local=False)} worker(s) ready")
    return handle


def maybe_attach(system: Any, settings: Any, *, log: Callable[[str], None] = print) -> Optional[DistributedHandle]:
    """``attach_distributed`` driven by ``DIST_*`` settings; ``None`` (and no side effects) when disabled."""
    if not bool(getattr(settings, "DIST_ENABLED", False)):
        return None
    token = str(getattr(settings, "DIST_TOKEN", "") or "") or None
    host = str(getattr(settings, "DIST_BIND_HOST", "127.0.0.1"))
    if host not in LOOPBACK and token is None:
        raise ValueError(
            "DIST_ENABLED with a non-loopback DIST_BIND_HOST requires DIST_TOKEN (any long random string, "
            "for example from python -c 'import secrets; print(secrets.token_urlsafe(32))')")
    return attach_distributed(
        system, host=host, port=int(getattr(settings, "DIST_BIND_PORT", 5200)), token=token,
        chunk_size=int(getattr(settings, "DIST_CHUNK_SIZE", 128)),
        lease_seconds=float(getattr(settings, "DIST_LEASE_SECONDS", 120)),
        max_attempts=int(getattr(settings, "DIST_MAX_ATTEMPTS", 3)),
        use_local=bool(getattr(settings, "DIST_FALLBACK_LOCAL", True)),
        min_workers=int(getattr(settings, "DIST_MIN_WORKERS", 0)), log=log)
