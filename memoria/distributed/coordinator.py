"""The coordinator: a leased work queue for embedding chunks, plus its HTTP front end.

:class:`Coordinator` is a pure, thread-safe state machine (no sockets, injectable clock) so every
failure mode is unit-testable.  :class:`CoordinatorServer` exposes it over HTTP:

    POST /v1/register   worker introduces itself            -> probe texts to embed
    POST /v1/ready      worker returns its probe vectors     -> admitted or rejected (model mismatch)
    POST /v1/lease      worker asks for chunks (long poll)   -> tasks with a lease deadline
    POST /v1/result     worker returns vectors for a task    -> checksummed + shape checked
    POST /v1/fail       worker gives a task back             -> requeued (bounded attempts)
    POST /v1/heartbeat  worker is alive; extends its leases
    GET  /v1/status     workers, queue depth, throughput
    GET  /v1/ping       unauthenticated liveness
"""
from __future__ import annotations

import hmac
import json
import socket
import secrets
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Sequence
from urllib.parse import urlsplit

import numpy as np

from .protocol import (MAX_BODY_BYTES, MAX_LEASE_WAIT_S, PROBE_TEXTS, PROTOCOL_VERSION, ProtocolError, cosine_rows,
                       decode_vectors, encode_vectors, finite_positive, validate_texts)

LOCAL = "local"
LOOPBACK = ("127.0.0.1", "localhost", "::1")


def _host_name(host: str) -> str:
    try:
        return (urlsplit(f"//{host}").hostname or "").lower()
    except ValueError:
        return ""


class DistributedError(RuntimeError):
    """A chunk could not be embedded by anyone."""


class DistributedStalled(DistributedError):
    """No progress within the stall timeout (no workers and no local fallback)."""


@dataclass
class _Task:
    id: int
    texts: List[str]
    batch_size: Optional[int]
    status: str = "queued"                  # queued | leased | done | failed
    attempts: int = 0
    worker: Optional[str] = None
    lease_expires: float = 0.0
    leased_at: float = 0.0
    vectors: Optional[np.ndarray] = None
    error: str = ""
    seconds: float = 0.0


@dataclass
class _Worker:
    id: str
    name: str
    first_seen: float
    last_seen: float
    ready: bool = False
    rejected: str = ""
    chunks: int = 0
    docs: int = 0
    seconds: float = 0.0
    failures: int = 0
    info: Dict[str, Any] = field(default_factory=dict)


class Coordinator:
    def __init__(
        self,
        *,
        dim: Optional[int] = None,
        lease_seconds: float = 120.0,
        max_attempts: int = 3,
        max_hold_seconds: Optional[float] = None,
        probe_vectors: Optional[np.ndarray] = None,
        probe_cosine: float = 0.999,
        clock: Callable[[], float] = time.monotonic,
    ):
        if lease_seconds <= 0 or max_attempts < 1:
            raise ValueError("lease_seconds must be > 0 and max_attempts >= 1")
        self.dim = dim
        self.lease_seconds = float(lease_seconds)
        # Heartbeats keep a slow chunk alive, but a *hung* worker also keeps heartbeating:
        # no lease may be extended past this many seconds after it was granted.
        self.max_hold_seconds = float(max_hold_seconds) if max_hold_seconds else max(self.lease_seconds * 5.0, 60.0)
        self.max_attempts = int(max_attempts)
        self.probe_texts = list(PROBE_TEXTS)
        self.probe_vectors = None if probe_vectors is None else np.asarray(probe_vectors, dtype=np.float32)
        self.probe_cosine = float(probe_cosine)
        self.clock = clock
        self._cond = threading.Condition()
        self._tasks: Dict[int, _Task] = {}
        self._queue: List[int] = []
        self._workers: Dict[str, _Worker] = {}
        self._next_id = 1
        self.counters = {"submitted": 0, "completed": 0, "requeued": 0, "failed": 0, "rejected_results": 0,
                         "lease_expired": 0, "rejected_workers": 0}
        self.closed = False

    # ---- workers -------------------------------------------------------
    def register(self, worker_id: str, name: str = "", info: Optional[dict] = None) -> Dict[str, Any]:
        if not worker_id or not isinstance(worker_id, str) or len(worker_id) > 128:
            raise ProtocolError("worker_id must be a non-empty string (<= 128 chars)")
        now = self.clock()
        with self._cond:
            w = self._workers.get(worker_id)
            if w is None:
                w = self._workers[worker_id] = _Worker(worker_id, str(name or worker_id)[:128], now, now)
            w.last_seen = now
            w.info = dict(info or {})
            # A (re)registering worker must (re)prove it runs the same model: a restart may have changed it.
            needs_probe = self.probe_vectors is not None
            w.ready = not needs_probe
            w.rejected = ""
        return {"version": PROTOCOL_VERSION, "probe_texts": self.probe_texts if needs_probe else [],
                "needs_probe": needs_probe, "lease_seconds": self.lease_seconds, "dim": self.dim}

    def verify_probe(self, worker_id: str, vectors: np.ndarray) -> Dict[str, Any]:
        with self._cond:
            w = self._worker(worker_id)
            if self.probe_vectors is None:
                w.ready = True
                return {"ok": True, "min_cosine": None}
            expected = self.probe_vectors
            if vectors.shape != expected.shape:
                w.rejected = f"probe shape {vectors.shape} != expected {expected.shape} (different model or dimension)"
            else:
                cos = min(cosine_rows(vectors, expected))
                if cos < self.probe_cosine:
                    w.rejected = (f"model mismatch: probe cosine {cos:.5f} < {self.probe_cosine} "
                                  "(different model, backend or quantisation)")
            if w.rejected:
                w.ready = False
                self.counters["rejected_workers"] += 1
                return {"ok": False, "error": w.rejected}
            w.rejected = ""
            w.ready = True
            return {"ok": True, "min_cosine": float(min(cosine_rows(vectors, expected)))}

    def _worker(self, worker_id: str) -> _Worker:
        w = self._workers.get(worker_id)
        if w is None:
            raise ProtocolError("unknown worker: register first")
        return w

    def add_local_worker(self) -> None:
        now = self.clock()
        with self._cond:
            self._workers.setdefault(LOCAL, _Worker(LOCAL, "local (this machine)", now, now, ready=True))

    #: An idle worker long-polls every few seconds; one silent this long and holding nothing is gone.
    IDLE_GONE_SECONDS = 30.0

    def ready_workers(self, *, include_local: bool = True) -> int:
        """Workers that passed the model check and are still there."""
        with self._cond:
            now = self.clock()
            busy = {t.worker for t in self._tasks.values() if t.status == "leased"}
            return sum(1 for w in self._workers.values()
                       if w.ready and (include_local or w.id != LOCAL)
                       and (w.id == LOCAL or w.id in busy or now - w.last_seen <= self.IDLE_GONE_SECONDS))

    # ---- submitting / waiting -----------------------------------------------
    def submit(self, texts: Sequence[str], batch_size: Optional[int] = None) -> int:
        texts = validate_texts(texts)
        with self._cond:
            if self.closed:
                raise DistributedError("coordinator is closed")
            task = _Task(self._next_id, texts, batch_size)
            self._next_id += 1
            self._tasks[task.id] = task
            self._queue.append(task.id)
            self.counters["submitted"] += 1
            self._cond.notify_all()
            return task.id

    def wait(self, task_ids: Sequence[int], timeout: Optional[float] = None) -> None:
        """Block until every task is done or failed.

        ``timeout`` is a *stall* timeout: the clock restarts whenever any chunk finishes or fails,
        so a long batch on slow workers is fine, while a queue nobody is serving raises
        :class:`DistributedStalled`.
        """
        with self._cond:
            last = self.counters["completed"] + self.counters["failed"]
            deadline = None if timeout is None else self.clock() + timeout
            while True:
                self._reap_locked()
                if all(self._tasks[t].status in ("done", "failed") for t in task_ids):
                    return
                progressed = self.counters["completed"] + self.counters["failed"]
                if progressed != last:
                    last = progressed
                    if timeout is not None:
                        deadline = self.clock() + timeout
                if deadline is not None and self.clock() >= deadline:
                    raise DistributedStalled(
                        f"no chunk finished within {timeout:.0f}s while waiting for {len(task_ids)} chunk(s) "
                        f"({self.ready_workers(include_local=False)} remote worker(s) ready)")
                self._cond.wait(timeout=0.25)

    def task(self, task_id: int) -> _Task:
        with self._cond:
            return self._tasks[task_id]

    def collect(self, task_ids: Sequence[int]) -> List[_Task]:
        """Return and forget finished tasks."""
        with self._cond:
            out = [self._tasks.pop(t) for t in task_ids]
            self._queue = [t for t in self._queue if t in self._tasks]
            return out

    def cancel(self, task_ids: Sequence[int]) -> None:
        with self._cond:
            for t in task_ids:
                self._tasks.pop(t, None)
            self._queue = [t for t in self._queue if t in self._tasks]

    # ---- leasing ----------------------------------------------------------------
    def lease(self, worker_id: str, max_chunks: int = 1, wait: float = 0.0) -> List[Dict[str, Any]]:
        max_chunks = max(1, min(int(max_chunks), 16))
        wait = max(0.0, min(float(wait), MAX_LEASE_WAIT_S))
        deadline = self.clock() + wait
        with self._cond:
            while True:
                w = self._worker(worker_id)
                w.last_seen = self.clock()
                if not w.ready:
                    raise ProtocolError(w.rejected or "worker has not passed the probe")
                self._reap_locked()
                if self._queue:
                    out = []
                    for _ in range(min(max_chunks, len(self._queue))):
                        task = self._tasks[self._queue.pop(0)]
                        task.status, task.worker = "leased", worker_id
                        task.attempts += 1
                        task.leased_at = self.clock()
                        task.lease_expires = task.leased_at + self.lease_seconds
                        out.append(task)
                    return [{"task_id": t.id, "texts": t.texts, "batch_size": t.batch_size, "attempt": t.attempts,
                             "lease_seconds": self.lease_seconds} for t in out]
                if self.closed or self.clock() >= deadline:
                    return []
                self._cond.wait(timeout=min(0.25, max(0.01, deadline - self.clock())))

    def heartbeat(self, worker_id: str) -> int:
        """Extend every lease the worker holds. Returns how many."""
        n = 0
        with self._cond:
            w = self._worker(worker_id)
            w.last_seen = self.clock()
            for t in self._tasks.values():
                if t.status == "leased" and t.worker == worker_id:
                    extended = min(self.clock() + self.lease_seconds, t.leased_at + self.max_hold_seconds)
                    t.lease_expires = max(t.lease_expires, extended)
                    n += 1
        return n

    def complete(self, worker_id: str, task_id: int, vectors: np.ndarray, seconds: float = 0.0) -> bool:
        """Accept a result. Late or duplicate results (task re-leased/finished) are ignored, not errors."""
        with self._cond:
            w = self._worker(worker_id)
            task = self._tasks.get(task_id)
            if task is None or task.status != "leased" or task.worker != worker_id:
                return False
            if vectors.shape[0] != len(task.texts) or (self.dim is not None and vectors.shape[1] != self.dim):
                self.counters["rejected_results"] += 1
                self._requeue_locked(task, f"worker {worker_id} returned shape {vectors.shape}")
                w.failures += 1
                raise ProtocolError(f"result shape {vectors.shape} does not match {len(task.texts)} texts (dim={self.dim})")
            task.status, task.vectors, task.seconds = "done", vectors, float(seconds)
            w.chunks += 1
            w.docs += len(task.texts)
            w.seconds += float(seconds)
            w.last_seen = self.clock()
            self.counters["completed"] += 1
            if self.dim is None:
                self.dim = int(vectors.shape[1])
            self._cond.notify_all()
            return True

    def fail(self, worker_id: str, task_id: int, error: str = "") -> None:
        with self._cond:
            w = self._worker(worker_id)
            task = self._tasks.get(task_id)
            if task is None or task.status != "leased" or task.worker != worker_id:
                return
            w.failures += 1
            self._requeue_locked(task, f"worker {worker_id}: {error[:300]}")

    def reject_result(self, worker_id: str, task_id: int, reason: str) -> None:
        """A result that failed protocol validation: count it and give the chunk back."""
        with self._cond:
            self.counters["rejected_results"] += 1
            self.fail(worker_id, task_id, reason)

    # ---- retries -------------------------------------------------------------------
    def _requeue_locked(self, task: _Task, reason: str) -> None:
        task.error = reason
        if task.attempts >= self.max_attempts:
            task.status = "failed"
            self.counters["failed"] += 1
        else:
            task.status, task.worker = "queued", None
            self._queue.insert(0, task.id)
            self.counters["requeued"] += 1
        self._cond.notify_all()

    def _reap_locked(self) -> None:
        now = self.clock()
        for task in list(self._tasks.values()):
            if task.status == "leased" and task.lease_expires <= now:
                self.counters["lease_expired"] += 1
                w = self._workers.get(task.worker or "")
                if w is not None:
                    w.failures += 1
                self._requeue_locked(task, f"lease expired on {task.worker}")

    def reap(self) -> None:
        with self._cond:
            self._reap_locked()

    # ---- status ----------------------------------------------------------------------
    def status(self) -> Dict[str, Any]:
        with self._cond:
            self._reap_locked()
            now = self.clock()
            workers = []
            for w in self._workers.values():
                workers.append({
                    "id": w.id, "name": w.name, "ready": w.ready, "rejected": w.rejected, "chunks": w.chunks,
                    "docs": w.docs, "failures": w.failures, "seconds": round(w.seconds, 3),
                    "docs_per_s": round(w.docs / w.seconds, 2) if w.seconds > 0 else 0.0,
                    "idle_s": round(now - w.last_seen, 1), "info": w.info,
                })
            by_status: Dict[str, int] = {}
            for t in self._tasks.values():
                by_status[t.status] = by_status.get(t.status, 0) + 1
            return {"version": PROTOCOL_VERSION, "dim": self.dim, "queued": len(self._queue), "tasks": by_status,
                    "workers": sorted(workers, key=lambda w: w["id"]), "counters": dict(self.counters),
                    "lease_seconds": self.lease_seconds, "max_hold_seconds": self.max_hold_seconds,
                    "max_attempts": self.max_attempts, "closed": self.closed}

    def close(self) -> None:
        with self._cond:
            self.closed = True
            self._cond.notify_all()


# ----------------------------------------------------------------------
# HTTP front end
# ----------------------------------------------------------------------

class _IPv6Server(ThreadingHTTPServer):
    address_family = socket.AF_INET6


class CoordinatorServer:
    """Serve a :class:`Coordinator` over HTTP (stdlib). ``port=0`` picks a free port."""

    def __init__(self, coordinator: Coordinator, host: str = "127.0.0.1", port: int = 5200, token: Optional[str] = None):
        if host not in LOOPBACK and not (token or "").strip():
            raise ValueError("a non-loopback bind requires a token (DIST_TOKEN)")
        self.coordinator = coordinator
        self.token = token or None
        host = host[1:-1] if host.startswith("[") and host.endswith("]") else host
        server = _IPv6Server if ":" in host else ThreadingHTTPServer
        self.httpd = server((host, port), self._handler())
        self.httpd.daemon_threads = True
        self.host, self.port = self.httpd.server_address[0], self.httpd.server_address[1]
        self._thread: Optional[threading.Thread] = None

    @property
    def url(self) -> str:
        shown = "127.0.0.1" if self.host in ("0.0.0.0", "") else "[::1]" if self.host == "::" else self.host
        shown = f"[{shown}]" if ":" in shown and not shown.startswith("[") else shown
        return f"http://{shown}:{self.port}"

    def start(self) -> "CoordinatorServer":
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="dist-coordinator", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self.coordinator.close()
        self.httpd.shutdown()
        self.httpd.server_close()

    # ---- request handling ------------------------------------------------------------
    def dispatch(self, method: str, path: str, headers: Dict[str, str], body: bytes) -> tuple:
        """Pure request handler -> ``(status, payload dict)``; used by the socket handler and tests."""
        coord = self.coordinator
        # Workers are not browsers. Refusing web origins, and foreign host names when there is no
        # token, keeps a page the user visits from registering itself and reading the corpus.
        if "origin" in headers:
            return 403, {"error": "browser requests are not accepted"}
        if self.token is None and headers.get("host") and _host_name(headers["host"]) not in LOOPBACK:
            return 403, {"error": "host not allowed without a token"}
        try:
            # ping is open only on a loopback coordinator; a reachable one authenticates everything
            open_ping = self.token is None or self.host in LOOPBACK
            if path == "/v1/ping" and method == "GET" and open_ping:
                return 200, {"ok": True, "version": PROTOCOL_VERSION}
            if self.token is not None:
                supplied = headers.get("authorization", "")
                supplied = supplied[7:] if supplied.lower().startswith("bearer ") else ""
                if not hmac.compare_digest(supplied.encode(), self.token.encode()):
                    return 401, {"error": "missing or invalid token"}
            if method == "GET" and path == "/v1/ping":
                return 200, {"ok": True, "version": PROTOCOL_VERSION}
            if method == "GET" and path == "/v1/status":
                return 200, coord.status()
            if method != "POST":
                return 405, {"error": "method not allowed"}
            if len(body) > MAX_BODY_BYTES:
                return 413, {"error": "request body too large"}
            try:
                msg = json.loads(body.decode("utf-8")) if body else {}
            except ValueError as exc:
                return 400, {"error": f"invalid JSON: {exc}"}
            if not isinstance(msg, dict):
                return 400, {"error": "JSON body must be an object"}
            if msg.get("version", PROTOCOL_VERSION) != PROTOCOL_VERSION:
                return 400, {"error": f"protocol version {msg.get('version')} not supported (server speaks {PROTOCOL_VERSION})"}
            worker_id = str(msg.get("worker_id", ""))
            if path == "/v1/register":
                return 200, coord.register(worker_id, str(msg.get("name", "")), msg.get("info") if isinstance(msg.get("info"), dict) else None)
            if path == "/v1/ready":
                vectors = decode_vectors(msg.get("vectors") or {})
                return 200, coord.verify_probe(worker_id, vectors)
            if path == "/v1/lease":
                tasks = coord.lease(worker_id, int(msg.get("max_chunks", 1)), float(msg.get("wait", 0)))
                return 200, {"tasks": tasks, "closed": coord.closed}
            if path == "/v1/heartbeat":
                return 200, {"extended": coord.heartbeat(worker_id)}
            if path == "/v1/result":
                task_id = int(msg["task_id"])
                try:
                    vectors = decode_vectors(msg.get("vectors") or {})
                except ProtocolError as exc:
                    coord.reject_result(worker_id, task_id, str(exc))
                    return 422, {"error": str(exc), "requeued": True}
                seconds = finite_positive(msg.get("seconds", 0.0), "seconds")
                try:
                    accepted = coord.complete(worker_id, task_id, vectors, seconds)
                except ProtocolError as exc:
                    return 422, {"error": str(exc), "requeued": True}
                return 200, {"accepted": accepted}
            if path == "/v1/fail":
                coord.fail(worker_id, int(msg["task_id"]), str(msg.get("error", "")))
                return 200, {"ok": True}
            return 404, {"error": "unknown endpoint"}
        except ProtocolError as exc:
            return 400, {"error": str(exc)}
        except (KeyError, TypeError, ValueError) as exc:
            return 400, {"error": f"bad request: {exc}"}

    def _handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "MemoriaDist/1"

            def _serve(self):
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    length = -1
                if length < 0:          # read(-1) would wait for the peer to hang up
                    self.send_error(400, "invalid Content-Length")
                    return
                body = self.rfile.read(min(length, MAX_BODY_BYTES + 1)) if length else b""
                status, payload = server.dispatch(self.command, self.path, {k.lower(): v for k, v in self.headers.items()}, body)
                data = json.dumps(payload, default=str).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = _serve

            def log_message(self, fmt, *args):
                pass

        return Handler


def generate_token() -> str:
    return secrets.token_urlsafe(24)
