"""``RemoteWorker``: the loop that runs on every other computer."""
from __future__ import annotations

import json
import os
import platform
import socket
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .protocol import PROBE_TEXTS, PROTOCOL_VERSION, decode_vectors, encode_vectors


class WorkerRejected(RuntimeError):
    """The coordinator refused this worker (model mismatch, bad token)."""


class RemoteWorker:
    def __init__(
        self,
        url: str,
        embedder,
        *,
        token: Optional[str] = None,
        name: Optional[str] = None,
        worker_id: Optional[str] = None,
        default_batch_size: Optional[int] = None,
        poll_wait: float = 10.0,
        max_chunks: int = 1,
        backoff_max: float = 30.0,
        timeout: float = 60.0,
        log: Callable[[str], None] = lambda _m: None,
    ):
        self.url = url.rstrip("/")
        self.embedder = embedder
        self.token = token
        self.name = name or socket.gethostname()
        self.worker_id = worker_id or f"{self.name}-{uuid.uuid4().hex[:8]}"
        self.default_batch_size = default_batch_size
        self.poll_wait = float(poll_wait)
        self.max_chunks = int(max_chunks)
        self.backoff_max = float(backoff_max)
        self.timeout = float(timeout)
        self.log = log
        self.stop_event = threading.Event()
        self.stats = {"chunks": 0, "docs": 0, "seconds": 0.0, "errors": 0, "rejected": 0}
        self._lease_seconds = 120.0
        self._busy = threading.Event()

    # ---- transport ------------------------------------------------------------------
    def _post(self, path: str, payload: Dict[str, Any], timeout: Optional[float] = None) -> Dict[str, Any]:
        body = json.dumps({"version": PROTOCOL_VERSION, "worker_id": self.worker_id, **payload}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(self.url + path, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = json.loads(exc.read().decode("utf-8")).get("error", "")
            except Exception:
                pass
            if exc.code == 401:
                raise WorkerRejected(f"coordinator refused the token ({detail})") from exc
            raise RuntimeError(f"{path}: HTTP {exc.code} {detail}") from exc

    # ---- embedding ----------------------------------------------------------------------
    def _embed(self, texts: List[str], batch_size: Optional[int]) -> np.ndarray:
        bs = batch_size or self.default_batch_size
        kwargs = {"batch_size": bs} if bs else {}
        fn = getattr(self.embedder, "embed_many_array", None)
        raw = fn(texts, **kwargs) if callable(fn) else self.embedder.embed_many(texts, **kwargs)
        return np.asarray(raw, dtype=np.float32)

    # ---- lifecycle ------------------------------------------------------------------------
    def register(self) -> None:
        info = {"host": socket.gethostname(), "platform": platform.platform(), "cpus": os.cpu_count(),
                "python": platform.python_version()}
        reply = self._post("/v1/register", {"name": self.name, "info": info})
        self._lease_seconds = float(reply.get("lease_seconds", 120.0))
        if reply.get("needs_probe"):
            vectors = self._embed(list(reply["probe_texts"]) or list(PROBE_TEXTS), None)
            verdict = self._post("/v1/ready", {"vectors": encode_vectors(vectors)})
            if not verdict.get("ok"):
                raise WorkerRejected(verdict.get("error", "rejected by coordinator"))
            self.log(f"[worker {self.worker_id}] model verified (min probe cosine {verdict.get('min_cosine')})")
        self.log(f"[worker {self.worker_id}] registered with {self.url}")

    def _heartbeats(self) -> None:
        interval = max(0.2, self._lease_seconds / 3.0)
        while not self.stop_event.wait(interval):
            if self._busy.is_set():
                try:
                    self._post("/v1/heartbeat", {}, timeout=10.0)
                except Exception:
                    pass

    def _process(self, task: Dict[str, Any]) -> None:
        started = time.perf_counter()
        try:
            vectors = self._embed(list(task["texts"]), task.get("batch_size"))
        except Exception as exc:
            self.stats["errors"] += 1
            self._post("/v1/fail", {"task_id": task["task_id"], "error": f"{type(exc).__name__}: {exc}"})
            return
        seconds = time.perf_counter() - started
        reply = self._post("/v1/result", {"task_id": task["task_id"], "vectors": encode_vectors(vectors), "seconds": seconds})
        if reply.get("accepted"):
            self.stats["chunks"] += 1
            self.stats["docs"] += len(task["texts"])
            self.stats["seconds"] += seconds

    def run(self, *, max_idle: Optional[float] = None, max_chunks_total: Optional[int] = None) -> Dict[str, Any]:
        """Serve until stopped. Returns the stats. Raises :class:`WorkerRejected` for a refused worker."""
        backoff = 0.5
        while not self.stop_event.is_set():
            try:
                self.register()
                break
            except WorkerRejected:
                raise
            except Exception as exc:
                self.stats["errors"] += 1
                self.log(f"[worker {self.worker_id}] cannot reach coordinator ({exc}); retrying in {backoff:.1f}s")
                if self.stop_event.wait(backoff):
                    return self.stats
                backoff = min(self.backoff_max, backoff * 2)
        threading.Thread(target=self._heartbeats, name="worker-heartbeat", daemon=True).start()
        idle_since = time.monotonic()
        backoff = 0.5
        while not self.stop_event.is_set():
            try:
                reply = self._post("/v1/lease", {"max_chunks": self.max_chunks, "wait": self.poll_wait},
                                   timeout=self.poll_wait + 15.0)
                backoff = 0.5
            except WorkerRejected:
                raise
            except Exception as exc:
                self.stats["errors"] += 1
                if "unknown worker" in str(exc) or "has not passed" in str(exc):
                    try:
                        self.register()                      # coordinator restarted: join again
                        continue
                    except WorkerRejected:
                        raise
                    except Exception:
                        pass
                if self.stop_event.wait(backoff):
                    break
                backoff = min(self.backoff_max, backoff * 2)
                continue
            tasks = reply.get("tasks", [])
            if reply.get("closed") and not tasks:
                self.log(f"[worker {self.worker_id}] coordinator closed; exiting")
                break
            if not tasks:
                if max_idle is not None and time.monotonic() - idle_since >= max_idle:
                    break
                continue
            idle_since = time.monotonic()
            self._busy.set()
            try:
                for task in tasks:
                    if self.stop_event.is_set():
                        self._post("/v1/fail", {"task_id": task["task_id"], "error": "worker stopping"})
                        continue
                    try:
                        self._process(task)
                    except WorkerRejected:
                        raise
                    except Exception as exc:
                        self.stats["errors"] += 1
                        self.log(f"[worker {self.worker_id}] task {task['task_id']} failed: {exc}")
            finally:
                self._busy.clear()
            if max_chunks_total is not None and self.stats["chunks"] >= max_chunks_total:
                break
        return self.stats

    def stop(self) -> None:
        self.stop_event.set()
