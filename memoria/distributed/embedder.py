"""``DistributedEmbedder``: an embedder whose work is shared by every computer that joins.

Drop-in for ``Embedder`` wherever ``embed_many_array`` / ``embed_many`` is used (``MassIngestor``,
bulk ingestion).  One call -> chunks on the coordinator's queue -> workers (and optionally this
machine's own embedder) pull them -> vectors are reassembled **in input order**.
"""
from __future__ import annotations

import threading
import time
from typing import Any, List, Optional, Sequence

import numpy as np

from .coordinator import LOCAL, Coordinator, DistributedError, DistributedStalled


class DistributedEmbedder:
    def __init__(
        self,
        local,
        coordinator: Coordinator,
        *,
        chunk_size: int = 128,
        use_local: bool = True,
        stall_timeout: float = 600.0,
        local_threads: int = 1,
    ):
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        self.local = local
        self.coordinator = coordinator
        self.chunk_size = int(chunk_size)
        self.use_local = bool(use_local)
        self.stall_timeout = float(stall_timeout)
        self.local_chunks = 0
        self.fallback_chunks = 0
        self._stop = threading.Event()
        self._threads: List[threading.Thread] = []
        if self.use_local:
            coordinator.add_local_worker()
            for i in range(max(1, int(local_threads))):
                t = threading.Thread(target=self._local_loop, name=f"dist-local-{i}", daemon=True)
                t.start()
                self._threads.append(t)

    # ---- passthrough so it can replace the real embedder anywhere -------------------
    def __getattr__(self, name: str) -> Any:
        if name in ("local", "coordinator") or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.local, name)

    def wave_size(self, batch: int) -> int:
        """Round an ingestion batch up so one wave gives every live worker its own chunk(s).

        Workers never share a chunk: with four workers, chunks 1-4 go out, then 5-8. A batch
        smaller than ``workers x chunk_size`` would leave some of them with nothing to do.
        """
        workers = self.coordinator.ready_workers()
        if workers < 1:
            return batch
        unit = self.chunk_size * workers
        return -(-batch // unit) * unit

    # ---- local worker ---------------------------------------------------------------
    def _embed_local(self, texts: Sequence[str], batch_size: Optional[int]) -> np.ndarray:
        kwargs = {"batch_size": batch_size} if batch_size else {}
        fn = getattr(self.local, "embed_many_array", None)
        raw = fn(list(texts), **kwargs) if callable(fn) else self.local.embed_many(list(texts), **kwargs)
        return np.asarray(raw, dtype=np.float32)

    def _local_loop(self) -> None:
        while not self._stop.is_set():
            try:
                tasks = self.coordinator.lease(LOCAL, 1, wait=0.5)
            except Exception:
                time.sleep(0.2)
                continue
            for t in tasks:
                started = time.perf_counter()
                try:
                    vectors = self._embed_local(t["texts"], t.get("batch_size"))
                    if self.coordinator.complete(LOCAL, t["task_id"], vectors, time.perf_counter() - started):
                        self.local_chunks += 1
                except Exception as exc:
                    self.coordinator.fail(LOCAL, t["task_id"], f"local embedder: {type(exc).__name__}: {exc}")

    # ---- the embedder API --------------------------------------------------------------
    def embed_many_array(self, texts: Sequence[str], batch_size: Optional[int] = None, **_: Any) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        chunks = [texts[i:i + self.chunk_size] for i in range(0, len(texts), self.chunk_size)]
        ids = [self.coordinator.submit(c, batch_size) for c in chunks]
        try:
            self.coordinator.wait(ids, timeout=self.stall_timeout)
            done = self.coordinator.collect(ids)
        except BaseException:
            self.coordinator.cancel(ids)
            raise
        parts: List[np.ndarray] = []
        for chunk, task in zip(chunks, done):
            if task.status == "done" and task.vectors is not None:
                parts.append(task.vectors)
                continue
            # The chunk failed everywhere it was tried: the local embedder is the last resort.
            if not self.use_local:
                raise DistributedError(f"chunk of {len(chunk)} texts failed after {task.attempts} attempt(s): {task.error}")
            self.fallback_chunks += 1
            parts.append(self._embed_local(chunk, batch_size))
        out = np.concatenate(parts, axis=0)
        if out.shape[0] != len(texts):
            raise DistributedError(f"reassembled {out.shape[0]} vectors for {len(texts)} texts")
        return np.ascontiguousarray(out, dtype=np.float32)

    def embed_many(self, texts: Sequence[str], batch_size: Optional[int] = None, **kw: Any) -> List[List[float]]:
        return self.embed_many_array(texts, batch_size, **kw).tolist()

    def embed(self, text: str) -> List[float]:
        return self.embed_many_array([text])[0].tolist()

    def close(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=2.0)
