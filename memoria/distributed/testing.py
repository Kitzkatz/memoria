"""Deterministic stand-in embedder for dry runs, self-tests and unit tests."""
from __future__ import annotations

import hashlib
from typing import List, Optional, Sequence

import numpy as np


class HashEmbedder:
    """Maps text -> a fixed pseudo-random unit vector (independent of batching, order and machine)."""

    def __init__(self, dim: int = 32, salt: str = ""):
        self.dim = int(dim)
        self.salt = salt
        self.calls: List[int] = []

    def _vec(self, text: str) -> np.ndarray:
        out = np.empty(self.dim, dtype=np.float32)
        for i in range(0, self.dim, 8):
            h = hashlib.sha256(f"{self.salt}|{i}|{text}".encode("utf-8")).digest()
            out[i:i + 8] = np.frombuffer(h[:32], dtype=np.uint32).astype(np.float32)[: min(8, self.dim - i)] / 4294967295.0 - 0.5
        norm = float(np.linalg.norm(out))
        return out / norm if norm else out

    def embed_many_array(self, texts: Sequence[str], batch_size: Optional[int] = None) -> np.ndarray:
        self.calls.append(len(texts))
        return np.stack([self._vec(t) for t in texts]).astype(np.float32) if texts else np.zeros((0, self.dim), np.float32)

    def embed_many(self, texts, batch_size=None):
        return self.embed_many_array(texts, batch_size).tolist()
