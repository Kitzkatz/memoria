"""Wire format shared by coordinator and workers (JSON + base64 float32, checksummed)."""
from __future__ import annotations

import base64
import hashlib
import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

PROTOCOL_VERSION = 1
MAX_TEXTS_PER_TASK = 4096
MAX_BODY_BYTES = 64 * 1024 * 1024
MAX_LEASE_WAIT_S = 25.0
PROBE_TEXTS = (
    "The quick brown fox jumps over the lazy dog.",
    "what is the capital of france",
    "Passage ranking is a large-scale task for machine reading comprehension.",
    "Sparse and dense retrieval complement each other.",
    "日本語のテキストも同じベクトルになるはずです。",
)


class ProtocolError(ValueError):
    """A malformed, oversized or corrupt message."""


def checksum(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def encode_vectors(matrix: np.ndarray) -> Dict[str, Any]:
    """float32 matrix -> JSON-safe payload with shape and sha256."""
    arr = np.ascontiguousarray(matrix, dtype="<f4")
    if arr.ndim != 2:
        raise ProtocolError(f"expected a 2-D matrix, got shape {arr.shape}")
    raw = arr.tobytes()
    return {"rows": int(arr.shape[0]), "dim": int(arr.shape[1]), "data": base64.b64encode(raw).decode("ascii"),
            "sha256": checksum(raw)}


def decode_vectors(payload: Dict[str, Any], *, expect_rows: int | None = None, expect_dim: int | None = None) -> np.ndarray:
    """Inverse of :func:`encode_vectors`, verifying checksum, shape and finiteness."""
    try:
        rows, dim = int(payload["rows"]), int(payload["dim"])
        raw = base64.b64decode(payload["data"], validate=True)
        claimed = str(payload["sha256"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ProtocolError(f"malformed vector payload: {exc}") from exc
    if rows < 0 or dim < 1 or rows * dim * 4 != len(raw):
        raise ProtocolError(f"vector payload size {len(raw)} does not match shape ({rows}, {dim})")
    if checksum(raw) != claimed:
        raise ProtocolError("vector payload checksum mismatch (corrupted in transit)")
    if expect_rows is not None and rows != expect_rows:
        raise ProtocolError(f"expected {expect_rows} vectors, got {rows}")
    if expect_dim is not None and dim != expect_dim:
        raise ProtocolError(f"expected dimension {expect_dim}, got {dim}")
    arr = np.frombuffer(raw, dtype="<f4").reshape(rows, dim).astype(np.float32, copy=True)
    if not np.isfinite(arr).all():
        raise ProtocolError("vector payload contains NaN or infinite values")
    return arr


def cosine_rows(a: np.ndarray, b: np.ndarray) -> List[float]:
    """Row-wise cosine similarity (0.0 for zero vectors)."""
    out = []
    for x, y in zip(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)):
        nx, ny = float(np.linalg.norm(x)), float(np.linalg.norm(y))
        out.append(float(np.dot(x, y) / (nx * ny)) if nx > 0 and ny > 0 else 0.0)
    return out


def validate_texts(texts: Sequence[Any]) -> List[str]:
    if not isinstance(texts, (list, tuple)) or not texts:
        raise ProtocolError("texts must be a non-empty list")
    if len(texts) > MAX_TEXTS_PER_TASK:
        raise ProtocolError(f"at most {MAX_TEXTS_PER_TASK} texts per task")
    if not all(isinstance(t, str) for t in texts):
        raise ProtocolError("texts must be strings")
    return list(texts)


def finite_positive(value: Any, name: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise ProtocolError(f"{name} must be a number") from exc
    if not math.isfinite(v) or v < 0:
        raise ProtocolError(f"{name} must be a finite non-negative number")
    return v
