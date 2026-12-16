"""Operation counts for the retrieval side (FAISS search, query encoding)."""
from __future__ import annotations

from typing import Any, Dict, Optional

from .model import ModelSpec


def faiss_ops(kind: str, ntotal: int, dim: int, *, nlist: int = 4096, nprobe: int = 32, m: int = 96,
              nbits: int = 8) -> Dict[str, float]:
    """Approximate operations for ONE query against a FAISS index.

    flat   : 2*N*d multiply-adds (exact scan).
    ivfpq  : coarse quantiser 2*nlist*d + ADC lookup tables 2*d*2^nbits + scanning nprobe lists of
             ~N/nlist codes at ``m`` table lookups + adds each.
    """
    n, d = max(0, int(ntotal)), int(dim)
    kind = str(kind).lower()
    if kind == "flat":
        ops = 2.0 * n * d
        return {"ops": ops, "unit": "FLOP", "kind": "flat"}
    if kind in ("ivfpq", "ivf_pq"):
        coarse = 2.0 * nlist * d
        tables = 2.0 * d * (2 ** int(nbits)) * min(int(nprobe), int(nlist))
        scan = float(min(int(nprobe), int(nlist))) * (n / max(1, nlist)) * 2.0 * int(m)
        return {"ops": coarse + tables + scan, "unit": "op", "kind": "ivfpq",
                "coarse": coarse, "tables": tables, "scan": scan}
    raise ValueError(f"unknown FAISS index kind {kind!r} (expected flat or ivfpq)")


def query_cost(spec: ModelSpec, *, query_tokens: int, index_kind: str, ntotal: int, dim: Optional[int] = None,
               **faiss_kwargs: Any) -> Dict[str, float]:
    """Encode one query + search it: where a query's arithmetic goes."""
    encode = float(spec.flops(query_tokens))
    search = faiss_ops(index_kind, ntotal, dim or spec.hidden, **faiss_kwargs)
    return {"encode_flops": encode, "search_ops": search["ops"], "total": encode + search["ops"],
            "search_share": search["ops"] / (encode + search["ops"]) if encode + search["ops"] else 0.0,
            "index": search}
