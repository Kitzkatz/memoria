"""``fts5_sparse``: a *pure* SQLite-FTS5 retrieval worker.

No dense vectors, no graph, no fusion: query tokens go to FTS5 and BM25 (``rank``) order
comes straight back.  It is the lexical head of ``fts5_fusion`` / ``fts5_hydra`` promoted to a
standalone worker, so every adapter can select it with ``--retrieval-mode worker:fts5_sparse``
(or ``fts5_sparse``) and measure FTS5 on its own -- and, being disk-resident, it costs no RAM.

Query modes (``FTSW_QUERY_MODE`` or ``payload["mode"]``)

* ``or``            any term matches (identical to the fusion workers' sparse head, including
                    phrase boosts and optional common-term pruning)
* ``and``           every term must match
* ``and_fallback``  all-terms matches first; topped up with any-term matches when fewer than
                    the limit qualify, always ranked below the all-terms matches

The result's ``source`` is ``fts5`` (the label the per-source diagnostics already use).
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Sequence, Tuple

from cache.config import settings
from core.logger import debug

from retrieval.fts5_index import FTS_TABLE, Fts5Index, _quote

from .workers import Worker

QUERY_MODES = ("or", "and", "and_fallback")


def _setting(name: str, default: Any) -> Any:
    try:
        return getattr(settings, name, default)
    except Exception:
        return default


class PureFts5Worker(Worker):
    """FTS5-only lexical retrieval."""

    def __init__(self, db, index: Fts5Index | None = None):
        self.index = index or Fts5Index(db)

    # ---- helpers -------------------------------------------------------
    @staticmethod
    def _limit(payload: Dict[str, Any]) -> int:
        for raw in (payload.get("limit"), payload.get("top_k"), _setting("FTSW_LIMIT", 0) or None, _setting("TOP_K", 10)):
            try:
                value = int(raw)
            except (TypeError, ValueError):
                continue
            if value > 0:
                return value
        return 10

    @staticmethod
    def _mode(payload: Dict[str, Any]) -> str:
        mode = str(payload.get("mode") or _setting("FTSW_QUERY_MODE", "or")).strip().lower()
        if mode not in QUERY_MODES:
            raise ValueError(f"FTSW_QUERY_MODE must be one of {QUERY_MODES}, got {mode!r}")
        return mode

    @staticmethod
    def _terms(tokens: Sequence[Any]) -> List[str]:
        cap = int(_setting("FTSW_MAX_TERMS", 0) or 0) or int(_setting("FTS5_MAX_QUERY_TERMS", 64))
        terms: List[str] = []
        seen = set()
        for token in tokens or ():
            token = str(token).strip()
            if token and token not in seen:
                seen.add(token)
                terms.append(token)
            if len(terms) >= max(1, cap):
                break
        return terms

    def _search_all(self, terms: List[str], limit: int) -> List[Tuple[int, float]]:
        match = " AND ".join(_quote(t) for t in terms)
        with self.index.db.lock:
            conn = self.index._connection()
            rows = conn.execute(
                f"SELECT rowid, rank FROM {FTS_TABLE} WHERE {FTS_TABLE} MATCH ? ORDER BY rank LIMIT ?",
                (match, limit),
            ).fetchall()
        ranked = [(int(r[0]), -float(r[1])) for r in rows]
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return ranked

    # ---- worker ----------------------------------------------------------
    def process(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        start = time.perf_counter()
        limit = self._limit(payload)
        mode = self._mode(payload)
        terms = self._terms(payload.get("tokens") or [])
        phrases = payload.get("weighted_phrases") or []
        info: Dict[str, Any] = {"engine": "fts5", "mode": mode, "terms": len(terms)}

        if not terms and not phrases:
            return {"source": "fts5", "candidates": [], "count": 0, "diagnostics": {**info, "elapsed_ms": 0.0}}

        if mode == "or":
            candidates, extra = self.index.search(terms, limit, phrases)
            info.update(extra)
        else:
            candidates = self._search_all(terms, limit) if terms else []
            info["all_terms_hits"] = len(candidates)
            if mode == "and_fallback" and len(candidates) < limit:
                fill, extra = self.index.search(terms, limit, phrases)
                have = {mem_id for mem_id, _ in candidates}
                floor = min((s for _, s in candidates), default=None)
                if floor is None:
                    floor = max((s for _, s in fill), default=0.0) + 1.0
                extras = [(m, s) for m, s in fill if m not in have][: limit - len(candidates)]
                # Fill candidates rank strictly below every all-terms match.
                candidates = candidates + [(m, floor - 1e-3 * (i + 1)) for i, (m, _) in enumerate(extras)]
                info["filled"] = len(extras)
                info.update({k: v for k, v in extra.items() if k not in info})

        elapsed = (time.perf_counter() - start) * 1000.0
        debug(f"PureFts5Worker[{mode}]: {elapsed:.2f}ms, count={len(candidates)}")
        return {
            "source": "fts5",
            "candidates": candidates,
            "count": len(candidates),
            "diagnostics": {**info, "elapsed_ms": round(elapsed, 3)},
        }


def build_sparse(system) -> PureFts5Worker:
    return PureFts5Worker(system.db)
