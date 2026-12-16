"""
Dual-pass retrieval: a base fuser, then a second-embedder filter/rerank.

    pass 1 (base)   hydra | fusion | fts5_hydra | fts5_fusion   -> candidate pool
    pass 2 (domain) second embedder scores the pool; weak candidates are
                    filtered out and the rest are lightly re-ranked

The second embedder is meant to be a domain-specific model (legal, medical,
code...) you swap in with ``SECOND_EMBEDDER_PATH``. It is *optional*: with the
path unset the worker is a transparent pass-through of the base fuser.

Why this stays cheap on a small CPU
-----------------------------------
* The second model is loaded lazily on first use, never at startup.
* It only ever sees the base fuser's top ``DUAL_PASS_POOL`` candidates.
* Document vectors are cached on disk inside the database file
  (``retrieval.dual_pass_store``); a candidate is embedded at most once per
  model, and only ``DUAL_PASS_MAX_NEW_EMBEDS`` new ones per query.
* The query is embedded in a background thread while the base pass runs.
* Optional confidence gate (``DUAL_PASS_SKIP_BASE_LEAD``) skips the second
  pass entirely when the base fuser already has a clear winner.

Failure policy: the second pass can never break retrieval. A missing model,
load error or encode error returns the base result untouched and reports why
in ``diagnostics["dual_pass"]``.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from cache.config import settings
from core.logger import debug, warn

from retrieval import dual_pass_store as store

from .workers import Worker

BASES = ("hydra", "fusion", "fts5_hydra", "fts5_fusion")


def _s(name: str, default: Any) -> Any:
    try:
        return getattr(settings, name, default)
    except Exception:
        return default


# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------


@dataclass
class DualPassConfig:
    base: str = "hydra"
    pool: int = 40
    alpha: float = 0.35
    min_sim: float = 0.0
    min_rel_sim: float = 0.0
    min_keep: int = 10
    protect_top: int = 3
    max_new_embeds: int = 64
    skip_base_lead: float = 0.0
    text_field: str = "text"

    @classmethod
    def from_settings(cls) -> "DualPassConfig":
        return cls(
            base=str(_s("DUAL_PASS_BASE", "hydra")),
            pool=max(2, int(_s("DUAL_PASS_POOL", 40))),
            alpha=min(1.0, max(0.0, float(_s("DUAL_PASS_ALPHA", 0.35)))),
            min_sim=float(_s("DUAL_PASS_MIN_SIM", 0.0)),
            min_rel_sim=min(1.0, max(0.0, float(_s("DUAL_PASS_MIN_REL_SIM", 0.0)))),
            min_keep=max(1, int(_s("DUAL_PASS_MIN_KEEP", 10))),
            protect_top=max(0, int(_s("DUAL_PASS_PROTECT_TOP", 3))),
            max_new_embeds=max(0, int(_s("DUAL_PASS_MAX_NEW_EMBEDS", 64))),
            skip_base_lead=max(0.0, float(_s("DUAL_PASS_SKIP_BASE_LEAD", 0.0))),
            text_field=str(_s("SECOND_EMBEDDER_TEXT_FIELD", "text")),
        )


def validate_base(name: str) -> str:
    if name not in BASES:
        raise ValueError(
            f"DUAL_PASS_BASE must be one of {', '.join(BASES)} (got {name!r})"
        )
    return name


# ----------------------------------------------------------------------
# Second embedder
# ----------------------------------------------------------------------


class EmbedderLoadError(RuntimeError):
    pass


class _SkipSecondPass(Exception):
    """Internal: the second pass has nothing useful to add for this query."""


class SecondEmbedder:
    """Lazy SentenceTransformer wrapper for the optional domain model.

    Documents bypass any text-keyed cache (vectors are persisted by the store
    instead), so memory stays flat no matter how many documents are embedded.
    """

    def __init__(
        self,
        path: str,
        *,
        device: str = "cpu",
        batch_size: int = 8,
        max_chars: int = 2000,
        max_seq_length: Optional[int] = None,
        query_prefix: str = "",
        doc_prefix: str = "",
        normalize: bool = True,
        query_cache_size: int = 256,
        model: Any = None,
    ):
        self.path = path
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.max_chars = max(1, int(max_chars))
        self.max_seq_length = max_seq_length
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self.normalize = bool(normalize)
        self._model = model
        self._load_error: Optional[str] = None
        self._lock = threading.Lock()
        self._query_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._query_cache_max = max(0, int(query_cache_size))

    @classmethod
    def from_settings(cls) -> Optional["SecondEmbedder"]:
        path = _s("SECOND_EMBEDDER_PATH", None)
        if path is None or not str(path).strip():
            return None
        seq = _s("SECOND_EMBEDDER_MAX_SEQ_LENGTH", None)
        return cls(
            str(path).strip(),
            device=str(_s("SECOND_EMBEDDER_DEVICE", "cpu")),
            batch_size=int(_s("SECOND_EMBEDDER_BATCH_SIZE", 8)),
            max_chars=int(_s("SECOND_EMBEDDER_MAX_CHARS", 2000)),
            max_seq_length=int(seq) if seq else None,
            query_prefix=str(_s("SECOND_EMBEDDER_QUERY_PREFIX", "")),
            doc_prefix=str(_s("SECOND_EMBEDDER_DOC_PREFIX", "")),
            normalize=bool(_s("SECOND_EMBEDDER_NORMALIZE", True)),
            query_cache_size=int(_s("DUAL_PASS_QUERY_CACHE_SIZE", 256)),
        )

    def model_key(self, text_field: str = "text") -> str:
        """Identity of the vectors this embedder produces (query prefix excluded)."""
        return "|".join(
            str(x)
            for x in (
                self.path,
                self.doc_prefix,
                self.max_chars,
                self.max_seq_length,
                self.normalize,
                text_field,
            )
        )

    # ------------------------------------------------------------------

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        if self._load_error:
            raise EmbedderLoadError(self._load_error)
        with self._lock:
            if self._model is not None:
                return self._model
            if self._load_error:
                raise EmbedderLoadError(self._load_error)
            try:
                try:
                    import torch

                    # Same policy as the primary embedder: no thread pool
                    # explosions on a low-resource CPU.
                    torch.set_num_threads(1)
                except Exception:
                    pass
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(self.path, device=self.device)
                if self.max_seq_length:
                    model.max_seq_length = int(self.max_seq_length)
                self._model = model
                debug(f"[DualPass] Loaded second embedder: {self.path}")
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
                raise EmbedderLoadError(self._load_error) from exc
        return self._model

    def _encode(self, texts: List[str]) -> np.ndarray:
        model = self._ensure_model()
        with self._lock:  # one encode at a time; the model is not re-entrant-safe
            out = model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=self.normalize,
            )
        return np.asarray(out, dtype=np.float32).reshape(len(texts), -1)

    def embed_query(self, text: str) -> np.ndarray:
        key = text
        cached = self._query_cache.get(key)
        if cached is not None:
            self._query_cache.move_to_end(key)
            return cached
        vec = self._encode([self.query_prefix + text[: self.max_chars]])[0]
        if self._query_cache_max:
            self._query_cache[key] = vec
            while len(self._query_cache) > self._query_cache_max:
                self._query_cache.popitem(last=False)
        return vec

    def embed_docs(self, texts: Sequence[str]) -> np.ndarray:
        prepared = [self.doc_prefix + t[: self.max_chars] for t in texts]
        return self._encode(prepared)


# ----------------------------------------------------------------------
# Scoring (pure function: easy to test, no I/O)
# ----------------------------------------------------------------------


def cascade_rescore(
    candidates: Sequence[Tuple[int, float]],
    sims: Dict[int, float],
    cfg: DualPassConfig,
    top_k: int,
) -> Tuple[List[Tuple[int, float]], Dict[str, Any]]:
    """Blend base scores with second-embedder similarity, then filter.

    ``candidates`` is the base fuser's ranked ``(id, score)`` list. ``sims``
    holds cosine similarity for the ids that could be scored (others are
    treated neutrally and never filtered).
    """
    base_max = max((float(s) for _, s in candidates), default=0.0)
    scored = [sims[i] for i, _ in candidates if i in sims]
    mx = max(scored)
    mn = min(scored)
    spread = mx - mn
    informative = spread >= 1e-6

    def n2(i: int) -> float:
        if not informative:
            return 0.5
        return (sims[i] - mn) / spread

    fill = float(np.mean([n2(i) for i, _ in candidates if i in sims]))
    alpha = cfg.alpha

    rows = []
    for rank, (mem_id, base_score) in enumerate(candidates):
        base_norm = float(base_score) / base_max if base_max > 0 else 0.0
        second = n2(mem_id) if mem_id in sims else fill
        rows.append((rank, mem_id, (1.0 - alpha) * base_norm + alpha * second))

    floor = None
    if cfg.min_sim > 0 or cfg.min_rel_sim > 0:
        floor = max(cfg.min_sim, cfg.min_rel_sim * mx)

    def passes(rank: int, mem_id: int) -> bool:
        if floor is None or mem_id not in sims:
            return True  # no evidence against it
        return rank < cfg.protect_top or sims[mem_id] >= floor

    by_final = sorted(rows, key=lambda r: (-r[2], r[0]))
    kept = [r for r in by_final if passes(r[0], r[1])]
    if len(kept) < cfg.min_keep:
        kept_ids = {r[1] for r in kept}
        for r in by_final:
            if len(kept) >= cfg.min_keep:
                break
            if r[1] not in kept_ids:
                kept.append(r)
        kept.sort(key=lambda r: (-r[2], r[0]))

    kept = kept[: max(1, int(top_k))]
    out = [(mem_id, float(score)) for _, mem_id, score in kept]
    info = {
        "alpha": alpha,
        "floor": floor,
        "scored": len(scored),
        "dropped": len(candidates) - len({m for m, _ in out}),
        "informative": informative,
        "sim_max": round(float(mx), 4),
        "sim_min": round(float(mn), 4),
        "top1_changed": bool(out and candidates and out[0][0] != candidates[0][0]),
    }
    return out, info


# ----------------------------------------------------------------------
# Worker
# ----------------------------------------------------------------------


class _Callable:
    def __init__(self, resolver):
        self._resolver = resolver

    def process(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._resolver()(payload)


class DualPassWorker(Worker):
    def __init__(
        self,
        base,
        db,
        embedder: Optional[SecondEmbedder],
        cfg: Optional[DualPassConfig] = None,
    ):
        self.base = base
        self.db = db
        self.embedder = embedder
        self.cfg = cfg or DualPassConfig.from_settings()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dual-pass")
        self._disabled: Optional[str] = None
        self._warned = False
        self._store_conn = None

    # ------------------------------------------------------------------

    def _warn_once(self, message: str) -> None:
        if not self._warned:
            self._warned = True
            warn(f"[DualPass] {message}; returning the base fuser's result unchanged")

    def _ready_store(self) -> Any:
        """Connection with the vector store verified for the current model."""
        conn = self.db.conn
        if conn is not self._store_conn:
            store.ensure_store(conn, self.embedder.model_key(self.cfg.text_field), self.db.lock)
            self._store_conn = conn
        return conn

    # ------------------------------------------------------------------

    def process(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        started = time.perf_counter()
        cfg = self.cfg
        top_k = int(payload.get("top_k") or settings.TOP_K)
        text = str(payload.get("text") or "").strip()

        usable = self.embedder is not None and self._disabled is None and bool(text)
        base_payload = dict(payload)
        base_payload["top_k"] = max(top_k, cfg.pool) if usable else top_k

        # The query embedding does not depend on the base result, so overlap
        # them unless the confidence gate may make it unnecessary.
        query_future = None
        if usable and cfg.skip_base_lead <= 0:
            query_future = self._executor.submit(self._embed_query, text)

        base = self.base.process(base_payload)
        candidates = [(int(i), float(s)) for i, s in (base.get("candidates") or [])]
        diag: Dict[str, Any] = dict(base.get("diagnostics") or {})
        timings: Dict[str, float] = dict(diag.get("source_timings_ms") or {})

        info: Dict[str, Any] = {"applied": False, "base": cfg.base}
        final = candidates[:top_k]

        try:
            if self.embedder is None:
                info["reason"] = "no_second_embedder"
            elif self._disabled is not None:
                info["reason"] = self._disabled
            elif not text:
                info["reason"] = "empty_query"
            elif len(candidates) < 2:
                info["reason"] = "too_few_candidates"
            elif self._confident(candidates):
                info["reason"] = "base_confident"
            else:
                final, extra = self._second_pass(candidates, text, top_k, query_future, timings)
                info.update(extra)
                info["applied"] = True
        except _SkipSecondPass as skip:
            info["reason"] = str(skip)
        except EmbedderLoadError as exc:
            self._disabled = f"embedder_load_failed: {exc}"
            info["reason"] = self._disabled
            self._warn_once(self._disabled)
        except Exception as exc:  # never let the optional pass break retrieval
            info["reason"] = f"error: {type(exc).__name__}: {exc}"
            self._warn_once(info["reason"])
            final = candidates[:top_k]

        timings["dual_pass_total"] = round((time.perf_counter() - started) * 1000.0, 3)
        diag["source_timings_ms"] = timings
        diag["dual_pass"] = info

        if info.get("applied"):
            scores = {str(k): dict(v) for k, v in (diag.get("source_scores") or {}).items()}
            sims = info.pop("_sims", {})
            for rank, (mem_id, _) in enumerate(final, 1):
                entry = scores.setdefault(str(mem_id), {})
                entry["dual_rank"] = rank
                if mem_id in sims:
                    entry["dual_sim"] = round(sims[mem_id], 6)
            diag["source_scores"] = scores
        info.pop("_sims", None)

        return {
            "source": "dual_pass",
            "candidates": final,
            "count": len(final),
            "diagnostics": diag,
        }

    # ------------------------------------------------------------------

    def _confident(self, candidates: Sequence[Tuple[int, float]]) -> bool:
        lead = self.cfg.skip_base_lead
        if lead <= 0 or len(candidates) < 2:
            return False
        top1, top2 = candidates[0][1], candidates[1][1]
        return top1 > 0 and (1.0 - top2 / top1) >= lead

    def _embed_query(self, text: str) -> np.ndarray:
        return self.embedder.embed_query(text)

    def _second_pass(self, candidates, text, top_k, query_future, timings):
        cfg = self.cfg
        ids = [i for i, _ in candidates]

        t = time.perf_counter()
        query_vec = query_future.result() if query_future is not None else self._embed_query(text)
        timings["dual_query_embed"] = round((time.perf_counter() - t) * 1000.0, 3)
        dim = int(query_vec.shape[0])

        t = time.perf_counter()
        conn = self._ready_store()
        with self.db.lock:
            vectors = store.get_vectors(conn, ids, dim)
        timings["dual_vector_load"] = round((time.perf_counter() - t) * 1000.0, 3)

        missing = [i for i in ids if i not in vectors][: cfg.max_new_embeds]
        new_embeds = 0
        if missing:
            t = time.perf_counter()
            with self.db.lock:
                texts = store.fetch_texts(conn, missing, cfg.text_field)
            todo = [i for i in missing if texts.get(i, "").strip()]
            if todo:
                embedded = self.embedder.embed_docs([texts[i] for i in todo])
                if embedded.shape[1] == dim:
                    store.put_vectors(conn, todo, embedded, self.db.lock)
                    vectors.update({i: embedded[k] for k, i in enumerate(todo)})
                    new_embeds = len(todo)
            timings["dual_doc_embed"] = round((time.perf_counter() - t) * 1000.0, 3)

        t = time.perf_counter()
        scored_ids = [i for i in ids if i in vectors]
        if not scored_ids:
            raise _SkipSecondPass("no_vectors")
        matrix = np.stack([vectors[i] for i in scored_ids])
        sims_arr = matrix @ query_vec
        if not self.embedder.normalize:
            norms = np.linalg.norm(matrix, axis=1) * (np.linalg.norm(query_vec) or 1.0)
            sims_arr = sims_arr / np.where(norms == 0, 1.0, norms)
        sims = {i: float(s) for i, s in zip(scored_ids, sims_arr)}

        final, info = cascade_rescore(candidates, sims, cfg, top_k)
        timings["dual_score"] = round((time.perf_counter() - t) * 1000.0, 3)

        info.update(
            pool=len(candidates),
            cached=len(scored_ids) - new_embeds,
            new_embeds=new_embeds,
            unscored=len(candidates) - len(scored_ids),
        )
        info["_sims"] = sims
        return final, info

    # ------------------------------------------------------------------

    def precompute(self, limit: Optional[int] = None) -> int:
        """Embed every live memory that has no vector yet (bulk warm-up)."""
        if self.embedder is None or self._disabled is not None:
            return 0
        conn = self._ready_store()
        done = 0
        batch = max(self.embedder.batch_size * 4, 32)
        try:
            while True:
                with self.db.lock:
                    ids = store.missing_ids(conn, min(batch, (limit - done) if limit else batch))
                    texts = store.fetch_texts(conn, ids, self.cfg.text_field)
                if not ids:
                    break
                todo = [i for i in ids if texts.get(i, "").strip()]
                if todo:
                    store.put_vectors(
                        conn, todo, self.embedder.embed_docs([texts[i] for i in todo]), self.db.lock
                    )
                else:  # nothing embeddable: park empty rows so the loop terminates
                    store.put_vectors(
                        conn, ids, np.zeros((len(ids), 1), dtype=np.float32), self.db.lock
                    )
                done += len(ids)
                if limit and done >= limit:
                    break
        except EmbedderLoadError as exc:
            self._disabled = f"embedder_load_failed: {exc}"
            self._warn_once(self._disabled)
        return done


def build_base(system, name: str):
    from .fts5_workers import build_fusion, build_hydra

    handlers = system.scheduler.handlers
    if name == "fts5_fusion":
        return build_fusion(system)
    if name == "fts5_hydra":
        return build_hydra(system)
    if name not in handlers:
        raise RuntimeError(
            f"dual_pass base '{name}' is not registered "
            f"(available: {', '.join(sorted(handlers))})"
        )
    return _Callable(lambda: handlers[name])


def build_dual_pass(system) -> DualPassWorker:
    cfg = DualPassConfig.from_settings()
    validate_base(cfg.base)
    return DualPassWorker(
        build_base(system, cfg.base),
        system.db,
        SecondEmbedder.from_settings(),
        cfg,
    )


__all__ = [
    "BASES",
    "DualPassConfig",
    "DualPassWorker",
    "EmbedderLoadError",
    "SecondEmbedder",
    "build_dual_pass",
    "cascade_rescore",
    "validate_base",
]
