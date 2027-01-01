"""
Hydra early-fusion worker + turn-level second-pass filter.

Hydra fuses the three first-stage heads at the SCORE level (early fusion),
before any ranking stage sees the candidates:

    dense  (FAISS)   zero-scored: absent = 0, present = 1/(1+distance),
                     scaled by the best dense score (max-scaling, so zero
                     stays zero and the weakest hit is NOT stretched to 0).
    sparse (BM25)    zero-scored the same way: score / best BM25 score.
    graph            true min-max over the graph's evidence scores. It only
                     contributes when it has a usable spread (>= 2 scored
                     candidates and max > min). Otherwise its weight is
                     simply not applied: no penalty for candidates the
                     graph never saw, and no distortion of dense/sparse.

    fused = Wd * dense + Ws * sparse + (Wg * graph  if graph is active)

There is no renormalisation of the weights when the graph is inactive, so
dense + sparse behave identically with or without a graph.

Pass two (SecondPassWorker) re-scores the head of the fused list with
turn-level lexical evidence (query coverage + Dice) and can drop weak
tail candidates. It runs inside Hydra and is also registered as its own
scheduler task ("second_pass").

Concurrency policy:

    Parallel retrieval (FAISS + BM25 + graph submitted to a shared
    ThreadPoolExecutor) helps only when the host has spare cores. On
    2-core constrained hardware (Celeron N4020, older ARM), BM25 is pure
    Python and holds the GIL for its full execution, so FAISS and graph
    threads cannot make progress until BM25 yields. The result is
    serial-equivalent throughput plus GIL round-trip overhead on the
    critical path, which occasionally pushes queries past
    QUERY_RETRIEVAL_DEADLINE_MS.

    The gate is cpu_count() >= 4. Below that, the same tasks run serially
    with identical call shape so diagnostics stay consistent across both
    paths. The `parallel` field in diagnostics reports which path ran.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Any, Dict, List, Optional, Sequence, Tuple

from cache.config import settings
from core.logger import debug, info

from .workers import Worker, _get_shard_config, _memory_id


_WARNED: set = set()


def _warn_once(key, message: str) -> None:
    """Log a configuration problem once per distinct (setting, value); fusion runs for every query."""
    if key not in _WARNED:
        _WARNED.add(key)
        info(f"[hydra] {message}", category="hydra")


def _float_setting(name: str, default: float) -> float:
    """A fusion weight: any non-negative number (only the *ratios* between weights affect the ranking; [0, 1] is the
    documented convention, not a limit).

    NaN, negative or non-numeric values fall back to ``default`` *with a warning*. (Silent fallbacks made invalid weights in
    a sweep look like "the weight has no effect".) Values above 1 are honoured exactly as before.
    """
    raw = getattr(settings, name, default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        _warn_once((name, repr(raw)), f"{name}={raw!r} is not a number; using the default {default}")
        return default
    if not value == value or value < 0:
        _warn_once((name, repr(raw)), f"{name}={raw!r} must be a non-negative number; using the default {default}")
        return default
    return value


def _choice_setting(name: str, default: str, allowed: Sequence[str]) -> str:
    raw = getattr(settings, name, default)
    value = str(raw).strip().lower()
    if value in allowed:
        return value
    _warn_once((name, repr(raw)), f"{name}={raw!r} is not one of {list(allowed)}; using {default!r}")
    return default


def _int_setting(name: str, default: int) -> int:
    try:
        return int(getattr(settings, name, default))
    except (TypeError, ValueError):
        return default


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 3)


# ----------------------------------------------------------------------
# Second pass
# ----------------------------------------------------------------------

class SecondPassWorker(Worker):
    """Turn-level second-pass reranker / filter.

    For each candidate in the head of a ranked list it measures how much of
    the query is actually present in that turn:

        coverage = |Q ∩ T| / |Q|
        dice     = 2|Q ∩ T| / (|Q| + |T|)      (penalises bloated turns)

    and blends them with the first-pass score:

        final = (1 - alpha) * first/first_max + alpha * (0.5*coverage + 0.5*dice/dice_max)

    Both first_max and dice_max are zero-anchored (max-scaling), so a
    pool with no lexical evidence leaves the first-pass order untouched.

    Filtering is conservative: the first-pass top ``min_keep`` are never
    dropped; beyond them a candidate is dropped only when its coverage is
    below ``min_coverage`` (0.0 = never drop).
    """

    def __init__(self, db):
        self.db = db

    # -- scheduler entry point ----------------------------------------

    def process(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        start = time.perf_counter()
        candidates = [
            (mid, float(score))
            for mid, score in (
                (_memory_id(item[0]), item[1])
                for item in payload.get("candidates", [])
            )
            if mid is not None
        ]

        ranked, diagnostics = self.rerank(
            candidates,
            payload.get("tokens", []),
            top_k=payload.get("top_k"),
        )
        diagnostics["elapsed_ms"] = _ms(start)

        return {
            "source": "second_pass",
            "candidates": ranked,
            "count": len(ranked),
            "diagnostics": diagnostics,
        }

    # -- core ---------------------------------------------------------

    def rerank(
        self,
        candidates: Sequence[Tuple[int, float]],
        query_tokens: Sequence[str],
        top_k: Optional[int] = None,
        alpha: Optional[float] = None,
        pool_size: Optional[int] = None,
        min_keep: Optional[int] = None,
        min_coverage: Optional[float] = None,
    ) -> Tuple[List[Tuple[int, float]], Dict[str, Any]]:
        alpha = _float_setting("SECOND_PASS_ALPHA", 0.35) if alpha is None else alpha
        alpha = min(1.0, max(0.0, alpha))
        pool_size = _int_setting("SECOND_PASS_POOL", 50) if pool_size is None else pool_size
        min_keep = _int_setting("SECOND_PASS_MIN_KEEP", 10) if min_keep is None else min_keep
        min_coverage = (
            _float_setting("SECOND_PASS_MIN_COVERAGE", 0.0)
            if min_coverage is None else min_coverage
        )

        ordered = list(candidates)
        diagnostics: Dict[str, Any] = {
            "applied": False,
            "pool": 0,
            "dropped": 0,
            "alpha": alpha,
        }

        query_set = {t for t in query_tokens if t}

        if not ordered or not query_set or alpha <= 0.0 or pool_size <= 0:
            return self._finish(ordered, top_k), diagnostics

        pool = ordered[:pool_size]
        tail = ordered[pool_size:]

        try:
            rows = self.db.fetch_many([mid for mid, _ in pool]) or {}
        except Exception as exc:  # DB trouble must never break retrieval
            diagnostics["error"] = str(exc)
            return self._finish(ordered, top_k), diagnostics

        first_max = max((score for _, score in pool), default=0.0)

        features = []
        for rank, (mid, score) in enumerate(pool, start=1):
            row = rows.get(mid)
            tokens = (row or {}).get("tokens") or []
            token_set = set(tokens)
            overlap = len(query_set & token_set)

            coverage = overlap / len(query_set)
            dice = (
                2.0 * overlap / (len(query_set) + len(token_set))
                if token_set else 0.0
            )
            features.append(
                {
                    "id": mid,
                    "rank": rank,
                    "first": score,
                    "coverage": coverage,
                    "dice": dice,
                    "missing": row is None,
                }
            )

        dice_max = max((f["dice"] for f in features), default=0.0)

        for f in features:
            first_norm = (
                f["first"] / first_max if first_max > 0
                else 1.0 / f["rank"]
            )
            dice_norm = f["dice"] / dice_max if dice_max > 0 else 0.0
            turn = 0.5 * f["coverage"] + 0.5 * dice_norm
            f["turn"] = turn
            f["final"] = (1.0 - alpha) * first_norm + alpha * turn
            f["first_norm"] = first_norm

        kept = []
        dropped = 0
        for f in features:
            protected = f["rank"] <= min_keep
            if protected or min_coverage <= 0.0 or f["coverage"] >= min_coverage:
                kept.append(f)
            else:
                dropped += 1

        kept.sort(key=lambda f: (-f["final"], f["rank"]))

        reranked = [(f["id"], f["final"]) for f in kept]

        # Tail keeps its first-pass order and sits strictly below the
        # pool: its score is the first-pass part only, which can never
        # exceed a pool member's blended score.
        tail_scores = [
            (mid, (1.0 - alpha) * (score / first_max if first_max > 0 else 0.0))
            for mid, score in tail
        ]

        diagnostics.update(
            {
                "applied": True,
                "pool": len(pool),
                "dropped": dropped,
                "moved": sum(
                    1 for new, f in enumerate(kept, start=1) if f["rank"] != new
                ),
                "min_keep": min_keep,
                "min_coverage": min_coverage,
                "features": {
                    str(f["id"]): {
                        "coverage": round(f["coverage"], 4),
                        "dice": round(f["dice"], 4),
                        "final": round(f["final"], 4),
                        "first_rank": f["rank"],
                    }
                    for f in kept[:_int_setting("HYDRA_DIAGNOSTIC_TOP_N", 10)]
                },
            }
        )

        return self._finish(reranked + tail_scores, top_k), diagnostics

    @staticmethod
    def _finish(ranked, top_k):
        if top_k is None:
            return list(ranked)
        try:
            top_k = int(top_k)
        except (TypeError, ValueError):
            return list(ranked)
        return list(ranked[:top_k]) if top_k > 0 else list(ranked)


# ----------------------------------------------------------------------
# Pure fusion arithmetic
# ----------------------------------------------------------------------

NORMALIZATIONS = ("max", "minmax")
DENSE_SCORES = ("inverse_distance", "cosine")


def _minmax(values: Dict[int, float]):
    """True min-max over ``values``; ``None`` when there is no usable spread (fewer than 2 values or all equal)."""
    if len(values) < 2:
        return None
    low, high = min(values.values()), max(values.values())
    if not high > low:
        return None
    span = high - low
    return {mid: (v - low) / span for mid, v in values.items()}


def fuse_heads(
    dense: Sequence[Tuple[Any, float]],
    sparse: Sequence[Tuple[Any, float]],
    graph: Sequence[Tuple[Any, float]],
    w_dense: float,
    w_sparse: float,
    w_graph: float,
    normalization: str = "max",
    dense_score: str = "inverse_distance",
) -> Dict[str, Any]:
    """Score-level early fusion of the three heads (pure; no I/O, no settings).

    ``dense``  (id, L2 distance) best first -- FAISS output;  ``sparse`` (id, BM25) best first;
    ``graph``  (id, evidence score) best first.  Returns the fused score of every candidate, its per-head
    components, the ranking, and the per-head bookkeeping the diagnostics report.

    ``normalization``
        ``"max"`` (default, the shipped behaviour): dense and sparse are zero-anchored and divided by the best score
        of that head, so a candidate a head never returned contributes 0 and the weakest returned hit is not stretched
        to 0; the graph head uses true min-max and is applied only when it has a spread.
        ``"minmax"``: every head uses true min-max over its own candidate list (weakest hit -> 0, best -> 1).
    ``dense_score``
        ``"inverse_distance"`` (default): ``1 / (1 + distance)``.
        ``"cosine"``: ``1 - distance / 2``, the cosine similarity for unit-length vectors (squared-L2 distance).
    """
    if normalization not in NORMALIZATIONS:
        raise ValueError(f"normalization must be one of {NORMALIZATIONS}")
    if dense_score not in DENSE_SCORES:
        raise ValueError(f"dense_score must be one of {DENSE_SCORES}")

    dense_s: Dict[int, float] = {}
    dense_distance: Dict[int, float] = {}
    dense_rank: Dict[int, int] = {}
    for mid, dist in dense:
        mid = _memory_id(mid)
        if mid is not None and mid not in dense_s:
            dense_distance[mid] = float(dist)
            dense_s[mid] = (1.0 / (1.0 + float(dist)) if dense_score == "inverse_distance"
                            else max(0.0, 1.0 - float(dist) / 2.0))
            dense_rank[mid] = len(dense_rank) + 1

    sparse_s: Dict[int, float] = {}
    sparse_rank: Dict[int, int] = {}
    for mid, score in sparse:
        mid = _memory_id(mid)
        if mid is not None and mid not in sparse_s:
            sparse_s[mid] = max(0.0, float(score))
            sparse_rank[mid] = len(sparse_rank) + 1

    graph_raw: Dict[int, float] = {}
    graph_rank: Dict[int, int] = {}
    for item in graph:
        mid = _memory_id(item[0])
        if mid is not None and mid not in graph_raw:
            graph_raw[mid] = float(item[1])
            graph_rank[mid] = len(graph_rank) + 1

    graph_active, graph_reason, graph_norm = False, "no graph scores", {}
    if len(graph_raw) >= 2:
        normed = _minmax(graph_raw)
        if normed is not None:
            graph_active, graph_reason, graph_norm = True, "min-max", normed
        else:
            graph_reason = "no spread (all graph scores equal)"
    elif len(graph_raw) == 1:
        graph_reason = "single graph candidate"

    if normalization == "minmax":
        dense_n = _minmax(dense_s) or {}
        sparse_n = _minmax(sparse_s) or {}
        # a head with no spread (one hit, or all equal) cannot rank, so it contributes nothing, like the graph head
    else:
        dense_max = max(dense_s.values(), default=0.0)
        sparse_max = max(sparse_s.values(), default=0.0)
        dense_n = {m: v / dense_max for m, v in dense_s.items()} if dense_max > 0 else {}
        sparse_n = {m: v / sparse_max for m, v in sparse_s.items()} if sparse_max > 0 else {}

    components: Dict[int, Tuple[float, float, float]] = {}
    fused: Dict[int, float] = {}
    for mid in set(dense_s) | set(sparse_s) | set(graph_raw):
        d = dense_n.get(mid, 0.0)
        s = sparse_n.get(mid, 0.0)
        g = graph_norm.get(mid, 0.0) if graph_active else 0.0
        c_d, c_s, c_g = w_dense * d, w_sparse * s, w_graph * g
        components[mid] = (c_d, c_s, c_g)
        fused[mid] = c_d + c_s + c_g

    ranked = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
    return {
        "fused": fused, "components": components, "ranked": ranked,
        "dense": dense_s, "dense_distance": dense_distance, "dense_rank": dense_rank,
        "sparse": sparse_s, "sparse_rank": sparse_rank,
        "graph_raw": graph_raw, "graph_rank": graph_rank,
        "graph_active": graph_active, "graph_reason": graph_reason,
    }


# ----------------------------------------------------------------------
# Hydra
# ----------------------------------------------------------------------

class HydraFusionWorker(Worker):
    """Early-fusion worker: dense + sparse + graph heads, then pass two."""

    def __init__(
        self,
        faiss_worker,
        bm25_worker=None,
        graph_worker=None,
        second_pass: Optional[SecondPassWorker] = None,
    ):
        self.faiss_worker = faiss_worker
        self.bm25_worker = bm25_worker
        self.graph_worker = graph_worker
        self.second_pass = second_pass

        # Parallel retrieval helps only with spare cores. On 2-core
        # constrained hardware (Celeron N4020, older ARM), BM25 is pure
        # Python and holds the GIL for its full execution, so FAISS and
        # graph threads cannot make progress until BM25 yields. Result is
        # serial-equivalent throughput plus GIL round-trip overhead on the
        # critical path, which occasionally pushes queries past
        # QUERY_RETRIEVAL_DEADLINE_MS.
        #
        # Gate: >= 4 cores enables the executor. Below that, the same tasks
        # run serially with identical call shape so diagnostics stay
        # consistent across both paths.
        cpu_count = os.cpu_count() or 1
        self._parallel = cpu_count >= 4
        self._executor = (
            ThreadPoolExecutor(
                max_workers=3,
                thread_name_prefix="memoria-hydra",
            )
            if self._parallel
            else None
        )

    # ------------------------------------------------------------------

    def shutdown(self):
        """Release the Hydra executor if one was created."""
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    @staticmethod
    def _timed(fn, payload):
        started = time.perf_counter()
        try:
            return fn(payload), _ms(started), None
        except Exception as exc:
            return None, _ms(started), exc

    def process(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        start = time.perf_counter()

        try:
            top_k = int(payload.get("top_k", settings.TOP_K))
        except (TypeError, ValueError):
            top_k = int(settings.TOP_K)

        shard_id, num_shards = _get_shard_config(payload)

        if top_k <= 0:
            return {"source": "hydra", "candidates": [], "count": 0}

        factor = max(1, _int_setting("HYDRA_SOURCE_LIMIT_FACTOR", 2))
        source_limit = top_k * factor

        base = {"shard_id": shard_id, "num_shards": num_shards}

        # Build the task table once, then either fan out or run in order.
        tasks: Dict[str, Tuple[Any, Dict[str, Any]]] = {
            "faiss": (
                self.faiss_worker.process,
                {**base, "vector": payload.get("vector"), "top_k": source_limit},
            )
        }

        if self.bm25_worker is not None and payload.get("tokens"):
            tasks["bm25"] = (
                self.bm25_worker.process,
                {
                    **base,
                    "tokens": payload.get("tokens", []),
                    "weighted_phrases": payload.get("weighted_phrases", []),
                    "limit": source_limit,
                },
            )

        if self.graph_worker is not None and payload.get("entities"):
            tasks["graph"] = (
                self.graph_worker.process,
                {
                    **base,
                    "entities": payload.get("entities"),
                    "depth": payload.get("depth", 2),
                    "limit": int(payload.get("graph_limit") or source_limit),
                    "scored": True,
                },
            )

        results: Dict[str, Dict[str, Any]] = {}
        timings: Dict[str, float] = {}
        errors: Dict[str, str] = {}

        if self._parallel:
            futures = {
                name: self._executor.submit(self._timed, fn, task_payload)
                for name, (fn, task_payload) in tasks.items()
            }
            wait(list(futures.values()))
            for name, future in futures.items():
                result, elapsed, exc = future.result()
                timings[name] = elapsed
                if exc is not None:
                    # Dense and sparse failures are real failures (same as
                    # the RRF worker). The graph is optional: record and
                    # carry on.
                    if name != "graph":
                        raise exc
                    errors[name] = str(exc)
                    continue
                results[name] = result or {}
        else:
            for name, (fn, task_payload) in tasks.items():
                result, elapsed, exc = self._timed(fn, task_payload)
                timings[name] = elapsed
                if exc is not None:
                    if name != "graph":
                        raise exc
                    errors[name] = str(exc)
                    continue
                results[name] = result or {}

        # Workers may report failures as error dictionaries rather than
        # raising. Preserve those failures in diagnostics instead of making
        # a broken source indistinguishable from a legitimate empty result.
        for name, result in results.items():
            if isinstance(result, dict) and result.get("error"):
                errors.setdefault(name, str(result["error"]))

        # -- gather per-source scores -----------------------------------
        t_fuse = time.perf_counter()

        w_dense = _float_setting("HYDRA_DENSE_WEIGHT", 0.5)
        w_sparse = _float_setting("HYDRA_SPARSE_WEIGHT", 0.5)
        w_graph = _float_setting("HYDRA_GRAPH_WEIGHT", 0.25)

        if not (w_dense or w_sparse or w_graph):
            _warn_once("all-zero", "HYDRA_DENSE_WEIGHT, HYDRA_SPARSE_WEIGHT and HYDRA_GRAPH_WEIGHT are all 0: "
                                   "every candidate scores 0 and the ranking falls back to memory id order")
        fusion = fuse_heads(
            results.get("faiss", {}).get("candidates", []),
            results.get("bm25", {}).get("candidates", []),
            results.get("graph", {}).get("candidates", []),
            w_dense, w_sparse, w_graph,
            normalization=_choice_setting("HYDRA_NORMALIZATION", "max", NORMALIZATIONS),
            dense_score=_choice_setting("HYDRA_DENSE_SCORE", "inverse_distance", DENSE_SCORES),
        )
        dense, sparse, graph_raw = fusion["dense"], fusion["sparse"], fusion["graph_raw"]
        dense_distance, dense_rank = fusion["dense_distance"], fusion["dense_rank"]
        sparse_rank, graph_rank = fusion["sparse_rank"], fusion["graph_rank"]
        graph_active, graph_reason = fusion["graph_active"], fusion["graph_reason"]
        components, fused = fusion["components"], fusion["fused"]

        ranked = fusion["ranked"]
        fuse_ms = _ms(t_fuse)

        # -- pass two ---------------------------------------------------
        second_info: Dict[str, Any] = {"applied": False}
        second_ms = 0.0

        use_second = (
            self.second_pass is not None
            and bool(getattr(settings, "HYDRA_SECOND_PASS_ENABLED", True))
        )

        if use_second:
            t_second = time.perf_counter()
            pool = max(top_k, _int_setting("SECOND_PASS_POOL", 50))
            final, second_info = self.second_pass.rerank(
                ranked[:pool] if pool < len(ranked) else ranked,
                payload.get("tokens", []),
                top_k=top_k,
            )
            # keep any fused candidates beyond the pool (already below it)
            second_ms = _ms(t_second)
        else:
            final = ranked[:top_k]

        # -- diagnostics ------------------------------------------------
        top_n = max(1, _int_setting("HYDRA_DIAGNOSTIC_TOP_N", 10))
        head = [mid for mid, _ in final[:top_n]]

        totals = [0.0, 0.0, 0.0]
        for mid in head:
            for i, value in enumerate(components.get(mid, (0.0, 0.0, 0.0))):
                totals[i] += value
        grand = sum(totals)

        def share(value: float) -> float:
            return round(value / grand, 4) if grand > 0 else 0.0

        source_scores = {}
        for mid in head:
            c_d, c_s, c_g = components.get(mid, (0.0, 0.0, 0.0))
            source_scores[str(mid)] = {
                "dense": round(c_d, 6),
                "sparse": round(c_s, 6),
                "graph": round(c_g, 6),
                "faiss_rank": dense_rank.get(mid),
                "bm25_rank": sparse_rank.get(mid),
                "graph_rank": graph_rank.get(mid),
                "dense_distance": dense_distance.get(mid),
                "bm25_raw": sparse.get(mid),
                "graph_raw": graph_raw.get(mid),
                "fused": round(fused.get(mid, 0.0), 6),
            }

        elapsed = _ms(start)
        debug(
            f"HydraFusionWorker: total={elapsed:.2f}ms, "
            f"dense={len(dense)}, sparse={len(sparse)}, "
            f"graph={len(graph_raw)} (active={graph_active}), "
            f"count={len(final)}, "
            f"exec={'parallel' if self._parallel else 'serial'}"
        )

        return {
            "source": "hydra",
            "candidates": final,
            "count": len(final),
            "diagnostics": {
                "fusion": "hydra_early",
                "parallel": self._parallel,
                "weights": {"dense": w_dense, "sparse": w_sparse, "graph": w_graph},
                "graph_active": graph_active,
                "graph_reason": graph_reason,
                "source_limit": source_limit,
                "source_counts": {
                    "dense": len(dense),
                    "sparse": len(sparse),
                    "graph": len(graph_raw),
                },
                "overlap_dense_sparse": len(set(dense) & set(sparse)),
                "source_timings_ms": {
                    **timings,
                    "fuse": fuse_ms,
                    "second_pass": second_ms,
                    "total": elapsed,
                },
                "contribution_share_top_n": {
                    "dense": share(totals[0]),
                    "sparse": share(totals[1]),
                    "graph": share(totals[2]),
                },
                "source_errors": errors,
                "source_scores": source_scores,
                "second_pass": second_info,
                "shard_id": shard_id,
                "num_shards": num_shards,
            },
        }
