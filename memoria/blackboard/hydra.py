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
from core.logger import debug

from .workers import Worker, _get_shard_config, _memory_id


def _float_setting(name: str, default: float) -> float:
    try:
        value = float(getattr(settings, name, default))
    except (TypeError, ValueError):
        return default
    return value if value == value and value >= 0 else default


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

        dense: Dict[int, float] = {}
        dense_distance: Dict[int, float] = {}
        dense_rank: Dict[int, int] = {}
        for mid, dist in results.get("faiss", {}).get("candidates", []):
            mid = _memory_id(mid)
            if mid is not None and mid not in dense:
                dense_distance[mid] = float(dist)
                dense[mid] = 1.0 / (1.0 + float(dist))
                dense_rank[mid] = len(dense_rank) + 1

        sparse: Dict[int, float] = {}
        sparse_rank: Dict[int, int] = {}
        for mid, score in results.get("bm25", {}).get("candidates", []):
            mid = _memory_id(mid)
            if mid is not None and mid not in sparse:
                sparse[mid] = max(0.0, float(score))
                sparse_rank[mid] = len(sparse_rank) + 1

        graph_raw: Dict[int, float] = {}
        graph_rank: Dict[int, int] = {}
        for item in results.get("graph", {}).get("candidates", []):
            mid = _memory_id(item[0])
            if mid is not None and mid not in graph_raw:
                graph_raw[mid] = float(item[1])
                graph_rank[mid] = len(graph_rank) + 1

        # -- normalisation ----------------------------------------------
        dense_max = max(dense.values(), default=0.0)
        sparse_max = max(sparse.values(), default=0.0)

        graph_active = False
        graph_reason = "no graph scores"
        graph_norm: Dict[int, float] = {}

        if len(graph_raw) >= 2:
            g_min = min(graph_raw.values())
            g_max = max(graph_raw.values())
            if g_max > g_min:
                graph_active = True
                graph_reason = "min-max"
                span = g_max - g_min
                graph_norm = {
                    mid: (value - g_min) / span
                    for mid, value in graph_raw.items()
                }
            else:
                graph_reason = "no spread (all graph scores equal)"
        elif len(graph_raw) == 1:
            graph_reason = "single graph candidate"

        w_dense = _float_setting("HYDRA_DENSE_WEIGHT", 0.5)
        w_sparse = _float_setting("HYDRA_SPARSE_WEIGHT", 0.5)
        w_graph = _float_setting("HYDRA_GRAPH_WEIGHT", 0.25)

        # -- early fusion -----------------------------------------------
        components: Dict[int, Tuple[float, float, float]] = {}
        fused: Dict[int, float] = {}

        for mid in set(dense) | set(sparse) | set(graph_raw):
            d = dense[mid] / dense_max if dense_max > 0 and mid in dense else 0.0
            s = sparse[mid] / sparse_max if sparse_max > 0 and mid in sparse else 0.0
            g = graph_norm.get(mid, 0.0) if graph_active else 0.0

            c_d, c_s, c_g = w_dense * d, w_sparse * s, w_graph * g
            components[mid] = (c_d, c_s, c_g)
            fused[mid] = c_d + c_s + c_g

        ranked = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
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
