"""
Per-source diagnostics for the blackboard query path.

Answers two questions for every query, cheaply:

  * How much time did each retrieval source cost?       (timings_ms)
  * Which source(s) put the final top hit where it is?   (top_hit)

Sources are the retrieval signals: faiss, bm25, graph, phrase, attribute,
temporal. The fusers (fusion / hydra) combine them; their internal
per-source ranks are folded in so attribution still names the real
retrievers when only a fuser was submitted.

Everything here is additive and defensive: a diagnostics failure must never
affect retrieval, so callers wrap it in try/except.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

# Tie-break order when two sources placed the top hit at the same rank.
SOURCE_ORDER = ("faiss", "bm25", "fts5", "graph", "phrase", "attribute", "temporal")

RRF_K = 60.0  # neutral constant used only to express rank-based shares

_FUSERS = ("fusion", "hydra", "fts5_fusion", "fts5_hydra", "dual_pass")


def candidate_ids(result_candidates: Iterable[Any]) -> List[int]:
    """Ordered memory IDs from either (id, score) tuples or bare IDs."""
    ids = []
    for item in result_candidates or []:
        value = item[0] if isinstance(item, (tuple, list)) else item
        try:
            ids.append(int(value))
        except (TypeError, ValueError):
            continue
    return ids


def track_source_ranks(
    rank_maps: Dict[str, Dict[int, int]],
    source: str,
    result_candidates: Iterable[Any],
) -> None:
    """Record 1-based ranks per source (best rank wins across shards)."""
    ranks = rank_maps.setdefault(source, {})
    for position, mem_id in enumerate(candidate_ids(result_candidates), start=1):
        if mem_id not in ranks or position < ranks[mem_id]:
            ranks[mem_id] = position


def collect_source_timings(scheduler, task_source_map: Dict[Any, str]) -> Dict[str, Dict[str, Any]]:
    """Aggregate scheduler task timings per source."""
    timings: Dict[str, Dict[str, Any]] = {}

    getter = getattr(scheduler, "get_task_stats", None)
    if not callable(getter):
        return timings

    for task_id, source in task_source_map.items():
        stats = getter(task_id)
        if not stats:
            continue

        entry = timings.setdefault(
            source,
            {
                "tasks": 0,
                "execution_ms": 0.0,
                "queue_ms": 0.0,
                "wall_ms": 0.0,
                "failed": 0,
            },
        )

        entry["tasks"] += 1
        entry["execution_ms"] += float(stats.get("execution_ms") or 0.0)
        entry["queue_ms"] = max(entry["queue_ms"], float(stats.get("queue_ms") or 0.0))
        entry["wall_ms"] = max(entry["wall_ms"], float(stats.get("total_ms") or 0.0))
        if stats.get("error") or stats.get("status") == "failed":
            entry["failed"] += 1

    for entry in timings.values():
        for key in ("execution_ms", "queue_ms", "wall_ms"):
            entry[key] = round(entry[key], 3)

    return timings


def _fuser_ranks(worker_diagnostics: Dict[str, Dict[str, Any]], mem_id: int) -> Dict[str, int]:
    """Per-retriever ranks a fuser recorded for one memory."""
    ranks: Dict[str, int] = {}
    key = str(mem_id)

    for fuser in _FUSERS:
        scores = (worker_diagnostics.get(fuser) or {}).get("source_scores") or {}
        entry = scores.get(key)
        if not entry:
            continue
        for name, field in (
            ("faiss", "faiss_rank"),
            ("bm25", "bm25_rank"),
            ("fts5", "fts5_rank"),
            ("graph", "graph_rank"),
        ):
            value = entry.get(field)
            if value:
                ranks.setdefault(name, int(value))

    return ranks


def attribute_hit(
    mem_id: int,
    rank_maps: Dict[str, Dict[int, int]],
    worker_diagnostics: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Which retrievers ranked this memory, and which one placed it best."""
    ranks: Dict[str, int] = {}

    for source in SOURCE_ORDER:
        rank = (rank_maps.get(source) or {}).get(mem_id)
        if rank:
            ranks[source] = rank

    for name, rank in _fuser_ranks(worker_diagnostics, mem_id).items():
        ranks.setdefault(name, rank)

    ordered = sorted(
        ranks.items(),
        key=lambda item: (item[1], SOURCE_ORDER.index(item[0]) if item[0] in SOURCE_ORDER else 99),
    )

    weights = {name: 1.0 / (RRF_K + rank) for name, rank in ranks.items()}
    total = sum(weights.values())

    return {
        "memory_id": mem_id,
        "placed_by": [name for name, _ in ordered],
        "primary_source": ordered[0][0] if ordered else None,
        "ranks": dict(ordered),
        "shares": {
            name: round(weight / total, 4) for name, weight in weights.items()
        } if total > 0 else {},
    }


def build_source_diagnostics(
    *,
    rank_maps: Dict[str, Dict[int, int]],
    timings: Dict[str, Dict[str, Any]],
    results: List[Any],
    worker_diagnostics: Dict[str, Dict[str, Any]],
    top_k: int = 5,
    fuser_used: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble the diagnostics block returned with every query."""
    diag: Dict[str, Any] = {
        "timings_ms": timings,
        "candidates_per_source": {
            source: len(ranks) for source, ranks in rank_maps.items()
        },
    }

    sub_timings = {
        fuser: (worker_diagnostics.get(fuser) or {}).get("source_timings_ms")
        for fuser in _FUSERS
        if (worker_diagnostics.get(fuser) or {}).get("source_timings_ms")
    }
    if sub_timings:
        diag["sub_timings_ms"] = sub_timings

    head = [getattr(candidate.memory, "id", None) for candidate in results[:max(1, top_k)]]
    head = [int(m) for m in head if m is not None]

    if head:
        top_hit = attribute_hit(head[0], rank_maps, worker_diagnostics)
        if fuser_used:
            top_hit["fused_by"] = fuser_used
        diag["top_hit"] = top_hit

        hits: Dict[str, int] = {}
        for mem_id in head:
            for name in attribute_hit(mem_id, rank_maps, worker_diagnostics)["ranks"]:
                hits[name] = hits.get(name, 0) + 1
        diag["top_k_hits"] = hits

    for hydra_name in ("hydra", "fts5_hydra"):
        hydra = worker_diagnostics.get(hydra_name)
        if not hydra:
            continue
        second = hydra.get("second_pass") or {}
        diag[hydra_name] = {
            "graph_active": hydra.get("graph_active"),
            "graph_reason": hydra.get("graph_reason"),
            "weights": hydra.get("weights"),
            "source_counts": hydra.get("source_counts"),
            "contribution_share_top_n": hydra.get("contribution_share_top_n"),
            "second_pass": {
                key: second.get(key)
                for key in ("applied", "pool", "dropped", "moved", "alpha")
            },
        }

    return diag


def annotate_candidates(
    results: List[Any],
    rank_maps: Dict[str, Dict[int, int]],
    worker_diagnostics: Dict[str, Dict[str, Any]],
    top_k: int = 5,
) -> None:
    """Attach per-source ranks to the top-K candidates' diagnostics."""
    for candidate in results[:max(1, top_k)]:
        mem_id = getattr(candidate.memory, "id", None)
        if mem_id is None:
            continue
        attribution = attribute_hit(int(mem_id), rank_maps, worker_diagnostics)
        candidate.diagnostics["source_ranks"] = attribution["ranks"]
        candidate.diagnostics["placed_by"] = attribution["placed_by"]
