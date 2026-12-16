"""Analysis of ranked-retrieval result files (pure functions, standard library only).

Works on a result file shaped like: ``{"summary": {...}, "per_query": {qid: {"query", <metrics>,
"retrieved": [pid, ...], "retrieved_scores": {pid: score}, "qrels": {pid: grade}}}, ...}``
(binary or graded judgments).  Everything is derived from the ranked list and the
judgments, so it does not depend on which metric names a particular evaluation profile wrote.

What it reports
    * headline metrics (the result's own ``summary``) plus the run's shape (queries, errors,
      judged/unjudged, relevance threshold used)
    * rank-of-first-relevant histogram, recall@k curve, hit rate
    * **unjudged@10**: judgments are often sparse, so an unjudged hit is *unknown*, not wrong
    * failure triage: never found / found past rank 10 / found at 2-10 (near misses)
    * per-grade behaviour for graded qrels (do grade-3 documents reach the top?)
    * distributions (mean, median, p10, p90, zeros) of every per-query numeric metric
    * score separation (top-1 score, top-1 vs top-2 gap) split by hit / miss
"""
from __future__ import annotations

import math
import statistics
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

RANK_BUCKETS: Tuple[Tuple[str, int, int], ...] = (
    ("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4-5", 4, 5), ("6-10", 6, 10),
    ("11-20", 11, 20), ("21-50", 21, 50), ("51-100", 51, 100), ("101-1000", 101, 1000),
)
RECALL_KS = (1, 3, 5, 10, 20, 50, 100, 1000)
SKIP_KEYS = {"query", "retrieved", "retrieved_scores", "qrels", "error", "qid"}


def is_ranking_result(data: Any) -> bool:
    """True for a ranked-retrieval result (has ``per_query`` and no benchmark ``records``)."""
    if not isinstance(data, Mapping) or "records" in data:
        return False
    per_query = data.get("per_query")
    if not isinstance(per_query, Mapping) or not per_query:
        return False
    sample = next(iter(per_query.values()))
    return isinstance(sample, Mapping) and ("retrieved" in sample or "error" in sample or "qrels" in sample)


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    k = (len(sorted_values) - 1) * pct
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return float(sorted_values[int(k)])
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (k - lo))


def _distribution(values: Sequence[float]) -> Dict[str, float]:
    vals = sorted(float(v) for v in values)
    if not vals:
        return {}
    return {"n": len(vals), "mean": statistics.fmean(vals), "median": _percentile(vals, 0.5),
            "p10": _percentile(vals, 0.1), "p90": _percentile(vals, 0.9), "min": vals[0], "max": vals[-1],
            "zeros": sum(1 for v in vals if v == 0)}


def infer_threshold(per_query: Mapping[str, Mapping], summary: Optional[Mapping] = None) -> int:
    """Binary-relevance threshold: the run's own value when recorded, else 2 for graded qrels, else 1."""
    for source in (summary or {},):
        for key in ("binary_relevance_threshold", "relevance_threshold"):
            value = source.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 1:
                return int(value)
    top = 0
    for q in per_query.values():
        for grade in (q.get("qrels") or {}).values():
            try:
                top = max(top, int(grade))
            except (TypeError, ValueError):
                continue
    return 2 if top >= 2 else 1


def _grade(qrels: Mapping, pid: Any) -> Optional[int]:
    raw = qrels.get(str(pid))
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def analyze_query(q: Mapping[str, Any], threshold: int) -> Dict[str, Any]:
    """Derived facts for one query (independent of the metric names the adapter wrote)."""
    retrieved = [str(p) for p in (q.get("retrieved") or [])]
    qrels = {str(k): v for k, v in (q.get("qrels") or {}).items()}
    scores_map = q.get("retrieved_scores") or {}
    relevant = {pid for pid, g in qrels.items() if _grade(qrels, pid) is not None and _grade(qrels, pid) >= threshold}

    first_rank: Optional[int] = None
    hits_at: Dict[int, int] = {k: 0 for k in RECALL_KS}
    for rank, pid in enumerate(retrieved, start=1):
        if pid in relevant:
            if first_rank is None:
                first_rank = rank
            for k in RECALL_KS:
                if rank <= k:
                    hits_at[k] += 1

    top10 = retrieved[:10]
    judged10 = sum(1 for pid in top10 if pid in qrels)
    scores = [scores_map.get(pid) for pid in retrieved[:2]]
    scores = [float(s) for s in scores if isinstance(s, (int, float))]
    strong = {pid for pid in relevant if (_grade(qrels, pid) or 0) >= max(threshold + 1, 3)}
    return {
        "retrieved": len(retrieved), "relevant_total": len(relevant), "first_relevant_rank": first_rank,
        "hits_at": hits_at, "judged_at_10": judged10, "unjudged_at_10": len(top10) - judged10,
        "top1_score": scores[0] if scores else None,
        "top1_gap": (scores[0] - scores[1]) if len(scores) == 2 else None,
        "strong_total": len(strong), "strong_in_top10": sum(1 for pid in top10 if pid in strong),
        "top1_grade": _grade(qrels, retrieved[0]) if retrieved else None,
        "relevant_missed": sorted(relevant - set(retrieved))[:10],
    }


def _bucket(rank: Optional[int]) -> str:
    if rank is None:
        return "not found"
    for label, lo, hi in RANK_BUCKETS:
        if lo <= rank <= hi:
            return label
    return ">1000"


def analyze_ranking(data: Mapping[str, Any], *, threshold: Optional[int] = None, worst: int = 20) -> Dict[str, Any]:
    """Full analysis of a ranked-retrieval result mapping (see module docstring)."""
    if not is_ranking_result(data):
        raise ValueError("not a ranking result (expected a 'per_query' mapping)")
    per_query: Mapping[str, Mapping] = data["per_query"]
    summary: Mapping = data.get("summary") or {}
    thr = int(threshold) if threshold else infer_threshold(per_query, summary)

    ok: Dict[str, Mapping] = {}
    errors: List[Dict[str, Any]] = []
    for qid, q in per_query.items():
        if isinstance(q, Mapping) and "error" not in q:
            ok[str(qid)] = q
        else:
            errors.append({"qid": str(qid), "error": str((q or {}).get("error", "invalid record"))[:200]})

    derived = {qid: analyze_query(q, thr) for qid, q in ok.items()}
    judged = {qid: d for qid, d in derived.items() if d["relevant_total"] > 0}
    n_judged = len(judged)

    # ---- rank-of-first-relevant histogram and recall curve ---------------------
    histogram = {label: 0 for label, _, _ in RANK_BUCKETS}
    histogram[">1000"] = 0
    histogram["not found"] = 0
    for d in judged.values():
        histogram[_bucket(d["first_relevant_rank"])] += 1
    recall_curve: Dict[str, Dict[str, float]] = {}
    for k in RECALL_KS:
        queries_at_k = [d for d in judged.values() if d["retrieved"] >= min(k, 1)]
        if not queries_at_k:
            continue
        hit = sum(1 for d in queries_at_k if d["hits_at"][k] > 0)
        recall = [d["hits_at"][k] / d["relevant_total"] for d in queries_at_k]
        recall_curve[str(k)] = {"hit_rate": hit / len(queries_at_k), "mean_recall": statistics.fmean(recall)}
    mrr10 = statistics.fmean([1.0 / d["first_relevant_rank"] if d["first_relevant_rank"] and d["first_relevant_rank"] <= 10 else 0.0
                              for d in judged.values()]) if judged else 0.0

    # ---- failure triage ------------------------------------------------------------
    never, deep, near = [], [], []
    for qid, d in judged.items():
        rank = d["first_relevant_rank"]
        row = {"qid": qid, "query": str(ok[qid].get("query", ""))[:140], "first_relevant_rank": rank,
               "relevant_total": d["relevant_total"], "unjudged_at_10": d["unjudged_at_10"],
               "top1_score": d["top1_score"], "missed": d["relevant_missed"]}
        if rank is None:
            never.append(row)
        elif rank > 10:
            deep.append(row)
        elif rank > 1:
            near.append(row)
    never.sort(key=lambda r: (-r["relevant_total"], r["qid"]))
    deep.sort(key=lambda r: (r["first_relevant_rank"], r["qid"]))
    near.sort(key=lambda r: (-r["first_relevant_rank"], r["qid"]))

    # ---- unjudged holes ----------------------------------------------------------------
    unjudged = [d["unjudged_at_10"] for d in derived.values() if d["retrieved"]]
    holes = {"mean_unjudged_at_10": statistics.fmean(unjudged) if unjudged else 0.0,
             "queries_with_unjudged_top1": sum(1 for qid, d in derived.items()
                                                if d["retrieved"] and d["top1_grade"] is None)}

    # ---- graded behaviour ------------------------------------------------------------
    graded = None
    grade_values = {g for q in ok.values() for g in (q.get("qrels") or {}).values() if isinstance(g, (int, float))}
    if grade_values and max(grade_values) >= 2:
        strong_q = [d for d in derived.values() if d["strong_total"] > 0]
        graded = {
            "threshold": thr,
            "queries_with_strong_relevant": len(strong_q),
            "strong_in_top10_rate": (sum(d["strong_in_top10"] for d in strong_q) / sum(d["strong_total"] for d in strong_q)) if strong_q else 0.0,
            "top1_grade_counts": {str(g): sum(1 for d in derived.values() if d["top1_grade"] == g)
                                  for g in sorted(grade_values | {0}) if isinstance(g, (int, float))},
            "top1_unjudged": holes["queries_with_unjudged_top1"],
        }

    # ---- score separation ----------------------------------------------------------------
    def _avg(values: Iterable[Optional[float]]) -> Optional[float]:
        vals = [v for v in values if isinstance(v, (int, float))]
        return statistics.fmean(vals) if vals else None

    top1_hit = [d for d in judged.values() if d["first_relevant_rank"] == 1]
    top1_miss = [d for d in judged.values() if d["first_relevant_rank"] != 1]
    separation = {
        "top1_score_when_hit": _avg(d["top1_score"] for d in top1_hit),
        "top1_score_when_miss": _avg(d["top1_score"] for d in top1_miss),
        "top1_gap_when_hit": _avg(d["top1_gap"] for d in top1_hit),
        "top1_gap_when_miss": _avg(d["top1_gap"] for d in top1_miss),
    }

    # ---- distributions of the adapter's own per-query metrics ----------------------------------
    metric_keys: List[str] = []
    for q in ok.values():
        for key, value in q.items():
            if key not in SKIP_KEYS and isinstance(value, (int, float)) and not isinstance(value, bool) and key not in metric_keys:
                metric_keys.append(key)
    distributions = {key: _distribution([q[key] for q in ok.values() if isinstance(q.get(key), (int, float))]) for key in metric_keys}

    headline: Dict[str, Any] = {k: v for k, v in summary.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    headline.update({"queries_total": len(per_query), "queries_ok": len(ok), "queries_failed": len(errors),
                     "queries_judged": n_judged, "relevance_threshold": thr, "mrr_at_10_recomputed": mrr10})
    return {
        "total": len(per_query), "threshold": thr, "headline": headline,
        "rank_histogram": histogram, "recall_curve": recall_curve,
        "failures": {"never_found": never[:worst], "never_found_count": len(never),
                     "found_past_10": deep[:worst], "found_past_10_count": len(deep),
                     "near_misses": near[:worst], "near_miss_count": len(near)},
        "unjudged": holes, "graded": graded, "score_separation": separation,
        "distributions": distributions, "errors": errors[:worst], "error_count": len(errors),
    }


def format_ranking_report(a: Mapping[str, Any]) -> List[str]:
    """Plain-text report (what ``BenchmarkAnalyzer`` prints)."""
    h = a["headline"]
    lines = ["=" * 70, "[RANKING ANALYSIS]", "=" * 70,
             f"Queries: {h['queries_total']:,} total | {h['queries_ok']:,} ok | {h['queries_failed']:,} failed | "
             f"{h['queries_judged']:,} with relevant judgments (relevant = grade >= {a['threshold']})",
             "", "Headline metrics (from the run):"]
    for key in sorted(k for k in h if k not in ("queries_total", "queries_ok", "queries_failed", "queries_judged", "relevance_threshold")):
        value = h[key]
        lines.append(f"  {key:<34} {value:.4f}" if isinstance(value, float) else f"  {key:<34} {value}")
    lines += ["", "Rank of first relevant document:"]
    judged = max(1, h["queries_judged"])
    for label, count in a["rank_histogram"].items():
        if count or label in ("1", "not found"):
            lines.append(f"  {label:>9}: {count:>7,}  {count * 100.0 / judged:5.1f}%  {'#' * int(count * 40 / judged)}")
    lines += ["", f"{'k':>6} {'hit rate':>10} {'mean recall':>12}"]
    for k, row in a["recall_curve"].items():
        lines.append(f"{k:>6} {row['hit_rate'] * 100:>9.1f}% {row['mean_recall'] * 100:>11.1f}%")
    f = a["failures"]
    lines += ["", f"Failures: never found {f['never_found_count']:,} | found past rank 10: {f['found_past_10_count']:,} "
                  f"| near misses (rank 2-10): {f['near_miss_count']:,}"]
    u = a["unjudged"]
    lines.append(f"Unjudged in top 10: {u['mean_unjudged_at_10']:.2f} per query on average; "
                 f"{u['queries_with_unjudged_top1']:,} queries have an unjudged top-1 (judgments are sparse: unjudged != wrong)")
    if a["graded"]:
        g = a["graded"]
        lines.append(f"Graded: {g['strong_in_top10_rate'] * 100:.1f}% of strongly-relevant documents reach the top 10; "
                     f"top-1 grade counts {g['top1_grade_counts']}")
    sep = a["score_separation"]
    if sep["top1_score_when_hit"] is not None and sep["top1_score_when_miss"] is not None:
        lines.append(f"Top-1 score when right {sep['top1_score_when_hit']:.3f} vs wrong {sep['top1_score_when_miss']:.3f}")
    if a["error_count"]:
        lines.append(f"Errors: {a['error_count']} queries failed, e.g. {a['errors'][0]['qid']}: {a['errors'][0]['error']}")
    return lines


def format_ranking_failures(a: Mapping[str, Any], limit: int = 20) -> List[str]:
    f = a["failures"]
    lines = ["=" * 70, "[RANKING FAILURES]", "=" * 70]
    for title, key in (("Never found", "never_found"), ("Found past rank 10", "found_past_10"), ("Near misses (rank 2-10)", "near_misses")):
        rows = f[key][:limit]
        lines += ["", f"{title} ({f[key + '_count' if key != 'near_misses' else 'near_miss_count']:,} total):"]
        for r in rows:
            where = "not retrieved" if r["first_relevant_rank"] is None else f"first relevant at rank {r['first_relevant_rank']}"
            lines.append(f"  qid {r['qid']}: {where}; {r['relevant_total']} relevant, {r['unjudged_at_10']} unjudged in top 10 | {r['query']}")
        if not rows:
            lines.append("  (none)")
    return lines


def compare_ranking(analyses: Mapping[str, Mapping[str, Any]]) -> List[str]:
    """Side-by-side headline table for several runs."""
    names = list(analyses)
    keys: List[str] = []
    for a in analyses.values():
        for k, v in a["headline"].items():
            if isinstance(v, float) and k not in keys:
                keys.append(k)
    lines = ["=" * 70, "[RANKING COMPARISON]", "=" * 70, f"{'metric':<34}" + "".join(f"{n[:16]:>18}" for n in names)]
    for k in keys:
        lines.append(f"{k:<34}" + "".join(f"{a['headline'].get(k, float('nan')):>18.4f}" for a in analyses.values()))
    return lines
