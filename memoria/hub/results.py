"""Find, summarise and compare adapter result files for the hub's Results view.

Understands the shapes Memoria already writes:

* ``BenchmarkWriter`` output (LongMemEval / LoCoMo): ``{"records": [...], ...}`` --
  the existing :func:`tools.benchmark_breakdown.analyze` supplies recall by
  question type, retriever attribution and latency-vs-value, so the GUI and the
  terminal report can never disagree;
* ranked-retrieval output: ``{"summary"/"metrics": {...}, "per_query": {qid: {...}}}``;
* CUAD / probulator / ingest reports and anything else, via a generic flattener.

Summaries are bounded (tables are truncated) so a 300 MB result never reaches the browser.
"""
from __future__ import annotations

import fnmatch
import glob
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

MAX_BYTES = 300 * 1024 * 1024
MAX_ROWS = 500


class ResultError(ValueError):
    pass


# ----------------------------------------------------------------------
# discovery
# ----------------------------------------------------------------------

def discover(repo_root, patterns: Iterable[str] = (), extra_dirs: Iterable[str] = (), limit: int = 200) -> List[dict]:
    """Result-looking JSON files, newest first."""
    repo_root = Path(repo_root)
    found: Dict[str, Path] = {}
    for pattern in patterns:
        for hit in glob.glob(str(repo_root / pattern), recursive=True):
            p = Path(hit)
            if p.is_file() and p.suffix.lower() == ".json":
                found[str(p.resolve())] = p
    for directory in extra_dirs:
        d = Path(directory).expanduser()
        if d.is_dir():
            for p in d.rglob("*.json"):
                if p.is_file():
                    found[str(p.resolve())] = p
    rows = []
    for key, p in found.items():
        try:
            st = p.stat()
        except OSError:
            continue
        rows.append({"path": key, "name": p.name, "size": st.st_size, "mtime": st.st_mtime})
    rows.sort(key=lambda r: r["mtime"], reverse=True)
    return rows[:limit]


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def flatten_numbers(obj: Any, prefix: str = "", depth: int = 3) -> Dict[str, float]:
    """``{"a": {"b": 1}}`` -> ``{"a.b": 1}`` for scalar numbers only."""
    out: Dict[str, float] = {}
    if _is_number(obj):
        out[prefix or "value"] = float(obj)
    elif isinstance(obj, dict) and depth > 0:
        for key, value in obj.items():
            out.update(flatten_numbers(value, f"{prefix}.{key}" if prefix else str(key), depth - 1))
    return out


def load_json(path, *, max_bytes: int = MAX_BYTES):
    p = Path(path)
    if not p.is_file():
        raise ResultError(f"not a file: {path}")
    if p.stat().st_size > max_bytes:
        raise ResultError(f"file is {p.stat().st_size / 1e6:.0f} MB; refusing to load more than {max_bytes / 1e6:.0f} MB")
    try:
        with p.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError) as exc:
        raise ResultError(f"cannot read JSON: {exc}") from exc


def detect_kind(data: Any) -> str:
    if isinstance(data, list):
        if data and isinstance(data[0], dict) and ("metrics" in data[0] or "question_type" in data[0]):
            return "benchmark"
        return "list"
    if not isinstance(data, dict):
        return "unknown"
    records = data.get("records")
    if isinstance(records, list) and records and isinstance(records[0], dict) and (
            "metrics" in records[0] or "question_type" in records[0] or "diagnostics" in records[0]):
        return "benchmark"
    if "per_query" in data or ("qrels" in data and "run" in data):
        return "ranking"
    if "committed_total" in data and "critical_path" in data:
        return "ingest_report"
    if "files" in data and ("fields" in data or "schemas" in data or "summary" in data) and "profile" in json.dumps(list(data)[:10]).lower():
        return "probulator"
    if "results" in data and isinstance(data["results"], (list, dict)):
        return "results"
    return "generic"


def _table(table_id: str, title: str, columns: Sequence[str], rows: List[list]) -> dict:
    truncated = len(rows) > MAX_ROWS
    return {"id": table_id, "title": title, "columns": list(columns), "rows": rows[:MAX_ROWS], "truncated": truncated, "total_rows": len(rows)}


# ----------------------------------------------------------------------
# per-kind summarisers
# ----------------------------------------------------------------------

def _summarize_benchmark(data) -> dict:
    from tools.benchmark_breakdown import analyze

    records = data["records"] if isinstance(data, dict) else data
    analysis = analyze(records)
    out: Dict[str, Any] = {"analysis": analysis, "tables": [], "headline": {}}
    overall = analysis.get("overall", {})
    for mode, row in overall.items():
        for key, value in row.items():
            if value is not None:
                out["headline"][f"{mode} {key}"] = round(value * 100, 2)
    out["headline"]["queries"] = analysis.get("queries")

    type_rows = []
    for qtype, info in analysis.get("by_question_type", {}).items():
        rec = info.get("recall", {}).get("session", {})
        type_rows.append([qtype, info["n"], *[None if v is None else round(v * 100, 1) for v in rec.values()]])
    if type_rows:
        ks = list(next(iter(analysis["by_question_type"].values())).get("recall", {}).get("session", {}))
        out["tables"].append(_table("by_type", "Recall by question type (session)", ["type", "n", *ks], type_rows))

    attribution = analysis.get("attribution") or {}
    names = sorted(set().union(*[set(attribution.get(k) or {}) for k in
                                 ("won", "won_and_correct_at_1", "sole_source", "placed_by_any")]))
    if names:
        out["tables"].append(_table(
            "attribution", "Which retriever placed the top hit",
            ["retriever", "won", "won & correct@1", "sole source", "placed by (any)"],
            [[n, (attribution.get("won") or {}).get(n, 0), (attribution.get("won_and_correct_at_1") or {}).get(n, 0),
              (attribution.get("sole_source") or {}).get(n, 0), (attribution.get("placed_by_any") or {}).get(n, 0)]
             for n in names]))
        out["headline"]["queries with diagnostics"] = attribution.get("queries_with_diagnostics")

    latency = analysis.get("latency_ms") or {}
    if latency:
        out["tables"].append(_table(
            "latency", "Per-source latency (ms)", ["source", "mean execution ms", "mean wall ms", "queries"],
            [[n, v.get("mean_execution_ms"), v.get("mean_wall_ms"), v.get("queries")] for n, v in latency.items()]))

    overhead = analysis.get("fuser_overhead_ms") or {}
    if overhead:
        out["tables"].append(_table("overhead", "Fuser overhead (ms)", ["fuser", "mean ms"], [[n, v] for n, v in overhead.items()]))

    lvv = analysis.get("latency_vs_value") or []
    if lvv and isinstance(lvv, list) and isinstance(lvv[0], dict):
        cols = list(lvv[0].keys())
        out["tables"].append(_table("latency_value", "Latency vs value", cols, [[r.get(c) for c in cols] for r in lvv]))

    per_q = []
    for r in records:
        m = (r.get("metrics") or {})
        sess = (m.get("session") or {}).get("recall_any") or {}
        diag = (r.get("diagnostics") or {}).get("source_diagnostics") or {}
        top = (diag.get("top_hit") or {})
        per_q.append([
            r.get("question_id") or r.get("id"), r.get("question_type"), bool(r.get("abstention")),
            sess.get("1", sess.get(1)), sess.get("5", sess.get(5)),
            top.get("primary_source") or "", ",".join(top.get("placed_by") or []),
            (r.get("diagnostics") or {}).get("total_query_ms") or r.get("total_query_ms"),
        ])
    if per_q:
        out["tables"].append(_table("per_question", "Per question", ["id", "type", "abstention", "hit@1", "hit@5", "top source", "placed by", "query ms"], per_q))
    return out


def _summarize_ranking(data: dict) -> dict:
    headline: Dict[str, Any] = {}
    for key in ("summary", "metrics", "aggregate", "official"):
        block = data.get(key)
        if isinstance(block, dict):
            for name, value in flatten_numbers(block, key if key not in ("summary", "metrics") else "").items():
                headline[name.lstrip(".")] = round(value, 6)
    out: Dict[str, Any] = {"headline": headline, "tables": []}
    per_query = data.get("per_query")
    rows: List[list] = []
    cols: List[str] = ["qid"]
    if isinstance(per_query, dict):
        items = list(per_query.items())
    elif isinstance(per_query, list):
        items = [(str(q.get("qid", i)), q) for i, q in enumerate(per_query) if isinstance(q, dict)]
    else:
        items = []
    try:                                                   # shared with benchmark_analyzer / `hub run analyzer`
        from benchmark.ranking_analysis import analyze_ranking, is_ranking_result
        analysis = analyze_ranking(data) if is_ranking_result(data) else None
    except Exception:
        analysis = None
    if analysis:
        h = analysis["headline"]
        for key in ("queries_judged", "queries_failed", "mrr_at_10_recomputed"):
            headline[key] = round(h[key], 6) if isinstance(h[key], float) else h[key]
        out["analysis"] = analysis
        judged = max(1, h["queries_judged"])
        out["tables"].append(_table("rank_histogram", "Rank of first relevant passage", ["rank", "queries", "share %"],
                                    [[k, v, round(v * 100.0 / judged, 1)] for k, v in analysis["rank_histogram"].items()]))
        out["tables"].append(_table("recall_curve", "Recall curve", ["k", "hit rate %", "mean recall %"],
                                    [[k, round(r["hit_rate"] * 100, 2), round(r["mean_recall"] * 100, 2)] for k, r in analysis["recall_curve"].items()]))
        failure_rows = []
        for kind, key in (("never found", "never_found"), ("found past 10", "found_past_10"), ("near miss", "near_misses")):
            for r in analysis["failures"][key]:
                failure_rows.append([kind, r["qid"], r["first_relevant_rank"], r["relevant_total"], r["unjudged_at_10"], r["query"]])
        if failure_rows:
            out["tables"].append(_table("failures", "Failure triage", ["kind", "qid", "first relevant rank", "relevant", "unjudged@10", "query"], failure_rows))
        dist_rows = [[k, d["n"], round(d["mean"], 4), round(d["median"], 4), round(d["p10"], 4), round(d["p90"], 4), d["zeros"]]
                     for k, d in analysis["distributions"].items() if d]
        if dist_rows:
            out["tables"].append(_table("distributions", "Per-query metric distributions", ["metric", "n", "mean", "median", "p10", "p90", "zeros"], dist_rows))
    if items:
        scalar_cols: List[str] = []
        for _, q in items[:50]:
            if isinstance(q, dict):
                for k, v in q.items():
                    if (_is_number(v) or isinstance(v, (str, bool))) and k not in scalar_cols and len(scalar_cols) < 14:
                        scalar_cols.append(k)
        cols += scalar_cols
        for qid, q in items:
            rows.append([qid] + [q.get(c) if isinstance(q, dict) else None for c in scalar_cols])
        out["tables"].append(_table("per_query", "Per query", cols, rows))
        out["headline"]["queries"] = len(items)
    return out


def _summarize_ingest_report(data: dict) -> dict:
    cp = data.get("critical_path") or {}
    rows = [[r["stage"], round(r["seconds"], 2), round(r["wall_pct"], 1), round(r["ms_per_batch"], 2)] for r in cp.get("rows", [])]
    rows.append(["unaccounted", round(cp.get("unaccounted_s", 0), 2), round(cp.get("unaccounted_pct", 0), 1), None])
    return {
        "headline": {k: data.get(k) for k in ("stored", "committed_total", "elapsed_s", "docs_per_s", "batches", "embedded_docs",
                                               "journal_reused_docs", "fts5_indexed_docs", "cancelled") if k in data},
        "tables": [_table("critical_path", "Main-thread critical path", ["stage", "seconds", "wall %", "ms/batch"], rows)],
    }


def _summarize_generic(data: Any) -> dict:
    headline = {k: round(v, 6) for k, v in list(flatten_numbers(data, "", 2).items())[:60]}
    tables = []
    if isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                cols = []
                for item in value[:50]:
                    for k, v in item.items():
                        if isinstance(v, (str, bool)) or _is_number(v):
                            if k not in cols and len(cols) < 14:
                                cols.append(k)
                tables.append(_table(key, key, cols, [[i.get(c) for c in cols] for i in value if isinstance(i, dict)]))
                if len(tables) >= 4:
                    break
    return {"headline": headline, "tables": tables}


_SUMMARIZERS = {
    "benchmark": _summarize_benchmark, "ranking": _summarize_ranking, "ingest_report": _summarize_ingest_report,
}


def summarize(path, *, max_bytes: int = MAX_BYTES) -> dict:
    data = load_json(path, max_bytes=max_bytes)
    kind = detect_kind(data)
    p = Path(path)
    summary = _SUMMARIZERS.get(kind, _summarize_generic)(data)
    summary.update({
        "path": str(p), "name": p.name, "kind": kind, "size": p.stat().st_size, "mtime": p.stat().st_mtime,
        "keys": list(data.keys())[:40] if isinstance(data, dict) else [],
    })
    if isinstance(data, dict):
        meta = {k: v for k, v in data.items() if isinstance(v, (str, int, float, bool)) and k not in summary["headline"]}
        summary["meta"] = dict(list(meta.items())[:30])
    return summary


# ----------------------------------------------------------------------
# comparison (regression check)
# ----------------------------------------------------------------------

def compare(path_a, path_b, *, tolerance: float = 0.0) -> dict:
    """Metric-by-metric diff of two result files. ``delta = b - a``."""
    a, b = summarize(path_a), summarize(path_b)
    rows = []
    for name in sorted(set(a["headline"]) | set(b["headline"])):
        va, vb = a["headline"].get(name), b["headline"].get(name)
        if _is_number(va) and _is_number(vb):
            delta = vb - va
            rows.append({"metric": name, "a": va, "b": vb, "delta": round(delta, 6),
                         "pct": round(delta / va * 100, 3) if va else None,
                         "regressed": delta < -abs(tolerance)})
        else:
            rows.append({"metric": name, "a": va, "b": vb, "delta": None, "pct": None, "regressed": False})
    return {"a": a["name"], "b": b["name"], "kind_a": a["kind"], "kind_b": b["kind"], "rows": rows,
            "regressions": [r["metric"] for r in rows if r["regressed"]]}


__all__ = ["discover", "summarize", "compare", "detect_kind", "flatten_numbers", "load_json", "ResultError"]
