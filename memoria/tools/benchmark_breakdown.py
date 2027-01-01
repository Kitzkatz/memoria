"""
Break a LongMemEval result file down by question type.

    python -m tools.benchmark_breakdown benchmark_output/results/longmemeval_X.json
    python -m tools.benchmark_breakdown RESULT.json --k 1,5 --json breakdown.json

For each question type it reports:

  * Recall@k (session and turn level) and how much that type drags the
    overall average (drag = (overall - type) * share_of_queries).
  * Which retriever put the top hit in place. Attribution comes from the
    per-query ``source_diagnostics`` block (faiss / bm25 / graph / phrase /
    attribute / temporal, plus the fusion layer's internal per-source
    ranks). "Won" means primary_source (best rank); "sole" means it was
    the only source that ranked the hit at all.
  * Per-source latency (mean execution/wall ms) and a latency-vs-value
    table: a source that costs a large share of retrieval time but is
    rarely the one that placed a correct top hit "mostly adds latency".

Records without source_diagnostics (older runs) are still counted for
recall; attribution and timing columns simply show n/a for them.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

def _metric(record: Dict[str, Any], mode: str, kind: str, k: int) -> Optional[float]:
    block = ((record.get("metrics") or {}).get(mode) or {}).get(kind) or {}
    for key in (str(k), k):
        if key in block:
            value = block[key]
            return 1.0 if value is True else 0.0 if value is False else float(value)
    return None


def _source_diag(record: Dict[str, Any]) -> Dict[str, Any]:
    return (record.get("diagnostics") or {}).get("source_diagnostics") or {}


def _flatten_timings(diag: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    """{'faiss': {'execution_ms':..,'wall_ms':..}, 'fusion.faiss': {...}}"""
    out: Dict[str, Dict[str, float]] = {}

    for source, entry in (diag.get("timings_ms") or {}).items():
        out[source] = {
            "execution_ms": float(entry.get("execution_ms") or 0.0),
            "wall_ms": float(entry.get("wall_ms") or 0.0),
        }

    for fuser, parts in (diag.get("sub_timings_ms") or {}).items():
        for name, ms in (parts or {}).items():
            if name == "total":
                continue
            out[f"{fuser}.{name}"] = {
                "execution_ms": float(ms or 0.0),
                "wall_ms": float(ms or 0.0),
            }

    return out


def _mean(values: Sequence[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


# ----------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------

def analyze(
    records: Iterable[Dict[str, Any]],
    k_values: Sequence[int] = (1, 5),
    modes: Sequence[str] = ("session", "turn"),
) -> Dict[str, Any]:
    records = list(records)
    evaluable = [
        r for r in records
        if not r.get("abstention") and r.get("metrics")
    ]

    by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for record in evaluable:
        by_type[str(record.get("question_type") or "unknown")].append(record)

    total = len(evaluable)

    def recall_table(group: List[Dict[str, Any]]) -> Dict[str, Dict[str, Optional[float]]]:
        table: Dict[str, Dict[str, Optional[float]]] = {}
        for mode in modes:
            row = {}
            for k in k_values:
                values = [
                    v for v in (_metric(r, mode, "recall_any", k) for r in group)
                    if v is not None
                ]
                row[f"R@{k}"] = _mean(values)
            table[mode] = row
        return table

    overall = recall_table(evaluable)

    types: Dict[str, Any] = {}
    for qtype, group in sorted(by_type.items()):
        table = recall_table(group)
        share = len(group) / total if total else 0.0

        drag: Dict[str, Dict[str, Optional[float]]] = {}
        for mode in modes:
            drag[mode] = {}
            for k in k_values:
                key = f"R@{k}"
                mine, base = table[mode][key], overall[mode][key]
                drag[mode][key] = (
                    (base - mine) * share
                    if mine is not None and base is not None else None
                )

        types[qtype] = {
            "n": len(group),
            "share": share,
            "recall": table,
            "drag": drag,
            "attribution": _attribution(group, k_values[0]),
            "latency_ms": _latency(group),
        }

    return {
        "queries": total,
        "abstentions_excluded": sum(1 for r in records if r.get("abstention")),
        "k_values": list(k_values),
        "overall": overall,
        "by_question_type": types,
        "attribution": _attribution(evaluable, k_values[0]),
        "latency_ms": _latency(evaluable),
        "latency_vs_value": _latency_vs_value(evaluable, k_values[0]),
        "fuser_overhead_ms": _overhead(evaluable),
    }


def _attribution(group: List[Dict[str, Any]], k: int) -> Dict[str, Any]:
    """Who placed the top hit; split by whether that hit was correct @k."""
    with_diag = [r for r in group if _source_diag(r).get("top_hit")]

    won = Counter()
    won_correct = Counter()
    sole = Counter()
    placed = Counter()

    for record in with_diag:
        top = _source_diag(record)["top_hit"]
        primary = top.get("primary_source")
        sources = top.get("placed_by") or []
        correct = (
            _metric(record, "session", "recall_any", k) == 1.0
            or _metric(record, "turn", "recall_any", k) == 1.0
        )

        if primary:
            won[primary] += 1
            if correct:
                won_correct[primary] += 1
        if len(sources) == 1:
            sole[sources[0]] += 1
        for name in sources:
            placed[name] += 1

    return {
        "queries_with_diagnostics": len(with_diag),
        "won": dict(won),
        "won_and_correct_at_1": dict(won_correct),
        "sole_source": dict(sole),
        "placed_by_any": dict(placed),
    }


def _latency(group: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    execution: Dict[str, List[float]] = defaultdict(list)
    wall: Dict[str, List[float]] = defaultdict(list)

    for record in group:
        for name, entry in _flatten_timings(_source_diag(record)).items():
            execution[name].append(entry["execution_ms"])
            wall[name].append(entry["wall_ms"])

    return {
        name: {
            "mean_execution_ms": round(_mean(execution[name]) or 0.0, 3),
            "mean_wall_ms": round(_mean(wall[name]) or 0.0, 3),
            "queries": len(execution[name]),
        }
        for name in sorted(execution)
    }


_FUSERS = ("fusion", "hydra", "fts5_fusion", "fts5_hydra", "dual_pass")
_RETRIEVERS = ("faiss", "bm25", "fts5", "graph", "phrase", "attribute", "temporal")


def _retriever_costs(record: Dict[str, Any]) -> Dict[str, Any]:
    """Split one query's timings into retriever cost vs fuser overhead.

    A fuser (fusion / hydra) is not a retriever: it never "places" a hit,
    the faiss / bm25 / graph heads inside it do. So its internal per-head
    timings count as retriever cost, and what is left (fuse, second_pass)
    is reported as overhead, never judged against top-hit wins.
    """
    diag = _source_diag(record)
    retrievers: Dict[str, float] = {}
    overhead: Dict[str, float] = {}

    for source, entry in (diag.get("timings_ms") or {}).items():
        if source in _FUSERS:
            continue
        retrievers[source] = retrievers.get(source, 0.0) + float(entry.get("execution_ms") or 0.0)

    for fuser, parts in (diag.get("sub_timings_ms") or {}).items():
        for name, ms in (parts or {}).items():
            if name == "total":
                continue
            if name in _RETRIEVERS:
                retrievers[name] = retrievers.get(name, 0.0) + float(ms or 0.0)
            else:
                key = f"{fuser}.{name}"
                overhead[key] = overhead.get(key, 0.0) + float(ms or 0.0)

    return {"retrievers": retrievers, "overhead": overhead}


def _latency_vs_value(group: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
    """Per-retriever latency share vs share of correct top hits it placed."""
    sums: Dict[str, float] = defaultdict(float)
    counts: Counter = Counter()

    for record in group:
        for name, ms in _retriever_costs(record)["retrievers"].items():
            sums[name] += ms
            counts[name] += 1

    means = {name: sums[name] / counts[name] for name in sums}
    total_ms = sum(means.values())

    attribution = _attribution(group, k)
    total_wins = sum(attribution["won_and_correct_at_1"].values())

    rows = []
    for name, mean_ms in means.items():
        latency_share = mean_ms / total_ms if total_ms else 0.0
        win_share = (
            attribution["won_and_correct_at_1"].get(name, 0) / total_wins
            if total_wins else 0.0
        )
        rows.append(
            {
                "source": name,
                "mean_execution_ms": round(mean_ms, 3),
                "latency_share": round(latency_share, 4),
                "correct_top_hit_share": round(win_share, 4),
                "mostly_adds_latency": bool(
                    total_wins and latency_share >= 0.2 and win_share < latency_share / 2
                ),
            }
        )

    rows.sort(key=lambda r: -r["latency_share"])
    return rows


def _overhead(group: List[Dict[str, Any]]) -> Dict[str, float]:
    sums: Dict[str, float] = defaultdict(float)
    counts: Counter = Counter()
    for record in group:
        for name, ms in _retriever_costs(record)["overhead"].items():
            sums[name] += ms
            counts[name] += 1
    return {name: round(sums[name] / counts[name], 3) for name in sorted(sums)}


# ----------------------------------------------------------------------
# presentation
# ----------------------------------------------------------------------

def _pct(value: Optional[float]) -> str:
    return "  n/a" if value is None else f"{value * 100:5.1f}"


def format_report(analysis: Dict[str, Any]) -> str:
    ks = analysis["k_values"]
    lines: List[str] = []

    lines.append(f"Queries evaluated: {analysis['queries']}")
    lines.append("")

    header = f"{'question type':<28}{'n':>5}" + "".join(
        f"  {mode[:1].upper()}-R@{k:<2}" for mode in analysis["overall"] for k in ks
    ) + "".join(f"  drag@{k}" for k in ks)
    lines.append(header)
    lines.append("-" * len(header))

    for qtype, info in analysis["by_question_type"].items():
        row = f"{qtype:<28}{info['n']:>5}"
        for mode in analysis["overall"]:
            for k in ks:
                row += f"  {_pct(info['recall'][mode][f'R@{k}']):>6}"
        first_mode = next(iter(analysis["overall"]))
        for k in ks:
            drag = info["drag"][first_mode][f"R@{k}"]
            row += f"  {'n/a' if drag is None else format(drag * 100, '+.2f'):>6}"
        lines.append(row)

    row = f"{'OVERALL':<28}{analysis['queries']:>5}"
    for mode in analysis["overall"]:
        for k in ks:
            row += f"  {_pct(analysis['overall'][mode][f'R@{k}']):>6}"
    lines.append(row)
    lines.append("")
    lines.append("(S-/T- = session/turn recall_any; drag = points the type costs the session average)")

    attribution = analysis["attribution"]
    lines.append("")
    lines.append(
        f"Top-hit attribution ({attribution['queries_with_diagnostics']} queries with source diagnostics)"
    )

    if attribution["queries_with_diagnostics"]:
        sources = sorted(attribution["placed_by_any"])
        lines.append(f"  {'source':<12}{'won':>6}{'won+correct':>13}{'sole':>6}{'ranked hit':>12}")
        for name in sources:
            lines.append(
                f"  {name:<12}{attribution['won'].get(name, 0):>6}"
                f"{attribution['won_and_correct_at_1'].get(name, 0):>13}"
                f"{attribution['sole_source'].get(name, 0):>6}"
                f"{attribution['placed_by_any'].get(name, 0):>12}"
            )
    else:
        lines.append("  n/a (run with SOURCE_DIAGNOSTICS_ENABLED = true)")

    if analysis["latency_vs_value"]:
        lines.append("")
        lines.append("Latency vs value (mean per query)")
        lines.append(f"  {'source':<12}{'exec ms':>9}{'latency %':>11}{'correct-top %':>15}  flag")
        for row in analysis["latency_vs_value"]:
            flag = "mostly adds latency" if row["mostly_adds_latency"] else ""
            lines.append(
                f"  {row['source']:<12}{row['mean_execution_ms']:>9.2f}"
                f"{row['latency_share'] * 100:>11.1f}{row['correct_top_hit_share'] * 100:>15.1f}  {flag}"
            )

    if analysis.get("fuser_overhead_ms"):
        lines.append("")
        lines.append("Fuser overhead (mean ms per query, not judged against wins)")
        for name, ms in analysis["fuser_overhead_ms"].items():
            lines.append(f"  {name:<20}{ms:>9.2f}")

    return "\n".join(lines)


def load_records(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload["records"] if isinstance(payload, dict) else payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", help="LongMemEval result JSON (with 'records')")
    parser.add_argument("--k", default="1,5", help="comma-separated k values")
    parser.add_argument("--json", dest="json_out", help="also write the analysis here")
    args = parser.parse_args(argv)

    k_values = [int(k) for k in args.k.split(",") if k.strip()]
    records = load_records(args.results)
    analysis = analyze(records, k_values)

    print(format_report(analysis))

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(analysis, handle, indent=2)

    return 0


if __name__ == "__main__":
    sys.exit(main())
