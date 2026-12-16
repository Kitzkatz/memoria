"""
Corpus diagnostics over the current Memoria database.

    python -m tools.db_diagnostics                    # uses settings.DB_PATH
    python -m tools.db_diagnostics --db path/to.db --json report.json

Read-only. Four analyses, all built on the same primitives the temporal
worker uses (retrieval.distribution_metrics, blackboard.temporal_analytics):

  1. Near-duplicates   Dice coefficient over token sets. Candidate pairs
                       come from rare shared terms (never an O(N^2) scan);
                       pairs >= --dice are merged into duplicate clusters.
  2. Atypicality       KL(memory unigram LM || corpus LM). High = unusual
                       vocabulary (outliers, noise, very specific facts);
                       low = boilerplate. Also per memory_type vs corpus.
  3. Timeline          KL of the creation-time histogram vs uniform,
                       burstiness (Goh–Barabási), and hierarchical-
                       clustering bursts over the whole timeline.
  4. Vocabulary drift  Jensen–Shannon divergence between the earlier and
                       later half of the timeline.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence

from blackboard.temporal_analytics import (
    burstiness,
    detect_bursts,
    histogram,
    histogram_kl_vs_uniform,
    temporal_confidence,
    to_epoch,
)
from retrieval.distribution_metrics import (
    dice_coefficient,
    js_divergence,
    kl_divergence,
    term_distribution,
)


# ----------------------------------------------------------------------
# Row loading
# ----------------------------------------------------------------------

def load_rows(db_path: str) -> List[Dict[str, Any]]:
    """Read live (non-tombstoned) memories straight from SQLite."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT id, memory_type, tokens, created_at, normalized_text "
            "FROM memories WHERE tombstone = 0"
        ).fetchall()
    finally:
        conn.close()

    out = []
    for row in rows:
        tokens = row["tokens"]
        if isinstance(tokens, str):
            try:
                tokens = json.loads(tokens)
            except ValueError:
                tokens = (row["normalized_text"] or "").split()
        out.append(
            {
                "id": row["id"],
                "memory_type": row["memory_type"] or "general",
                "tokens": tokens or [],
                "created_at": row["created_at"],
            }
        )
    return out


# ----------------------------------------------------------------------
# 1. Near-duplicates (Dice)
# ----------------------------------------------------------------------

def near_duplicates(
    rows: Sequence[Dict[str, Any]],
    threshold: float = 0.8,
    max_df: int = 50,
    min_shared: int = 3,
    max_clusters: int = 20,
) -> Dict[str, Any]:
    token_sets = {r["id"]: set(r["tokens"]) for r in rows if r["tokens"]}

    postings: Dict[str, List[int]] = defaultdict(list)
    for mem_id, tokens in token_sets.items():
        for token in tokens:
            postings[token].append(mem_id)

    shared: Counter = Counter()
    for ids in postings.values():
        if len(ids) < 2 or len(ids) > max_df:
            continue
        ordered = sorted(ids)
        for i, a in enumerate(ordered):
            for b in ordered[i + 1:]:
                shared[(a, b)] += 1

    parent: Dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pairs = []
    for (a, b), count in shared.items():
        if count < min_shared:
            continue
        score = dice_coefficient(token_sets[a], token_sets[b])
        if score >= threshold:
            pairs.append((a, b, score))
            parent[find(a)] = find(b)

    clusters: Dict[int, List[int]] = defaultdict(list)
    for a, b, _ in pairs:
        for member in (a, b):
            if member not in clusters[find(member)]:
                clusters[find(member)].append(member)

    scores_by_root: Dict[int, List[float]] = defaultdict(list)
    for a, _, score in pairs:
        scores_by_root[find(a)].append(score)

    ranked = sorted(clusters.items(), key=lambda kv: (-len(kv[1]), kv[0]))

    return {
        "threshold": threshold,
        "duplicate_pairs": len(pairs),
        "clusters": len(clusters),
        "memories_in_clusters": sum(len(m) for m in clusters.values()),
        "top_clusters": [
            {
                "size": len(members),
                "ids": sorted(members)[:10],
                "mean_dice": round(
                    sum(scores_by_root[root]) / len(scores_by_root[root]), 4
                ),
            }
            for root, members in ranked[:max_clusters]
        ],
    }


# ----------------------------------------------------------------------
# 2. Atypicality (KL)
# ----------------------------------------------------------------------

def atypicality(
    rows: Sequence[Dict[str, Any]],
    top_n: int = 10,
    min_tokens: int = 5,
) -> Dict[str, Any]:
    corpus_counts: Counter = Counter()
    for row in rows:
        corpus_counts.update(row["tokens"])

    total = sum(corpus_counts.values())
    if not total:
        return {"corpus_tokens": 0, "most_atypical": [], "most_generic": [], "by_type": {}}

    corpus = {t: c / total for t, c in corpus_counts.items()}

    scored = []
    for row in rows:
        if len(row["tokens"]) < min_tokens:
            continue
        scored.append(
            (kl_divergence(term_distribution(row["tokens"]), corpus), row["id"])
        )

    scored.sort(key=lambda item: (-item[0], item[1]))

    type_counts: Dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        type_counts[row["memory_type"]].update(row["tokens"])

    by_type = {}
    for mem_type, counts in sorted(type_counts.items()):
        n = sum(counts.values())
        by_type[mem_type] = {
            "tokens": n,
            "kl_vs_corpus": round(
                kl_divergence({t: c / n for t, c in counts.items()}, corpus), 4
            ),
        }

    return {
        "corpus_tokens": total,
        "vocabulary": len(corpus_counts),
        "mean_kl": round(sum(s for s, _ in scored) / len(scored), 4) if scored else 0.0,
        "most_atypical": [
            {"id": mem_id, "kl": round(score, 4)} for score, mem_id in scored[:top_n]
        ],
        "most_generic": [
            {"id": mem_id, "kl": round(score, 4)}
            for score, mem_id in sorted(scored, key=lambda item: (item[0], item[1]))[:top_n]
        ],
        "by_type": by_type,
    }


# ----------------------------------------------------------------------
# 3 + 4. Timeline and drift
# ----------------------------------------------------------------------

def timeline(
    rows: Sequence[Dict[str, Any]],
    bins: int = 24,
    linkage: str = "single",
) -> Dict[str, Any]:
    stamped = [
        (epoch, row)
        for row in rows
        for epoch in [to_epoch(row.get("created_at"))]
        if epoch is not None
    ]

    if len(stamped) < 3:
        return {"memories_with_time": len(stamped)}

    stamped.sort(key=lambda item: item[0])
    epochs = [e for e, _ in stamped]

    counts = histogram(epochs, bins=bins)
    bursts = detect_bursts(epochs, linkage=linkage)

    half = len(stamped) // 2
    early = Counter(t for _, r in stamped[:half] for t in r["tokens"])
    late = Counter(t for _, r in stamped[half:] for t in r["tokens"])

    def dist(counter: Counter) -> Dict[str, float]:
        n = sum(counter.values())
        return {t: c / n for t, c in counter.items()} if n else {}

    return {
        "memories_with_time": len(stamped),
        "span_seconds": epochs[-1] - epochs[0],
        "time_kl_vs_uniform_nats": round(histogram_kl_vs_uniform(counts), 4),
        "temporal_concentration": round(temporal_confidence(counts), 4),
        "burstiness": round(burstiness(epochs), 4),
        "bursts": {
            "linkage": bursts["linkage"],
            "cut_height_s": bursts["cut_height"],
            "count": len(bursts["bursts"]),
            "top": [
                {
                    "start": b["start"],
                    "end": b["end"],
                    "size": b["size"],
                    "ratio": round(b["ratio"], 2),
                    "strength": round(b["strength"], 3),
                }
                for b in bursts["bursts"][:10]
            ],
        },
        "vocabulary_drift_js_nats": round(js_divergence(dist(early), dist(late)), 4),
    }


# ----------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------

def analyze_rows(
    rows: Sequence[Dict[str, Any]],
    dice_threshold: float = 0.8,
    linkage: str = "single",
) -> Dict[str, Any]:
    return {
        "memories": len(rows),
        "near_duplicates": near_duplicates(rows, threshold=dice_threshold),
        "atypicality": atypicality(rows),
        "timeline": timeline(rows, linkage=linkage),
    }


def format_report(report: Dict[str, Any]) -> str:
    dup = report["near_duplicates"]
    aty = report["atypicality"]
    tl = report["timeline"]

    lines = [f"Memories: {report['memories']}", ""]

    lines.append(
        f"Near-duplicates (Dice >= {dup['threshold']}): "
        f"{dup['duplicate_pairs']} pairs, {dup['clusters']} clusters, "
        f"{dup['memories_in_clusters']} memories involved"
    )
    for cluster in dup["top_clusters"][:5]:
        lines.append(
            f"  size={cluster['size']:<4} mean_dice={cluster['mean_dice']:.3f} ids={cluster['ids']}"
        )

    lines.append("")
    lines.append(
        f"Atypicality (KL vs corpus): mean={aty.get('mean_kl', 0)}  vocab={aty.get('vocabulary', 0)}"
    )
    for item in aty.get("most_atypical", [])[:5]:
        lines.append(f"  atypical  id={item['id']:<8} kl={item['kl']}")
    for mem_type, info in aty.get("by_type", {}).items():
        lines.append(f"  type {mem_type:<12} kl={info['kl_vs_corpus']}")

    lines.append("")
    if tl.get("memories_with_time", 0) >= 3:
        lines.append(
            f"Timeline: KL vs uniform={tl['time_kl_vs_uniform_nats']} nats, "
            f"burstiness={tl['burstiness']}, drift JS={tl['vocabulary_drift_js_nats']}"
        )
        lines.append(
            f"  bursts: {tl['bursts']['count']} (linkage={tl['bursts']['linkage']})"
        )
        for burst in tl["bursts"]["top"][:5]:
            lines.append(
                f"    size={burst['size']:<5} ratio={burst['ratio']:<8} strength={burst['strength']}"
            )
    else:
        lines.append("Timeline: not enough timestamped memories")

    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--db", help="SQLite path (default: settings.DB_PATH)")
    parser.add_argument("--dice", type=float, default=0.8, help="near-duplicate threshold")
    parser.add_argument("--linkage", default="single", choices=["single", "average", "complete"])
    parser.add_argument("--json", dest="json_out", help="also write the report here")
    args = parser.parse_args(argv)

    db_path = args.db
    if not db_path:
        from cache.config import settings
        db_path = settings.DB_PATH

    rows = load_rows(db_path)
    report = analyze_rows(rows, args.dice, args.linkage)

    print(format_report(report))

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)

    return 0


if __name__ == "__main__":
    sys.exit(main())
