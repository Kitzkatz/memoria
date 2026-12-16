"""Benchmark-independent ranked-retrieval evaluation helpers.

Topic and judgment loading, rank metrics (nDCG, MRR, precision, recall, MAP),
ranked-run serialization, and qrels/corpus consistency checks.  Nothing here
depends on a particular dataset or adapter; standard library only (``db`` is
only touched by :func:`validate_qrels_against_source_ledger`, which takes the
connection as an argument).

Formats
    topics   ``qid<TAB>query`` per line
    qrels    ``qid 0 docid grade`` (four columns) or ``qid docid grade``
    run      ``qid Q0 docid rank score run_name`` per line (six columns)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import List, Mapping, Sequence, Tuple


# --------------------------------------------------
# Topics and judgments
# --------------------------------------------------

def load_queries_tsv(path):
    """Load TSV topics (qid<TAB>query), rejecting malformed rows and duplicate IDs."""
    queries = []
    seen = set()
    with open(path, "r", encoding="utf-8-sig", errors="strict") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
                raise ValueError(f"Malformed query TSV row at {path}:{line_number}")
            qid, query = parts[0].strip(), parts[1].strip()
            if qid in seen:
                raise ValueError(f"Duplicate query ID {qid!r} at {path}:{line_number}")
            seen.add(qid)
            queries.append((qid, query))
    if not queries:
        raise ValueError(f"No queries loaded from {path}")
    return queries


def load_qrels_tsv(path):
    """Load qrels: four columns (qid 0 docid grade) or three (qid docid grade).

    Duplicate judgments keep the highest grade. Blank lines and ``#`` comments are skipped.
    """
    qrels = {}
    with open(path, "r", encoding="utf-8-sig", errors="strict") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 4:
                qid, did, relevance = parts[0], parts[2], parts[3]
                if parts[1] != "0":
                    raise ValueError(f"Unexpected qrels iteration column {parts[1]!r} at {path}:{line_number}")
            elif len(parts) == 3:
                qid, did, relevance = parts
            else:
                raise ValueError(f"Malformed qrels row at {path}:{line_number}")
            try:
                rel = int(relevance)
            except ValueError as exc:
                raise ValueError(f"Non-integer qrels grade at {path}:{line_number}: {relevance!r}") from exc
            if rel < 0:
                raise ValueError(f"Negative qrels grade at {path}:{line_number}")
            judgments = qrels.setdefault(qid, {})
            judgments[did] = max(rel, judgments.get(did, rel))
    if not qrels:
        raise ValueError(f"No qrels loaded from {path}")
    return qrels


def validate_eval_inputs(queries: Sequence[Tuple[str, str]], qrels: Mapping[str, Mapping[str, int]]) -> None:
    """Fail loudly when topics and qrels do not describe the same query set."""
    query_ids = {qid for qid, _ in queries}
    qrel_ids = set(qrels)
    if not (query_ids & qrel_ids):
        raise RuntimeError("Topics and qrels have no overlapping query IDs.")
    extra_qrels = sorted(qrel_ids - query_ids)
    if extra_qrels:
        raise RuntimeError(
            f"Qrels contain {len(extra_qrels):,} query IDs absent from topics; "
            f"examples: {extra_qrels[:10]}."
        )


def validate_qrels_against_source_ledger(db, ledger_dataset_id, qrels, batch_size=900):
    """Ensure every judged document ID exists in this prepared corpus ledger."""
    doc_ids = sorted({str(doc_id) for judgments in qrels.values() for doc_id in judgments})
    missing = []
    with db.lock:
        for start in range(0, len(doc_ids), batch_size):
            batch = doc_ids[start:start + batch_size]
            if not batch:
                continue
            placeholders = ",".join("?" for _ in batch)
            rows = db.conn.execute(
                f"""SELECT source_id FROM ingestion_documents
                    WHERE dataset_id=? AND source_id IN ({placeholders})""",
                [ledger_dataset_id] + batch,
            ).fetchall()
            found = {str(row[0] if not hasattr(row, "keys") else row["source_id"]) for row in rows}
            missing.extend(doc_id for doc_id in batch if doc_id not in found)
    if missing:
        raise RuntimeError(
            f"Qrels/corpus ID mismatch: {len(missing):,} judged document IDs are absent "
            f"from the prepared source ledger. Examples: {missing[:20]}. "
            "Do not trust scores from this corpus/qrels combination."
        )
    return len(doc_ids)


# --------------------------------------------------
# Metrics
# --------------------------------------------------

def _dcg(rels):
    total = 0.0

    for rank, rel in enumerate(rels, start=1):
        rel = max(0.0, float(rel))
        gain = (2 ** rel) - 1
        total += gain / math.log2(rank + 1)

    return total


def ndcg_at_k(ranked, qrels, k):
    if not qrels:
        return 0.0

    top = ranked[:k]
    rels = [qrels.get(d, 0) for d in top]
    ideal = sorted(
        (rel for rel in qrels.values() if rel > 0),
        reverse=True,
    )[:k]

    d = _dcg(rels)
    i = _dcg(ideal)

    return d / i if i > 0 else 0.0


def reciprocal_rank(ranked, qrels, relevance_threshold=1):
    for r, d in enumerate(ranked, start=1):
        if qrels.get(d, 0) >= relevance_threshold:
            return 1.0 / r

    return 0.0


def precision_at_k(ranked, qrels, k, relevance_threshold=1):
    top = ranked[:k]

    if not top:
        return 0.0

    hits = sum(1 for d in top if qrels.get(d, 0) >= relevance_threshold)

    return hits / k


def recall_at_k(ranked, qrels, k, relevance_threshold=1):
    relevant = {
        doc_id for doc_id, relevance in qrels.items()
        if relevance >= relevance_threshold
    }
    if not relevant:
        return 0.0

    top = set(ranked[:k])
    return len(top & relevant) / len(relevant)


def average_precision(ranked, qrels, relevance_threshold=1):
    relevant = {
        doc_id for doc_id, relevance in qrels.items()
        if relevance >= relevance_threshold
    }
    if not relevant:
        return 0.0

    hits = 0
    total = 0.0
    seen = set()

    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant and doc_id not in seen:
            seen.add(doc_id)
            hits += 1
            total += hits / rank

    return total / len(relevant)


def reciprocal_rank_at_k(ranked, qrels, k=10, relevance_threshold=1):
    """MRR@k: reciprocal rank of the first positively judged document."""
    relevant = {
        doc_id for doc_id, relevance in qrels.items()
        if relevance >= relevance_threshold
    }
    if not relevant:
        return 0.0

    for rank, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


# --------------------------------------------------
# Ranked-run serialization
# --------------------------------------------------

DEFAULT_RUN_NAME = "memoria"


def format_run_line(qid, doc_id, rank: int, run_name: str = DEFAULT_RUN_NAME) -> str:
    """One ranked-run row. Scores are ``1/rank`` so they are strictly descending
    and preserve Memoria's ranked order exactly (ties cannot reorder it)."""
    return f"{qid} Q0 {doc_id} {rank} {1.0 / rank:.12g} {run_name}"


def run_lines(ranked_by_query: Mapping[str, Sequence[str]], run_name: str = DEFAULT_RUN_NAME,
              depth: int = 100) -> List[str]:
    """Ranked-run rows for every query, truncated to ``depth`` documents each."""
    if depth < 1:
        raise ValueError("depth must be >= 1")
    lines: List[str] = []
    for qid, ranked in ranked_by_query.items():
        for rank, doc_id in enumerate(ranked[:depth], start=1):
            lines.append(format_run_line(qid, doc_id, rank, run_name))
    return lines


def write_run_file(path, ranked_by_query: Mapping[str, Sequence[str]], run_name: str = DEFAULT_RUN_NAME,
                   depth: int = 100) -> int:
    """Atomically write a ranked-run file; returns the number of rows written."""
    lines = run_lines(ranked_by_query, run_name, depth)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    tmp.replace(path)
    return len(lines)


__all__ = [
    "load_queries_tsv", "load_qrels_tsv", "validate_eval_inputs",
    "validate_qrels_against_source_ledger",
    "ndcg_at_k", "reciprocal_rank", "reciprocal_rank_at_k", "precision_at_k",
    "recall_at_k", "average_precision",
    "format_run_line", "run_lines", "write_run_file", "DEFAULT_RUN_NAME",
]
