#!/usr/bin/env python3
"""CUAD retrieval benchmark adapter with contract-local indexes and resumable question results.

CUAD questions retain their paragraph-level gold annotations, but retrieval
searches the complete source contract. Only contracts referenced by the
selected evaluation questions are prepared. No question can search another
contract's database or index. One Memoria runtime/embedder is reused while
contract-local SQLite and retrieval indexes are switched between contracts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
import os
import pickle
from cache.pickle_integrity import verify_pickle, write_checksum
import shutil
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent))

from benchmark.worker_modes import (  # noqa: E402
    EXTRA_MODE_NAMES, apply_mode, apply_worker_prerequisites,
    mode_is_sparse_only, mode_requires_bm25, mode_needs_faiss_index,
    mode_requires_dense, refresh_graph,
)

from retrieval.profiles.context import (
    set_active_query_profile,
    reset_active_query_profile,
)

K_VALUES = (1, 3, 5, 10, 20, 30, 50)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_id(*parts: str) -> str:
    payload = "\x1f".join(str(part) for part in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def chunk_context(text: str, *, chunk_chars: int = 900, overlap: int = 150) -> list[dict[str, Any]]:
    """Split long contract context into overlapping, offset-preserving chunks.

    Character windows are deliberately conservative for MiniLM's short input
    limit. Boundaries move backward to whitespace where possible; source text
    is sliced without normalization so CUAD offsets remain meaningful.
    """
    if chunk_chars < 1:
        raise ValueError("chunk_chars must be positive")
    if overlap < 0 or overlap >= chunk_chars:
        raise ValueError("overlap must be non-negative and smaller than chunk_chars")
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_chars, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + int(chunk_chars * 0.75), end)
            if boundary > start:
                end = boundary
        if end <= start:
            end = min(start + chunk_chars, len(text))
        chunks.append({"char_start": start, "char_end": end, "text": text[start:end]})
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def load_cuad(
    path: str | Path, *, strict_spans: bool = True, chunk_chars: int = 900, chunk_overlap: int = 150
) -> dict[str, Any]:
    """Load and validate the native SQuAD-style CUAD JSON wrapper."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)

    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ValueError("CUAD input must be an object containing a top-level 'data' list")

    contracts: list[dict[str, Any]] = []
    questions: list[dict[str, Any]] = []
    seen_question_ids: set[str] = set()
    seen_titles: set[str] = set()
    counts = Counter()
    paragraph_records: list[dict[str, Any]] = []
    chunk_records: list[dict[str, Any]] = []

    for contract_index, contract in enumerate(payload["data"]):
        if not isinstance(contract, dict):
            raise ValueError(f"data[{contract_index}] must be an object")
        title = contract.get("title")
        if not isinstance(title, str) or not title.strip():
            raise ValueError(f"data[{contract_index}].title must be a non-empty string")
        if title in seen_titles:
            raise ValueError(f"Duplicate CUAD contract title: {title}")
        seen_titles.add(title)
        paragraphs = contract.get("paragraphs")
        if not isinstance(paragraphs, list):
            raise ValueError(f"Contract {title!r} has no paragraphs list")

        contract_id = stable_id("cuad-contract", title)
        contract_record = {
            "contract_id": contract_id,
            "title": title,
            "contract_index": contract_index,
            "paragraph_ids": [],
        }
        contracts.append(contract_record)

        for paragraph_index, paragraph in enumerate(paragraphs):
            if not isinstance(paragraph, dict):
                raise ValueError(f"{title}: paragraphs[{paragraph_index}] must be an object")
            context = paragraph.get("context")
            qas = paragraph.get("qas")
            if not isinstance(context, str):
                raise ValueError(f"{title}: paragraphs[{paragraph_index}].context must be text")
            if not isinstance(qas, list):
                raise ValueError(f"{title}: paragraphs[{paragraph_index}].qas must be a list")

            paragraph_id = stable_id(
                "cuad-paragraph", title, str(paragraph_index), hashlib.sha256(context.encode("utf-8")).hexdigest()
            )
            qids: list[str] = []
            paragraph_chunks = chunk_context(
                context, chunk_chars=chunk_chars, overlap=chunk_overlap
            )
            chunk_ids: list[str] = []
            for chunk_index, chunk in enumerate(paragraph_chunks):
                chunk_id = stable_id(
                    "cuad-chunk", paragraph_id, str(chunk["char_start"]), str(chunk["char_end"])
                )
                chunk_ids.append(chunk_id)
                chunk_records.append({
                    "chunk_id": chunk_id,
                    "paragraph_id": paragraph_id,
                    "contract_id": contract_id,
                    "contract_title": title,
                    "paragraph_index": paragraph_index,
                    "chunk_index": chunk_index,
                    "char_start": chunk["char_start"],
                    "char_end": chunk["char_end"],
                    "text": chunk["text"],
                })
            paragraph_record = {
                "paragraph_id": paragraph_id,
                "contract_id": contract_id,
                "contract_title": title,
                "paragraph_index": paragraph_index,
                "text": context,
                "question_ids": qids,
                "chunk_ids": chunk_ids,
            }
            contract_record["paragraph_ids"].append(paragraph_id)

            for qa_index, qa in enumerate(qas):
                if not isinstance(qa, dict):
                    raise ValueError(f"{title}: qas[{qa_index}] must be an object")
                question_id = qa.get("id")
                question_text = qa.get("question")
                impossible = qa.get("is_impossible")
                answers = qa.get("answers")
                if not isinstance(question_id, str) or not question_id:
                    raise ValueError(f"{title}: question id missing at paragraph {paragraph_index}, qa {qa_index}")
                if question_id in seen_question_ids:
                    raise ValueError(f"Duplicate CUAD question id: {question_id}")
                seen_question_ids.add(question_id)
                if not isinstance(question_text, str) or not question_text.strip():
                    raise ValueError(f"{question_id}: question must be non-empty text")
                if not isinstance(impossible, bool):
                    raise ValueError(f"{question_id}: is_impossible must be boolean")
                if not isinstance(answers, list):
                    raise ValueError(f"{question_id}: answers must be a list")
                if impossible and answers:
                    raise ValueError(f"{question_id}: impossible question has answer annotations")
                if not impossible and not answers:
                    raise ValueError(f"{question_id}: answerable question has no answer annotations")

                answer_spans = []
                for answer_index, answer in enumerate(answers):
                    if not isinstance(answer, dict):
                        raise ValueError(f"{question_id}: answer[{answer_index}] must be an object")
                    answer_text = answer.get("text")
                    answer_start = answer.get("answer_start")
                    if not isinstance(answer_text, str) or not answer_text:
                        raise ValueError(f"{question_id}: answer[{answer_index}].text must be non-empty")
                    if isinstance(answer_start, bool) or not isinstance(answer_start, int) or answer_start < 0:
                        raise ValueError(f"{question_id}: answer[{answer_index}].answer_start must be a non-negative integer")
                    answer_end = answer_start + len(answer_text)
                    valid = answer_end <= len(context) and context[answer_start:answer_end] == answer_text
                    counts["answer_spans_checked"] += 1
                    if valid:
                        counts["answer_spans_valid"] += 1
                    else:
                        counts["answer_spans_invalid"] += 1
                        if strict_spans:
                            raise ValueError(
                                f"{question_id}: answer span mismatch at [{answer_start}:{answer_end}]"
                            )
                    answer_spans.append({
                        "text": answer_text,
                        "answer_start": answer_start,
                        "answer_end": answer_end,
                        "valid": valid,
                    })

                qids.append(question_id)
                span_chunk_groups = []
                for span in answer_spans:
                    if not span["valid"]:
                        continue
                    intersecting = [
                        chunk["chunk_id"] for chunk in chunk_records
                        if chunk["paragraph_id"] == paragraph_id
                        and span["answer_start"] < chunk["char_end"]
                        and span["answer_end"] > chunk["char_start"]
                    ]
                    span_chunk_groups.append(intersecting)
                gold_chunk_ids = sorted({chunk_id for group in span_chunk_groups for chunk_id in group})
                questions.append({
                    "question_id": question_id,
                    "question": question_text,
                    "is_impossible": impossible,
                    "answers": answer_spans,
                    "contract_id": contract_id,
                    "contract_title": title,
                    "paragraph_id": paragraph_id,
                    "paragraph_index": paragraph_index,
                    "gold_chunk_ids": gold_chunk_ids,
                    "gold_span_chunk_groups": span_chunk_groups,
                })
                counts["questions"] += 1
                counts["impossible_questions" if impossible else "answerable_questions"] += 1
                counts["answer_objects"] += len(answer_spans)

            counts["paragraphs"] += 1
            paragraph_record["question_ids"] = qids
            paragraph_records.append(paragraph_record)

    counts["chunks"] = len(chunk_records)
    return {
        "contracts": contracts,
        "paragraphs": paragraph_records,
        "chunks": chunk_records,
        "questions": questions,
        "counts": dict(counts),
    }


def build_dataset(
    path: str | Path, *, strict_spans: bool = True, chunk_chars: int = 900, chunk_overlap: int = 150
) -> dict[str, Any]:
    """Public loader; does not mutate or normalize source data."""
    return load_cuad(
        path, strict_spans=strict_spans, chunk_chars=chunk_chars, chunk_overlap=chunk_overlap
    )


def validate_question_corpus_coverage(
    corpus: dict[str, Any], evaluation: dict[str, Any]
) -> None:
    """Ensure every evaluation QA points into the indexed corpus verbatim."""
    corpus_paragraph_ids = {item["paragraph_id"] for item in corpus["paragraphs"]}
    corpus_chunk_ids = {item["chunk_id"] for item in corpus["chunks"]}
    missing_paragraphs = sorted({
        question["paragraph_id"] for question in evaluation["questions"]
        if question["paragraph_id"] not in corpus_paragraph_ids
    })
    if missing_paragraphs:
        raise ValueError(
            f"Evaluation questions reference {len(missing_paragraphs)} paragraphs absent from the corpus file"
        )
    missing_chunks = sorted({
        chunk_id for question in evaluation["questions"]
        for chunk_id in question["gold_chunk_ids"]
        if chunk_id not in corpus_chunk_ids
    })
    if missing_chunks:
        raise ValueError(
            f"Evaluation answer spans map to {len(missing_chunks)} chunks absent from the corpus file; "
            "the corpus and questions files may contain different contract text"
        )


def evaluate_ranked(
    results: list[dict[str, Any]], gold_paragraph_id: str,
    gold_chunk_ids: list[str] | None = None, gold_span_chunk_groups: list[list[str]] | None = None,
) -> dict[str, Any]:
    paragraph_ranks: list[str] = []
    seen_paragraphs: set[str] = set()
    for result in results:
        metadata = result.get("metadata") or {}
        paragraph_id = metadata.get("paragraph_id")
        if paragraph_id and paragraph_id not in seen_paragraphs:
            seen_paragraphs.add(paragraph_id)
            paragraph_ranks.append(paragraph_id)

    def score(ranked: list[str], gold: str) -> dict[str, Any]:
        rank = ranked.index(gold) + 1 if gold in ranked else None
        return {
            "rank": rank,
            "hit_at_k": {str(k): bool(rank is not None and rank <= k) for k in K_VALUES},
            "reciprocal_rank": 1.0 / rank if rank else 0.0,
            "ndcg_at_k": {
                str(k): (1.0 / math.log2(rank + 1)) if rank is not None and rank <= k else 0.0
                for k in K_VALUES
            },
        }

    ranked_chunks = [
        (result.get("metadata") or {}).get("chunk_id") for result in results
        if (result.get("metadata") or {}).get("chunk_id")
    ]
    gold_chunks = set(gold_chunk_ids or [])
    top_chunk_ranks = {chunk_id: index + 1 for index, chunk_id in enumerate(ranked_chunks)}
    chunk_hits = {str(k): bool(gold_chunks.intersection(ranked_chunks[:k])) for k in K_VALUES}
    chunk_recall = {
        str(k): (len(gold_chunks.intersection(ranked_chunks[:k])) / len(gold_chunks) if gold_chunks else None)
        for k in K_VALUES
    }
    span_complete = {}
    for k in K_VALUES:
        retrieved = set(ranked_chunks[:k])
        span_complete[str(k)] = any(set(group).issubset(retrieved) for group in (gold_span_chunk_groups or []) if group)
    first_relevant_rank = min((top_chunk_ranks[item] for item in gold_chunks if item in top_chunk_ranks), default=None)
    return {
        "chunk": {
            "hit_at_k": chunk_hits,
            "recall_at_k": chunk_recall,
            "first_relevant_rank": first_relevant_rank,
            "reciprocal_rank": 1.0 / first_relevant_rank if first_relevant_rank else 0.0,
        },
        "answer_span_complete_at_k": span_complete,
        "paragraph": score(paragraph_ranks, gold_paragraph_id),
    }



def _sentence_spans(text: str) -> list[str]:
    """Return source-faithful sentence-like spans without altering their text.

    Legal prose frequently uses semicolons and enumerations, so this is a
    lightweight candidate proposer, not a trained CUAD span extractor.
    """
    spans = []
    for part in re.split(r"(?<=[.!?])\s+|\n+", text):
        candidate = part.strip()
        if candidate:
            spans.append(candidate)
    return spans


def build_atticus_nbest_predictions(
    records: list[dict[str, Any]], *, max_candidates: int = 50
) -> dict[str, list[dict[str, Any]]]:
    """Create CUAD-compatible n-best span candidates from retrieved passages.

    Candidate confidence is a deterministic rank score, not a calibrated
    probability. Sentence candidates are derived only from retrieved text;
    gold annotations are never consulted during candidate generation.
    """
    if max_candidates < 1:
        raise ValueError("max_candidates must be positive")
    predictions: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        qid = record["question_id"]
        candidates: list[dict[str, Any]] = []
        seen: set[str] = set()
        for retrieved in record.get("candidates", []):
            source_text = retrieved.get("text", "")
            for span in _sentence_spans(source_text):
                if span in seen:
                    continue
                seen.add(span)
                rank = len(candidates) + 1
                # Monotonic ranking confidence accepted by Atticus's n-best
                # interface. This is intentionally not described as calibrated.
                confidence = 1.0 / (1.0 + 0.05 * rank)
                candidates.append({"text": span, "probability": confidence})
                if len(candidates) >= max_candidates:
                    break
            if len(candidates) >= max_candidates:
                break
        predictions[qid] = candidates
    return predictions


def _atticus_get_preds(nbest: dict[str, list[dict[str, Any]]], conf: float) -> dict[str, list[str]]:
    results = {}
    for question_id, items in nbest.items():
        deduplicated: dict[str, float] = {}
        for item in items:
            text = item["text"]
            probability = float(item["probability"])
            if text != "":
                deduplicated[text] = probability
        results[question_id] = [text for text, probability in deduplicated.items() if probability > conf]
    return results


def _atticus_jaccard(gold: str, pred: str) -> float:
    # Faithful to The-Atticus-Project/cuad evaluate.py (IOU_THRESH=0.5).
    for token in (".", ",", ";", ":"):
        gold = gold.replace(token, "")
        pred = pred.replace(token, "")
    gold_words = set(gold.lower().replace("/", " ").split(" "))
    pred_words = set(pred.lower().replace("/", " ").split(" "))
    union = gold_words.union(pred_words)
    return len(gold_words.intersection(pred_words)) / len(union) if union else 0.0


def _atticus_precision_recall(
    gold: dict[str, list[str]], predictions: dict[str, list[str]]
) -> tuple[float, float]:
    tp = fp = fn = 0
    for question_id, answers in gold.items():
        preds = predictions[question_id]
        if not answers:
            fp += len(preds)
            continue
        parties_exception = "Parties" in question_id
        for answer in answers:
            if not answer:
                raise ValueError(f"CUAD gold answer is unexpectedly empty: {question_id}")
            matched = any(
                _atticus_jaccard(answer, pred) >= 0.5
                or (parties_exception and answer in pred)
                for pred in preds
            )
            if matched:
                tp += 1
            else:
                fn += 1
        for pred in preds:
            matched = any(
                _atticus_jaccard(answer, pred) >= 0.5
                or (parties_exception and answer in pred)
                for answer in answers
            )
            if not matched:
                fp += 1
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    return precision, recall


def evaluate_atticus_official_compatible(
    questions: list[dict[str, Any]], nbest: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    """Port Atticus evaluate.py's AUPR and precision-at-recall calculations.

    The official script's confidence sweep and precision-envelope behavior are
    retained. This reports protocol-compatible scoring of this adapter's
    retrieval-derived candidate spans; it is not a claim of trained-QA parity.
    """
    gold = {
        question["question_id"]: [answer["text"] for answer in question["answers"]]
        for question in questions
    }
    if sorted(nbest) != sorted(gold):
        raise ValueError("CUAD n-best prediction IDs do not exactly match evaluation question IDs")

    precisions = [1.0]
    recalls = [0.0]
    confidences = []
    thresholds = [round(value / 100, 2) for value in range(99, 0, -1)] + [0.001, 0.0]
    for confidence in thresholds:
        predicted = _atticus_get_preds(nbest, confidence)
        precision, recall = _atticus_precision_recall(gold, predicted)
        precisions.append(precision)
        recalls.append(recall)
        confidences.append(confidence)

    # Same monotonic precision envelope as process_precisions() in evaluate.py.
    processed = list(precisions)
    reversed_values = list(reversed(processed))
    for index in range(1, len(reversed_values)):
        previous, current = reversed_values[index - 1], reversed_values[index]
        # Preserve Python max() behavior used by the upstream script.
        reversed_values[index] = max(previous, current)
    processed = list(reversed(reversed_values))

    # sklearn.metrics.auc(recall, precision), implemented by trapezoidal rule.
    aupr = 0.0
    for index in range(1, len(recalls)):
        left, right = processed[index - 1], processed[index]
        if math.isnan(left) or math.isnan(right):
            continue
        aupr += (recalls[index] - recalls[index - 1]) * (left + right) / 2.0

    def precision_at_recall(target: float) -> dict[str, Any]:
        # Atticus get_prec_at_recall zips precision/recall/confidence arrays;
        # preserve that exact alignment, including its initial sentinel point.
        for precision, recall, confidence in zip(processed, recalls, confidences):
            if recall >= target:
                return {"precision": 0.0 if math.isnan(precision) else precision, "confidence_threshold": confidence}
        return {"precision": 0.0, "confidence_threshold": None}

    return {
        "aupr": 0.0 if math.isnan(aupr) else aupr,
        "prec_at_80_recall": precision_at_recall(0.8)["precision"],
        "prec_at_80_recall_confidence_threshold": precision_at_recall(0.8)["confidence_threshold"],
        "prec_at_90_recall": precision_at_recall(0.9)["precision"],
        "prec_at_90_recall_confidence_threshold": precision_at_recall(0.9)["confidence_threshold"],
        "scoring": "Atticus evaluate.py compatible (IOU/Jaccard threshold 0.5)",
        "prediction_method": "retrieved sentence-span candidates; deterministic rank confidence; no trained QA extractor",
        "question_count": len(gold),
        "answerable_question_count": sum(bool(answers) for answers in gold.values()),
        "no_answer_question_count": sum(not answers for answers in gold.values()),
    }

def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _cache_identity(
    chunk_chars: int, chunk_overlap: int, chunk_count: int, settings: Any,
    *, contract_id: str, contract_sha256: str,
) -> dict[str, Any]:
    return {
        "cache_version": 3,
        "adapter_version": "0.4.0",
        "contract_id": contract_id,
        "contract_sha256": contract_sha256,
        "chunk_chars": chunk_chars,
        "chunk_overlap": chunk_overlap,
        "chunk_count": chunk_count,
        "embedding_model": str(getattr(settings, "EMBEDDING_MODEL", "")),
        "embedding_dimension": int(getattr(settings, "VECTOR_DIM", 0)),
    }


def _read_manifest(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def _write_cache_manifest(path: Path, identity: dict[str, Any], **state: Any) -> dict[str, Any]:
    payload = {**identity, **state, "updated_at": datetime.now(timezone.utc).isoformat()}
    _atomic_json(path, payload)
    return payload


def _remove_cache_files(cache_dir: Path) -> None:
    for name in (
        "cuad.sqlite", "cuad.sqlite-wal", "cuad.sqlite-shm", "bm25.pkl", "inverted.pkl",
        "faiss.index", "embedding_cache.pkl", "manifest.json", "manifest.json.tmp",
    ):
        try:
            (cache_dir / name).unlink()
        except FileNotFoundError:
            pass


def rebuild_bm25_from_db(system: Any) -> None:
    bm25 = getattr(system, "bm25_ranker", None)
    if bm25 is None:
        return
    rows = system.db.fetch_all()
    lexical_rows = [row for row in rows if row.get("tokens")]
    bm25.build(
        [row["tokens"] for row in lexical_rows],
        doc_ids=[row["id"] for row in lexical_rows],
    )


def save_bm25_cache(bm25: Any, path: Path) -> None:
    payload = {
        "corpus_tokens": bm25.corpus,
        "doc_ids": bm25.doc_ids,
        "idf": bm25.idf,
        "avg_doc_length": bm25.avg_doc_length,
        "k1": bm25.k1,
        "b": bm25.b,
    }
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    write_checksum(path)


def load_bm25_cache(bm25: Any, path: Path) -> bool:
    if bm25 is None or not path.is_file():
        return False
    try:
        verify_pickle(path)
        with path.open("rb") as stream:
            payload = pickle.load(stream)
        required = ("corpus_tokens", "doc_ids", "idf", "avg_doc_length")
        if not all(key in payload for key in required):
            return False
        if callable(getattr(bm25, "load_state", None)):
            bm25.load_state(payload)
        else:
            bm25.corpus = payload["corpus_tokens"]
            bm25.doc_ids = payload["doc_ids"]
            bm25.idf = payload["idf"]
            bm25.avg_doc_length = payload["avg_doc_length"]
            if "k1" in payload: bm25.k1 = payload["k1"]
            if "b" in payload: bm25.b = payload["b"]
        return len(bm25.doc_ids) == len(bm25.corpus)
    except Exception as exc:
        print(f"[CUAD] BM25 cache rejected ({exc}); rebuilding")
        return False


_INVERTED_FIELDS = ("index", "positional_index", "document_frequency", "skip_lists")


def _tokenizer_fingerprint() -> str:
    """Hash of the tokenizer source so a cached index never outlives a tokenizer change."""
    try:
        import inspect
        from retrieval import tokenizer
        return hashlib.sha256(inspect.getsource(tokenizer).encode("utf-8")).hexdigest()[:16]
    except Exception:
        return "unknown"


def save_inverted_cache(inverted: Any, path: Path, doc_count: int) -> None:
    """Persist a built InvertedIndex next to the contract's BM25 cache."""
    if not all(hasattr(inverted, name) for name in _INVERTED_FIELDS):
        return
    payload = {name: getattr(inverted, name) for name in _INVERTED_FIELDS}
    payload.update(
        indexed_ids=set(getattr(inverted, "_indexed_ids", ())),
        doc_count=doc_count, tokenizer=_tokenizer_fingerprint(),
    )
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, path)
    write_checksum(path)


def load_inverted_cache(inverted: Any, path: Path, doc_count: int) -> bool:
    """Restore an InvertedIndex without re-tokenizing the contract."""
    if inverted is None or not path.is_file():
        return False
    if not all(hasattr(inverted, name) for name in _INVERTED_FIELDS):
        return False
    try:
        verify_pickle(path)
        with path.open("rb") as stream:
            payload = pickle.load(stream)
        if (
            payload.get("doc_count") != doc_count
            or payload.get("tokenizer") != _tokenizer_fingerprint()
            or len(payload.get("indexed_ids", ())) != doc_count
        ):
            return False
        for name in _INVERTED_FIELDS:
            setattr(inverted, name, payload[name])
        inverted._indexed_ids = set(payload["indexed_ids"])
        inverted._built = True
        return True
    except Exception as exc:
        print(f"[CUAD] Inverted-index cache rejected ({exc}); rebuilding")
        return False


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


def _result_cache_signature(
    *, corpus_hash: str, questions_hash: str, args: Any, settings: Any,
) -> dict[str, Any]:
    """Identity for CUAD question-result reuse; independent of CUAD data schema."""
    return {
        "result_cache_version": 1,
        "adapter_version": "0.6.0",
        "adapter_source_sha256": sha256_file(Path(__file__)),
        "benchmark": "CUAD",
        "corpus_sha256": corpus_hash,
        "questions_sha256": questions_hash,
        "limit": args.limit,
        "batch_size": args.batch_size,
        "allow_invalid_spans": bool(args.allow_invalid_spans),
        "rebuild_contract_cache": bool(args.rebuild_cache),
        "chunk_chars": args.chunk_chars,
        "chunk_overlap": args.chunk_overlap,
        "retrieval_mode": args.retrieval_mode,
        "keyword_profiles_sha256": (
            sha256_file(Path(args.keyword_profiles)) if args.keyword_profiles else None
        ),
        "skip_embedding": bool(args.skip_embedding),
        "official_max_candidates": args.official_max_candidates,
        "embedding_model": str(getattr(settings, "EMBEDDING_MODEL", "")),
        "embedding_dimension": int(getattr(settings, "VECTOR_DIM", 0)),
        "candidate_limit": getattr(settings, "TOP_K", None),
        "workers": list(getattr(settings, "WORKERS_TO_USE", [])),
        "retrieval_profiles": list(getattr(settings, "RETRIEVAL_PROFILES", [])),
        "ranking_enabled": bool(getattr(settings, "RANKING_ENABLED", False)),
        "rrf_k": getattr(settings, "RRF_K", None),
        "git_commit": get_git_commit(),
    }


def _prepare_result_cache(
    output_path: Path, signature: dict[str, Any], *, rebuild: bool = False,
) -> tuple[Path, Path, Path]:
    """Create a resumable append-only result cache beside the final CUAD output."""
    cache_dir = Path(str(output_path) + ".progress")
    if rebuild and cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "manifest.json"
    records_path = cache_dir / "records.jsonl"
    checkpoint_path = cache_dir / "checkpoint.json"
    old_manifest = _read_manifest(manifest_path)
    if old_manifest is not None and old_manifest.get("signature") != signature:
        print("[CUAD] Result-cache identity changed; starting a clean evaluation cache")
        shutil.rmtree(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
    elif old_manifest is None and records_path.exists():
        # A JSONL stream without its identity manifest cannot be trusted.
        records_path.unlink()
        try:
            checkpoint_path.unlink()
        except FileNotFoundError:
            pass
    if not manifest_path.exists():
        _atomic_json(manifest_path, {
            "benchmark": "CUAD", "cache_type": "question_results",
            "signature": signature, "created_at": datetime.now(timezone.utc).isoformat(),
        })
    return cache_dir, records_path, checkpoint_path


def _iter_result_jsonl(path: Path):
    """Yield valid CUAD records and truncate an incomplete/corrupt trailing write."""
    if not path.exists():
        return
    with path.open("r+b") as stream:
        valid_end = 0
        while True:
            line = stream.readline()
            if not line:
                break
            try:
                record = json.loads(line.decode("utf-8"))
                if not isinstance(record, dict) or not record.get("question_id"):
                    raise ValueError("result line lacks question_id")
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                stream.seek(valid_end)
                stream.truncate()
                stream.flush()
                os.fsync(stream.fileno())
                print("[CUAD] Removed incomplete trailing result-cache line")
                break
            valid_end = stream.tell()
            yield record


def _write_checkpoint(path: Path, *, signature: dict[str, Any], completed: int,
                      total: int, last_question_id: str | None) -> None:
    _atomic_json(path, {
        "benchmark": "CUAD", "signature": signature,
        "completed_questions": completed, "total_questions": total,
        "last_question_id": last_question_id,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    })


def _accumulate_result_record(
    record: dict[str, Any], *, metric_totals: dict[str, Any],
    span_complete_totals: dict[str, float], reciprocal_totals: dict[str, float],
) -> tuple[int, int, int, int, float]:
    """Rebuild aggregate counters from a persisted CUAD question record."""
    is_impossible = bool(record.get("is_impossible"))
    metrics = record.get("metrics")
    runtime_ms = float(record.get("runtime_ms") or 0.0)
    if is_impossible:
        return 0, 0, 1, int(record.get("retrieved_candidate_count", 0) > 0), runtime_ms
    if not metrics:
        return 0, 1, 0, 0, runtime_ms
    for level in ("chunk", "paragraph"):
        level_metrics = metrics[level]
        reciprocal_totals[level] += float(level_metrics.get("reciprocal_rank", 0.0))
        for k in K_VALUES:
            metric_totals[level]["hit_at_k"][str(k)] += int(level_metrics["hit_at_k"][str(k)])
            if level == "chunk":
                metric_totals[level]["recall_at_k"][str(k)] += float(level_metrics["recall_at_k"][str(k)] or 0.0)
            else:
                metric_totals[level]["ndcg_at_k"][str(k)] += float(level_metrics["ndcg_at_k"][str(k)])
    for k in K_VALUES:
        span_complete_totals[str(k)] += int(metrics["answer_span_complete_at_k"][str(k)])
    return 1, 0, 0, 0, runtime_ms


def _write_final_output_streaming(
    output_path: Path, output_without_records: dict[str, Any], records_path: Path,
) -> None:
    """Write the legacy CUAD JSON result shape without loading all records into RAM."""
    temporary = output_path.with_name(output_path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write("{")
        first = True
        for key, value in output_without_records.items():
            if not first:
                stream.write(",")
            json.dump(key, stream, ensure_ascii=False)
            stream.write(":")
            json.dump(value, stream, ensure_ascii=False)
            first = False
        if not first:
            stream.write(",")
        json.dump("records", stream)
        stream.write(": [")
        first_record = True
        for record in _iter_result_jsonl(records_path):
            if not first_record:
                stream.write(",")
            json.dump(record, stream, ensure_ascii=False)
            first_record = False
        stream.write("]}")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, output_path)


def ingest_chunks(
    controller: Any,
    texts: list[str],
    metadatas: list[dict[str, Any]],
    *,
    batch_size: int = 100,
    skip_embedding_build: bool = False,
    start_at: int = 0,
    progress_callback: Any = None,
    progress_interval: int = 1,
) -> int:
    """Ingest bounded batches, expose throughput, and checkpoint each batch."""
    if len(texts) != len(metadatas):
        raise ValueError("texts and metadatas must have identical lengths")
    if not 0 <= start_at <= len(texts):
        raise ValueError("start_at is outside the corpus")
    system = controller.system
    bm25 = getattr(system, "bm25_ranker", None)
    inverted = getattr(system, "inverted_index", None)
    vector_store = getattr(system, "vector_store", None)
    original_vector_save = getattr(vector_store, "save", None) if vector_store is not None else None
    original_auto_store = getattr(controller, "auto_store", False)
    if hasattr(controller, "auto_store"):
        controller.auto_store = False
    system.bm25_ranker = None
    system.inverted_index = None
    if callable(original_vector_save):
        vector_store.save = lambda: None

    stored = start_at
    started = time.perf_counter()
    last_report = started
    try:
        for batch_number, start in enumerate(range(start_at, len(texts), batch_size), start=1):
            batch_texts = texts[start:start + batch_size]
            batch_metadata = metadatas[start:start + batch_size]
            ids = controller.remember_many(
                batch_texts,
                metadatas=batch_metadata,
                skip_embedding_build=skip_embedding_build,
            )
            if len(ids) != len(batch_texts):
                raise RuntimeError(
                    f"Batch insertion returned {len(ids)} IDs for {len(batch_texts)} memories"
                )
            stored += len(ids)
            now = time.perf_counter()
            elapsed = now - started
            rate = (stored - start_at) / elapsed if elapsed > 0 else 0.0
            remaining = max(0, len(texts) - stored)
            eta = remaining / rate if rate > 0 else 0.0
            if batch_number % max(1, progress_interval) == 0 or stored == len(texts):
                print(
                    f"\r[CUAD] Ingested {stored:,}/{len(texts):,} "
                    f"({stored / max(1, len(texts)) * 100:5.1f}%) | "
                    f"{rate:6.1f} mem/s | elapsed {_format_duration(elapsed)} | "
                    f"ETA {_format_duration(eta)}",
                    end="\n" if stored == len(texts) else "",
                    flush=True,
                )
                last_report = now
            if progress_callback is not None:
                progress_callback(stored, len(texts), elapsed, rate)
    finally:
        system.bm25_ranker = bm25
        system.inverted_index = inverted
        if callable(original_vector_save):
            vector_store.save = original_vector_save
        if hasattr(controller, "auto_store"):
            controller.auto_store = original_auto_store

    if callable(original_vector_save) and not skip_embedding_build:
        original_vector_save()
    if inverted is not None:
        inverted.build()
    if bm25 is not None:
        rebuild_bm25_from_db(system)
    return stored - start_at


def build_faiss_from_texts(
    controller: Any, texts: list[str], *, batch_size: int = 100
) -> None:
    """Build a missing dense index from the already-cached database in batches."""
    system = controller.system
    rows = system.db.fetch_all()
    if len(rows) != len(texts):
        raise RuntimeError(f"DB/text count mismatch: {len(rows)} rows vs {len(texts)} chunks")
    extractor = system.extractor
    started = time.perf_counter()
    embedded = 0
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start:start + batch_size]
        batch_ids = [row["id"] for row in rows[start:start + batch_size]]
        normalized = [extractor.extract(text).normalized_text for text in batch_texts]
        vectors = system.embedder.embed_many(normalized)
        system.vector_store.store_many(batch_ids, vectors, persist=False)
        system.embedding_cache.add_many(batch_ids, vectors)
        embedded += len(batch_ids)
        elapsed = time.perf_counter() - started
        rate = embedded / elapsed if elapsed else 0.0
        eta = (len(texts) - embedded) / rate if rate else 0.0
        print(
            f"\r[CUAD] Embedded {embedded:,}/{len(texts):,} "
            f"({embedded / max(1, len(texts)) * 100:5.1f}%) | "
            f"{rate:6.1f} mem/s | elapsed {_format_duration(elapsed)} | "
            f"ETA {_format_duration(eta)}",
            end="\n" if embedded == len(texts) else "",
            flush=True,
        )


def _load_faiss_cache(system: Any, path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        system.vector_store.reset()
        system.vector_store.load_from_file(str(path))
        return True
    except Exception as exc:
        print(f"[CUAD] FAISS cache rejected ({exc}); rebuilding")
        system.vector_store.reset()
        return False


FTS5_MODES = ("fts5_fusion", "fts5_hydra", "fts5_sparse")
PLUGIN_MODES = (*FTS5_MODES, "dual_pass")


def configure_retrieval_mode(mode: str) -> None:
    from cache.config import settings

    # Keep explicitly selected extension workers while changing the legacy
    # benchmark retrieval mode. This lets CUAD ablations add/remove a plugin
    # through WORKERS_TO_USE without changing the adapter's mode definitions.
    legacy_workers = {
        "faiss", "bm25", "graph", "phrase", "attribute", "fusion", "temporal",
        "hydra", "fts5_fusion", "fts5_hydra", "fts5_sparse", "dual_pass", "second_pass",
    }
    plugin_workers = [
        name for name in getattr(settings, "WORKERS_TO_USE", [])
        if name not in legacy_workers
    ]

    # Metrics are defined through @50; avoid serializing hundreds or
    # thousands of unnecessary candidates per question.
    settings.TOP_K = max(K_VALUES)

    if mode == "dense":
        settings.WORKERS_TO_USE = ["faiss", *plugin_workers]
        settings.RANKING_ENABLED = False
    elif mode == "bm25":
        settings.WORKERS_TO_USE = ["bm25", *plugin_workers]
        settings.RANKING_ENABLED = False
    elif mode == "fusion":
        settings.WORKERS_TO_USE = ["fusion", *plugin_workers]
        settings.RANKING_ENABLED = False
        if hasattr(settings, "RRF_K"):
            settings.RRF_K = 10
    elif mode == "full":
        settings.WORKERS_TO_USE = ["fusion", *plugin_workers]
        settings.RANKING_ENABLED = True
    elif mode == "dual_pass":
        # Base fuser (DUAL_PASS_BASE) + optional second embedder filter.
        settings.WORKERS_TO_USE = ["dual_pass", *plugin_workers]
        settings.RANKING_ENABLED = False
    elif mode in FTS5_MODES:
        # FTS5-backed twins of fusion / hydra (see blackboard/fts5_workers.py).
        settings.WORKERS_TO_USE = [mode, *plugin_workers]
        settings.RANKING_ENABLED = False
        if hasattr(settings, "RRF_K") and mode == "fts5_fusion":
            settings.RRF_K = 10
    elif apply_mode(settings, mode, keep_workers=() if mode.startswith(("worker:", "workers:")) else plugin_workers):
        # graph / phrase / attribute / hydra / all (benchmark/worker_modes.py)
        pass
    else:
        raise ValueError(f"Unsupported retrieval mode: {mode}")

    apply_worker_prerequisites(settings, settings.WORKERS_TO_USE)


def get_git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


def _close_controller(controller: Any) -> None:
    """Close the active SQLite connection without destroying the shared runtime."""
    try:
        controller.system.db._conn.close()
    except Exception:
        pass


def _reopen_runtime_database(controller: Any, active_db_path: Path, settings: Any) -> None:
    """Rebind the existing DB facade to the active CUAD database file.

    This follows LongMemEval's DBConnection rebinding contract while keeping
    the expensive MemorySystem/controller/embedder objects alive.
    """
    from db.connection import DBConnection

    settings.DB_PATH = str(active_db_path)
    connection = DBConnection()
    # A newly created (or never-initialized) file has no tables. MemoryDB only
    # creates the schema in __init__, which a rebind bypasses, so the first
    # contract on a cold cache would fail with "no such table: memories".
    # init_schema is idempotent (CREATE ... IF NOT EXISTS).
    from db.schema import init_schema
    init_schema(connection.conn, connection.lock)
    controller.system.db._conn = connection


def _activate_contract_database(
    controller: Any, active_db_path: Path, source_db_path: Path | None, settings: Any,
    *, rebuild_inverted: bool = True,
) -> None:
    """Replace only the active database; retain the shared Memoria runtime."""
    _close_controller(controller)
    for suffix in ("", "-wal", "-shm"):
        try:
            Path(str(active_db_path) + suffix).unlink()
        except FileNotFoundError:
            pass
    if source_db_path is not None and source_db_path.is_file():
        shutil.copy2(source_db_path, active_db_path)
    _reopen_runtime_database(controller, active_db_path, settings)

    system = controller.system
    resolver = getattr(system, "entity_resolver", None)
    if callable(getattr(resolver, "clear_cache", None)):
        resolver.clear_cache()
    relationship_builder = getattr(system, "relationship_builder", None)
    entity_cache = getattr(relationship_builder, "_entity_cache", None)
    if hasattr(entity_cache, "clear"):
        entity_cache.clear()
    for manager_name in ("feedback", "relevance_manager"):
        manager = getattr(system, manager_name, None)
        if callable(getattr(manager, "clear_scope", None)):
            manager.clear_scope()
    tfidf = getattr(system, "tfidf", None)
    if tfidf is not None:
        from system._initializer import _build_tfidf
        _build_tfidf(system.db, target=tfidf)
    temporal = getattr(system, "temporal_index", None)
    if temporal is not None:
        temporal.build()
    # All of these structures contain corpus-specific IDs/state. Reset or
    # rebuild them after the DB swap so one contract cannot leak into another.
    vector_store = getattr(system, "vector_store", None)
    if vector_store is not None:
        vector_store.reset()
    embedding_cache = getattr(system, "embedding_cache", None)
    if embedding_cache is not None:
        embedding_cache.clear()
    inverted_index = getattr(system, "inverted_index", None)
    if inverted_index is not None and rebuild_inverted:
        inverted_index.build()


def _snapshot_active_database(
    controller: Any, active_db_path: Path, contract_db_path: Path, settings: Any,
) -> None:
    """Snapshot a completed contract DB without losing committed WAL pages."""
    db = getattr(controller.system, "db", None)
    if db is not None and hasattr(db, "conn") and hasattr(db, "lock"):
        from benchmark.scope import snapshot_database
        snapshot_database(controller, contract_db_path)
        return
    # Lightweight test doubles may not expose a SQLite connection.
    _close_controller(controller)
    contract_db_path.parent.mkdir(parents=True, exist_ok=True)
    if active_db_path.is_file():
        shutil.copy2(active_db_path, contract_db_path)
    else:
        import sqlite3
        sqlite3.connect(str(contract_db_path)).close()
    _reopen_runtime_database(controller, active_db_path, settings)


def _create_shared_runtime(
    memory_interface: Any, cache_root: Path, settings: Any, mode: str = "",
) -> tuple[Any, Any, Path]:
    """Create Memoria once; contract changes only swap its active data files."""
    runtime_dir = cache_root / ".cuad_runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    active_db_path = runtime_dir / "active.sqlite"
    active_faiss_path = runtime_dir / "active.faiss"
    active_embedding_cache_path = runtime_dir / "embedding_cache.pkl"
    for path in (
        active_db_path, Path(str(active_db_path) + "-wal"),
        Path(str(active_db_path) + "-shm"), active_faiss_path,
        active_embedding_cache_path,
    ):
        try:
            path.unlink()
        except FileNotFoundError:
            pass

    settings.DB_PATH = str(active_db_path)
    settings.VECTOR_INDEX_PATH = str(active_faiss_path)
    settings.CACHE_PATH = str(active_embedding_cache_path)
    memory = memory_interface()
    controller = memory.controller
    fts5_only = mode in FTS5_MODES or (
        mode == "dual_pass"
        and str(getattr(settings, "DUAL_PASS_BASE", "hydra")).startswith("fts5_")
    )
    if fts5_only:
        # Lexical search lives in SQLite FTS5 inside each contract DB: skip the
        # Python BM25 + inverted index entirely (less RAM, no per-contract build).
        controller.system.bm25_ranker = None
        controller.system.inverted_index = None
    elif getattr(controller.system, "bm25_ranker", None) is None:
        from ranking.bm25_ranker import BM25
        controller.system.bm25_ranker = BM25()
    print("[CUAD] Memoria runtime initialized once; reusing embedder across contracts")
    return memory, controller, active_db_path


def _prepare_contract_controller(
    *, contract_id: str, contract_title: str, chunks: list[dict[str, Any]],
    cache_root: Path, args: Any, settings: Any,
    memory: Any, controller: Any, active_db_path: Path,
) -> tuple[Any, Any, dict[str, Any]]:
    """Activate/build one contract-local index on the already initialized runtime."""
    contract_cache = cache_root / "contracts" / contract_id
    contract_cache.mkdir(parents=True, exist_ok=True)
    db_path = contract_cache / "cuad.sqlite"
    faiss_path = contract_cache / "faiss.index"
    bm25_path = contract_cache / "bm25.pkl"
    inverted_path = contract_cache / "inverted.pkl"
    manifest_path = contract_cache / "manifest.json"

    texts = [item["text"] for item in chunks]
    metadatas = [{
        "dataset": "CUAD",
        "contract_id": contract_id,
        "contract_title": contract_title,
        "paragraph_id": item["paragraph_id"],
        "paragraph_index": item["paragraph_index"],
        "chunk_id": item["chunk_id"],
        "chunk_index": item["chunk_index"],
        "char_start": item["char_start"],
        "char_end": item["char_end"],
    } for item in chunks]

    # Keep the CUAD contract digest and manifest format. This optimization does
    # not import LongMemEval's session/turn dataset representation or cache keys.
    contract_digest = hashlib.sha256(
        "\n".join(
            f"{m['paragraph_id']}:{m['char_start']}:{m['char_end']}:{t}"
            for m, t in zip(metadatas, texts)
        ).encode("utf-8")
    ).hexdigest()
    identity = _cache_identity(
        args.chunk_chars, args.chunk_overlap, len(chunks), settings,
        contract_id=contract_id, contract_sha256=contract_digest,
    )
    manifest = _read_manifest(manifest_path)
    same_identity = bool(
        manifest and all(manifest.get(k) == v for k, v in identity.items())
    )
    if args.rebuild_cache:
        _remove_cache_files(contract_cache)
        manifest = None
        same_identity = False
    elif manifest and not same_identity:
        print(f"[CUAD] Contract cache identity changed; rebuilding {contract_title}")
        _remove_cache_files(contract_cache)
        manifest = None

    # Load only this contract's DB into the shared runtime's stable SQLite path.
    # The lexical index is (re)established once below, after we know whether
    # this is a cache hit, so activation itself does not rebuild it.
    loaded_cached_db = bool(same_identity and db_path.is_file())
    _activate_contract_database(
        controller, active_db_path, db_path if loaded_cached_db else None,
        settings, rebuild_inverted=False,
    )
    try:
        db_facade = controller.system.db
        counter = getattr(db_facade, "count", None)
        existing_count = int(counter()) if callable(counter) else len(db_facade.fetch_all())
    except Exception:
        existing_count = 0
        same_identity = False
    complete = bool(
        same_identity and manifest and manifest.get("complete")
        and manifest.get("stored_memories") == len(texts)
        and db_path.is_file() and existing_count == len(texts)
    )
    if not complete:
        if manifest or db_path.exists():
            _remove_cache_files(contract_cache)
        # Do not append to a stale/partial contract database. A cold miss
        # already starts from an empty file, so only reset when we loaded one.
        if loaded_cached_db:
            _activate_contract_database(
                controller, active_db_path, None, settings, rebuild_inverted=False,
            )

    system = controller.system
    selected_workers = set(getattr(settings, "WORKERS_TO_USE", []) or [])
    needs_faiss = (
        mode_needs_faiss_index(
            args.retrieval_mode, include_standard=True, settings=settings
        ) and not args.skip_embedding
    )
    needs_bm25 = mode_requires_bm25(
        args.retrieval_mode, include_standard=True, settings=settings
    )
    bm25 = getattr(system, "bm25_ranker", None)
    if needs_bm25 and bm25 is None:
        from ranking.bm25_ranker import BM25
        bm25 = BM25()
        system.bm25_ranker = bm25
    elif not needs_bm25:
        system.bm25_ranker = None

    did_ingest = False
    skip_embeddings = args.skip_embedding or mode_is_sparse_only(args.retrieval_mode)
    if needs_faiss and skip_embeddings:
        raise RuntimeError("Dense retrieval requested but embeddings were skipped")
    if not complete:
        print(f"[CUAD] Preparing contract {contract_title!r}: {len(chunks):,} memories")
        ingest_chunks(
            controller, texts, metadatas, batch_size=args.batch_size,
            skip_embedding_build=skip_embeddings,
            progress_interval=args.progress_interval,
        )
        did_ingest = True
        # Build optional indexes (FTS5, second-embedder vectors) before the
        # snapshot so the cached contract DB carries them; no-op unless enabled.
        from retrieval.index_hooks import prepare_active_database
        prepare_active_database(system)
        _snapshot_active_database(controller, active_db_path, db_path, settings)

    # BM25 is contract-specific; restore its cached state or rebuild from this
    # contract's active SQLite rows. The BM25 object itself is reused.
    bm25_ready = False
    bm25 = getattr(system, "bm25_ranker", None)
    if needs_bm25 and bm25 is not None:
        if not (complete and load_bm25_cache(bm25, bm25_path)):
            # ingest_chunks has just rebuilt BM25 from this contract's rows.
            if not did_ingest:
                rebuild_bm25_from_db(system)
            save_bm25_cache(bm25, bm25_path)
        bm25_ready = True

    # Inverted index: restore from the contract cache instead of re-tokenizing
    # every chunk; ingest_chunks already built it on a cold miss.
    inverted = getattr(system, "inverted_index", None)
    if inverted is not None:
        restored = False
        if not did_ingest:
            restored = bool(complete and load_inverted_cache(inverted, inverted_path, len(texts)))
            if not restored:
                inverted.build()
        if not restored:
            save_inverted_cache(inverted, inverted_path, len(texts))

    if complete:
        # Cache hit: an older contract DB may predate the optional indexes.
        from retrieval.index_hooks import prepare_active_database
        if prepare_active_database(system):
            _snapshot_active_database(controller, active_db_path, db_path, settings)

    # FAISS is likewise switched per contract, but the embedder that produced
    # missing indexes remains the single shared model instance.
    faiss_ready = False
    if needs_faiss:
        if not (complete and _load_faiss_cache(system, faiss_path)):
            if not did_ingest:
                build_faiss_from_texts(controller, texts, batch_size=args.batch_size)
            system.vector_store.save_to_file(str(faiss_path))
        faiss_ready = True

    # Rebuild only when the selected worker set actually consumes graph data.
    refresh_graph(
        system,
        getattr(settings, "WORKERS_TO_USE", []),
        getattr(settings, "DUAL_PASS_BASE", "hydra"),
    )

    _write_cache_manifest(
        manifest_path, identity, complete=True,
        stored_memories=len(texts), total_memories=len(texts),
        bm25_ready=bm25_ready, faiss_ready=faiss_ready,
        embedding_ready=faiss_ready,
        cache_files={"database": db_path.name,
                     "bm25": bm25_path.name if bm25_path.exists() else None,
                     "faiss": faiss_path.name if faiss_path.exists() else None},
    )
    return memory, controller, {
        "directory": str(contract_cache), "manifest": str(manifest_path),
        "database": str(db_path), "faiss": str(faiss_path) if faiss_path.exists() else None,
        "bm25": str(bm25_path) if bm25_path.exists() else None,
        "stored_memories": len(texts), "cache_hit": complete,
    }


def load_keyword_profiles(path: str | Path) -> dict[str, Any]:
    """Load optional CUAD-only category keyword profiles."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"CUAD keyword profile file not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        profiles = json.load(stream)
    if not isinstance(profiles, dict):
        raise ValueError("CUAD keyword profiles must be a JSON object")
    for name, profile in profiles.items():
        if not isinstance(profile, dict) or not isinstance(profile.get("keywords", []), list):
            raise ValueError(f"Invalid CUAD keyword profile: {name}")
        for clause in profile.get("keywords", []):
            if not isinstance(clause, dict) or not clause.get("phrase"):
                raise ValueError(f"Invalid keyword clause in profile {name}")
            if int(clause.get("proximity", 0)) < 0 or float(clause.get("boost", 1.0)) < 0:
                raise ValueError(f"Negative proximity/boost in profile {name}")
    return profiles


def match_keyword_profile(question: dict[str, Any], profiles: dict[str, Any]) -> dict[str, Any] | None:
    """Match profiles using public question text/ID only, never gold labels."""
    haystack = f"{question.get('question_id', '')} {question.get('question', '')}".casefold()
    for profile in profiles.values():
        match_terms = profile.get("match", [])
        if match_terms and any(str(term).casefold() in haystack for term in match_terms):
            return profile
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Memoria retrieval against isolated CUAD contracts")
    parser.add_argument("--dataset", default=None, help="Shortcut: use one CUAD JSON file as both corpus and questions")
    parser.add_argument("--corpus", default=None, help="CUAD JSON file supplying the contract corpus")
    parser.add_argument("--questions", default=None, help="CUAD JSON file supplying evaluation questions")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N questions; only their contracts are prepared")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--progress-interval", type=int, default=1)
    parser.add_argument("--chunk-chars", type=int, default=900)
    parser.add_argument("--chunk-overlap", type=int, default=150)
    # *EXTRA_MODE_NAMES remain available; worker:/workers: allow third-party plugins.
    parser.add_argument("--retrieval-mode", default="fusion", help="Built-in mode, worker:<name>, or workers:<name1,name2,...>")
    parser.add_argument("--keyword-profiles", default=str(Path(__file__).with_name("cuad_keyword_profiles.json")),
                        help="Optional CUAD category keyword profiles (JSON); pass an empty/nonexistent path only if disabled")
    parser.add_argument("--skip-embedding", action="store_true", help="Skip vector embeddings (sparse workers/plugins only; dense workers reject this)")
    parser.add_argument("--cache-dir", default="cache/cuad", help="Root for independent per-contract caches")
    parser.add_argument("--rebuild-cache", action="store_true", help="Rebuild selected contract caches")
    parser.add_argument("--prepare-only", action="store_true", help="Prepare only contracts referenced by selected questions")
    parser.add_argument("--allow-invalid-spans", action="store_true")
    parser.add_argument("--output", default=None)
    parser.add_argument("--official-max-candidates", type=int, default=50)
    parser.add_argument("--flush-every", type=int, default=25,
                        help="fsync result records and checkpoint every N completed questions")
    parser.add_argument("--rebuild-results", action="store_true",
                        help="Discard the resumable question-result cache and rerun evaluation")
    parser.add_argument("--keep-result-cache", action="store_true",
                        help="Retain the JSONL question cache after final output is written")
    args = parser.parse_args(argv)

    if args.dataset and args.corpus:
        parser.error("Use either --dataset or --corpus, not both")
    corpus_value = args.corpus or args.dataset
    if not corpus_value:
        parser.error("Provide --corpus (and optionally --questions), or --dataset")
    corpus_path = Path(corpus_value)
    questions_path = Path(args.questions) if args.questions else corpus_path
    if not corpus_path.is_file():
        parser.error(f"Corpus file not found: {corpus_path}")
    if not questions_path.is_file():
        parser.error(f"Questions file not found: {questions_path}")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.batch_size < 1 or args.progress_interval < 1 or args.official_max_candidates < 1 or args.flush_every < 1:
        parser.error("batch size, progress interval, candidate limit, and flush interval must be positive")
    if args.skip_embedding and mode_requires_dense(args.retrieval_mode, include_standard=True):
        parser.error("--skip-embedding cannot be used with a mode that requires dense embeddings")
    if args.chunk_chars < 1 or args.chunk_overlap < 0 or args.chunk_overlap >= args.chunk_chars:
        parser.error("chunk size must be positive and overlap must be non-negative and smaller than chunk size")

    from cache.config import settings
    keyword_profiles = load_keyword_profiles(args.keyword_profiles) if args.keyword_profiles else {}
    from shared.memory_interface import MemoryInterface

    started = datetime.now(timezone.utc).isoformat()
    run_start = time.perf_counter()
    corpus = build_dataset(corpus_path, strict_spans=not args.allow_invalid_spans,
                          chunk_chars=args.chunk_chars, chunk_overlap=args.chunk_overlap)
    evaluation = build_dataset(questions_path, strict_spans=not args.allow_invalid_spans,
                               chunk_chars=args.chunk_chars, chunk_overlap=args.chunk_overlap)
    validate_question_corpus_coverage(corpus, evaluation)
    questions = evaluation["questions"][:args.limit] if args.limit else evaluation["questions"]
    if not questions:
        parser.error("No evaluation questions selected")

    selected_contract_ids = {q["contract_id"] for q in questions}
    contract_by_id = {c["contract_id"]: c for c in corpus["contracts"]}
    chunks_by_contract: dict[str, list[dict[str, Any]]] = {cid: [] for cid in selected_contract_ids}
    for chunk in corpus["chunks"]:
        cid = chunk["contract_id"]
        if cid in chunks_by_contract:
            chunks_by_contract[cid].append(chunk)
    missing = sorted(cid for cid, chunks in chunks_by_contract.items() if not chunks)
    if missing:
        raise RuntimeError(f"Selected evaluation contracts have no corpus chunks: {len(missing)}")
    questions_by_contract: dict[str, list[dict[str, Any]]] = {cid: [] for cid in selected_contract_ids}
    for question in questions:
        questions_by_contract[question["contract_id"]].append(question)

    corpus_hash = sha256_file(corpus_path)
    questions_hash = sha256_file(questions_path)
    cache_root = Path(args.cache_dir).expanduser().resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    # Retire the previous corpus-wide cache layout. It is not consulted by v0.4.
    # Removing these root-level files prevents the old 36k-memory index from
    # continuing to occupy disk beside the new per-contract cache tree.
    legacy_global_files = any((cache_root / name).exists() for name in (
        "cuad.sqlite", "cuad.sqlite-wal", "cuad.sqlite-shm", "bm25.pkl",
        "faiss.index", "embedding_cache.pkl", "manifest.json",
    ))
    legacy_paragraph_dir = cache_root / "paragraphs"
    if legacy_global_files or legacy_paragraph_dir.exists():
        print("[CUAD] Removing legacy corpus/paragraph-scoped cache; v0.4 uses contract-local caches")
        _remove_cache_files(cache_root)
        if legacy_paragraph_dir.exists():
            shutil.rmtree(legacy_paragraph_dir)
    setting_names = ("DB_PATH", "VECTOR_INDEX_PATH", "CACHE_PATH", "TOP_K",
                     "WORKERS_TO_USE", "RANKING_ENABLED", "RRF_K",
                     "QUERY_HISTORY_PERSIST_PATH", "FEEDBACK_PERSIST_PATH",
                     "RELEVANCE_PERSIST_PATH")
    original_settings = {name: getattr(settings, name) for name in setting_names if hasattr(settings, name)}
    settings.QUERY_HISTORY_PERSIST_PATH = str(cache_root / "query_history.json")
    settings.FEEDBACK_PERSIST_PATH = str(cache_root / "feedback_data.json")
    settings.RELEVANCE_PERSIST_PATH = str(cache_root / "relevance_data.json")
    configure_retrieval_mode(args.retrieval_mode)
    output_path = Path(args.output) if args.output else Path("benchmark_output/results") / f"cuad_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_signature = _result_cache_signature(
        corpus_hash=corpus_hash, questions_hash=questions_hash, args=args, settings=settings,
    )
    result_cache_dir, result_records_path, checkpoint_path = _prepare_result_cache(
        output_path, result_signature, rebuild=args.rebuild_results,
    )
    caches: dict[str, dict[str, Any]] = {}
    completed_question_ids: set[str] = set()
    nbest_predictions: dict[str, list[dict[str, Any]]] = {}
    metric_totals = {
        level: {metric: {str(k): 0 for k in K_VALUES} for metric in metrics}
        for level, metrics in {
            "chunk": ("hit_at_k", "recall_at_k"),
            "paragraph": ("hit_at_k", "ndcg_at_k"),
            }.items()
    }
    span_complete_totals = {str(k): 0 for k in K_VALUES}
    reciprocal_totals = {"chunk": 0.0, "paragraph": 0.0}
    answerable = invalid_span_questions = no_answer = no_answer_with_candidates = 0
    query_time_total = 0.0
    query_start_all = time.perf_counter()
    total_queries = len(questions)
    processed = 0
    processed_this_run = 0
    last_completed_question_id: str | None = None

    # Question-result cache is CUAD-native: keyed by CUAD question_id and
    # tied to the corpus/questions hashes plus retrieval configuration. It
    # does not reuse LongMemEval's session/turn representation.
    expected_question_ids = {question["question_id"] for question in questions}
    for cached_record in _iter_result_jsonl(result_records_path):
        qid = cached_record["question_id"]
        if qid not in expected_question_ids:
            raise RuntimeError(f"CUAD result cache contains an unexpected question_id: {qid}")
        if qid in completed_question_ids:
            raise RuntimeError(f"Duplicate question_id in CUAD result cache: {qid}")
        completed_question_ids.add(qid)
        last_completed_question_id = qid
        a, invalid, abstain, abstain_candidates, runtime_ms = _accumulate_result_record(
            cached_record, metric_totals=metric_totals,
            span_complete_totals=span_complete_totals,
            reciprocal_totals=reciprocal_totals,
        )
        answerable += a
        invalid_span_questions += invalid
        no_answer += abstain
        no_answer_with_candidates += abstain_candidates
        query_time_total += runtime_ms
        nbest_predictions.update(build_atticus_nbest_predictions(
            [cached_record], max_candidates=args.official_max_candidates,
        ))
        processed += 1

    if processed:
        print(f"[CUAD] Resuming from {processed:,}/{total_queries:,} cached question results")

    result_stream = result_records_path.open("a", encoding="utf-8")
    memory = controller = active_db_path = None
    try:
        print(f"[CUAD] Full source contracts: {len(corpus['contracts']):,}")
        print(f"[CUAD] Selected contracts: {len(selected_contract_ids):,}")
        print(f"[CUAD] Selected contract chunks / memories: {sum(map(len, chunks_by_contract.values())):,}")
        print(f"[CUAD] Evaluation questions: {total_queries:,}")
        print(f"[CUAD] Retrieval mode: {args.retrieval_mode}")
        print(f"[CUAD] Contract-index cache root: {cache_root}")
        print(f"[CUAD] Question-result cache: {result_cache_dir}")
        print(f"[CUAD] Result flush/fsync interval: every {args.flush_every} questions")

        memory, controller, active_db_path = _create_shared_runtime(
            MemoryInterface, cache_root, settings, args.retrieval_mode,
        )
        for contract_id in sorted(selected_contract_ids, key=lambda cid: contract_by_id[cid]["contract_index"]):
            contract = contract_by_id[contract_id]
            contract_questions = questions_by_contract[contract_id]
            pending_questions = [q for q in contract_questions if q["question_id"] not in completed_question_ids]
            if not pending_questions:
                continue
            memory, controller, cache_info = _prepare_contract_controller(
                contract_id=contract_id, contract_title=contract["title"],
                chunks=chunks_by_contract[contract_id], cache_root=cache_root,
                args=args, settings=settings, memory=memory, controller=controller,
                active_db_path=active_db_path,
            )
            caches[contract_id] = cache_info
            if args.prepare_only:
                print(f"[CUAD] Prepared {contract['title']!r}: {cache_info['stored_memories']:,} memories")
                continue

            for question in pending_questions:
                query_start = time.perf_counter()
                profile_token = set_active_query_profile(
                    match_keyword_profile(question, keyword_profiles)
                )
                try:
                    response = controller.recall(question["question"])
                finally:
                    reset_active_query_profile(profile_token)
                query_ms = (time.perf_counter() - query_start) * 1000.0
                query_time_total += query_ms
                candidates = response.get("results", []) if isinstance(response, dict) else []
                candidates = candidates if isinstance(candidates, list) else []
                # A contract has its own database/index, but verify the boundary
                # anyway. Missing or foreign provenance is a hard failure.
                for candidate in candidates:
                    metadata = candidate.get("metadata") or {}
                    if metadata.get("contract_id") != contract_id:
                        raise RuntimeError(
                            f"Contract isolation violation for {question['question_id']}: "
                            f"expected {contract_id}, got {metadata.get('contract_id')}"
                        )

                is_impossible = question["is_impossible"]
                if is_impossible:
                    metrics = paragraph_rank = None
                elif not question["gold_chunk_ids"]:
                    metrics = paragraph_rank = None
                else:
                    metrics = evaluate_ranked(candidates, question["paragraph_id"],
                                              question["gold_chunk_ids"], question["gold_span_chunk_groups"])
                    paragraph_rank = metrics["paragraph"]["rank"]

                record = {
                    "question_id": question["question_id"], "query": question["question"],
                    "contract_title": contract["title"], "contract_id": contract_id,
                    "paragraph_id": question["paragraph_id"], "is_impossible": is_impossible,
                    "answer_spans": question["answers"], "expected_paragraph_rank": paragraph_rank,
                    "metrics": metrics,
                    "retrieved_candidate_count": len(candidates),
                    "candidates": [{
                        "rank": rank, "id": item.get("id"), "text": item.get("text", ""),
                        "metadata": item.get("metadata", {}), "score": item.get("score"),
                        "final_score": item.get("final_score"), "diagnostics": item.get("diagnostics", {}),
                    } for rank, item in enumerate(candidates, start=1)],
                    "runtime_ms": query_ms,
                    "diagnostics": response.get("diagnostics", {}) if isinstance(response, dict) else {},
                    "abstention": is_impossible,
                }
                # Persist each completed question immediately to the append-only
                # CUAD result stream. Flush Python buffers per question; fsync and
                # checkpoint in configurable batches to avoid a long final write.
                result_stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                result_stream.flush()
                completed_question_ids.add(question["question_id"])
                last_completed_question_id = question["question_id"]
                processed += 1
                processed_this_run += 1
                nbest_predictions.update(build_atticus_nbest_predictions(
                    [record], max_candidates=args.official_max_candidates,
                ))
                if processed_this_run % args.flush_every == 0 or processed == total_queries:
                    os.fsync(result_stream.fileno())
                    _write_checkpoint(
                        checkpoint_path, signature=result_signature,
                        completed=processed, total=total_queries,
                        last_question_id=question["question_id"],
                    )
                # Aggregate only the just-persisted record; no 20k-record list
                # is retained in RAM during retrieval.
                a, invalid, abstain, abstain_candidates, _ = _accumulate_result_record(
                    record, metric_totals=metric_totals,
                    span_complete_totals=span_complete_totals,
                    reciprocal_totals=reciprocal_totals,
                )
                answerable += a
                invalid_span_questions += invalid
                no_answer += abstain
                no_answer_with_candidates += abstain_candidates
                if processed % 10 == 0 or processed == total_queries:
                    elapsed_q = time.perf_counter() - query_start_all
                    rate = processed_this_run / elapsed_q if elapsed_q else 0.0
                    print(f"[CUAD] Evaluated {processed:,}/{total_queries:,} questions | this-run {rate:.2f} q/s | avg query {query_time_total / processed:.1f} ms")

        if args.prepare_only:
            print(f"[CUAD] Preparation complete: {len(caches):,} contract caches under {cache_root / 'contracts'}")
            return 0

        result_stream.flush()
        os.fsync(result_stream.fileno())
        _write_checkpoint(
            checkpoint_path, signature=result_signature,
            completed=processed, total=total_queries,
            last_question_id=last_completed_question_id,
        )
        result_stream.close()

        if processed != total_queries:
            raise RuntimeError(f"CUAD evaluation incomplete: {processed}/{total_queries} question results persisted")

        elapsed = time.perf_counter() - run_start
        aggregate = {}
        for level, values in metric_totals.items():
            aggregate[level] = {
                "hit_at_k": {k: (v / answerable if answerable else None) for k, v in values["hit_at_k"].items()},
                "mrr": reciprocal_totals[level] / answerable if answerable else None,
            }
            metric_name = "recall_at_k" if level == "chunk" else "ndcg_at_k"
            aggregate[level][metric_name] = {k: (v / answerable if answerable else None) for k, v in values[metric_name].items()}
        aggregate["answer_span_complete_at_k"] = {k: (v / answerable if answerable else None) for k, v in span_complete_totals.items()}
        atticus_metrics = evaluate_atticus_official_compatible(questions, nbest_predictions)
        stored_memories = sum(len(chunks_by_contract[cid]) for cid in selected_contract_ids)
        output = {
            "benchmark": "CUAD", "adapter_version": "0.6.0",
            "started": started, "finished": datetime.now(timezone.utc).isoformat(),
            "dataset": {"corpus": {"path": str(corpus_path), "sha256": corpus_hash},
                        "questions": {"path": str(questions_path), "sha256": questions_hash}},
            "corpus_counts": corpus["counts"], "question_counts": evaluation["counts"],
            "contract_count": len(selected_contract_ids), "source_contract_count": len(corpus["contracts"]),
            "paragraph_count": sum(len(contract_by_id[cid]["paragraph_ids"]) for cid in selected_contract_ids),
            "chunk_count": stored_memories, "chunk_chars": args.chunk_chars, "chunk_overlap": args.chunk_overlap,
            "question_count": total_queries, "source_question_count": len(evaluation["questions"]),
            "answerable_questions": answerable, "invalid_span_questions_excluded": invalid_span_questions,
            "no_answer_questions": no_answer, "no_answer_questions_with_candidates": no_answer_with_candidates,
            "no_answer_candidate_return_rate": no_answer_with_candidates / no_answer if no_answer else None,
            "no_answer_candidate_return_rate_note": "Descriptive only: retrieval returning candidates is not itself a false positive or an answerability decision.",
            "retrieval_evaluable": answerable, "abstentions_excluded_from_recall": no_answer,
            "retrieval_mode": args.retrieval_mode, "embedder": getattr(settings, "EMBEDDING_MODEL", None),
            "embedding_dimension": getattr(settings, "VECTOR_DIM", None), "commit": get_git_commit(),
            "settings": {key: value for key, value in settings.__dict__.items() if not key.startswith("_") and not callable(value)},
            "aggregate_metrics": aggregate, "atticus_official_compatible_metrics": atticus_metrics,
            "elapsed_seconds": elapsed, "query_seconds": query_time_total / 1000.0,
            "candidate_limit": settings.TOP_K,
            "command": " ".join(sys.argv if argv is None else [sys.argv[0], *argv]),
            "average_query_ms": query_time_total / total_queries if total_queries else None,
            "stored_memories": stored_memories,
            "cache": {"root": str(cache_root), "contract_caches": caches,
                      "question_results": {"retained_after_completion": bool(args.keep_result_cache),
                                           "directory": str(result_cache_dir) if args.keep_result_cache else None,
                                           "records_jsonl": str(result_records_path) if args.keep_result_cache else None,
                                           "checkpoint": str(checkpoint_path) if args.keep_result_cache else None,
                                           "completed_questions": processed,
                                           "flush_every": args.flush_every}},
        }
        _write_final_output_streaming(output_path, output, result_records_path)
        nbest_dir = output_path.parent / f"{output_path.stem}_atticus"
        nbest_path = nbest_dir / "nbest_predictions_.json"
        _atomic_json(nbest_path, nbest_predictions)
        output_manifest = {
            "benchmark": "CUAD", "adapter_version": "0.6.0", "dataset": output["dataset"],
            "run": {"started": started, "finished": output["finished"], "arguments": vars(args),
                    "command": output["command"], "git_commit": output["commit"]},
            "corpus": {"source_contracts": len(corpus["contracts"]), "selected_contracts": len(selected_contract_ids),
                       "paragraphs": output["paragraph_count"], "chunks": stored_memories, "stored_memories": stored_memories},
            "cache": {"root": str(cache_root), "contract_caches": caches,
                      "question_results": {"retained_after_completion": bool(args.keep_result_cache),
                                           "directory": str(result_cache_dir) if args.keep_result_cache else None,
                                           "records_jsonl": str(result_records_path) if args.keep_result_cache else None,
                                           "checkpoint": str(checkpoint_path) if args.keep_result_cache else None,
                                           "completed_questions": processed,
                                           "flush_every": args.flush_every}},
            "retrieval": {"mode": args.retrieval_mode, "workers": list(getattr(settings, "WORKERS_TO_USE", [])), "candidate_limit": settings.TOP_K},
            "evaluation": {"k_values": list(K_VALUES), "answerable_questions": answerable,
                           "invalid_span_questions_excluded": invalid_span_questions, "no_answer_questions": no_answer,
                           "retrieval_metrics": ["chunk.hit_at_k", "chunk.recall_at_k", "chunk.mrr", "answer_span_complete_at_k", "paragraph.hit_at_k", "paragraph.mrr"],
                           "contract_scope": "one contract per question; contract ranking is not scored because it is fixed by isolation",
                           "atticus_metrics": ["aupr", "prec_at_80_recall", "prec_at_90_recall"],
                           "atticus_scoring_note": "Atticus-compatible evaluator applied to retrieved sentence-span candidates; not directly comparable to a fine-tuned CUAD QA model.",
                           "nbest_predictions": str(nbest_path)},
            "timing": {"elapsed_seconds": elapsed, "query_seconds": query_time_total / 1000.0,
                       "average_query_ms": query_time_total / total_queries if total_queries else None},
        }
        output_manifest_path = output_path.with_suffix(".manifest.json")
        with output_manifest_path.open("w", encoding="utf-8") as stream:
            json.dump(output_manifest, stream, indent=2, ensure_ascii=False)
        if not args.keep_result_cache:
            # The final JSON and n-best file are now durable; discard the
            # temporary JSONL/checkpoint copy to reclaim disk space. Interrupted
            # runs keep this directory automatically for resume.
            shutil.rmtree(result_cache_dir, ignore_errors=True)
        print(f"[CUAD] Complete in {elapsed:.2f}s; results: {output_path}")
        print(f"[CUAD] Selected contracts: {len(selected_contract_ids):,}/{len(corpus['contracts']):,}")
        print(f"[CUAD] Stored memories: {stored_memories:,} (one isolated index per selected contract)")
        print(f"[CUAD] Chunk Hit@1: {aggregate['chunk']['hit_at_k']['1']}")
        print(f"[CUAD] Chunk Recall@10: {aggregate['chunk']['recall_at_k']['10']}")
        print(f"[CUAD] Complete answer-span coverage@10: {aggregate['answer_span_complete_at_k']['10']}")
        print(f"[CUAD] Atticus-compatible AUPR: {atticus_metrics['aupr']:.4f}")
        print(f"[CUAD] Atticus Precision@80% Recall: {atticus_metrics['prec_at_80_recall']:.4f}")
        print(f"[CUAD] Atticus Precision@90% Recall: {atticus_metrics['prec_at_90_recall']:.4f}")
        print(f"[CUAD] Atticus n-best predictions: {nbest_path}")
    finally:
        try:
            if not result_stream.closed:
                result_stream.flush()
                os.fsync(result_stream.fileno())
                result_stream.close()
        except Exception:
            pass
        if controller is not None:
            _close_controller(controller)
        if active_db_path is not None:
            shutil.rmtree(active_db_path.parent, ignore_errors=True)
        for name, value in original_settings.items():
            setattr(settings, name, value)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
