"""Conservative, read-only validation for annotation-bearing datasets.

This validator recognizes common question/answer span structures without
requiring one domain schema. Missing metadata remains unknown rather than
being silently interpreted as a negative answer.
"""
from __future__ import annotations

from collections import Counter
from typing import Any
import hashlib


def validate_annotations(
    data: Any, *, max_findings: int = 1000, max_depth: int = 64,
    max_nodes: int = 1000000
) -> dict[str, Any]:
    if min(max_findings, max_depth, max_nodes) < 1:
        raise ValueError("validation limits must be >= 1")
    stats = Counter()
    findings: list[dict[str, Any]] = []
    question_ids: Counter[str] = Counter()
    answer_lengths: list[int] = []
    context_lengths: list[int] = []
    consistency = Counter()
    visited_nodes = 0
    cycle_references = 0
    depth_limit_hits = 0
    traversal_budget_exhausted = False
    findings_omitted = 0
    active_containers: set[int] = set()

    def finding(kind: str, path: str, detail: str) -> None:
        nonlocal findings_omitted
        if len(findings) < max_findings:
            findings.append({"kind": kind, "path": path, "detail": detail})
        else:
            findings_omitted += 1

    def walk(node: Any, path: str = "$", context: str | None = None, depth: int = 0) -> None:
        nonlocal visited_nodes, cycle_references, depth_limit_hits, traversal_budget_exhausted
        if depth > max_depth:
            depth_limit_hits += 1
            return
        if visited_nodes >= max_nodes:
            traversal_budget_exhausted = True
            return
        visited_nodes += 1
        if isinstance(node, (dict, list)):
            node_id = id(node)
            if node_id in active_containers:
                cycle_references += 1
                finding("cyclic_reference", path, "A cyclic object reference was not traversed")
                return
            active_containers.add(node_id)
        else:
            node_id = None
        if isinstance(node, dict):
            local_context = node.get("context") if isinstance(node.get("context"), str) else context
            if isinstance(node.get("context"), str):
                context_lengths.append(len(node["context"]))
            if isinstance(node.get("qas"), list):
                stats["question_collections"] += 1

            # Recognize question-like records from annotation-bearing structure,
            # not solely from a required boolean flag.
            question_candidate = (
                "answers" in node or "is_impossible" in node or
                ("question" in node and ("id" in node or "answers" in node))
            )
            flag = node.get("is_impossible")
            answers = node.get("answers")
            if question_candidate:
                stats["questions"] += 1
                if isinstance(flag, bool):
                    stats["answerability_flags_valid"] += 1
                    stats["impossible_questions"] += int(flag)
                    stats["answerable_questions"] += int(not flag)
                elif "is_impossible" not in node:
                    consistency["missing_answerability_flag"] += 1
                    finding("missing_answerability_flag", path,
                            "Question has no is_impossible flag; answerability is unknown")
                else:
                    consistency["malformed_answerability_flag"] += 1
                    finding("malformed_answerability_flag", path,
                            f"is_impossible must be boolean, got {type(flag).__name__}")

                qid = node.get("id")
                if isinstance(qid, (str, int)) and not isinstance(qid, bool):
                    question_ids[f"{type(qid).__name__}:{qid}"] += 1
                elif "id" in node:
                    stats["malformed_question_ids"] += 1
                    finding("malformed_question_id", path,
                            "Question id must be a string or integer scalar")

                if not isinstance(answers, list):
                    consistency["question_missing_or_malformed_answer_list"] += 1
                    finding("question_missing_or_malformed_answer_list", path,
                            "Question answers field is missing or is not a list")
                elif isinstance(flag, bool):
                    if flag and answers:
                        consistency["impossible_with_nonempty_answers"] += 1
                        finding("impossible_with_nonempty_answers", path,
                                "is_impossible is true but answers is non-empty; review source semantics")
                    elif not flag and not answers:
                        consistency["answerable_with_empty_answers"] += 1
                        finding("answerable_with_empty_answers", path,
                                "is_impossible is false but answers is empty; review source semantics")

            if isinstance(answers, list):
                stats["answer_lists"] += 1
                if not answers:
                    stats["empty_answer_lists"] += 1
                for index, answer in enumerate(answers):
                    stats["answer_objects"] += 1
                    answer_path = f"{path}.answers[{index}]"
                    if not isinstance(answer, dict):
                        stats["malformed_answers"] += 1
                        finding("malformed_answer", answer_path,
                                "Answer entry is not an object")
                        continue
                    answer_text = answer.get("text")
                    start = answer.get("answer_start")
                    if isinstance(answer_text, str):
                        answer_lengths.append(len(answer_text))
                    if (isinstance(start, int) and not isinstance(start, bool)
                            and isinstance(answer_text, str) and isinstance(local_context, str)):
                        stats["offsets_checked"] += 1
                        if start < 0 or start + len(answer_text) > len(local_context):
                            stats["offsets_out_of_bounds"] += 1
                            finding("offset_out_of_bounds", answer_path,
                                    f"start={start}, answer_length={len(answer_text)}, context_length={len(local_context)}")
                        elif local_context[start:start + len(answer_text)] != answer_text:
                            stats["offset_text_mismatch"] += 1
                            finding("offset_text_mismatch", answer_path,
                                    "Context slice at answer_start does not equal answer text")
                        else:
                            stats["offsets_valid"] += 1
                    elif "answer_start" in answer or "text" in answer:
                        stats["offsets_unverifiable"] += 1
                        finding("offset_unverifiable", answer_path,
                                "Missing usable context, string answer text, or non-boolean integer answer_start")

            for key, value in node.items():
                child_context = local_context if key != "context" else context
                walk(value, f"{path}.{key}", child_context, depth + 1)
        elif isinstance(node, list):
            for index, value in enumerate(node):
                walk(value, f"{path}[{index}]", context, depth + 1)
        if node_id is not None:
            active_containers.discard(node_id)

    walk(data)
    duplicates = [(key, count) for key, count in question_ids.items() if count > 1]
    stats["unique_question_ids"] = len(question_ids)
    stats["duplicate_question_ids"] = len(duplicates)
    for key, count in duplicates:
        fingerprint = hashlib.sha256(key.encode("utf-8", "surrogatepass")).hexdigest()[:16]
        finding("duplicate_question_id", "$",
                f"Question ID fingerprint {fingerprint} occurs {count} times")

    consistency_keys = (
        "impossible_with_nonempty_answers",
        "answerable_with_empty_answers",
        "missing_answerability_flag",
        "malformed_answerability_flag",
        "question_missing_or_malformed_answer_list",
    )
    consistency_summary = {key: int(consistency.get(key, 0)) for key in consistency_keys}
    consistency_summary.update({
        "questions_evaluated": int(stats.get("questions", 0)),
        "questions_with_valid_flag": int(stats.get("answerability_flags_valid", 0)),
        "questions_with_valid_answer_list": int(stats.get("answer_lists", 0)),
        "status": ("not_evaluated" if not stats.get("questions", 0) else
                   "issues_found" if any(consistency_summary[key] for key in consistency_keys) else "consistent"),
    })

    return {
        "schema_detected": bool(stats["questions"] or stats["answer_objects"]),
        "count_semantics": "Recursive traversal of the parsed structured object subject to explicit depth/node limits. Field profiling is sampled independently; sampled field counts must not be compared with these annotation totals.",
        "traversal": {
            "visited_nodes": visited_nodes, "max_depth": max_depth, "max_nodes": max_nodes,
            "cycle_references": cycle_references, "depth_limit_hits": depth_limit_hits,
            "budget_exhausted": traversal_budget_exhausted,
            "truncated": bool(cycle_references or depth_limit_hits or traversal_budget_exhausted),
        },
        "answerability_consistency": consistency_summary,
        "counts": dict(stats),
        "offset_validation": {
            "checked": stats["offsets_checked"], "valid": stats["offsets_valid"],
            "text_mismatch": stats["offset_text_mismatch"],
            "out_of_bounds": stats["offsets_out_of_bounds"],
            "unverifiable": stats["offsets_unverifiable"],
            "valid_rate": round(stats["offsets_valid"] / stats["offsets_checked"], 6)
            if stats["offsets_checked"] else None,
            "note": "Offsets are checked as decoded Unicode character indices. Byte-offset and normalization hypotheses are not silently applied.",
        },
        "distributions": {
            "answer_length_chars": _distribution(answer_lengths),
            "context_length_chars": _distribution(context_lengths),
        },
        "findings": findings,
        "findings_truncated": findings_omitted > 0,
        "findings_omitted": findings_omitted,
    }


def _distribution(values: list[int]) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    ordered = sorted(values)

    def percentile(p: float) -> int:
        return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * p))]

    return {
        "count": len(values), "min": ordered[0], "p50": percentile(.50),
        "p90": percentile(.90), "p99": percentile(.99), "max": ordered[-1],
        "mean": round(sum(values) / len(values), 2),
    }
