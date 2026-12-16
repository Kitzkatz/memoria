"""Read-only integrity check of a CUAD benchmark result file.

Answers: does the persisted result set account for every expected question,
exactly once?  It never writes, deletes or modifies anything.

    python tools/verify_cuad_results.py RESULT.json [--questions CUADv1.json]

Without --questions only internal consistency is checked (count, duplicates,
question_count field).  With the dataset, the id set is compared to the
dataset's, reporting missing and unexpected ids.  Exit code 0 = consistent,
1 = problems found, 2 = unreadable input.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path


def expected_ids(dataset_path: Path) -> list[str]:
    data = json.loads(dataset_path.read_text(encoding="utf-8"))["data"]
    return [qa["id"] for c in data for p in c["paragraphs"] for qa in p["qas"]]


def check(result: dict, expected: list[str] | None = None) -> dict:
    records = result.get("records")
    if not isinstance(records, list):
        raise ValueError("result has no 'records' list")
    ids = [r.get("question_id") if isinstance(r, dict) else None for r in records]
    counts = collections.Counter(i for i in ids if i)
    report = {
        "records": len(records),
        "records_without_question_id": sum(1 for i in ids if not i),
        "unique_question_ids": len(counts),
        "duplicate_question_ids": sorted(k for k, v in counts.items() if v > 1),
        "question_count_field": result.get("question_count"),
    }
    problems = []
    if report["records_without_question_id"]:
        problems.append("records missing question_id")
    if report["duplicate_question_ids"]:
        problems.append("duplicate question ids")
    field = report["question_count_field"]
    if field is not None and field != len(records):
        problems.append(f"question_count field ({field}) != records ({len(records)})")
    if expected is not None:
        want = set(expected)
        report["expected_questions"] = len(expected)
        report["expected_unique_ids"] = len(want)
        report["missing"] = sorted(want - set(counts))
        report["unexpected"] = sorted(set(counts) - want)
        if report["missing"]:
            problems.append(f"{len(report['missing'])} expected questions missing")
        if report["unexpected"]:
            problems.append(f"{len(report['unexpected'])} unexpected question ids")
    report["problems"] = problems
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("result", type=Path)
    parser.add_argument("--questions", type=Path, default=None, help="CUADv1.json to compare against")
    args = parser.parse_args(argv)
    try:
        result = json.loads(args.result.read_text(encoding="utf-8"))
        expected = expected_ids(args.questions) if args.questions else None
        report = check(result, expected)
    except (OSError, ValueError, KeyError) as exc:
        print(f"cannot verify: {exc}", file=sys.stderr)
        return 2
    for key in ("records", "unique_question_ids", "question_count_field",
                "expected_questions", "expected_unique_ids", "records_without_question_id"):
        if key in report:
            print(f"{key}: {report[key]}")
    for key in ("duplicate_question_ids", "missing", "unexpected"):
        if report.get(key):
            print(f"{key}: {len(report[key])} (first: {report[key][:3]})")
    print("RESULT:", "CONSISTENT" if not report["problems"] else "PROBLEMS: " + "; ".join(report["problems"]))
    return 0 if not report["problems"] else 1


if __name__ == "__main__":
    sys.exit(main())
