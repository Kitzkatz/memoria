"""Ingest a git repository:  python hub/launchers/github_ingest.py --repo PATH --name NAME [--stats-only]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--stats-only", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    repo = Path(args.repo).expanduser()
    if not repo.is_dir():
        print(f"[github] repository folder not found: {repo}", file=sys.stderr)
        return 2

    from benchmark.github.adapter import GitHubAdapter

    adapter = GitHubAdapter(str(repo), args.name)
    records = adapter.records()
    counts = {}
    for record in records:
        kind = (record.get("metadata") or {}).get("record_type", "unknown")
        counts[kind] = counts.get(kind, 0) + 1
    print(f"[github] {args.name}: {len(records)} records {json.dumps(counts, sort_keys=True)}", flush=True)
    if args.stats_only:
        return 0

    from shared.memory_interface import MemoryInterface

    memory = MemoryInterface()
    stored = 0
    for start in range(0, len(records), args.batch_size):
        chunk = records[start:start + args.batch_size]
        texts = [r["text"] for r in chunk]
        metas = [r["metadata"] for r in chunk]
        memory.store_many(texts, metas)
        stored += len(chunk)
        print(f"[github] stored {stored}/{len(records)} ({stored * 100 // max(1, len(records))}%)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
