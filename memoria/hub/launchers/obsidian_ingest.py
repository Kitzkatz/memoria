"""Ingest an Obsidian vault:  python hub/launchers/obsidian_ingest.py --vault PATH [--stats-only]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vault", required=True)
    p.add_argument("--max-chars", type=int, default=512)
    p.add_argument("--no-templates", action="store_true", help="Exclude template notes")
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--skip-embedding-build", action="store_true")
    p.add_argument("--stats-only", action="store_true", help="Parse and report; do not touch storage")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    vault = Path(args.vault).expanduser()
    if not vault.is_dir():
        print(f"[obsidian] vault not found: {vault}", file=sys.stderr)
        return 2

    try:
        from benchmark.obsidian.adapter import ObsidianAdapter
    except ImportError as exc:
        print(f"[obsidian] a required package is missing: {exc}. Install it (e.g. `pip install obsidiantools` / "
              "`obsidian-parser`) and retry.", file=sys.stderr)
        return 2

    adapter = ObsidianAdapter(
        vault, max_chars=args.max_chars, include_templates=not args.no_templates)
    stats = adapter.stats()
    print("[obsidian] vault statistics:")
    print(json.dumps(stats, indent=2, default=str), flush=True)
    if args.stats_only:
        return 0

    from shared.memory_interface import MemoryInterface

    memory = MemoryInterface()
    total = int(stats.get("records") or 0) or None
    print(f"[obsidian] ingesting into the configured database (total={total or 'unknown'})", flush=True)
    stored = adapter.load_into_memory(
        memory, batch_size=args.batch_size, skip_embedding_build=args.skip_embedding_build)
    print(f"[obsidian] stored {stored} records", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
