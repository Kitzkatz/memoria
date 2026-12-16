"""CLI entry point: python -m benchmark.probulator."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .profiler import DatasetProbulator, ProfileOptions
from .report import write_reports


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="memoria-probulate",
        description="Read-only dataset reconnaissance. Writes a compact JSON profile and detailed Markdown adapter report.",
    )
    parser.add_argument("path", help="Dataset file or directory to scan")
    parser.add_argument("-o", "--output-dir", default="./probulator-output", help="Report directory (default: ./probulator-output)")
    parser.add_argument("--name", default="dataset_profile", help="Output filename stem")
    parser.add_argument("--include", action="append", default=[], dest="include_globs", help="Include glob; repeatable, e.g. '**/*.jsonl'")
    parser.add_argument("--exclude", action="append", default=[], dest="exclude_globs", help="Exclude glob; repeatable")
    parser.add_argument("--exclude-dir", action="append", default=[], help="Additional directory name to skip")
    parser.add_argument("--no-recursive", action="store_true", help="Only inspect direct children")
    parser.add_argument("--max-files", type=int, default=10000)
    parser.add_argument("--max-file-mb", type=int, default=64)
    parser.add_argument("--max-text-mb", type=int, default=2)
    parser.add_argument("--sample-rows", type=int, default=250)
    parser.add_argument("--max-fields", type=int, default=500)
    parser.add_argument("--max-reconciliation-pairs", type=int, default=50000,
                        help="Maximum file pairs compared for schema/identity reconciliation")
    parser.add_argument("--include-values", action="store_true", help="Include sample values (sensitive values are still redacted by key/pattern)")
    parser.add_argument("--hash-list", "--verbose-hashes", dest="include_hashes", action="store_true",
                        help="Include full SHA-256 and per-value hash lists (default reports compact fingerprints and counts)")
    parser.add_argument("--json-only", action="store_true", help="Write JSON only")
    parser.add_argument("--quiet", action="store_true", help="Print only output paths and final counts")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        opts = ProfileOptions(
            recursive=not args.no_recursive,
            include_globs=tuple(args.include_globs), exclude_globs=tuple(args.exclude_globs),
            exclude_dirs=tuple(set(ProfileOptions().exclude_dirs) | set(args.exclude_dir)),
            max_files=args.max_files, max_file_bytes=args.max_file_mb * 1024 * 1024,
            max_text_chars=args.max_text_mb * 1024 * 1024, sample_rows=args.sample_rows,
            max_fields=args.max_fields, max_reconciliation_pairs=args.max_reconciliation_pairs,
            include_values=args.include_values, include_hashes=args.include_hashes,
        )
        profile = DatasetProbulator(args.path, opts).scan()
        json_path, md_path = write_reports(profile, args.output_dir, args.name)
        if args.json_only:
            md_path.unlink(missing_ok=True)
        s = profile["summary"]
        if args.quiet:
            print(f"Scanned {s['files_discovered']} files: {s['files_ok']} ok, {s['files_partial']} partial, {s['files_skipped']} skipped, {s['files_error']} errors.")
            print(f"JSON: {json_path}")
            if not args.json_only: print(f"Report: {md_path}")
        else:
            print("Memoria Dataset Probulator")
            print(f"  Source: {profile['source']['path']}")
            print(f"  Files: {s['files_discovered']} | ok {s['files_ok']} | partial {s['files_partial']} | skipped {s['files_skipped']} | errors {s['files_error']}")
            print(f"  Formats: {json.dumps(profile['dataset_assessment']['format_mix'], sort_keys=True)}")
            print(f"  Ingestion shape: {profile['dataset_assessment']['likely_ingestion_style']}")
            print(f"  Reports: {json_path}" + (f" ; {md_path}" if not args.json_only else ""))
        return 0 if s["files_error"] == 0 else 2
    except (OSError, ValueError) as exc:
        print(f"probulator: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
