"""Bounded, format-aware dataset reconnaissance for Memoria adapters.

The probulator is deliberately read-only. It profiles source data and emits an
adapter-oriented plan; it never changes source files or writes to Memoria.
Core parsing uses the standard library. Optional formats are enabled only when
the corresponding dependency is installed.
"""
from __future__ import annotations

import csv
import gzip
import io
import os
from itertools import islice
import html.parser
import json
import math
import re
import sqlite3
import tarfile
import zipfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

from .archives import inspect_archive
from .validation import validate_annotations
from .reconciliation import reconcile_files, sha256_file, identity_signatures

SUPPORTED = {
    ".json", ".jsonl", ".ndjson", ".csv", ".tsv", ".txt", ".md",
    ".xml", ".html", ".htm", ".yaml", ".yml", ".toml", ".pdf",
    ".docx", ".xlsx", ".xlsm", ".parquet", ".sqlite", ".sqlite3", ".db",
    ".zip", ".tar", ".tar.gz", ".tar.bz2", ".tar.xz", ".tgz", ".tbz2", ".txz",
}
DEFAULT_EXCLUDES = {
    ".git", ".hg", ".svn", "__pycache__", ".venv", "venv", "node_modules",
    ".idea", ".vscode", "cache", "caches", "logs", "tmp", "temp",
}
SENSITIVE_KEY = re.compile(r"(name|email|phone|address|dob|birth|ssn|mrn|patient|subject|account|token|secret|password|identifier|(?:^|_)id(?:$|_)|uuid|guid)", re.I)
TEXT_KEY = re.compile(r"(text|note|content|description|narrative|body|clause|answer|document|transcript|message|comment|history|report)", re.I)
EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d .()/-]{7,}\d)(?!\w)")


@dataclass(frozen=True)
class ProfileOptions:
    recursive: bool = True
    include_globs: tuple[str, ...] = ()
    exclude_globs: tuple[str, ...] = ()
    exclude_dirs: tuple[str, ...] = tuple(sorted(DEFAULT_EXCLUDES))
    max_files: int = 10000
    max_file_bytes: int = 64 * 1024 * 1024
    max_text_chars: int = 2_000_000
    sample_rows: int = 250
    max_fields: int = 500
    max_examples: int = 3
    max_reconciliation_pairs: int = 50000
    include_values: bool = False
    include_hashes: bool = False
    follow_symlinks: bool = False

    def __post_init__(self):
        for name in ("max_files", "max_file_bytes", "max_text_chars", "sample_rows", "max_fields", "max_examples", "max_reconciliation_pairs"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")


class _TextCollector(html.parser.HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.tags: Counter[str] = Counter()
        self.links = 0
        self.tables = 0
        self._table_depth = 0

    def handle_starttag(self, tag, attrs):
        self.tags[tag] += 1
        if tag == "a": self.links += 1
        if tag == "table": self.tables += 1

    def handle_data(self, data):
        if data.strip(): self.parts.append(data.strip())


def _kind(value: Any) -> str:
    if value is None: return "null"
    if isinstance(value, bool): return "boolean"
    if isinstance(value, int): return "integer"
    if isinstance(value, float): return "number"
    if isinstance(value, str):
        s = value.strip()
        if not s: return "empty_string"
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[T ].*)?", s): return "datetime_like"
        if EMAIL.fullmatch(s): return "email_like"
        return "string"
    if isinstance(value, dict): return "object"
    if isinstance(value, (list, tuple)): return "array"
    return type(value).__name__


def _safe_example(value: Any, key: str, include_values: bool) -> Any:
    # Explicit value inclusion never overrides identifier/PII protections.
    if SENSITIVE_KEY.search(key):
        return "[redacted]"
    if isinstance(value, str):
        if EMAIL.search(value) or (PHONE.search(value) and 10 <= len(re.sub(r"\D", "", value)) <= 15 and not re.match(r"^\d{4}-\d{2}-\d{2}", value)):
            return "[redacted]"
        if not include_values:
            if TEXT_KEY.search(key):
                return f"[text omitted; {len(value)} chars]"
            return value[:100] + ("…" if len(value) > 100 else "")
        return value[:500] + ("…" if len(value) > 500 else "")
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    # Containers are represented structurally; their child fields are profiled
    # separately so include_values cannot dump nested identifiers or PII.
    if isinstance(value, (dict, list)):
        return f"<{_kind(value)}; {len(value)} items>"
    return f"<{_kind(value)}>"


class _FieldAccumulator:
    """Collect bounded field statistics plus record-level presence signals."""

    def __init__(self, options: ProfileOptions):
        self.options = options
        self.stats: dict[str, dict[str, Any]] = {}
        self.record_count = 0
        self._current_paths: set[str] = set()

    def add_record(self, record: Any):
        self.record_count += 1
        self._current_paths = set()
        if isinstance(record, dict):
            self._walk(record, "", 0)
        elif isinstance(record, list):
            self._walk(record, "$", 0)
        else:
            self._add("$", record)
        for path in self._current_paths:
            self.stats[path]["present_records"] += 1

    def _walk(self, value: Any, prefix: str, depth: int):
        if depth > 8:
            return
        if isinstance(value, dict):
            for key, child in list(value.items())[: self.options.max_fields]:
                path = f"{prefix}.{key}" if prefix else str(key)
                self._add(path, child)
                if isinstance(child, (dict, list)):
                    self._walk(child, path, depth + 1)
        elif isinstance(value, list):
            for child in value[: min(len(value), 20)]:
                path = prefix + "[]"
                self._add(path, child)
                if isinstance(child, (dict, list)):
                    self._walk(child, path, depth + 1)

    def _add(self, path: str, value: Any):
        if path not in self.stats and len(self.stats) >= self.options.max_fields:
            return
        stat = self.stats.setdefault(path, {
            "observed": 0, "types": Counter(), "nulls": 0, "empty": 0,
            "distinct_sample": set(), "examples": [], "present_records": 0,
            "numeric_count": 0, "numeric_min": None, "numeric_max": None,
            "numeric_mean": None, "string_length_count": 0,
            "string_length_min": None, "string_length_max": None,
            "string_length_sum": 0, "container_size_count": 0,
            "container_size_min": None, "container_size_max": None,
            "boolean_true": 0, "boolean_false": 0,
            "datetime_count": 0, "datetime_aware": 0, "datetime_naive": 0,
            "datetime_parse_failures": 0, "datetime_aware_min": None,
            "datetime_aware_max": None, "datetime_naive_min": None,
            "datetime_naive_max": None,
        })
        self._current_paths.add(path)
        stat["observed"] += 1
        kind = _kind(value)
        stat["types"][kind] += 1
        if value is None:
            stat["nulls"] += 1
        if value == "":
            stat["empty"] += 1
        key = path.rsplit(".", 1)[-1].replace("[]", "")
        sensitive = bool(SENSITIVE_KEY.search(key))
        if isinstance(value, bool):
            stat["boolean_true"] += int(value)
            stat["boolean_false"] += int(not value)
        elif isinstance(value, (int, float)) and not sensitive:
            try:
                numeric_value = float(value)
            except (OverflowError, ValueError):
                numeric_value = None
            if numeric_value is not None and math.isfinite(numeric_value):
                previous_count = stat["numeric_count"]
                stat["numeric_count"] += 1
                stat["numeric_min"] = value if stat["numeric_min"] is None else min(stat["numeric_min"], value)
                stat["numeric_max"] = value if stat["numeric_max"] is None else max(stat["numeric_max"], value)
                previous_mean = stat["numeric_mean"]
                stat["numeric_mean"] = numeric_value if previous_mean is None else (
                    previous_mean * (previous_count / stat["numeric_count"])
                    + numeric_value / stat["numeric_count"]
                )
        if isinstance(value, str):
            length = len(value)
            stat["string_length_count"] += 1
            stat["string_length_min"] = length if stat["string_length_min"] is None else min(stat["string_length_min"], length)
            stat["string_length_max"] = length if stat["string_length_max"] is None else max(stat["string_length_max"], length)
            stat["string_length_sum"] += length
        temporal_value = None
        if isinstance(value, datetime):
            temporal_value = value
        elif isinstance(value, date):
            temporal_value = datetime.combine(value, datetime.min.time())
        elif isinstance(value, str) and kind == "datetime_like":
            try:
                temporal_value = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
            except ValueError:
                stat["datetime_parse_failures"] += 1
        if temporal_value is not None:
            stat["datetime_count"] += 1
            if temporal_value.tzinfo is not None and temporal_value.utcoffset() is not None:
                stat["datetime_aware"] += 1
                normalized_dt = temporal_value.astimezone(timezone.utc)
                stat["datetime_aware_min"] = normalized_dt if stat["datetime_aware_min"] is None else min(stat["datetime_aware_min"], normalized_dt)
                stat["datetime_aware_max"] = normalized_dt if stat["datetime_aware_max"] is None else max(stat["datetime_aware_max"], normalized_dt)
            else:
                stat["datetime_naive"] += 1
                stat["datetime_naive_min"] = temporal_value if stat["datetime_naive_min"] is None else min(stat["datetime_naive_min"], temporal_value)
                stat["datetime_naive_max"] = temporal_value if stat["datetime_naive_max"] is None else max(stat["datetime_naive_max"], temporal_value)
        if isinstance(value, (dict, list)):
            size = len(value)
            stat["container_size_count"] += 1
            stat["container_size_min"] = size if stat["container_size_min"] is None else min(stat["container_size_min"], size)
            stat["container_size_max"] = size if stat["container_size_max"] is None else max(stat["container_size_max"], size)
        try:
            fingerprint = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)[:300]
        except Exception:
            fingerprint = repr(value)[:300]
        stat["distinct_sample"].add(fingerprint)
        if len(stat["examples"]) < self.options.max_examples:
            example = _safe_example(value, key, self.options.include_values)
            if example not in stat["examples"]:
                stat["examples"].append(example)

    def result(self) -> list[dict[str, Any]]:
        rows = []
        for path, stat in sorted(self.stats.items()):
            key = path.rsplit(".", 1)[-1].replace("[]", "")
            types = dict(stat["types"])
            roles = []
            normalized_path = path.replace("$.", "").casefold()
            cuad_roles = {
                "title": "document_identity_candidate",
                "paragraphs": "document_paragraph_collection",
                "paragraphs[].context": "context_text_candidate",
                "paragraphs[].qas": "question_annotation_collection",
                "paragraphs[].qas[].id": "question_identity_candidate",
                "paragraphs[].qas[].question": "question_text_candidate",
                "paragraphs[].qas[].is_impossible": "answerability_flag",
                "paragraphs[].qas[].answers": "nested_annotation_collection",
                "paragraphs[].qas[].answers[]": "answer_annotation",
                "paragraphs[].qas[].answers[].text": "answer_span_text",
                "paragraphs[].qas[].answers[].answer_start": "answer_span_offset",
            }
            semantic_role = cuad_roles.get(normalized_path)
            if semantic_role:
                roles.append(semantic_role)
            elif key == "title":
                roles.append("document_identity_candidate")
            elif _is_identity_field_name(key):
                roles.append("identifier_candidate")

            is_answer_offset = key == "answer_start" or normalized_path.endswith(".answer_start")
            is_answer_collection = key == "answers" or normalized_path.endswith(".answers[]")
            is_answer_span = key == "text" and ".answers[]." in normalized_path
            if is_answer_offset:
                roles.append("numeric_offset_metadata")
            elif is_answer_collection:
                roles.append("nested_annotation_collection" if key == "answers" else "answer_annotation")
            elif is_answer_span:
                roles.append("answer_span_text")
            elif key == "question":
                roles.append("question_text_candidate")
                roles.append("text_content_candidate")
            elif TEXT_KEY.search(key) and key != "answers":
                roles.append("text_content_candidate")
            if re.search(r"(time|date|timestamp|created|updated|_at)$", key, re.I) or any(name in types for name in ("datetime_like", "datetime", "date")):
                roles.append("temporal_candidate")
            if any(name in types for name in ("integer", "number")) and not is_answer_offset:
                roles.append("numeric_candidate")
            if "boolean" in types:
                roles.append("boolean_flag_candidate")
            if sensitive := bool(SENSITIVE_KEY.search(key)):
                roles.append("sensitive_field_review")
            if len([name for name in types if name not in ("null", "empty_string")]) > 1:
                roles.append("mixed_type_observed")
            numeric = None
            if stat["numeric_count"] and not sensitive:
                numeric = {
                    "count": stat["numeric_count"], "min": stat["numeric_min"],
                    "max": stat["numeric_max"],
                    "mean": round(stat["numeric_mean"], 6) if math.isfinite(stat["numeric_mean"]) else None,
                }
            string_lengths = None
            if stat["string_length_count"]:
                string_lengths = {
                    "count": stat["string_length_count"],
                    "min": stat["string_length_min"], "max": stat["string_length_max"],
                    "mean": round(stat["string_length_sum"] / stat["string_length_count"], 2),
                }
            container_sizes = None
            if stat["container_size_count"]:
                container_sizes = {
                    "count": stat["container_size_count"],
                    "min": stat["container_size_min"], "max": stat["container_size_max"],
                }
            temporal = None
            if stat["datetime_count"] or stat["datetime_parse_failures"]:
                temporal = {
                    "count": stat["datetime_count"],
                    "timezone_aware_count": stat["datetime_aware"],
                    "timezone_naive_count": stat["datetime_naive"],
                    "parse_failures": stat["datetime_parse_failures"],
                }
                if not sensitive:
                    temporal.update({
                        "earliest_utc": stat["datetime_aware_min"].isoformat() if stat["datetime_aware_min"] else None,
                        "latest_utc": stat["datetime_aware_max"].isoformat() if stat["datetime_aware_max"] else None,
                        "earliest_naive": stat["datetime_naive_min"].isoformat() if stat["datetime_naive_min"] else None,
                        "latest_naive": stat["datetime_naive_max"].isoformat() if stat["datetime_naive_max"] else None,
                    })
            missing = max(0, self.record_count - stat["present_records"])
            rows.append({
                "path": path, "observed": stat["observed"], "types": types,
                "mixed_types": len([name for name in types if name not in ("null", "empty_string")]) > 1,
                "role_hints": list(dict.fromkeys(roles)), "null_count": stat["nulls"],
                "empty_count": stat["empty"],
                "null_rate": round(stat["nulls"] / stat["observed"], 4) if stat["observed"] else 0,
                "sampled_records": self.record_count,
                "present_records": stat["present_records"], "missing_records": missing,
                "record_presence_rate": round(stat["present_records"] / self.record_count, 4) if self.record_count else 0,
                "missing_rate": round(missing / self.record_count, 4) if self.record_count else 0,
                "distinct_in_sample": len(stat["distinct_sample"]),
                "numeric_summary": numeric, "string_length_summary": string_lengths,
                "container_size_summary": container_sizes, "temporal_summary": temporal,
                "boolean_counts": {"true": stat["boolean_true"], "false": stat["boolean_false"]}
                if stat["boolean_true"] or stat["boolean_false"] else None,
                "examples": stat["examples"],
            })
        return rows


def _is_identity_field_name(key: str) -> bool:
    normalized = key.casefold()
    return normalized in {"id", "uuid", "guid", "title"} or normalized.endswith(("_id", "_uuid", "_guid", "_key", "_ref"))


@dataclass
class _FileResult:
    path: str
    extension: str
    status: str = "ok"
    format: str = "unknown"
    bytes: int = 0
    records_sampled: int = 0
    records_total: int | None = None
    truncated: bool = False
    fields: list[dict[str, Any]] = field(default_factory=list)
    structure: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    text_chars: int = 0
    content_sha256: str | None = None


class DatasetProbulator:
    """Read-only dataset scanner that emits reusable adapter intelligence."""

    def __init__(self, path: str | Path, options: ProfileOptions | None = None):
        self.root = Path(path).expanduser().resolve()
        self.options = options or ProfileOptions()
        if not self.root.exists(): raise FileNotFoundError(self.root)

    def scan(self) -> dict[str, Any]:
        started = time.perf_counter()
        paths = list(islice(self._discover(), self.options.max_files + 1))
        limited = len(paths) > self.options.max_files
        paths = paths[: self.options.max_files]
        results = [self._scan_file(p) for p in paths]
        ext_counts = Counter(r.extension or "[none]" for r in results)
        status_counts = Counter(r.status for r in results)
        total_bytes = sum(r.bytes for r in results)
        recommendations = self._recommend(results)
        profile = {
            "probulator_version": "1.6.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source": {"path": str(self.root), "kind": "directory" if self.root.is_dir() else "file"},
            "scan_options": asdict(self.options),
            "summary": {
                "files_discovered": len(paths), "file_limit_reached": limited,
                "files_ok": status_counts.get("ok", 0), "files_partial": status_counts.get("partial", 0),
                "files_skipped": status_counts.get("skipped", 0), "files_error": status_counts.get("error", 0),
                "total_bytes_scanned": total_bytes, "extensions": dict(ext_counts),
                "elapsed_seconds": round(time.perf_counter() - started, 3),
            },
            "dataset_assessment": self._assess(results),
            "files": [asdict(r) for r in results],
            "reconciliation": reconcile_files(
                [asdict(r) for r in results],
                max_file_pairs=self.options.max_reconciliation_pairs,
            ),
            "ingestion_recommendations": recommendations,
            "domain_hints": self._domain_hints(results),
            "memoria_record_blueprint": self._blueprint(results),
            "limitations": [
                "Counts and field statistics are sample-based when a file or row limit is reached.",
                "Optional formats are only deeply parsed when their libraries are installed.",
                "The profile is advisory; validate adapter semantics against source documentation and task requirements.",
                "Archive members are inventoried without extraction; nested JSON/JSONL inspection is bounded by safety limits.",
                "Offset validation uses decoded Unicode character indices; it does not guess byte offsets or normalize source text.",
                "No source data is modified and no Memoria records are stored.",
            ],
        }
        if not self.options.include_hashes:
            from .reconciliation import compact_hash_output
            compact_hash_output(profile)
        else:
            profile["reconciliation"]["hash_detail"] = "full"
        return profile

    def _discover(self) -> Iterator[Path]:
        if self.root.is_file():
            yield self.root
            return
        if self.options.recursive:
            for current, dirs, files in os.walk(self.root, followlinks=self.options.follow_symlinks):
                dirs[:] = sorted(d for d in dirs if d not in self.options.exclude_dirs
                                 and (self.options.follow_symlinks or not (Path(current) / d).is_symlink()))
                for filename in sorted(files):
                    p = Path(current) / filename
                    yield from self._eligible_path(p)
        else:
            for p in sorted(self.root.iterdir()):
                if p.is_file(): yield from self._eligible_path(p)

    def _eligible_path(self, path: Path):
        try:
            if path.is_symlink() and not self.options.follow_symlinks: return
            if self.options.include_globs and not any(path.match(g) for g in self.options.include_globs): return
            if any(path.match(g) for g in self.options.exclude_globs): return
            yield path
        except (OSError, ValueError):
            return

    def _scan_file(self, path: Path) -> _FileResult:
        try:
            size = path.stat().st_size
            extension = self._extension(path)
            result = _FileResult(path=str(path.relative_to(self.root)) if self.root.is_dir() else path.name,
                                 extension=extension, bytes=size)
            if size <= self.options.max_file_bytes:
                result.content_sha256 = sha256_file(path, max_bytes=self.options.max_file_bytes)
            if size > self.options.max_file_bytes:
                result.status = "skipped"; result.warnings.append("File exceeds max_file_bytes; increase the limit to inspect it.")
                return result
            ext = result.extension
            dispatch = {
                ".json": self._json, ".json.gz": self._json, ".jsonl": self._jsonl, ".jsonl.gz": self._jsonl,
                ".ndjson": self._jsonl, ".ndjson.gz": self._jsonl,
                ".csv": self._delimited, ".csv.gz": self._delimited, ".tsv": self._delimited, ".tsv.gz": self._delimited,
                ".txt": self._plain_text, ".txt.gz": self._plain_text, ".md": self._plain_text,
                ".xml": self._xml, ".xml.gz": self._xml, ".html": self._html, ".htm": self._html,
                ".yaml": self._yaml, ".yml": self._yaml, ".toml": self._toml,
                ".pdf": self._pdf, ".docx": self._docx,
                ".xlsx": self._xlsx, ".xlsm": self._xlsx, ".parquet": self._parquet,
                ".sqlite": self._sqlite, ".sqlite3": self._sqlite, ".db": self._sqlite,
                ".zip": self._archive, ".tar": self._archive, ".tar.gz": self._archive, ".tar.bz2": self._archive, ".tar.xz": self._archive, ".tgz": self._archive, ".tbz2": self._archive, ".txz": self._archive,
            }
            parser = dispatch.get(ext)
            if parser is None:
                result.status = "skipped"; result.format = "unsupported"
                result.warnings.append("No built-in parser for this extension; file metadata is retained.")
                return result
            parser(path, result)
            return result
        except Exception as exc:
            return _FileResult(path=str(path), extension=path.suffix.lower(), status="error", error=f"{type(exc).__name__}: {exc}")

    @staticmethod
    def _extension(path: Path) -> str:
        name = path.name.lower()
        for suffix in (".jsonl.gz", ".ndjson.gz", ".json.gz", ".csv.gz", ".tsv.gz", ".xml.gz", ".txt.gz", ".tar.gz", ".tar.bz2", ".tar.xz"):
            if name.endswith(suffix): return suffix
        return path.suffix.lower()

    def _read_text(self, path: Path, result: _FileResult, *, enforce_text_limit: bool = True) -> str:
        if result.extension.endswith(".gz"):
            with gzip.open(path, "rb") as handle:
                raw = handle.read(self.options.max_file_bytes + 1)
            if len(raw) > self.options.max_file_bytes:
                raw = raw[: self.options.max_file_bytes]
                result.truncated = True
                result.warnings.append("Decompressed byte limit reached; remaining content was not parsed.")
        else:
            raw = path.read_bytes()[: self.options.max_file_bytes]
        text = raw.decode("utf-8-sig", errors="replace")
        if enforce_text_limit and len(text) > self.options.max_text_chars:
            text = text[: self.options.max_text_chars]
            result.truncated = True
            result.warnings.append("Text character limit reached; remaining content was not parsed.")
        result.text_chars = len(text)
        return text

    def _records(self, records: Iterable[Any], result: _FileResult, fmt: str, total: int | None = None):
        acc = _FieldAccumulator(self.options)
        count = 0
        for item in records:
            if count >= self.options.sample_rows:
                result.truncated = True
                break
            acc.add_record(item); count += 1
        result.format = fmt; result.records_sampled = count
        result.records_total = total
        result.fields = acc.result()

    def _json(self, path, r):
        text = self._read_text(path, r, enforce_text_limit=False); data = json.loads(text)
        if isinstance(data, list): records = data; total = len(data)
        elif isinstance(data, dict):
            # Common dataset wrappers: profile the record collection, retain wrapper metadata.
            candidates = [(k, v) for k, v in data.items() if isinstance(v, list) and v and isinstance(v[0], dict)]
            if candidates:
                key, records = max(candidates, key=lambda kv: len(kv[1]))
                r.structure["record_collection_key"] = key
                r.structure["top_level_keys"] = list(data.keys())[:100]
                r.structure["wrapper_keys"] = [k for k in data if k != key]
                total = len(records)
            else: records = [data]; total = 1
        else: records = [data]; total = 1
        self._records(records, r, "json", total)
        r.structure["root_type"] = _kind(data)
        r.structure["identity_signatures"] = identity_signatures(data)
        annotation_validation = validate_annotations(data)
        if annotation_validation["schema_detected"]:
            r.structure["annotation_validation"] = annotation_validation

    def _jsonl(self, path, r):
        text = self._read_text(path, r, enforce_text_limit=False); records = []
        for line_no, line in enumerate(text.splitlines(), 1):
            if not line.strip(): continue
            try: records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                r.warnings.append(f"Invalid JSON on line {line_no}: {exc.msg}"); continue
            if len(records) > self.options.sample_rows: break
        total = sum(1 for line in text.splitlines() if line.strip()) if not r.truncated else None
        self._records(records, r, "jsonl", total)
        r.structure["identity_signatures"] = identity_signatures(records[:self.options.sample_rows], scope="sampled_records")
        if r.records_sampled >= self.options.sample_rows: r.truncated = True

    def _delimited(self, path, r):
        text = self._read_text(path, r, enforce_text_limit=False)
        delimiter = "\t" if r.extension in (".tsv", ".tsv.gz") else None
        if delimiter is None:
            try: delimiter = csv.Sniffer().sniff(text[:8192], delimiters=",;|\t").delimiter
            except csv.Error: delimiter = ","
        reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter)
        headers = reader.fieldnames or []
        rows = []
        for row in reader:
            rows.append(row)
            if len(rows) > self.options.sample_rows: break
        total = None if r.truncated else max(0, sum(1 for line in text.splitlines() if line.strip()) - 1)
        self._records(rows, r, "tsv" if delimiter == "\t" else "csv", total)
        r.structure["identity_signatures"] = identity_signatures(rows[:self.options.sample_rows], scope="sampled_records")
        r.structure.update({"delimiter": repr(delimiter), "columns": headers, "column_count": len(headers), "header_present": bool(headers)})
        if len(rows) > self.options.sample_rows: r.truncated = True


    def _archive(self, path, r):
        """Inventory archive members without extracting files to disk."""
        inventory = inspect_archive(path, max_members=self.options.max_files,
                                    max_uncompressed_bytes=512 * 1024 * 1024,
                                    max_member_bytes=self.options.max_file_bytes)
        r.format = "archive"
        r.structure = inventory
        r.warnings.extend(inventory["warnings"])
        r.records_total = inventory["member_count"]
        r.records_sampled = min(inventory["member_count"], self.options.max_files)
        # Inspect bounded JSON/JSONL members in memory. Other member formats remain
        # inventoried and can be scanned separately by pointing the tool at them.
        if not inventory["safe_to_inspect_with_limits"]:
            r.status = "partial"
            return
        nested = []
        total_read = 0
        def inspect_bytes(member_name, raw):
            nonlocal total_read
            ext = self._extension(Path(member_name))
            if ext not in (".json", ".jsonl", ".ndjson"):
                return None
            if len(raw) > self.options.max_file_bytes or total_read + len(raw) > 128 * 1024 * 1024:
                return {"name": member_name, "status": "skipped", "reason": "Nested JSON read budget exceeded"}
            total_read += len(raw)
            try:
                if ext == ".json":
                    data = json.loads(raw.decode("utf-8-sig"))
                    if isinstance(data, list):
                        records = data
                    elif isinstance(data, dict):
                        collections = [(key, value) for key, value in data.items()
                                       if isinstance(value, list) and value and isinstance(value[0], dict)]
                        records = max(collections, key=lambda pair: len(pair[1]))[1] if collections else [data]
                    else:
                        records = [data]
                    accumulator = _FieldAccumulator(self.options)
                    for record in records[:self.options.sample_rows]:
                        accumulator.add_record(record)
                    validation = validate_annotations(data)
                    return {"name": member_name, "format": "json", "root_type": _kind(data),
                            "records_sampled": min(len(records), self.options.sample_rows),
                            "records_total": len(records), "fields": accumulator.result(),
                            "identity_signatures": identity_signatures(data),
                            "annotation_validation": validation if validation["schema_detected"] else None}
                lines = [line for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
                parsed = [json.loads(line) for line in lines[:self.options.sample_rows]]
                accumulator = _FieldAccumulator(self.options)
                for record in parsed:
                    accumulator.add_record(record)
                validation = validate_annotations(parsed)
                return {"name": member_name, "format": "jsonl", "records_sampled": len(parsed),
                        "records_total": len(lines), "fields": accumulator.result(),
                        "identity_signatures": identity_signatures(parsed, scope="sampled_records"),
                        "annotation_validation": validation if validation["schema_detected"] else None}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return {"name": member_name, "status": "error", "reason": f"{type(exc).__name__}: {exc}"}
        if str(path).lower().endswith(".zip"):
            with zipfile.ZipFile(path) as archive:
                for info in archive.infolist():
                    if info.is_dir() or len(nested) >= self.options.max_files: continue
                    if self._extension(Path(info.filename)) in (".json", ".jsonl", ".ndjson") and info.file_size <= self.options.max_file_bytes:
                        with archive.open(info) as handle: item = inspect_bytes(info.filename, handle.read(self.options.max_file_bytes + 1))
                        if item: nested.append(item)
        else:
            with tarfile.open(path, "r:*") as archive:
                for info in archive:
                    if not info.isfile() or len(nested) >= self.options.max_files: continue
                    if self._extension(Path(info.name)) in (".json", ".jsonl", ".ndjson") and info.size <= self.options.max_file_bytes:
                        handle = archive.extractfile(info)
                        if handle:
                            item = inspect_bytes(info.name, handle.read(self.options.max_file_bytes + 1))
                            if item: nested.append(item)
        r.structure["nested_structured_profiles"] = nested
        r.structure["nested_json_profiles"] = len(nested)

    def _plain_text(self, path, r):
        text = self._read_text(path, r)
        lines = text.splitlines()
        nonempty = [line for line in lines if line.strip()]
        r.format = "markdown" if r.extension == ".md" else "text"
        r.records_sampled = min(len(nonempty), self.options.sample_rows)
        r.records_total = len(nonempty) if not r.truncated else None
        r.structure = {"line_count_sampled": len(lines), "nonempty_lines_sampled": r.records_sampled,
                       "heading_count": sum(1 for x in lines if x.lstrip().startswith("#")),
                       "markdown_links": len(re.findall(r"\[[^]]+\]\([^)]+\)", text)),
                       "estimated_words": len(re.findall(r"\S+", text)),
                       "text_preview": _safe_example(text[:240], "body", self.options.include_values)}

    def _xml(self, path, r):
        text = self._read_text(path, r, enforce_text_limit=False); root = ET.fromstring(text)
        tags = Counter(node.tag.split("}")[-1] for node in root.iter())
        attrs = Counter(attr for node in root.iter() for attr in node.attrib)
        samples = []
        children = list(root)
        for node in children[: self.options.sample_rows]:
            samples.append({"tag": node.tag.split("}")[-1], "attributes": node.attrib,
                            "child_tags": [c.tag.split("}")[-1] for c in list(node)[:50]],
                            "text_chars": len("".join(node.itertext()))})
        self._records(({"tag": x["tag"], "attributes": x["attributes"], "child_tags": x["child_tags"], "text_chars": x["text_chars"]} for x in samples), r, "xml", len(children))
        r.structure = {"root_tag": root.tag.split("}")[-1], "element_count": sum(tags.values()),
                       "tag_counts": dict(tags.most_common(100)), "attribute_counts": dict(attrs.most_common(100)),
                       "direct_child_count": len(children)}

    def _html(self, path, r):
        parser = _TextCollector(); parser.feed(self._read_text(path, r))
        text = " ".join(parser.parts)
        r.format = "html"; r.text_chars = len(text); r.records_sampled = 1
        r.structure = {"tag_counts": dict(parser.tags.most_common(100)), "links": parser.links,
                       "tables": parser.tables, "text_words": len(text.split()),
                       "text_preview": _safe_example(text[:240], "body", self.options.include_values)}

    def _yaml(self, path, r):
        try:
            import yaml
        except ImportError:
            r.status = "partial"; r.format = "yaml"
            r.warnings.append("PyYAML is not installed; syntax was not parsed. Install pyyaml to inspect YAML structure.")
            r.structure = {"text_chars": len(self._read_text(path, r))}; return
        data = yaml.safe_load(self._read_text(path, r, enforce_text_limit=False))
        records = data if isinstance(data, list) else [data]
        self._records(records, r, "yaml", len(records))
        r.structure["root_type"] = _kind(data)
        r.structure["identity_signatures"] = identity_signatures(data)
        annotation_validation = validate_annotations(data)
        if annotation_validation["schema_detected"]:
            r.structure["annotation_validation"] = annotation_validation

    def _toml(self, path, r):
        import tomllib
        data = tomllib.loads(self._read_text(path, r, enforce_text_limit=False))
        self._records([data], r, "toml", 1)
        r.structure["top_level_keys"] = list(data.keys())[:100]
        r.structure["identity_signatures"] = identity_signatures(data)

    def _pdf(self, path, r):
        try: import pdfplumber
        except ImportError:
            r.status = "partial"; r.format = "pdf"; r.warnings.append("Install pdfplumber for PDF text/page/table profiling."); return
        with pdfplumber.open(path) as pdf:
            pages = []
            for page in pdf.pages[: min(len(pdf.pages), self.options.sample_rows)]:
                txt = page.extract_text() or ""
                pages.append({"page": page.page_number, "text_chars": len(txt), "words": len(txt.split()), "tables": len(page.extract_tables() or [])})
            r.format = "pdf"; r.records_sampled = len(pages); r.records_total = len(pdf.pages)
            r.structure = {"page_count": len(pdf.pages), "pages_sampled": pages,
                           "metadata_keys": list((pdf.metadata or {}).keys())}
            if len(pages) < len(pdf.pages): r.truncated = True

    def _docx(self, path, r):
        try: from docx import Document
        except ImportError:
            r.status = "partial"; r.format = "docx"; r.warnings.append("Install python-docx for DOCX paragraph/table profiling."); return
        doc = Document(path)
        paras = [p.text for p in doc.paragraphs if p.text.strip()]
        r.format = "docx"; r.records_sampled = min(len(paras), self.options.sample_rows); r.records_total = len(paras)
        r.structure = {"paragraph_count": len(paras), "table_count": len(doc.tables),
                       "heading_count": sum(1 for p in doc.paragraphs if p.style and p.style.name.startswith("Heading")),
                       "paragraph_preview": [_safe_example(x, "body", self.options.include_values) for x in paras[:3]]}

    def _xlsx(self, path, r):
        try: import openpyxl
        except ImportError:
            r.status = "partial"; r.format = "xlsx"; r.warnings.append("Install openpyxl for workbook sheet/header profiling."); return
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        sheets = []
        identity_rows = []
        for ws in wb.worksheets:
            rows = []
            for row in ws.iter_rows(min_row=1, max_row=self.options.sample_rows + 1, values_only=True): rows.append(row)
            headers = [str(x) if x is not None else f"column_{i+1}" for i, x in enumerate(rows[0])] if rows else []
            dicts = [dict(zip(headers, row)) for row in rows[1:] if any(v is not None for v in row)]
            acc = _FieldAccumulator(self.options)
            for rec in dicts[:self.options.sample_rows]:
                acc.add_record(rec)
                identity_rows.append({f"{ws.title}.{key}": value for key, value in rec.items()})
            sheets.append({"name": ws.title, "dimensions": ws.calculate_dimension(), "headers": headers,
                           "sampled_rows": min(len(dicts), self.options.sample_rows), "fields": acc.result()})
        wb.close()
        r.format = "xlsx"; r.records_sampled = sum(x["sampled_rows"] for x in sheets)
        r.structure = {"sheet_count": len(sheets), "sheets": sheets,
                       "identity_signatures": identity_signatures(identity_rows, scope="sampled_records")}

    def _parquet(self, path, r):
        try: import pyarrow.parquet as pq
        except ImportError:
            r.status = "partial"; r.format = "parquet"; r.warnings.append("Install pyarrow for Parquet schema and row-group profiling."); return
        pf = pq.ParquetFile(path); table = pf.read_row_group(0) if pf.num_row_groups else None
        sample = table.slice(0, self.options.sample_rows).to_pylist() if table is not None else []
        self._records(sample, r, "parquet", pf.metadata.num_rows)
        r.structure = {"schema": str(pf.schema), "row_groups": pf.num_row_groups,
                       "columns": pf.schema.names, "metadata_rows": pf.metadata.num_rows,
                       "identity_signatures": identity_signatures(sample, scope="sampled_records")}

    def _sqlite(self, path, r):
        uri = f"file:{path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        try:
            tables = [x[0] for x in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
            details = []
            identity_rows = []
            foreign_keys = []
            for table in tables[:100]:
                quoted = '"' + table.replace('"', '""') + '"'
                cols = conn.execute(f"PRAGMA table_info({quoted})").fetchall()
                count = conn.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0]
                sample = [dict(row) for row in conn.execute(f"SELECT * FROM {quoted} LIMIT ?", (self.options.sample_rows,)).fetchall()]
                acc = _FieldAccumulator(self.options)
                for row in sample:
                    acc.add_record(row)
                    identity_rows.append({f"{table}.{key}": value for key, value in row.items()})
                table_fks = [dict(row) for row in conn.execute(f"PRAGMA foreign_key_list({quoted})").fetchall()]
                for fk in table_fks:
                    foreign_keys.append({"table": table, "target_table": fk.get("table"),
                                         "from_column": fk.get("from"), "target_column": fk.get("to"),
                                         "constraint_id": fk.get("id"), "sequence": fk.get("seq")})
                details.append({"name": table, "row_count": count,
                                "columns": [{"name": c[1], "declared_type": c[2], "not_null": bool(c[3]), "default": c[4], "primary_key": bool(c[5])} for c in cols],
                                "primary_key_columns": [c[1] for c in cols if bool(c[5])],
                                "foreign_keys": table_fks,
                                "fields": acc.result()})
            r.format = "sqlite"; r.records_sampled = sum(min(x["row_count"], self.options.sample_rows) for x in details)
            r.structure = {"table_count": len(tables), "tables": details,
                           "foreign_keys": foreign_keys,
                           "identity_signatures": identity_signatures(identity_rows, scope="sampled_records")}
        finally: conn.close()

    def _assess(self, results):
        formats = Counter(r.format for r in results if r.status in ("ok", "partial"))
        tabular = sum(r.format in ("csv", "tsv", "jsonl", "parquet", "sqlite") for r in results)
        docs = sum(r.format in ("pdf", "docx", "html", "markdown", "text") for r in results)
        warnings = [w for r in results for w in r.warnings]
        return {"format_mix": dict(formats), "tabular_file_count": tabular,
                "document_file_count": docs, "mixed_dataset": len(formats) > 1,
                "warnings_count": len(warnings), "likely_ingestion_style":
                "record-oriented" if tabular and not docs else "document-oriented" if docs and not tabular else "hybrid" if tabular and docs else "needs_format_review"}

    def _recommend(self, results):
        by_fmt = Counter(r.format for r in results)
        recs = []
        if by_fmt.get("jsonl") or by_fmt.get("csv") or by_fmt.get("tsv") or by_fmt.get("parquet"):
            recs.append({"priority": "high", "recommendation": "Use a streaming/tabular adapter that emits one normalized record per row or JSON object.", "reason": "The dataset contains row-oriented formats; avoid loading entire files into memory.", "preserve": ["source_file", "source_row_or_record", "original_field_names", "stable_record_id"]})
        if by_fmt.get("json") or by_fmt.get("yaml") or by_fmt.get("toml"):
            recs.append({"priority": "high", "recommendation": "Preserve nested structure in metadata and select a meaningful text projection for each record.", "reason": "Structured files may contain wrapper metadata, nested objects, and arrays.", "preserve": ["source_path", "record_path", "nested_metadata", "original_payload_hash"]})
        if any(by_fmt.get(x) for x in ("pdf", "docx", "html", "text", "markdown")):
            recs.append({"priority": "high", "recommendation": "Use document-aware extraction followed by section/page-aware chunking.", "reason": "Document formats need provenance and structural boundaries retained through chunking.", "preserve": ["source_file", "page_or_section", "heading_path", "document_id", "chunk_index"]})
        if by_fmt.get("sqlite"):
            recs.append({"priority": "high", "recommendation": "Build a read-only relational adapter using table schemas and explicit join/foreign-key analysis.", "reason": "Relational meaning is often distributed across tables; flattening rows independently can lose relationships.", "preserve": ["database_file", "table", "primary_key", "foreign_keys", "related_record_ids"]})
        if not recs:
            recs.append({"priority": "exploratory", "recommendation": "Inspect unsupported files and add a format-specific extractor before ingestion.", "reason": "No recognized structured/document formats were successfully profiled.", "preserve": ["source_path", "file_hash", "mime_type"]})
        recs.append({"priority": "always", "recommendation": "Keep source provenance and stable identifiers on every emitted Memoria record.", "reason": "Adapters must support traceability, deduplication, reprocessing, and source-level attribution.", "preserve": ["source_dataset", "source_file", "source_record_id", "source_format", "ingestion_version"]})
        return recs

    def _domain_hints(self, results):
        """Return cautious schema-driven hints; never classify a dataset as fact."""
        names = " ".join(r.path.lower() for r in results)
        field_names = " ".join([f["path"].lower() for r in results for f in r.fields] + [json.dumps(r.structure, default=str).lower() for r in results])
        hints = []
        legal_score = sum(token in names or token in field_names for token in
                          ("cuad", "contract", "clause", "agreement", "question", "answer", "span"))
        clinical_score = sum(token in names or token in field_names for token in
                             ("mimic", "subject_id", "hadm_id", "stay_id", "charttime", "itemid", "diagnosis", "icd"))
        if legal_score >= 2:
            hints.append({"domain": "legal_contracts", "confidence": "heuristic", "signals": legal_score,
                          "adapter_guidance": [
                              "Keep contract/document identity separate from clause and question/answer identity.",
                              "Preserve clause text, labels, answer spans, character offsets, and source page/section when present.",
                              "Do not collapse multiple clauses from one contract into one memory without retaining clause-level provenance.",
                              "Represent negative/no-answer annotations explicitly rather than dropping them.",
                          ]})
        if clinical_score >= 2:
            hints.append({"domain": "clinical_or_event_data", "confidence": "heuristic", "signals": clinical_score,
                          "adapter_guidance": [
                              "Preserve subject, admission, and stay identifiers as distinct linkage keys; do not treat them as interchangeable.",
                              "Preserve event timestamps, item/concept codes, units, and source table names.",
                              "Keep code dictionaries and dimension tables available for interpretation instead of ingesting fact rows alone.",
                              "Use explicit de-identification/privacy controls and avoid placing direct identifiers or raw clinical values in reports.",
                              "Model longitudinal events with provenance and parent encounter links rather than flattening everything into a patient summary.",
                          ]})
        return hints

    def _blueprint(self, results):
        role_targets = {
            "identifier_candidates": "identifier_candidate",
            "text_content_candidates": "text_content_candidate",
            "temporal_candidates": "temporal_candidate",
            "numeric_candidates": "numeric_candidate",
            "sensitive_fields_for_review": "sensitive_field_review",
            "mixed_type_fields": "mixed_type_observed",
        }
        observed_candidates = {name: [] for name in role_targets}
        for result in results:
            for field_info in result.fields:
                for target, role in role_targets.items():
                    if role in field_info.get("role_hints", []):
                        observed_candidates[target].append({
                            "file": result.path, "field": field_info["path"],
                            "types": field_info.get("types", {}),
                            "missing_rate": field_info.get("missing_rate"),
                            "numeric_summary": field_info.get("numeric_summary"),
                            "temporal_summary": field_info.get("temporal_summary"),
                        })
        for name in observed_candidates:
            observed_candidates[name] = observed_candidates[name][:500]
        return {
            "text": "A deliberate text projection of the source record/document section; do not stringify the entire payload by default.",
            "observed_field_candidates": observed_candidates,
            "metadata": {
                "source_dataset": "dataset identifier or root label", "source_file": "relative path",
                "source_format": "detected format", "source_record_id": "stable source key or deterministic fallback",
                "source_locator": "row number, JSON pointer, table primary key, page/section, etc.",
                "source_fields": "original field names or selected field map",
                "record_type": "domain-specific semantic type", "ingestion_adapter": "adapter name/version",
            },
            "adapter_decisions_to_make": [
                "Choose the canonical record unit (row, object, document, section, table entity, or linked group).",
                "Choose text-bearing fields separately from metadata-only fields.",
                "Define stable IDs and duplicate policy before bulk ingestion.",
                "Preserve links, foreign keys, document hierarchy, timestamps, and source provenance.",
                "Define chunking only where records exceed the embedding/context target; retain parent IDs.",
                "Record missingness and type coercion explicitly; do not silently discard malformed values.",
                "Validate a small representative batch before full ingestion.",
            ],
            "observed_formats": sorted({r.format for r in results if r.format != "unsupported"}),
        }


def profile_dataset(path: str | Path, options: ProfileOptions | None = None) -> dict[str, Any]:
    """Convenience API for profiling a dataset path."""
    return DatasetProbulator(path, options).scan()
