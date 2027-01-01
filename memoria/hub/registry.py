"""Declarative registry of everything the hub can run.

Each :class:`AdapterSpec` describes an existing entry point (an adapter's CLI, a
diagnostics tool, the new ``massingest`` subsystem) as a form: typed fields that
map 1:1 onto command-line flags.  The hub never re-implements an adapter; it
builds a command, runs it as a subprocess and watches it.  That keeps every
adapter's behaviour byte-for-byte what it is when run from a terminal, and it is
also what lets a GUI run be exported as a plain shell script.

Field kinds: ``file`` ``dir`` ``path`` (file or directory) ``text`` ``int``
``float`` ``bool`` ``choice``.  ``bool`` flags are emitted when true
(``store_true``); other kinds are emitted when set to something other than the
CLI default, so generated commands stay short.
"""
from __future__ import annotations

import json
import os
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

PATH_KINDS = ("file", "dir", "path")
KINDS = PATH_KINDS + ("text", "int", "float", "bool", "choice")
CATEGORIES = ("ingest", "benchmark", "diagnostic", "tool")


@dataclass(frozen=True)
class Field:
    key: str
    label: str
    kind: str = "text"
    flag: Optional[str] = None          # None => positional
    default: Any = None
    help: str = ""
    required: bool = False
    group: str = "Basic"
    choices: Sequence[str] = ()
    advanced: bool = False
    repeat: bool = False                 # list value -> repeated flag
    must_exist: bool = True              # path kinds: must exist when set
    accept: Sequence[str] = ()           # UI hint: file extensions for pickers
    dataset_input: bool = False          # the field that selects the dataset
    suggestions: Sequence[str] = ()      # UI hint: common values for a free-text field

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"Unknown field kind {self.kind!r}")
        if self.kind == "choice" and not self.choices:
            raise ValueError(f"choice field {self.key!r} needs choices")

    def describe(self) -> dict:
        return {
            "key": self.key, "label": self.label, "kind": self.kind, "flag": self.flag,
            "default": self.default, "help": self.help, "required": self.required,
            "group": self.group, "choices": list(self.choices), "advanced": self.advanced,
            "repeat": self.repeat, "accept": list(self.accept), "dataset_input": self.dataset_input,
            "suggestions": list(self.suggestions),
        }


@dataclass(frozen=True)
class AdapterSpec:
    id: str
    title: str
    summary: str
    category: str
    entry: Sequence[str]                     # argv after the interpreter, relative to the repo root
    fields: Sequence[Field]
    module: bool = False                     # entry is ``-m module`` (cwd = repo root)
    dataset_help: str = ""                   # what to point the dataset picker at
    result_globs: Sequence[str] = ()         # where results appear (relative to the repo root)
    settings_aware: bool = True              # honours MEMORY_* / settings profiles
    parser: str = "generic"                  # which progress parser understands its output
    positional_first: bool = False           # tools that hand-parse argv (positional file before flags)
    events_flag: Optional[str] = None        # flag that makes it stream JSONL events
    tags: Sequence[str] = ()

    def __post_init__(self):
        if self.category not in CATEGORIES:
            raise ValueError(f"Unknown category {self.category!r}")
        keys = [f.key for f in self.fields]
        if len(set(keys)) != len(keys):
            raise ValueError(f"Duplicate field keys in adapter {self.id!r}")

    # ---- description ----------------------------------------------------
    def describe(self) -> dict:
        return {
            "id": self.id, "title": self.title, "summary": self.summary, "category": self.category,
            "dataset_help": self.dataset_help, "settings_aware": self.settings_aware,
            "result_globs": list(self.result_globs), "tags": list(self.tags),
            "fields": [f.describe() for f in self.fields],
            "groups": _ordered_groups(self.fields),
        }

    def field(self, key: str) -> Field:
        for f in self.fields:
            if f.key == key:
                return f
        raise KeyError(key)

    def defaults(self) -> Dict[str, Any]:
        return {f.key: f.default for f in self.fields}

    # ---- validation -------------------------------------------------------
    def validate(self, values: Mapping[str, Any], *, repo_root=None) -> List[str]:
        errors: List[str] = []
        known = {f.key for f in self.fields}
        for key in values:
            if key not in known:
                errors.append(f"Unknown option: {key}")
        for f in self.fields:
            raw = values.get(f.key, f.default)
            empty = raw is None or raw == "" or raw == []
            if f.required and empty and not (f.kind == "bool" and raw is False):
                errors.append(f"{f.label} is required")
                continue
            if empty:
                continue
            if f.kind in ("int", "float"):
                try:
                    float(raw) if f.kind == "float" else int(str(raw))
                except (TypeError, ValueError):
                    errors.append(f"{f.label} must be a {'number' if f.kind == 'float' else 'whole number'}")
            elif f.kind == "choice":
                if str(raw) not in [str(c) for c in f.choices]:
                    errors.append(f"{f.label} must be one of {list(f.choices)}")
            elif f.kind in PATH_KINDS and f.must_exist:
                p = Path(str(raw)).expanduser()
                if not p.is_absolute() and repo_root is not None and not p.exists():
                    p = Path(repo_root) / p
                if not p.exists():
                    errors.append(f"{f.label}: path not found: {raw}")
                elif f.kind == "file" and not p.is_file():
                    errors.append(f"{f.label} must be a file")
                elif f.kind == "dir" and not p.is_dir():
                    errors.append(f"{f.label} must be a directory")
            elif f.kind == "bool" and not isinstance(raw, bool):
                if str(raw).lower() not in ("true", "false", "1", "0", "yes", "no", "on", "off"):
                    errors.append(f"{f.label} must be true or false")
        return errors

    # ---- command building -------------------------------------------------
    def build_args(self, values: Mapping[str, Any]) -> List[str]:
        """Arguments after the entry point (no interpreter)."""
        flags: List[str] = []
        positionals: List[str] = []
        for f in self.fields:
            raw = values.get(f.key, f.default)
            if f.kind == "bool":
                on = raw if isinstance(raw, bool) else str(raw).lower() in ("true", "1", "yes", "on")
                if on and f.flag:
                    flags.append(f.flag)
                continue
            if raw is None or raw == "" or raw == []:
                continue
            items = list(raw) if (f.repeat and isinstance(raw, (list, tuple))) else [raw]
            if f.repeat and isinstance(raw, str):
                items = [p.strip() for p in raw.split(",") if p.strip()]
            for item in items:
                text = str(item)
                if f.flag is None:
                    positionals.append(text)
                elif not f.repeat and f.default is not None and text == str(f.default) and not f.required:
                    continue
                else:
                    flags.extend([f.flag, text])
        return positionals + flags if self.positional_first else flags + positionals

    def build_command(self, values: Mapping[str, Any], *, python: Optional[str] = None) -> List[str]:
        interpreter = python or sys.executable
        head = [interpreter, "-u"]
        if self.module:
            head += ["-m", self.entry[0]]
            rest = list(self.entry[1:])
        else:
            head += [self.entry[0]]
            rest = list(self.entry[1:])
        return head + rest + self.build_args(values)

    def shell_line(self, values: Mapping[str, Any], *, python: str = "python3") -> str:
        return " ".join(shlex.quote(part) for part in self.build_command(values, python=python))


def _ordered_groups(fields: Iterable[Field]) -> List[str]:
    seen: List[str] = []
    for f in fields:
        if f.group not in seen:
            seen.append(f.group)
    return seen


# ----------------------------------------------------------------------
# field shorthands
# ----------------------------------------------------------------------

SUGGEST_MODES = ("fusion", "hydra", "dense", "bm25", "fts5_sparse", "fts5_fusion", "fts5_hydra", "worker:fts5_sparse")


def _common_run_fields() -> List[Field]:
    return [
        Field("limit", "Limit (questions)", "int", "--limit", help="Evaluate only the first N questions.", group="Run"),
        Field("batch_size", "Batch size", "int", "--batch-size", 100, "Ingestion batch size.", group="Run"),
        Field("workers", "Workers", "int", "--workers", 4, group="Run", advanced=True),
        Field("retrieval_mode", "Retrieval mode", "text", "--retrieval-mode", "fusion",
              "Built-in mode, worker:<n>, or workers:<name1,name2,...>. fts5_sparse = pure SQLite FTS5 (no dense, no graph).",
              group="Retrieval", suggestions=SUGGEST_MODES),
        Field("skip_embedding", "Skip embedding", "bool", "--skip-embedding", False,
              "Sparse-only run; dense workers reject this.", group="Retrieval"),
        Field("no_parallel", "No parallel ingest", "bool", "--no-parallel", False, group="Run", advanced=True),
        Field("optimize", "Optimize weights", "bool", "--optimize", False, group="Tuning", advanced=True),
        Field("dry_run_weights", "Dry-run weights", "bool", "--dry-run-weights", False, group="Tuning", advanced=True),
        Field("step_size", "Weight step size", "float", "--step-size", 0.02, group="Tuning", advanced=True),
        Field("cache_dir", "Cache directory", "text", "--cache-dir", "cache/faiss_indices", group="Cache", must_exist=False),
        Field("rebuild_cache", "Rebuild cache", "bool", "--rebuild-cache", False, group="Cache"),
        Field("output", "Result file", "text", "--output", None, "Where to write the result JSON.", group="Output", must_exist=False),
    ]


# ----------------------------------------------------------------------
# the registry
# ----------------------------------------------------------------------

def _build() -> Dict[str, AdapterSpec]:
    specs: List[AdapterSpec] = []

    specs.append(AdapterSpec(
        id="longmemeval", title="LongMemEval", category="benchmark",
        summary="Long-term conversational memory benchmark (single JSON file). Recall@k by question type, per-source diagnostics.",
        entry=("benchmark/longmemeval_adapter.py",), parser="benchmark",
        dataset_help="Select the LongMemEval JSON file (e.g. longmemeval_s_cleaned.json).",
        result_globs=("benchmark_output/results/longmemeval*.json", "benchmark_output/results/benchmark_*.json"),
        tags=("single-file", "recall"),
        fields=[Field("dataset", "Dataset file", "file", "--dataset", "longmemeval_s_cleaned.json", required=True,
                      group="Dataset", accept=(".json",), dataset_input=True),
                *_common_run_fields(),
                Field("rebuild_graph", "Rebuild graph only", "bool", "--rebuild-graph", False,
                      "Re-extract relationships from cached DB text; does not touch FAISS.", group="Cache", advanced=True)],
    ))

    specs.append(AdapterSpec(
        id="locomo", title="LoCoMo", category="benchmark",
        summary="Very-long-term conversational memory benchmark (single JSON file) with per-category filtering.",
        entry=("benchmark/locomoeval_adapter.py",), parser="benchmark",
        dataset_help="Select the LoCoMo JSON file (e.g. locomo10.json).",
        result_globs=("benchmark_output/results/locomo*.json",),
        tags=("single-file", "recall"),
        fields=[Field("dataset", "Dataset file", "file", "--dataset", "locomo10.json", required=True,
                      group="Dataset", accept=(".json",), dataset_input=True),
                Field("category", "Question category", "choice", "--category", None, "Only run one category (1-5).",
                      group="Dataset", choices=("1", "2", "3", "4", "5")),
                *_common_run_fields()],
    ))

    specs.append(AdapterSpec(
        id="cuad", title="CUAD (contracts)", category="benchmark",
        summary="Contract-understanding retrieval over isolated per-contract caches; offset-preserving chunking.",
        entry=("benchmark/cuad_adapter.py",), parser="cuad",
        dataset_help="Select CUADv1.json (shortcut: one file as corpus and questions) or a separate corpus + questions file.",
        result_globs=("benchmark_output/results/cuad*.json", "cache/cuad/**/*results*.json"),
        tags=("single-file", "chunking"),
        fields=[
            Field("dataset", "Dataset file (corpus + questions)", "file", "--dataset", None, group="Dataset", accept=(".json",), dataset_input=True),
            Field("corpus", "Corpus file", "file", "--corpus", None, group="Dataset", accept=(".json",)),
            Field("questions", "Questions file", "file", "--questions", None, group="Dataset", accept=(".json",)),
            Field("limit", "Limit (questions)", "int", "--limit", None, group="Run"),
            Field("batch_size", "Batch size", "int", "--batch-size", 100, group="Run"),
            Field("progress_interval", "Progress every", "int", "--progress-interval", 1, group="Run", advanced=True),
            Field("chunk_chars", "Chunk size (chars)", "int", "--chunk-chars", 900, group="Chunking"),
            Field("chunk_overlap", "Chunk overlap (chars)", "int", "--chunk-overlap", 150, group="Chunking"),
            Field("retrieval_mode", "Retrieval mode", "text", "--retrieval-mode", "fusion", group="Retrieval", suggestions=SUGGEST_MODES),
            Field("skip_embedding", "Skip embedding", "bool", "--skip-embedding", False, group="Retrieval"),
            Field("official_max_candidates", "Official max candidates", "int", "--official-max-candidates", 50, group="Retrieval", advanced=True),
            Field("keyword_profiles", "Keyword profiles JSON", "file", "--keyword-profiles", None,
                  "Optional CUAD category keyword profiles (defaults to the bundled file).", group="Retrieval", accept=(".json",), advanced=True),
            Field("cache_dir", "Cache directory", "text", "--cache-dir", "cache/cuad", group="Cache", must_exist=False),
            Field("rebuild_cache", "Rebuild cache", "bool", "--rebuild-cache", False, group="Cache"),
            Field("prepare_only", "Prepare only", "bool", "--prepare-only", False, group="Cache"),
            Field("rebuild_results", "Rebuild results", "bool", "--rebuild-results", False, group="Cache", advanced=True),
            Field("keep_result_cache", "Keep result cache", "bool", "--keep-result-cache", False, group="Cache", advanced=True),
            Field("allow_invalid_spans", "Allow invalid spans", "bool", "--allow-invalid-spans", False, group="Cache", advanced=True),
            Field("flush_every", "Flush every (questions)", "int", "--flush-every", 25, group="Output", advanced=True),
            Field("output", "Result file", "text", "--output", None, group="Output", must_exist=False),
        ],
    ))

    specs.append(AdapterSpec(
        id="shard_triple_vet", title="Shard consolidation triple check", category="diagnostic",
        summary="Functional, memory and crash/deletion-safety passes on disposable synthetic data; never opens your indexes.",
        entry=("tools/shard_triple_vet.py",), parser="generic", settings_aware=False,
        dataset_help="Nothing to select: the data is generated.",
        result_globs=(), tags=("shards", "verification"),
        fields=[
            Field("scale", "Scale", "choice", "--scale", "quick", "quick: 20k records. standard: 200k. large: 1M.",
                  group="Run", choices=("quick", "standard", "large")),
            Field("only", "Only this group", "choice", "--only", None, group="Run",
                  choices=("functional", "resources", "scaling", "safety", "recovery", "deletion")),
            Field("workdir", "Work folder (empty; put it on the disk to test)", "text", "--workdir", None,
                  group="Run", must_exist=False),
            Field("max_ram", "RAM limit per step (MiB)", "int", "--max-ram-mib", 8192, group="Run"),
        ],
    ))

    specs.append(AdapterSpec(
        id="obsidian", title="Obsidian vault", category="ingest",
        summary="Ingest a vault with frontmatter, wiki-links, tasks and section chunking preserved as metadata.",
        entry=("hub/launchers/obsidian_ingest.py",), parser="generic",
        dataset_help="Select the vault folder (the one containing your notes / .obsidian).",
        result_globs=(), tags=("folder",),
        fields=[
            Field("vault", "Vault folder", "dir", "--vault", None, required=True, group="Dataset", dataset_input=True),
            Field("max_chars", "Max chars per chunk", "int", "--max-chars", 512, group="Chunking"),
            Field("no_templates", "Exclude templates", "bool", "--no-templates", False, group="Dataset"),
            Field("batch_size", "Batch size", "int", "--batch-size", 100, group="Run"),
            Field("skip_embedding_build", "Skip embedding build", "bool", "--skip-embedding-build", False, group="Run", advanced=True),
            Field("stats_only", "Stats only (no ingest)", "bool", "--stats-only", False, "Parse the vault and print statistics without touching storage.", group="Run"),
        ],
    ))

    specs.append(AdapterSpec(
        id="github", title="GitHub repository", category="ingest",
        summary="Ingest a local git repository: repository, directory, file and symbol records.",
        entry=("hub/launchers/github_ingest.py",), parser="generic",
        dataset_help="Select the repository folder (the one containing .git).",
        result_globs=(), tags=("folder",),
        fields=[
            Field("repo", "Repository folder", "dir", "--repo", None, required=True, group="Dataset", dataset_input=True),
            Field("name", "Repository name", "text", "--name", None, required=True, group="Dataset", must_exist=False),
            Field("batch_size", "Batch size", "int", "--batch-size", 100, group="Run"),
            Field("stats_only", "Stats only (no ingest)", "bool", "--stats-only", False, group="Run"),
        ],
    ))

    specs.append(AdapterSpec(
        id="massingest", title="Mass ingest (any corpus)", category="ingest",
        summary="Checkpointed, resumable ingestion for any TSV / JSONL / JSON corpus: journal, sharding, FTS5, live metrics.",
        entry=("massingest", "ingest"), module=True, parser="massingest", events_flag="--events-jsonl",
        dataset_help="Select a corpus file, or a folder of shards (a large source gets the bulk_ingest profile by default).",
        result_globs=("cache/massingest/**/report.json",), tags=("ingest", "folder", "single-file"),
        fields=[
            Field("source", "Source (file or folder)", "path", "--source", None, required=True, group="Dataset",
                  accept=(".tsv", ".jsonl", ".json", ".gz", ".bz2", ".xz"), dataset_input=True),
            Field("format", "Format", "choice", "--format", "auto", group="Dataset", choices=("auto", "tsv", "jsonl", "json", "csv", "text")),
            Field("id_field", "ID field", "text", "--id-field", None, group="Dataset", must_exist=False, advanced=True),
            Field("text_field", "Text field(s)", "text", "--text-field", None, "'a+b' joins several fields.", group="Dataset", must_exist=False, advanced=True),
            Field("list_key", "List key (wrapped JSON)", "text", "--list-key", None, group="Dataset", must_exist=False, advanced=True),
            Field("shard_pattern", "Shard glob", "text", "--shard-pattern", None, "Select shard files inside a folder.", group="Dataset", must_exist=False, advanced=True),
            Field("strict", "Strict (reject bad records)", "bool", "--strict", False, group="Dataset"),
            Field("expected_shards", "Expected shard files", "int", "--expected-shards", None,
                  "Exact number of shard files the folder must hold (implies strict).", group="Dataset", advanced=True),
            Field("expected_records", "Expected total records", "int", "--expected-records", None,
                  "Exact record count; fails on mismatch and enables verified consolidation (implies strict).",
                  group="Dataset", advanced=True),
            Field("shard_id_prefix", "Shard id prefix template", "text", "--shard-id-prefix", None,
                  "e.g. docs_{shard:02d}_ ; every id in shard N must carry that prefix (implies strict).",
                  group="Dataset", repeat=True, advanced=True, must_exist=False),
            Field("dataset", "Dataset name", "text", "--dataset", None, "Checkpoint namespace (default: source name).", group="Dataset", must_exist=False),
            Field("cache_dir", "Working directory", "text", "--cache-dir", None, group="Dataset", must_exist=False),
            Field("store", "Store", "choice", "--store", "isolated", "main = your regular Memoria store (searchable by recall/MCP); isolated = a private database per dataset.",
                  group="Dataset", choices=("isolated", "main")),
            Field("batch_size", "Batch size", "int", "--batch-size", None, "Leave empty: chosen from this machine's free memory.", group="Ingest"),
            Field("embed_batch_size", "Embed batch size", "int", "--embed-batch-size", None, "Leave empty: chosen from CPU threads.", group="Ingest"),
            Field("shard_size", "Shard size", "int", "--shard-size", None, "Vectors per physical shard (empty = automatic).", group="Ingest", advanced=True),
            Field("on_duplicate", "On duplicate id", "choice", "--on-duplicate", "error", "error: stop before writing a batch that repeats an id; skip: keep the first.",
                  group="Ingest", choices=("error", "skip")),
            Field("dedupe_text", "Also drop identical text (skip mode)", "bool", "--dedupe-text", False, group="Ingest", advanced=True),
            Field("consolidate", "Consolidate shards when complete", "bool", "--consolidate", False, group="Ingest", advanced=True),
            Field("no_autoconfig", "Disable automatic sizing", "bool", "--no-autoconfig", False, group="Ingest", advanced=True),
            Field("limit_docs", "Limit documents", "int", "--limit-docs", None, group="Ingest"),
            Field("limit_shards", "Limit source shards this run", "int", "--limit-shards", None,
                  "Consume at most this many shard files from a folder source; run again for the next ones.", group="Ingest"),
            Field("total_hint", "Total records (for % / ETA)", "int", "--total-hint", None, group="Ingest"),
            Field("progress_interval", "Progress every (batches)", "int", "--progress-interval", 10, group="Ingest", advanced=True),
            Field("fts5", "Keep FTS5 current", "bool", "--fts5", False, group="Ingest"),
            Field("no_embed_length_sort", "Disable embed length-sort", "bool", "--no-embed-length-sort", False, group="Ingest", advanced=True),
            Field("dry_run", "Dry run", "bool", "--dry-run", False, "Validate + fingerprint, store nothing.", group="Run"),
            Field("report_json", "Report file", "text", "--report-json", None, group="Output", must_exist=False, advanced=True),
        ],
    ))

    specs.append(AdapterSpec(
        id="massingest_inspect", title="Inspect a corpus", category="diagnostic",
        summary="Validate any source and preview its first records; optionally count everything.",
        entry=("massingest", "inspect"), module=True, settings_aware=False,
        dataset_help="Select a corpus file or shard folder.", tags=("folder", "single-file"),
        fields=[
            Field("source", "Source (file or folder)", "path", "--source", None, required=True, group="Dataset", dataset_input=True),
            Field("format", "Format", "choice", "--format", "auto", group="Dataset", choices=("auto", "tsv", "jsonl", "json", "csv", "text")),
            Field("id_field", "ID field", "text", "--id-field", None, group="Dataset", must_exist=False, advanced=True),
            Field("text_field", "Text field(s)", "text", "--text-field", None, group="Dataset", must_exist=False, advanced=True),
            Field("preview", "Preview rows", "int", "--preview", 5, group="Run"),
            Field("count", "Count all records", "bool", "--count", False, group="Run"),
        ],
    ))

    specs.append(AdapterSpec(
        id="probulator", title="Dataset Probulator", category="diagnostic",
        summary="Profile and validate any dataset file or folder (schemas, field stats, reconciliation) before ingesting it.",
        entry=("benchmark.probulator",), module=True, settings_aware=False,
        dataset_help="Select a dataset file or a folder to scan.", result_globs=("probulator-output/*.json",),
        tags=("folder", "single-file", "profile"),
        fields=[
            Field("path", "Dataset (file or folder)", "path", None, None, required=True, group="Dataset", dataset_input=True),
            Field("output_dir", "Report directory", "text", "--output-dir", "./probulator-output", group="Output", must_exist=False),
            Field("name", "Report name", "text", "--name", "dataset_profile", group="Output", must_exist=False),
            Field("include_globs", "Include globs", "text", "--include", None, "Comma-separated globs.", group="Scan", repeat=True, must_exist=False),
            Field("exclude_globs", "Exclude globs", "text", "--exclude", None, group="Scan", repeat=True, must_exist=False),
            Field("exclude_dir", "Skip directory names", "text", "--exclude-dir", None, group="Scan", repeat=True, must_exist=False, advanced=True),
            Field("max_text_mb", "Max text MB", "int", "--max-text-mb", 2, group="Scan", advanced=True),
            Field("quiet", "Quiet", "bool", "--quiet", False, group="Output", advanced=True),
            Field("max_files", "Max files", "int", "--max-files", 10000, group="Scan", advanced=True),
            Field("max_file_mb", "Max file MB", "int", "--max-file-mb", 64, group="Scan", advanced=True),
            Field("sample_rows", "Sample rows", "int", "--sample-rows", 250, group="Scan", advanced=True),
            Field("no_recursive", "Not recursive", "bool", "--no-recursive", False, group="Scan"),
            Field("include_values", "Include sample values", "bool", "--include-values", False, group="Output", advanced=True),
            Field("json_only", "JSON only", "bool", "--json-only", False, group="Output", advanced=True),
        ],
    ))

    specs.append(AdapterSpec(
        id="distributed_worker", title="Distributed worker (this computer)", category="ingest",
        summary="Join a coordinator and embed chunks for it with THIS machine's embedder. Run one on every extra computer.",
        entry=("distributed", "worker"), module=True, settings_aware=True,
        dataset_help="No dataset: point it at the coordinator printed by the ingestion run.", tags=("distributed",),
        fields=[
            Field("coordinator", "Coordinator URL", "text", "--coordinator", None, "e.g. http://10.0.0.5:5200", required=True,
                  group="Connection", must_exist=False, dataset_input=True),
            Field("token", "Token", "text", "--token", None, "Shared secret (DIST_TOKEN on the coordinator).", group="Connection", must_exist=False),
            Field("name", "Worker name", "text", "--name", None, group="Connection", must_exist=False),
            Field("embedder", "Embedder", "choice", "--embedder", "settings", "settings = the real embedder per this machine's settings/profile; hash = test embedder.",
                  group="Run", choices=("settings", "hash")),
            Field("batch_size", "Encoder mini-batch size", "int", "--batch-size", None, group="Run", advanced=True),
            Field("poll_wait", "Poll wait (s)", "float", "--poll-wait", 10.0, group="Run", advanced=True),
            Field("max_idle", "Exit after idle (s)", "float", "--max-idle", None, group="Run", advanced=True),
        ],
    ))

    specs.append(AdapterSpec(
        id="distributed_selftest", title="Distributed self-test", category="diagnostic",
        summary="Run a coordinator and N workers on this machine and verify the reassembled vectors are identical to local embedding.",
        entry=("distributed", "selftest"), module=True, settings_aware=False,
        dataset_help="Nothing to select.", tags=("distributed",),
        fields=[Field("workers", "Workers", "int", "--workers", 3, group="Run")],
    ))

    specs.append(AdapterSpec(
        id="perf_estimate", title="FLOPs / GOPS estimate", category="diagnostic",
        summary="Project the arithmetic (and time) of embedding a corpus; see what utilisation your measured docs/sec implies.",
        entry=("perf", "estimate"), module=True, settings_aware=False,
        dataset_help="Nothing to select; enter the corpus size.", tags=("perf",),
        fields=[
            Field("docs", "Documents", "int", "--docs", None, required=True, group="Corpus", dataset_input=True),
            Field("avg_words", "Average words / doc", "float", "--avg-words", 55.0, group="Corpus"),
            Field("model", "Model dir / config.json", "path", "--model", None, "Default: all-MiniLM-L6-v2.", group="Model"),
            Field("max_seq", "Max sequence length", "int", "--max-seq", 256, group="Model", advanced=True),
            Field("tokens_per_word", "Tokens per word", "float", "--tokens-per-word", 1.3, group="Model", advanced=True),
            Field("padding_efficiency", "Padding efficiency (0-1)", "float", "--padding-efficiency", 1.0, group="Measured", advanced=True),
            Field("measured_docs_per_s", "Measured docs/sec", "float", "--measured-docs-per-s", None, group="Measured"),
            Field("peak_gflops", "Machine peak (GFLOP/s or GOPS)", "float", "--peak-gflops", None, group="Measured"),
        ],
    ))

    specs.append(AdapterSpec(
        id="analyzer", title="Result analyzer (LongMemEval / CUAD)", category="diagnostic",
        summary="Deep analysis of a result file: failure triage, rank distributions, per-source diagnostics.",
        entry=("benchmark/benchmark_analyzer.py",), settings_aware=False, positional_first=True,
        dataset_help="Select a result JSON from any benchmark adapter.", result_globs=(), tags=("results",),
        fields=[
            Field("results", "Result JSON", "file", None, None, required=True, group="Input", accept=(".json",), dataset_input=True),
            Field("questions", "Questions file (LongMemEval)", "file", "--questions", None, group="Input", accept=(".json",)),
            Field("explain", "Explain N failures", "int", "--explain", None, "Print the first N failures with their diagnosis.", group="Options"),
            Field("export", "Export summary JSON", "text", "--export", None, group="Options", must_exist=False),
        ],
    ))

    specs.append(AdapterSpec(
        id="benchmark_breakdown", title="Result breakdown", category="diagnostic",
        summary="Break a LongMemEval result down by question type, retriever attribution and latency-vs-value.",
        entry=("tools.benchmark_breakdown",), module=True, settings_aware=False,
        dataset_help="Select a result JSON.", tags=("results",),
        fields=[
            Field("results", "Result JSON", "file", None, None, required=True, group="Input", accept=(".json",), dataset_input=True),
            Field("k", "k values", "text", "--k", "1,5", group="Options", must_exist=False),
            Field("json_out", "Also write JSON", "text", "--json", None, group="Options", must_exist=False),
        ],
    ))

    specs.append(AdapterSpec(
        id="db_diagnostics", title="Database diagnostics", category="diagnostic",
        summary="Near-duplicates (Dice), atypicality (KL) and timeline bursts over a Memoria SQLite database.",
        entry=("tools.db_diagnostics",), module=True, settings_aware=True,
        dataset_help="Select a Memoria SQLite database (defaults to the configured DB_PATH).", tags=("db",),
        fields=[
            Field("db", "SQLite database", "file", "--db", None, group="Input", accept=(".db", ".sqlite", ".sqlite3"), dataset_input=True),
            Field("dice", "Near-duplicate threshold", "float", "--dice", 0.8, group="Options"),
            Field("linkage", "Burst linkage", "choice", "--linkage", "single", group="Options", choices=("single", "average", "complete")),
            Field("json_out", "Also write JSON", "text", "--json", None, group="Options", must_exist=False),
        ],
    ))

    specs.append(AdapterSpec(
        id="verify_cuad", title="Verify CUAD results", category="diagnostic",
        summary="Check a CUAD result file for terminal anomalies and completeness against the question set.",
        entry=("tools.verify_cuad_results",), module=True, settings_aware=False,
        dataset_help="Select a CUAD result JSON.", tags=("results",),
        fields=[
            Field("result", "Result JSON", "file", None, None, required=True, group="Input", accept=(".json",), dataset_input=True),
            Field("questions", "CUADv1.json (optional)", "file", "--questions", None, group="Input", accept=(".json",)),
        ],
    ))

    specs.append(AdapterSpec(
        id="selftest", title="Run test suite", category="tool",
        summary="Run Memoria's pytest suite (or a subset) from the hub and watch it live.",
        entry=("pytest",), module=True, settings_aware=False,
        dataset_help="Optionally select a test file or folder.", tags=("tests",),
        fields=[
            Field("target", "Test file / folder", "path", None, "tests", group="Run", must_exist=True),
            Field("keyword", "Keyword (-k)", "text", "-k", None, group="Run", must_exist=False),
            Field("exitfirst", "Stop at first failure", "bool", "-x", False, group="Run"),
            Field("quiet", "Quiet", "bool", "-q", True, group="Run"),
        ],
    ))

    return {s.id: s for s in specs}


REGISTRY: Dict[str, AdapterSpec] = _build()


def get(adapter_id: str) -> AdapterSpec:
    try:
        return REGISTRY[adapter_id]
    except KeyError:
        raise KeyError(f"Unknown adapter: {adapter_id!r}") from None


def listing() -> List[dict]:
    return [s.describe() for s in REGISTRY.values()]


# ----------------------------------------------------------------------
# dataset detection: "I picked this file/folder - what is it?"
# ----------------------------------------------------------------------

def _read_head(path: Path, limit: int = 262144) -> str:
    try:
        opener = open
        if path.suffix.lower() == ".gz":
            import gzip
            opener = gzip.open
        with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
            return handle.read(limit)
    except (OSError, EOFError):
        return ""


def detect_dataset(path, *, max_entries: int = 400) -> dict:
    """Guess which adapter(s) fit a picked path. Cheap: reads at most a few hundred KB."""
    p = Path(path).expanduser()
    out: Dict[str, Any] = {"path": str(p), "exists": p.exists(), "kind": None, "candidates": [], "autofill": {}}
    if not p.exists():
        return out

    best = {"confidence": -1.0}

    def add(adapter, reason, confidence, autofill=None):
        out["candidates"].append({"adapter": adapter, "reason": reason, "confidence": confidence})
        if autofill and confidence > best["confidence"]:          # the most confident candidate drives the autofill
            best["confidence"] = confidence
            out["autofill"] = {"adapter": adapter, "values": autofill}

    if p.is_dir():
        out["kind"] = "directory"
        names = []
        try:
            for i, child in enumerate(sorted(p.iterdir())):
                if i >= max_entries:
                    break
                names.append(child.name)
        except OSError:
            names = []
        lower = [n.lower() for n in names]
        if (p / ".git").exists():
            add("github", "Contains .git", 0.95, {"repo": str(p), "name": p.name})
        if (p / ".obsidian").is_dir() or sum(1 for n in lower if n.endswith(".md")) >= 3:
            add("obsidian", "Obsidian vault markers (.obsidian or many .md notes)", 0.9 if (p / ".obsidian").is_dir() else 0.6,
                {"vault": str(p)})
        if any(n.endswith((".jsonl", ".jsonl.gz", ".tsv", ".tsv.gz", ".json")) for n in lower):
            add("massingest", "Folder of data files", 0.5, {"source": str(p)})
        add("probulator", "Profile any folder before ingesting", 0.3, {"path": str(p)})
        return out

    out["kind"] = "file"
    name = p.name.lower()
    head = _read_head(p)
    if name.endswith((".db", ".sqlite", ".sqlite3")):
        add("db_diagnostics", "SQLite database", 0.9, {"db": str(p)})
        return out
    if name.endswith(".json") or head.lstrip().startswith(("[", "{")):
        if "haystack_sessions" in head or '"question_type"' in head:
            add("longmemeval", "LongMemEval keys (haystack_sessions / question_type)", 0.97, {"dataset": str(p)})
        if '"qa"' in head and '"conversation"' in head or '"sample_id"' in head:
            add("locomo", "LoCoMo keys (conversation / qa)", 0.95, {"dataset": str(p)})
        if '"paragraphs"' in head and ('"qas"' in head or '"context"' in head):
            add("cuad", "CUAD / SQuAD-style keys (paragraphs / qas)", 0.95, {"dataset": str(p)})
        if '"per_query"' in head:
            add("analyzer", "Ranked-retrieval result file (per_query)", 0.92, {"results": str(p)})
        if '"records"' in head and ('"metrics"' in head or '"source_diagnostics"' in head or '"question_type"' in head):
            add("analyzer", "Benchmark result file", 0.85, {"results": str(p)})
        if '"records"' in head and ('"metrics"' in head or '"source_diagnostics"' in head or '"question_type"' in head):
            add("benchmark_breakdown", "Looks like a benchmark result file", 0.8, {"results": str(p)})
        if '"results"' in head and "cuad" in name:
            add("verify_cuad", "CUAD result file", 0.7, {"result": str(p)})
    if name.endswith((".tsv", ".tsv.gz", ".jsonl", ".jsonl.gz", ".ndjson", ".json", ".bz2", ".xz")) or name.endswith(".gz"):
        add("massingest", "Corpus file", 0.5, {"source": str(p)})
        add("probulator", "Profile this file first", 0.3, {"path": str(p)})
    out["candidates"].sort(key=lambda c: -c["confidence"])
    return out


__all__ = ["Field", "AdapterSpec", "REGISTRY", "get", "listing", "detect_dataset", "CATEGORIES"]
