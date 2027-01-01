"""``python -m massingest`` -- bulk-load any corpus through the mass-ingestion pipeline.

    python -m massingest inspect --source data/corpus.jsonl.gz
    python -m massingest ingest  --source data/corpus.jsonl.gz --dataset mycorpus
    python -m massingest ingest  --source /data/shards/ --dataset big --expected-records 100000000
    python -m massingest status  --source data/corpus.jsonl.gz        # where is it? partial or complete?
    python -m massingest verify  --source data/corpus.jsonl.gz --deep  # read-only integrity check

``ingest`` resumes automatically (checkpoint + journal), prints structured
progress blocks, and can stream events to a JSONL file (``--events-jsonl``) for
the Memoria hub.  The ``bulk_ingest`` settings profile is selected by default
for a large ``--source`` (see ``massingest.profiles``).
"""
from __future__ import annotations

import argparse
import json
import lzma
import os
import sys
import threading
from pathlib import Path
from typing import Optional, Sequence

from . import autoconfig as _auto
from . import dedupe as _dedupe
from . import profiles as _profiles
from . import selection as _selection
from . import sources as _sources
from . import session as _session
from .events import JsonlEventSink, fanout
from .pipeline import ConsoleReporter, IngestConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="massingest", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def add_source_args(p):
        p.add_argument("--source", required=True, help="Corpus file or directory of shards")
        p.add_argument("--format", default="auto", choices=_sources.FORMATS)
        p.add_argument("--id-field", default=None, help="JSON id field (auto-detected when omitted)")
        p.add_argument("--text-field", default=None, help="JSON text field; 'a+b' joins several")
        p.add_argument("--list-key", default=None, help="Key holding the array in a wrapped JSON file")
        p.add_argument("--strict", action="store_true", help="Reject malformed records instead of skipping")
        p.add_argument("--shard-pattern", default=None, help="Glob selecting shard files in a directory")
        p.add_argument("--expected-shards", type=int, default=None,
                       help="Exact number of shard files the directory must hold (implies --strict)")
        p.add_argument("--expected-records", type=int, default=None,
                       help="Exact total record count the source must hold (implies --strict); "
                            "enables verified consolidation once every record is committed")
        p.add_argument("--shard-id-prefix", action="append", default=None, metavar="TEMPLATE",
                       help="Id prefix template for shard N, e.g. 'docs_{shard:02d}_' (repeatable; implies --strict)")

    def add_store_args(p):
        p.add_argument("--dataset", default=None, help="Checkpoint namespace (default: source name)")
        p.add_argument("--store", choices=_session.STORE_MODES, default="isolated",
                       help="main: the regular Memoria store (searchable); isolated: a private database per dataset")
        p.add_argument("--cache-dir", default=None, help="Working directory (default depends on --store)")

    insp = sub.add_parser("inspect", help="Validate a source and preview its first records (no ingest)")
    add_source_args(insp)
    insp.add_argument("--preview", type=int, default=5)
    insp.add_argument("--count", action="store_true", help="Also count all records (full pass)")
    insp.add_argument("--json", action="store_true", help="Machine-readable output")

    ing = sub.add_parser("ingest", help="Checkpointed, journaled bulk ingestion")
    add_source_args(ing)
    add_store_args(ing)
    ing.add_argument("--batch-size", type=int, default=None, help="Records per batch (default: chosen from available memory)")
    ing.add_argument("--embed-batch-size", type=int, default=None, help="Texts per embedding call (default: chosen from CPU threads)")
    ing.add_argument("--shard-size", type=int, default=None, help="Vectors per physical shard (default: chosen from available memory)")
    ing.add_argument("--shard-max-loaded", type=int, default=None, help="Shards kept in memory at once")
    ing.add_argument("--no-shards", action="store_true", help="One flat index instead of bounded shards (needs RAM for every vector)")
    ing.add_argument("--no-autoconfig", action="store_true", help="Do not size batches/shards from this machine's resources")
    ing.add_argument("--on-duplicate", choices=_dedupe.POLICIES, default="error",
                     help="error: stop before writing a batch that repeats an id (default); skip: keep the first occurrence")
    ing.add_argument("--dedupe-text", action="store_true", help="With --on-duplicate skip, also drop identical texts under different ids")
    ing.add_argument("--dedupe-max-keys", type=int, default=None, help="Memory budget (distinct keys) for --on-duplicate skip")
    ing.add_argument("--consolidate", action="store_true",
                     help="After a verified-complete ingestion, merge shards into one IVF-PQ index (needs a known total)")
    ing.add_argument("--limit-docs", type=int, default=None)
    ing.add_argument("--limit-shards", type=int, default=None, metavar="N",
                     help="Consume at most N source shard files in this run (directory sources only)")
    ing.add_argument("--progress-interval", type=int, default=10)
    ing.add_argument("--total-hint", type=int, default=None, help="Total records, for % and ETA")
    ing.add_argument("--fts5", action="store_true", help="Keep the FTS5 index caught up during ingestion")
    ing.add_argument("--no-embed-length-sort", action="store_true")
    ing.add_argument("--config-profile", action="append", default=None, metavar="NAME")
    ing.add_argument("--no-default-profile", action="store_true")
    ing.add_argument("--events-jsonl", default=None, help="Append structured progress events here")
    ing.add_argument("--report-json", default=None, help="Write the final report here")
    ing.add_argument("--dry-run", action="store_true", help="Validate + fingerprint + show the plan, store nothing")

    for name, text in (("status", "Show whether an ingestion is not started, partial (resumable) or complete"),
                       ("verify", "Read-only integrity check of an ingested dataset")):
        sp = sub.add_parser(name, help=text)
        add_source_args(sp)
        add_store_args(sp)
        sp.add_argument("--json", action="store_true", help="Machine-readable output")
        sp.add_argument("--no-source-check", action="store_true", help="Skip re-fingerprinting the source")
        if name == "verify":
            sp.add_argument("--deep", action="store_true",
                            help="Also load every shard index and re-check checksums, vector counts and memory rows")
    for name, text in (("shard-status", "Show consolidation and cleanup status for a dataset"),
                       ("shard-consolidate", "Consolidate a completed dataset's shards"),
                       ("shard-cleanup", "Preview, then (with --confirm) delete redundant shard files"),
                       ("shard-clamp", "Show or change a dataset's consolidation memory clamp")):
        sp = sub.add_parser(name, help=text)
        add_source_args(sp)
        add_store_args(sp)
        if name == "shard-consolidate":
            sp.add_argument("--config-profile", action="append", default=None, metavar="NAME",
                            help="Settings profile (default: the profiles the dataset was ingested with)")
            sp.add_argument("--no-default-profile", action="store_true")
        if name == "shard-status":
            sp.add_argument("--json", action="store_true", help="Machine-readable output")
        if name == "shard-clamp":
            sp.add_argument("--set", type=int, default=None, metavar="MIB", help="Persist a clamp; works while running")
            sp.add_argument("--clear", action="store_true", help="Go back to SHARD_MEMORY_CLAMP_MIB")
        if name == "shard-cleanup":
            sp.add_argument("--include-sources", action="store_true",
                            help="Also remove Flat originals covered by the verified published index")
            sp.add_argument("--confirm", default=None, metavar="TOKEN", help="Token printed by the preview")
            sp.add_argument("--yes", action="store_true",
                            help="Delete without a token (only when SHARD_CLEANUP_CONFIRMATION = false)")
    return parser


def spec_from_args(args, count_index_path=None) -> _sources.SourceSpec:
    return _sources.SourceSpec(
        path=args.source, format=args.format, id_field=args.id_field, text_field=args.text_field,
        strict=args.strict, list_key=args.list_key, shard_pattern=args.shard_pattern,
        count_index_path=count_index_path, expected_shards=args.expected_shards,
        expected_records=args.expected_records, shard_id_prefixes=args.shard_id_prefix,
    )


def default_dataset_name(source: str) -> str:
    p = Path(source)
    name = p.name
    for suffix in (".gz", ".bz2", ".xz", ".jsonl", ".json", ".tsv", ".txt", ".ndjson", ".csv"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
    return name or "dataset"


# ---------------------------------------------------------------- inspect

def cmd_inspect(args) -> int:
    spec = spec_from_args(args)
    try:
        files = spec.shard_files()
        rows = _sources.preview(spec, n=args.preview)
    except (OSError, ValueError) as exc:
        print(f"[massingest] cannot read source: {exc}", file=sys.stderr)
        return 2
    info = {
        "source": str(Path(args.source).resolve()),
        "kind": "directory" if spec.is_directory else "file",
        "format": spec.format if spec.format != "auto" else (
                  _sources.sniff_format(files[0]) if files else "unknown"),
        "files": len(files),
        "strict": spec.strict,
        "preview": rows,
    }
    if args.count:
        info["records"] = _sources.count_records(spec)
    if not rows and not info.get("records"):
        print(
            "[massingest] no usable records found; check the format and --id-field/--text-field",
            file=sys.stderr,
        )
        if args.json:
            print(json.dumps(info, indent=2))
        return 3
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print(f"Source : {info['source']} ({info['kind']}, {info['files']} file(s), format={info['format']})")
        if info["strict"]:
            print("Strict validation is on (declared shard/record expectations or --strict).")
        if "records" in info:
            print(f"Records: {info['records']:,}")
        for row in rows:
            print(f"  {row['id']!r}: {row['text']!r} ({row['chars']} chars)")
    return 0


# ---------------------------------------------------------------- ingest

def _load_clamp():  # pragma: no cover - needs cache.config
    from memclamp import get_clamp
    return get_clamp("massingest")


def _load_perf():  # pragma: no cover - needs cache.config
    from cache.config import settings
    from perf import meter_from_settings
    return meter_from_settings(settings)


def _layout(args, source_path: str, settings_db_path=None):
    dataset = args.dataset or default_dataset_name(args.source)
    if args.store == "main" and settings_db_path is None:
        from cache.config import settings
        settings_db_path = settings.DB_PATH
    return _session.resolve_layout(dataset, source_path, mode=args.store, settings_db_path=settings_db_path or "memory.db",
                                   cache_dir=args.cache_dir)


def _fail(message: str, code: int = 1) -> int:
    print(f"[massingest] error: {message}", file=sys.stderr)
    return code


def _consolidation_choice(args, settings):
    """``(consolidate, refusal)`` from the ``--consolidate`` flag and the two settings."""
    automatic = bool(getattr(settings, "SHARD_AUTO_CONSOLIDATION", False))
    if args.consolidate:
        if not (automatic or getattr(settings, "SHARD_MANUAL_CONSOLIDATION", True)):
            return False, "Consolidation is disabled (SHARD_MANUAL_CONSOLIDATION = false)."
        return True, None
    return automatic and args.on_duplicate != "skip" and not args.no_shards, None


def cmd_ingest(args) -> int:  # pragma: no cover - needs the full runtime (FAISS, ONNX, MemoryInterface)
    from . import fingerprint as _fp

    if not Path(args.source).exists():
        return _fail(f"Source not found: {args.source}", 2)
    if args.consolidate and args.on_duplicate == "skip":
        return _fail("--consolidate cannot be combined with --on-duplicate skip (the codebook sample must match the stored records).", 2)
    dataset = args.dataset or default_dataset_name(args.source)

    if args.dry_run:                                   # a dry run must not create anything on disk
        spec = spec_from_args(args)
        fingerprint = _fp.source_fingerprint(spec.path, memo=_fp.FingerprintMemo())
        layout = _session.resolve_layout(dataset, spec.path, mode=args.store, settings_db_path="memory.db", cache_dir=args.cache_dir)
        if args.limit_shards is not None:
            settings_db = None
            if args.store == "main":
                from cache.config import settings
                settings_db = settings.DB_PATH
            layout = _session.resolve_layout(dataset, spec.path, mode=args.store,
                                             settings_db_path=settings_db or "memory.db", cache_dir=args.cache_dir)
            try:
                chosen = _selection.select(spec, limit=args.limit_shards, committed=_committed_on_disk(layout),
                                           cache_dir=layout.cache_dir, fingerprint=fingerprint, persist=False)
            except (OSError, ValueError) as exc:
                return _fail(str(exc), 2)
            print(f"[massingest] {_selection.describe(chosen)}")
        print(f"[massingest] dry run OK: dataset={dataset} store={layout.mode} fingerprint={fingerprint[:16]}... cache={layout.cache_dir}")
        return 0

    from cache.config import settings
    from retrieval.dataset_shards import attach as _attach
    from retrieval.dataset_shards.backend import DatasetShardBackend, shard_dataset_id, shard_root
    from .backends import codebook_sources, construct_memory, run_ingest, write_report

    if args.limit_shards is not None:
        if args.limit_shards < 1:
            return _fail("--limit-shards must be at least 1", 2)
        if not Path(args.source).is_dir():
            return _fail("--limit-shards needs --source to be a directory of shard files", 2)
        if args.on_duplicate == "skip":
            return _fail("--limit-shards cannot be combined with --on-duplicate skip "
                         "(skipped records make shard boundaries unknown).", 2)
        if args.consolidate:
            return _fail("--limit-shards cannot be combined with --consolidate (the codebook sample reads every "
                         "source shard). Run shard-consolidate after the dataset is complete.", 2)

    consolidate, refusal = _consolidation_choice(args, settings)
    if refusal:
        return _fail(refusal, 2)
    if args.limit_shards is not None and consolidate:
        consolidate = False
        print("[massingest] Automatic consolidation is skipped for a shard-limited run.")
    args.consolidate = consolidate

    layout = _session.resolve_layout(dataset, args.source, mode=args.store, settings_db_path=settings.DB_PATH, cache_dir=args.cache_dir)
    layout.cache_dir.mkdir(parents=True, exist_ok=True)
    spec = spec_from_args(args, count_index_path=str(layout.count_index_path))
    memo = _fp.FingerprintMemo(layout.memo_path)
    if layout.mode == "isolated":
        settings.DB_PATH = str(layout.db_path)
        settings.VECTOR_INDEX_PATH = str(layout.cache_dir / "ingest.faiss")
        settings.CACHE_PATH = str(layout.cache_dir / ".unused-embedding-cache.pkl")

    # ---- sizes chosen from this machine unless the user said otherwise --------------------
    batch_size, embed_batch, dedupe_max = args.batch_size, args.embed_batch_size, args.dedupe_max_keys
    if not args.no_autoconfig:
        rec = _auto.recommend(_auto.probe_system(), dimension=int(settings.VECTOR_DIM))
        for message in _auto.apply_to_settings(settings, rec):
            print(f"[massingest] auto-config: {message}", flush=True)
        batch_size = batch_size or rec.batch_size
        embed_batch = embed_batch or rec.embed_batch_size
        dedupe_max = dedupe_max or rec.dedupe_max_keys
        print("[massingest] auto-config: " + "; ".join(rec.notes), flush=True)
    batch_size = batch_size or 512
    dedupe_max = dedupe_max or 10_000_000
    if args.shard_size:
        settings.DATASET_SHARD_SIZE = int(args.shard_size)
    if args.shard_max_loaded:
        settings.DATASET_SHARD_MAX_LOADED = int(args.shard_max_loaded)
    shard_size = 2_147_483_647 if args.no_shards else int(settings.DATASET_SHARD_SIZE)

    fingerprint = _fp.source_fingerprint(spec.path, memo=memo)
    root = shard_root(layout.store_dir)
    started = _session.existing_shard_sizes(root, dataset, Path(spec.path).resolve(), fingerprint)
    if started and shard_size not in started[:1]:
        if (args.shard_size or args.no_shards) and shard_size not in started:
            return _fail(f"this dataset was started with shard size {started[0]:,}; resume with "
                         f"--shard-size {started[0]} (or leave the option out)", 2)
        if not (args.shard_size or args.no_shards):
            print(f"[massingest] Resuming with the shard size the data was written with: {started[0]:,}", flush=True)
            shard_size = settings.DATASET_SHARD_SIZE = started[0]
    expected_total = args.expected_records
    if args.consolidate and expected_total is None:
        print("[massingest] consolidation needs the exact record count; counting the source...", flush=True)
        expected_total = _sources.count_records(spec)
    backend = DatasetShardBackend(
        root=root,
        dataset_id=shard_dataset_id(dataset, Path(spec.path).resolve(), fingerprint, shard_size),
        shard_size=shard_size,
        dimension=int(settings.VECTOR_DIM),
        source_fingerprint_value=fingerprint,
        expected_total_count=expected_total,
        enable_consolidation=bool(args.consolidate),
    )
    from retrieval.dataset_shards.cleanup import CleanupError, maintenance_lock
    lock = maintenance_lock(backend, "consolidating ingest" if args.consolidate else "ingest")
    try:
        lock.__enter__()                              # held until the process exits this function
    except CleanupError as exc:
        return _fail(str(exc))
    entry = _session.registry_entry(
        layout, backend, fingerprint=fingerprint, source_path=str(Path(spec.path).resolve()), status="partial",
        on_duplicate=args.on_duplicate, store=layout.mode,
        config_profiles=list(getattr(settings, "CONFIG_PROFILES", []) or []))
    existing = _attach.load_registry(root)["datasets"].get(layout.ledger_id)
    if existing is None or existing.get("status") != "complete":
        _attach.register_dataset(root, entry)          # a crash from here on is visibly partial, never "complete"

    print(f"[massingest] Store: {layout.mode} ({layout.db_path}); dataset {dataset!r}", flush=True)
    print("[massingest] Constructing MemoryInterface...", flush=True)
    memory = construct_memory()
    system = memory.controller.system
    from distributed.attach import maybe_attach
    maybe_attach(system, settings)                    # DIST_ENABLED: share embedding with other computers
    if args.fts5:
        from retrieval.fts5_index import ensure_fts5
        ensure_fts5(system.db.conn, system.db.lock, backfill=False)

    stop = threading.Event()
    sinks = [ConsoleReporter()]
    if args.events_jsonl:
        sinks.append(JsonlEventSink(args.events_jsonl))
    limit_docs, chosen = args.limit_docs, None
    if args.limit_shards is None:
        _selection.clear_state(layout.cache_dir)          # an unlimited run takes everything
    if args.limit_shards is not None:
        from .checkpoint import CheckpointStore
        try:
            chosen = _selection.select(spec, limit=args.limit_shards,
                                       committed=CheckpointStore(system.db).committed(layout.ledger_id),
                                       cache_dir=layout.cache_dir, fingerprint=fingerprint)
        except (OSError, ValueError) as exc:
            return _fail(str(exc), 2)
        print(f"[massingest] {_selection.describe(chosen)}", flush=True)
        if not chosen.covers_everything:
            limit_docs = chosen.record_limit if limit_docs is None else min(limit_docs, chosen.record_limit)
    config = IngestConfig(
        dataset=dataset, batch_size=batch_size, embed_batch_size=embed_batch,
        progress_every=args.progress_interval, limit_docs=limit_docs,
        read_past_limit=chosen is None,
        embed_length_sort=not args.no_embed_length_sort, total_hint=args.total_hint or expected_total,
    )
    try:
        if args.consolidate:
            backend.prepare_shared_codebook(system.embedder, codebook_sources(spec), embed_batch_size=embed_batch or 4)
        report = run_ingest(
            spec=spec, config=config, db=system.db, embedder=system.embedder, shard_backend=backend,
            fts5=args.fts5, clamp=_load_clamp(), perf=_load_perf(), on_event=fanout(*sinks), should_stop=stop.is_set, memo=memo,
            on_duplicate=args.on_duplicate, dedupe_text=args.dedupe_text, dedupe_max_keys=dedupe_max,
        )
    except KeyboardInterrupt:
        stop.set()
        print("[massingest] Interrupted; the run is resumable. Run the same command again to continue.", file=sys.stderr)
        return 130
    except (_dedupe.DuplicateRecordError, _dedupe.DedupeCapacityError, _sources.SourceError, RuntimeError, ValueError) as exc:
        print(f"[massingest] The ingestion stopped and is partial; nothing committed was lost. "
              "Run `status` to see where it stands.", file=sys.stderr)
        return _fail(str(exc))
    finally:
        for sink in sinks:
            if hasattr(sink, "close"):
                sink.close()
        if chosen is not None:          # also printed after an interrupted or failed run
            from .checkpoint import CheckpointStore
            done = _selection.progress(chosen.counts, chosen.available,
                                       CheckpointStore(system.db).committed(layout.ledger_id))
            print(f"[massingest] Source shards: consumed this run {done['consumed'] - chosen.first} of "
                  f"{chosen.selected} selected | consumed in total {done['consumed']} of {done['available']} | "
                  f"remaining {done['remaining']}" + (" (one partly consumed)" if done["partially_consumed"] else ""),
                  flush=True)

    try:
        status = _session.finish(system.db, backend, entry, report, root)
    except _attach.AttachError as exc:
        return _fail(f"the ingestion ended but could not be verified, so it is NOT marked complete: {exc}")
    if args.report_json:
        write_report(report, args.report_json)
    if report.duplicates_skipped:
        print(f"[massingest] Skipped {report.duplicates_skipped:,} duplicate record(s).")
    if status == "complete":
        print(f"[massingest] COMPLETE: {report.committed_total:,} records committed and verified. Database: {settings.DB_PATH}")
        if (not args.consolidate and args.on_duplicate != "skip" and len(backend.catalog.list_shards()) > 1
                and getattr(settings, "SHARD_MANUAL_CONSOLIDATION", True)):
            print("[massingest] Consolidation is recommended (optional): run shard-consolidate for this source.")
        if layout.mode == "main":
            print("[massingest] The dataset is registered and is searched automatically by recall and the MCP server.")
    else:
        print(f"[massingest] PARTIAL: {report.committed_total:,} records committed. Run the same command again to resume.")
    return 0


def _inspect_dataset(args, deep: bool):
    from . import fingerprint as _fp
    from .verify import inspect_dataset
    from retrieval.dataset_shards import attach as _attach
    from retrieval.dataset_shards.backend import shard_root

    spec = spec_from_args(args)
    settings_db = None
    if args.store == "main":
        from cache.config import settings
        settings_db = settings.DB_PATH
    layout = _layout(args, spec.path, settings_db)
    root = shard_root(layout.store_dir)
    entry = _attach.load_registry(root)["datasets"].get(layout.ledger_id)
    if not layout.db_path.is_file():
        db = None
    else:
        db = _session.open_readonly_db(layout.db_path)
    if db is None:
        # No database: nothing was ever ingested -- unless the registry says otherwise (database lost).
        report = inspect_dataset(_EmptyDB(), None, entry, dataset=layout.dataset, ledger_id=layout.ledger_id)
        return report, layout
    backend = _attach._default_backend(entry, root) if entry else None
    state = _selection.load_state(layout.cache_dir)
    fingerprint = None
    if not args.no_source_check:
        fingerprint = _fp.source_fingerprint(spec.path, memo=_fp.FingerprintMemo(layout.memo_path))
    report = inspect_dataset(db, backend, entry, dataset=layout.dataset, ledger_id=layout.ledger_id,
                             current_fingerprint=fingerprint, deep=deep)
    if state and report.facts.get("committed") is not None:
        report.facts["source_shards"] = _selection.progress(
            state.get("counts", []), int(state.get("available", 0)), report.facts["committed"])
    return report, layout


def _committed_on_disk(layout) -> int:
    """Committed records of an existing dataset, read without creating or changing anything."""
    if not layout.db_path.is_file():
        return 0
    from .checkpoint import CheckpointStore
    db = _session.open_readonly_db(layout.db_path)
    try:
        return CheckpointStore(db).committed(layout.ledger_id)
    finally:
        db.conn.close()


class _EmptyDB:
    """Stands in for a database that does not exist yet (nothing was ever ingested)."""

    def __init__(self):
        import sqlite3
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute("CREATE TABLE ingestion_checkpoints (dataset_id TEXT, committed_records INTEGER, source_path TEXT, source_fingerprint TEXT)")
        self.conn.execute("CREATE TABLE ingestion_documents (dataset_id TEXT, source_id TEXT, memory_id INTEGER)")


def _print_report(report, layout, as_json: bool) -> None:
    if as_json:
        print(json.dumps(dict(report.as_dict(), store=layout.mode, database=str(layout.db_path)), indent=2))
        return
    label = {"not_started": "NOT STARTED", "partial": "PARTIAL (resumable)", "complete": "COMPLETE (verified)",
             "inconsistent": "INCONSISTENT"}[report.state]
    print(f"Dataset : {report.dataset}  [{layout.mode} store: {layout.db_path}]")
    print(f"State   : {label}")
    facts = report.facts
    if facts.get("committed") is not None:
        extra = f", {facts['shard_records']:,} in shards" if "shard_records" in facts else ""
        print(f"Records : {facts['committed']:,} committed ({facts.get('ledger', 0):,} in the source ledger{extra})")
    shards = facts.get("source_shards")
    if shards:
        print(f"Source shards: {shards['consumed']} of {shards['available']} consumed, {shards['remaining']} remaining")
    for finding in report.findings:
        print(f"  [{finding.level.upper():7}] {finding.code}: {finding.message}")


def cmd_status(args) -> int:  # pragma: no cover - needs the full runtime
    try:
        report, layout = _inspect_dataset(args, deep=False)
    except (OSError, ValueError, RuntimeError) as exc:
        return _fail(str(exc))
    _print_report(report, layout, args.json)
    return 0 if report.state != "inconsistent" else 1


def cmd_verify(args) -> int:  # pragma: no cover - needs the full runtime
    try:
        report, layout = _inspect_dataset(args, deep=args.deep)
    except (OSError, ValueError, RuntimeError) as exc:
        return _fail(str(exc))
    _print_report(report, layout, args.json)
    return 0 if report.ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    # Set before the profile default below writes MEMORY_CONFIG_PROFILES.
    user_chose = _profiles.ENV_VAR in os.environ or any(a.startswith("--config-profile") for a in argv)
    if argv and argv[0] in ("ingest", "shard-consolidate"):
        # Must precede any import of cache.config (see massingest.profiles).
        try:
            decision = _profiles.apply_default_profiles(argv[1:])
        except ValueError as exc:
            print(f"[massingest] {exc}", file=sys.stderr)
            return 2
        if decision.applied:
            print(f"[massingest] Settings profiles: {decision.env_value or '(none)'} ({decision.reason})", flush=True)
    args = parser.parse_args(argv)
    args.user_chose_profiles = user_chose
    try:
        return _dispatch(args)
    except (EOFError, lzma.LZMAError) as exc:      # gzip, bzip2 and xz raise these, not OSError
        print(f"[massingest] cannot read source: compressed file is truncated or corrupt ({exc})", file=sys.stderr)
        return 2


def _dispatch(args) -> int:
    if args.command == "inspect":
        return cmd_inspect(args)
    if args.command == "status":
        return cmd_status(args)
    if args.command == "verify":
        return cmd_verify(args)
    if args.command.startswith("shard-"):
        from .shards import run
        return run(args)
    return cmd_ingest(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
