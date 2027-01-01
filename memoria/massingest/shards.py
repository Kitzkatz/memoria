"""``shard-status``, ``shard-consolidate`` and ``shard-cleanup`` for registered datasets."""
from __future__ import annotations

import json
import os
import sys

COMMANDS = ("shard-status", "shard-consolidate", "shard-cleanup", "shard-clamp")


def _say(message: str) -> None:
    print(f"[massingest] {message}", flush=True)


def _fail(message: str, code: int = 1) -> int:
    print(f"[massingest] error: {message}", file=sys.stderr)
    return code


def _open(args):
    """``(layout, registry entry, backend)`` for an ingested dataset."""
    from retrieval.dataset_shards import attach
    from retrieval.dataset_shards.backend import shard_root
    from . import cli

    spec = cli.spec_from_args(args)
    settings_db = None
    if args.store == "main":
        from cache.config import settings
        settings_db = settings.DB_PATH
    layout = cli._layout(args, spec.path, settings_db)
    root = shard_root(layout.store_dir)
    entry = attach.load_registry(root)["datasets"].get(layout.ledger_id)
    if entry is None:
        raise ValueError(f"Dataset {layout.dataset!r} is not registered; ingest it first.")
    return layout, entry, attach._default_backend(entry, root)


def cmd_status(args) -> int:
    from retrieval.dataset_shards import cleanup

    _, entry, backend = _open(args)
    status = cleanup.shard_status(backend, complete=entry.get("status") == "complete")
    if args.json:
        print(json.dumps(status, indent=2))
    else:
        for key, value in status.items():
            print(f"{key.replace('_', ' '):26}: {value}")
    return 0


def cmd_clamp(args) -> int:
    from retrieval.dataset_shards import cleanup

    _, _entry, backend = _open(args)
    if args.set is not None or args.clear:
        cleanup.set_clamp(backend, args.set)
        if cleanup.running_activity(backend):
            _say("A job is running; it applies the new value at its next batch boundary.")
    value, source = backend.manager.budget.configured()
    _say(f"Memory clamp: {value:,} MiB ({source}).")
    return 0


def cmd_cleanup(args) -> int:
    from cache.config import settings
    from retrieval.dataset_shards import cleanup

    _, entry, backend = _open(args)
    with cleanup.maintenance_lock(backend, "cleanup"):
        plan = cleanup.plan_cleanup(backend, include_sources=args.include_sources)
        for item in plan["items"]:
            print(f"  {item['kind']:8}{item['size']:>14,} bytes  {item['path']}")
        for reason in plan["kept"]:
            print(f"  kept: {reason}")
        _say(f"{len(plan['items'])} file(s), {plan['bytes']:,} bytes would be removed.")
        if args.include_sources and any(i["kind"] == "source" for i in plan["items"]):
            _say("WARNING: removing sources leaves only the compressed (approximate) published vectors for those "
                 "shards. Exact vectors can then only be recreated by embedding the text again.")
        if not plan["items"]:
            return 0
        if not getattr(settings, "SHARD_DELETION_ENABLED", False):
            _say("Preview only: deletion is disabled (SHARD_DELETION_ENABLED = false).")
            return 0 if not (args.confirm or args.yes) else 1
        needs_token = getattr(settings, "SHARD_CLEANUP_CONFIRMATION", True)
        if args.confirm != plan["token"] and not (args.yes and not needs_token):
            if args.confirm:
                return _fail("That confirmation does not match this preview. Nothing was removed.")
            _say(f"Nothing removed. To delete exactly these files, add: --confirm {plan['token']}")
            return 0
        removed = cleanup.apply_cleanup(backend, plan, reason="manual")
        _say(f"Removed {removed} file(s). Record: {cleanup.dataset_dir(backend) / cleanup.RECORD_NAME}")
    return 0


def _use_profiles(names) -> None:
    """Rebuild the live settings with the profiles a dataset was ingested with.

    Consolidation stays in-process, and ``cache.config`` is already imported by now.
    ``MEMORY_<SETTING>`` variables still win.
    """
    from cache import config
    from . import profiles

    if list(config.settings.CONFIG_PROFILES) == list(names):
        return
    os.environ[profiles.ENV_VAR] = ",".join(names)
    fresh = config._resolve_packaged_paths(config._build_settings())
    for name in dir(fresh):
        if name.isupper():
            setattr(config.settings, name, getattr(fresh, name))


def cmd_consolidate(args) -> int:  # pragma: no cover - exercised through the CLI tests
    from cache.config import settings
    from . import cli

    if not getattr(settings, "SHARD_MANUAL_CONSOLIDATION", True):
        return _fail("Manual consolidation is disabled (SHARD_MANUAL_CONSOLIDATION = false).")
    _, entry, _backend = _open(args)
    if entry.get("status") != "complete":
        return _fail("The dataset is not complete. Resume the ingestion first.")
    if entry.get("on_duplicate") == "skip":
        return _fail("This dataset was ingested with --on-duplicate skip, which consolidation does not support.")
    keep = args.user_chose_profiles or args.no_default_profile
    recorded = entry.get("config_profiles")
    if recorded is not None and not keep:
        _use_profiles(recorded)
    elif recorded is None and not keep:
        _say("This dataset predates profile recording. Pass --config-profile (for example bulk_ingest) "
             "if the settings below are not the ones you ingested with.")
    _say(f"Consolidated index: IVFPQ nlist={settings.FAISS_NLIST} m={settings.FAISS_M} nbits={settings.FAISS_NBITS} "
         f"nprobe={settings.FAISS_NPROBE}, training sample {settings.SHARD_CODEBOOK_SAMPLE_SIZE:,}; "
         f"profiles: {','.join(settings.CONFIG_PROFILES) or '(none)'}")
    # The ingest path already handles "nothing left to ingest": train, stage, publish.
    ingest = ["ingest", "--source", args.source, "--store", args.store, "--consolidate",
              "--shard-size", str(entry["shard_size"])]
    for flag, value in (("--dataset", args.dataset), ("--cache-dir", args.cache_dir), ("--format", args.format),
                        ("--id-field", args.id_field), ("--text-field", args.text_field),
                        ("--list-key", args.list_key), ("--shard-pattern", args.shard_pattern),
                        ("--expected-shards", args.expected_shards), ("--expected-records", args.expected_records)):
        if value is not None:
            ingest += [flag, str(value)]
    for prefix in args.shard_id_prefix or []:
        ingest += ["--shard-id-prefix", prefix]
    if args.strict:
        ingest.append("--strict")
    if args.no_default_profile:
        ingest.append("--no-default-profile")
    return cli.main(ingest)


def run(args) -> int:
    from retrieval.dataset_shards.cleanup import CleanupError

    handler = {"shard-status": cmd_status, "shard-consolidate": cmd_consolidate,
               "shard-cleanup": cmd_cleanup, "shard-clamp": cmd_clamp}[args.command]
    before = os.environ.get("MEMORY_CONFIG_PROFILES")
    try:
        return handler(args)
    except (CleanupError, OSError, ValueError, RuntimeError) as exc:
        return _fail(str(exc))
    finally:
        if args.command == "shard-consolidate":
            if before is None:
                os.environ.pop("MEMORY_CONFIG_PROFILES", None)
            else:
                os.environ["MEMORY_CONFIG_PROFILES"] = before
