"""`massingest status` / `verify` end to end: real SQLite file, real shard data, exit codes."""
import json
import sqlite3

import pytest

from _massingest_helpers import DIM
from massingest import cli
from massingest import session as S
from retrieval.dataset_shards import attach as A
from retrieval.dataset_shards.backend import shard_root
from test_massingest_pipeline import DATASET, Rig, runtime  # noqa: F401


def build(runtime, tmp_path, monkeypatch, *, n=25, limit=None):
    """Ingest into <work>/ingest.sqlite + <work>/dataset_shards exactly where the CLI will look."""
    rig = Rig(runtime, tmp_path, monkeypatch, n=n)
    work = tmp_path / "work"
    work.mkdir()
    backend = runtime.DatasetShardBackend(shard_root(work), "mass_ds", 10, DIM, runtime.source_fingerprint(rig.source))
    cfg = {"limit_docs": limit} if limit else {}
    report = rig.run(backend=backend, cfg=cfg)
    lay = S.resolve_layout(DATASET, str(rig.source), mode="isolated", settings_db_path="x.db", cache_dir=str(work))
    disk = sqlite3.connect(lay.db_path)
    rig.db.conn.backup(disk)
    disk.close()
    entry = S.registry_entry(lay, backend, fingerprint=runtime.source_fingerprint(rig.source), source_path=str(rig.source), status="partial")
    S.finish(rig.db, backend, entry, report, shard_root(work))
    return rig, work, backend


def argv(cmd, rig, work, *extra):
    return [cmd, "--source", str(rig.source), "--dataset", DATASET, "--cache-dir", str(work), *extra]


def run(capsys, *args):
    code = cli.main(list(args))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_not_started_when_nothing_exists(runtime, tmp_path, monkeypatch, capsys):
    rig = Rig(runtime, tmp_path, monkeypatch, n=5)
    code, out, _ = run(capsys, *argv("status", rig, tmp_path / "nowhere", "--json"))
    data = json.loads(out)
    assert code == 0 and data["state"] == "not_started"
    assert not (tmp_path / "nowhere").exists()                        # asking must not create anything


def test_complete_dataset_reports_complete_and_verifies(runtime, tmp_path, monkeypatch, capsys):
    rig, work, _ = build(runtime, tmp_path, monkeypatch)
    code, out, _ = run(capsys, *argv("status", rig, work, "--json"))
    data = json.loads(out)
    assert code == 0 and data["state"] == "complete" and data["facts"]["committed"] == 25
    code, out, _ = run(capsys, *argv("verify", rig, work, "--deep"))
    assert code == 0 and "COMPLETE (verified)" in out and "25 committed" in out


def test_limited_run_is_reported_partial_with_the_resume_hint(runtime, tmp_path, monkeypatch, capsys):
    rig, work, _ = build(runtime, tmp_path, monkeypatch, limit=12)
    code, out, _ = run(capsys, *argv("status", rig, work))
    assert code == 0 and "PARTIAL (resumable)" in out and "Run the same ingestion command again" in out


def test_verify_fails_with_exit_code_1_on_damage(runtime, tmp_path, monkeypatch, capsys):
    rig, work, backend = build(runtime, tmp_path, monkeypatch)
    shard = next(m for m in backend.catalog.list_shards() if m["status"] == "sealed")
    (backend.catalog._shard_path(shard["shard_id"]) / backend.manager.index_filename).unlink()
    code, out, _ = run(capsys, *argv("verify", rig, work))
    assert code == 1 and "INCONSISTENT" in out and "index_missing" in out
    code, _, _ = run(capsys, *argv("status", rig, work))
    assert code == 1


def test_changed_source_is_flagged_but_a_finished_dataset_stays_complete(runtime, tmp_path, monkeypatch, capsys):
    rig, work, _ = build(runtime, tmp_path, monkeypatch)
    rig.source.write_text(rig.source.read_text() + "extra-doc\tnew text\n")
    code, out, _ = run(capsys, *argv("verify", rig, work))
    assert code == 0 and "source_changed" in out and "COMPLETE" in out
    code, out, _ = run(capsys, *argv("verify", rig, work, "--no-source-check"))
    assert "source_changed" not in out


def test_a_registered_dataset_with_a_missing_database_is_an_error(runtime, tmp_path, monkeypatch, capsys):
    rig, work, _ = build(runtime, tmp_path, monkeypatch)
    (work / "ingest.sqlite").unlink()
    code, out, _ = run(capsys, *argv("status", rig, work))
    assert code == 1 and "no_checkpoint" in out


def test_status_and_verify_change_no_file(runtime, tmp_path, monkeypatch, capsys):
    rig, work, _ = build(runtime, tmp_path, monkeypatch)
    snap = lambda: {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(work.rglob("*"))
                    if p.is_file() and p.name not in ("fingerprints.json",)}
    before = snap()
    run(capsys, *argv("status", rig, work))
    run(capsys, *argv("verify", rig, work, "--deep"))
    assert snap() == before


def test_defaults_to_the_isolated_store_for_the_standalone_tool():
    assert cli.build_parser().parse_args(["status", "--source", "x"]).store == "isolated"
