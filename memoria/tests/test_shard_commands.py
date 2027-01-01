"""The shard commands through the real CLI, real FAISS and a stand-in embedder."""
import json
import sqlite3
import types

import pytest

pytest.importorskip("faiss")

from cache.config import settings
from _massingest_helpers import DIM, FakeCrud, FakeDB, RecordingEmbedder, write_tsv
from massingest import backends, cli


@pytest.fixture
def env(tmp_path, monkeypatch):
    from db import crud

    for name, value in {"VECTOR_DIM": DIM, "FAISS_NLIST": 2, "FAISS_M": 2, "FAISS_NBITS": 4, "FAISS_NPROBE": 2,
                        "DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB": 0, "MEMCLAMP_RESERVE_MIB": 0,
                        "DB_PATH": settings.DB_PATH, "VECTOR_INDEX_PATH": settings.VECTOR_INDEX_PATH,
                        "CACHE_PATH": settings.CACHE_PATH, "DATASET_SHARD_SIZE": settings.DATASET_SHARD_SIZE,
                        "DATASET_SHARD_ROOT": "dataset_shards"}.items():
        monkeypatch.setattr(settings, name, value)

    class FileDB(FakeDB):
        def __init__(self, path):
            fresh = not path.exists()
            if fresh:
                super().__init__()
                target = sqlite3.connect(path)
                self.conn.backup(target)
                target.close()
            import threading
            self.lock = threading.RLock()
            self.conn = sqlite3.connect(path, check_same_thread=False)
            self.conn.row_factory = sqlite3.Row

    def construct():
        from pathlib import Path
        system = types.SimpleNamespace(db=FileDB(Path(settings.DB_PATH)), embedder=RecordingEmbedder())
        return types.SimpleNamespace(controller=types.SimpleNamespace(system=system))

    monkeypatch.setattr(backends, "construct_memory", construct)
    monkeypatch.setattr(crud, "insert_many_with_checkpoint", FakeCrud())
    source = tmp_path / "source.tsv"
    write_tsv(source, 100)
    common = ["--source", str(source), "--cache-dir", str(tmp_path / "work")]

    def run(command, *extra):
        return cli.main([command, *common, *extra])

    run.work = tmp_path / "work"
    run.ingest = lambda *extra: run("ingest", "--shard-size", "40", "--no-autoconfig", "--no-default-profile", *extra)
    run.files = lambda pattern: sorted(run.work.rglob(pattern))
    return run


def status(run, capsys):
    capsys.readouterr()
    assert run("shard-status", "--json") == 0
    return json.loads(capsys.readouterr().out)


def preview(run, capsys, *extra):
    capsys.readouterr()
    assert run("shard-cleanup", *extra) == 0
    out = capsys.readouterr().out
    token = out.split("--confirm ")[1].split()[0] if "--confirm " in out else None
    return out, token


def test_manual_consolidation_of_a_finished_ingestion(env, capsys):
    assert env.ingest() == 0
    assert status(env, capsys)["consolidation"] == "recommended"
    assert env("shard-consolidate") == 0
    after = status(env, capsys)
    assert after["consolidation"] == "published"
    assert after["sources_retained"] == 3 and after["eligible_for_consolidation"] == 0


def test_automatic_consolidation_setting(env, capsys, monkeypatch):
    monkeypatch.setattr(settings, "SHARD_AUTO_CONSOLIDATION", True)
    assert env.ingest() == 0
    assert status(env, capsys)["consolidation"] == "published"


def test_disabled_consolidation_is_refused(env, capsys, monkeypatch):
    monkeypatch.setattr(settings, "SHARD_MANUAL_CONSOLIDATION", False)
    assert env.ingest("--consolidate") == 2
    assert env.ingest() == 0
    assert env("shard-consolidate") == 1
    assert status(env, capsys)["consolidation"] == "disabled"


def test_cleanup_previews_only_while_deletion_is_disabled(env, capsys):
    assert env.ingest("--consolidate") == 0
    before = env.files("*")
    out, token = preview(env, capsys, "--include-sources")
    assert "Preview only" in out and token is None
    assert env("shard-cleanup", "--yes") == 1
    assert env.files("*") == before


def test_cleanup_needs_the_preview_token_and_keeps_sources_unless_asked(env, capsys, monkeypatch):
    assert env.ingest("--consolidate") == 0
    monkeypatch.setattr(settings, "SHARD_DELETION_ENABLED", True)
    _, token = preview(env, capsys)
    assert env("shard-cleanup", "--confirm", "wrong") == 1
    assert env("shard-cleanup", "--include-sources", "--confirm", token) == 1   # different file list
    assert len(env.files("embeddings.journal")) == 3
    assert env("shard-cleanup", "--confirm", token) == 0
    assert env.files("embeddings.journal") == [] and env.files("shard_*.faiss") == []
    assert len(env.files("vectors.faiss")) == 4                                  # 3 sources + published

    _, token = preview(env, capsys, "--include-sources")
    assert env("shard-cleanup", "--include-sources", "--confirm", token) == 0
    assert len(env.files("vectors.faiss")) == 1
    records = [json.loads(line) for line in env.files("deletions.jsonl")[0].read_text().splitlines()]
    assert sum(r["event"] == "deleted" for r in records) == 3 + 6 + 3
    assert env("verify", "--deep") == 0
    assert env.ingest("--consolidate") == 0                                      # re-run still works


def test_damaged_published_index_blocks_source_removal(env, capsys, monkeypatch):
    assert env.ingest("--consolidate") == 0
    monkeypatch.setattr(settings, "SHARD_DELETION_ENABLED", True)
    data = env.files("vectors.ivfdata")[0]
    raw = bytearray(data.read_bytes())
    raw[0] ^= 0xFF
    data.write_bytes(bytes(raw))
    out, _ = preview(env, capsys, "--include-sources")
    assert "no verified published index" in out
    assert " source " not in out and " stage " not in out


def test_partial_dataset_cannot_be_consolidated_manually(env):
    assert env.ingest("--limit-docs", "50") == 0
    assert env("shard-consolidate") == 1


def test_busy_dataset_is_not_cleaned(env, capsys, monkeypatch):
    from massingest import shards
    from retrieval.dataset_shards import cleanup

    assert env.ingest() == 0
    args = cli.build_parser().parse_args(["shard-status", "--source", str(env.work.parent / "source.tsv"),
                                          "--cache-dir", str(env.work)])
    backend = shards._open(args)[2]
    with cleanup.maintenance_lock(backend, "ingest"):
        assert status(env, capsys)["consolidation"] == "running (ingest)"
        assert env("shard-cleanup") == 1


@pytest.mark.parametrize("survive", range(12))
def test_cleanup_interrupted_at_any_file_can_be_finished(env, capsys, monkeypatch, survive):
    from pathlib import Path

    assert env.ingest("--consolidate") == 0
    monkeypatch.setattr(settings, "SHARD_DELETION_ENABLED", True)
    _, token = preview(env, capsys, "--include-sources")
    real, done = Path.unlink, []

    def crash(self, *args, **kwargs):
        if len(done) == survive:
            raise KeyboardInterrupt
        done.append(self)
        real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", crash)
    with pytest.raises(KeyboardInterrupt):
        env("shard-cleanup", "--include-sources", "--confirm", token)
    monkeypatch.setattr(Path, "unlink", real)
    assert env("verify", "--deep") == 0
    _, token = preview(env, capsys, "--include-sources")
    assert env("shard-cleanup", "--include-sources", "--confirm", token) == 0
    assert env("verify", "--deep") == 0 and env.files("shard_*.faiss") == []


def open_backend(env):
    from massingest import shards

    args = cli.build_parser().parse_args(["shard-status", "--source", str(env.work.parent / "source.tsv"),
                                          "--cache-dir", str(env.work)])
    return shards._open(args)[2]


def test_automatic_cleanup_respects_required_confirmation(env, monkeypatch):
    monkeypatch.setattr(settings, "SHARD_DELETION_ENABLED", True)
    monkeypatch.setattr(settings, "SHARD_AUTO_CLEANUP", True)
    assert env.ingest("--consolidate") == 0
    assert len(env.files("embeddings.journal")) == 3 and len(env.files("shard_*.faiss")) == 3


def test_manifest_disagreement_blocks_deletion(env):
    from retrieval.dataset_shards import cleanup

    assert env.ingest("--consolidate") == 0
    backend = open_backend(env)
    shard_id = backend.catalog.list_shards()[0]["shard_id"]
    manifest = backend.catalog._shard_path(shard_id) / "manifest.json"
    value = json.loads(manifest.read_text())
    value["record_count"] -= 1
    manifest.write_text(json.dumps(value))
    plan = cleanup.plan_cleanup(backend, include_sources=True)
    assert shard_id not in {i["shard_id"] for i in plan["items"]}


def test_searching_one_shard_without_its_source_is_an_error(env, capsys, monkeypatch):
    assert env.ingest("--consolidate") == 0
    monkeypatch.setattr(settings, "SHARD_DELETION_ENABLED", True)
    _, token = preview(env, capsys, "--include-sources")
    assert env("shard-cleanup", "--include-sources", "--confirm", token) == 0
    backend = open_backend(env)
    shard_id = backend.catalog.list_shards()[0]["shard_id"]
    query = [0.0] * DIM
    with pytest.raises(RuntimeError, match="cannot be searched on its own"):
        backend.manager.search(query, k=3, shard_ids=[shard_id])
    assert len(backend.manager.search(query, k=3)[0]) == 3
