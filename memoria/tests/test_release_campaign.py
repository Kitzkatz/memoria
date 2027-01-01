"""Regressions found during the 2.0.0 release hardening campaign."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent


class _Crash(BaseException):
    pass


@pytest.mark.parametrize("save", ["save", "save_to_file"])
def test_kill_during_first_index_save_leaves_a_loadable_index(tmp_path, monkeypatch, save):
    from retrieval.vector_store import VectorStore

    path = str(tmp_path / "v.index")
    store = VectorStore(dim=8, index_path=path, autosave=False)
    store.store_many([1, 2], np.eye(8, dtype=np.float32)[:2])
    real = store._write_index

    def publish_then_die(index, target):
        real(index, target)
        raise _Crash()                       # the process dies right after the index is renamed in

    monkeypatch.setattr(store, "_write_index", publish_then_die)
    with pytest.raises(_Crash):
        store.save() if save == "save" else store.save_to_file(path)

    reopened = VectorStore(dim=8, index_path=path, autosave=False)
    assert not reopened.needs_rebuild and reopened.index.ntotal == 2
    assert not list(tmp_path.glob("*.corrupt-*"))


def test_suite_ignores_the_callers_memory_environment():
    env = dict(os.environ, MEMORY_HYDRA_NORMALIZATION="minmax")
    env.pop("MEMORIA_TEST_USE_USER_CONFIG", None)
    code = "import conftest; from cache.config import settings; print(settings.HYDRA_NORMALIZATION)"
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "max"


def test_simd_source_stays_buildable_on_older_gcc():
    """GCC 9 has no _mm256_cvtsi256_si32; using it broke the whole AVX2 build there."""
    source = (REPO / "retrieval/backends/native/bp128_codec.cpp").read_text(encoding="utf-8")
    code = "\n".join(line.split("//")[0] for line in source.splitlines())
    assert "_mm256_cvtsi256_si32" not in code


def test_first_run_config_raises_no_warnings(tmp_path):
    env = dict(os.environ, XDG_CONFIG_HOME=str(tmp_path), HOME=str(tmp_path), PYTHONPATH=str(REPO))
    code = "import warnings; warnings.simplefilter('error', RuntimeWarning); import cache.config"
    run = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


@pytest.mark.parametrize("library", ["", "not-a-library"])
def test_requested_compression_that_cannot_load_is_reported(tmp_path, monkeypatch, library):
    from cache.config import settings
    from db import compression

    if library:
        (tmp_path / library).write_bytes(b"junk")
        library = str(tmp_path / library)
    monkeypatch.setattr(settings, "DB_COMPRESSION", "sqlite_zstd")
    monkeypatch.setattr(settings, "DB_ZSTD_LIBRARY", library)

    class Connection:
        class conn:
            enable_load_extension = staticmethod(lambda flag: None)

            @staticmethod
            def load_extension(path):
                raise OSError("invalid ELF header")

    with pytest.warns(RuntimeWarning, match="uncompressed"):
        assert compression.load_compression(Connection()) is False


def _catalog(tmp_path):
    from retrieval.dataset_shards.catalog import DatasetShardCatalog
    catalog = DatasetShardCatalog(tmp_path, "d", 10)
    catalog.initialize()
    return catalog


@pytest.mark.parametrize("leftover", [None, ".manifest.json.abc.tmp"])
def test_shard_allocation_recovers_from_a_crash_before_the_manifest(tmp_path, leftover):
    catalog = _catalog(tmp_path)
    orphan = catalog.dataset_path / "shard_000000"
    orphan.mkdir()
    if leftover:
        (orphan / leftover).write_text("{")
    assert catalog.allocate_shard()["shard_id"] == "shard_000000"
    assert [m["shard_id"] for m in catalog.list_shards()] == ["shard_000000"]


def test_shard_allocation_never_discards_unexplained_files(tmp_path):
    catalog = _catalog(tmp_path)
    orphan = catalog.dataset_path / "shard_000000"
    orphan.mkdir()
    (orphan / "embeddings.journal").write_bytes(b"data")
    with pytest.raises(FileExistsError, match="not empty"):
        catalog.allocate_shard()
    assert (orphan / "embeddings.journal").read_bytes() == b"data"


@pytest.mark.parametrize("tail,recovers", [(b"\0" * 500, True), (b"\0" * 100 + b"x" + b"\0" * 100, False)])
def test_journal_drops_only_an_all_zero_tail(tmp_path, tail, recovers):
    from retrieval.dataset_shards.journal import DatasetShardJournal
    catalog = _catalog(tmp_path)
    shard = catalog.allocate_shard()["shard_id"]
    journal = DatasetShardJournal(catalog)
    journal.append_batch(shard, 0, ["a", "b"], np.ones((2, 8), np.float32), source_fingerprint="fp")
    path = journal.path_for(shard)
    good = path.read_bytes()
    path.write_bytes(good + tail)
    if recovers:
        assert len(DatasetShardJournal(catalog).scan(shard)) == 1
        assert path.read_bytes() == good
    else:
        with pytest.raises(RuntimeError, match="frame marker"):
            DatasetShardJournal(catalog).scan(shard)
        assert path.read_bytes() == good + tail


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_embeddings_are_refused_before_anything_is_written(bad):
    from massingest.pipeline import IngestConfig, MassIngestor

    class Embedder:
        def embed_many_array(self, texts, batch_size=None):
            out = np.ones((len(texts), 4), np.float32)
            out[-1, 0] = bad
            return out

    class Backend:
        dimension = 4
        written = False

        class catalog:
            list_shards = staticmethod(lambda: [])

        def next_batch_limit(self, size, **kw):
            return size

        def append_batch(self, *args):
            self.written = True

    backend = Backend()
    writes = []
    ingestor = MassIngestor(
        config=IngestConfig(batch_size=3), embedder=Embedder(), shard_backend=backend,
        source_factory=lambda skip: iter([("a", "one"), ("b", "two words"), ("c", "three more words")]),
        writer=lambda *args: writes.append(args),
    )
    with pytest.raises(RuntimeError, match="NaN or infinite values for 1 record.*'a'"):
        ingestor.run()
    assert not backend.written and not writes


@pytest.mark.parametrize("triggers", [True, False])
def test_fts5_catchup_never_leaves_a_transaction_open(tmp_path, triggers):
    """With triggers the catch-up finds nothing to do; it must still end its transaction."""
    import sqlite3
    from retrieval.fts5_index import backfill_fts5, ensure_fts5

    conn = sqlite3.connect(tmp_path / "f.db")
    conn.execute("CREATE TABLE memories(id INTEGER PRIMARY KEY, tokens TEXT, tombstone INTEGER DEFAULT 0)")
    ensure_fts5(conn, backfill=False)
    if not triggers:
        conn.execute("DROP TRIGGER memories_fts_ai")
    conn.execute("""INSERT INTO memories(tokens) VALUES ('["alpha"]')""")
    conn.commit()
    for expected in (0 if triggers else 1, 0):
        assert backfill_fts5(conn) == expected
        assert not conn.in_transaction
    assert conn.execute("SELECT rowid FROM memories_fts WHERE memories_fts MATCH 'alpha'").fetchall() == [(1,)]


@pytest.mark.parametrize("suffix", [".gz", ".xz", ".bz2"])
def test_truncated_compressed_source_is_reported_plainly(tmp_path, capsys, suffix):
    import bz2
    import gzip
    import lzma
    from massingest.cli import main

    pack = {".gz": gzip.compress, ".xz": lzma.compress, ".bz2": bz2.compress}[suffix]
    path = tmp_path / ("c.jsonl" + suffix)
    path.write_bytes(pack(b'{"id":"1","text":"x"}\n' * 50)[:30])
    assert main(["inspect", "--source", str(path)]) == 2
    assert "truncated or corrupt" in capsys.readouterr().err


@pytest.mark.parametrize("already_failed", [False, True])
def test_resume_takes_the_shard_size_from_disk(tmp_path, already_failed):
    """A different free-memory reading (or a failed resume's empty folder) must not move the dataset."""
    from massingest.session import existing_shard_sizes
    from retrieval.dataset_shards.backend import shard_dataset_id
    from retrieval.dataset_shards.catalog import DatasetShardCatalog
    from retrieval.dataset_shards.journal import DatasetShardJournal

    source = tmp_path / "c.tsv"
    source.write_text("1\ta\n")
    catalog = DatasetShardCatalog(tmp_path / "shards", shard_dataset_id("c", source, "fp", 300), 300)
    catalog.initialize()
    shard = catalog.allocate_shard()["shard_id"]
    DatasetShardJournal(catalog).append_batch(shard, 0, ["1"], np.ones((1, 8), np.float32), source_fingerprint="fp")
    if already_failed:
        DatasetShardCatalog(tmp_path / "shards", shard_dataset_id("c", source, "fp", 250), 250).initialize()
    assert existing_shard_sizes(tmp_path / "shards", "c", source, "fp") == [300]
    assert existing_shard_sizes(tmp_path / "shards", "c", source, "other") == []


@pytest.mark.parametrize("headers,status", [
    ({"host": "127.0.0.1:5200"}, 200), ({"host": "[::1]:5200"}, 200), ({}, 200),
    ({"host": "evil.example"}, 403), ({"host": "127.0.0.1:5200", "origin": "https://evil.example"}, 403),
])
def test_coordinator_refuses_browser_and_rebound_requests(headers, status):
    from distributed.coordinator import Coordinator, CoordinatorServer

    server = CoordinatorServer(Coordinator(), port=0)
    try:
        assert server.dispatch("GET", "/v1/status", headers, b"")[0] == status
    finally:
        server.httpd.server_close()


def test_malformed_config_error_names_the_file(tmp_path):
    folder = tmp_path / "memoria"
    folder.mkdir()
    (folder / "config.toml").write_text("x = [")
    env = dict(os.environ, XDG_CONFIG_HOME=str(tmp_path), HOME=str(tmp_path), PYTHONPATH=str(REPO))
    run = subprocess.run([sys.executable, "-c", "import cache.config"], cwd=REPO, env=env,
                         capture_output=True, text=True)
    assert run.returncode != 0 and "Invalid TOML in" in run.stderr and "config.toml" in run.stderr


@pytest.mark.parametrize("adapter", ["longmemeval_adapter", "cuad_adapter", "locomoeval_adapter"])
def test_adapter_scripts_use_this_checkout_over_a_stale_install(tmp_path, adapter):
    """Run as a script, an adapter must not pick up an older installed ``cache`` package."""
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / "__init__.py").write_text("")
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    run = subprocess.run([sys.executable, str(REPO / "benchmark" / f"{adapter}.py"), "--help"],
                         cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr[-800:]
