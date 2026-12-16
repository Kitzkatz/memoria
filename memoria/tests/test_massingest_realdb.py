"""Ingestion through the REAL database layer (MemoryDB, real schema, real transactions).

Only the embedder and FAISS are faked.  This is the guard against the unit tests' FakeDB
drifting away from the production SQL.
"""
import pytest

from _massingest_helpers import DIM, RecordingEmbedder, load_runtime, write_tsv
from massingest import backends
from massingest import session as S
from massingest import verify as V
from massingest.dedupe import DuplicateRecordError
from massingest.pipeline import IngestConfig
from massingest.sources import SourceSpec
from retrieval.dataset_shards import attach as A

DATASET = "real-db"


class Env:
    def __init__(self, monkeypatch, tmp_path, n=25):
        from cache.config import settings
        monkeypatch.setattr(settings, "DB_PATH", str(tmp_path / "store" / "memory.db"))
        (tmp_path / "store").mkdir()
        self.runtime = load_runtime(monkeypatch)
        from db.facade import MemoryDB
        self.db = MemoryDB()
        self.tmp = tmp_path
        self.source = tmp_path / "corpus.tsv"
        write_tsv(self.source, n)
        self.spec = SourceSpec(str(self.source))
        self.embedder = RecordingEmbedder()
        self.root = tmp_path / "store" / "dataset_shards"

    def backend(self, **kw):
        return self.runtime.DatasetShardBackend(self.root, "real_ds", 10, DIM, self.runtime.source_fingerprint(self.source), **kw)

    def run(self, backend=None, **kw):
        cfg = dict(dataset=DATASET, batch_size=4, embed_batch_size=None, progress_every=1)
        cfg.update(kw.pop("cfg", {}))
        return backends.run_ingest(spec=self.spec, config=IngestConfig(**cfg), db=self.db, embedder=self.embedder,
                                   shard_backend=backend or self.backend(), **kw)

    def ledger_id(self):
        return self.runtime.checkpoint_dataset_id(DATASET, self.source)

    def counts(self):
        with self.db.lock:
            c = lambda q, *a: self.db.conn.execute(q, a).fetchone()[0]
            return (c("SELECT COUNT(*) FROM memories"), c("SELECT COUNT(*) FROM ingestion_documents WHERE dataset_id=?", self.ledger_id()),
                    c("SELECT COALESCE(MAX(committed_records),0) FROM ingestion_checkpoints WHERE dataset_id=?", self.ledger_id()))

    def entry(self, backend, status="complete", total=None):
        lay = S.resolve_layout(DATASET, str(self.source), mode="main", settings_db_path=str(self.tmp / "store" / "memory.db"))
        return S.registry_entry(lay, backend, fingerprint=self.runtime.source_fingerprint(self.source),
                                source_path=str(self.source), status=status, **({"total_records": total} if total else {}))


@pytest.fixture
def env(monkeypatch, tmp_path):
    return Env(monkeypatch, tmp_path)


def test_ingest_lands_in_real_tables_and_verifies_complete(env):
    backend = env.backend()
    report = env.run(backend)
    assert report.natural_eof and env.counts() == (25, 25, 25)
    assert S.finish(env.db, backend, env.entry(backend), report, env.root) == "complete"
    entry = A.load_registry(env.root)["datasets"][env.ledger_id()]
    result = V.inspect_dataset(env.db, backend, entry, dataset=DATASET, ledger_id=env.ledger_id(), deep=True)
    assert result.state == V.COMPLETE and result.ok, [f.__dict__ for f in result.findings]


def test_vector_ids_are_the_real_memory_ids(env):
    backend = env.backend()
    env.run(backend)
    with env.db.lock:
        db_ids = sorted(r[0] for r in env.db.conn.execute("SELECT memory_id FROM ingestion_documents WHERE dataset_id=?", (env.ledger_id(),)))
    stored = sorted(i for rows in __import__("_massingest_helpers").FakeVectorStore._persisted.values() for i in rows)
    assert db_ids == list(range(1, 26)) and set(db_ids) <= set(stored)


def test_a_failure_inside_the_real_transaction_rolls_back_and_resume_completes(env, monkeypatch):
    from db import crud
    real = crud.insert_many_with_checkpoint
    state = {"calls": 0}

    def flaky(*args, **kwargs):
        state["calls"] += 1
        if state["calls"] == 3:
            return real(*args, _test_fail_at="after_memories", **kwargs)       # dies after inserting memories, before commit
        return real(*args, **kwargs)
    monkeypatch.setattr(crud, "insert_many_with_checkpoint", flaky)
    with pytest.raises(Exception):
        env.run()
    memories, ledger, checkpoint = env.counts()
    assert memories == ledger == checkpoint == 8                               # two batches of 4; the failed one left nothing behind
    resumed = env.run(env.backend())                                           # a new process resumes
    assert resumed.natural_eof and env.counts() == (25, 25, 25)
    assert V.inspect_dataset(env.db, env.backend(), env.entry(env.backend(), "complete", 25), dataset=DATASET,
                             ledger_id=env.ledger_id(), deep=True).ok


def test_duplicate_is_refused_before_the_real_transaction_and_never_strands_a_journal_frame(env):
    env.source.write_text("".join(f"id{i % 10}\ttext {i}\n" for i in range(12)), encoding="utf-8")   # ids repeat after 10
    backend = env.backend()
    with pytest.raises(DuplicateRecordError):
        env.run(backend)
    memories, ledger, checkpoint = env.counts()
    assert memories == ledger == checkpoint == 10        # batches follow shard boundaries (4+4+2): all unique records landed
    fresh = env.backend()
    assert all(f.start_offset + f.record_count <= 10 for f in fresh.journal.list_frames())     # no orphan to get stuck on
    report = env.run(fresh, on_duplicate="skip")
    assert report.natural_eof and report.duplicates_skipped == 2 and env.counts() == (10, 10, 10)


def test_resuming_after_completion_is_a_no_op_on_the_real_database(env):
    env.run()
    before = env.counts()
    again = env.run(env.backend())
    assert again.natural_eof and again.stored == 0 and env.counts() == before


def test_attach_serves_real_ingested_vectors(env):
    import types
    backend = env.backend()
    report = env.run(backend)
    S.finish(env.db, backend, env.entry(backend), report, env.root)
    from _massingest_helpers import text_vector
    system = types.SimpleNamespace(db=env.db, vector_store=types.SimpleNamespace(search=lambda v, k=None: ([], [])))
    results = A.attach_registered_datasets(system, env.root, build_backend=lambda e, r: backend)
    assert results[0]["attached"] and results[0]["committed"] == 25
    ids, dists = system.vector_store.search(text_vector("anything"), 5)
    assert len(ids) == 5 and dists == sorted(dists) and set(ids) <= set(range(1, 26))
