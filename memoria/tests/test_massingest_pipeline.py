"""End-to-end tests of the mass-ingestion pipeline against the REAL shard backend."""
import numpy as np
import pytest

from cache.config import settings

from _massingest_helpers import (
    DIM, FakeCrud, FakeDB, FakeVectorStore, RecordingEmbedder, load_runtime, text_vector, write_tsv,
)
from massingest import backends
from massingest.pipeline import ConsoleReporter, IngestConfig, MassIngestor, default_record_factory
from massingest.sources import SourceSpec, iter_source

DATASET = "mass-test"


class Rig:
    """One isolated ingestion environment: db + real shard backend + fakes."""

    def __init__(self, runtime, tmp_path, monkeypatch, *, n=25, shard_size=10, fail_first=False, name="a"):
        self.runtime = runtime
        self.tmp = tmp_path
        self.root = tmp_path / name
        self.root.mkdir(parents=True, exist_ok=True)
        self.source = self.root / "source.tsv"
        self.records = write_tsv(self.source, n)
        self.spec = SourceSpec(str(self.source))
        self.db = FakeDB()
        self.embedder = RecordingEmbedder()
        self.crud = FakeCrud(fail_first=fail_first)
        monkeypatch.setattr(runtime.crud, "insert_many_with_checkpoint", self.crud)
        self.shard_size = shard_size
        self.backend = self.new_backend()

    def new_backend(self):
        return self.runtime.DatasetShardBackend(
            self.root / "shards", "mass_ds", self.shard_size, DIM, self.runtime.source_fingerprint(self.source))

    def run(self, *, backend=None, events=None, **overrides):
        cfg = dict(dataset=DATASET, batch_size=4, embed_batch_size=None, progress_every=1)
        cfg.update(overrides.pop("cfg", {}))
        return backends.run_ingest(
            spec=self.spec, config=IngestConfig(**cfg), db=self.db, embedder=self.embedder,
            shard_backend=backend or self.backend, on_event=events, **overrides)

    def checkpoint(self):
        ledger_id = self.runtime.checkpoint_dataset_id(DATASET, self.source)
        return self.runtime.get_checkpoint(self.db, ledger_id)

    def vectors_by_memory_id(self):
        out = {}
        for path, rows in FakeVectorStore._persisted.items():
            if path and str(self.root) in str(path):
                out.update(rows)
        return out


@pytest.fixture
def runtime(monkeypatch):
    return load_runtime(monkeypatch)


# ----------------------------------------------------------------- basic correctness

def test_full_ingest_commits_everything_in_source_order(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=25)
    report = rig.run()

    assert report.stored == 25 and report.committed_total == 25 and report.natural_eof
    assert rig.checkpoint()["committed_records"] == 25
    assert [m["text"] for m in rig.db.memories()] == [t for _, t in rig.records]
    assert [r["source_id"] for r in rig.db.ledger()] == [i for i, _ in rig.records]
    assert rig.backend.count() == 25
    assert rig.backend.journal.list_frames() == []
    assert len(rig.backend.retired_shards()) == 3          # 10 + 10 + 5


def test_commit_is_durable_before_the_checkpoint_and_the_shard_is_sealed_with_exact_offsets(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=10)             # exactly one shard worth of records
    report = rig.run()
    assert report.stored == 10 and rig.checkpoint()["committed_records"] == 10
    assert rig.backend.count() == 10 and rig.backend.journal.list_frames() == []   # journal drained only after commit
    retired = rig.backend.retired_shards()
    assert len(retired) == 1
    manifest, marker = retired[0]
    assert manifest["record_count"] == 10 and marker["start_offset"] == 0 and marker["end_offset"] == 10
    index_path = rig.backend.catalog._shard_path(manifest["shard_id"]) / rig.backend.manager.index_filename
    assert index_path.is_file()                                  # a sealed shard always has its index on disk


def test_every_vector_lands_on_its_own_memory_even_with_length_sorting(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=30)
    rig.run()
    vectors = rig.vectors_by_memory_id()
    assert len(vectors) == 30
    for memory in rig.db.memories():
        expected = text_vector(memory["normalized_text"])
        assert np.allclose(vectors[memory["id"]], expected), memory


def test_length_sort_feeds_longest_first_and_changes_nothing_else(runtime, tmp_path, monkeypatch):
    sorted_rig = Rig(runtime, tmp_path, monkeypatch, n=24, name="sorted")
    sorted_rig.run(cfg={"embed_length_sort": True})
    plain_rig = Rig(runtime, tmp_path, monkeypatch, n=24, name="plain")
    plain_rig.run(cfg={"embed_length_sort": False})

    first_batch = sorted_rig.embedder.calls[0]
    lengths = [len(t.split()) for t in first_batch]
    assert lengths == sorted(lengths, reverse=True)
    assert plain_rig.embedder.calls[0] == [t.lower() for _, t in plain_rig.records[:4]]

    assert [m["text"] for m in sorted_rig.db.memories()] == [m["text"] for m in plain_rig.db.memories()]
    assert sorted(sorted_rig.embedder.embedded_texts) == sorted(plain_rig.embedder.embedded_texts)
    sv, pv = sorted_rig.vectors_by_memory_id(), plain_rig.vectors_by_memory_id()
    assert sorted(map(tuple, np.round(list(sv.values()), 6))) == sorted(map(tuple, np.round(list(pv.values()), 6)))


# ----------------------------------------------------------------- resume / recovery

def test_resume_after_limit_continues_without_duplicates(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=25)
    first = rig.run(cfg={"limit_docs": 10})
    assert first.stored == 10 and not first.natural_eof

    embedded_before = len(rig.embedder.embedded_texts)
    second = rig.run(backend=rig.new_backend())
    assert second.stored == 15 and second.committed_base == 10 and second.committed_total == 25
    assert len(rig.embedder.embedded_texts) - embedded_before == 15          # nothing re-embedded
    assert [r["source_id"] for r in rig.db.ledger()] == [i for i, _ in rig.records]
    assert rig.checkpoint()["committed_records"] == 25


def test_limit_below_existing_checkpoint_is_refused(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=12)
    rig.run()
    with pytest.raises(RuntimeError, match="exceeding the requested limit_docs"):
        rig.run(backend=rig.new_backend(), cfg={"limit_docs": 5})


def test_limit_equal_to_checkpoint_is_a_clean_no_op(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=12)
    rig.run(cfg={"limit_docs": 8})
    report = rig.run(backend=rig.new_backend(), cfg={"limit_docs": 8})
    assert report.stored == 0 and report.committed_total == 8


def test_orphan_journal_frame_is_reused_after_database_failure(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=8, shard_size=100, fail_first=True)
    with pytest.raises(RuntimeError, match="simulated SQLite commit failure"):
        rig.run()
    assert len(rig.backend.journal.list_frames()) == 1
    assert rig.checkpoint() is None
    embedded = len(rig.embedder.embedded_texts)

    report = rig.run(backend=rig.new_backend())
    assert report.committed_total == 8
    assert report.journal_reused_docs == 4                           # the orphan batch came from the journal
    assert len(rig.embedder.embedded_texts) - embedded == 4          # only the second batch was embedded
    assert [r["source_id"] for r in rig.db.ledger()] == [i for i, _ in rig.records]
    assert rig.backend.journal.list_frames() == []


def test_changed_source_refuses_to_resume(runtime, tmp_path, monkeypatch):
    from massingest.checkpoint import CheckpointError
    rig = Rig(runtime, tmp_path, monkeypatch, n=12)
    rig.run(cfg={"limit_docs": 4})
    rig.source.write_text(rig.source.read_text() + "doc-9999\textra\n")
    with pytest.raises(CheckpointError, match="fingerprint mismatch"):
        rig.run(backend=rig.new_backend())


# ----------------------------------------------------------------- cancellation

def test_cooperative_cancel_stops_at_a_batch_boundary_and_resumes(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=25)
    seen = {"batches": 0}

    def on_event(ev):
        if ev["type"] == "progress":
            seen["batches"] += 1

    report = rig.run(events=on_event, should_stop=lambda: seen["batches"] >= 2)
    assert report.cancelled and not report.natural_eof
    assert 0 < report.stored < 25                                      # stopped early, on a batch boundary
    assert rig.checkpoint()["committed_records"] == report.stored
    assert rig.backend.journal.list_frames() == []                      # nothing left half-written

    final = rig.run(backend=rig.new_backend())
    assert final.committed_total == 25 and final.natural_eof and not final.cancelled
    assert [r["source_id"] for r in rig.db.ledger()] == [i for i, _ in rig.records]


# ----------------------------------------------------------------- journal lookup gating

class CountingBackend:
    """Delegates to the real backend while counting journal scans."""

    def __init__(self, real):
        self._real = real
        self.lookups = 0

    def find_batch_any(self, *a, **k):
        self.lookups += 1
        return self._real.find_batch_any(*a, **k)

    def __getattr__(self, name):
        return getattr(self._real, name)


def test_journal_lookup_is_skipped_when_there_is_no_orphan(runtime, tmp_path, monkeypatch):
    monkeypatch.delenv("MEMORIA_JOURNAL_LOOKUP", raising=False)
    rig = Rig(runtime, tmp_path, monkeypatch, n=20, shard_size=100)
    counting = CountingBackend(rig.backend)
    rig.run(backend=counting)
    assert counting.lookups == 0


def test_journal_lookup_env_override_restores_scan_every_batch(runtime, tmp_path, monkeypatch):
    monkeypatch.setenv("MEMORIA_JOURNAL_LOOKUP", "always")
    rig = Rig(runtime, tmp_path, monkeypatch, n=20, shard_size=100)
    counting = CountingBackend(rig.backend)
    rig.run(backend=counting)
    assert counting.lookups == 5


# ----------------------------------------------------------------- validation of inputs

def test_embedder_returning_wrong_row_count_is_rejected(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=8)
    rig.embedder.embed_many_array = lambda texts, batch_size=None: np.zeros((len(texts) - 1, DIM), dtype=np.float32)
    with pytest.raises(RuntimeError, match="Embedder returned matrix"):
        rig.run()


def test_embedder_returning_wrong_dimension_is_rejected(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=8)
    rig.embedder.embed_many_array = lambda texts, batch_size=None: np.zeros((len(texts), DIM + 1), dtype=np.float32)
    with pytest.raises(RuntimeError, match="does not match configured dimension"):
        rig.run()


def test_config_validation():
    with pytest.raises(ValueError):
        IngestConfig(batch_size=0).validate()
    with pytest.raises(ValueError):
        IngestConfig(embed_batch_size=0).validate()
    with pytest.raises(ValueError):
        IngestConfig(fts5_backfill_interval=0).validate()
    with pytest.raises(ValueError):
        IngestConfig(limit_docs=-1).validate()
    assert IngestConfig(batch_size=512, fts5_backfill_interval=8, fts5_target_docs=4096).validate().effective_fts5_interval == 8
    assert IngestConfig(batch_size=2048, fts5_backfill_interval=8, fts5_target_docs=4096).validate().effective_fts5_interval == 2


# ----------------------------------------------------------------- FTS5 cadence

def test_fts5_catchup_runs_at_interval_and_at_the_end(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=20, shard_size=1000)
    calls = []
    ingestor = MassIngestor(
        config=IngestConfig(dataset=DATASET, batch_size=2, fts5_backfill_interval=3, progress_every=1),
        source_factory=lambda skip: iter(rig.records[skip:]),
        embedder=rig.embedder, shard_backend=rig.backend,
        writer=backends.make_sqlite_writer(rig.db, "L", str(rig.source), "fp"),
        db=rig.db, ledger_dataset_id="L",
        fts5_catchup=lambda: calls.append(1) or 6,
    )
    report = ingestor.run()
    assert report.committed_total == 20
    assert len(calls) == 4            # 10 batches: after 3, 6, 9 and the 1-batch tail
    assert report.fts5_backfill_calls == 4 and report.fts5_indexed_docs == 24


# ----------------------------------------------------------------- events

def test_events_stream_has_progress_window_and_done(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=20, shard_size=100)
    events = []
    rig.run(events=events.append)
    kinds = [e["type"] for e in events]
    assert kinds[0] == "fingerprint" or "start" in kinds
    assert "start" in kinds and "progress" in kinds and kinds[-1] == "done"
    progress = [e for e in events if e["type"] == "progress"]
    assert progress[-1]["committed"] == 20
    for key in ("rate", "eta", "shard_pct", "embed_rate", "db_rate", "faiss_rate", "seconds"):
        assert key in progress[-1]
    done = events[-1]
    assert done["critical_path"]["rows"] and done["stored"] == 20


def test_a_crashing_event_observer_cannot_break_ingestion(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=12)

    def bad(_event):
        raise ValueError("observer bug")

    assert rig.run(events=bad).committed_total == 12


def test_console_reporter_renders_the_familiar_blocks(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=12)
    lines = []
    rig.run(events=ConsoleReporter(lines.append))
    text = "\n".join(lines)
    assert "COMMIT CONFIRMED" in text and "STAGE PROFILE" in text
    assert "MAIN-THREAD CRITICAL PATH" in text and "DB hidden behind embed" in text


def test_report_can_be_persisted(runtime, tmp_path, monkeypatch):
    import json
    rig = Rig(runtime, tmp_path, monkeypatch, n=8)
    report = rig.run()
    out = backends.write_report(report, tmp_path / "out" / "report.json")
    assert json.loads(out.read_text())["committed_total"] == 8


def test_default_record_factory_record_shape():
    import json
    rec = default_record_factory("Hello  World FOO", {"doc_id": "x"})
    assert rec.text == "Hello  World FOO"
    assert rec.normalized_text == "hello  world foo"
    assert json.loads(rec.tokens) == ["hello", "world", "foo"]
    assert rec.token_count == 3
    assert rec.metadata == {"doc_id": "x"}


# ----------------------------------------------------------------- completion contract

def test_natural_end_declares_the_verified_total_to_the_backend(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=13)
    assert rig.backend.expected_total_count is None
    report = rig.run()
    assert report.natural_eof and rig.backend.expected_total_count == 13


def test_a_cancelled_or_limited_run_never_declares_completion(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=13)
    report = rig.run(cfg={"limit_docs": 8})
    assert not report.natural_eof and rig.backend.expected_total_count is None
    rig2 = Rig(runtime, tmp_path, monkeypatch, n=13, name="c")
    calls = {"n": 0}
    rig2.run(should_stop=lambda: (calls.__setitem__("n", calls["n"] + 1) or calls["n"] > 2))
    assert rig2.backend.expected_total_count is None


def test_a_source_shorter_than_declared_fails_loudly_and_loses_nothing(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=13)
    backend = runtime.DatasetShardBackend(rig.root / "shards", "mass_ds", rig.shard_size, DIM,
                                          runtime.source_fingerprint(rig.source), expected_total_count=20)
    with pytest.raises(RuntimeError, match="ended after 13 records but 20 were expected"):
        rig.run(backend=backend)
    assert rig.checkpoint()["committed_records"] == 13                  # everything committed is intact
    assert len(rig.db.ledger()) == 13


def test_a_matching_declared_total_is_accepted(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=13)
    backend = runtime.DatasetShardBackend(rig.root / "shards", "mass_ds", rig.shard_size, DIM,
                                          runtime.source_fingerprint(rig.source), expected_total_count=13)
    assert rig.run(backend=backend).natural_eof


def test_resuming_a_finished_ingestion_is_a_harmless_no_op(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=13)
    rig.run()
    again = rig.run(backend=rig.new_backend())
    assert again.natural_eof and again.stored == 0 and rig.checkpoint()["committed_records"] == 13
    assert len(rig.db.ledger()) == 13


# ----------------------------------------------------------------- interrupted retirement (found by kill -9 stress testing)

def shard_states(backend):
    out = {}
    for m in sorted(backend.catalog.list_shards(), key=lambda m: m["shard_id"]):
        out[m["shard_id"]] = (m["status"], backend._load_retirement(m["shard_id"]) is not None,
                              (backend.catalog._shard_path(m["shard_id"]) / backend.journal.filename).exists())
    return out


def run_with_stranded_first_shard(runtime, tmp_path, monkeypatch, n=35):
    """A full ingestion in which the first shard's retirement silently never happened."""
    rig = Rig(runtime, tmp_path, monkeypatch, n=n)
    original = rig.backend._retire_shard

    def skip_first(db, ledger, shard_id):
        if shard_id == "shard_000000":
            return None                                   # as if the process died right after sealing it
        return original(db, ledger, shard_id)
    rig.backend._retire_shard = skip_first
    rig.run()
    return rig


def test_a_crash_between_sealing_and_retiring_is_completed_on_resume(runtime, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "SHARD_DELETION_ENABLED", True)
    monkeypatch.setattr(settings, "SHARD_AUTO_CLEANUP", True)
    monkeypatch.setattr(settings, "SHARD_CLEANUP_CONFIRMATION", False)
    rig = Rig(runtime, tmp_path, monkeypatch, n=35)
    original = rig.backend._retire_shard
    state = {"first": True}

    def die_once(db, ledger, shard_id):
        if state["first"]:
            state["first"] = False
            raise RuntimeError("simulated crash after sealing, before the retirement marker")
        return original(db, ledger, shard_id)
    rig.backend._retire_shard = die_once
    with pytest.raises(RuntimeError, match="simulated crash"):
        rig.run()
    assert shard_states(rig.backend)["shard_000000"] == ("sealed", False, True)       # stranded
    resumed = rig.new_backend()
    report = rig.run(backend=resumed)
    assert report.natural_eof and rig.checkpoint()["committed_records"] == 35
    states = shard_states(resumed)
    assert all(sealed == "sealed" and retired and not journal for sealed, retired, journal in states.values()), states
    assert len(rig.db.ledger()) == 35


def test_a_stranded_shard_followed_by_retired_shards_no_longer_blocks_recovery(runtime, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "SHARD_DELETION_ENABLED", True)
    monkeypatch.setattr(settings, "SHARD_AUTO_CLEANUP", True)
    monkeypatch.setattr(settings, "SHARD_CLEANUP_CONFIRMATION", False)
    rig = run_with_stranded_first_shard(runtime, tmp_path, monkeypatch)
    assert shard_states(rig.backend)["shard_000000"] == ("sealed", False, True)
    assert shard_states(rig.backend)["shard_000001"][1] is True                       # a later shard IS retired
    again = rig.run(backend=rig.new_backend())                                         # used to raise "coverage gap/overlap"
    assert again.natural_eof
    assert shard_states(rig.new_backend())["shard_000000"] == ("sealed", True, False)


def test_a_stranded_shard_with_a_missing_index_is_rebuilt_from_its_journal_then_retired(runtime, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "SHARD_DELETION_ENABLED", True)
    monkeypatch.setattr(settings, "SHARD_AUTO_CLEANUP", True)
    monkeypatch.setattr(settings, "SHARD_CLEANUP_CONFIRMATION", False)
    rig = run_with_stranded_first_shard(runtime, tmp_path, monkeypatch)
    index = rig.backend.catalog._shard_path("shard_000000") / rig.backend.manager.index_filename
    if index.exists():
        index.unlink()
    meta = index.with_name(index.name + ".meta.json")
    if meta.exists():
        meta.unlink()
    rig.run(backend=rig.new_backend())
    healed = rig.new_backend()
    assert shard_states(healed)["shard_000000"] == ("sealed", True, False)
    healed._verify_retired_shard(healed.catalog.get_shard("shard_000000"), healed._load_retirement("shard_000000"))   # raises if the rebuilt index is wrong
    assert healed.count() == 35


def test_a_sealed_shard_with_neither_marker_nor_journal_fails_loudly_and_deletes_nothing(runtime, tmp_path, monkeypatch):
    rig = run_with_stranded_first_shard(runtime, tmp_path, monkeypatch)
    shard_dir = rig.backend.catalog._shard_path("shard_000000")
    (shard_dir / rig.backend.journal.filename).unlink()
    before = sorted(p.name for p in shard_dir.iterdir())
    with pytest.raises(RuntimeError, match="cannot be verified automatically"):
        rig.run(backend=rig.new_backend())
    assert sorted(p.name for p in shard_dir.iterdir()) == before


def test_recovery_that_seals_a_shard_also_retires_it(runtime, tmp_path, monkeypatch):
    """Kill after the SQLite commit but before commit_batch: reconcile seals the shard and must retire it."""
    monkeypatch.setattr(settings, "SHARD_DELETION_ENABLED", True)
    monkeypatch.setattr(settings, "SHARD_AUTO_CLEANUP", True)
    monkeypatch.setattr(settings, "SHARD_CLEANUP_CONFIRMATION", False)
    rig = Rig(runtime, tmp_path, monkeypatch, n=35)
    original = rig.backend.commit_batch
    state = {"n": 0}

    def die_on_second(*args, **kw):
        state["n"] += 1
        if state["n"] == 3:                                # the batch that fills shard 0 -- die before it is sealed
            raise RuntimeError("simulated crash before commit_batch")
        return original(*args, **kw)
    rig.backend.commit_batch = die_on_second
    with pytest.raises(RuntimeError, match="before commit_batch"):
        rig.run()
    resumed = rig.new_backend()
    assert rig.run(backend=resumed).natural_eof
    states = shard_states(resumed)
    assert all(retired and not journal for _, retired, journal in states.values()), states
