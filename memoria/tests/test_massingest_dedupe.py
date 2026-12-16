"""Duplicate ids: refuse safely by default, or keep-first deterministically."""
import pytest

from massingest import dedupe as D
from massingest.pipeline import DuplicateRecordError
from massingest.sources import SourceSpec
from test_massingest_pipeline import DATASET, Rig, runtime  # noqa: F401


def rig_with(runtime, tmp_path, monkeypatch, ids, name="d"):
    rig = Rig(runtime, tmp_path, monkeypatch, n=1, name=name)
    rig.source.write_text("".join(f"{i}\ttext for {i}\n" for i in ids), encoding="utf-8")
    rig.backend = rig.new_backend()                     # the fingerprint covers the rewritten source
    return rig


def ledger_ids(rig):
    ledger_id = rig.runtime.checkpoint_dataset_id(DATASET, rig.source)
    with rig.db.lock:
        return sorted(r[0] for r in rig.db.conn.execute(
            "SELECT source_id FROM ingestion_documents WHERE dataset_id = ?", (ledger_id,)))


# ------------------------------------------------------------------ the stream filter

def test_stream_keeps_first_occurrence_in_order_and_counts_drops():
    stats = D.DedupeStats()
    out = list(D.dedupe_stream([("a", "1"), ("b", "2"), ("a", "3"), ("c", "2"), ("b", "9")], stats=stats))
    assert out == [("a", "1"), ("b", "2"), ("c", "2")] and (stats.seen, stats.dropped_ids, stats.dropped_text) == (5, 2, 0)


def test_text_mode_also_drops_identical_text_under_new_ids():
    stats = D.DedupeStats()
    out = list(D.dedupe_stream([("a", "same"), ("b", " same "), ("c", "other")], stats=stats, by_text=True))
    assert [i for i, _ in out] == ["a", "c"] and stats.dropped_text == 1


def test_stream_is_deterministic_and_fails_loudly_at_capacity():
    rows = [(str(i % 7), "x") for i in range(30)]
    assert list(D.dedupe_stream(rows)) == list(D.dedupe_stream(rows))
    with pytest.raises(D.DedupeCapacityError, match="memory budget"):
        list(D.dedupe_stream([(str(i), "x") for i in range(10)], max_entries=5))


def test_memory_budget_scales_with_ram_and_has_a_floor():
    assert D.max_entries_for_memory(1) == 100_000
    assert D.max_entries_for_memory(16 * 1024) > D.max_entries_for_memory(4 * 1024) > 100_000


# ------------------------------------------------------------------ policy: error (default)

def test_duplicate_inside_a_batch_is_refused_before_anything_is_written(runtime, tmp_path, monkeypatch):
    rig = rig_with(runtime, tmp_path, monkeypatch, ["a", "b", "a", "c"])          # batch_size = 4
    with pytest.raises(DuplicateRecordError, match="Duplicate record id"):
        rig.run()
    assert rig.embedder.calls == [] if hasattr(rig.embedder, "calls") else True
    assert rig.backend.journal.list_frames() == [] and rig.checkpoint() is None and ledger_ids(rig) == []


def test_duplicate_against_committed_data_is_refused_and_earlier_batches_survive(runtime, tmp_path, monkeypatch):
    ids = ["a", "b", "c", "d", "e", "f", "g", "b"]                                 # 2nd batch repeats "b"
    rig = rig_with(runtime, tmp_path, monkeypatch, ids)
    with pytest.raises(DuplicateRecordError):
        rig.run()
    assert rig.checkpoint()["committed_records"] == 4 and ledger_ids(rig) == ["a", "b", "c", "d"]
    assert rig.backend.journal.list_frames() == [] or all(f.start_offset < 4 for f in rig.backend.journal.list_frames())


def test_duplicate_against_the_in_flight_batch_is_caught_without_waiting_for_its_commit(runtime, tmp_path, monkeypatch):
    rig = rig_with(runtime, tmp_path, monkeypatch, ["a", "b", "c", "d", "d", "e", "f", "g"])
    with pytest.raises(DuplicateRecordError, match="'d'"):
        rig.run()


def test_clean_source_is_unaffected_by_the_default_policy(runtime, tmp_path, monkeypatch):
    rig = rig_with(runtime, tmp_path, monkeypatch, [f"id{i}" for i in range(11)])
    report = rig.run()
    assert report.stored == 11 and report.duplicates_skipped == 0 and report.natural_eof


def test_switching_to_skip_recovers_from_a_refused_run(runtime, tmp_path, monkeypatch):
    ids = ["a", "b", "c", "d", "e", "f", "g", "b", "h", "a"]
    rig = rig_with(runtime, tmp_path, monkeypatch, ids)
    with pytest.raises(DuplicateRecordError):
        rig.run()
    report = rig.run(backend=rig.new_backend(), on_duplicate="skip")     # a fresh process resumes from the clean prefix
    assert report.natural_eof and report.duplicates_skipped == 2
    assert ledger_ids(rig) == sorted(set(ids)) and rig.checkpoint()["committed_records"] == 8
    assert rig.backend.count() == 8


# ------------------------------------------------------------------ policy: skip

def test_skip_is_deterministic_across_cancel_and_resume(runtime, tmp_path, monkeypatch):
    ids = [f"id{i % 13}" if i % 3 == 0 else f"u{i}" for i in range(40)]
    expected = sorted(dict.fromkeys(ids))

    straight = rig_with(runtime, tmp_path, monkeypatch, ids, name="straight")
    r = straight.run(on_duplicate="skip")
    assert r.stored == len(expected) and ledger_ids(straight) == expected

    resumed = rig_with(runtime, tmp_path, monkeypatch, ids, name="resumed")
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] > 3                                      # cancel after a few batches
    first = resumed.run(on_duplicate="skip", should_stop=stop)
    assert first.cancelled and 0 < first.stored < len(expected)
    second = resumed.run(backend=resumed.new_backend(), on_duplicate="skip")
    assert second.natural_eof and ledger_ids(resumed) == expected
    assert resumed.checkpoint()["committed_records"] == len(expected)


def test_skip_text_mode_removes_repeated_text_under_different_ids(runtime, tmp_path, monkeypatch):
    rig = Rig(runtime, tmp_path, monkeypatch, n=1, name="t")
    rig.source.write_text("a\tsame text\nb\tsame text\nc\tdifferent\n", encoding="utf-8")
    rig.backend = rig.new_backend()
    report = rig.run(on_duplicate="skip", dedupe_text=True)
    assert ledger_ids(rig) == ["a", "c"] and report.duplicates_skipped == 1


def test_unknown_policy_is_rejected(runtime, tmp_path, monkeypatch):
    rig = rig_with(runtime, tmp_path, monkeypatch, ["a"])
    with pytest.raises(ValueError, match="on_duplicate"):
        rig.run(on_duplicate="overwrite")
