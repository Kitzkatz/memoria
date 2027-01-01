"""Regressions found during the 2.0.0 final hardening pass."""
import json

import pytest

import shared.memory_interface  # noqa: F401  (the application's import order)
from massingest import selection
from massingest.sources import SourceSpec
from system._query_handler import _only_registered_workers
from tui import format_goals


def _shards(tmp_path, count=4, per=3):
    source = tmp_path / "src"
    source.mkdir()
    for number in range(count):
        lines = [json.dumps({"id": f"{number}-{i}", "text": f"record {number} {i}"}) for i in range(per)]
        (source / f"part_{number}.jsonl").write_text("\n".join(lines) + "\n")
    return SourceSpec(path=str(source), format="jsonl")


def test_shard_limit_selects_the_next_unconsumed_shards(tmp_path):
    spec, work = _shards(tmp_path), tmp_path / "work"
    first = selection.select(spec, limit=2, committed=0, cache_dir=work, fingerprint="f")
    assert (first.first, first.through, first.record_limit) == (0, 2, 6)
    following = selection.select(spec, limit=1, committed=6, cache_dir=work, fingerprint="f")
    assert (following.first, following.through, following.record_limit) == (2, 3, 9)


def test_interrupted_shard_selection_is_finished_and_not_widened(tmp_path):
    spec, work = _shards(tmp_path), tmp_path / "work"
    selection.select(spec, limit=2, committed=0, cache_dir=work, fingerprint="f")
    resumed = selection.select(spec, limit=4, committed=4, cache_dir=work, fingerprint="f")
    assert resumed.resumed and resumed.through == 2
    assert selection.progress(resumed.counts, resumed.available, 4) == {
        "available": 4, "consumed": 1, "remaining": 3, "partially_consumed": 1}


def test_shard_dry_run_writes_nothing_and_bad_input_is_refused(tmp_path):
    spec, work = _shards(tmp_path), tmp_path / "work"
    selection.select(spec, limit=1, committed=0, cache_dir=work, fingerprint="f", persist=False)
    assert not work.exists()
    with pytest.raises(ValueError):
        selection.select(spec, limit=0, committed=0, cache_dir=work, fingerprint="f")


class _Scheduler:
    handlers = {"faiss": 1, "graph": 1, "attribute": 1}


class _System:
    scheduler = _Scheduler()


def test_missing_fusion_worker_keeps_vector_search():
    assert _only_registered_workers(_System(), ["fusion", "graph", "attribute"]) == ["faiss", "graph", "attribute"]


def test_tui_formats_goal_records():
    class Goal:
        id, goal, progress, status = 7, "ship", "started", "active"

    assert "ship" in format_goals([Goal()]) and "7" in format_goals([Goal()])


def test_tui_exits_at_end_of_input():
    from tui import MemoryShell

    assert MemoryShell.do_EOF(object(), "") is True


class _Execution:
    def __init__(self, finish_reason, task_stats=None):
        self.finish_reason = finish_reason
        self.task_stats = task_stats or {}


def test_missed_retrieval_deadline_is_announced_on_stderr(capsys):
    from system._query_handler import _report_retrieval_cutoff

    cutoff = _report_retrieval_cutoff(_Execution("deadline"), {"fusion"}, set(), {"fusion"}, 125, 126.4)
    out = capsys.readouterr()
    assert out.out == ""                       # stdout stays usable for JSON and MCP
    assert "QUERY_RETRIEVAL_DEADLINE_MS=125" in out.err and "NO source answered" in out.err
    assert cutoff["timed_out"] == ["fusion"] and cutoff["answered"] == []


def test_partial_and_failed_retrieval_are_announced(capsys):
    from system._query_handler import _report_retrieval_cutoff

    cutoff = _report_retrieval_cutoff(_Execution("all_complete", {1: {"error": "boom"}}), set(), {"graph"},
                                      {"fusion", "graph"}, 125, 10)
    assert cutoff["answered"] == ["fusion"]
    assert "graph failed" in capsys.readouterr().err


def test_complete_retrieval_is_silent(capsys):
    from system._query_handler import _report_retrieval_cutoff

    # A policy that finishes early on purpose leaves tasks pending; that is not a timeout.
    assert _report_retrieval_cutoff(_Execution("source_coverage"), {"graph"}, set(), {"fusion", "graph"}, 125, 10) == {}
    assert capsys.readouterr().err == ""
