"""The working-memory clamp and verified mmap, on real FAISS."""
import json
import types

import numpy as np
import pytest

faiss = pytest.importorskip("faiss")

from cache.config import settings
from memclamp import budget as budget_module
from memclamp.budget import BudgetExceeded, OVERRIDE_NAME, WorkingMemory
from retrieval.dataset_shards.loading import load_index
from retrieval.vector_store import VectorStore
from test_shard_commands import env, preview, status  # noqa: F401  (fixture and helpers)
from test_shard_source_retention import (DIM, ROWS, build, corpus, flats, sha,  # noqa: F401
                                         small_faiss, training)


@pytest.fixture
def bounds(monkeypatch):
    for name, value in {"SHARD_MEMORY_CLAMP_MIN_MIB": 1, "SHARD_MEMORY_CLAMP_MAX_MIB": 1_000_000,
                        "SHARD_MEMORY_HEADROOM_MIB": 0}.items():
        monkeypatch.setattr(settings, name, value)


def test_batches_follow_the_clamp_as_it_moves(tmp_path, bounds, monkeypatch):
    monkeypatch.setattr(budget_module, "memory_mib", lambda: (100.0, 0.0))
    memory = WorkingMemory(settings, tmp_path)
    memory.begin("test")
    override = tmp_path / OVERRIDE_NAME
    sizes = []
    for mib in (64, 8, 32):
        override.write_text(str(mib))
        sizes.append(memory.batch_rows(1544, maximum=10**6))
    assert sizes[1] < sizes[2] < sizes[0]
    monkeypatch.setattr(settings, "SHARD_RUNTIME_CLAMP_ADJUSTMENT", False)
    fixed = memory.limit()
    override.write_text("1")
    assert memory.limit() == fixed


def test_overrun_is_counted_and_new_work_refused(tmp_path, bounds, monkeypatch):
    private = [100.0]
    monkeypatch.setattr(budget_module, "memory_mib", lambda: (private[0], 0.0))
    monkeypatch.setattr(settings, "SHARD_MEMORY_CLAMP_MIB", 50)
    memory = WorkingMemory(settings, tmp_path)
    memory.begin("test")
    private[0] = 180.0
    with pytest.raises(BudgetExceeded):
        memory.batch_rows(1544)
    assert memory.report()["budget_overruns"] >= 1 and memory.report()["peak_working_mib"] == 80.0


def test_too_small_a_clamp_stops_without_loss_and_resumes(corpus, bounds, monkeypatch):
    manager, sids = corpus
    before = [sha(p) for p in flats(manager, sids)]
    root = manager._consolidation_root().parent
    (root / OVERRIDE_NAME).write_text("1")
    monkeypatch.setattr(budget_module, "memory_mib", lambda: (100.0 + next(grow), 0.0))
    grow = iter(range(0, 10**6, 5))            # private memory keeps rising past the clamp
    with pytest.raises(BudgetExceeded):
        build(manager)
    assert [sha(p) for p in flats(manager, sids)] == before
    monkeypatch.setattr(budget_module, "memory_mib", lambda: (100.0, 0.0))
    (root / OVERRIDE_NAME).write_text("4096")
    assert build(manager)["count"] == ROWS * len(sids)


@pytest.mark.parametrize("enabled", [True, False])
def test_mmap_setting_controls_the_real_load(tmp_path, monkeypatch, enabled):
    monkeypatch.setattr(settings, "SHARD_MMAP", enabled)
    path = tmp_path / "flat.faiss"
    index = faiss.IndexIDMap2(faiss.IndexFlatL2(DIM))
    index.add_with_ids(np.ones((500, DIM), dtype=np.float32), np.arange(500))
    faiss.write_index(index, str(path))
    memory = WorkingMemory(settings, tmp_path)
    loaded = load_index(path, memory, "probe")
    can_map = enabled and hasattr(faiss, "IO_FLAG_MMAP_IFC") and __import__("sys").platform == "linux"
    assert (memory.load_modes["probe"] == "mmap") == can_map
    assert loaded.ntotal == 500


def test_results_do_not_depend_on_mmap(corpus, monkeypatch):
    manager, _ = corpus
    query = np.random.default_rng(3).random(DIM, dtype=np.float32)
    build(manager)
    results = []
    for enabled in (True, False):
        monkeypatch.setattr(settings, "SHARD_MMAP", enabled)
        manager._consolidated_index = None
        results.append(manager.search(query, k=5)[0])
    assert list(results[0]) == list(results[1])


def test_a_mapped_retired_store_is_never_rewritten(corpus):
    manager, sids = corpus
    store = manager.open_shard(sids[0])
    before = sha(flats(manager, sids)[0])
    assert store.read_only == hasattr(faiss, "IO_FLAG_MMAP_IFC")
    manager.save_all()
    assert sha(flats(manager, sids)[0]) == before


def test_clamp_command_persists_and_status_reports(env, capsys, bounds):
    assert env.ingest("--consolidate") == 0
    assert env("shard-clamp", "--set", "700") == 0
    value = status(env, capsys)
    assert (value["memory_clamp_mib"], value["memory_clamp_source"]) == (700, "dataset override")
    assert value["mmap_enabled"] and value["last_memory_report"]["load_modes"]
    assert env("shard-clamp", "--clear") == 0
    assert status(env, capsys)["memory_clamp_source"] == "setting"


def test_a_failure_in_the_middle_of_a_merge_raises_and_resumes(corpus, monkeypatch):
    """Used to segfault: the on-disk lists were owned twice."""
    manager, sids = corpus
    real = manager.budget.require

    def refuse_third(mib, what):
        if what == f"Merging {sids[2]}":
            raise BudgetExceeded("lowered mid-merge")
        real(mib, what)

    monkeypatch.setattr(manager.budget, "require", refuse_third)
    with pytest.raises(BudgetExceeded):
        build(manager)
    __import__("gc").collect()
    monkeypatch.setattr(manager.budget, "require", real)
    assert build(manager)["count"] == ROWS * len(sids)
