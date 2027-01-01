"""Resource-aware defaults must never overwhelm a small machine nor override a user's choice."""
from types import SimpleNamespace

import pytest

from massingest import autoconfig as A


def probe(cpus=8, avail_gib=16.0, total_gib=None):
    total = (total_gib or avail_gib) * 1024
    return A.SystemProbe(cpus, total, avail_gib * 1024)


def test_big_machine_gets_the_proven_defaults():
    rec = A.recommend(probe(8, 32))
    assert (rec.batch_size, rec.embed_batch_size, rec.shard_size) == (512, 4, 500_000)
    assert rec.shard_max_loaded == 4


@pytest.mark.parametrize("gib,batch", [(1.0, 64), (3.0, 128), (6.0, 256), (8.0, 512), (64.0, 512)])
def test_batch_size_scales_down_with_memory(gib, batch):
    assert A.recommend(probe(8, gib)).batch_size == batch


def test_shard_vectors_fit_a_quarter_of_available_memory():
    for gib in (0.5, 1, 2, 4, 6, 8, 16, 64):
        p = probe(8, gib)
        rec = A.recommend(p)
        loaded_mib = rec.shard_max_loaded * rec.shard_size * 384 * 4 / A.MIB
        assert A.MIN_SHARD_SIZE <= rec.shard_size <= A.DEFAULT_SHARD_SIZE
        if rec.shard_size > A.MIN_SHARD_SIZE:                     # above the floor, the budget must hold
            assert loaded_mib <= p.memory_available_mib * 0.25 + 1e-6
        assert rec.shard_size % A.SHARD_STEP == 0


def test_tiny_machines_are_floored_not_zeroed():
    rec = A.recommend(probe(1, 0.1))
    assert rec.batch_size == 64 and rec.embed_batch_size == 2 and rec.shard_size == A.MIN_SHARD_SIZE


def test_higher_dimension_means_smaller_shards():
    small = A.recommend(probe(8, 4), dimension=384).shard_size
    big = A.recommend(probe(8, 4), dimension=1536).shard_size
    assert big < small


def test_dedupe_budget_follows_memory():
    assert A.recommend(probe(8, 32)).dedupe_max_keys > A.recommend(probe(8, 2)).dedupe_max_keys >= 100_000


def test_notes_explain_every_choice():
    notes = " ".join(A.recommend(probe(4, 8)).notes)
    assert "batch_size" in notes and "embed_batch_size" in notes and "shard_size" in notes


# ------------------------------------------------------------------ applying to settings

def test_defaults_are_lowered_to_fit():
    settings = SimpleNamespace(DATASET_SHARD_SIZE=500_000, DATASET_SHARD_MAX_LOADED=2)
    msgs = A.apply_to_settings(settings, A.recommend(probe(4, 2)))
    assert settings.DATASET_SHARD_SIZE < 500_000 and msgs


def test_user_chosen_values_are_never_changed_but_may_warn():
    settings = SimpleNamespace(DATASET_SHARD_SIZE=400_000, DATASET_SHARD_MAX_LOADED=3)
    msgs = A.apply_to_settings(settings, A.recommend(probe(4, 2)))
    assert (settings.DATASET_SHARD_SIZE, settings.DATASET_SHARD_MAX_LOADED) == (400_000, 3)
    assert any("warning" in m for m in msgs)


def test_a_big_machine_changes_nothing():
    settings = SimpleNamespace(DATASET_SHARD_SIZE=500_000, DATASET_SHARD_MAX_LOADED=2)
    assert A.apply_to_settings(settings, A.recommend(probe(16, 64))) == []
    assert settings.DATASET_SHARD_SIZE == 500_000


# ------------------------------------------------------------------ probing never raises

def test_probe_returns_sane_numbers_on_this_machine():
    p = A.probe_system()
    assert p.cpu_count >= 1 and 0 < p.memory_available_mib <= p.memory_total_mib + 1


def test_probe_falls_back_safely(monkeypatch):
    monkeypatch.setattr(A, "_meminfo_linux", lambda: (_ for _ in ()).throw(OSError("no /proc")))
    monkeypatch.setattr(A.os, "sysconf", lambda name: (_ for _ in ()).throw(ValueError(name)))
    monkeypatch.setitem(__import__("sys").modules, "psutil", None)
    p = A.probe_system()
    assert p.source.startswith("fallback") and p.memory_available_mib == A.FALLBACK_MEMORY_MIB * 0.5
