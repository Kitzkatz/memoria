"""A fresh ``--consolidate`` ingestion with real FAISS, plus the journal deletion setting."""
import types

import pytest

pytest.importorskip("faiss")

from cache.config import settings
from test_massingest_pipeline import Rig, DIM
from massingest.backends import codebook_sources


@pytest.fixture
def runtime(monkeypatch):
    """Same as the faked ingest runtime, but with the real VectorStore."""
    from db import crud
    from massingest import fingerprint
    from massingest.checkpoint import CheckpointStore
    from retrieval.dataset_shards.backend import DatasetShardBackend

    for name, value in {"FAISS_NLIST": 2, "FAISS_M": 2, "FAISS_NBITS": 4, "FAISS_NPROBE": 2,
                        "DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB": 0, "MEMCLAMP_RESERVE_MIB": 0}.items():
        monkeypatch.setattr(settings, name, value, raising=False)
    return types.SimpleNamespace(
        crud=crud, DatasetShardBackend=DatasetShardBackend,
        source_fingerprint=fingerprint.source_fingerprint,
        checkpoint_dataset_id=fingerprint.checkpoint_dataset_id,
        get_checkpoint=lambda db, ledger_id: CheckpointStore(db).get(ledger_id))


def consolidating_rig(runtime, tmp_path, monkeypatch, n):
    rig = Rig(runtime, tmp_path, monkeypatch, n=n, shard_size=40)
    rig.new_backend = lambda: runtime.DatasetShardBackend(
        rig.root / "shards", "mass_ds", 40, DIM, runtime.source_fingerprint(rig.source),
        expected_total_count=n, enable_consolidation=True)
    rig.backend = rig.new_backend()
    return rig


def ingest(rig):
    rig.backend.prepare_shared_codebook(rig.embedder, codebook_sources(rig.spec), embed_batch_size=4)
    return rig.run()


@pytest.mark.parametrize("n", [100, 250])   # under and over four shards
def test_fresh_consolidated_ingest_of_a_small_corpus(runtime, tmp_path, monkeypatch, n):
    rig = consolidating_rig(runtime, tmp_path, monkeypatch, n)
    assert ingest(rig).committed_total == n
    manager = rig.backend.manager
    assert manager.has_valid_consolidated_index()
    for manifest in rig.backend.catalog.list_shards():
        shard = rig.backend.catalog._shard_path(manifest["shard_id"])
        assert (shard / manager.index_filename).is_file()
        assert (shard / rig.backend.journal.filename).is_file()


def test_sample_setting_below_the_training_minimum_is_refused_before_embedding(runtime, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "SHARD_CODEBOOK_SAMPLE_SIZE", 10, raising=False)
    rig = consolidating_rig(runtime, tmp_path, monkeypatch, 100)
    with pytest.raises(RuntimeError, match="at least 78"):
        ingest(rig)
    assert rig.embedder.calls == []


def test_retained_journals_do_not_disturb_recovery(runtime, tmp_path, monkeypatch):
    rig = consolidating_rig(runtime, tmp_path, monkeypatch, 100)
    ingest(rig)
    again = rig.run(backend=rig.new_backend())
    assert again.natural_eof and again.stored == 0
    assert rig.new_backend().journal.list_frames() == []   # retired journals are not replayed


@pytest.mark.parametrize("deletion,automatic", [(False, False), (False, True), (True, False), (True, True)])
def test_automatic_removal_needs_both_settings_and_no_confirmation(runtime, tmp_path, monkeypatch, deletion, automatic):
    monkeypatch.setattr(settings, "SHARD_DELETION_ENABLED", deletion)
    monkeypatch.setattr(settings, "SHARD_AUTO_CLEANUP", automatic)
    monkeypatch.setattr(settings, "SHARD_CLEANUP_CONFIRMATION", False)
    enabled = deletion and automatic
    rig = consolidating_rig(runtime, tmp_path, monkeypatch, 100)
    ingest(rig)
    kept = [(rig.backend.catalog._shard_path(m["shard_id"]) / rig.backend.journal.filename).exists()
            for m in rig.backend.catalog.list_shards()]
    assert kept == [not enabled] * len(kept)
    manager = rig.backend.manager
    shards = [m["shard_id"] for m in rig.backend.catalog.list_shards()]
    assert [manager._stage_path(s).is_file() for s in shards] == kept
    assert all((rig.backend.catalog._shard_path(s) / manager.index_filename).is_file() for s in shards)
