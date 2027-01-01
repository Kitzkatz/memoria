"""Consolidation must never remove shard data. Real FAISS, disposable tmp_path corpora."""
import hashlib
import json

import numpy as np
import pytest

faiss = pytest.importorskip("faiss")

from cache.config import settings
from retrieval.dataset_shards.catalog import DatasetShardCatalog
from retrieval.dataset_shards.index_manager import DatasetShardIndexManager
from retrieval.vector_store import VectorStore

DIM, ROWS, SHARDS = 16, 200, 4


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def small_faiss(monkeypatch):
    for name, value in {"FAISS_NLIST": 4, "FAISS_M": 4, "FAISS_NBITS": 4, "FAISS_NPROBE": 4,
                        "DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB": 0}.items():
        monkeypatch.setattr(settings, name, value)


@pytest.fixture(scope="module")
def training():
    # The full-corpus codebook check requires a sample of at least 1,000,000.
    return np.random.default_rng(1).random((1_000_000, DIM), dtype=np.float32)


def add_shard(manager, seed):
    """One sealed, retired Flat shard with global IDs."""
    catalog = manager.catalog
    sid = catalog.allocate_shard()["shard_id"]
    start = seed * ROWS
    ids = np.arange(start, start + ROWS, dtype=np.int64)
    index = faiss.IndexIDMap2(faiss.IndexFlatL2(DIM))
    index.add_with_ids(np.random.default_rng(seed).random((ROWS, DIM), dtype=np.float32), ids)
    path = catalog._shard_path(sid) / manager.index_filename
    VectorStore(dim=DIM, index_path=str(path), autosave=False)._write_index_metadata(str(path))
    faiss.write_index(index, str(path))
    catalog.update_shard(sid, record_count=ROWS, status="sealed")
    (path.parent / "retired.json").write_text(json.dumps({
        "record_count": ROWS, "ids_sha256": manager._id_digest(ids), "index_sha256": sha(path),
    }))
    return sid


@pytest.fixture
def corpus(tmp_path, training):
    catalog = DatasetShardCatalog(root=tmp_path, dataset_id="disposable", shard_size=ROWS)
    manager = DatasetShardIndexManager(catalog, dim=DIM)
    sids = [add_shard(manager, n) for n in range(SHARDS)]
    manager.prepare_shared_codebook(memory_reserve_mib=0, training_vectors=training,
                                    training_scope="all_test")
    return manager, sids


def flats(manager, sids):
    return [manager.catalog._shard_path(s) / manager.index_filename for s in sids]


def build(manager):
    return manager.build_consolidated_index(memory_reserve_mib=0)


def test_publication_keeps_sources_and_stages(corpus):
    manager, sids = corpus
    before = [sha(p) for p in flats(manager, sids)]
    build(manager)
    build(manager)  # re-run takes the "already published" path
    assert [sha(p) for p in flats(manager, sids)] == before
    assert all(manager._stage_path(s).is_file() for s in sids)


def test_shard_scoped_search_works_after_staging(corpus):
    manager, sids = corpus
    _, ids = manager.search(np.zeros(DIM, dtype=np.float32), k=3, shard_ids=sids[:1])
    assert len(np.asarray(ids).reshape(-1)) == 3


def test_interrupted_merge_loses_nothing_and_resumes(corpus, monkeypatch):
    manager, sids = corpus
    real = faiss.write_index

    def crash(index, path):
        if path.endswith("vectors.faiss.tmp"):
            raise KeyboardInterrupt
        real(index, path)

    monkeypatch.setattr(faiss, "write_index", crash)
    with pytest.raises(KeyboardInterrupt):
        build(manager)
    assert all(p.is_file() for p in flats(manager, sids))
    monkeypatch.setattr(faiss, "write_index", real)
    assert build(manager)["count"] == ROWS * SHARDS


def make_legacy(manager, sids, keep_stages):
    """Recreate what earlier releases left behind: sources already removed."""
    for sid, path in zip(sids, flats(manager, sids)):
        path.unlink(missing_ok=True)
        if not keep_stages:
            manager._stage_path(sid).unlink(missing_ok=True)
            manager._stage_meta_path(sid).unlink(missing_ok=True)


def test_legacy_published_dataset_still_verifies(corpus):
    manager, sids = corpus
    marker = build(manager)
    make_legacy(manager, sids, keep_stages=False)
    for sid in sids:
        item = marker["shards"][sid]
        assert manager.is_shard_consolidated(sid, item["count"], item["ids_sha256"])
    assert build(manager)["count"] == ROWS * SHARDS


def test_failed_rebuild_leaves_published_index_in_place(corpus):
    manager, sids = corpus
    build(manager)
    make_legacy(manager, sids, keep_stages=False)
    add_shard(manager, SHARDS)  # new data forces a rebuild that cannot succeed
    root = manager._consolidation_root()
    names = ("published.json", "vectors.faiss", "vectors.ivfdata")
    before = {n: sha(root / n) for n in names}
    with pytest.raises(RuntimeError):
        build(manager)
    assert {n: sha(root / n) for n in names} == before


def test_codebook_change_preserves_only_copy_of_stage(corpus, training, monkeypatch):
    manager, sids = corpus
    for sid in sids:
        manager.stage_retired_shard(sid, memory_reserve_mib=0)
    make_legacy(manager, sids, keep_stages=True)
    original = sha(manager._stage_path(sids[0]))
    monkeypatch.setattr(settings, "FAISS_NPROBE", 2)
    manager.prepare_shared_codebook(memory_reserve_mib=0, training_vectors=training[::-1],
                                    training_scope="all_test")
    copies = manager._stage_path(sids[0]).parent.glob(f"{sids[0]}*")
    assert original in {sha(p) for p in copies}


@pytest.mark.parametrize("damage", ["truncated", "missing"])
def test_a_damaged_stage_is_rebuilt_from_its_source(corpus, damage):
    manager, sids = corpus
    for sid in sids:
        manager.stage_retired_shard(sid, memory_reserve_mib=0)
    stage = manager._stage_path(sids[0])
    if damage == "truncated":
        stage.write_bytes(stage.read_bytes()[: stage.stat().st_size // 2])
    else:
        stage.unlink()
    assert build(manager)["count"] == ROWS * SHARDS


def test_a_damaged_stage_without_a_source_still_stops(corpus):
    manager, sids = corpus
    for sid in sids:
        manager.stage_retired_shard(sid, memory_reserve_mib=0)
    make_legacy(manager, sids, keep_stages=True)
    stage = manager._stage_path(sids[0])
    damaged = stage.read_bytes()[: stage.stat().st_size // 2]
    stage.write_bytes(damaged)
    with pytest.raises(RuntimeError):
        build(manager)
    assert stage.read_bytes() == damaged


def test_a_merged_index_holding_the_wrong_ids_is_not_published(corpus, monkeypatch):
    manager, sids = corpus
    real = type(manager)._ivf_ids

    def wrong_after_merge(index):
        ids = real(index)
        return ids + 1 if len(ids) > ROWS else ids

    monkeypatch.setattr(manager, "_ivf_ids", wrong_after_merge)
    before = [sha(p) for p in flats(manager, sids)]
    with pytest.raises(RuntimeError, match="ID validation"):
        build(manager)
    assert not (manager._consolidation_root() / "published.json").exists()
    assert [sha(p) for p in flats(manager, sids)] == before
