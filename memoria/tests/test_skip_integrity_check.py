"""The opt-in switch for loading indexes that predate the integrity metadata."""
import numpy as np
import pytest

pytest.importorskip("faiss")

from cache.config import settings  # noqa: E402
from retrieval.vector_store import VectorStore  # noqa: E402


def _old_index(tmp_path):
    path = tmp_path / "v.index"
    store = VectorStore(dim=8, index_path=str(path), autosave=False)
    store.store_many([1, 2], np.eye(8, dtype=np.float32)[:2])
    assert store.save()
    (tmp_path / "v.index.meta.json").unlink()            # as an older version left it
    return path


def test_off_by_default_and_old_index_is_moved_aside(tmp_path):
    path = _old_index(tmp_path)
    assert settings.SKIP_INDEX_INTEGRITY_CHECK is False
    assert VectorStore(dim=8, index_path=str(path), autosave=False).needs_rebuild
    assert list(tmp_path.glob("v.index.corrupt-*"))


def test_switch_loads_it_in_place_without_stamping_it(tmp_path, monkeypatch):
    path = _old_index(tmp_path)
    monkeypatch.setattr(settings, "SKIP_INDEX_INTEGRITY_CHECK", True)
    with pytest.warns(RuntimeWarning, match="unverified"):
        store = VectorStore(dim=8, index_path=str(path), autosave=False)
    assert store.index.ntotal == 2 and not store.needs_rebuild
    assert store.save()
    assert not (tmp_path / "v.index.meta.json").exists() and not list(tmp_path.glob("*.corrupt-*"))


def test_switch_still_refuses_a_wrong_dimension_and_leaves_the_file(tmp_path, monkeypatch):
    path = _old_index(tmp_path)
    before = path.read_bytes()
    monkeypatch.setattr(settings, "SKIP_INDEX_INTEGRITY_CHECK", True)
    with pytest.warns(RuntimeWarning), pytest.raises(ValueError, match="dimension"):
        VectorStore(dim=16, index_path=str(path), autosave=False)
    assert path.read_bytes() == before and not list(tmp_path.glob("*.corrupt-*"))


def test_rebuild_refuses_to_drop_memories_with_no_cached_vector(tmp_path):
    store = VectorStore(dim=8, index_path=str(tmp_path / "v.index"), autosave=False)
    store.store_many([1, 2], np.eye(8, dtype=np.float32)[:2])

    class DB:
        def fetch_all(self):
            return [{"id": 1}, {"id": 2}]

    class Cache:
        def get(self, key):
            return np.ones(8, np.float32) if key == 1 else None

        def keys(self):
            return [1]

    with pytest.raises(RuntimeError, match="1 of 2 memories"):
        store.rebuild_from_db(DB(), Cache())
    assert store.count() == 2


def test_restore_swaps_and_undo_returns_everything(tmp_path):
    from shared import index_switch

    index = tmp_path / "v.index"
    index.write_text("new")
    (tmp_path / "v.index.meta.json").write_text("new-meta")
    (tmp_path / "v.index.corrupt-100").write_text("older")
    (tmp_path / "v.index.corrupt-200").write_text("old")
    undo = index_switch.restore(index)
    assert index.read_text() == "old" and not (tmp_path / "v.index.meta.json").exists()
    assert (tmp_path / "v.index.corrupt-100").exists()
    undo()
    assert index.read_text() == "new" and (tmp_path / "v.index.meta.json").read_text() == "new-meta"
    assert (tmp_path / "v.index.corrupt-200").read_text() == "old"
