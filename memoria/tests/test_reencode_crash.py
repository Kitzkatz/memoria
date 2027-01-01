"""A crash while re-encoding the only remaining copy of a shard must not strand it."""
import json
from pathlib import Path

import pytest

pytest.importorskip("faiss")

from test_shard_consolidate_ingest import consolidating_rig, ingest, runtime  # noqa: E402,F401

N = 100


class _Crash(BaseException):
    pass


def _replace_codebook(manager, monkeypatch):
    """Publish a differently trained shared codebook, as a codebook upgrade would."""
    import faiss
    import numpy as np

    path = str(manager._consolidation_root() / "shared_template.faiss")
    dim = manager.dim
    fresh = faiss.IndexIVFPQ(faiss.IndexFlatL2(dim), dim, 2, 2, 4)
    fresh.train(np.random.default_rng(7).standard_normal((400, dim)).astype(np.float32) * 3)
    faiss.write_index(fresh, path)
    monkeypatch.setattr(type(manager), "_load_or_train_template", lambda self, *a, **k: faiss.read_index(path))


@pytest.mark.parametrize("crash_after", ["stage replaced", "before the swap", "nothing"])
def test_interrupted_reencode_finishes_on_the_next_run(runtime, tmp_path, monkeypatch, crash_after):
    rig = consolidating_rig(runtime, tmp_path, monkeypatch, N)
    ingest(rig)
    manager = rig.new_backend().manager
    root = manager._consolidation_root()
    for name in ("vectors.faiss", "vectors.json"):
        (root / name).unlink(missing_ok=True)
    shard = manager.catalog.list_shards()[0]["shard_id"]
    assert manager.stage_retired_shard(shard, memory_reserve_mib=0)["staged"]

    stage, meta = manager._stage_path(shard), manager._stage_meta_path(shard)
    old = json.loads(meta.read_text(encoding="utf-8"))
    _replace_codebook(manager, monkeypatch)              # forces a re-encode that changes the bytes
    Path(manager._index_path(shard)).unlink()            # the stage is now the only copy

    if crash_after == "stage replaced":
        import os
        real_replace = os.replace

        def die_after_swap(source, target):
            real_replace(source, target)
            if Path(target) == stage:
                raise _Crash()

        monkeypatch.setattr(os, "replace", die_after_swap)
        with pytest.raises(_Crash):
            manager.stage_retired_shard(shard, memory_reserve_mib=0)
        monkeypatch.setattr(os, "replace", real_replace)

    if crash_after == "before the swap":
        import os
        real_replace = os.replace

        def die_before_swap(source, target):
            if Path(target) == stage:
                raise _Crash()
            return real_replace(source, target)

        monkeypatch.setattr(os, "replace", die_before_swap)
        with pytest.raises(_Crash):
            manager.stage_retired_shard(shard, memory_reserve_mib=0)
        monkeypatch.setattr(os, "replace", real_replace)

    for _ in range(2):                                    # recovers, and stays recovered
        result = rig.new_backend().manager.stage_retired_shard(shard, memory_reserve_mib=0)
        assert result["staged"] and result["count"] == old["count"]
    recorded = json.loads(meta.read_text(encoding="utf-8"))
    assert recorded["stage_sha256"] == manager._sha256(stage)
    assert recorded["template_sha256"] != old["template_sha256"]
    assert not list(meta.parent.glob("*.pending"))
