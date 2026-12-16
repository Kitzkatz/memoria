"""Focused regressions for query candidate merging and worker routing."""
from types import ModuleType, SimpleNamespace
from pathlib import Path
import importlib.util
import sys

# MemoryRecord can be imported without the controller when FAISS is absent.
REPO_ROOT = Path(__file__).resolve().parents[1]
if importlib.util.find_spec("faiss") is None:
    memory_package = ModuleType("memory")
    memory_package.__path__ = [str(REPO_ROOT / "memory")]
    sys.modules.setdefault("memory", memory_package)

from memory.models import MemoryRecord
from ranking.models import CandidateRecord
from system._query_handler import (
    _apply_cross_encoder_order,
    _merge_candidate_records,
    _only_registered_workers,
    _set_source_map,
)


def test_candidate_merge_preserves_worker_signals_and_embedding():
    relevance = CandidateRecord(memory=MemoryRecord(id=51, text="shared"), distance=0.0)
    worker = CandidateRecord(
        memory=MemoryRecord(id=51, text="shared"),
        distance=0.2,
        retrieval_score=0.8,
        bm25_score=0.4,
        embedding=[1.0, 0.0],
    )
    worker.diagnostics["source"] = "faiss"
    worker.diagnostics["retrieval_sources"] = ["faiss"]
    merged = _merge_candidate_records([relevance], [worker])
    assert len(merged) == 1
    assert merged[0].retrieval_score == 0.8
    assert merged[0].bm25_score == 0.4
    assert merged[0].embedding == [1.0, 0.0]
    assert "faiss" in merged[0].diagnostics["retrieval_sources"]


def test_source_priority_prevents_bm25_from_overwriting_faiss():
    source_map = {}
    _set_source_map(source_map, 51, "faiss", 0.8)
    _set_source_map(source_map, 51, "bm25", 3.0)
    assert source_map[51][0] == "faiss"
    assert source_map[51][1] == 0.8


def test_unregistered_workers_are_filtered():
    system = SimpleNamespace(scheduler=SimpleNamespace(handlers={"faiss": object(), "bm25": object()}))
    assert _only_registered_workers(system, ["faiss", "fusion", "bm25"]) == ["faiss", "bm25"]


def test_cross_encoder_order_survives_later_sorting():
    candidates = [
        CandidateRecord(memory=MemoryRecord(id=91, text="retriever first"), distance=0.0),
        CandidateRecord(memory=MemoryRecord(id=92, text="cross encoder first"), distance=0.0),
        CandidateRecord(memory=MemoryRecord(id=93, text="not cross encoded"), distance=0.0),
    ]
    candidates[0].final_score = 0.9
    candidates[1].final_score = 0.2
    candidates[1].diagnostics["cross_encoder_score"] = 4.5
    candidates[0].diagnostics["cross_encoder_score"] = 1.2
    candidates[2].final_score = 0.7
    results = _apply_cross_encoder_order(candidates)
    assert [candidate.memory.id for candidate in results] == [92, 91, 93]
    assert results[0].diagnostics["cross_encoder_rank"] == 1
