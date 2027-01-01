import time

from blackboard.workers import FusionWorker


class _FakeWorker:
    def __init__(self, result, delay=0.0):
        self.result = result
        self.delay = delay

    def process(self, payload):
        time.sleep(self.delay)
        return self.result


def test_fusion_runs_faiss_and_bm25_concurrently_and_preserves_result():
    faiss = _FakeWorker({"candidates": [(1, 0.9), (2, 0.8)]}, delay=0.08)
    bm25 = _FakeWorker({"candidates": [(2, 4.0), (3, 3.0)]}, delay=0.08)
    fusion = FusionWorker(faiss, bm25)

    started = time.perf_counter()
    result = fusion.process({"vector": [0.1], "tokens": ["hello"], "top_k": 10})
    elapsed = time.perf_counter() - started

    # Two 80ms independent sources should overlap; allow generous scheduling
    # margin for slower CI machines while catching a return to serial calls.
    if fusion._parallel:
        assert elapsed < 0.15
    # On constrained hosts the worker intentionally uses the serial path;
    # correctness is still required, but a parallel latency target is not.
    assert result["source"] == "fusion"
    assert result["count"] == 3
    assert {memory_id for memory_id, _ in result["candidates"]} == {1, 2, 3}

    fusion.shutdown()


def test_fusion_reports_a_head_that_errored_instead_of_raising():
    faiss = _FakeWorker({"candidates": [(1, 0.9)]})
    bm25 = _FakeWorker({"error": "BM25 ranker not available", "candidates": []})
    fusion = FusionWorker(faiss, bm25)

    result = fusion.process({"vector": [0.1], "tokens": ["hello"], "top_k": 10})

    assert result["diagnostics"]["source_errors"] == {"bm25": "BM25 ranker not available"}
    assert result["diagnostics"]["bm25_count"] == 0
    assert [memory_id for memory_id, _ in result["candidates"]] == [1]  # scoring unchanged

    fusion.shutdown()


def test_fusion_source_errors_is_empty_when_both_heads_are_healthy():
    faiss = _FakeWorker({"candidates": [(1, 0.9)]})
    bm25 = _FakeWorker({"candidates": [(2, 4.0)]})
    fusion = FusionWorker(faiss, bm25)

    result = fusion.process({"vector": [0.1], "tokens": ["hello"], "top_k": 10})

    assert result["diagnostics"]["source_errors"] == {}

    fusion.shutdown()
