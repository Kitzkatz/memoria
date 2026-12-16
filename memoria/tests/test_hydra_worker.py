from types import SimpleNamespace

from _helpers import override, require
from blackboard.hydra import HydraFusionWorker, SecondPassWorker


class StubWorker:
    """Returns a fixed candidate list; records payloads."""

    def __init__(self, candidates=None, error=None, source="stub"):
        self.candidates = candidates or []
        self.error = error
        self.source = source
        self.payloads = []

    def process(self, payload):
        self.payloads.append(payload)
        if self.error:
            raise self.error
        return {"source": self.source, "candidates": list(self.candidates), "count": len(self.candidates)}


class StubDB:
    def __init__(self, rows):
        self.rows = rows
        self.calls = 0

    def fetch_many(self, ids):
        self.calls += 1
        return {i: self.rows[i] for i in ids if i in self.rows}


WEIGHTS = dict(HYDRA_DENSE_WEIGHT=0.5, HYDRA_SPARSE_WEIGHT=0.5, HYDRA_GRAPH_WEIGHT=0.25,
               HYDRA_SOURCE_LIMIT_FACTOR=2, HYDRA_SECOND_PASS_ENABLED=False, HYDRA_DIAGNOSTIC_TOP_N=10)

PAYLOAD = {"vector": [0.0], "tokens": ["a"], "top_k": 10, "entities": ["x"], "depth": 2}


def run(faiss, bm25, graph=None, second=None, payload=None, **cfg):
    with override(**{**WEIGHTS, **cfg}):
        worker = HydraFusionWorker(faiss, bm25, graph, second)
        return worker.process(payload or PAYLOAD)


def scores(result):
    return dict(result["candidates"])


# ------------------------------------------------------------ zero scoring

def test_dense_and_sparse_are_zero_scored_not_min_maxed():
    # dense distances 0 and 3 -> sims 1.0 and 0.25 ; bm25 raw 10 and 5
    faiss = StubWorker([(1, 0.0), (2, 3.0)])
    bm25 = StubWorker([(2, 10.0), (3, 5.0)])
    result = run(faiss, bm25)
    s = scores(result)

    # id1: dense only -> 0.5 * (1.0/1.0)
    require(abs(s[1] - 0.5) < 1e-9, f"id1 {s[1]}")
    # id2: dense 0.25/1.0 * .5 + sparse 10/10 * .5
    require(abs(s[2] - (0.5 * 0.25 + 0.5 * 1.0)) < 1e-9, f"id2 {s[2]}")
    # id3: sparse only -> 0.5 * 5/10 ; absent dense = 0 (not penalised, not stretched)
    require(abs(s[3] - 0.25) < 1e-9, f"id3 {s[3]}")
    # the weakest dense hit is NOT stretched to zero (that is what min-max would do)
    require(s[2] > s[3], "a candidate seen by both sources outranks a sparse-only one here")
    require([c[0] for c in result["candidates"]] == [2, 1, 3], "ranked by fused score")


def test_absent_source_scores_zero_and_union_of_candidates_is_returned():
    result = run(StubWorker([(1, 0.0)]), StubWorker([(9, 4.0)]))
    require(set(scores(result)) == {1, 9}, "early fusion keeps the union of the heads")
    require(result["source"] == "hydra", "result is labelled hydra")


def test_weights_are_applied_and_configurable():
    faiss, bm25 = StubWorker([(1, 0.0)]), StubWorker([(1, 8.0)])
    base = scores(run(faiss, bm25))[1]
    heavy = scores(run(faiss, bm25, HYDRA_DENSE_WEIGHT=2.0, HYDRA_SPARSE_WEIGHT=0.0))[1]
    require(abs(base - 1.0) < 1e-9, "0.5 + 0.5 with both maxed")
    require(abs(heavy - 2.0) < 1e-9, "dense weight 2.0, sparse off")


# ------------------------------------------------------------------ graph

def test_graph_contributes_via_min_max_when_it_has_spread():
    faiss = StubWorker([(1, 0.0), (2, 0.0)])
    bm25 = StubWorker([(1, 4.0), (2, 4.0)])
    graph = StubWorker([(1, 3.0), (2, 1.0), (3, 2.0)])
    result = run(faiss, bm25, graph)
    s = scores(result)
    d = result["diagnostics"]

    require(d["graph_active"] is True and d["graph_reason"] == "min-max", "graph is active")
    # min-max: id1 -> 1.0, id3 -> 0.5, id2 -> 0.0
    require(abs(s[1] - (1.0 + 0.25 * 1.0)) < 1e-9, f"id1 {s[1]}")
    require(abs(s[2] - 1.0) < 1e-9, "the lowest graph score contributes exactly 0")
    require(abs(s[3] - 0.25 * 0.5) < 1e-9, "graph-only candidate enters with its graph part")
    require(graph.payloads[0]["scored"] is True, "hydra asks the graph for real scores")
    require(d["contribution_share_top_n"]["graph"] > 0, "graph shows up in the contribution share")


def test_graph_without_spread_is_ignored_without_distorting_dense_and_sparse():
    faiss, bm25 = StubWorker([(1, 0.0), (2, 1.0)]), StubWorker([(1, 4.0)])
    without = run(faiss, bm25)
    for graph_scores, reason in (
        ([(1, 5.0), (2, 5.0)], "no spread"),
        ([(1, 5.0)], "single graph candidate"),
        ([], "no graph scores"),
    ):
        with_graph = run(faiss, bm25, StubWorker(graph_scores))
        require(with_graph["diagnostics"]["graph_active"] is False, f"inactive for {graph_scores}")
        require(reason in with_graph["diagnostics"]["graph_reason"], with_graph["diagnostics"]["graph_reason"])
        require(scores(with_graph) == scores(without), "dense + sparse scores must be identical")


def test_graph_not_called_without_entities_and_failure_is_tolerated():
    graph = StubWorker([(1, 1.0), (2, 0.5)])
    run(StubWorker([(1, 0.0)]), StubWorker([(1, 1.0)]), graph, payload={**PAYLOAD, "entities": []})
    require(graph.payloads == [], "no entities -> graph never runs")

    broken = StubWorker(error=RuntimeError("graph down"))
    result = run(StubWorker([(1, 0.0)]), StubWorker([(1, 1.0)]), broken)
    require(result["count"] == 1, "retrieval survives a graph failure")
    require("graph" in result["diagnostics"]["source_errors"], "the failure is reported")


def test_dense_or_sparse_failure_propagates_like_the_rrf_fusion_worker():
    for faiss, bm25 in (
        (StubWorker(error=RuntimeError("faiss")), StubWorker([(1, 1.0)])),
        (StubWorker([(1, 0.0)]), StubWorker(error=RuntimeError("bm25"))),
    ):
        try:
            run(faiss, bm25)
        except RuntimeError:
            continue
        raise AssertionError("a dense/sparse failure must not be swallowed")


def test_sparse_head_is_skipped_without_query_tokens_or_bm25():
    bm25 = StubWorker([(1, 1.0)])
    result = run(StubWorker([(1, 0.0)]), bm25, payload={**PAYLOAD, "tokens": []})
    require(bm25.payloads == [] and result["count"] == 1, "no tokens -> no BM25 call")
    result = run(StubWorker([(1, 0.0)]), None)
    require(result["count"] == 1, "bm25 worker is optional")


def test_top_k_and_shard_payloads_are_respected():
    faiss, bm25 = StubWorker([(i, float(i)) for i in range(1, 30)]), StubWorker([])
    result = run(faiss, bm25, payload={**PAYLOAD, "top_k": 5, "shard_id": 1, "num_shards": 3})
    require(result["count"] == 5, "top_k applied")
    require(faiss.payloads[0]["top_k"] == 10 and faiss.payloads[0]["shard_id"] == 1, "heads over-fetch and are sharded")
    require(run(faiss, bm25, payload={**PAYLOAD, "top_k": 0})["candidates"] == [], "top_k 0")


# ------------------------------------------------------------ diagnostics

def test_per_source_timings_ranks_and_contributions_are_reported():
    faiss, bm25 = StubWorker([(1, 0.0), (2, 1.0)]), StubWorker([(2, 9.0), (1, 2.0)])
    d = run(faiss, bm25)["diagnostics"]

    for key in ("faiss", "bm25", "fuse", "second_pass", "total"):
        require(key in d["source_timings_ms"], f"timing for {key}")
    require(d["source_counts"] == {"dense": 2, "sparse": 2, "graph": 0}, "head sizes")
    require(d["overlap_dense_sparse"] == 2, "overlap")
    shares = d["contribution_share_top_n"]
    require(abs(sum(shares.values()) - 1.0) < 1e-3, f"shares sum to 1: {shares}")
    entry = d["source_scores"]["1"]
    require(entry["faiss_rank"] == 1 and entry["bm25_rank"] == 2, "per-source ranks power top-hit attribution")


# -------------------------------------------------------------- second pass

ROWS = {
    1: {"tokens": ["alpha"] + ["filler"] * 30},                  # long, weak overlap
    2: {"tokens": ["alpha", "beta", "gamma"]},                   # short, full overlap
    3: {"tokens": ["unrelated", "words"]},
    4: {"tokens": ["alpha", "beta"]},
}
QUERY = ["alpha", "beta", "gamma"]


def test_second_pass_promotes_turns_that_cover_the_query():
    sp = SecondPassWorker(StubDB(ROWS))
    ranked, info = sp.rerank([(1, 1.0), (4, 0.9), (2, 0.8), (3, 0.1)], QUERY, alpha=0.6, min_keep=10)
    order = [i for i, _ in ranked]
    require(order[0] == 2, f"full-coverage short turn should win, got {order}")
    require(order.index(1) > order.index(4), "bloated one-term turn drops below the tighter two-term turn")
    require(info["applied"] and info["moved"] > 0, "reported as applied with movement")
    require(set(order) == {1, 2, 3, 4}, "nothing is dropped by default (min_coverage 0)")
    # tail scores never exceed pool scores -> monotone
    scores_only = [s for _, s in ranked]
    require(scores_only == sorted(scores_only, reverse=True), "scores are non-increasing in rank order")


def test_second_pass_filter_drops_weak_tail_but_protects_min_keep():
    sp = SecondPassWorker(StubDB(ROWS))
    ranked, info = sp.rerank([(3, 1.0), (1, 0.9), (4, 0.8), (2, 0.7)], QUERY, alpha=0.5, min_keep=1, min_coverage=0.5)
    ids = [i for i, _ in ranked]
    require(3 in ids, "the first-pass #1 is protected even with zero coverage")
    require(1 not in ids, "weak-coverage candidate outside min_keep is dropped")
    require(info["dropped"] == 1, "drop count reported")

    ranked, _ = sp.rerank([(3, 1.0), (1, 0.9)], QUERY, alpha=0.5, min_keep=10, min_coverage=0.9)
    require(len(ranked) == 2, "min_keep covers everything -> nothing dropped")


def test_second_pass_is_a_no_op_without_evidence_or_alpha():
    sp = SecondPassWorker(StubDB(ROWS))
    original = [(1, 1.0), (2, 0.5)]
    require(sp.rerank(original, [], alpha=0.5)[0] == original, "no query tokens")
    require(sp.rerank(original, QUERY, alpha=0.0)[0] == original, "alpha 0")
    require(sp.rerank([], QUERY)[0] == [], "no candidates")


def test_second_pass_survives_database_errors():
    class Broken:
        def fetch_many(self, ids):
            raise RuntimeError("db gone")
    ranked, info = SecondPassWorker(Broken()).rerank([(1, 1.0), (2, 0.5)], QUERY, alpha=0.5)
    require(ranked == [(1, 1.0), (2, 0.5)] and "db gone" in info["error"], "order untouched, error reported")


def test_second_pass_tail_stays_below_pool_and_keeps_order():
    sp = SecondPassWorker(StubDB(ROWS))
    ranked, _ = sp.rerank([(1, 1.0), (2, 0.9), (3, 0.8), (4, 0.7)], QUERY, alpha=0.5, pool_size=2, min_keep=2)
    ids = [i for i, _ in ranked]
    require(ids[2:] == [3, 4], "tail keeps first-pass order")
    require(ranked[1][1] >= ranked[2][1], "tail never outscores the pool")


def test_second_pass_standalone_process_and_top_k():
    sp = SecondPassWorker(StubDB(ROWS))
    with override(SECOND_PASS_ALPHA=0.5, SECOND_PASS_POOL=50, SECOND_PASS_MIN_KEEP=10,
                  SECOND_PASS_MIN_COVERAGE=0.0, HYDRA_DIAGNOSTIC_TOP_N=10):
        out = sp.process({"candidates": [(1, 1.0), (2, 0.9), (4, 0.8)], "tokens": QUERY, "top_k": 2})
    require(out["source"] == "second_pass" and out["count"] == 2, "scheduler-shaped result, top_k applied")
    require("elapsed_ms" in out["diagnostics"], "timing reported")


def test_hydra_runs_second_pass_inside_when_enabled():
    db = StubDB(ROWS)
    faiss = StubWorker([(1, 0.0), (4, 0.1), (2, 0.2), (3, 5.0)])
    bm25 = StubWorker([(1, 3.0), (4, 2.0), (2, 1.0)])
    sp = SecondPassWorker(db)

    off = run(faiss, bm25, None, sp, payload={**PAYLOAD, "tokens": QUERY, "entities": []})
    on = run(faiss, bm25, None, sp, payload={**PAYLOAD, "tokens": QUERY, "entities": []},
             HYDRA_SECOND_PASS_ENABLED=True, SECOND_PASS_ALPHA=0.6, SECOND_PASS_POOL=50,
             SECOND_PASS_MIN_KEEP=10, SECOND_PASS_MIN_COVERAGE=0.0)

    require(db.calls == 1, "second pass fetched once, and only when enabled")
    require(off["diagnostics"]["second_pass"] == {"applied": False}, "off by switch")
    require(on["diagnostics"]["second_pass"]["applied"] is True, "on")
    require([i for i, _ in on["candidates"]][0] == 2, "pass two lifted the full-coverage turn to the top")
    require([i for i, _ in off["candidates"]][0] == 1, "without it, first-pass order stands")
