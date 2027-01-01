from types import SimpleNamespace

from _helpers import require
from system._source_diagnostics import (
    annotate_candidates,
    attribute_hit,
    build_source_diagnostics,
    candidate_ids,
    collect_source_timings,
    track_source_ranks,
)


def candidate(mem_id):
    return SimpleNamespace(memory=SimpleNamespace(id=mem_id), diagnostics={})


def test_candidate_ids_accepts_tuples_and_bare_ids():
    require(candidate_ids([(5, 0.1), 7, [9, 1.0], ("x", 1), None]) == [5, 7, 9], "mixed shapes")
    require(candidate_ids([]) == [] and candidate_ids(None) == [], "empty")


def test_track_source_ranks_keeps_best_rank_across_shards():
    ranks = {}
    track_source_ranks(ranks, "faiss", [(10, 0.0), (11, 0.1)])
    track_source_ranks(ranks, "faiss", [(11, 0.0), (12, 0.1)])  # shard 2: 11 is rank 1 here
    require(ranks["faiss"] == {10: 1, 11: 1, 12: 2}, ranks)


def test_attribute_hit_names_the_retriever_with_the_best_rank():
    rank_maps = {"faiss": {1: 4}, "bm25": {1: 2}, "temporal": {1: 9}, "phrase": {2: 1}}
    top = attribute_hit(1, rank_maps, {})
    require(top["primary_source"] == "bm25", "best (lowest) rank places the hit")
    require(top["placed_by"] == ["bm25", "faiss", "temporal"], "ordered by rank")
    require(top["ranks"] == {"bm25": 2, "faiss": 4, "temporal": 9}, "ranks")
    require(abs(sum(top["shares"].values()) - 1.0) < 1e-3, "shares normalise")
    require(top["shares"]["bm25"] > top["shares"]["faiss"] > top["shares"]["temporal"], "closer rank = bigger share")


def test_attribute_hit_ties_break_in_fixed_source_order():
    top = attribute_hit(1, {"bm25": {1: 1}, "faiss": {1: 1}}, {})
    require(top["primary_source"] == "faiss", "ties go faiss > bm25 > graph > ...")


def test_attribute_hit_reads_the_fusers_internal_ranks():
    worker_diag = {"fusion": {"source_scores": {"42": {"faiss_rank": 3, "bm25_rank": 1}}}}
    top = attribute_hit(42, {"fusion": {42: 1}}, worker_diag)
    require(top["primary_source"] == "bm25", "with only a fuser submitted, the real retriever is still named")
    require(set(top["placed_by"]) == {"bm25", "faiss"}, "the fuser itself is not a retriever")

    hydra = {"hydra": {"source_scores": {"7": {"faiss_rank": 2, "bm25_rank": None, "graph_rank": 1}}}}
    require(attribute_hit(7, {}, hydra)["primary_source"] == "graph", "hydra's graph rank counts")


def test_attribute_hit_with_no_evidence():
    top = attribute_hit(5, {}, {})
    require(top["primary_source"] is None and top["placed_by"] == [] and top["shares"] == {}, "empty attribution")


class Scheduler:
    def __init__(self, stats):
        self.stats = stats

    def get_task_stats(self, task_id):
        return self.stats.get(task_id)


def test_collect_source_timings_aggregates_shards():
    scheduler = Scheduler({
        "a": {"execution_ms": 4.0, "queue_ms": 1.0, "total_ms": 5.5},
        "b": {"execution_ms": 6.0, "queue_ms": 3.0, "total_ms": 9.0, "error": "boom"},
        "c": {"execution_ms": 2.0, "queue_ms": 0.0, "total_ms": 2.0},
    })
    out = collect_source_timings(scheduler, {"a": "faiss", "b": "faiss", "c": "bm25", "gone": "graph"})
    require(out["faiss"] == {"tasks": 2, "execution_ms": 10.0, "queue_ms": 3.0, "wall_ms": 9.0, "failed": 1}, out["faiss"])
    require(out["bm25"]["tasks"] == 1 and "graph" not in out, "unknown tasks are skipped")
    require(collect_source_timings(object(), {"a": "x"}) == {}, "scheduler without stats is harmless")


def test_build_source_diagnostics_end_to_end():
    results = [candidate(1), candidate(2), candidate(3)]
    rank_maps = {"faiss": {1: 1, 2: 2}, "bm25": {2: 1}, "fusion": {1: 1, 2: 2, 3: 3}}
    worker_diag = {
        "fusion": {"source_timings_ms": {"faiss": 3.0, "bm25": 5.0}},
        "hydra": {"graph_active": True, "graph_reason": "min-max", "weights": {"dense": .5},
                  "source_counts": {"dense": 2}, "contribution_share_top_n": {"dense": 1.0},
                  "second_pass": {"applied": True, "pool": 3, "dropped": 0, "moved": 1, "alpha": .3,
                                  "features": {"1": {}}}},
    }
    diag = build_source_diagnostics(
        rank_maps=rank_maps,
        timings={"fusion": {"tasks": 1, "execution_ms": 9.0, "queue_ms": 0.0, "wall_ms": 9.0, "failed": 0}},
        results=results, worker_diagnostics=worker_diag, top_k=3, fuser_used="fusion",
    )

    require(diag["top_hit"]["memory_id"] == 1 and diag["top_hit"]["primary_source"] == "faiss", "top hit attributed")
    require(diag["top_hit"]["fused_by"] == "fusion", "fuser recorded")
    require(diag["top_k_hits"]["faiss"] == 2 and diag["top_k_hits"]["bm25"] == 1, diag["top_k_hits"])
    require(diag["candidates_per_source"]["faiss"] == 2, "candidate counts")
    require(diag["sub_timings_ms"]["fusion"] == {"faiss": 3.0, "bm25": 5.0}, "fusion's internal per-source timings")
    require("features" not in diag["hydra"]["second_pass"], "per-candidate features are not copied into every query log")
    require(diag["timings_ms"]["fusion"]["wall_ms"] == 9.0, "scheduler timings passed through")


def test_build_source_diagnostics_with_no_results():
    diag = build_source_diagnostics(rank_maps={}, timings={}, results=[], worker_diagnostics={})
    require("top_hit" not in diag and diag["candidates_per_source"] == {}, "nothing to attribute")


def test_annotate_candidates_sets_per_candidate_sources():
    results = [candidate(1), candidate(2), candidate(3)]
    annotate_candidates(results, {"bm25": {1: 1, 3: 2}, "faiss": {1: 5}}, {}, top_k=2)
    require(results[0].diagnostics["source_ranks"] == {"faiss": 5, "bm25": 1}, results[0].diagnostics)
    require(results[0].diagnostics["placed_by"] == ["bm25", "faiss"], "ordered by rank")
    require("source_ranks" not in results[2].diagnostics, "only the top-K are annotated")
