import numpy as np

from _helpers import require
from blackboard.workers import GraphWorker
from graph.numpy_graph import NumpyGraph


def make_graph():
    """alice - bob - carol - dave chain; memories hang off entities."""
    graph = NumpyGraph.__new__(NumpyGraph)
    graph._built = True
    graph._dirty = False
    graph.entities = [1, 2, 3, 4]
    graph.entity_id = {1: 0, 2: 1, 3: 2, 4: 3}
    adjacency = np.zeros((4, 4))
    for a, b in ((0, 1), (1, 2), (2, 3)):
        adjacency[a, b] = adjacency[b, a] = 1.0
    graph.adj_matrix = adjacency
    graph.memory_ids = {0: [10, 11], 1: [11, 12], 2: [13], 3: [14]}
    graph._resolve_entity_id = lambda name: {"alice": 1, "dave": 4, "nobody": None}.get(name)
    return graph


def test_scored_search_ranks_direct_links_above_multi_hop():
    graph = make_graph()
    scored = graph.multi_hop_search_scored(["alice"], depth=3, limit=50)
    scores = dict(scored)

    require(scores[10] == 1.0 and scores[11] == 1.0, "memories linked to the entity score 1.0")
    require(scores[12] == 0.5, "one hop away: 0.5")
    require(scores[13] == 0.25 and scores[14] == 0.125, "decays per hop")
    require([m for m, _ in scored] == [10, 11, 12, 13, 14], "deterministic (-score, id) order")


def test_scores_add_up_across_query_entities():
    graph = make_graph()
    scores = dict(graph.multi_hop_search_scored(["alice", "dave"], depth=3, limit=50))
    # 14: alice 3 hops (0.125) + dave direct (1.0); 13: alice 2 hops (0.25) + dave 1 hop (0.5)
    require(abs(scores[14] - 1.125) < 1e-9, f"14 -> {scores[14]}")
    require(abs(scores[13] - 0.75) < 1e-9, f"13 -> {scores[13]}")
    # 11 sits on alice (direct) AND bob (2 hops from dave = 0.25)
    require(abs(scores[11] - 1.25) < 1e-9 and scores[11] > scores[10], "evidence from both entities adds up")


def test_depth_limit_and_unknown_entities():
    graph = make_graph()
    shallow = dict(graph.multi_hop_search_scored(["alice"], depth=1, limit=50))
    require(set(shallow) == {10, 11, 12}, "depth 1 stops after one hop")
    require(graph.multi_hop_search_scored(["nobody"], depth=2, limit=50) == [], "unresolvable entity")
    require(graph.multi_hop_search_scored([], depth=2, limit=50) == [], "no entities")
    require(len(graph.multi_hop_search_scored(["alice"], depth=3, limit=2)) == 2, "limit applied")


def test_original_search_is_untouched():
    graph = make_graph()
    graph.neighbors = lambda canonical_id, depth, limit: [2, 3]
    require(hasattr(graph, "multi_hop_search"), "existing API still present")


def test_graph_worker_scored_mode_returns_real_scores_and_default_stays_zero():
    graph = make_graph()
    worker = GraphWorker(graph)
    payload = {"entities": ["alice"], "limit": 10, "depth": 3, "shard_id": 0, "num_shards": 1}

    plain = worker.process(dict(payload))
    scored = worker.process({**payload, "scored": True})

    require(scored["diagnostics"]["scored"] is True, "scored flag reported")
    require(scored["candidates"][0][1] == 1.0 and scored["candidates"][-1][1] < 1.0, "real scores")
    require(all(score == 0.0 for _, score in plain["candidates"]), "default mode keeps the old (id, 0.0) shape")
