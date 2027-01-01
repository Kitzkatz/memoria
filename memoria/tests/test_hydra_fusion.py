"""Hydra score fusion: the extracted pure function must equal the shipped inline logic; new modes must be well-behaved."""
import random

import pytest

from blackboard import hydra as H


def legacy_fuse(dense_in, sparse_in, graph_in, w_dense, w_sparse, w_graph):
    """The pre-refactor inline arithmetic of HydraFusionWorker.process(), copied verbatim as an oracle."""
    dense, dense_distance, dense_rank = {}, {}, {}
    for mid, dist in dense_in:
        if mid is not None and mid not in dense:
            dense_distance[mid] = float(dist)
            dense[mid] = 1.0 / (1.0 + float(dist))
            dense_rank[mid] = len(dense_rank) + 1
    sparse, sparse_rank = {}, {}
    for mid, score in sparse_in:
        if mid is not None and mid not in sparse:
            sparse[mid] = max(0.0, float(score))
            sparse_rank[mid] = len(sparse_rank) + 1
    graph_raw, graph_rank = {}, {}
    for item in graph_in:
        mid = item[0]
        if mid is not None and mid not in graph_raw:
            graph_raw[mid] = float(item[1])
            graph_rank[mid] = len(graph_rank) + 1
    dense_max = max(dense.values(), default=0.0)
    sparse_max = max(sparse.values(), default=0.0)
    graph_active, graph_reason, graph_norm = False, "no graph scores", {}
    if len(graph_raw) >= 2:
        g_min, g_max = min(graph_raw.values()), max(graph_raw.values())
        if g_max > g_min:
            graph_active, graph_reason = True, "min-max"
            span = g_max - g_min
            graph_norm = {mid: (v - g_min) / span for mid, v in graph_raw.items()}
        else:
            graph_reason = "no spread (all graph scores equal)"
    elif len(graph_raw) == 1:
        graph_reason = "single graph candidate"
    components, fused = {}, {}
    for mid in set(dense) | set(sparse) | set(graph_raw):
        d = dense[mid] / dense_max if dense_max > 0 and mid in dense else 0.0
        s = sparse[mid] / sparse_max if sparse_max > 0 and mid in sparse else 0.0
        g = graph_norm.get(mid, 0.0) if graph_active else 0.0
        c_d, c_s, c_g = w_dense * d, w_sparse * s, w_graph * g
        components[mid] = (c_d, c_s, c_g)
        fused[mid] = c_d + c_s + c_g
    ranked = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
    return {"fused": fused, "components": components, "ranked": ranked, "graph_active": graph_active,
            "graph_reason": graph_reason, "dense_rank": dense_rank, "sparse_rank": sparse_rank, "graph_rank": graph_rank}


def random_inputs(rng):
    ids = list(range(1, rng.choice([1, 2, 5, 20, 60]) + 1))

    def head(kind):
        n = rng.randint(0, len(ids))
        chosen = rng.sample(ids, n)
        if rng.random() < 0.15 and chosen:
            chosen = chosen + [rng.choice(chosen)]                     # duplicate id in a head
        if kind == "dense":
            vals = sorted(rng.uniform(0.2, 1.9) for _ in chosen)       # squared-L2 distance, best first
        elif kind == "sparse":
            vals = sorted((rng.uniform(-1.0, 12.0) if rng.random() < 0.1 else rng.uniform(0.0, 12.0) for _ in chosen), reverse=True)
        else:
            base = rng.choice([None, 1.0, 3.0])
            vals = sorted((base if base is not None and rng.random() < 0.8 else rng.uniform(0.0, 5.0) for _ in chosen), reverse=True)
        return list(zip(chosen, vals))
    return head("dense"), head("sparse"), head("graph")


@pytest.mark.parametrize("weights", [(0.5, 0.5, 0.25), (1.0, 0.0, 0.0), (0.0, 1.0, 1.0), (0.3, 0.9, 0.1)])
def test_extracted_function_equals_the_shipped_inline_logic(weights):
    rng = random.Random(7)
    for _ in range(1500):
        dense, sparse, graph = random_inputs(rng)
        got = H.fuse_heads(dense, sparse, graph, *weights)
        want = legacy_fuse(dense, sparse, graph, *weights)
        for key in ("fused", "components", "ranked", "graph_active", "graph_reason", "dense_rank", "sparse_rank", "graph_rank"):
            assert got[key] == want[key], (key, dense, sparse, graph)


def test_default_modes_are_the_shipped_modes():
    d, s, g = random_inputs(random.Random(1))
    assert H.fuse_heads(d, s, g, 0.5, 0.5, 0.25) == H.fuse_heads(d, s, g, 0.5, 0.5, 0.25, "max", "inverse_distance")


def test_invalid_modes_are_rejected():
    with pytest.raises(ValueError):
        H.fuse_heads([], [], [], 1, 1, 1, normalization="zscore")
    with pytest.raises(ValueError):
        H.fuse_heads([], [], [], 1, 1, 1, dense_score="dot")


# ------------------------------------------------------------------ properties of both normalizations

MODES = [("max", "inverse_distance"), ("max", "cosine"), ("minmax", "inverse_distance"), ("minmax", "cosine")]


@pytest.mark.parametrize("norm,dscore", MODES)
def test_empty_heads_and_all_empty(norm, dscore):
    assert H.fuse_heads([], [], [], 1, 1, 1, norm, dscore)["ranked"] == []
    only_sparse = H.fuse_heads([], [(1, 3.0), (2, 1.0)], [], 0.5, 0.5, 0.25, norm, dscore)
    assert [m for m, _ in only_sparse["ranked"]] == [1, 2]


@pytest.mark.parametrize("norm,dscore", MODES)
def test_every_component_is_within_its_weight(norm, dscore):
    rng = random.Random(3)
    for _ in range(300):
        d, s, g = random_inputs(rng)
        w = (rng.random(), rng.random(), rng.random())
        out = H.fuse_heads(d, s, g, *w, normalization=norm, dense_score=dscore)
        for mid, comps in out["components"].items():
            assert all(0.0 <= c <= w_i + 1e-12 for c, w_i in zip(comps, w)), (comps, w)
            assert abs(out["fused"][mid] - sum(comps)) < 1e-12


@pytest.mark.parametrize("norm,dscore", MODES)
def test_scores_are_scale_invariant_for_sparse(norm, dscore):
    """An arbitrary BM25 scale (different corpus size, k1, b) must not change the fused ranking."""
    rng = random.Random(5)
    for _ in range(200):
        d, s, g = random_inputs(rng)
        scaled = [(m, v * 7.3) for m, v in s]
        a = H.fuse_heads(d, s, g, 0.5, 0.5, 0.25, norm, dscore)["ranked"]
        b = H.fuse_heads(d, scaled, g, 0.5, 0.5, 0.25, norm, dscore)["ranked"]
        assert [m for m, _ in a] == [m for m, _ in b]


@pytest.mark.parametrize("norm,dscore", MODES)
def test_better_sparse_score_never_lowers_a_candidates_fused_score(norm, dscore):
    sparse = [(1, 9.0), (2, 6.0), (3, 3.0), (4, 1.0)]
    fused = H.fuse_heads([], sparse, [], 0.5, 0.5, 0.0, norm, dscore)["fused"]
    assert fused[1] >= fused[2] >= fused[3] >= fused[4]


def test_max_scaling_keeps_the_weakest_hit_distinct_from_absent_but_minmax_does_not():
    """The documented trade-off: min-max maps a head's weakest hit to 0, the same as 'this head did not return it'."""
    dense = [(1, 0.5), (2, 0.9), (3, 1.4)]
    mx = H.fuse_heads(dense, [], [], 1.0, 0.0, 0.0, "max")["components"]
    mm = H.fuse_heads(dense, [], [], 1.0, 0.0, 0.0, "minmax")["components"]
    assert mx[3][0] > 0.0                     # weakest returned hit still contributes
    assert mm[3][0] == 0.0 and mm[1][0] == 1.0


def test_a_head_without_spread_contributes_nothing_under_minmax():
    assert H.fuse_heads([(1, 0.5)], [(2, 4.0)], [], 1, 1, 0, "minmax")["fused"] == {1: 0.0, 2: 0.0}
    assert H.fuse_heads([(1, 0.5), (2, 0.5)], [], [], 1, 1, 0, "minmax")["fused"] == {1: 0.0, 2: 0.0}


def test_cosine_score_is_the_unit_vector_cosine():
    out = H.fuse_heads([(1, 0.0), (2, 1.0), (3, 2.0)], [], [], 1.0, 0.0, 0.0, "max", "cosine")
    # distance 0 -> cos 1, distance 1 -> cos 0.5, distance 2 (orthogonal-opposite) -> cos 0
    assert out["dense"] == {1: 1.0, 2: 0.5, 3: 0.0}
