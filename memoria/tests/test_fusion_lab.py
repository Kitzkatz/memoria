"""The fusion lab itself: deterministic, correctly wired to production code, and honest about what it is."""
import json

import numpy as np
import pytest

faiss = pytest.importorskip("faiss")

from benchmark import fusion_lab as L


def test_the_corpus_generator_is_deterministic_and_balanced():
    a = L.build_corpus(300, 10, seed=5)
    b = L.build_corpus(300, 10, seed=5)
    assert a.tokens == b.tokens and np.array_equal(a.vectors, b.vectors)
    assert [q["tokens"] for q in a.queries] == [q["tokens"] for q in b.queries]
    assert {t: sum(q["type"] == t for q in a.queries) for t in L.QUERY_TYPES} == {t: 10 for t in L.QUERY_TYPES}
    assert np.allclose(np.linalg.norm(a.vectors, axis=1), 1.0, atol=1e-5)          # unit vectors: L2^2 = 2 - 2cos holds
    c = L.build_corpus(300, 10, seed=6)
    assert c.tokens != a.tokens


def test_query_mix_and_dense_quality_are_respected():
    mixed = L.build_corpus(200, 20, seed=1, mix={"lexical": 3, "semantic": 1, "balanced": 0, "decoy": 0})
    counts = {t: sum(q["type"] == t for q in mixed.queries) for t in L.QUERY_TYPES}
    assert counts["balanced"] == counts["decoy"] == 0 and counts["lexical"] == 60 and counts["semantic"] == 20
    strong = L.build_corpus(200, 20, seed=2, dense_quality=1.0)
    weak = L.build_corpus(200, 20, seed=2, dense_quality=0.4)
    cos = lambda c: np.mean([float(q["vector"] @ c.vectors[q["target"] - 1]) for q in c.queries if q["type"] == "semantic"])
    assert cos(weak) < cos(strong) - 0.1


def test_end_to_end_lab_run_is_reproducible_and_uses_the_production_fusion(tmp_path):
    class Args:
        quick, seed, source_limit, docs, queries_per_type, mix, dense_quality = True, 7, 20, 600, 20, None, 1.0
    first = L.run(Args)
    second = L.run(Args)
    assert first["synthetic"] is True
    assert first["heldout"] == second["heldout"]                                    # same seed, same numbers
    assert first["sensitivity"].keys() == second["sensitivity"].keys()
    table = first["heldout"]
    for name in ("dense only", "sparse only", "rrf (equal weights, as shipped)", "hydra (shipped: max, no 2nd pass)", "minmax sum"):
        assert 0.0 <= table[name]["ndcg10"] <= 1.0 and set(table[name]["by_type_ndcg"]) == set(L.QUERY_TYPES)
    # tuned weights are interior: a tuned weight of 0 would silently turn a fusion method into a single head
    for name, weights in first["tuned_weights_on_dev"].items():
        assert all(v > 0 for k, v in weights.items() if k in ("w_d", "w_s")), (name, weights)
    json.dumps(first, default=lambda o: float(o) if hasattr(o, "item") else str(o))


def test_the_second_pass_uses_the_production_worker_and_a_token_database(tmp_path):
    corpus = L.build_corpus(200, 5, seed=3)
    methods = L.method_table(corpus)
    heads = L.Heads(corpus, tmp_path, 20).run()
    for h, q in zip(heads, corpus.queries):
        h["_tokens"] = q["tokens"]
    with_pass = methods["hydra (shipped: max + 2nd pass)"](heads[0])
    without = methods["hydra (shipped: max, no 2nd pass)"](heads[0])
    assert len(with_pass) == len(without) == L.TOP_K and set(with_pass) <= set(range(1, 201))


def test_paired_bootstrap_is_a_correct_interval():
    rng = np.random.default_rng(0)
    a = np.full(500, 0.7)
    b = np.full(500, 0.5)
    mean, lo, hi = L.paired_bootstrap(a, b, rng)
    assert mean == pytest.approx(0.2) and lo == pytest.approx(0.2) and hi == pytest.approx(0.2)
    noisy = np.random.default_rng(1).normal(0.0, 1.0, 400)
    mean, lo, hi = L.paired_bootstrap(noisy, np.zeros(400), rng)
    assert lo < 0 < hi                                                                 # no real difference -> interval spans 0
