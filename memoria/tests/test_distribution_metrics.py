import math

from _helpers import require
from retrieval.distribution_metrics import (
    dice_coefficient,
    dirichlet_kl_score,
    js_divergence,
    kl_divergence,
    normalized_entropy,
    term_distribution,
)


def test_dice_known_values_and_empty_sets():
    require(dice_coefficient(["a", "b"], ["a", "b"]) == 1.0, "identical sets must be 1.0")
    require(dice_coefficient(["a", "b"], ["c", "d"]) == 0.0, "disjoint sets must be 0.0")
    # |A∩B|=1, |A|=2, |B|=2 -> 2*1/4
    require(dice_coefficient(["a", "b"], ["b", "c"]) == 0.5, "partial overlap")
    # duplicates are ignored (set semantics)
    require(dice_coefficient(["a", "a", "b"], ["a", "b", "b"]) == 1.0, "dupes must not matter")
    require(dice_coefficient([], []) == 0.0, "empty vs empty is 'no evidence', not a match")
    require(dice_coefficient(["a"], []) == 0.0, "empty side is 0.0")


def test_term_distribution_sums_to_one():
    dist = term_distribution(["a", "a", "b", "c"])
    require(abs(sum(dist.values()) - 1.0) < 1e-12, "must be a probability distribution")
    require(dist["a"] == 0.5, "maximum-likelihood estimate")
    require(term_distribution([]) == {}, "empty input gives empty distribution")


def test_kl_basic_properties():
    p = {"a": 0.5, "b": 0.5}
    require(kl_divergence(p, p) == 0.0, "KL(P||P) = 0")
    q = {"a": 0.9, "b": 0.1}
    expected = 0.5 * math.log(0.5 / 0.9) + 0.5 * math.log(0.5 / 0.1)
    require(abs(kl_divergence(p, q) - expected) < 1e-12, "matches the closed form")
    require(kl_divergence(p, q) != kl_divergence(q, p), "KL is asymmetric")
    require(kl_divergence(p, {"a": 1.0}) < float("inf"), "missing support stays finite")
    require(kl_divergence(p, {"a": 1.0}) > 10, "but is heavily penalised")


def test_js_is_symmetric_and_bounded():
    p = {"a": 1.0}
    q = {"b": 1.0}
    require(abs(js_divergence(p, q) - js_divergence(q, p)) < 1e-12, "JS must be symmetric")
    require(abs(js_divergence(p, q) - math.log(2)) < 1e-9, "disjoint distributions hit ln 2")
    require(js_divergence(p, p) == 0.0, "identical distributions")


def test_dirichlet_kl_score_prefers_matching_documents():
    background = {"cat": 0.1, "dog": 0.1, "fish": 0.1, "the": 0.7}
    query = ["cat", "dog"]

    match = dirichlet_kl_score(query, ["cat", "dog", "the", "the"], background, mu=10)
    partial = dirichlet_kl_score(query, ["cat", "the", "the", "the"], background, mu=10)
    miss = dirichlet_kl_score(query, ["fish", "the", "the", "the"], background, mu=10)

    require(match > partial > miss, f"ranking wrong: {match}, {partial}, {miss}")
    require(
        dirichlet_kl_score([], ["cat"], background) == float("-inf"),
        "an empty query has no score",
    )


def test_dirichlet_kl_score_is_rank_equivalent_to_negative_kl():
    background = {"a": 0.4, "b": 0.3, "c": 0.2, "d": 0.1}
    query = ["a", "b", "b"]
    docs = [["a", "b"], ["b", "b", "c"], ["d", "d", "a"], ["c"]]
    mu = 5.0

    def neg_kl(doc):
        q = term_distribution(query)
        counts = {t: doc.count(t) for t in set(doc)}
        smoothed = {
            t: (counts.get(t, 0) + mu * background[t]) / (len(doc) + mu) for t in background
        }
        return -kl_divergence(q, smoothed)

    by_score = sorted(range(len(docs)), key=lambda i: -dirichlet_kl_score(query, docs[i], background, mu))
    by_kl = sorted(range(len(docs)), key=lambda i: -neg_kl(docs[i]))
    require(by_score == by_kl, "must rank exactly like -KL(query || smoothed doc)")


def test_normalized_entropy_extremes():
    require(abs(normalized_entropy([5, 5, 5, 5]) - 1.0) < 1e-12, "uniform = 1")
    require(normalized_entropy([10]) == 0.0, "single bin = 0")
    require(0.0 < normalized_entropy([9, 1]) < 1.0, "skewed is in between")
    require(normalized_entropy([]) == 0.0, "empty")
