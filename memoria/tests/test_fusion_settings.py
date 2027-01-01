"""Fusion configuration: validated weights, selectable normalization, and the weight that used to be ignored."""
import math
from types import SimpleNamespace

import pytest

from blackboard import hydra as H
from blackboard.hydra import HydraFusionWorker
from blackboard.workers import FusionWorker


@pytest.fixture(autouse=True)
def fresh_warnings(monkeypatch):
    H._WARNED.clear()
    logged = []
    monkeypatch.setattr(H, "info", lambda msg, category=None: logged.append(msg))
    return logged


def set_settings(monkeypatch, **values):
    for key, value in values.items():
        monkeypatch.setattr(H.settings, key, value, raising=False)


# ------------------------------------------------------------------ weight validation

@pytest.mark.parametrize("raw,expected", [(0.3, 0.3), (0, 0.0), (1, 1.0), ("0.7", 0.7)])
def test_valid_weights_pass_through(monkeypatch, fresh_warnings, raw, expected):
    set_settings(monkeypatch, HYDRA_DENSE_WEIGHT=raw)
    assert H._float_setting("HYDRA_DENSE_WEIGHT", 0.5) == expected and not fresh_warnings


def test_a_weight_above_one_is_honoured_because_only_ratios_matter(monkeypatch, fresh_warnings):
    """Pre-existing behaviour (`HYDRA_DENSE_WEIGHT=2.0` is applied): clamping would silently change the head ratio."""
    set_settings(monkeypatch, HYDRA_DENSE_WEIGHT=2.5)
    assert H._float_setting("HYDRA_DENSE_WEIGHT", 0.5) == 2.5 and not fresh_warnings
    dense, sparse = realistic_heads()
    a = [m for m, _ in H.fuse_heads(dense, sparse, [], 2.0, 0.5, 0.0, "minmax")["ranked"]]
    b = [m for m, _ in H.fuse_heads(dense, sparse, [], 1.0, 0.25, 0.0, "minmax")["ranked"]]
    assert a == b                                                                   # scale invariance: only the ratio counts


@pytest.mark.parametrize("raw", [-0.2, float("nan"), "abc", None])
def test_an_invalid_weight_falls_back_to_the_default_loudly_not_silently(monkeypatch, fresh_warnings, raw):
    set_settings(monkeypatch, HYDRA_SPARSE_WEIGHT=raw)
    assert H._float_setting("HYDRA_SPARSE_WEIGHT", 0.5) == 0.5
    assert len(fresh_warnings) == 1 and "HYDRA_SPARSE_WEIGHT" in fresh_warnings[0]


def test_each_distinct_problem_is_reported_once_not_on_every_query(monkeypatch, fresh_warnings):
    set_settings(monkeypatch, HYDRA_GRAPH_WEIGHT=-1)
    for _ in range(50):
        H._float_setting("HYDRA_GRAPH_WEIGHT", 0.25)
    assert len(fresh_warnings) == 1
    set_settings(monkeypatch, HYDRA_GRAPH_WEIGHT=-2)
    H._float_setting("HYDRA_GRAPH_WEIGHT", 0.25)
    assert len(fresh_warnings) == 2


def test_choice_settings_validate_and_default(monkeypatch, fresh_warnings):
    set_settings(monkeypatch, HYDRA_NORMALIZATION="MinMax")
    assert H._choice_setting("HYDRA_NORMALIZATION", "max", H.NORMALIZATIONS) == "minmax"
    set_settings(monkeypatch, HYDRA_NORMALIZATION="zscore")
    assert H._choice_setting("HYDRA_NORMALIZATION", "max", H.NORMALIZATIONS) == "max"
    assert "zscore" in fresh_warnings[0]


# ------------------------------------------------------------------ the diagnosed mechanism (regression test)

def realistic_heads():
    """Dense scores compressed by 1/(1+d) on unit vectors (best 0.80, weakest 0.95 squared-L2) vs a wide-spread BM25 list."""
    dense = [(1, 0.80), (2, 0.83), (3, 0.86), (4, 0.89), (5, 0.92), (6, 0.95)]            # dense prefers 1 > 2 > ... > 6
    sparse = [(6, 12.0), (5, 9.0), (4, 6.0), (3, 4.0), (2, 2.5), (1, 1.5)]                  # BM25 prefers the reverse
    return dense, sparse


def order(weights, normalization):
    dense, sparse = realistic_heads()
    return [m for m, _ in H.fuse_heads(dense, sparse, [], *weights, normalization=normalization)["ranked"]]


def test_under_max_scaling_the_weights_near_the_defaults_do_not_change_the_ranking():
    """Why 'weight tests showed no differentiation': dense varies by ~12% across candidates, BM25 by ~88%."""
    base = order((0.5, 0.5, 0.0), "max")
    for w_d, w_s in ((0.4, 0.6), (0.6, 0.4), (0.45, 0.55), (0.55, 0.45)):
        assert order((w_d, w_s, 0.0), "max") == base == [6, 5, 4, 3, 2, 1]          # BM25's order, whatever the weights


def test_under_minmax_the_same_weights_move_the_ranking():
    orders = {tuple(order((w_d, w_s, 0.0), "minmax")) for w_d, w_s in ((0.4, 0.6), (0.5, 0.5), (0.6, 0.4), (0.7, 0.3))}
    assert len(orders) >= 2, orders


def test_dense_dynamic_range_is_what_max_scaling_leaves_compressed():
    dense, sparse = realistic_heads()
    out = H.fuse_heads(dense, sparse, [], 1.0, 1.0, 0.0, "max")
    d_vals = [c[0] for c in out["components"].values()]
    s_vals = [c[1] for c in out["components"].values()]
    assert (max(d_vals) - min(d_vals)) < 0.15 < 0.8 < (max(s_vals) - min(s_vals))
    mm = H.fuse_heads(dense, sparse, [], 1.0, 1.0, 0.0, "minmax")
    d_mm = [c[0] for c in mm["components"].values()]
    assert max(d_mm) - min(d_mm) == pytest.approx(1.0)


# ------------------------------------------------------------------ the worker honours the settings

class _Fake:
    def __init__(self, result):
        self.result = result

    def process(self, payload):
        return self.result


def hydra(dense, sparse, graph=None):
    return HydraFusionWorker(_Fake({"candidates": dense}), _Fake({"candidates": sparse}), _Fake({"candidates": graph or []}), None)


PAYLOAD = {"vector": [0.0], "tokens": ["q"], "entities": [], "top_k": 6}


def test_worker_output_follows_hydra_normalization(monkeypatch):
    dense, sparse = realistic_heads()
    set_settings(monkeypatch, HYDRA_SECOND_PASS_ENABLED=False, HYDRA_DENSE_WEIGHT=0.7, HYDRA_SPARSE_WEIGHT=0.3,
                 HYDRA_GRAPH_WEIGHT=0.0, HYDRA_NORMALIZATION="max")
    by_max = [m for m, _ in hydra(dense, sparse).process(dict(PAYLOAD))["candidates"]]
    set_settings(monkeypatch, HYDRA_NORMALIZATION="minmax")
    by_minmax = [m for m, _ in hydra(dense, sparse).process(dict(PAYLOAD))["candidates"]]
    assert by_max == order((0.7, 0.3, 0.0), "max") and by_minmax == order((0.7, 0.3, 0.0), "minmax")
    assert by_max != by_minmax


def test_an_invalid_normalization_setting_runs_the_shipped_mode_and_says_so(monkeypatch, fresh_warnings):
    dense, sparse = realistic_heads()
    set_settings(monkeypatch, HYDRA_SECOND_PASS_ENABLED=False, HYDRA_NORMALIZATION="bogus", HYDRA_DENSE_WEIGHT=0.5,
                 HYDRA_SPARSE_WEIGHT=0.5, HYDRA_GRAPH_WEIGHT=0.0)
    got = [m for m, _ in hydra(dense, sparse).process(dict(PAYLOAD))["candidates"]]
    assert got == order((0.5, 0.5, 0.0), "max") and any("bogus" in m for m in fresh_warnings)


def test_all_zero_weights_are_flagged(monkeypatch, fresh_warnings):
    dense, sparse = realistic_heads()
    set_settings(monkeypatch, HYDRA_SECOND_PASS_ENABLED=False, HYDRA_DENSE_WEIGHT=0, HYDRA_SPARSE_WEIGHT=0, HYDRA_GRAPH_WEIGHT=0)
    hydra(dense, sparse).process(dict(PAYLOAD))
    assert any("all 0" in m for m in fresh_warnings)


# ------------------------------------------------------------------ FUSION_SEMANTIC_WEIGHT is no longer ignored

def rrf_full(semantic_weight):
    # A is dense rank 1 / sparse rank 2; B is sparse rank 1 / dense rank 2: a perfect tie under equal weights
    faiss = _Fake({"candidates": [(1, 0.1), (2, 0.2)]})
    bm25 = _Fake({"candidates": [(2, 9.0), (1, 5.0)]})
    worker = FusionWorker(faiss, bm25, semantic_weight)
    try:
        return worker.process({"vector": [0.0], "tokens": ["x"], "top_k": 10})
    finally:
        worker.shutdown()


def rrf(semantic_weight):
    return rrf_full(semantic_weight)["candidates"]


def test_default_weight_is_plain_rrf_with_bit_identical_scores():
    result = rrf_full(0.5)
    k = result["diagnostics"]["rrf_k"]                  # the worker's own constant, not an assumption
    got = dict(result["candidates"])
    expected = 1.0 / (1 + k) + 1.0 / (2 + k)
    assert got[1] == expected and got[2] == expected                                # exact, not approximate


def test_semantic_weight_now_changes_the_ranking():
    assert [m for m, _ in rrf(0.5)] == [1, 2]            # tie -> id order
    assert [m for m, _ in rrf(0.8)][0] == 1               # dense-favoured: the dense rank-1 document wins
    assert [m for m, _ in rrf(0.2)][0] == 2               # lexical-favoured: the sparse rank-1 document wins
    assert rrf(1.0)[0][0] == 1 and rrf(0.0)[0][0] == 2


def test_semantic_weight_extremes_use_only_one_ranking():
    result = rrf_full(1.0)
    k = result["diagnostics"]["rrf_k"]
    only_dense = dict(result["candidates"])
    assert only_dense[1] == pytest.approx(2.0 / (1 + k)) and only_dense[2] == pytest.approx(2.0 / (2 + k))
    only_sparse = dict(rrf(0.0))
    assert only_sparse[2] == pytest.approx(2.0 / (1 + k)) and only_sparse[1] == pytest.approx(2.0 / (2 + k))


@pytest.mark.parametrize("raw,expected", [(1.7, 1.0), (-3, 0.0), (float("nan"), 0.5), ("0.25", 0.25), ("junk", 0.5), (None, 0.5)])
def test_semantic_weight_is_clamped_to_unit_interval(raw, expected):
    worker = FusionWorker(_Fake({"candidates": []}), _Fake({"candidates": []}), raw)
    assert worker.semantic_weight == expected
    worker.shutdown()
