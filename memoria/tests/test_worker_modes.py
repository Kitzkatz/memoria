"""Every benchmark adapter must be able to run every retrieval worker, and the
per-scope switching (FAISS / graph) must cover every mode that needs it.

Invariants (stated before the implementation was checked):
  1. Each adapter exposes a mode that runs each of the workers below.
  2. Existing modes keep their old meaning (``full`` differs per adapter).
  3. A mode whose workers read the FAISS index or numpy graph triggers the
     per-scope reload/rebuild; otherwise it would query the previous scope.
  4. Without LoCoMo's --retrieval-mode the configured workers are untouched.
"""
import ast
import pathlib
from types import SimpleNamespace

import pytest

from _helpers import override, require
from benchmark import worker_modes as wm

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Every standalone-capable worker. temporal / second_pass are not standalone.
EVERY_WORKER = {
    "faiss", "bm25", "graph", "phrase", "attribute",
    "fusion", "hydra", "fts5_fusion", "fts5_hydra", "dual_pass",
}
FAISS_USERS = {"faiss", "fusion", "hydra", "fts5_fusion", "fts5_hydra", "dual_pass"}

_MUTATED = dict(WORKERS_TO_USE=["fusion"], RANKING_ENABLED=False, TOP_K=50, RRF_K=60)


def _workers_by_mode(configure, modes):
    out = {}
    for mode in modes:
        with override(**_MUTATED):
            from cache.config import settings
            configure(mode)
            out[mode] = (list(settings.WORKERS_TO_USE), settings.RANKING_ENABLED)
    return out


def _cuad_modes():
    from benchmark import cuad_adapter
    return cuad_adapter, (
        "dense", "bm25", "fusion", "full", *cuad_adapter.PLUGIN_MODES, *wm.EXTRA_MODE_NAMES
    )


def test_every_worker_is_reachable_from_cuad_modes():
    cuad, modes = _cuad_modes()
    seen = {w for ws, _ in _workers_by_mode(cuad.configure_retrieval_mode, modes).values() for w in ws}
    require(EVERY_WORKER <= seen, f"CUAD cannot run: {sorted(EVERY_WORKER - seen)}")


def test_cuad_existing_modes_keep_their_meaning():
    cuad, _ = _cuad_modes()
    got = _workers_by_mode(cuad.configure_retrieval_mode, ("dense", "bm25", "fusion", "full"))
    require(got["dense"] == (["faiss"], False), got["dense"])
    require(got["bm25"] == (["bm25"], False), got["bm25"])
    require(got["fusion"] == (["fusion"], False), got["fusion"])
    require(got["full"] == (["fusion"], True), f"CUAD full is fusion+ranking, got {got['full']}")


def test_cuad_new_modes_still_pass_plugin_workers_through():
    cuad, _ = _cuad_modes()
    with override(**{**_MUTATED, "WORKERS_TO_USE": ["fusion", "my_plugin"]}):
        from cache.config import settings
        cuad.configure_retrieval_mode("hydra")
        require(settings.WORKERS_TO_USE == ["hydra", "my_plugin"], settings.WORKERS_TO_USE)


def test_cuad_unknown_mode_is_rejected():
    cuad, _ = _cuad_modes()
    with override(**_MUTATED):
        with pytest.raises(ValueError):
            cuad.configure_retrieval_mode("nope")


def test_modes_needing_faiss_get_per_scope_faiss_in_cuad():
    cuad, modes = _cuad_modes()
    for mode, (workers, _) in _workers_by_mode(cuad.configure_retrieval_mode, modes).items():
        if FAISS_USERS & set(workers):
            require(
                mode in wm.FAISS_MODES or mode in cuad.PLUGIN_MODES,
                f"{mode} reads FAISS but CUAD would not load it per contract",
            )


def test_modes_needing_bm25_create_it_in_cuad():
    cuad, modes = _cuad_modes()
    for mode, (workers, _) in _workers_by_mode(cuad.configure_retrieval_mode, modes).items():
        if {"bm25", "fusion", "hydra"} & set(workers):
            require(mode in wm.BM25_MODES, f"{mode} needs BM25 but is not in BM25_MODES")


def test_graph_refresh_runs_for_every_graph_backed_worker():
    for worker in ("graph", "hydra", "fts5_hydra", "dual_pass"):
        calls = []
        system = SimpleNamespace(numpy_graph=SimpleNamespace(rebuild=lambda: calls.append(1)))
        require(wm.refresh_graph(system, ["faiss", worker]) is True and calls == [1], worker)


def test_graph_refresh_skipped_when_no_graph_backed_worker_or_no_graph():
    calls = []
    system = SimpleNamespace(numpy_graph=SimpleNamespace(rebuild=lambda: calls.append(1)))
    require(wm.refresh_graph(system, ["faiss", "bm25", "fusion"]) is False and not calls, "no graph worker")
    require(wm.refresh_graph(SimpleNamespace(), ["graph"]) is False, "system without a graph")


def test_extra_modes_definitions():
    require(wm.workers_for_mode("all") == ["faiss", "bm25", "graph", "phrase", "attribute", "hydra"], "all")
    for single in ("graph", "phrase", "attribute", "hydra"):
        require(wm.workers_for_mode(single) == [single], single)
    settings = SimpleNamespace()
    require(wm.apply_mode(settings, "all") and settings.RANKING_ENABLED is True, "all ranks like full")
    require(wm.apply_mode(settings, "hydra") and settings.RANKING_ENABLED is False, "single modes do not rank")
    before = dict(vars(settings))
    require(wm.apply_mode(settings, "full") is False and vars(settings) == before, "unknown mode touches nothing")


def test_standard_modes_are_only_available_when_requested():
    settings = SimpleNamespace()
    require(wm.apply_mode(settings, "dense") is False, "CUAD/LME define dense themselves")
    require(wm.apply_mode(settings, "dense", include_standard=True) and settings.WORKERS_TO_USE == ["faiss"], "LoCoMo path")
    require(wm.apply_mode(settings, "full", include_standard=True) and settings.WORKERS_TO_USE == list(wm.PRIMITIVE_WORKERS), "full")


def test_locomo_and_lme_cover_every_worker_through_their_mode_tables():
    # LoCoMo: the shared table is its whole mode list.
    locomo = {w for m in wm.ALL_MODE_NAMES for w in wm.workers_for_mode(m, include_standard=True)}
    require(EVERY_WORKER <= locomo, f"LoCoMo cannot run: {sorted(EVERY_WORKER - locomo)}")
    # LME: its own legacy modes + the shared extras.
    lme_legacy = {"faiss", "bm25", "fusion", "graph", "phrase", "attribute", "dual_pass", "fts5_fusion", "fts5_hydra"}
    lme = lme_legacy | {w for m in wm.EXTRA_MODE_NAMES for w in wm.workers_for_mode(m)}
    require(EVERY_WORKER <= lme, f"LME cannot run: {sorted(EVERY_WORKER - lme)}")


def _calls(path, name):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == name]


def test_adapters_are_wired_to_the_shared_catalog():
    # Importing LME / LoCoMo needs faiss; check the wiring at source level.
    src = {p: (ROOT / p).read_text(encoding="utf-8") for p in (
        "benchmark/cuad_adapter.py", "benchmark/longmemeval_adapter.py", "benchmark/locomoeval_adapter.py")}
    require("*EXTRA_MODE_NAMES" in src["benchmark/cuad_adapter.py"], "CUAD choices")
    require("*EXTRA_MODE_NAMES" in src["benchmark/longmemeval_adapter.py"], "LME choices")
    require("choices=ALL_MODE_NAMES" in src["benchmark/locomoeval_adapter.py"], "LoCoMo choices")
    for path in src:
        require(_calls(path, "apply_mode"), f"{path} never applies a shared mode")
    for path in ("benchmark/longmemeval_adapter.py", "benchmark/locomoeval_adapter.py", "benchmark/cuad_adapter.py"):
        require(_calls(path, "refresh_graph"), f"{path} never refreshes the graph per scope")


def test_locomo_without_retrieval_mode_leaves_configured_workers_alone():
    src = (ROOT / "benchmark/locomoeval_adapter.py").read_text(encoding="utf-8")
    require("if args.retrieval_mode:" in src, "mode applied only when requested")
    require('default=None' in src.split('"--retrieval-mode"')[1].split(")")[0], "default is None")
