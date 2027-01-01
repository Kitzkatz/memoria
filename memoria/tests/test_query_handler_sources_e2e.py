"""End-to-end through the REAL blackboard query handler (fake scheduler/DB).

Covers: Hydra submission + consumption, source diagnostics, the default
RRF fusion path staying intact, and graph results arriving as tuples.
"""

import importlib.util
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
if importlib.util.find_spec("faiss") is None:
    package = types.ModuleType("memory")
    package.__path__ = [str(REPO_ROOT / "memory")]
    sys.modules.setdefault("memory", package)

from _helpers import override, require
from blackboard.hydra import HydraFusionWorker, SecondPassWorker
from memory.models import MemoryRecord
from routing.router import Router
import system._query_handler as qh

ROWS = {
    i: {
        "id": i, "text": f"t{i}", "normalized_text": f"t{i}", "tokens": ["alpha"] * (i % 3 + 1),
        "memory_type": "general", "created_at": "2024-01-01T00:00:00", "metadata": {},
    }
    for i in range(1, 9)
}


class Worker:
    def __init__(self, source, candidates, diagnostics=None):
        self.source, self.candidates, self.diagnostics = source, candidates, diagnostics
        self.payloads = []

    def process(self, payload):
        self.payloads.append(payload)
        out = {"source": self.source, "candidates": list(self.candidates), "count": len(self.candidates)}
        if self.diagnostics is not None:
            out["diagnostics"] = self.diagnostics
        return out


class DB:
    def fetch_many(self, ids):
        return {i: ROWS[i] for i in ids if i in ROWS}

    def fetch_many_by_type(self, *args, **kwargs):
        return []


class Scheduler:
    def __init__(self):
        self.handlers, self.tasks, self.count = {}, {}, 0

    def register_worker(self, name, fn):
        self.handlers[name] = fn

    def submit(self, name, payload):
        self.count += 1
        self.tasks[self.count] = (name, payload)
        return self.count

    def execute(self, task_ids, policy=None, deadline=None, cancel_pending=False):
        results = [self.handlers[self.tasks[t][0]](self.tasks[t][1]) for t in task_ids]
        return SimpleNamespace(
            results=results, completed_ids=list(task_ids), pending_ids=[], failed_ids=[],
            task_ids=list(task_ids), policy_name="all", finish_reason="done",
        )

    def get_task_stats(self, task_id):
        return {"execution_ms": 2.0, "queue_ms": 0.1, "total_ms": 2.5, "status": "completed"}


def build(handlers):
    scheduler = Scheduler()
    for name, fn in handlers.items():
        scheduler.register_worker(name, fn)

    system = SimpleNamespace(
        scheduler=scheduler, plugin_manager=None,
        router=SimpleNamespace(
            route=lambda hint: {"graph_depth": 2, "signals": {}, "pool": "memories", "fallback_pools": []},
            get_matching_type=lambda *args: ("general", 0.0),
            # The handler asks the router for the worker list. Use the REAL
            # resolution contract so this fake cannot drift from Router again.
            resolve_workers=Router().resolve_workers,
        ),
        db=DB(), embedding_cache=SimpleNamespace(get=lambda i: None),
        vector_store=SimpleNamespace(fetch=lambda i: None),
        retrieval=SimpleNamespace(_build_memory_record=lambda row: MemoryRecord(
            id=row["id"], text=row["text"], normalized_text=row["normalized_text"], tokens=row["tokens"])),
        relevance_manager=None, shard_manager=None,
        query_history=SimpleNamespace(record=lambda *args: None),
        auto_store=None, inverted_index=None, bm25_ranker=object(),
        pipeline=SimpleNamespace(run=lambda q, c: (sorted(c, key=lambda x: -(x.retrieval_score or 0)), {})),
    )
    return system


def ask(system, **cfg):
    query = SimpleNamespace(text="alpha q", tokens=["alpha"], entities=["Alice"], metadata={},
                            memory_type_hint="general")
    with override(**cfg):
        return qh._handle_query_blackboard(system, query, [0.0], 1.0, time.perf_counter(), "alpha q", 1.0)


def submitted(system):
    return [name for name, _ in system.scheduler.tasks.values()]


def test_hydra_replaces_fusion_and_is_attributed():
    faiss = Worker("faiss", [(1, 0.0), (2, 0.5), (3, 1.0)])
    bm25 = Worker("bm25", [(3, 9.0), (2, 4.0)])
    system = build({
        "hydra": HydraFusionWorker(faiss, bm25, None, SecondPassWorker(DB())).process,
        "fusion": lambda p: {"source": "fusion", "candidates": [(1, 0.1)], "count": 1},
    })

    out = ask(system, WORKERS_TO_USE=["fusion", "hydra"], SOURCE_DIAGNOSTICS_ENABLED=True)

    require(submitted(system) == ["hydra"], f"hydra supersedes fusion, submitted {submitted(system)}")
    payload = system.scheduler.tasks[1][1]
    for key in ("vector", "tokens", "top_k", "entities", "depth", "graph_limit"):
        require(key in payload, f"hydra payload carries {key}")

    require([r["id"] for r in out["results"]] == [3, 2, 1], "ordered by Hydra's early fusion")

    sd = out["diagnostics"]["source_diagnostics"]
    require(sd["top_hit"]["memory_id"] == 3 and sd["top_hit"]["fused_by"] == "hydra", "top hit + fuser")
    require(sd["top_hit"]["primary_source"] == "bm25", "bm25 ranked the winner first")
    require(sd["top_hit"]["placed_by"] == ["bm25", "faiss"], "both retrievers placed it")
    require(sd["hydra"]["source_counts"]["dense"] == 3, "hydra summary rides along")
    require(sd["timings_ms"]["hydra"]["execution_ms"] == 2.0, "scheduler timing per source")
    require("hydra" in sd["sub_timings_ms"] and "faiss" in sd["sub_timings_ms"]["hydra"], "hydra's per-head timings")


def test_default_fusion_path_is_unchanged_and_attributes_through_the_fuser():
    fusion_diag = {
        "source_scores": {"2": {"faiss_rank": 4, "bm25_rank": 1}},
        "source_timings_ms": {"faiss": 3.0, "bm25": 5.0},
    }
    fusion = Worker("fusion", [(2, 0.03), (1, 0.02)], fusion_diag)
    system = build({"fusion": fusion.process, "hydra": lambda p: (_ for _ in ()).throw(AssertionError("not used"))})

    out = ask(system, WORKERS_TO_USE=["fusion"])

    require(submitted(system) == ["fusion"], "only fusion is submitted by default")
    require([r["id"] for r in out["results"]] == [2, 1], "fusion order preserved")
    top = out["diagnostics"]["source_diagnostics"]["top_hit"]
    require(top["primary_source"] == "bm25" and top["ranks"] == {"bm25": 1, "faiss": 4}, top)
    require(out["diagnostics"]["source_diagnostics"]["sub_timings_ms"]["fusion"]["bm25"] == 5.0, "per-source timing")
    require("source_ranks" in out["results"][0]["diagnostics"], "per-candidate source ranks are attached")


def test_source_diagnostics_can_be_switched_off():
    system = build({"fusion": Worker("fusion", [(1, 0.1)]).process})
    out = ask(system, WORKERS_TO_USE=["fusion"], SOURCE_DIAGNOSTICS_ENABLED=False)
    require("source_diagnostics" not in out["diagnostics"], "no extra key when disabled")


def test_graph_results_arriving_as_tuples_no_longer_break_the_handler():
    graph = Worker("graph", [(5, 0.0), (6, 0.0)])
    faiss = Worker("faiss", [(1, 0.0)])
    system = build({"faiss": faiss.process, "graph": graph.process})

    out = ask(system, WORKERS_TO_USE=["faiss", "graph"])

    ids = {r["id"] for r in out["results"]}
    require({1, 5, 6} <= ids, f"graph candidates are used, got {ids}")


def test_standalone_sources_are_attributed_by_rank():
    system = build({
        "faiss": Worker("faiss", [(1, 0.0), (2, 0.1)]).process,
        "bm25": Worker("bm25", [(2, 5.0), (1, 1.0)]).process,
    })
    out = ask(system, WORKERS_TO_USE=["faiss", "bm25"])
    sd = out["diagnostics"]["source_diagnostics"]

    require(set(sd["timings_ms"]) == {"faiss", "bm25"}, "timings per submitted source")
    require(sd["candidates_per_source"] == {"faiss": 2, "bm25": 2}, "candidate counts")
    top = sd["top_hit"]
    require(top["memory_id"] in (1, 2) and set(top["placed_by"]) == {"faiss", "bm25"}, top)


def test_unregistered_selection_falls_back_instead_of_crashing():
    # Invariant: selecting a worker that has no registered handler (e.g. fusion
    # while BM25 is unavailable) degrades to the registered workers; it must
    # not raise. (Regression: get_workers_for_type was never imported.)
    system = build({"faiss": Worker("faiss", [(1, 0.0)]).process})

    out = ask(system, WORKERS_TO_USE=["fusion"])

    require(submitted(system) == ["faiss"], f"fell back to registered workers, got {submitted(system)}")
    require(out["diagnostics"]["retrieval_submitted_sources"] == ["faiss"], "fallback is visible in diagnostics")
    require({r["id"] for r in out["results"]} == {1}, "results still returned")


def test_handler_releases_scheduler_records_after_query():
    system = build({"faiss": Worker("faiss", [(1, 0.0)]).process})
    released = []
    system.scheduler.release_tasks = lambda ids: released.append(list(ids))

    ask(system, WORKERS_TO_USE=["faiss"])

    require(released == [[1]], f"query released its own tasks, got {released}")


def _deadline_seen(setting):
    system = build({"faiss": Worker("faiss", [(1, 0.0)]).process})
    seen = {}
    inner = system.scheduler.execute

    def execute(task_ids, policy=None, deadline=None, cancel_pending=False):
        seen["deadline"] = deadline
        return inner(task_ids, policy=policy, deadline=deadline, cancel_pending=cancel_pending)

    system.scheduler.execute = execute
    ask(system, WORKERS_TO_USE=["faiss"], **setting)
    return seen["deadline"]


def test_retrieval_deadline_is_configurable_and_default_is_unchanged():
    from cache.config import Settings
    require(Settings.model_fields["QUERY_RETRIEVAL_DEADLINE_MS"].default == 125, "default stays 125 ms")
    require(_deadline_seen({"QUERY_RETRIEVAL_DEADLINE_MS": 125}) == 0.125, "125 ms -> 0.125 s")
    require(_deadline_seen({"QUERY_RETRIEVAL_DEADLINE_MS": 400}) == 0.4, "setting is honoured")
    require(_deadline_seen({"QUERY_RETRIEVAL_DEADLINE_MS": 0}) is None, "0 disables the ceiling")
