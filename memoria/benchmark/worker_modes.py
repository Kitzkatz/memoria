"""Retrieval-worker modes shared by the benchmark adapters.

Dataset-agnostic on purpose: this module only knows worker names and the
settings they map to.  It never touches datasets, records or metrics.

Why it exists
-------------
Each adapter used to carry its own hard-coded list of modes, and none of them
could select every registered worker.  This module adds the missing ones in
one place so the adapters cannot drift apart again.

Existing modes (``dense``, ``bm25``, ``raw``, ``fusion``, ``full``,
``dual_pass``, ``fts5_*``) keep the meaning each adapter already gave them
(``full`` in particular differs between CUAD and LongMemEval and is NOT
redefined here).  Only the modes in ``EXTRA_MODES`` are new:

    graph      graph worker alone
    phrase     phrase worker alone
    attribute  attribute worker alone
    hydra      built-in Hydra early-fusion worker alone
    all        faiss + bm25 + graph + phrase + attribute + hydra, with the
               ranking pipeline enabled (like ``full``)

``temporal`` and ``second_pass`` are deliberately not modes: temporal only
re-weights an existing fused candidate list and second_pass runs inside Hydra.

Standalone ``graph`` / ``phrase`` / ``attribute`` are only *submitted* for
queries that carry the entities / phrases / subject+attribute they need.  A
query that does not trigger the worker retrieves nothing in that mode; check
``retrieval_submitted_sources`` in the per-query diagnostics.
"""

from __future__ import annotations

from typing import Iterable, List
import re

PRIMITIVE_WORKERS = ("faiss", "bm25", "graph", "phrase", "attribute")

# mode -> (WORKERS_TO_USE, RANKING_ENABLED)
EXTRA_MODES = {
    "graph": (["graph"], False),
    "phrase": (["phrase"], False),
    "attribute": (["attribute"], False),
    "hydra": (["hydra"], False),
    "all": ([*PRIMITIVE_WORKERS, "hydra"], True),
}
EXTRA_MODE_NAMES = tuple(EXTRA_MODES)

# Modes LoCoMo understands that the other two adapters define themselves.
# ``full`` follows LongMemEval's definition.
STANDARD_MODES = {
    "dense": (["faiss"], False),
    "bm25": (["bm25"], False),
    "raw": (["faiss", "bm25"], False),
    "fusion": (["fusion"], False),
    "full": ([*PRIMITIVE_WORKERS], True),
    "dual_pass": (["dual_pass"], False),
    "fts5_fusion": (["fts5_fusion"], False),
    "fts5_hydra": (["fts5_hydra"], False),
    "fts5_sparse": (["fts5_sparse"], False),   # pure SQLite FTS5: no dense, no graph, no fusion
}
ALL_MODE_NAMES = tuple(dict.fromkeys([*STANDARD_MODES, *EXTRA_MODES]))

# Workers whose retrieval depends on the numpy graph (Hydra variants have a
# graph head), and on the FAISS index / BM25 ranker being switched per scope.
GRAPH_WORKERS = frozenset({"graph", "hydra", "fts5_hydra", "dual_pass"})
FAISS_MODES = frozenset({
    "dense", "raw", "fusion", "full", "hydra", "all",
    "fts5_fusion", "fts5_hydra", "dual_pass",
})
BM25_MODES = frozenset({"bm25", "raw", "fusion", "full", "hydra", "all", "dual_pass"})


def workers_for_mode(mode: str, *, include_standard: bool = False) -> List[str]:
    table = {**(STANDARD_MODES if include_standard else {}), **EXTRA_MODES}
    if mode in table:
        return list(table[mode][0])
    if isinstance(mode, str) and mode.startswith("worker:"):
        worker = mode.partition(":")[2].strip()
        if re.fullmatch(r"[a-z][a-z0-9_]*", worker):
            if worker in {"temporal", "second_pass"}:
                raise ValueError(f"{worker} is not a standalone retrieval worker")
            return [worker]
    if isinstance(mode, str) and mode.startswith("workers:"):
        workers = [item.strip() for item in mode.partition(":")[2].split(",") if item.strip()]
        if workers and len(set(workers)) == len(workers) and all(
            re.fullmatch(r"[a-z][a-z0-9_]*", item) for item in workers
        ):
            non_standalone = set(workers).intersection({"temporal", "second_pass"})
            if non_standalone:
                raise ValueError(
                    "These are not standalone retrieval workers: "
                    + ", ".join(sorted(non_standalone))
                )
            return workers
    raise ValueError(f"Unknown retrieval mode: {mode}")


SPARSE_ONLY_WORKERS = frozenset({"bm25", "graph", "phrase", "attribute", "temporal", "fts5_sparse"})
FTS5_WORKERS = frozenset({"fts5_fusion", "fts5_hydra", "fts5_sparse"})
DENSE_WORKERS = frozenset({
    "faiss", "fusion", "hydra", "fts5_fusion", "fts5_hydra", "dual_pass",
})


def workers_for_selection(mode: str | None, *, include_standard: bool = True, settings=None) -> List[str]:
    """Resolve a CLI selection or the configured worker list."""
    if mode is None:
        return list(getattr(settings, "WORKERS_TO_USE", []) or []) if settings is not None else []
    return workers_for_mode(mode, include_standard=include_standard)


def mode_requires_dense(mode: str | None, *, include_standard: bool = False, settings=None) -> bool:
    try:
        workers = workers_for_selection(
            mode, include_standard=include_standard, settings=settings
        )
    except ValueError:
        return False
    return bool(set(workers).intersection(DENSE_WORKERS))


def mode_needs_faiss_index(mode: str | None, *, include_standard: bool = False, settings=None) -> bool:
    """Whether an adapter should load/build FAISS for this selection.

    Unknown extension workers are assumed to potentially consume the shared
    vector index. An explicit --skip-embedding can opt out in adapters that
    support it; known dense workers still reject that combination.
    """
    try:
        workers = workers_for_selection(
            mode, include_standard=include_standard, settings=settings
        )
    except ValueError:
        return False
    return bool(workers) and (
        bool(set(workers).intersection(DENSE_WORKERS))
        or not set(workers).issubset(SPARSE_ONLY_WORKERS)
    )


def mode_requires_bm25(mode: str | None, *, include_standard: bool = False, settings=None) -> bool:
    try:
        workers = workers_for_selection(
            mode, include_standard=include_standard, settings=settings
        )
    except ValueError:
        return False
    if "dual_pass" in workers:
        base = str(getattr(settings, "DUAL_PASS_BASE", "hydra")) if settings is not None else "hydra"
        if base in {"hydra", "fusion"}:
            return True
    return bool(set(workers).intersection({"bm25", "fusion", "hydra"}))


def mode_requires_fts5(mode: str | None, *, include_standard: bool = True, settings=None) -> bool:
    """Whether the selection needs the SQLite FTS5 index built at ingestion."""
    try:
        workers = workers_for_selection(mode, include_standard=include_standard, settings=settings)
    except ValueError:
        return False
    if set(workers).intersection(FTS5_WORKERS):
        return True
    if "dual_pass" in workers and settings is not None:
        return str(getattr(settings, "DUAL_PASS_BASE", "hydra")).startswith("fts5_")
    return False


def mode_requires_inverted_index(mode: str | None, *, include_standard: bool = False, settings=None) -> bool:
    try:
        workers = workers_for_selection(
            mode, include_standard=include_standard, settings=settings
        )
    except ValueError:
        return False
    return mode_requires_bm25(mode, include_standard=include_standard, settings=settings) or "phrase" in workers


def mode_is_sparse_only(mode: str | None, *, settings=None) -> bool:
    try:
        workers = workers_for_selection(mode, include_standard=True, settings=settings)
    except ValueError:
        return False
    return bool(workers) and set(workers).issubset(SPARSE_ONLY_WORKERS)


def apply_worker_prerequisites(settings, workers: Iterable[str] | None = None) -> None:
    """Enable only the built-in index prerequisites requested by this mode."""
    workers = set(workers if workers is not None else getattr(settings, "WORKERS_TO_USE", []) or [])
    base = str(getattr(settings, "DUAL_PASS_BASE", "hydra"))
    needs_bm25 = bool(workers.intersection({"bm25", "fusion", "hydra"})) or (
        "dual_pass" in workers and not base.startswith("fts5_")
    )
    needs_inverted = needs_bm25 or "phrase" in workers
    if hasattr(settings, "USE_BM25"):
        settings.USE_BM25 = needs_bm25
    if hasattr(settings, "USE_INVERTED_INDEX"):
        settings.USE_INVERTED_INDEX = needs_inverted
    if "phrase" in workers and hasattr(settings, "USE_PHRASE_SEARCH"):
        settings.USE_PHRASE_SEARCH = True


def apply_mode(settings, mode: str, *, include_standard: bool = False,
               keep_workers: Iterable[str] = ()) -> bool:
    """Apply a built-in mode or isolate one/many registered workers."""
    table = {**(STANDARD_MODES if include_standard else {}), **EXTRA_MODES}
    explicit = isinstance(mode, str) and mode.startswith(("worker:", "workers:"))
    if mode in table:
        workers, ranking = table[mode]
        workers = list(workers)
    elif explicit:
        workers = workers_for_mode(mode, include_standard=include_standard)
        ranking = False
    else:
        return False

    settings.WORKERS_TO_USE = list(dict.fromkeys([*workers, *(() if explicit else keep_workers)]))
    settings.RANKING_ENABLED = ranking
    apply_worker_prerequisites(settings, settings.WORKERS_TO_USE)
    if mode == "fusion" and hasattr(settings, "RRF_K"):
        settings.RRF_K = 10
    if mode == "fts5_fusion" and hasattr(settings, "RRF_K"):
        settings.RRF_K = 10
    return True


def needs_graph_refresh(workers: Iterable[str], dual_pass_base: str = "hydra") -> bool:
    selected = set(workers)
    if selected.intersection({"graph", "hydra", "fts5_hydra"}):
        return True
    if "dual_pass" in selected:
        return str(dual_pass_base) in {"hydra", "fts5_hydra"}
    return False


def refresh_graph(system, workers: Iterable[str], dual_pass_base: str = "hydra") -> bool:
    """Rebuild the numpy graph from the *active* scope's database.

    Must run after switching contract / conversation / question scope and
    before querying, otherwise graph-backed workers answer from the previous
    scope's graph.  Returns True when a rebuild happened.
    """
    if not needs_graph_refresh(workers, dual_pass_base=dual_pass_base):
        return False
    graph = getattr(system, "numpy_graph", None)
    if graph is None:
        return False
    graph.rebuild()
    # This is an explicit post-scope rebuild; the active DB is now the source
    # of truth, so the next query must not redundantly rebuild the same graph.
    if hasattr(graph, "_dirty"):
        graph._dirty = False
    return True
