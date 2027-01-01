"""
Query handling for MemorySystem.

V4 uses the scheduler's completion-policy system rather than a fixed
polling/quiet-period wait.

Retrieval policy:

- Require ALL submitted sources to complete.
- Apply a hard retrieval deadline as a safety ceiling.
- Workers still running after the policy finishes are not included in
  this query's result set.
"""

import sys
import time
from datetime import datetime, timezone

from cache.config import settings
from core.logger import debug, warn
from system._source_diagnostics import (
    annotate_candidates,
    build_source_diagnostics,
    candidate_ids,
    collect_source_timings,
    track_source_ranks,
)

from ranking.models import CandidateRecord
from system._response_builder import (
    build_response,
    build_diagnostics_v3,
)

from blackboard.scheduler import SourceCoveragePolicy
from routing.matrix import get_workers_for_type
from retrieval.profiles.context import get_active_query_profile

# ---- NEW IMPORT ----


# How many candidates to keep before expensive ranking.
RANKING_CANDIDATE_LIMIT = 200


def _ranking_candidate_limit():
    try:
        return max(1, int(getattr(
            settings,
            "RANKING_CANDIDATE_LIMIT",
            RANKING_CANDIDATE_LIMIT,
        )))
    except (TypeError, ValueError):
        return RANKING_CANDIDATE_LIMIT


# ---------------------------------------------------------------------------
# Helper: Sort candidates by retrieval score (skip ranking)
# ---------------------------------------------------------------------------

def _sort_candidates_by_retrieval_score(candidates):
    """
    Sort candidates using the score already present from the retriever/fusion.
    If base_score is not set, fall back to inverse distance.
    Also set final_score = base_score for response builder.
    """
    for c in candidates:
        retrieval_score = getattr(c, "retrieval_score", None)
        bm25_score = getattr(c, "bm25_score", 0.0) or 0.0

        if retrieval_score is None:
            retrieval_score = 0.0

        # Pydantic supplies base_score/retrieval_score defaults of zero, so
        # checking only for None prevented distance/BM25 fallback entirely.
        if retrieval_score <= 0.0 and bm25_score > 0.0:
            score = bm25_score
        elif retrieval_score > 0.0:
            score = retrieval_score
        elif (
            getattr(c, "graph_hit", False)
            and getattr(c, "distance", None) is not None
            and float(c.distance) > 0.0
        ):
            score = 1.0 / (1.0 + float(c.distance))
        elif getattr(c, "distance", None) is not None and getattr(c, "distance", 0.0) > 0.0:
            score = 1.0 / (1.0 + float(c.distance))
        else:
            score = 0.0

        c.base_score = float(score)
        c.final_score = float(score)
    candidates.sort(key=lambda c: c.final_score, reverse=True)
    return candidates

def _apply_cross_encoder_order(candidates):
    """Honor cross-encoder reranking after the general ranker completes."""
    scored = [
        candidate for candidate in candidates
        if "cross_encoder_score" in candidate.diagnostics
    ]
    if not scored:
        return candidates

    scored.sort(
        key=lambda candidate: float(candidate.diagnostics.get("cross_encoder_score", float("-inf"))),
        reverse=True,
    )
    scored_ids = {candidate.memory.id for candidate in scored}
    remaining = [candidate for candidate in candidates if candidate.memory.id not in scored_ids]
    for rank, candidate in enumerate(scored, start=1):
        candidate.diagnostics["cross_encoder_rank"] = rank
    return scored + remaining


def _set_source_map(source_map, memory_id, source, score, graph_hit=False):
    """Keep the strongest source's score semantics for each memory ID.

    A BM25/graph/phrase hit must not overwrite an available FAISS or Fusion
    score merely because its worker result was iterated later. BM25 is scored
    independently in RankingPipeline for every retained candidate.
    """
    priority = {
        "graph": 1,
        "attribute": 2,
        "phrase": 3,
        "bm25": 4,
        "faiss": 5,
        "fusion": 6,
    }
    current = source_map.get(memory_id)
    if current is None or priority.get(source, 0) >= priority.get(current[0], 0):
        source_map[memory_id] = (source, float(score or 0.0), bool(graph_hit))


class _OrderedIdSet(set):
    """A set that also remembers the order in which ids first arrived."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.order = list(super().__iter__())

    def add(self, item):
        if item not in self:
            self.order.append(item)
        super().add(item)


def _rank_ordered_ids(mem_ids, source_map):
    """
    Return candidate ids best-first: strongest retrieval source first
    (fusion > faiss > bm25 ...), arrival order (retrieval rank) within a
    source. Falls back to sorted ids if arrival order is unavailable.
    """
    order = getattr(mem_ids, "order", None)
    if order is None:
        return sorted(mem_ids)

    priority = {
        "graph": 1,
        "attribute": 2,
        "phrase": 3,
        "bm25": 4,
        "faiss": 5,
        "fusion": 6,
    }
    position = {mem_id: i for i, mem_id in enumerate(order)}

    return sorted(
        order,
        key=lambda m: (
            -priority.get((source_map.get(m) or ("",))[0], 0),
            position[m],
        ),
    )


def _merge_candidate_records(*candidate_groups):
    """Merge duplicate memory candidates without discarding retrieval signals."""
    merged = {}
    ordered = []

    for group in candidate_groups:
        for incoming in group:
            memory_id = incoming.memory.id
            existing = merged.get(memory_id)
            if existing is None:
                merged[memory_id] = incoming
                ordered.append(incoming)
                continue

            existing_score = float(existing.retrieval_score or 0.0)
            incoming_score = float(incoming.retrieval_score or 0.0)
            incoming_source = incoming.diagnostics.get("source")
            if incoming_source != "bm25" and incoming_score > existing_score:
                existing.retrieval_score = incoming_score
                existing.distance = incoming.distance
                if incoming.embedding is not None:
                    existing.embedding = incoming.embedding

            existing.bm25_score = max(
                float(existing.bm25_score or 0.0),
                float(incoming.bm25_score or 0.0),
            )
            existing.graph_hit = existing.graph_hit or incoming.graph_hit

            if existing.embedding is None and incoming.embedding is not None:
                existing.embedding = incoming.embedding

            for key, value in incoming.diagnostics.items():
                if key not in existing.diagnostics or existing.diagnostics[key] in (None, 0, ""):
                    existing.diagnostics[key] = value
                elif key == "retrieval_sources":
                    sources = set(existing.diagnostics.get(key, []))
                    sources.update(value if isinstance(value, (list, tuple, set)) else [value])
                    existing.diagnostics[key] = sorted(sources)

            sources = set(existing.diagnostics.get("retrieval_sources", []))
            for candidate_source in (existing.diagnostics.get("source"), incoming.diagnostics.get("source")):
                if candidate_source:
                    sources.add(candidate_source)
            if sources:
                existing.diagnostics["retrieval_sources"] = sorted(sources)

    return ordered


def _rrf_fuse_ranked(base_candidates, temporal_candidates):
    """
    Second-stage RRF fusion.

    base_candidates:
        Existing FAISS+BM25 Fusion results.

    temporal_candidates:
        TemporalWorker results.

    Returns:
        [(memory_id, rrf_score), ...]
    """
    if not base_candidates or not temporal_candidates:
        return []

    rrf_k = getattr(settings, "RRF_K", 60)

    if rrf_k < 0:
        rrf_k = 60

    base_rank = {
        int(mem_id): rank
        for rank, (mem_id, _) in enumerate(
            base_candidates,
            start=1,
        )
    }

    temporal_rank = {
        int(mem_id): rank
        for rank, (mem_id, _) in enumerate(
            temporal_candidates,
            start=1,
        )
    }

    all_ids = set(base_rank) | set(temporal_rank)

    scores = {}

    for mem_id in all_ids:
        score = 0.0

        rank = base_rank.get(mem_id)
        if rank is not None:
            score += 1.0 / (rank + rrf_k)

        rank = temporal_rank.get(mem_id)
        if rank is not None:
            score += 1.0 / (rank + rrf_k)

        scores[mem_id] = score

    return sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0]),
    )

# ---------------------------------------------------------------------------
# V4 retrieval completion policy
# ---------------------------------------------------------------------------

def _build_retrieval_policy(submitted_sources):
    """
    Build the completion policy for one retrieval pass.

    Policy:
        - Require ALL submitted sources to complete.
        - If only one source was submitted, that source is enough.
        - Do not finish early just because some sources are slow.
    """
    available_sources = set(submitted_sources)

    if not available_sources:
        return SourceCoveragePolicy(
            required_sources=set(),
            min_sources=1,
        )

    required_sources = set()

    # FAISS is mandatory when submitted
    if "faiss" in available_sources:
        required_sources.add("faiss")

    # Require ALL sources to complete
    min_sources = len(available_sources)

    return SourceCoveragePolicy(
        required_sources=required_sources,
        min_sources=min_sources,
    )


# ---------------------------------------------------------------------------
# Query entry point
# ---------------------------------------------------------------------------

def _report_retrieval_cutoff(execution, pending_sources, failed_sources, submitted_sources,
                             deadline_ms, waited_ms):
    """Say out loud when a query is answered without all of its retrieval sources.

    Returns the same facts for the recall diagnostics; ``{}`` when nothing was lost. Printed to
    stderr, so JSON output and the MCP stdio protocol on stdout stay clean.
    """
    timed_out = sorted(pending_sources) if execution.finish_reason == "deadline" else []
    failed = sorted(failed_sources)
    if not timed_out and not failed:
        return {}
    answered = sorted(set(submitted_sources) - set(timed_out) - set(failed))
    outcome = (f"only {', '.join(answered)} answered, results may be incomplete" if answered
               else "NO source answered, so this query has no retrieval results")
    lines = []
    if timed_out:
        lines.append(
            f"[WARN][RETRIEVAL] deadline hit after {waited_ms:.0f} ms (QUERY_RETRIEVAL_DEADLINE_MS={deadline_ms}): "
            f"{', '.join(timed_out)} did not finish; {outcome}. "
            f"Raise it with MEMORY_QUERY_RETRIEVAL_DEADLINE_MS or in config.toml; 0 disables the deadline.")
    if failed:
        errors = "; ".join(sorted({str(stats.get("error")) for stats in execution.task_stats.values()
                                   if stats.get("error")}))
        lines.append(f"[WARN][RETRIEVAL] {', '.join(failed)} failed; {outcome}." + (f" Error: {errors}" if errors else ""))
    print("\n".join(lines), file=sys.stderr, flush=True)
    cutoff = {"timed_out": timed_out, "failed": failed, "answered": answered,
              "deadline_ms": deadline_ms, "waited_ms": round(waited_ms, 1)}
    return cutoff


def handle_query(system, text):
    """
    Handle a query using the V4 blackboard path or V3 fallback.
    """

    overall_start = time.perf_counter()

    # ------------------------------------------------------------------
    # Query processing
    # ------------------------------------------------------------------

    t_query_process = time.perf_counter()

    query = system.query_processor.process(text)

    # Compose explicitly selected profiles with an optional context-local
    # per-query override (used by CUAD). Empty RETRIEVAL_PROFILES and no
    # query override preserve the original lexical query unchanged.
    weighted_phrases = []
    profile_sources = []
    selected_profiles = getattr(system, "retrieval_profiles", {}) or {}
    for profile_name, profile in selected_profiles.items():
        profile_sources.append(profile_name)
        for clause in profile.get("weighted_phrases", []):
            phrase = str(clause.get("phrase", "")).strip()
            phrase_tokens = system.query_processor.tokenize(phrase) if phrase else []
            if phrase_tokens:
                weighted_phrases.append({
                    "tokens": phrase_tokens,
                    "proximity": int(clause.get("proximity", 0)),
                    "boost": float(clause.get("boost", 1.0)),
                })
                query.tokens.extend(
                    token for token in phrase_tokens if token not in query.tokens
                )
        for term in profile.get("query_terms", []):
            term_tokens = system.query_processor.tokenize(str(term))
            query.tokens.extend(
                token for token in term_tokens if token not in query.tokens
            )

    query_profile = get_active_query_profile()
    if isinstance(query_profile, dict):
        profile_sources.append(str(query_profile.get("name", "query_override")))
        clauses = query_profile.get("keywords", query_profile.get("weighted_phrases", []))
        for clause in clauses:
            phrase = str(clause.get("phrase", "")).strip()
            phrase_tokens = system.query_processor.tokenize(phrase) if phrase else []
            if not phrase_tokens:
                continue
            weighted_phrases.append({
                "tokens": phrase_tokens,
                "proximity": int(clause.get("proximity", 0)),
                "boost": float(clause.get("boost", 1.0)),
            })
            query.tokens.extend(
                token for token in phrase_tokens if token not in query.tokens
            )

    if profile_sources:
        query.metadata["retrieval_profiles"] = profile_sources

    query_process_ms = (
        time.perf_counter() - t_query_process
    ) * 1000

    # ---- Query expansion ----
    if hasattr(system, 'query_expander') and system.query_expander:
        if getattr(settings, "USE_QUERY_EXPANSION", True):
            original_tokens = query.tokens.copy()
            expanded_tokens = system.query_expander.expand(original_tokens)
            if expanded_tokens != original_tokens:
                query.tokens = expanded_tokens
                query.metadata["original_tokens"] = original_tokens
                query.metadata["expanded_tokens"] = expanded_tokens
                query.metadata["expansion_applied"] = True
                debug(f"[QueryExpander] Expanded tokens: {original_tokens} -> {expanded_tokens}")

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------

    t0_embed = time.perf_counter()

    vec = system.embedder.embed(
        query.normalized_text
    )

    embedding_ms = (
        time.perf_counter() - t0_embed
    ) * 1000

    # ------------------------------------------------------------------
    # Query path selection
    # ------------------------------------------------------------------

    if system.use_blackboard and system.scheduler:
        return _handle_query_blackboard(
            system,
            query,
            vec,
            embedding_ms,
            overall_start,
            text,
            query_process_ms,
            weighted_phrases,
        )

    return _handle_query_v3_fallback(
        system,
        query,
        vec,
        embedding_ms,
        overall_start,
        text,
        query_process_ms,
    )


_warned_dropped_workers = set()


def _only_registered_workers(system, workers, memory_type_hint="general"):
    """
    Drop worker names that have no registered scheduler handler (e.g.
    "fusion" when USE_FUSION is off or BM25 is unavailable). If nothing
    requested is registered, fall back to the routing matrix list, then
    to whatever is registered, so a query never submits unknown workers.
    """
    scheduler = getattr(system, "scheduler", None)
    handlers = getattr(scheduler, "handlers", None)
    if not isinstance(handlers, dict) or not handlers:
        return list(workers)

    kept = []
    for worker in workers:
        # "fusion" is faiss+bm25 in one worker. Without BM25 it is not registered,
        # and dropping it must not take vector search with it.
        name = "faiss" if worker == "fusion" and worker not in handlers else worker
        if name in handlers and name not in kept:
            kept.append(name)
    if any(w not in handlers for w in workers):
        dropped = tuple(w for w in workers if w not in handlers)
        if dropped not in _warned_dropped_workers:
            _warned_dropped_workers.add(dropped)
            warn(f"[MemorySystem] Requested workers not registered, skipping: {list(dropped)}")
        debug(
            f"[MemorySystem] Skipping unregistered workers: "
            f"{[w for w in workers if w not in handlers]}"
        )
    if kept:
        return kept

    kept = [
        w for w in get_workers_for_type(memory_type_hint)
        if w in handlers
    ]
    if kept:
        return kept

    return [
        w for w in ("faiss", "bm25", "graph", "attribute")
        if w in handlers
    ]


# ---------------------------------------------------------------------------
# V4 blackboard query path
# ---------------------------------------------------------------------------

def _handle_query_blackboard(
    system,
    query,
    vec,
    embedding_ms,
    overall_start,
    text,
    query_process_ms,
    weighted_phrases=None,
):
    """
    V4 query path using blackboard workers and scheduler completion policy.

    Retrieval architecture:

        FAISS + BM25 -> Fusion #1
        Temporal     -> independent temporal rank

        Fusion #1 + Temporal -> Fusion #2

    Temporal is query-global and runs once alongside the first-stage
    retrieval workers. Non-temporal queries pass through the existing
    Fusion result unchanged.
    """

    # ------------------------------------------------------------------
    # Retrieval diagnostics initialized up front.
    # ------------------------------------------------------------------

    retrieval_cutoff = {}
    weighted_phrases = list(weighted_phrases or [])
    execution = None
    scheduler_wait_ms = 0.0

    submitted_sources = set()
    completed_sources = set()
    pending_sources = set()
    failed_sources = set()

    task_source_map = {}

    # Defaults so source diagnostics work on every path (including the
    # relevance-pool shortcut, which submits no retrieval tasks).
    source_rank_maps = {}
    worker_diagnostics = {}
    fuser_used = None

    # ------------------------------------------------------------------
    # Retrieval boundary
    # ------------------------------------------------------------------

    t0_retrieval = time.perf_counter()
    query_reference_time = datetime.now(timezone.utc).isoformat()

    # ------------------------------------------------------------------
    # Step 1: Routing
    # ------------------------------------------------------------------

    # QueryProcessor no longer sets memory_type_hint, so infer it here via
    # the router (only when the caller did not supply one).
    if (
        not query.metadata.get("memory_type_hint")
        and getattr(settings, "USE_ROUTING", True)
        and getattr(settings, "USE_TYPE_DETECTION", True)
        and getattr(system, "router", None)
    ):
        try:
            _attr = query.metadata.get("attribute")
            _detected_type, _detected_conf = (
                system.router.get_matching_type(
                    query.text,
                    list(query.entities or []),
                    [_attr] if _attr else None,
                )
            )
            query.metadata["memory_type_hint"] = _detected_type
            debug(
                f"[MemorySystem] Detected type "
                f"'{_detected_type}' "
                f"(confidence={_detected_conf:.3f})"
            )
        except Exception as e:
            debug(f"[MemorySystem] type detection failed: {e}")

    memory_type_hint = query.metadata.get(
        "memory_type_hint",
        "general",
    )

    # ---- Plugin hook: pre-routing ----
    if system.plugin_manager:
        try:
            system.plugin_manager.memoria_routing_pre(
                query=query,
                memory_type_hint=memory_type_hint,
            )
        except Exception as e:
            debug(f"[Plugin] routing_pre error: {e}")

    if (
        getattr(settings, "USE_ROUTING", True)
        and hasattr(system, "router")
        and system.router
    ):
        route = system.router.route(memory_type_hint)

        # ---- USE FUSION-AWARE WORKER LIST ----
        workers_to_use = system.router.resolve_workers(
            memory_type_hint,
            configured_workers=getattr(settings, "WORKERS_TO_USE", None),
        )
        workers_to_use = _only_registered_workers(
            system,
            workers_to_use,
            memory_type_hint,
        )

        graph_depth = route.get(
            "graph_depth",
            getattr(settings, "GRAPH_DEPTH", 2),
        )
        signals = route.get("signals", {})
        pool = route.get("pool", "memories")
        fallback_pools = route.get("fallback_pools", [])

        debug(
            f"[MemorySystem] Routing: "
            f"type='{memory_type_hint}', "
            f"workers={workers_to_use}, "
            f"depth={graph_depth}"
        )

    else:
        # ---- FALLBACK: use general fusion-aware workers ----
        router = getattr(system, "router", None)
        workers_to_use = (
            router.resolve_workers("general")
            if router
            else list(get_workers_for_type("general"))
        )
        # Preserve the historical general-route workers while still honoring
        # explicitly selected new-style plugins when routing is disabled.
        for plugin_name in getattr(system, "worker_plugins", {}):
            if plugin_name in getattr(settings, "WORKERS_TO_USE", []) and plugin_name not in workers_to_use:
                workers_to_use.append(plugin_name)
        workers_to_use = _only_registered_workers(
            system,
            workers_to_use,
            "general",
        )
        graph_depth = getattr(
            settings,
            "GRAPH_DEPTH",
            2,
        )
        signals = {}
        pool = "memories"
        fallback_pools = []

    # Keep this available for future routing diagnostics without changing
    # current behavior.
    _ = fallback_pools

    # ---- Plugin hook: post-routing ----
    if system.plugin_manager:
        try:
            route_info = {
                "workers": workers_to_use,
                "graph_depth": graph_depth,
                "signals": signals,
                "pool": pool,
                "fallback_pools": fallback_pools,
            }

            system.plugin_manager.memoria_routing_post(
                route=route_info,
            )
        except Exception as e:
            debug(f"[Plugin] routing_post error: {e}")

    # ------------------------------------------------------------------
    # Step 2: Relevance pool
    # ------------------------------------------------------------------

    relevance_candidates = []

    if (
        memory_type_hint != "general"
        and hasattr(
            system,
            "relevance_manager",
        )
    ):
        relevance_ids = (
            system.relevance_manager
            .get_top_relevant_by_type(
                memory_type_hint,
                limit=settings.TOP_K,
            )
        )

        if relevance_ids:
            rows = system.db.fetch_many(
                relevance_ids
            )

            for mem_id, row in rows.items():
                if row:
                    memory = (
                        system.retrieval
                        ._build_memory_record(row)
                    )

                    embedding = system.embedding_cache.get(mem_id)
                    if embedding is None:  # arrays have no truth value
                        embedding = system.vector_store.fetch(mem_id)

                    relevance_candidates.append(
                        CandidateRecord(
                            memory=memory,
                            distance=0.0,
                            embedding=embedding,
                            graph_hit=False,
                        )
                    )

            debug(
                f"[MemorySystem] Relevance pool "
                f"returned {len(relevance_candidates)} candidates"
            )

        else:
            if pool != "memories":
                type_rows = (
                    system.db.fetch_many_by_type(
                        memory_type_hint,
                        limit=settings.TOP_K,
                    )
                )
            else:
                # Prefer the relevance-ordered active pool; only fall back
                # to the first TOP_K ids when no relevance data exists.
                fallback_ids = []
                relevance_manager = getattr(
                    system,
                    "relevance_manager",
                    None,
                )
                if relevance_manager is not None:
                    try:
                        fallback_ids = list(
                            relevance_manager.get_top_relevant(
                                limit=settings.TOP_K,
                            )
                        )
                    except Exception as e:
                        debug(
                            f"[MemorySystem] relevance fallback "
                            f"unavailable: {e}"
                        )

                if not fallback_ids:
                    fallback_ids = list(
                        range(
                            1,
                            settings.TOP_K + 1,
                        )
                    )

                type_rows = system.db.fetch_many(
                    fallback_ids
                )

            # fetch_many returns {id: row}; fetch_many_by_type returns [row]
            if isinstance(type_rows, dict):
                type_rows = list(type_rows.values())

            for row in type_rows:
                if row:
                    memory = (
                        system.retrieval
                        ._build_memory_record(row)
                    )

                    embedding = system.embedding_cache.get(row["id"])
                    if embedding is None:  # arrays have no truth value
                        embedding = system.vector_store.fetch(row["id"])

                    relevance_candidates.append(
                        CandidateRecord(
                            memory=memory,
                            distance=0.0,
                            embedding=embedding,
                            graph_hit=False,
                        )
                    )

            debug(
                f"[MemorySystem] Type table fallback "
                f"returned {len(relevance_candidates)} candidates"
            )

    # ------------------------------------------------------------------
    # Step 3: Relevance pool can satisfy query by itself
    # ------------------------------------------------------------------

    if (
        len(relevance_candidates) >= settings.TOP_K
        and not getattr(settings, "USE_TEMPORAL_WORKER", False)
    ):
        candidates = relevance_candidates

        debug(
            "[MemorySystem] Using relevance pool only "
            "(skipping workers)"
        )

        # No workers were submitted, so skip scheduler hooks.
        # We still call pre/post retrieval hooks to allow plugins to
        # modify candidates.

        # ---- Plugin hook: pre-retrieval (with empty list) ----
        if system.plugin_manager:
            try:
                system.plugin_manager.memoria_retrieval_pre(
                    query=query,
                    candidates=[],
                )
            except Exception as e:
                debug(f"[Plugin] retrieval_pre error: {e}")

        # ---- Plugin hook: post-retrieval ----
        if system.plugin_manager:
            try:
                system.plugin_manager.memoria_retrieval_post(
                    query=query,
                    candidates=candidates,
                    results=candidates,
                )
            except Exception as e:
                debug(f"[Plugin] retrieval_post error: {e}")

    else:
        # --------------------------------------------------------------
        # Step 4: Determine shards
        # --------------------------------------------------------------

        use_sharding = getattr(
            settings,
            "USE_SHARDING",
            False,
        )

        if (
            use_sharding
            and hasattr(
                system,
                "shard_manager",
            )
        ):
            shards = (
                system.shard_manager.get_shards_for_query(
                    query,
                    memory_type_hint,
                )
            )

            num_shards = len(shards)

            debug(
                f"[MemorySystem] Using type sharding: "
                f"{num_shards} shard(s) "
                f"for type '{memory_type_hint}'"
            )

        else:
            shards = [0]
            num_shards = 1

        # --------------------------------------------------------------
        # Step 5: Submit retrieval tasks
        # --------------------------------------------------------------

        task_ids = []

        # First-stage Fusion results and independent Temporal results.
        fusion_candidates = []
        temporal_candidates = []
        temporal_active = False
        final_fusion_ids = []

        top_k_per_shard = getattr(
            settings,
            "TOP_K_PER_SHARD",
            300,
        )

        graph_limit_per_shard = (
            settings.GRAPH_TOP_K // num_shards
            if num_shards > 1
            else settings.GRAPH_TOP_K
        )

        phrases = query.metadata.get(
            "phrases",
            [],
        )

        subject = query.metadata.get(
            "subject"
        )

        attribute = query.metadata.get(
            "attribute"
        )

        for shard_id in shards:

            # ----------------------------------------------------------
            # FAISS
            # ----------------------------------------------------------

            if "faiss" in workers_to_use:
                task_id = system.scheduler.submit(
                    "faiss",
                    {
                        "vector": vec,
                        "top_k": top_k_per_shard,
                        "shard_id": shard_id,
                        "num_shards": num_shards,
                    },
                )

                task_ids.append(task_id)
                task_source_map[task_id] = "faiss"
                submitted_sources.add("faiss")

            # ----------------------------------------------------------
            # BM25
            # ----------------------------------------------------------

            if (
                system.bm25_ranker
                and "bm25" in workers_to_use
            ):
                task_id = system.scheduler.submit(
                    "bm25",
                    {
                        "tokens": query.tokens,
                        "weighted_phrases": weighted_phrases,
                        "limit": top_k_per_shard,
                        "shard_id": shard_id,
                        "num_shards": num_shards,
                    },
                )

                task_ids.append(task_id)
                task_source_map[task_id] = "bm25"
                submitted_sources.add("bm25")

            # ----------------------------------------------------------
            # Graph
            # ----------------------------------------------------------

            if (
                query.entities
                and "graph" in workers_to_use
            ):
                task_id = system.scheduler.submit(
                    "graph",
                    {
                        "entities": query.entities,
                        "limit": graph_limit_per_shard,
                        "shard_id": shard_id,
                        "num_shards": num_shards,
                        "depth": graph_depth,
                    },
                )

                task_ids.append(task_id)
                task_source_map[task_id] = "graph"
                submitted_sources.add("graph")

            # ----------------------------------------------------------
            # Phrase
            # ----------------------------------------------------------

            if (
                phrases
                and system.inverted_index
                and "phrase" in workers_to_use
            ):
                task_id = system.scheduler.submit(
                    "phrase",
                    {
                        "phrases": phrases,
                        "limit": 100 // num_shards,
                        "shard_id": shard_id,
                        "num_shards": num_shards,
                    },
                )

                task_ids.append(task_id)
                task_source_map[task_id] = "phrase"
                submitted_sources.add("phrase")

            # ----------------------------------------------------------
            # Attribute
            # ----------------------------------------------------------

            if (
                subject
                and attribute
                and "attribute" in workers_to_use
            ):
                task_id = system.scheduler.submit(
                    "attribute",
                    {
                        "subject": subject,
                        "attribute": attribute,
                        "shard_id": shard_id,
                        "num_shards": num_shards,
                    },
                )

                task_ids.append(task_id)
                task_source_map[task_id] = "attribute"
                submitted_sources.add("attribute")

            # ----------------------------------------------------------
            # First-stage Fusion
            # ----------------------------------------------------------

            if "fusion" in workers_to_use and "hydra" not in workers_to_use:
                task_id = system.scheduler.submit(
                    "fusion",
                    {
                        "vector": vec,
                        "tokens": query.tokens,
                        "weighted_phrases": weighted_phrases,
                        "top_k": top_k_per_shard,
                        "shard_id": shard_id,
                        "num_shards": num_shards,
                    },
                )

                task_ids.append(task_id)
                task_source_map[task_id] = "fusion"
                submitted_sources.add("fusion")

            # ----------------------------------------------------------
            # Hydra early fusion (supersedes "fusion" when listed)
            # ----------------------------------------------------------

            if "hydra" in workers_to_use:
                task_id = system.scheduler.submit(
                    "hydra",
                    {
                        "vector": vec,
                        "tokens": query.tokens,
                        "top_k": top_k_per_shard,
                        "entities": query.entities,
                        "depth": graph_depth,
                        "graph_limit": graph_limit_per_shard,
                        "shard_id": shard_id,
                        "num_shards": num_shards,
                    },
                )

                task_ids.append(task_id)
                task_source_map[task_id] = "hydra"
                submitted_sources.add("hydra")

            # New-style workers use one generic dispatch path. Existing
            # workers above intentionally remain hardwired for compatibility.
            plugin_context = {
                "api_version": 1,
                "query": query,
                "text": text,
                "tokens": list(query.tokens),
                "vector": vec,
                "entities": list(query.entities or []),
                "phrases": list(phrases or []),
                "subject": subject,
                "attribute": attribute,
                "memory_type": memory_type_hint,
                "weighted_phrases": list(weighted_phrases),
                "top_k": top_k_per_shard,
                "graph_depth": graph_depth,
                "graph_limit": graph_limit_per_shard,
                "shard_id": shard_id,
                "num_shards": num_shards,
            }
            for plugin_name in workers_to_use:
                plugin = getattr(system, "worker_plugins", {}).get(plugin_name)
                if plugin is None:
                    continue
                task_specs = plugin.build_tasks(plugin_context)
                if isinstance(task_specs, dict):
                    task_specs = [task_specs]
                for task_spec in task_specs or []:
                    if not isinstance(task_spec, dict) or not isinstance(
                        task_spec.get("payload"), dict
                    ):
                        raise TypeError(
                            f"Worker plugin '{plugin_name}' build_tasks() must return "
                            "task dictionaries containing a payload dictionary"
                        )
                    task_id = system.scheduler.submit(
                        plugin_name,
                        task_spec["payload"],
                        priority=int(task_spec.get("priority", 0)),
                    )
                    task_ids.append(task_id)
                    task_source_map[task_id] = plugin_name
                    submitted_sources.add(plugin_name)

        # --------------------------------------------------------------
        # Temporal
        #
        # Temporal is query-global, not shard-local.
        # Submit exactly once, alongside the first-stage retrieval.
        # --------------------------------------------------------------

        if getattr(
            settings,
            "USE_TEMPORAL_WORKER",
            False,
        ):
            task_id = system.scheduler.submit(
                "temporal",
                {
                    "query": text,
                    "tokens": query.tokens,
                    "top_k": top_k_per_shard * num_shards,
                    "reference_time": query_reference_time,
                },
            )

            task_ids.append(task_id)
            task_source_map[task_id] = "temporal"
            submitted_sources.add("temporal")

        debug(
            f"[Fusion] task_ids: {task_ids}"
        )

        debug(
            f"[Fusion] submitted_sources: "
            f"{submitted_sources}"
        )

        debug(
            f"[MemorySystem] Submitted retrieval sources: "
            f"{sorted(submitted_sources)}"
        )

        # ---- Plugin hook: pre-scheduler ----
        # Scheduler.execute() owns these hooks when it has a manager;
        # only call here if it does not, so hooks fire exactly once.
        if system.plugin_manager and not getattr(
            system.scheduler, "plugin_manager", None
        ):
            try:
                system.plugin_manager.memoria_scheduler_pre(
                    task_ids=task_ids,
                )
            except Exception as e:
                debug(f"[Plugin] scheduler_pre error: {e}")

        # --------------------------------------------------------------
        # Step 6: Execute retrieval according to policy
        # --------------------------------------------------------------

        policy = _build_retrieval_policy(
            submitted_sources
        )

        # Hard ceiling is a safety mechanism, NOT the normal completion
        # mechanism.
        retrieval_deadline_ms = getattr(
            settings,
            "QUERY_RETRIEVAL_DEADLINE_MS",
            125,
        )

        retrieval_deadline = (
            retrieval_deadline_ms / 1000.0
            if retrieval_deadline_ms and retrieval_deadline_ms > 0
            else None
        )

        t_wait = time.perf_counter()

        execution = system.scheduler.execute(
            task_ids,
            policy=policy,
            deadline=retrieval_deadline,
            cancel_pending=bool(
                getattr(settings, "QUERY_CANCEL_PENDING", False)
            ),
        )

        scheduler_wait_ms = (
            time.perf_counter() - t_wait
        ) * 1000

        debug(
            f"[MemorySystem] Retrieval policy="
            f"{execution.policy_name}, "
            f"reason={execution.finish_reason}, "
            f"completed="
            f"{len(execution.completed_ids)}/"
            f"{len(execution.task_ids)}, "
            f"pending="
            f"{len(execution.pending_ids)}, "
            f"wait={scheduler_wait_ms:.2f}ms"
        )

        # ---- Plugin hook: post-scheduler ----
        if system.plugin_manager and not getattr(
            system.scheduler, "plugin_manager", None
        ):
            try:
                system.plugin_manager.memoria_scheduler_post(
                    execution_result=execution,
                )
            except Exception as e:
                debug(f"[Plugin] scheduler_post error: {e}")

        # --------------------------------------------------------------
        # Source-level completion diagnostics
        # --------------------------------------------------------------

        completed_sources = {
            task_source_map[task_id]
            for task_id in execution.completed_ids
            if task_id in task_source_map
        }

        pending_sources = {
            task_source_map[task_id]
            for task_id in execution.pending_ids
            if task_id in task_source_map
        }

        failed_sources = {
            task_source_map[task_id]
            for task_id in execution.failed_ids
            if task_id in task_source_map
        }

        debug(
            f"[MemorySystem] Retrieval source state: "
            f"submitted={sorted(submitted_sources)}, "
            f"completed={sorted(completed_sources)}, "
            f"pending={sorted(pending_sources)}, "
            f"failed={sorted(failed_sources)}"
        )

        retrieval_cutoff = _report_retrieval_cutoff(
            execution,
            pending_sources,
            failed_sources,
            submitted_sources,
            retrieval_deadline_ms,
            scheduler_wait_ms,
        )

        # --------------------------------------------------------------
        # Step 7: Consume ONLY results completed by policy termination
        # --------------------------------------------------------------

        worker_results = execution.results

        mem_ids = _OrderedIdSet()
        source_map = {}

        # Per-source rank maps + worker diagnostics (source diagnostics).
        source_rank_maps = {}
        worker_diagnostics = {}
        fuser_used = None

        for result in worker_results:
            if not result:
                continue

            source = result.get("source")

            result_candidates = result.get(
                "candidates",
                [],
            )

            # Hydra is an early-fusion worker: downstream it is handled
            # exactly like the RRF fusion result.
            if source == "hydra":
                fuser_used = "hydra"
                worker_diagnostics["hydra"] = result.get("diagnostics") or {}
                track_source_ranks(source_rank_maps, "hydra", result_candidates)
                source = "fusion"
            elif source in ("fts5_fusion", "fts5_hydra", "dual_pass"):
                # FTS5 twins of fusion / hydra and the dual-pass cascade: same downstream treatment,
                # diagnostics kept under their own name.
                fuser_used = source
                worker_diagnostics[source] = result.get("diagnostics") or {}
                track_source_ranks(source_rank_maps, source, result_candidates)
                source = "fusion"
            elif source == "fusion":
                fuser_used = fuser_used or "fusion"
                worker_diagnostics["fusion"] = result.get("diagnostics") or {}
                track_source_ranks(source_rank_maps, "fusion", result_candidates)
            elif source == "temporal":
                if result.get("active", False):
                    track_source_ranks(source_rank_maps, "temporal", result_candidates)
                worker_diagnostics["temporal"] = result.get("diagnostics") or {}
            elif source:
                track_source_ranks(source_rank_maps, source, result_candidates)

            if source == "faiss":
                for mem_id, dist in result_candidates:
                    mem_ids.add(mem_id)

                    _set_source_map(source_map, mem_id, "faiss", dist, False)

            elif source == "bm25":
                for mem_id, score in result_candidates:
                    mem_ids.add(mem_id)

                    # Use raw BM25 score directly (higher is better).
                    _set_source_map(source_map, mem_id, "bm25", score, False)

            elif source == "graph":
                for mem_id in candidate_ids(result_candidates):
                    mem_ids.add(mem_id)

                    _set_source_map(source_map, mem_id, "graph", 0.0, True)

            elif source == "phrase":
                for mem_id, score in result_candidates:
                    mem_ids.add(mem_id)

                    _set_source_map(source_map, mem_id, "phrase", 0.0, False)

            elif source == "attribute":
                for mem_id, dist in result_candidates:
                    mem_ids.add(mem_id)

                    _set_source_map(source_map, mem_id, "attribute", dist, False)

            elif source == "fusion":
                for mem_id, score in result_candidates:
                    mem_id = int(mem_id)
                    score = float(score)

                    mem_ids.add(mem_id)

                    fusion_candidates.append(
                        (mem_id, score)
                    )

                    _set_source_map(source_map, mem_id, "fusion", score, False)

            elif source == "temporal":
                temporal_active = bool(
                    result.get("active", False)
                )

                if temporal_active:
                    for mem_id, score in result_candidates:
                        mem_id = int(mem_id)
                        score = float(score)

                        mem_ids.add(mem_id)

                        temporal_candidates.append(
                            (mem_id, score)
                        )

            elif source:
                # Extension workers return (memory_id, score) pairs. Scores
                # must be finite and higher-is-better; raw score semantics are
                # retained as the candidate's retrieval/base score.
                for mem_id, score in result_candidates:
                    mem_id = int(mem_id)
                    score = float(score)
                    if not (score == score and abs(score) != float("inf")):
                        continue
                    mem_ids.add(mem_id)
                    source_map[mem_id] = (source, score, False)

        # --------------------------------------------------------------
        # Step 7b: Second-stage Fusion
        #
        # Existing Fusion already performs:
        #
        #     FAISS + BM25 -> Fusion #1
        #
        # Temporal is independently ranked:
        #
        #     query -> Temporal
        #
        # Then:
        #
        #     Fusion #1 + Temporal -> Fusion #2
        #
        # Non-temporal queries leave the existing Fusion ordering
        # completely untouched.
        # --------------------------------------------------------------

        if (
            temporal_active
            and fusion_candidates
            and temporal_candidates
        ):
            final_fusion = _rrf_fuse_ranked(
                fusion_candidates,
                temporal_candidates,
            )

            final_fusion_ids = [
                mem_id
                for mem_id, _ in final_fusion
            ]

            for mem_id, score in final_fusion:
                mem_ids.add(mem_id)

                _set_source_map(source_map, mem_id, "fusion", score, False)

            debug(
                f"[TemporalFusion] "
                f"base={len(fusion_candidates)}, "
                f"temporal={len(temporal_candidates)}, "
                f"final={len(final_fusion)}"
            )

        elif temporal_active:
            debug(
                "[TemporalFusion] Temporal active but "
                "base Fusion or temporal candidates were unavailable"
            )

        # ---- Plugin hook: pre-retrieval ----
        if system.plugin_manager:
            try:
                system.plugin_manager.memoria_retrieval_pre(
                    query=query,
                    candidates=list(mem_ids),
                )
            except Exception as e:
                debug(f"[Plugin] retrieval_pre error: {e}")

        # --------------------------------------------------------------
        # Step 8: Cap candidates BEFORE DB fetch
        # --------------------------------------------------------------

        if final_fusion_ids:
            seen_ids = set(final_fusion_ids)

            mem_id_list = (
                final_fusion_ids
                + [
                    mem_id
                    for mem_id in sorted(mem_ids)
                    if mem_id not in seen_ids
                ]
            )
        else:
            mem_id_list = sorted(mem_ids)

        original_count = len(mem_id_list)

        candidate_limit = _ranking_candidate_limit()
        if len(mem_id_list) > candidate_limit:
            # Keep the best-ranked candidates, not the lowest ids.
            ranked_ids = _rank_ordered_ids(mem_ids, source_map)

            if final_fusion_ids:
                seen_ids = set(final_fusion_ids)
                mem_id_list = (
                    list(final_fusion_ids)
                    + [
                        mem_id
                        for mem_id in ranked_ids
                        if mem_id not in seen_ids
                    ]
                )[:candidate_limit]
            else:
                mem_id_list = sorted(
                    ranked_ids[:candidate_limit]
                )

            debug(
                f"[MemorySystem] Capped mem_ids "
                f"from {original_count} "
                f"to {len(mem_id_list)} "
                f"before DB fetch",
                category="system",
            )

        # --------------------------------------------------------------
        # Database fetch
        # --------------------------------------------------------------

        t_db = time.perf_counter()

        rows = system.db.fetch_many(
            mem_id_list
        )

        database_ms = (
            time.perf_counter() - t_db
        ) * 1000

        # --------------------------------------------------------------
        # Candidate construction
        # --------------------------------------------------------------

        worker_candidates = []

        for mem_id in mem_id_list:
            row = rows.get(mem_id)

            if row is None:
                continue

            source, dist, graph_hit = source_map.get(
                mem_id,
                (
                    None,
                    0.0,
                    False,
                ),
            )

            memory = (
                system.retrieval
                ._build_memory_record(row)
            )

            embedding = system.embedding_cache.get(mem_id)
            if embedding is None:  # arrays have no truth value
                embedding = system.vector_store.fetch(mem_id)

            # Create candidate.
            candidate = CandidateRecord(
                memory=memory,
                distance=dist,
                embedding=embedding,
                graph_hit=graph_hit,
            )
            if source:
                candidate.diagnostics["source"] = source
                candidate.diagnostics["retrieval_sources"] = [source]

            if source == "fusion":
                candidate.retrieval_score = (
                    dist
                    if dist is not None
                    else 0.0
                )
                candidate.base_score = (
                    candidate.retrieval_score
                )

            elif source == "faiss":
                candidate.retrieval_score = (
                    1.0 / (1.0 + dist)
                    if dist is not None
                    else 0.0
                )
                candidate.base_score = (
                    candidate.retrieval_score
                )

            elif source == "bm25":
                candidate.bm25_score = (
                    dist
                    if dist is not None
                    else 0.0
                )
                candidate.diagnostics["bm25_raw_score"] = candidate.bm25_score
                candidate.retrieval_score = candidate.bm25_score
                candidate.base_score = candidate.bm25_score

            elif source not in (None, "graph", "phrase", "attribute"):
                candidate.retrieval_score = float(dist or 0.0)
                candidate.base_score = candidate.retrieval_score

            else:
                candidate.retrieval_score = 0.0
                candidate.base_score = 0.0

            worker_candidates.append(candidate)

        # --------------------------------------------------------------
        # Step 9: Merge candidates
        # --------------------------------------------------------------

        candidates = _merge_candidate_records(
            relevance_candidates,
            worker_candidates,
        )

        debug(
            f"[MemorySystem] Total candidates "
            f"for ranking: {len(candidates)} "
            f"(relevance: "
            f"{len(relevance_candidates)}, "
            f"workers: {len(worker_candidates)})"
        )

        # ---- Plugin hook: post-retrieval ----
        if system.plugin_manager:
            try:
                system.plugin_manager.memoria_retrieval_post(
                    query=query,
                    candidates=candidates,
                    results=candidates,
                )
            except Exception as e:
                debug(f"[Plugin] retrieval_post error: {e}")

    # ==================================================================
    # CROSS-ENCODER RERANKER (optional, configurable)
    # ==================================================================
    if (
        getattr(settings, "USE_CROSS_ENCODER", False)
        and len(candidates) > 1
    ):
        candidates = _sort_candidates_by_retrieval_score(candidates)
        try:
            from sentence_transformers import CrossEncoder
            import os

            ce_path = getattr(
                settings,
                "CROSS_ENCODER_MODEL_PATH",
                "memory/models/cross-encoder",
            )

            top_k = getattr(
                settings,
                "CROSS_ENCODER_TOP_K",
                100,
            )

            # Load the model from local path.
            ce = CrossEncoder(ce_path)

            top_candidates = candidates[:top_k]

            pairs = [
                [query.text, c.memory.text]
                for c in top_candidates
            ]

            ce_scores = ce.predict(pairs)

            for c, score in zip(
                top_candidates,
                ce_scores,
            ):
                c.diagnostics["cross_encoder_score"] = float(score)
                c.base_score = float(score)
                c.final_score = float(score)

            # Re-sort the top candidates by CE score.
            top_candidates.sort(
                key=lambda c: c.base_score,
                reverse=True,
            )

            # Merge back: top candidates first, then the rest.
            candidates = (
                top_candidates
                + candidates[top_k:]
            )

            debug(
                f"[Cross-Encoder] "
                f"Reranked {len(top_candidates)} candidates"
            )

        except ImportError:
            debug(
                "[Cross-Encoder] "
                "sentence_transformers not installed. Skipping."
            )

        except Exception as e:
            debug(
                f"[Cross-Encoder] Error: {e}. Skipping."
            )

    # ------------------------------------------------------------------
    # Step 10: Pass routing signals
    # ------------------------------------------------------------------

    if signals:
        query.metadata["routing_signals"] = signals
        query.metadata["routing_pool"] = pool

    # ------------------------------------------------------------------
    # Step 11: Type filtering
    # ------------------------------------------------------------------

    if (
        memory_type_hint
        and memory_type_hint != "general"
    ):
        filtered = [
            candidate
            for candidate in candidates
            if candidate.memory.memory_type
            == memory_type_hint
        ]

        if filtered:
            candidates = filtered

            debug(
                f"[MemorySystem] Final type filter: "
                f"{len(candidates)} candidates "
                f"of type '{memory_type_hint}'"
            )

        else:
            debug(
                f"[MemorySystem] No candidates "
                f"of type '{memory_type_hint}', "
                f"keeping all"
            )

    # ------------------------------------------------------------------
    # Retrieval timing boundary
    # ------------------------------------------------------------------

    retrieval_ms = (
        time.perf_counter() - t0_retrieval
    ) * 1000

    # ------------------------------------------------------------------
    # Ranking (TOGGLED)
    # ------------------------------------------------------------------

    t_rank = time.perf_counter()

    if getattr(
        settings,
        "RANKING_ENABLED",
        True,
    ):
        # Full ranking pipeline.
        results, ranking_diag = system.pipeline.run(
            query,
            candidates,
        )

    else:
        # Retrieval-only: use existing scores from retriever/fusion.
        results = _sort_candidates_by_retrieval_score(
            candidates
        )

        ranking_diag = {
            "ranking_skipped": True
        }

    results = _apply_cross_encoder_order(results)

    ranking_ms = (
        time.perf_counter() - t_rank
    ) * 1000

    # ------------------------------------------------------------------
    # Response
    # ------------------------------------------------------------------

    t_response = time.perf_counter()

    # Per-source diagnostics (timings + who placed the top hit).
    source_diagnostics = None

    if getattr(settings, "SOURCE_DIAGNOSTICS_ENABLED", True):
        try:
            diag_top_k = int(getattr(settings, "SOURCE_DIAGNOSTICS_TOP_K", 5))
            annotate_candidates(
                results,
                source_rank_maps,
                worker_diagnostics,
                top_k=diag_top_k,
            )
            source_diagnostics = build_source_diagnostics(
                rank_maps=source_rank_maps,
                timings=collect_source_timings(
                    system.scheduler, task_source_map
                ),
                results=results,
                worker_diagnostics=worker_diagnostics,
                top_k=diag_top_k,
                fuser_used=fuser_used,
            )
        except Exception as e:
            debug(f"[SourceDiagnostics] skipped: {e}")

    # Timings are read; release this query's scheduler/blackboard records so
    # a long-lived process does not retain every query's candidates forever.
    release_tasks = getattr(system.scheduler, "release_tasks", None)

    if release_tasks is not None:
        try:
            release_tasks(list(task_source_map))
        except Exception as e:
            debug(f"[Scheduler] task release skipped: {e}")

    response = build_response(
        results,
        limit=max(1, int(getattr(settings, "QUERY_RESULTS_LIMIT", 100))),
    )

    response_ms = (
        time.perf_counter() - t_response
    ) * 1000

    # ------------------------------------------------------------------
    # Feedback
    # ------------------------------------------------------------------

    t_feedback = time.perf_counter()

    system.query_history.record(
        text,
        response,
    )

    feedback_ms = (
        time.perf_counter() - t_feedback
    ) * 1000

    # ------------------------------------------------------------------
    # Auto-store
    # ------------------------------------------------------------------

    t_auto_store = time.perf_counter()
    auto_store_stored = 0

    if (
        hasattr(system, "auto_store")
        and system.auto_store
    ):
        if settings.AUTO_STORE_MEMORIES:
            auto_store_stored = (
                system.auto_store.process_results(
                    text,
                    response,
                    memory_type_hint or "chat",
                )
            )

    auto_store_ms = (
        time.perf_counter() - t_auto_store
    ) * 1000

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    total_query_ms = (
        time.perf_counter() - overall_start
    ) * 1000

    return {
        "results": response,
        "diagnostics": {
            "candidate_count": len(candidates),
            "returned_count": len(response),
            # Empty when every retrieval source finished.
            "retrieval_cutoff": retrieval_cutoff,

            # Precise timing boundaries.
            "query_process_ms": round(
                query_process_ms,
                3,
            ),
            "embedding_ms": round(
                embedding_ms,
                3,
            ),
            "retrieval_ms": round(
                retrieval_ms,
                3,
            ),
            "database_ms": round(
                database_ms,
                3,
            ),
            "ranking_ms": round(
                ranking_ms,
                3,
            ),
            "response_ms": round(
                response_ms,
                3,
            ),
            "feedback_ms": round(
                feedback_ms,
                3,
            ),
            "auto_store_ms": round(
                auto_store_ms,
                3,
            ),

            # Preserve the existing diagnostic name so existing
            # benchmark/reporting consumers do not break.
            "formatting_ms": round(
                response_ms,
                3,
            ),

            "total_query_ms": round(
                total_query_ms,
                3,
            ),

            # Existing ranking diagnostics.
            "before_mmr": ranking_diag.get(
                "before_mmr"
            ),
            "after_mmr": ranking_diag.get(
                "after_mmr"
            ),
            "mmr_changed": ranking_diag.get(
                "mmr_changed",
                False,
            ),
            "mmr_moves": ranking_diag.get(
                "mmr_moves",
                0,
            ),

            # Existing scheduler diagnostics.
            "retrieval_policy": (
                execution.policy_name
                if execution is not None
                else None
            ),
            "retrieval_finish_reason": (
                execution.finish_reason
                if execution is not None
                else None
            ),
            "retrieval_completed": (
                len(execution.completed_ids)
                if execution is not None
                else 0
            ),
            "retrieval_pending": (
                len(execution.pending_ids)
                if execution is not None
                else 0
            ),
            "retrieval_failed": (
                len(execution.failed_ids)
                if execution is not None
                else 0
            ),
            "retrieval_wait_ms": round(
                scheduler_wait_ms,
                3,
            ),

            # Source-level scheduler diagnostics.
            "retrieval_submitted_sources": sorted(
                submitted_sources
            ),
            "retrieval_completed_sources": sorted(
                completed_sources
            ),
            "retrieval_pending_sources": sorted(
                pending_sources
            ),
            "retrieval_failed_sources": sorted(
                failed_sources
            ),

            # Temporal diagnostics.
            "temporal_active": temporal_active,
            "temporal_candidate_count": len(
                temporal_candidates
            ),
            "temporal_fusion_applied": bool(
                temporal_active
                and fusion_candidates
                and temporal_candidates
            ),

            # Auto-store diagnostics.
            "auto_store_stored": auto_store_stored,

            # Indicate if ranking was skipped.
            "ranking_skipped": not getattr(
                settings,
                "RANKING_ENABLED",
                True,
            ),

            # Per-source timings + top-hit attribution (additive).
            **(
                {"source_diagnostics": source_diagnostics}
                if source_diagnostics is not None
                else {}
            ),
        },
    }

# ---------------------------------------------------------------------------
# V3 fallback
# ---------------------------------------------------------------------------

def _handle_query_v3_fallback(
    system,
    query,
    vec,
    embedding_ms,
    overall_start,
    text,
    query_process_ms,
):
    """
    V3 fallback path.

    Existing V3 diagnostics contract is preserved through
    build_diagnostics_v3(). Additional timing diagnostics are appended
    afterward rather than changing that function's signature.
    """

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    t0_retrieval = time.perf_counter()

    # Existing FAISS boundary.
    t0_faiss = time.perf_counter()

    ids, distances = system.vector_store.search(
        vec
    )

    faiss_ms = (
        time.perf_counter() - t0_faiss
    ) * 1000

    # Existing DB/retrieval boundary.
    t0_db = time.perf_counter()

    candidates = system.retrieval.retrieve(
        query,
        ids,
        distances,
    )

    database_ms = (
        time.perf_counter() - t0_db
    ) * 1000

    retrieval_ms = (
        time.perf_counter() - t0_retrieval
    ) * 1000

    # ------------------------------------------------------------------
    # Cap candidates before expensive ranking
    # ------------------------------------------------------------------

    original_count = len(candidates)

    candidate_limit = _ranking_candidate_limit()
    if len(candidates) > candidate_limit:
        candidates = candidates[:candidate_limit]

        debug(
            f"[MemorySystem] Capped candidates "
            f"from {original_count} "
            f"to {len(candidates)} "
            f"for ranking "
            f"(V3 fallback)",
            category="system",
        )

    debug(
        "passing to pipeline:",
        len(candidates),
    )

    # ------------------------------------------------------------------
    # Ranking (TOGGLED)
    # ------------------------------------------------------------------

    t0_rank = time.perf_counter()

    if getattr(settings, "RANKING_ENABLED", True):
        results, ranking_diag = system.pipeline.run(
            query,
            candidates,
        )
    else:
        # Retrieval-only: use existing scores from retriever
        results = _sort_candidates_by_retrieval_score(candidates)
        ranking_diag = {"ranking_skipped": True}

    results = _apply_cross_encoder_order(results)

    ranking_ms = (
        time.perf_counter() - t0_rank
    ) * 1000

    # ------------------------------------------------------------------
    # Response
    # ------------------------------------------------------------------

    t_response = time.perf_counter()

    response = build_response(
        results,
        limit=10,
    )

    response_ms = (
        time.perf_counter() - t_response
    ) * 1000

    # ------------------------------------------------------------------
    # Feedback
    # ------------------------------------------------------------------

    t_feedback = time.perf_counter()

    system.query_history.record(
        text,
        response,
    )

    

    feedback_ms = (
        time.perf_counter() - t_feedback
    ) * 1000

    # ------------------------------------------------------------------
    # Auto-store (V3 fallback)
    # ------------------------------------------------------------------

    t_auto_store = time.perf_counter()
    auto_store_stored = 0

    if hasattr(system, "auto_store") and system.auto_store:
        if settings.AUTO_STORE_MEMORIES:
            auto_store_stored = system.auto_store.process_results(
                text,
                response,
                "general"
            )

    auto_store_ms = (
        time.perf_counter() - t_auto_store
    ) * 1000

    # ------------------------------------------------------------------
    # Total
    # ------------------------------------------------------------------

    total_query_ms = (
        time.perf_counter() - overall_start
    ) * 1000

    diagnostics = build_diagnostics_v3(
        candidates,
        response,
        embedding_ms,
        faiss_ms,
        database_ms,
        ranking_ms,
        response_ms,
        total_query_ms,
    )

    # Preserve the V3 builder's existing contract while adding the
    # diagnostics needed by the benchmark.
    diagnostics.update(
        {
            "query_process_ms": round(
                query_process_ms,
                3,
            ),
            "embedding_ms": round(
                embedding_ms,
                3,
            ),
            "retrieval_ms": round(
                retrieval_ms,
                3,
            ),
            "database_ms": round(
                database_ms,
                3,
            ),
            "ranking_ms": round(
                ranking_ms,
                3,
            ),
            "response_ms": round(
                response_ms,
                3,
            ),
            "feedback_ms": round(
                feedback_ms,
                3,
            ),
            "auto_store_ms": round(
                auto_store_ms,
                3,
            ),

            # Preserve existing naming.
            "formatting_ms": round(
                response_ms,
                3,
            ),

            "total_query_ms": round(
                total_query_ms,
                3,
            ),

            # V3 has no scheduler/source completion state.
            "retrieval_policy": None,
            "retrieval_finish_reason": None,
            "retrieval_completed": 0,
            "retrieval_pending": 0,
            "retrieval_failed": 0,
            "retrieval_wait_ms": 0.0,

            "retrieval_submitted_sources": [
                "faiss",
            ],
            "retrieval_completed_sources": [
                "faiss",
            ],
            "retrieval_pending_sources": [],
            "retrieval_failed_sources": [],

            # Auto-store diagnostics.
            "auto_store_stored": auto_store_stored,

            # Indicate if ranking was skipped
            "ranking_skipped": not getattr(settings, "RANKING_ENABLED", True),
        }
    )

    return {
        "results": response,
        "diagnostics": diagnostics,
    }
