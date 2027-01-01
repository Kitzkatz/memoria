
"""
MemorySystem initialization logic.
All the messy dependency setup, extracted from __init__.
"""

import numpy as np

from cache.config import settings
from core.logger import debug, error
from ingestion.text_policy import reembed_rows

from memory.feedback import FeedbackLoop
from memory.query_history import QueryHistory
from memory.memory_pruner import MemoryPruner
from memory.relevance_manager import RelevanceManager

from ingestion.memory_extractor import MemoryExtractor
from ingestion.code_worker import CodeWorker
from ingestion.pdf_worker import PDFWorker

from ranking.importance_scorer import ImportanceScorer
from ranking.attribute_map import ATTRIBUTE_MAP
from ranking.ranking_pipeline import RankingPipeline
from ranking.bm25_ranker import BM25
from ranking.tfidf import TFIDF

from retrieval.retrieval_engine import RetrievalEngine
from retrieval.query_processor import QueryProcessor
from retrieval.shard_manager import ShardManager
from retrieval.inverted_index import InvertedIndex
from retrieval.query_expander import QueryExpander
from retrieval.profiles import load_profiles

from graph.search import GraphSearch
from graph.edge_store import EdgeStore
from graph.numpy_graph import NumpyGraph
from graph.entity_resolver import EntityResolver
from graph.relationship_builder import RelationshipBuilder
from system.auto_store import AutoStore

from cache.embedding_cache import EmbeddingCache

from blackboard.consolidator import Consolidator
from blackboard.core import Blackboard
from blackboard.scheduler import Scheduler
from blackboard.worker_plugins import load_worker_plugins
from blackboard.workers import (
    FAISSWorker,
    BM25Worker,
    GraphWorker,
    PhraseWorker,
    AttributeWorker,
    FusionWorker,
)

from blackboard.temporal import (
    TemporalWorker,
    TemporalIndex,
)
from blackboard.hydra import HydraFusionWorker, SecondPassWorker

from routing import Router


def initialize_components(system, db, vector_store, embedder, entity_store, llm=None):
    """
    Initialize all components for the MemorySystem.
    Attaches them directly to the system instance.
    """

    # ---- Core components ----
    system.attribute_map = ATTRIBUTE_MAP

    system.extractor = MemoryExtractor(
        llm,
        plugin_manager=getattr(system, "plugin_manager", None),
    )

    system.scorer = ImportanceScorer()
    system.embedding_cache = EmbeddingCache()

    # A corrupt/incompatible FAISS file was replaced by an empty index in
    # VectorStore._load(); repopulate it from the DB and embedding cache.
    if getattr(vector_store, "needs_rebuild", False):
        try:
            vector_store.rebuild_from_db(db, system.embedding_cache)
            vector_store.needs_rebuild = False
        except Exception as e:
            error(f"[FAISS] automatic rebuild from cached vectors failed: {e}")

            # Cached vectors are missing or the wrong dimension (e.g. the
            # embedding model changed): re-embed from the DB instead.
            if not getattr(embedder, "skip", False) and hasattr(vector_store, "replace_all"):
                try:
                    (
                        ids, vectors, chunk_vectors, cache_ids, cache_vectors,
                    ) = reembed_rows(embedder, db.fetch_all())
                    if chunk_vectors:
                        vector_store.replace_all(
                            ids, vectors, chunk_vectors=chunk_vectors
                        )
                    else:
                        vector_store.replace_all(ids, vectors)
                    system.embedding_cache.add_many(cache_ids, cache_vectors)
                    debug(f"[FAISS] re-embedded {len(ids)} memories after failed cache rebuild")
                except Exception as e2:
                    error(f"[FAISS] re-embed rebuild failed; index is incomplete "
                          f"(needs_rebuild stays set): {e2}")
            else:
                error("[FAISS] index is incomplete; run POST /maintenance/rebuild_index")

    system.query_processor = QueryProcessor()
    system.query_expander = QueryExpander()
    system.router = Router()
    system.retrieval_profiles = load_profiles(
        getattr(settings, "RETRIEVAL_PROFILES", [])
    )
    system.auto_store = AutoStore(system)

    debug(
        f"Router initialized with "
        f"{len(system.router.list_types())} memory types"
    )

    # ---- Graph components ----
    #
    # Graph storage uses canonical entity IDs for graph.source/target.
    # Keep the EntityStore available to every graph component so public
    # entity names can be resolved to those canonical IDs at the boundary.
    #
    system.entity_store = entity_store

    system.edge_store = EdgeStore(
        db,
        entity_store,
    )

    system.entity_resolver = EntityResolver(entity_store)

    system.relationship_builder = RelationshipBuilder(
        system.edge_store,
        system.entity_store,
    )

    # Build the NumPy graph before GraphSearch so GraphSearch can use
    # the canonical-ID graph as its fast path.
    system.numpy_graph = NumpyGraph(
        db,
        entity_store,
    )

    debug(
        f"Numpy graph built: "
        f"{len(system.numpy_graph.entities)} entities, "
        f"{np.count_nonzero(system.numpy_graph.adj_matrix)} edges"
    )

    system.graph_search = GraphSearch(
        system.edge_store,
        entity_store,
        system.numpy_graph,
    )

    system.retrieval = RetrievalEngine(
        db,
        vector_store,
        system.embedding_cache,
        system.graph_search,
    )

    # ---- Pruner ----
    system.pruner = MemoryPruner(
        db=db,
        vector_store=vector_store,
        embedding_cache=system.embedding_cache,
        threshold=getattr(settings, "PRUNE_THRESHOLD", 0.1),
        max_age_days=getattr(settings, "PRUNE_MAX_AGE_DAYS", 365),
        batch_size=getattr(settings, "PRUNE_BATCH_SIZE", 100),
        interval_seconds=getattr(settings, "PRUNE_INTERVAL_SECONDS", 3600),
        auto_start=getattr(settings, "PRUNE_AUTO_START", False),
    )

    system.pruner.system = system

    debug(
        f"MemoryPruner initialized "
        f"(threshold={system.pruner.threshold}, "
        f"max_age={system.pruner.max_age_days}d)"
    )

    # ---- PDF and Code workers ----
    system.pdf_worker = PDFWorker(system)
    system.code_worker = CodeWorker(system)

    # ---- Sharding ----
    system.shard_manager = ShardManager(
        num_shards=getattr(settings, "NUM_SHARDS", 5)
    )

    debug(
        f"Shard manager initialized: "
        f"{system.shard_manager.num_shards} shards (type-based)"
    )

    # ---- Relevance Manager ----
    system.relevance_manager = RelevanceManager(
        db,
        persist_path=getattr(settings, "RELEVANCE_PERSIST_PATH", "relevance_data.json"),
    )

    # ---- Feedback Loop ----
    system.feedback = FeedbackLoop(
        db,
        persist_path=getattr(
            settings,
            "FEEDBACK_PERSIST_PATH",
            "feedback_data.json",
        ),
        plugin_manager=getattr(system, "plugin_manager", None),
    )

    system.query_history = QueryHistory(
        max_history=getattr(
            settings,
            "QUERY_HISTORY_MAX",
            1000,
        ),
        persist_path=getattr(
            settings,
            "QUERY_HISTORY_PERSIST_PATH",
            "query_history.json",
        ),
    )

    # ---- TF/IDF ----
    system.tfidf = _build_tfidf(db)

    # ---- Blackboard ----
    _init_blackboard(
        system,
        db,
        vector_store,
    )

    # ---- Ranking Pipeline ----
    system.pipeline = RankingPipeline(
        attribute_map=ATTRIBUTE_MAP,
        db=db,
        bm25_ranker=system.bm25_ranker,
        tfidf_ranker=system.tfidf,
        numpy_graph=system.numpy_graph,
        feedback_loop=system.feedback,
        ranker=None,
        normalizer=None,
        booster=None,
        context_builder=None,
        mmr=None,
        finalizer=None,
        plugin_manager=getattr(system, "plugin_manager", None),
    )

    # ---- Propagate plugin manager to router and scheduler ----
    if hasattr(system, "plugin_manager") and system.plugin_manager:
        if hasattr(system, "router") and system.router:
            system.router.plugin_manager = system.plugin_manager

        if hasattr(system, "scheduler") and system.scheduler:
            system.scheduler.plugin_manager = system.plugin_manager


def _build_tfidf(db, per_type_limit: int = 5000, target=None):
    """Build a bounded, deterministic TF-IDF sample without loading the DB.

    A full fetch_all() here is catastrophic for large corpora (tens of millions of
    records). The per-type cap preserves useful corpus statistics while keeping
    startup memory bounded independently of total database size.
    """
    tfidf = target if target is not None else TFIDF()
    token_rows = []
    mem_types = (
        "general", "semantic", "episodic", "procedural", "code", "science", "relevance",
    )
    for mem_type in mem_types:
        try:
            token_rows.extend(
                row for row in db.fetch_many_by_type(mem_type, limit=per_type_limit)
                if row.get("tokens")
            )
        except Exception as exc:
            # General memories use the main table; old DB schemas may not have
            # every typed shadow table. Missing optional types are harmless.
            debug(f"[TF-IDF] Could not sample {mem_type} memories: {exc}")
    tfidf.build(
        [row["tokens"] for row in token_rows],
        doc_ids=[row["id"] for row in token_rows],
    )
    debug(f"TF/IDF built on {len(token_rows)} sampled memories")
    return tfidf


def _init_blackboard(system, db, vector_store):
    """Initialize blackboard, scheduler, and workers."""

    use_blackboard = getattr(
        settings,
        "USE_BLACKBOARD",
        False,
    )

    system.use_blackboard = use_blackboard
    system.bm25_ranker = None
    system.inverted_index = None
    system.temporal_index = None
    system.blackboard = None
    system.scheduler = None
    selected_workers = set(getattr(settings, "WORKERS_TO_USE", []) or [])
    dual_base = str(getattr(settings, "DUAL_PASS_BASE", "hydra"))
    needs_bm25 = bool(selected_workers.intersection({"bm25", "fusion", "hydra"})) or (
        "dual_pass" in selected_workers and not dual_base.startswith("fts5_")
    )
    if needs_bm25 and getattr(settings, "USE_BM25", False) and not getattr(settings, "USE_INVERTED_INDEX", False):
        raise RuntimeError("BM25 retrieval requires USE_INVERTED_INDEX=True for candidate generation; use an fts5_* mode for disk-resident sparse retrieval instead.")

    system.consolidator = Consolidator(
        db,
        vector_store,
        system.embedding_cache,
    )
    system.consolidator.system = system

    if not use_blackboard:
        legacy_names = {
            "faiss", "bm25", "graph", "phrase", "attribute", "fusion", "temporal"
        }
        selected_plugins = [
            name for name in getattr(settings, "WORKERS_TO_USE", [])
            if name not in legacy_names
        ]
        if selected_plugins:
            raise RuntimeError(
                "New retrieval worker plugins require USE_BLACKBOARD=True; "
                f"selected plugins: {selected_plugins}"
            )
        if getattr(settings, "CONSOLIDATE_AUTO", False):
            system.consolidator.start_auto()
        return

    blackboard = Blackboard()
    scheduler = Scheduler(blackboard)

    # ---- Build BM25 ----
    bm25_ranker = None

    if getattr(settings, "USE_BM25", False):
        bm25_ranker = BM25()

        if not getattr(settings, "DEFER_BM25_BUILD", False):
            indexed = bm25_ranker.build_from_memories(db.fetch_all())
            debug(
                f"BM25 built on "
                f"{indexed} memories"
            )
        else:
            debug("BM25 construction deferred to the adapter/cache loader")

    # ---- Build inverted index ----
    inverted_index = None

    if getattr(settings, "USE_INVERTED_INDEX", False):
        inverted_index = InvertedIndex(db)
        inverted_index.build()

    # ---- Create base workers ----
    faiss_worker = FAISSWorker(vector_store)

    bm25_worker = (
        BM25Worker(
            bm25_ranker,
            inverted_index,
        )
        if bm25_ranker
        else None
    )

    graph_worker = GraphWorker(
        system.numpy_graph,
    )

    attribute_worker = AttributeWorker(db)

    # ---- Register base workers ----
    scheduler.register_worker(
        "attribute",
        attribute_worker.process,
    )

    scheduler.register_worker(
        "faiss",
        faiss_worker.process,
    )

    if bm25_worker:
        scheduler.register_worker(
            "bm25",
            bm25_worker.process,
        )

    scheduler.register_worker(
        "graph",
        graph_worker.process,
    )

    # ---- Phrase worker ----
    if (
        getattr(settings, "USE_INVERTED_INDEX", False)
        and getattr(settings, "USE_PHRASE_SEARCH", True)
        and inverted_index
    ):
        phrase_worker = PhraseWorker(inverted_index)

        scheduler.register_worker(
            "phrase",
            phrase_worker.process,
        )

    # ---- Fusion worker ----
    use_fusion = getattr(
        settings,
        "USE_FUSION",
        False,
    )

    if use_fusion and bm25_worker:
        semantic_weight = getattr(
            settings,
            "FUSION_SEMANTIC_WEIGHT",
            0.5,
        )

        fusion_worker = FusionWorker(
            faiss_worker,
            bm25_worker,
            semantic_weight,
        )

        scheduler.register_worker(
            "fusion",
            fusion_worker.process,
        )

        debug(
            f"FusionWorker registered "
            f"(semantic_weight={semantic_weight})"
        )

    elif use_fusion:
        debug(
            "FusionWorker skipped: "
            "BM25 is not available"
        )

    # ---- Hydra early-fusion + second-pass workers ----
    # Always registered (cheap); only used when "hydra" / "second_pass"
    # appear in WORKERS_TO_USE or the task is submitted explicitly.
    second_pass_worker = SecondPassWorker(db)
    hydra_worker = HydraFusionWorker(
        faiss_worker,
        bm25_worker,
        graph_worker,
        second_pass_worker,
    )

    scheduler.register_worker("second_pass", second_pass_worker.process)
    scheduler.register_worker("hydra", hydra_worker.process)

    debug("HydraFusionWorker + SecondPassWorker registered")

    # ---- Temporal worker ----
    if getattr(settings, "USE_TEMPORAL_WORKER", False):
        temporal_index = TemporalIndex(db)
        temporal_count = temporal_index.build()
        system.temporal_index = temporal_index

        temporal_worker = TemporalWorker(
            temporal_index,
            db=db,
        )

        scheduler.register_worker(
            "temporal",
            temporal_worker.process,
        )

        debug(
            f"TemporalWorker registered "
            f"(indexed={temporal_count} memories)"
        )

    # ---- Load selected new-style worker plugins ----
    # Legacy workers above remain explicitly wired and untouched. Only names
    # selected in WORKERS_TO_USE that are not legacy handlers are imported.
    system.worker_plugins = load_worker_plugins(
        getattr(settings, "WORKERS_TO_USE", []),
        scheduler,
        system=system,
    )

    # ---- Attach blackboard components ----
    system.blackboard = blackboard
    system.scheduler = scheduler
    system.bm25_ranker = bm25_ranker
    system.inverted_index = inverted_index

    if getattr(settings, "CONSOLIDATE_AUTO", False):
        system.consolidator.start_auto()
