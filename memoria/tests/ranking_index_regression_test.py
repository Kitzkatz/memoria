"""Assertion-free regression checks for ranking and live lexical indexes."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace
import importlib.util
import math
import sys

# Make direct `python tests/ranking_index_regression_test.py` invocation work.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# The lightweight test environment may not have FAISS installed. Loading the
# MemoryRecord schema does not require the controller package, so bypass the
# eager memory/__init__.py imports only in that environment.
if importlib.util.find_spec("faiss") is None:
    memory_package = ModuleType("memory")
    memory_package.__path__ = [str(REPO_ROOT / "memory")]
    sys.modules.setdefault("memory", memory_package)

from blackboard.temporal import TemporalWorker
from blackboard.temporal_index import TemporalIndex
from blackboard.temporal_parser import TemporalParser
from cache.config import settings
from core.context_builder import ContextBuilder
from memory.models import MemoryRecord
from ranking.bm25_ranker import BM25
from ranking.models import CandidateRecord
from ranking.memory_ranker import MemoryRanker
from ranking.mmr_reranker import MMRReranker
from ranking.ranking_pipeline import RankingPipeline
from ranking.score_finalizer import ScoreFinalizer
from ranking.score_normalizer import ScoreNormalizer
from retrieval.inverted_index import InvertedIndex
from system._store_handler import handle_store
from system._query_handler import _apply_cross_encoder_order, _merge_candidate_records, _set_source_map, _sort_candidates_by_retrieval_score


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


class FakeDB:
    def __init__(self):
        self.rows = {}
        self.next_id = 1

    def insert(self, record):
        memory_id = self.next_id
        self.next_id += 1
        now = datetime.now(timezone.utc).isoformat()
        row = {
            "id": memory_id,
            "text": record.text,
            "normalized_text": record.normalized_text or record.text,
            "tokens": list(record.tokens),
            "token_count": record.token_count,
            "memory_type": record.memory_type,
            "metadata": dict(record.metadata or {}),
            "entities": list(record.entities or []),
            "relationships": list(record.relationships or []),
            "importance": float(record.importance),
            "created_at": now,
            "updated_at": now,
            "last_accessed": now,
        }
        self.rows[memory_id] = row
        return memory_id

    def fetch(self, memory_id):
        return self.rows.get(int(memory_id))

    def fetch_all(self):
        return list(self.rows.values())

    def count(self):
        return len(self.rows)


class FakeExtractor:
    def extract(self, text):
        normalized = text.casefold()
        tokens = normalized.split()
        return MemoryRecord(
            text=text,
            normalized_text=normalized,
            tokens=tokens,
            token_count=len(tokens),
            memory_type="general",
        )


class FakeScorer:
    def score(self, text, metadata):
        return 0.5


class FakeRelationshipBuilder:
    def build(self, memory_id, relationships):
        return None


class FakeEmbedder:
    skip = True

    def embed(self, text):
        return [0.0, 1.0]


class FakeEmbeddingCache:
    def count(self):
        return 0

    def add(self, memory_id, vector):
        return None


class FakeVectorStore:
    def count(self):
        return 0

    def store(self, memory_id, vector, persist=True):
        return None


class RecordingRanker:
    def rank(self, candidates, query):
        self.bm25_seen = {candidate.memory.id: candidate.bm25_score for candidate in candidates}
        for candidate in candidates:
            candidate.base_score = (
                candidate.diagnostics.get("ranking_retrieval_score", 0.0)
                + candidate.bm25_score
            )
        return sorted(candidates, key=lambda candidate: candidate.base_score, reverse=True)


class IdentityNormalizer:
    def normalize(self, candidates):
        for candidate in candidates:
            candidate.normalized_score = candidate.base_score
            candidate.diagnostics["normalizer"] = {"method": "minmax", "normalized": candidate.base_score}
        return candidates


class NoOpBooster:
    def boost(self, query, candidates):
        return candidates


class NoOpContextBuilder:
    max_memories = 10

    def build(self, candidates):
        return candidates


class NoOpMMR:
    enabled = False
    last_diagnostics = {}


class ScoreByNormalizedFinalizer:
    def finalize(self, candidates):
        for candidate in candidates:
            candidate.final_score = candidate.normalized_score
        return sorted(candidates, key=lambda candidate: candidate.final_score, reverse=True)


def test_single_store_updates_lexical_indexes():
    db = FakeDB()
    inverted = InvertedIndex(db)
    inverted.build()
    bm25 = BM25()
    bm25.build_from_memories([])
    temporal_index = TemporalIndex(db)
    temporal_index.build()

    system = SimpleNamespace(
        plugin_manager=None,
        extractor=FakeExtractor(),
        scorer=FakeScorer(),
        db=db,
        relationship_builder=FakeRelationshipBuilder(),
        embedder=FakeEmbedder(),
        embedding_cache=FakeEmbeddingCache(),
        vector_store=FakeVectorStore(),
        inverted_index=inverted,
        bm25_ranker=bm25,
        temporal_index=temporal_index,
    )

    memory_id = handle_store(system, "Quasar lexical retrieval signal")
    require(memory_id in inverted.search("quasar"), "Single store did not update the inverted index")
    require(bm25.score(["quasar"], memory_id) > 0.0, "Single store did not update BM25")
    require(inverted.search("retrieval").count(memory_id) == 1, "Repeated term postings must contain a document ID once")
    require(temporal_index.get_temporal_data(memory_id) is not None, "Single store did not update the temporal index")


def test_bm25_is_available_before_main_ranker():
    bm25 = BM25()
    bm25.build(
        [["rare", "rare", "term"], ["ordinary", "document"]],
        doc_ids=[11, 12],
    )
    candidates = [
        CandidateRecord(memory=MemoryRecord(id=11, text="rare rare term", tokens=["rare", "rare", "term"]), distance=0.0, retrieval_score=0.9),
        CandidateRecord(memory=MemoryRecord(id=12, text="ordinary document", tokens=["ordinary", "document"]), distance=0.0, retrieval_score=0.2),
    ]
    query = SimpleNamespace(tokens=["rare"], metadata={}, text="rare")

    old_use_bm25 = settings.USE_BM25
    settings.USE_BM25 = True
    try:
        ranker = RecordingRanker()
        pipeline = RankingPipeline(
            attribute_map={},
            bm25_ranker=bm25,
            ranker=ranker,
            normalizer=IdentityNormalizer(),
            booster=NoOpBooster(),
            context_builder=NoOpContextBuilder(),
            mmr=NoOpMMR(),
            finalizer=ScoreByNormalizedFinalizer(),
        )
        results, diagnostics = pipeline.run(query, candidates)
        require(ranker.bm25_seen[11] > ranker.bm25_seen[12], f"BM25 was not ready before ranker scoring: {ranker.bm25_seen}")
        require(results[0].memory.id == 11, f"BM25-relevant document ranked below a non-match: {[c.memory.id for c in results]}")
        require("bm25_ms" in diagnostics, "BM25 timing diagnostics missing")
    finally:
        settings.USE_BM25 = old_use_bm25


def test_finalizer_preserves_below_average_order_and_zero_signal_baselines():
    candidates = [
        CandidateRecord(memory=MemoryRecord(id=1, text="one"), distance=0.0),
        CandidateRecord(memory=MemoryRecord(id=2, text="two"), distance=0.0),
        CandidateRecord(memory=MemoryRecord(id=3, text="three"), distance=0.0),
    ]
    for candidate, score in zip(candidates, [-2.0, -1.0, 0.0]):
        candidate.normalized_score = score
        candidate.diagnostics["normalizer"] = {"method": "zscore"}

    finalizer = ScoreFinalizer(
        relevance_weight=1.0,
        importance_weight=0.0,
        recency_weight=0.0,
        diversity_weight=0.0,
        attribute_weight=0.0,
        bm25_weight=0.0,
        use_sigmoid=False,
    )
    ordered = finalizer.finalize(candidates)
    require(ordered[0].memory.id == 3 and ordered[1].memory.id == 2 and ordered[2].memory.id == 1, "Finalizer collapsed distinct z-scores into ties")
    require(ordered[0].final_score > ordered[1].final_score > ordered[2].final_score, "Final scores are not monotonic")

    zero_bm25 = CandidateRecord(memory=MemoryRecord(id=4, text="no lexical match"), distance=0.0)
    zero_bm25.normalized_score = 0.0
    zero_bm25.bm25_score = 0.0
    zero_bm25.diagnostics["normalizer"] = {"method": "zscore"}
    zero_bm25.diagnostics["bm25_normalized"] = True
    bm25_only = ScoreFinalizer(relevance_weight=0.0, importance_weight=0.0, recency_weight=0.0, diversity_weight=0.0, attribute_weight=0.0, bm25_weight=1.0, use_sigmoid=False)
    bm25_only.finalize([zero_bm25])
    require(zero_bm25.final_score == 0.0, f"Zero BM25 signal received a baseline bonus: {zero_bm25.final_score}")

    zero_attribute = CandidateRecord(memory=MemoryRecord(id=5, text="no attribute match"), distance=0.0)
    zero_attribute.normalized_score = 0.0
    zero_attribute.diagnostics["normalizer"] = {"method": "zscore"}
    zero_attribute.diagnostics["attribute_boost"] = 0.0
    attribute_only = ScoreFinalizer(relevance_weight=0.0, importance_weight=0.0, recency_weight=0.0, diversity_weight=0.0, attribute_weight=1.0, bm25_weight=0.0, use_sigmoid=False)
    attribute_only.finalize([zero_attribute])
    require(zero_attribute.final_score == 0.0, f"Zero attribute signal received a baseline bonus: {zero_attribute.final_score}")


def test_context_builder_keeps_best_candidate_when_threshold_would_empty_results():
    candidate = CandidateRecord(memory=MemoryRecord(id=21, text="low but only result"), distance=0.0)
    candidate.base_score = 0.01
    builder = ContextBuilder(max_memories=5, min_score=0.15, token_budget=100)
    results = builder.build([candidate])
    require(len(results) == 1 and results[0].memory.id == 21, "Context threshold erased every available candidate")


def test_temporal_compound_constraints_are_intersected_and_ordered():
    records = [
        {"id": 1, "created_at": "2026-03-01T00:00:00Z"},
        {"id": 2, "created_at": "2025-12-31T00:00:00Z"},
        {"id": 3, "created_at": "2025-06-01T00:00:00Z"},
        {"id": 4, "created_at": "2025-01-01T00:00:00Z"},
        {"id": 5, "created_at": "2024-12-31T00:00:00Z"},
    ]
    index = TemporalIndex()
    index.build(records)
    worker = TemporalWorker(index)
    reference = datetime(2026, 9, 28, 12, 0, tzinfo=timezone.utc)

    latest = worker.process({"query": "latest memory in 2025", "top_k": 10, "reference_time": reference})
    latest_ids = [memory_id for memory_id, score in latest.get("candidates", [])]
    require(latest_ids == [2, 3, 4], f"Latest-in-year query violated its range/order: {latest_ids}")

    oldest = worker.process({"query": "oldest memory in 2025", "top_k": 10, "reference_time": reference})
    oldest_ids = [memory_id for memory_id, score in oldest.get("candidates", [])]
    require(oldest_ids == [4, 3, 2], f"Oldest-in-year query violated its range/order: {oldest_ids}")




def test_real_ranking_pipeline_uses_lexical_signal():
    bm25 = BM25()
    bm25.build(
        [["rare", "rare", "term"], ["ordinary", "document"]],
        doc_ids=[31, 32],
    )
    candidates = [
        CandidateRecord(memory=MemoryRecord(id=31, text="rare rare term", tokens=["rare", "rare", "term"], memory_type="general"), distance=0.0, retrieval_score=0.5),
        CandidateRecord(memory=MemoryRecord(id=32, text="ordinary document", tokens=["ordinary", "document"], memory_type="general"), distance=0.0, retrieval_score=0.5),
    ]
    query = SimpleNamespace(
        tokens=["rare"],
        entities=[],
        metadata={"memory_type_hint": "general"},
        text="rare",
        normalized_text="rare",
    )

    old_use_bm25 = settings.USE_BM25
    old_mmr = settings.MMR_ENABLED
    old_normalizer = settings.SCORE_NORMALIZER_METHOD
    settings.USE_BM25 = True
    settings.MMR_ENABLED = False
    settings.SCORE_NORMALIZER_METHOD = "zscore"
    try:
        pipeline = RankingPipeline(
            attribute_map={},
            bm25_ranker=bm25,
            ranker=MemoryRanker(tfidf_ranker=None, numpy_graph=None, enable_diagnostics=False),
            mmr=MMRReranker(enabled=False),
            finalizer=ScoreFinalizer(use_sigmoid=False, relevance_weight=1.0, importance_weight=0.0, recency_weight=0.0, diversity_weight=0.0, attribute_weight=0.0, bm25_weight=0.0),
        )
        results, diagnostics = pipeline.run(query, candidates)
        require(results[0].memory.id == 31, f"Real ranking pipeline ignored lexical evidence: {[candidate.memory.id for candidate in results]}")
        require(results[0].diagnostics.get("bm25_raw_score", 0.0) > 0.0, "Real pipeline did not expose raw BM25 diagnostic")
        require(results[0].diagnostics.get("bm25_score", 0.0) > results[1].diagnostics.get("bm25_score", 0.0), "BM25 score did not distinguish a lexical hit")
        require(diagnostics.get("rank_count") == 2, f"Unexpected ranker candidate count: {diagnostics}")
    finally:
        settings.USE_BM25 = old_use_bm25
        settings.MMR_ENABLED = old_mmr
        settings.SCORE_NORMALIZER_METHOD = old_normalizer


def test_mmr_diversity_is_not_cancelled_by_lambda_and_final_sort():
    candidates = [
        CandidateRecord(memory=MemoryRecord(id=41, text="first"), distance=0.0, embedding=[1.0, 0.0]),
        CandidateRecord(memory=MemoryRecord(id=42, text="near duplicate"), distance=0.0, embedding=[0.99, 0.1]),
        CandidateRecord(memory=MemoryRecord(id=43, text="diverse"), distance=0.0, embedding=[0.0, 1.0]),
    ]
    for candidate, score in zip(candidates, [0.95, 0.90, 0.85]):
        candidate.normalized_score = score
    mmr = MMRReranker(lambda_param=0.5, adaptive_lambda=False, enabled=True)
    results = mmr.rerank(candidates, k=3)
    ids = [candidate.memory.id for candidate in results]
    require(ids[:2] == [41, 43], f"MMR failed to promote a diverse candidate: {ids}")
    require(mmr.last_diagnostics.get("lambda") < 1.0, f"MMR diversity penalty was disabled by lambda={mmr.last_diagnostics.get('lambda')}")




def test_pipeline_does_not_undo_mmr_order_after_finalization():
    bm25 = BM25()
    bm25.build([["shared"], ["shared"], ["shared"]], doc_ids=[61, 62, 63])
    candidates = [
        CandidateRecord(memory=MemoryRecord(id=61, text="first", tokens=["shared"]), distance=0.0, retrieval_score=0.95, embedding=[1.0, 0.0]),
        CandidateRecord(memory=MemoryRecord(id=62, text="near duplicate", tokens=["shared"]), distance=0.0, retrieval_score=0.90, embedding=[0.99, 0.1]),
        CandidateRecord(memory=MemoryRecord(id=63, text="diverse", tokens=["shared"]), distance=0.0, retrieval_score=0.85, embedding=[0.0, 1.0]),
    ]
    query = SimpleNamespace(tokens=["shared"], entities=[], metadata={"memory_type_hint": "general"}, text="shared", normalized_text="shared")
    old_use_bm25 = settings.USE_BM25
    old_mmr = settings.MMR_ENABLED
    old_normalizer = settings.SCORE_NORMALIZER_METHOD
    settings.USE_BM25 = False
    settings.MMR_ENABLED = True
    settings.SCORE_NORMALIZER_METHOD = "minmax"
    try:
        pipeline = RankingPipeline(
            attribute_map={},
            bm25_ranker=bm25,
            ranker=RecordingRanker(),
            normalizer=IdentityNormalizer(),
            booster=NoOpBooster(),
            context_builder=NoOpContextBuilder(),
            mmr=MMRReranker(lambda_param=0.2, adaptive_lambda=False, enabled=True),
            finalizer=ScoreFinalizer(use_sigmoid=False, relevance_weight=1.0, importance_weight=0.0, recency_weight=0.0, diversity_weight=0.0, attribute_weight=0.0, bm25_weight=0.0),
        )
        results, diagnostics = pipeline.run(query, candidates)
        ids = [candidate.memory.id for candidate in results]
        require(ids[:2] == [61, 63], f"Finalization undid MMR's diverse ordering: {ids}")
        require(diagnostics.get("mmr_changed") is True, f"MMR diagnostics did not report a reorder: {diagnostics}")
    finally:
        settings.USE_BM25 = old_use_bm25
        settings.MMR_ENABLED = old_mmr
        settings.SCORE_NORMALIZER_METHOD = old_normalizer


def test_candidate_merge_preserves_worker_signals_and_source_priority():
    relevance = CandidateRecord(memory=MemoryRecord(id=51, text="shared"), distance=0.0)
    worker = CandidateRecord(memory=MemoryRecord(id=51, text="shared"), distance=0.2, retrieval_score=0.8, bm25_score=0.4, embedding=[1.0, 0.0])
    worker.diagnostics["source"] = "faiss"
    worker.diagnostics["retrieval_sources"] = ["faiss"]
    merged = _merge_candidate_records([relevance], [worker])
    require(len(merged) == 1, f"Duplicate memory was not deduplicated: {len(merged)}")
    require(merged[0].retrieval_score == 0.8, "Duplicate merge discarded the worker retrieval score")
    require(merged[0].bm25_score == 0.4, "Duplicate merge discarded BM25 evidence")
    require(merged[0].embedding == [1.0, 0.0], "Duplicate merge discarded the embedding")

    source_map = {}
    _set_source_map(source_map, 51, "faiss", 0.8)
    _set_source_map(source_map, 51, "bm25", 3.0)
    require(source_map[51][0] == "faiss", f"BM25 overwrote a better semantic source: {source_map}")






def test_recency_ranker_accepts_datetime_objects():
    ranker = MemoryRanker(enable_diagnostics=False)
    now = datetime.now(timezone.utc)
    recent_score = ranker.recency_score(now, "general")
    old_score = ranker.recency_score(now - timedelta(days=90), "general")
    require(recent_score > old_score, f"Datetime recency scoring failed: recent={recent_score}, old={old_score}")


def test_cross_encoder_order_survives_final_ranking_sort():
    candidates = [
        CandidateRecord(memory=MemoryRecord(id=91, text="retriever first"), distance=0.0),
        CandidateRecord(memory=MemoryRecord(id=92, text="cross encoder first"), distance=0.0),
        CandidateRecord(memory=MemoryRecord(id=93, text="not cross encoded"), distance=0.0),
    ]
    candidates[0].final_score = 0.9
    candidates[1].final_score = 0.2
    candidates[1].diagnostics["cross_encoder_score"] = 4.5
    candidates[0].diagnostics["cross_encoder_score"] = 1.2
    candidates[2].final_score = 0.7
    results = _apply_cross_encoder_order(candidates)
    ids = [candidate.memory.id for candidate in results]
    require(ids == [92, 91, 93], f"Cross-encoder ordering was lost: {ids}")
    require(results[0].diagnostics.get("cross_encoder_rank") == 1, "Cross-encoder rank diagnostic missing")




def test_normalizer_recovers_from_nonfinite_scores():
    candidates = [
        CandidateRecord(memory=MemoryRecord(id=101, text="invalid"), distance=0.0),
        CandidateRecord(memory=MemoryRecord(id=102, text="valid"), distance=0.0),
    ]
    candidates[0].base_score = float("nan")
    candidates[1].base_score = 0.4
    old_method = settings.SCORE_NORMALIZER_METHOD
    settings.SCORE_NORMALIZER_METHOD = "zscore"
    try:
        normalized = ScoreNormalizer().normalize(candidates)
        require(all(math.isfinite(candidate.normalized_score) for candidate in normalized), "A non-finite score poisoned normalization")
        require(normalized[0].base_score == 0.0, "Non-finite base score was not replaced")
        require(normalized[0].diagnostics.get("invalid_base_score_replaced") is True, "Invalid-score diagnostic missing")
    finally:
        settings.SCORE_NORMALIZER_METHOD = old_method


def test_retrieval_only_sort_uses_bm25_and_does_not_fake_graph_relevance():
    lexical = CandidateRecord(memory=MemoryRecord(id=111, text="lexical"), distance=0.0, retrieval_score=0.0, bm25_score=2.0)
    graph = CandidateRecord(memory=MemoryRecord(id=112, text="graph only"), distance=0.0, retrieval_score=0.0, graph_hit=True)
    results = _sort_candidates_by_retrieval_score([graph, lexical])
    require([candidate.memory.id for candidate in results] == [111, 112], f"Retrieval-only sort mishandled lexical/graph candidates: {[candidate.memory.id for candidate in results]}")
    require(graph.final_score == 0.0, f"Graph hit with no distance score received fake relevance: {graph.final_score}")


def test_incremental_bm25_matches_full_rebuild():
    incremental = BM25()
    incremental.build([["alpha", "alpha", "beta"]], doc_ids=[71])
    added = incremental.add_memory({"id": 72, "tokens": ["beta", "gamma", "gamma"]})
    rebuilt = BM25()
    rebuilt.build(
        [["alpha", "alpha", "beta"], ["beta", "gamma", "gamma"]],
        doc_ids=[71, 72],
    )
    require(added is True, "BM25 rejected a valid incremental document")
    require(incremental.doc_ids == rebuilt.doc_ids, f"Incremental BM25 ID map differs from rebuild: {incremental.doc_ids} vs {rebuilt.doc_ids}")
    require(abs(incremental.avg_doc_length - rebuilt.avg_doc_length) < 1e-9, "Incremental BM25 average document length differs from rebuild")
    for token in ("alpha", "beta", "gamma"):
        require(abs((incremental._current_idf(token) or 0.0) - (rebuilt._current_idf(token) or 0.0)) < 1e-9, f"Incremental BM25 effective IDF mismatch for {token}")
    require(abs(incremental.score(["gamma"], 72) - rebuilt.score(["gamma"], 72)) < 1e-9, "Incremental BM25 score differs from full rebuild")


def test_temporal_before_boundary_and_zero_score_candidates():
    records = [
        {"id": 81, "created_at": "2026-09-26T10:00:00Z"},
        {"id": 82, "created_at": "2026-09-27T00:00:00Z"},
        {"id": 83, "created_at": "2026-09-27T10:00:00Z"},
    ]
    index = TemporalIndex()
    index.build(records)
    worker = TemporalWorker(index)
    reference = datetime(2026, 9, 28, 12, 0, tzinfo=timezone.utc)
    result = worker.process({"query": "what happened before 2026-09-27", "top_k": 10, "reference_time": reference})
    ids = [memory_id for memory_id, score in result.get("candidates", [])]
    require(ids == [81], f"Before-date query crossed the exclusive boundary or lost eligible results: {ids}")


def run_all():
    tests = [
        test_single_store_updates_lexical_indexes,
        test_incremental_bm25_matches_full_rebuild,
        test_normalizer_recovers_from_nonfinite_scores,
        test_retrieval_only_sort_uses_bm25_and_does_not_fake_graph_relevance,
        test_recency_ranker_accepts_datetime_objects,
        test_cross_encoder_order_survives_final_ranking_sort,
        test_bm25_is_available_before_main_ranker,
        test_real_ranking_pipeline_uses_lexical_signal,
        test_finalizer_preserves_below_average_order_and_zero_signal_baselines,
        test_mmr_diversity_is_not_cancelled_by_lambda_and_final_sort,
        test_pipeline_does_not_undo_mmr_order_after_finalization,
        test_candidate_merge_preserves_worker_signals_and_source_priority,
        test_context_builder_keeps_best_candidate_when_threshold_would_empty_results,
        test_temporal_compound_constraints_are_intersected_and_ordered,
        test_temporal_before_boundary_and_zero_score_candidates,
    ]
    failures = []
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as exc:
            failures.append((test.__name__, str(exc)))
            print(f"FAIL {test.__name__}: {exc}")
    if failures:
        details = "\n".join(f"- {name}: {message}" for name, message in failures)
        raise RuntimeError(f"{len(failures)} regression check(s) failed:\n{details}")
    print(f"\nAll {len(tests)} regression checks passed.")


if __name__ == "__main__":
    run_all()
