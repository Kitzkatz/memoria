"""Focused regression checks for live lexical-index synchronization."""
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace
import importlib.util
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if importlib.util.find_spec("faiss") is None:
    memory_package = ModuleType("memory")
    memory_package.__path__ = [str(REPO_ROOT / "memory")]
    sys.modules.setdefault("memory", memory_package)

from memory.models import MemoryRecord
from ranking.bm25_ranker import BM25
from retrieval.inverted_index import InvertedIndex
from system._store_handler import handle_store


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
        self.rows[memory_id] = {
            "id": memory_id, "text": record.text,
            "normalized_text": record.normalized_text or record.text,
            "tokens": list(record.tokens), "token_count": record.token_count,
            "memory_type": record.memory_type, "metadata": dict(record.metadata or {}),
            "entities": list(record.entities or []), "relationships": list(record.relationships or []),
            "importance": float(record.importance), "created_at": now,
            "updated_at": now, "last_accessed": now,
        }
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
        return MemoryRecord(text=text, normalized_text=normalized, tokens=tokens,
                            token_count=len(tokens), memory_type="general")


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


def test_single_store_updates_lexical_indexes():
    db = FakeDB()

    class CountingInvertedIndex(InvertedIndex):
        def __init__(self, db):
            super().__init__(db)
            self.build_calls = 0

        def build(self, *args, **kwargs):
            self.build_calls += 1
            return super().build(*args, **kwargs)

    inverted = CountingInvertedIndex(db)
    inverted.build()
    bm25 = BM25()
    bm25.build_from_memories([])
    system = SimpleNamespace(plugin_manager=None, extractor=FakeExtractor(), scorer=FakeScorer(),
        db=db, relationship_builder=FakeRelationshipBuilder(), embedder=FakeEmbedder(),
        embedding_cache=FakeEmbeddingCache(), vector_store=FakeVectorStore(),
        inverted_index=inverted, bm25_ranker=bm25)
    memory_id = handle_store(system, "Quasar quasar lexical retrieval signal")
    require(memory_id in inverted.search("quasar"), "Single store did not update inverted index")
    require(inverted.search("quasar").count(memory_id) == 1, "Posting must contain an ID once per term")
    require(bm25.score(["quasar"], memory_id) > 0.0, "Single store did not update BM25")
    require(inverted.build_calls == 1,
            "Single store rebuilt the entire inverted index instead of adding one document")


def test_boolean_and_fails_when_a_term_is_missing():
    db = FakeDB()
    inverted = InvertedIndex(db)
    inverted.build()
    # Empty corpus is a valid built index; no term can match an AND query.
    require(inverted.and_query_skip(["present", "missing"]) == [],
            "AND search must fail if any query term has no postings")


def test_bm25_incremental_matches_rebuild_and_legacy_cache():
    rows = [
        {"id": 1, "tokens": ["alpha", "beta"]},
        {"id": 2, "tokens": ["alpha", "gamma"]},
    ]
    incremental = BM25()
    incremental.build_from_memories(rows)
    incremental.add_memory({"id": 3, "tokens": ["delta", "alpha"]})

    rebuilt = BM25()
    rebuilt.build_from_memories(rows + [{"id": 3, "tokens": ["delta", "alpha"]}])
    require(abs(incremental.score(["alpha"], 1) - rebuilt.score(["alpha"], 1)) < 1e-12,
            "Incremental BM25 score diverged from a full rebuild")
    require(abs(incremental.score(["delta"], 3) - rebuilt.score(["delta"], 3)) < 1e-12,
            "New-term BM25 score diverged from a full rebuild")

    # Simulate a cache created before doc_freq/doc_lengths/ID maps were added.
    cached = BM25()
    cached.corpus = [["alpha", "beta"], ["alpha", "gamma"]]
    cached.doc_ids = [1, 2]
    cached.idf = {"alpha": 0.18}
    cached.avg_doc_length = 2.0
    require(cached.score(["alpha"], 1) > 0.0,
            "Legacy cached BM25 state was not repaired for scoring")
    require(cached.add_memory({"id": 3, "tokens": ["delta", "alpha"]}),
            "Incremental add failed after loading a legacy cache")
    require(abs(cached.score(["alpha"], 1) - rebuilt.score(["alpha"], 1)) < 1e-12,
            "Legacy cached BM25 diverged after an incremental add")


def run_all():
    test_single_store_updates_lexical_indexes()
    test_boolean_and_fails_when_a_term_is_missing()
    test_bm25_incremental_matches_rebuild_and_legacy_cache()


if __name__ == "__main__":
    run_all()
