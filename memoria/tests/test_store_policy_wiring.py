"""Truncation/chunking policy wired through store, store_many and index sync."""

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
if importlib.util.find_spec("faiss") is None:
    package = types.ModuleType("memory")
    package.__path__ = [str(REPO_ROOT / "memory")]
    sys.modules.setdefault("memory", package)

from _helpers import override, require
from memory.models import MemoryRecord
from retrieval.chunk_ids import chunk_vector_id
from system._index_sync import (
    sync_indexes_after_delete,
    sync_indexes_after_update,
)
from system._store_handler import handle_store, handle_store_many

LONG = " ".join(f"w{i}" for i in range(1, 61))  # 60 words

DEFAULT = dict(TEXT_TRUNCATION_STAGES=[], CHUNKING_ENABLED=False)
CHUNKED = dict(TEXT_TRUNCATION_STAGES=[], CHUNKING_ENABLED=True, CHUNK_SIZE=20, CHUNK_OVERLAP=0,
               CHUNK_MIN_UNITS=0, CHUNK_MAX_PER_MEMORY=64, TRUNCATION_UNIT="words")


class DB:
    def __init__(self):
        self.rows, self.next_id = {}, 1

    def _row(self, record):
        row = {"id": self.next_id, "text": record.text, "normalized_text": record.normalized_text or record.text,
               "tokens": list(record.tokens), "created_at": "2024-01-01T00:00:00", "metadata": {}}
        self.rows[self.next_id] = row
        self.next_id += 1
        return row["id"]

    def insert(self, record):
        return self._row(record)

    def insert_many(self, records):
        return [self._row(r) for r in records]

    def fetch(self, mem_id):
        return self.rows.get(int(mem_id))

    def fetch_all(self):
        return list(self.rows.values())

    def count(self):
        return len(self.rows)


class Extractor:
    def extract(self, text):
        normalized = text.casefold()
        tokens = normalized.split()
        return MemoryRecord(text=text, normalized_text=normalized, tokens=tokens,
                            token_count=len(tokens), memory_type="general")


class Embedder:
    skip = False

    def __init__(self):
        self.calls = []

    def embed(self, text):
        self.calls.append(("embed", text))
        return [float(len(text.split())), 1.0]

    def embed_many(self, texts):
        self.calls.append(("embed_many", list(texts)))
        return [[float(len(t.split())), 1.0] for t in texts]


class Store:
    def __init__(self):
        self.stored, self.with_chunks, self.chunk_adds, self.many, self.removed = [], [], [], [], []

    def count(self):
        return len(self.stored)

    def store(self, mem_id, vector, persist=True):
        self.stored.append((mem_id, vector))

    def store_with_chunks(self, mem_id, vector, chunks, persist=False):
        self.with_chunks.append((mem_id, vector, chunks))

    def store_chunk_vectors(self, mem_id, chunks):
        self.chunk_adds.append((mem_id, chunks))

    def store_many(self, ids, vectors, persist=False):
        self.many.append((list(ids), list(vectors)))

    def remove(self, mem_id):
        self.removed.append(mem_id)
        return True

    def save(self):
        pass


class Cache:
    def __init__(self):
        self.added, self.many, self.chunk_removed, self.removed = [], [], [], []

    def count(self):
        return 0

    def add(self, mem_id, vector):
        self.added.append((mem_id, vector))

    def add_many(self, ids, vectors):
        self.many.append((list(ids), list(vectors)))

    def remove_chunks(self, mem_id):
        self.chunk_removed.append(mem_id)

    def remove(self, mem_id):
        self.removed.append(mem_id)


def make_system():
    return SimpleNamespace(
        plugin_manager=None, extractor=Extractor(), scorer=SimpleNamespace(score=lambda t, m: 0.5),
        db=DB(), relationship_builder=SimpleNamespace(build=lambda *a: None),
        embedder=Embedder(), embedding_cache=Cache(), vector_store=Store(),
        inverted_index=None, bm25_ranker=None, temporal_index=None,
    )


# ------------------------------------------------------------ single store

def test_default_policy_store_path_is_exactly_the_old_one():
    system = make_system()
    with override(**DEFAULT):
        mem_id = handle_store(system, LONG)

    require(system.embedder.calls == [("embed", LONG.casefold())], f"one plain embed call: {system.embedder.calls}")
    require(len(system.vector_store.stored) == 1 and not system.vector_store.with_chunks, "plain store(), no chunk calls")
    require(system.embedding_cache.added[0][0] == mem_id and not system.embedding_cache.many, "plain cache add")


def test_pre_truncation_embeds_a_truncated_copy_but_stores_the_whole_text():
    system = make_system()
    with override(TEXT_TRUNCATION_STAGES=["pre"], PRE_TRUNCATION_MAX=10, CHUNKING_ENABLED=False, TRUNCATION_UNIT="words"):
        mem_id = handle_store(system, LONG)

    embedded_text = system.embedder.calls[0][1]
    require(len(embedded_text.split()) == 10, "only 10 words reach the embedder")
    require(system.db.fetch(mem_id)["text"] == LONG, "the database keeps the whole text")
    require(len(system.db.fetch(mem_id)["tokens"]) == 60, "lexical tokens come from the whole text")


def test_post_only_embeds_everything():
    system = make_system()
    with override(TEXT_TRUNCATION_STAGES=["post"], POST_TRUNCATION_MAX=5, CHUNKING_ENABLED=False):
        handle_store(system, LONG)
    require(len(system.embedder.calls[0][1].split()) == 60, "'post' never touches the embedding input")


def test_chunked_store_writes_representative_plus_chunk_vectors():
    system = make_system()
    with override(**CHUNKED):
        mem_id = handle_store(system, LONG)

    require(system.embedder.calls[0][0] == "embed_many" and len(system.embedder.calls[0][1]) == 3, "3 chunks embedded")
    require(not system.vector_store.stored, "no plain store when chunked")
    stored_id, representative, chunks = system.vector_store.with_chunks[0]
    require(stored_id == mem_id and len(chunks) == 3 and len(representative) == 2, "store_with_chunks")

    ids, vectors = system.embedding_cache.many[0]
    require(ids == [chunk_vector_id(mem_id, k) for k in range(3)], "cache holds composite chunk IDs")
    require(system.embedding_cache.added[0][0] == mem_id, "and the representative under the plain ID")


def test_short_text_under_chunking_stays_a_plain_store():
    system = make_system()
    with override(**CHUNKED):
        handle_store(system, "just a few words")
    require(len(system.vector_store.stored) == 1 and not system.vector_store.with_chunks, "single chunk = plain path")


# ------------------------------------------------------------- batch store

def test_default_policy_batch_path_uses_one_embed_many_call():
    system = make_system()
    with override(**DEFAULT):
        ids = handle_store_many(system, ["alpha beta", "gamma delta"])

    require(system.embedder.calls == [("embed_many", ["alpha beta", "gamma delta"])], system.embedder.calls)
    require(len(system.vector_store.many) == 1 and not system.vector_store.chunk_adds, "no chunk writes")
    require(system.vector_store.many[0][0] == ids, "ids passed through")


def test_chunked_batch_path_stores_chunks_only_for_long_texts():
    system = make_system()
    with override(**CHUNKED):
        ids = handle_store_many(system, ["short one", LONG, "short two"])

    require(len(system.embedder.calls) == 1, "a single batched embed call for every chunk of every text")
    require(system.vector_store.many[0][0] == ids, "representatives stored for all three")
    require([m for m, _ in system.vector_store.chunk_adds] == [ids[1]], "chunk vectors only for the long memory")
    require(len(system.vector_store.chunk_adds[0][1]) == 3, "3 chunks")
    cache_ids = [i for batch, _ in system.embedding_cache.many for i in batch]
    require(chunk_vector_id(ids[1], 0) in cache_ids, "chunk vectors are cached under composite IDs")


# ------------------------------------------------------------------- sync

def test_update_sync_replaces_chunks_under_the_same_policy():
    system = make_system()
    system.db.rows[5] = {"id": 5, "text": LONG, "normalized_text": LONG, "tokens": LONG.split(),
                         "created_at": "2024-01-01T00:00:00", "metadata": {}}

    with override(**CHUNKED):
        sync_indexes_after_update(system, 5, {"text": LONG})

    require(system.vector_store.removed == [5], "old vectors (and chunks) removed first")
    require(system.vector_store.with_chunks and system.vector_store.with_chunks[0][0] == 5, "re-stored with chunks")
    require(system.embedding_cache.chunk_removed == [5], "stale cached chunk vectors dropped")
    ids, _ = system.embedding_cache.many[0]
    require(ids == [chunk_vector_id(5, k) for k in range(3)], "fresh chunk vectors cached")


def test_update_sync_default_policy_still_embeds_normalized_text_once():
    system = make_system()
    system.db.rows[5] = {"id": 5, "text": "Hello  World", "normalized_text": "hello world", "tokens": ["hello", "world"],
                         "created_at": "2024-01-01T00:00:00", "metadata": {}}
    with override(**DEFAULT):
        sync_indexes_after_update(system, 5, {"text": "Hello  World"})
    require(system.embedder.calls == [("embed", "hello world")], system.embedder.calls)
    require(system.vector_store.stored[-1][0] == 5 and not system.vector_store.with_chunks, "plain store")


class Lexical:
    def __init__(self, built=True):
        self._built = built
        self.calls = []

    def build(self, *args, **kwargs):
        self.calls.append("build")

    def build_from_memories(self, rows):
        self.calls.append("build_from_memories")

    def remove_memory(self, mem_id):
        self.calls.append(("remove", mem_id))
        return True

    def add_memory(self, row):
        self.calls.append(("add", row["id"]))
        return True


def test_delete_sync_removes_one_document_instead_of_rebuilding_everything():
    system = make_system()
    system.inverted_index, system.bm25_ranker = Lexical(), Lexical()
    sync_indexes_after_delete(system, 7)
    require(system.inverted_index.calls == [("remove", 7)], system.inverted_index.calls)
    require(system.bm25_ranker.calls == [("remove", 7)], system.bm25_ranker.calls)
    require(system.embedding_cache.chunk_removed == [7] and system.embedding_cache.removed == [7], "cache + chunks cleared")


def test_delete_sync_falls_back_to_rebuild_when_not_built_or_when_removal_fails():
    system = make_system()
    system.inverted_index, system.bm25_ranker = Lexical(built=False), Lexical(built=False)
    sync_indexes_after_delete(system, 7)
    require(system.inverted_index.calls == ["build"], "unbuilt index: full build as before")
    require(system.bm25_ranker.calls == ["build_from_memories"], "unbuilt BM25: full build as before")

    class Failing(Lexical):
        def remove_memory(self, mem_id):
            raise RuntimeError("boom")

    system.inverted_index, system.bm25_ranker = Failing(), Failing()
    sync_indexes_after_delete(system, 7)
    require(system.inverted_index.calls == ["build"] and system.bm25_ranker.calls == ["build_from_memories"],
            "a failed incremental removal is repaired by the original rebuild")


def test_update_sync_replaces_the_inverted_document_incrementally():
    system = make_system()
    system.db.rows[3] = {"id": 3, "text": "new text", "normalized_text": "new text", "tokens": ["new", "text"],
                         "created_at": "2024-01-01T00:00:00", "metadata": {}}
    system.inverted_index = Lexical()
    with override(**DEFAULT):
        sync_indexes_after_update(system, 3, {"text": "new text"})
    require(system.inverted_index.calls == [("remove", 3), ("add", 3)], system.inverted_index.calls)
