
"""
Store handling for MemorySystem.
"""

import time
import os

from cache.config import settings
from core.logger import debug

from ingestion.text_policy import embed_memory, embed_memories, policy_is_default
from retrieval.chunk_ids import chunk_vector_id


def _bulk_mode() -> bool:
    """
    Bulk ingest mode: skip per-batch index rebuilds and unconditional saves.

    Configuration precedence:
        MEMORY_BULK_INGEST environment variable
        Settings.BULK_INGEST (TOML / settings profiles / defaults)

    The environment variable is checked dynamically to preserve compatibility
    with ingestion scripts that set it after module import.

    The caller is responsible for saving FAISS and rebuilding indexes at
    appropriate shard boundaries when bulk mode is enabled.
    """
    env_value = os.getenv("MEMORY_BULK_INGEST")
    if env_value is not None:
        return env_value.strip().lower() in ("1", "true", "yes")

    return bool(settings.BULK_INGEST)


def handle_store(system, text, metadata=None, memory_type=None):
    """Store a single memory."""
    # ---- Plugin hook: pre-ingestion ----
    if system.plugin_manager:
        try:
            system.plugin_manager.memoria_ingestion_pre(
                text=text,
                metadata=metadata,
            )
        except Exception as e:
            debug(f"[Plugin] ingestion_pre error: {e}")

    t0 = time.perf_counter()
    record = system.extractor.extract(text)
    debug("extract:", time.perf_counter() - t0)
    if memory_type:
        record.memory_type = memory_type

    # Merge any provided metadata
    if metadata:
        record.metadata.update(metadata)

    # ---- Plugin hook: post-ingestion ----
    if system.plugin_manager:
        try:
            system.plugin_manager.memoria_ingestion_post(
                record=record,
            )
        except Exception as e:
            debug(f"[Plugin] ingestion_post error: {e}")

    debug("\n[TEST EXTRACTOR OUTPUT]")
    debug("TEXT:", record.text)
    debug("TYPE:", record.memory_type)
    debug("META:", record.metadata)
    debug("IMPORTANCE:", record.importance)
    debug("TEXT:", record.text)
    debug("NORMALIZED:", record.normalized_text)
    debug("TOKENS:", record.tokens)
    debug("TOKEN COUNT:", record.token_count)

    t0 = time.perf_counter()
    record.importance = system.scorer.score(record.text, record.metadata)
    debug("score:", time.perf_counter() - t0)

    # ---- Plugin hook: pre-storage ----
    if system.plugin_manager:
        try:
            system.plugin_manager.memoria_storage_pre(
                text=record,
                metadata=metadata,
            )
        except Exception as e:
            debug(f"[Plugin] storage_pre error: {e}")

    t0 = time.perf_counter()
    debug(id(system.vector_store))

    # Truncation/chunking policy (default policy == one plain embed call).
    embedded = embed_memory(system.embedder, record.normalized_text)
    vec = embedded.vector if embedded is not None else []
    debug("embed:", time.perf_counter() - t0)

    t0 = time.perf_counter()
    mem_id = system.db.insert(record)
    system.relationship_builder.build(mem_id, record.relationships)

    _graph = getattr(system, "numpy_graph", None)
    if _graph is not None and hasattr(_graph, "mark_dirty"):
        _graph.mark_dirty()

    debug("\n[TEST DB INSERT]")
    row = system.db.fetch(mem_id)
    tfidf = getattr(system, "tfidf", None)
    if tfidf is not None and row:
        tfidf.add_documents([mem_id], [row.get("tokens") or []])

    # Keep lexical retrieval indexes current for single-record stores.
    # Batch storage already refreshes these indexes after insert_many().
    if row and getattr(system, "inverted_index", None):
        index = system.inverted_index
        try:
            if not getattr(index, "_built", False) or not hasattr(index, "add_memory"):
                index.build()
            elif not index.add_memory(row):
                # Reconcile only when incremental insertion cannot represent
                # the row (e.g. duplicate/stale ID), not on every store.
                index.build()

            debug(f"[INVERTED INDEX] synchronized memory {mem_id}")
        except Exception as e:
            debug(f"[INVERTED INDEX] incremental sync failed; rebuilding: {e}")
            try:
                index.build()
            except Exception as rebuild_error:
                debug(f"[INVERTED INDEX] rebuild failed: {rebuild_error}")

    if row and getattr(system, "bm25_ranker", None):
        bm25 = system.bm25_ranker
        try:
            if not getattr(bm25, "_built", False) or not hasattr(bm25, "add_memory"):
                bm25.build_from_memories(system.db.fetch_all())
            else:
                bm25.add_memory(row)

            debug(f"[BM25] synchronized memory {mem_id}")
        except Exception as e:
            debug(f"[BM25] incremental sync failed; rebuilding: {e}")
            try:
                bm25.build_from_memories(system.db.fetch_all())
            except Exception as rebuild_error:
                debug(f"[BM25] rebuild failed: {rebuild_error}")

    if row and getattr(system, "temporal_index", None) is not None:
        try:
            temporal = system.temporal_index
            temporal.add(
                mem_id,
                row.get("created_at"),
                row.get("updated_at"),
                row.get("metadata") or {},
            )
            debug(f"[TEMPORAL INDEX] synchronized memory {mem_id}")
        except Exception as e:
            debug(f"[TEMPORAL INDEX] sync failed for memory {mem_id}: {e}")

    debug(f"[CACHE] {system.embedding_cache.count()} vectors")
    debug(row)
    debug("db:", time.perf_counter() - t0)

    system.embedding_cache.add(mem_id, vec)

    if embedded is not None and embedded.chunked:
        system.embedding_cache.add_many(
            [chunk_vector_id(mem_id, k) for k in range(len(embedded.chunks))],
            embedded.chunks,
        )
        system.vector_store.store_with_chunks(
            mem_id, vec, embedded.chunks, persist=True
        )
    else:
        system.vector_store.store(mem_id, vec, persist=True)

    t0 = time.perf_counter()
    debug("\n[TEST FAISS SYNC]")
    debug("FAISS COUNT:", system.vector_store.count())
    debug("DB COUNT:", system.db.count())
    debug("faiss:", time.perf_counter() - t0)

    debug(f"Stored memory {mem_id}")

    # ---- Plugin hook: post-storage ----
    if system.plugin_manager:
        try:
            system.plugin_manager.memoria_storage_post(
                mem_id=mem_id,
                text=record,
                metadata=metadata,
            )
        except Exception as e:
            debug(f"[Plugin] storage_post error: {e}")

    return mem_id


def handle_store_many(system, texts, metadatas=None, skip_embedding_build=False, memory_type=None):
    """
    Store multiple memories.

    Args:
        system: MemorySystem instance
        texts: List of memory texts
        metadatas: Optional list of metadata dicts (one per text)
        skip_embedding_build: If True, skip embedding computation and vector
                              store operations (assumes FAISS index is already
                              loaded from cache).

    Bulk ingest note:
        Enable BULK_INGEST through the user TOML configuration, a settings
        profile, or MEMORY_BULK_INGEST=1. This skips the per-batch full index
        rebuilds (inverted/BM25/temporal) and the unconditional FAISS save.

        The caller is then responsible for calling system.vector_store.save()
        and rebuilding indexes at shard boundaries.
    """
    overall_start = time.perf_counter()
    total = len(texts)
    bulk = _bulk_mode()

    debug(category="store")
    debug("=" * 60, category="store")
    debug("[STORE MANY]", category="store")
    debug("=" * 60, category="store")
    debug(f"Loading {total} memories", category="store")

    if bulk:
        debug(
            "[STORE MANY] BULK INGEST MODE — per-batch rebuilds and saves skipped",
            category="store",
        )

    records = []
    normalized_texts = []

    extract_time = 0.0
    score_time = 0.0

    for i, text in enumerate(texts):
        # ---- Plugin hook: pre-ingestion per record ----
        if system.plugin_manager:
            try:
                meta = metadatas[i] if metadatas else None
                system.plugin_manager.memoria_ingestion_pre(
                    text=text,
                    metadata=meta,
                )
            except Exception as e:
                debug(f"[Plugin] ingestion_pre error: {e}")

        t0 = time.perf_counter()
        record = system.extractor.extract(text)
        extract_time += time.perf_counter() - t0
        if memory_type:
            record.memory_type = memory_type

        if metadatas and i < len(metadatas) and metadatas[i]:
            record.metadata.update(metadatas[i])

        # ---- Plugin hook: post-ingestion per record ----
        if system.plugin_manager:
            try:
                system.plugin_manager.memoria_ingestion_post(
                    record=record,
                )
            except Exception as e:
                debug(f"[Plugin] ingestion_post error: {e}")

        t0 = time.perf_counter()
        record.importance = system.scorer.score(record.text, record.metadata)
        score_time += time.perf_counter() - t0

        records.append(record)
        normalized_texts.append(record.normalized_text)

    debug(
        f"[EXTRACT] total: {extract_time:.4f}s, avg: {extract_time/total:.4f}s",
        category="store",
    )
    debug(
        f"[SCORE]   total: {score_time:.4f}s, avg: {score_time/total:.4f}s",
        category="store",
    )

    # ---- Embedding ----
    vectors = None
    batch_chunks = None

    if not skip_embedding_build and not system.embedder.skip:
        t0 = time.perf_counter()

        if policy_is_default():
            vectors = system.embedder.embed_many(normalized_texts)
        else:
            embedded_batch = embed_memories(system.embedder, normalized_texts)
            vectors = [
                item.vector if item is not None else []
                for item in embedded_batch
            ]
            batch_chunks = [
                item.chunks if item is not None and item.chunked else None
                for item in embedded_batch
            ]

        embed_time = time.perf_counter() - t0
        debug(
            f"[EMBED]   total: {embed_time:.4f}s, avg: {embed_time/total:.4f}s",
            category="store",
        )
    else:
        if skip_embedding_build:
            debug(
                "[EMBED]   skipped (using cached FAISS index)",
                category="store",
            )
        else:
            debug(
                "[EMBED]   skipped (embedding disabled)",
                category="store",
            )

    debug(f"[READY] {len(records)} records", category="store")

    # ---- Plugin hook: pre-storage (batch) ----
    if system.plugin_manager:
        try:
            system.plugin_manager.memoria_storage_pre(
                text=records,
                metadata=metadatas,
            )
        except Exception as e:
            debug(f"[Plugin] storage_pre error: {e}")

    # ---- DB Insert ----
    t0 = time.perf_counter()
    ids = system.db.insert_many(records)
    if not bulk and getattr(system, "tfidf", None) is not None:
        system.tfidf.add_documents(ids, [record.tokens or [] for record in records])
    db_time = time.perf_counter() - t0
    debug(f"[DB INSERT] {db_time:.4f}s", category="store")

    # ---- Rebuild Inverted Index and BM25 ----
    # In bulk mode these full rebuilds are skipped; the caller rebuilds at
    # shard boundaries. Rebuilding per batch at 100M+ is O(n^2) overall.
    if bulk:
        debug("[INVERTED INDEX] skipped (bulk ingest)", category="store")
        debug("[BM25] skipped (bulk ingest)", category="store")
    else:
        if hasattr(system, "inverted_index") and system.inverted_index:
            t0 = time.perf_counter()
            system.inverted_index.build()
            inverted_index_time = time.perf_counter() - t0
            debug(
                f"[INVERTED INDEX] rebuilt in {inverted_index_time:.4f}s",
                category="store",
            )
        else:
            debug(
                "[INVERTED INDEX] skipped (not available)",
                category="store",
            )

        if hasattr(system, "bm25_ranker") and system.bm25_ranker:
            t0 = time.perf_counter()
            system.bm25_ranker.build_from_memories(system.db.fetch_all())
            bm25_time = time.perf_counter() - t0
            debug(
                f"[BM25] rebuilt in {bm25_time:.4f}s",
                category="store",
            )
        else:
            debug(
                "[BM25] skipped (not available)",
                category="store",
            )

    # ---- Temporal index refresh (batch) ----
    if getattr(system, "temporal_index", None) is not None:
        if bulk:
            debug("[TEMPORAL INDEX] skipped (bulk ingest)", category="store")
        else:
            t0 = time.perf_counter()
            try:
                temporal_count = system.temporal_index.build()
                debug(
                    f"[TEMPORAL INDEX] rebuilt after batch store: {temporal_count} memories",
                    category="store",
                )
            except Exception as e:
                debug(f"[TEMPORAL INDEX] batch refresh failed: {e}")

    # ---- Relationship Building ----
    t0 = time.perf_counter()
    for mem_id, record in zip(ids, records):
        system.relationship_builder.build(
            mem_id,
            record.relationships,
        )

    _graph = getattr(system, "numpy_graph", None)
    if _graph is not None and hasattr(_graph, "mark_dirty"):
        _graph.mark_dirty()

    rel_time = time.perf_counter() - t0
    debug(
        f"[REL BUILD] {rel_time:.4f}s",
        category="store",
    )

    # ---- Cache + Vector Store Add (skip if embedding build is skipped) ----
    if not skip_embedding_build and not system.embedder.skip:
        t0 = time.perf_counter()

        valid_ids = []
        valid_vectors = []

        for mem_id, vector in zip(ids, vectors):
            if vector is None or len(vector) == 0:
                continue
            valid_ids.append(mem_id)
            valid_vectors.append(vector)

        if valid_ids:
            system.embedding_cache.add_many(valid_ids, valid_vectors)
            system.vector_store.store_many(
                valid_ids,
                valid_vectors,
                persist=False,
            )

            if batch_chunks:
                for mem_id, chunks in zip(ids, batch_chunks):
                    if not chunks:
                        continue

                    system.embedding_cache.add_many(
                        [chunk_vector_id(mem_id, k) for k in range(len(chunks))],
                        chunks,
                    )
                    system.vector_store.store_chunk_vectors(mem_id, chunks)

        cache_time = time.perf_counter() - t0
        debug(
            f"[CACHE+ADD] {cache_time:.4f}s",
            category="store",
        )
    else:
        if skip_embedding_build:
            debug(
                "[CACHE+ADD] skipped (using cached FAISS index)",
                category="store",
            )
        else:
            debug(
                "[CACHE+ADD] skipped (embedding disabled)",
                category="store",
            )

    debug("[DB] Insert complete", category="store")

    # ---- FAISS Save (skip if embedding build is skipped or bulk mode) ----
    # In bulk mode the caller saves at shard boundaries. Saving here once per
    # batch means ~1.4M full index serializations at 100M+ — O(n^2) disk.
    if bulk:
        debug("[FAISS SAVE] skipped (bulk ingest)", category="store")
    elif not skip_embedding_build and not system.embedder.skip:
        t0 = time.perf_counter()
        system.vector_store.save()
        save_time = time.perf_counter() - t0
        debug(
            f"[FAISS SAVE] {save_time:.4f}s",
            category="store",
        )
    else:
        if skip_embedding_build:
            debug(
                "[FAISS SAVE] skipped (using cached FAISS index)",
                category="store",
            )
        else:
            debug(
                "[FAISS SAVE] skipped (embedding disabled)",
                category="store",
            )

    # ---- Plugin hook: post-storage (batch) ----
    if system.plugin_manager:
        try:
            system.plugin_manager.memoria_storage_post(
                mem_id=ids,
                text=records,
                metadata=metadatas,
            )
        except Exception as e:
            debug(f"[Plugin] storage_post error: {e}")

    runtime = time.perf_counter() - overall_start
    debug(
        f"[COMPLETE] {len(ids)} memories in {runtime:.2f}s",
        category="store",
    )
    return ids

