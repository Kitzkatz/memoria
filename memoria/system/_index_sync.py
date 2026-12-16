"""
Index synchronization for memory updates and deletes.

MemoryDB.update()/delete() only touch SQLite. These helpers bring the
derived retrieval structures (FAISS vector, embedding cache, BM25,
inverted index, temporal index, graph) back in line with the DB.

Every step is optional and guarded: a system that lacks an index, or an
index that fails to sync, never breaks the update/delete itself. The DB row
is only fetched when at least one index actually needs it.
"""

from core.logger import debug
from ingestion.text_policy import embed_memory
from retrieval.chunk_ids import chunk_vector_id

# Fields whose change affects text-derived indexes / embeddings.
_TEXT_FIELDS = {"text", "normalized_text", "tokens", "token_count"}


def _has(obj, name):
    return obj is not None and hasattr(obj, name)


def _rebuild_tfidf_bounded(db, tfidf):
    """Refresh the bounded TF-IDF sample without materializing the corpus."""
    from system._initializer import _build_tfidf
    _build_tfidf(db, target=tfidf)


def sync_indexes_after_update(system, mem_id, changed_fields):
    """Refresh derived indexes after db.update(mem_id, **changed_fields)."""
    if system is None:
        return

    changed = set(changed_fields or [])
    text_changed = bool(changed & _TEXT_FIELDS)
    metadata_changed = "metadata" in changed

    if not (text_changed or metadata_changed):
        return

    inverted = getattr(system, "inverted_index", None)
    bm25 = getattr(system, "bm25_ranker", None)
    tfidf = getattr(system, "tfidf", None)
    temporal = getattr(system, "temporal_index", None)
    vector_store = getattr(system, "vector_store", None)
    embedding_cache = getattr(system, "embedding_cache", None)
    embedder = getattr(system, "embedder", None)
    db = getattr(system, "db", None)

    can_embed = (
        text_changed
        and _has(embedder, "embed")
        and (_has(vector_store, "store") or _has(embedding_cache, "add"))
    )

    needs_row = (
        (text_changed and (_has(inverted, "build") or _has(bm25, "add_memory") or tfidf is not None))
        or can_embed
        or (temporal is not None and _has(temporal, "add"))
    )

    if not needs_row or not _has(db, "fetch"):
        return

    row = db.fetch(mem_id)
    if not row:
        return

    # ---- TF-IDF update before inverted postings are replaced. ----
    if text_changed and tfidf is not None:
        try:
            if inverted is None or not getattr(inverted, "_built", False):
                _rebuild_tfidf_bounded(db, tfidf)
            else:
                old_terms = [term for term, docs in inverted.positional_index.items() if mem_id in docs]
                tfidf.remove_document(mem_id, old_terms)
                tfidf.add_documents([mem_id], [row.get("tokens") or []])
        except Exception as e:
            debug(f"[INDEX SYNC] TF-IDF refresh failed for {mem_id}: {e}")

    # ---- Inverted index (build() is its update/reconciliation path) ----
    if text_changed and _has(inverted, "build"):
        try:
            if (
                _has(inverted, "remove_memory")
                and _has(inverted, "add_memory")
                and getattr(inverted, "_built", False)
            ):
                # Replace just this document instead of re-indexing all.
                inverted.remove_memory(mem_id)
                inverted.add_memory(row)
            else:
                inverted.build()
        except Exception as e:
            debug(f"[INDEX SYNC] inverted index refresh failed for {mem_id} ({e}); rebuilding")
            try:
                inverted.build()
            except Exception as e2:
                debug(f"[INDEX SYNC] inverted index rebuild failed for {mem_id}: {e2}")

    # ---- BM25 (add_memory replaces an existing document) ----
    if text_changed and bm25 is not None:
        try:
            if _has(bm25, "add_memory") and getattr(bm25, "_built", False):
                if not bm25.add_memory(row) and _has(bm25, "build_from_memories"):
                    bm25.build_from_memories(db.fetch_all())
            elif _has(bm25, "build_from_memories"):
                bm25.build_from_memories(db.fetch_all())
        except Exception as e:
            debug(f"[INDEX SYNC] BM25 refresh failed for {mem_id}: {e}")

    # ---- Temporal index (add() replaces an existing entry) ----
    if temporal is not None and _has(temporal, "add"):
        try:
            temporal.add(
                mem_id,
                row.get("created_at"),
                row.get("updated_at"),
                row.get("metadata") or {},
            )
        except Exception as e:
            debug(f"[INDEX SYNC] temporal refresh failed for {mem_id}: {e}")

    # ---- Embedding: re-embed, replace FAISS vector and cache entry ----
    if can_embed:
        try:
            # Always embed normalized_text, exactly like the store path.
            # db.update() now keeps it consistent with a changed text.
            source_text = row.get("normalized_text") or row.get("text")

            if source_text:
                # Same truncation/chunking policy as the store path.
                embedded = embed_memory(embedder, source_text)
                vec = embedded.vector if embedded is not None else []

                if _has(vector_store, "remove") and _has(vector_store, "store"):
                    # remove() also drops stale chunk vectors.
                    vector_store.remove(mem_id)

                    if (
                        embedded is not None
                        and embedded.chunked
                        and _has(vector_store, "store_with_chunks")
                    ):
                        vector_store.store_with_chunks(
                            mem_id, vec, embedded.chunks, persist=True
                        )
                    else:
                        vector_store.store(mem_id, vec, persist=True)

                if _has(embedding_cache, "remove_chunks"):
                    embedding_cache.remove_chunks(mem_id)

                if _has(embedding_cache, "add"):
                    embedding_cache.add(mem_id, vec)

                if (
                    embedded is not None
                    and embedded.chunked
                    and _has(embedding_cache, "add_many")
                ):
                    embedding_cache.add_many(
                        [chunk_vector_id(mem_id, k) for k in range(len(embedded.chunks))],
                        embedded.chunks,
                    )
        except Exception as e:
            debug(f"[INDEX SYNC] embedding refresh failed for {mem_id}: {e}")


def sync_indexes_after_delete(system, mem_id):
    """Drop a deleted memory from every derived index."""
    if system is None:
        return

    vector_store = getattr(system, "vector_store", None)
    embedding_cache = getattr(system, "embedding_cache", None)
    inverted = getattr(system, "inverted_index", None)
    bm25 = getattr(system, "bm25_ranker", None)
    temporal = getattr(system, "temporal_index", None)
    tfidf = getattr(system, "tfidf", None)
    db = getattr(system, "db", None)

    if tfidf is not None:
        try:
            if inverted is None or not getattr(inverted, "_built", False):
                _rebuild_tfidf_bounded(db, tfidf)
            else:
                old_terms = [term for term, docs in inverted.positional_index.items() if mem_id in docs]
                tfidf.remove_document(mem_id, old_terms)
        except Exception as e:
            debug(f"[INDEX SYNC] TF-IDF removal failed for {mem_id}: {e}")

    if _has(vector_store, "remove"):
        try:
            vector_store.remove(mem_id)
            if _has(vector_store, "save"):
                vector_store.save()
        except Exception as e:
            debug(f"[INDEX SYNC] FAISS removal failed for {mem_id}: {e}")

    if _has(embedding_cache, "remove"):
        try:
            if _has(embedding_cache, "remove_chunks"):
                embedding_cache.remove_chunks(mem_id)
            embedding_cache.remove(mem_id)
        except Exception as e:
            debug(f"[INDEX SYNC] embedding cache removal failed for {mem_id}: {e}")

    if _has(temporal, "remove"):
        try:
            temporal.remove(mem_id)
        except Exception as e:
            debug(f"[INDEX SYNC] temporal removal failed for {mem_id}: {e}")

    # Lexical indexes: drop just this document (O(vocabulary)) instead of
    # re-tokenising the whole corpus. Anything unexpected falls back to the
    # original full rebuild from active rows.
    if _has(inverted, "build"):
        try:
            if _has(inverted, "remove_memory") and getattr(inverted, "_built", False):
                inverted.remove_memory(mem_id)
            else:
                inverted.build()
        except Exception as e:
            debug(f"[INDEX SYNC] inverted index removal failed ({e}); rebuilding")
            try:
                inverted.build()
            except Exception as e2:
                debug(f"[INDEX SYNC] inverted index rebuild failed: {e2}")

    if _has(bm25, "build_from_memories") and _has(db, "fetch_all"):
        try:
            if _has(bm25, "remove_memory") and getattr(bm25, "_built", False):
                bm25.remove_memory(mem_id)
            else:
                bm25.build_from_memories(db.fetch_all())
        except Exception as e:
            debug(f"[INDEX SYNC] BM25 removal failed ({e}); rebuilding")
            try:
                bm25.build_from_memories(db.fetch_all())
            except Exception as e2:
                debug(f"[INDEX SYNC] BM25 rebuild failed: {e2}")


def sync_indexes_after_bulk_delete(system, mem_ids):
    """
    One-pass cleanup after many deletes (pruning, consolidation).

    FAISS / embedding cache are handled by the caller; this refreshes the
    lexical and temporal indexes once instead of once per row.
    """
    if system is None or not mem_ids:
        return

    inverted = getattr(system, "inverted_index", None)
    bm25 = getattr(system, "bm25_ranker", None)
    temporal = getattr(system, "temporal_index", None)
    tfidf = getattr(system, "tfidf", None)
    db = getattr(system, "db", None)

    if tfidf is not None:
        try:
            if inverted is None or not getattr(inverted, "_built", False):
                _rebuild_tfidf_bounded(db, tfidf)
            else:
                terms_by_id = {int(memory_id): [] for memory_id in mem_ids}
                for term, docs in inverted.positional_index.items():
                    for memory_id in terms_by_id:
                        if memory_id in docs: terms_by_id[memory_id].append(term)
                tfidf.remove_documents(mem_ids, terms_by_id)
        except Exception as e:
            debug(f"[INDEX SYNC] TF-IDF bulk removal failed: {e}")

    if _has(temporal, "remove"):
        for mem_id in mem_ids:
            try:
                temporal.remove(mem_id)
            except Exception as e:
                debug(f"[INDEX SYNC] temporal removal failed for {mem_id}: {e}")

    if _has(inverted, "build"):
        try:
            inverted.build()
        except Exception as e:
            debug(f"[INDEX SYNC] inverted index rebuild failed: {e}")

    if _has(bm25, "build_from_memories") and _has(db, "fetch_all"):
        try:
            bm25.build_from_memories(db.fetch_all())
        except Exception as e:
            debug(f"[INDEX SYNC] BM25 rebuild failed: {e}")
