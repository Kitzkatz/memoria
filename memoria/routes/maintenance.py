from fastapi import APIRouter, HTTPException
import time

from memory.controller_instance import controller as mc
from core.logger import debug, info, error
from ingestion.text_policy import reembed_rows

router = APIRouter(
    prefix="/maintenance",
    tags=["Maintenance"]
)




# -----------------------------------------
# REBUILD INDEX
# -----------------------------------------

@router.post("/rebuild_index")
def rebuild_index():
    """Rebuild the FAISS index from the database."""
    try:
        start = time.perf_counter()

        system = mc.system
        db = system.db
        vector = system.vector_store
        embedder = system.embedder

        debug("[MAINTENANCE] Starting index rebuild...", category="maintenance")

        if getattr(embedder, "skip", False):
            raise HTTPException(
                status_code=400,
                detail="Embedding is disabled; refusing to rebuild (would empty the index)",
            )

        # Embed everything first. The live index is not touched until every
        # embedding has succeeded, so a failure here leaves search working.
        rows = db.fetch_all()
        (
            ids, vectors, chunk_vectors, cache_ids, cache_vectors,
        ) = reembed_rows(embedder, rows)

        # Build the new index off to the side and swap it in atomically
        # (also drops ghost vectors for rows that no longer exist).
        if chunk_vectors:
            rebuilt = vector.replace_all(ids, vectors, chunk_vectors=chunk_vectors)
        else:
            rebuilt = vector.replace_all(ids, vectors)

        # Keep the embedding cache consistent with the rebuilt index.
        cache = getattr(system, "embedding_cache", None)
        if cache is not None and ids:
            cache.add_many(cache_ids, cache_vectors)

        elapsed = time.perf_counter() - start

        info(f"[MAINTENANCE] Rebuilt {rebuilt} vectors in {elapsed:.2f}s", category="maintenance")

        return {
            "status": "complete",
            "rebuilt": rebuilt,
            "db_rows": db.count(),
            "vector_rows": vector.count(),
            "synced": rebuilt == db.count() == vector.count(),
            "seconds": round(elapsed, 3)
        }

    except HTTPException:
        raise

    except Exception as e:
        error(f"[MAINTENANCE] Rebuild error: {e}", category="maintenance")
        raise HTTPException(status_code=500, detail=str(e))


# -----------------------------------------
# VERIFY
# -----------------------------------------

@router.get("/verify")
def verify():
    """Verify database and vector store are in sync."""
    try:
        system = mc.system
        db = system.db
        vector = system.vector_store

        db_count = db.count()
        vec_count = vector.count()

        return {
            "db_rows": db_count,
            "vector_rows": vec_count,
            "synced": db_count == vec_count
        }

    except Exception as e:
        error(f"[MAINTENANCE] Verify error: {e}", category="maintenance")
        raise HTTPException(status_code=500, detail=str(e))


# -----------------------------------------
# RESET INDEX
# -----------------------------------------

@router.post("/reset_index")
def reset_index():
    """Reset the FAISS index (removes all vectors)."""
    try:
        system = mc.system
        vector = system.vector_store

        vector.reset()
        vector.save()

        info("[MAINTENANCE] Index reset", category="maintenance")

        return {
            "status": "reset",
            "vectors": vector.count()
        }

    except Exception as e:
        error(f"[MAINTENANCE] Reset error: {e}", category="maintenance")
        raise HTTPException(status_code=500, detail=str(e))


# -----------------------------------------
# FORCE SAVE
# -----------------------------------------

@router.post("/save")
def save():
    """Force save the vector index."""
    try:
        system = mc.system
        vector = system.vector_store

        vector.save()

        debug("[MAINTENANCE] Force save complete", category="maintenance")

        return {
            "status": "saved",
            "vectors": vector.count()
        }

    except Exception as e:
        error(f"[MAINTENANCE] Save error: {e}", category="maintenance")
        raise HTTPException(status_code=500, detail=str(e))


# -----------------------------------------
# CLEANUP
# -----------------------------------------

@router.post("/cleanup")
def cleanup(dry_run: bool = True):
    """Run maintenance cleanup (prune old entries, etc.)."""
    try:
        system = mc.system

        # Run pruner if available
        if hasattr(system, 'pruner'):
            result = system.pruner.prune_now(dry_run=dry_run)
            return {
                "status": "complete",
                "dry_run": dry_run,
                "pruned": result.get("pruned", 0),
                "total": result.get("total", 0),
            }
        else:
            return {
                "status": "skipped",
                "message": "Pruner not available"
            }

    except Exception as e:
        error(f"[MAINTENANCE] Cleanup error: {e}", category="maintenance")
        raise HTTPException(status_code=500, detail=str(e))


# -----------------------------------------
# CONSOLIDATE
# -----------------------------------------

@router.post("/consolidate")
def consolidate(threshold: float = 0.85, dry_run: bool = True):
    """Run consolidation on duplicate memories."""
    try:
        system = mc.system

        if hasattr(system, 'consolidator'):
            result = system.consolidator.run(
                threshold=threshold,
                dry_run=dry_run
            )
            return {
                "status": "complete",
                "dry_run": dry_run,
                "threshold": threshold,
                "result": result
            }
        else:
            return {
                "status": "skipped",
                "message": "Consolidator not available"
            }

    except Exception as e:
        error(f"[MAINTENANCE] Consolidate error: {e}", category="maintenance")
        raise HTTPException(status_code=500, detail=str(e))


# -----------------------------------------
# REBUILD CACHE
# -----------------------------------------

@router.post("/rebuild_cache")
def rebuild_cache():
    """Rebuild the embedding cache."""
    try:
        start = time.perf_counter()

        system = mc.system
        db = system.db
        vector = system.vector_store
        cache = system.embedding_cache

        cache.rebuild(db, vector)

        elapsed = time.perf_counter() - start

        return {
            "status": "complete",
            "cache_size": cache.count(),
            "seconds": round(elapsed, 3)
        }

    except Exception as e:
        error(f"[MAINTENANCE] Rebuild cache error: {e}", category="maintenance")
        raise HTTPException(status_code=500, detail=str(e))
