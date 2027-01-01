"""
MemorySystem — Main entry point for the memory system.
Facade that delegates to specialized handlers.
"""

import sys

from cache.config import settings
from core.logger import debug
from core.plugin_manager import MemoriaPluginManager

# Import the new internal modules (prefixed with _ to indicate internal)
from system._initializer import initialize_components
from system._query_handler import handle_query
from system._store_handler import handle_store, handle_store_many


class MemorySystem:
    """
    Main entry point for the memory system.
    Thin facade that delegates to specialized handlers.
    All public methods remain unchanged.
    """

    def __init__(self, db, vector_store, embedder, entity_store, llm=None):
        self.db = db
        self.vector_store = vector_store
        self.embedder = embedder
        self.llm = llm

        # ---- Plugin System ----
        # Created and discovered BEFORE components so the extractor,
        # ranking pipeline, router and scheduler receive the manager.
        if getattr(settings, "PLUGIN_ENABLED", True):
            self.plugin_manager = MemoriaPluginManager()
            if getattr(settings, "PLUGIN_AUTO_LOAD", True):
                self.plugin_manager.discover_plugins()
        else:
            self.plugin_manager = None

        # Initialize all components
        # This sets self.attribute_map, self.extractor, self.pruner, etc.
        initialize_components(self, db, vector_store, embedder, entity_store, llm)

        # For backward compatibility with any external code checking these
        self.use_blackboard = getattr(settings, "USE_BLACKBOARD", False)

        # Datasets ingested in bulk live in dataset shards; make them searchable.
        if getattr(settings, "DATASET_AUTO_ATTACH", True):
            try:
                from retrieval.dataset_shards.attach import attach_registered_datasets
                attach_registered_datasets(self)
            except Exception as e:
                debug(f"[attach] dataset shards not attached: {e}")

        # Call startup hook once components exist
        if self.plugin_manager and getattr(settings, "PLUGIN_AUTO_LOAD", True):
            try:
                self.plugin_manager.memoria_on_startup()
            except Exception as e:
                debug(f"[Plugin] Startup hook error: {e}")

        debug("MemorySystem initialized")

    # -------------------------------------
    # Public API - All signatures unchanged
    # -------------------------------------

    def store(self, text, metadata=None, memory_type=None):
        """
        Store a single memory.

        Args:
            text: Memory text
            metadata: Optional metadata dict to merge with extracted metadata
        """
        # Pre-store hook
        if self.plugin_manager:
            try:
                self.plugin_manager.memoria_pre_store(
                    text=text,
                    metadata=metadata,
                )
            except Exception as e:
                debug(f"[Plugin] pre-store hook error: {e}")

        mem_id = handle_store(self, text, metadata=metadata, memory_type=memory_type)

        # Post-store hook
        if self.plugin_manager:
            try:
                self.plugin_manager.memoria_post_store(
                    mem_id=mem_id,
                    text=text,
                    metadata=metadata,
                )
            except Exception as e:
                debug(f"[Plugin] post-store hook error: {e}")

        return mem_id

    def store_many(self, texts, metadatas=None, skip_embedding_build=False, memory_type=None):
        """
        Store multiple memories.

        Args:
            texts: List of memory texts
            metadatas: Optional list of metadata dicts (one per text)
            skip_embedding_build: If True, skip embedding computation and vector store operations
                                  (assumes FAISS index is already loaded from cache).
        """
        # Pre-store hook for batch
        if self.plugin_manager:
            try:
                self.plugin_manager.memoria_pre_store(
                    text=texts,
                    metadata=metadatas,
                )
            except Exception as e:
                debug(f"[Plugin] pre-store hook error: {e}")

        ids = handle_store_many(
            self,
            texts,
            metadatas=metadatas,
            skip_embedding_build=skip_embedding_build, memory_type=memory_type)

        # Post-store hook for batch
        if self.plugin_manager:
            try:
                self.plugin_manager.memoria_post_store(
                    mem_id=ids,
                    text=texts,
                    metadata=metadatas,
                )
            except Exception as e:
                debug(f"[Plugin] post-store hook error: {e}")

        return ids

    def query(self, text):
        """Query the memory system."""
        # Pre-query hook
        if self.plugin_manager:
            try:
                self.plugin_manager.memoria_pre_query(
                    text=text,
                )
            except Exception as e:
                debug(f"[Plugin] pre-query hook error: {e}")

        response = handle_query(self, text)

        # Post-query hook
        if self.plugin_manager:
            try:
                self.plugin_manager.memoria_post_query(
                    text=text,
                    response=response,
                )
            except Exception as e:
                debug(f"[Plugin] post-query hook error: {e}")

        return response

    def ingest_pdf(self, filepath: str, max_pages: int = 100):
        """Ingest a PDF file."""
        return self.pdf_worker.ingest_pdf(filepath, max_pages)

    def ingest_code(self, directory: str, max_files: int = 1000):
        """Ingest a codebase."""
        return self.code_worker.ingest_codebase(directory, max_files)

    def register_embedding(self, mem_id, vector):
        """Register an embedding for a memory."""
        debug("\nREGISTER EMBEDDING")
        debug(mem_id)
        debug(len(vector))
        debug(vector[:5])
        self.embedding_cache.add(mem_id, vector)
        self.vector_store.store(mem_id, vector, persist=True)

    def consolidate(self, threshold: float = None):
        """Run consolidation manually."""
        threshold = threshold if threshold is not None else getattr(settings, "CONSOLIDATE_THRESHOLD", 0.85)
        self.consolidator.run(
            threshold,
            batch_size=getattr(settings, "CONSOLIDATE_BATCH_SIZE", 500),
        )

    def prune(self, dry_run: bool = False) -> dict:
        """Manually run the pruner."""
        return self.pruner.prune_now(dry_run=dry_run)

    def shutdown(self):
        """Stop all query/background executors before plugin hooks and DB close."""
        if getattr(self, "_shutdown_complete", False):
            return
        self._shutdown_complete = True

        scheduler = getattr(self, "scheduler", None)
        if scheduler is not None:
            try:
                scheduler.shutdown(wait=True)
            except Exception as e:
                debug(f"[Scheduler] Shutdown error: {e}")

        # Worker process methods are bound methods, so their owners expose
        # shutdown() for internal executors (Fusion, Hydra, or plugins).
        worker_owners = []
        handlers = getattr(scheduler, "handlers", {}) if scheduler is not None else {}
        worker_owners.extend(
            getattr(handler, "__self__", None) for handler in handlers.values()
        )
        worker_owners.extend(
            getattr(self, "worker_plugins", {}).values()
        )
        seen = set()
        for worker in worker_owners:
            if worker is None or id(worker) in seen:
                continue
            seen.add(id(worker))
            stop = getattr(worker, "shutdown", None)
            if callable(stop):
                try:
                    stop()
                except Exception as e:
                    debug(f"[Worker] Shutdown error: {e}")

        consolidator = getattr(self, "consolidator", None)
        if consolidator is not None:
            try:
                consolidator.stop_auto()
            except Exception as e:
                debug(f"[Consolidator] Shutdown error: {e}")

        pruner = getattr(self, "pruner", None)
        if pruner is not None:
            try:
                pruner.stop(wait=True)
            except Exception as e:
                debug(f"[MemoryPruner] Shutdown error: {e}")

        plugin_manager = getattr(self, "plugin_manager", None)
        if plugin_manager:
            try:
                plugin_manager.memoria_on_shutdown()
            except Exception as e:
                debug(f"[Plugin] Shutdown hook error: {e}")

        db = getattr(self, "db", None)
        if db is not None:
            try:
                db.close()
            except Exception as e:
                debug(f"[Database] Shutdown error: {e}")

    def __del__(self):
        """Destructor – attempt to call shutdown hooks."""
        # Joining executors/threads during interpreter teardown can hang.
        if sys.is_finalizing():
            return
        try:
            self.shutdown()
        except Exception:
            pass
