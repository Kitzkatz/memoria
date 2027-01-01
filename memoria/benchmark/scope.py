"""Shared benchmark corpus isolation and SQLite snapshot helpers."""
from __future__ import annotations


def _clear_feedback_caches(system):
    for name in ("feedback", "relevance_manager"):
        manager = getattr(system, name, None)
        clear = getattr(manager, "clear_scope", None)
        if callable(clear):
            clear()


def _clear_entity_caches(system):
    resolver = getattr(system, "entity_resolver", None)
    clear = getattr(resolver, "clear_cache", None)
    if callable(clear):
        clear()
    builder = getattr(system, "relationship_builder", None)
    cache = getattr(builder, "_entity_cache", None)
    if hasattr(cache, "clear"):
        cache.clear()


def clear_scope_state(controller, *, label="benchmark"):
    system = controller.system
    db = system.db
    conn = getattr(db, "conn", None)
    if conn is not None and hasattr(conn, "conn"):
        conn = conn.conn
    if conn is None:
        raise AttributeError("No connection found on db object")

    from retrieval.fts5_index import FTS_TABLE, is_fts5_internal_table
    conn.execute("PRAGMA foreign_keys = OFF")
    tables = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    for (name,) in tables:
        # Clear the FTS virtual table explicitly. Its shadow tables must not be
        # deleted directly; compressed-view databases have no delete triggers.
        if name == FTS_TABLE:
            conn.execute(f"DELETE FROM {FTS_TABLE}")
            continue
        if is_fts5_internal_table(name):
            continue
        conn.execute(f'DELETE FROM "{name}"')
        try:
            conn.execute("DELETE FROM sqlite_sequence WHERE name=?", (name,))
        except Exception:
            pass
    conn.execute("PRAGMA foreign_keys = ON")
    conn.commit()

    vector_store = getattr(system, "vector_store", None)
    if callable(getattr(vector_store, "reset", None)):
        vector_store.reset()
    embedding_cache = getattr(system, "embedding_cache", None)
    if callable(getattr(embedding_cache, "clear", None)):
        embedding_cache.clear()

    bm25 = getattr(system, "bm25_ranker", None)
    if callable(getattr(bm25, "build", None)):
        try:
            bm25.build([], doc_ids=[])
        except TypeError:
            bm25.build([])
    inverted = getattr(system, "inverted_index", None)
    if callable(getattr(inverted, "build", None)):
        inverted.build([])
    temporal = getattr(system, "temporal_index", None)
    if callable(getattr(temporal, "build", None)):
        temporal.build()
    graph = getattr(system, "numpy_graph", None)
    if callable(getattr(graph, "rebuild", None)):
        graph.rebuild()
        if hasattr(graph, "_dirty"):
            graph._dirty = False
    tfidf = getattr(system, "tfidf", None)
    if callable(getattr(tfidf, "build", None)):
        try:
            tfidf.build([], doc_ids=[])
        except TypeError:
            tfidf.build([])
    _clear_entity_caches(system)
    _clear_feedback_caches(system)


def snapshot_database(controller, destination):
    """Use SQLite backup API so committed WAL pages are included."""
    from pathlib import Path
    from db.connection import sqlite3 as db_sqlite3
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    db = controller.system.db
    source = db.conn
    lock = getattr(db, "lock", None)
    def backup():
        for suffix in ("", "-wal", "-shm"):
            Path(str(destination) + suffix).unlink(missing_ok=True)
        target = db_sqlite3.connect(str(destination))
        try:
            source.backup(target)
            target.commit()
        finally:
            target.close()
    if lock is None:
        backup()
    else:
        with lock:
            backup()


def restore_database_snapshot(controller, source_path, settings):
    """Replace the active DB and remove stale WAL/SHM sidecars."""
    import shutil
    from pathlib import Path
    from db.connection import DBConnection
    source_path = Path(source_path)
    active_path = Path(settings.DB_PATH)
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    db = controller.system.db
    current = getattr(db, "_conn", None)
    if current is not None:
        current.close()
    for suffix in ("", "-wal", "-shm"):
        Path(str(active_path) + suffix).unlink(missing_ok=True)
    shutil.copy2(source_path, active_path)
    db._conn = DBConnection()
    vector_store = getattr(controller.system, "vector_store", None)
    if callable(getattr(vector_store, "reset", None)):
        vector_store.reset()
    embedding_cache = getattr(controller.system, "embedding_cache", None)
    if callable(getattr(embedding_cache, "clear", None)):
        embedding_cache.clear()
    _clear_entity_caches(controller.system)
    _clear_feedback_caches(controller.system)
    tfidf = getattr(controller.system, "tfidf", None)
    if tfidf is not None:
        from system._initializer import _build_tfidf
        _build_tfidf(db, target=tfidf)
