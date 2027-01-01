from datetime import datetime, timedelta, timezone

from cache.config import settings
from db.crud import _transaction
from db.schema import TYPE_TABLES


def _sync_shadow_importance(conn, mem_id=None):
    """
    Copy importance from the canonical `memories` row into the typed shadow
    tables (memories_<type>), which fetch_many_by_type() orders by.
    """
    for table in TYPE_TABLES:
        if mem_id is None:
            conn.execute(f"""
                UPDATE memories_{table}
                SET importance = (SELECT m.importance FROM memories m
                                  WHERE m.id = memories_{table}.id)
                WHERE EXISTS (SELECT 1 FROM memories m
                              WHERE m.id = memories_{table}.id
                                AND m.importance != memories_{table}.importance)
            """)
        else:
            conn.execute(f"""
                UPDATE memories_{table}
                SET importance = (SELECT m.importance FROM memories m
                                  WHERE m.id = memories_{table}.id)
                WHERE id = ?
            """, (int(mem_id),))


def touch(conn, mem_id, delta_importance=None):
    """Update last_accessed and boost importance (capped at 1.0)."""
    if delta_importance is None:
        delta_importance = float(getattr(settings, "IMPORTANCE_DELTA", 0.01))
    with _transaction(conn):
        conn.execute("""
            UPDATE memories
            SET
                last_accessed = ?,
                importance = MIN(1.0, importance + ?)
            WHERE id = ?
        """, (
            datetime.now(timezone.utc).isoformat(),
            delta_importance,
            int(mem_id)
        ))
        _sync_shadow_importance(conn, mem_id)


def decay_memories(conn, decay_rate=None, decay_days=None):
    """Decay importance of memories not accessed within the configured age."""
    if decay_rate is None:
        decay_rate = float(getattr(settings, "MEMORY_DECAY_RATE", 0.001))
    if decay_days is None:
        decay_days = max(1, int(getattr(settings, "MEMORY_DECAY_DAYS", 30)))
    # Timestamps are stored as ISO-8601 with a 'T'; compare against a cutoff in
    # the same format (SQLite's datetime() uses a space and skews by a day).
    cutoff = (datetime.now(timezone.utc) - timedelta(days=decay_days)).isoformat()
    with _transaction(conn):
        conn.execute("""
            UPDATE memories
            SET importance = CASE
                WHEN importance > 0.1 THEN MAX(0.1, importance - ?)
                ELSE importance
            END
            WHERE COALESCE(last_accessed, created_at) < ?
        """, (decay_rate, cutoff))
        _sync_shadow_importance(conn)


def schema(conn):
    """Get the schema of the memories table."""
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(memories)")
    return [dict(r) for r in cur.fetchall()]


def integrity_check(conn):
    """Run SQLite integrity check."""
    cur = conn.cursor()
    cur.execute("PRAGMA integrity_check")
    return cur.fetchone()[0]


def sanity_check(conn):
    """Get DB stats."""
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM memories")
    db_count = cur.fetchone()[0]

    cur.execute("PRAGMA table_info(memories)")
    schema = cur.fetchall()

    return {
        "db_count": db_count,
        "columns": [c[1] for c in schema]
    }
