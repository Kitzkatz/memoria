"""
Disk-resident cache of second-embedder document vectors.

Vectors live in the same SQLite file as the memories (``memory_embeddings_2``),
so they follow the database when an adapter swaps it, add nothing to the
Python heap, and are never loaded wholesale: only the few dozen candidates of
the current query are read back.

Safety
------
* ``model_key`` records which embedder + text options produced the vectors.
  Changing ``SECOND_EMBEDDER_PATH`` (or prefix / field / truncation) wipes the
  stale vectors instead of silently mixing two vector spaces.
* Triggers drop a vector when its memory is deleted or its text changes.
* Plain tables (no virtual/shadow tables), so the repo's "wipe every table"
  helpers handle it correctly: clearing memories clears the vectors.
"""

from __future__ import annotations

import threading
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

TABLE = "memory_embeddings_2"
META = "memory_embeddings_2_meta"
_SQL_VARS = 400  # stay well below SQLite's variable limit on old builds

_DDL = (
    f"""CREATE TABLE IF NOT EXISTS {TABLE} (
        memory_id INTEGER PRIMARY KEY,
        dim       INTEGER NOT NULL,
        vec       BLOB    NOT NULL
    )""",
    f"""CREATE TABLE IF NOT EXISTS {META} (
        key   TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )""",
    f"""CREATE TRIGGER IF NOT EXISTS memory_embeddings_2_ad
        AFTER DELETE ON memories
        BEGIN DELETE FROM {TABLE} WHERE memory_id = old.id; END""",
    f"""CREATE TRIGGER IF NOT EXISTS memory_embeddings_2_au
        AFTER UPDATE OF text, normalized_text ON memories
        BEGIN DELETE FROM {TABLE} WHERE memory_id = old.id; END""",
)


def _chunks(items: Sequence, size: int = _SQL_VARS):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def ensure_store(conn, model_key: str, lock=None) -> bool:
    """Create the tables/triggers and drop vectors from a different model.

    Idempotent. Returns True when stale vectors were discarded.
    """
    lock = lock or threading.RLock()
    with lock:
        for ddl in _DDL:
            conn.execute(ddl)
        row = conn.execute(f"SELECT value FROM {META} WHERE key='model_key'").fetchone()
        stale = row is not None and row[0] != model_key
        if stale:
            conn.execute(f"DELETE FROM {TABLE}")
        if row is None or stale:
            conn.execute(
                f"INSERT OR REPLACE INTO {META}(key, value) VALUES('model_key', ?)",
                (model_key,),
            )
        conn.commit()
    return stale


def drop_store(conn, lock=None) -> None:
    """Remove the vectors, metadata and triggers (undo of ``ensure_store``)."""
    lock = lock or threading.RLock()
    with lock:
        conn.execute("DROP TRIGGER IF EXISTS memory_embeddings_2_ad")
        conn.execute("DROP TRIGGER IF EXISTS memory_embeddings_2_au")
        conn.execute(f"DROP TABLE IF EXISTS {TABLE}")
        conn.execute(f"DROP TABLE IF EXISTS {META}")
        conn.commit()


def count(conn) -> int:
    return int(conn.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0])


def get_vectors(conn, ids: Iterable[int], dim: int | None = None) -> Dict[int, np.ndarray]:
    """Return ``{memory_id: float32 vector}`` for the ids that are cached.

    Rows whose dimension disagrees with ``dim`` (when given) are ignored.
    """
    ids = [int(i) for i in ids]
    found: Dict[int, np.ndarray] = {}
    for chunk in _chunks(ids):
        marks = ",".join("?" for _ in chunk)
        for row in conn.execute(
            f"SELECT memory_id, dim, vec FROM {TABLE} WHERE memory_id IN ({marks})", chunk
        ):
            if dim is not None and int(row[1]) != dim:
                continue
            found[int(row[0])] = np.frombuffer(row[2], dtype=np.float32)
    return found


def put_vectors(conn, ids: Sequence[int], vectors: np.ndarray, lock=None) -> None:
    """Upsert float32 vectors (``vectors`` is ``len(ids) x dim``)."""
    if len(ids) == 0:
        return
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    dim = int(vectors.shape[1])
    rows: List[Tuple[int, int, bytes]] = [
        (int(i), dim, vectors[k].tobytes()) for k, i in enumerate(ids)
    ]
    lock = lock or threading.RLock()
    with lock:
        conn.executemany(
            f"INSERT OR REPLACE INTO {TABLE}(memory_id, dim, vec) VALUES (?,?,?)", rows
        )
        conn.commit()


def missing_ids(conn, limit: int | None = None) -> List[int]:
    """Live memory ids that have no vector yet (ascending)."""
    sql = (
        f"SELECT m.id FROM memories m LEFT JOIN {TABLE} e ON e.memory_id = m.id "
        "WHERE m.tombstone = 0 AND e.memory_id IS NULL ORDER BY m.id"
    )
    if limit:
        sql += f" LIMIT {int(limit)}"
    return [int(r[0]) for r in conn.execute(sql)]


def fetch_texts(conn, ids: Sequence[int], field: str) -> Dict[int, str]:
    """Texts for ``ids`` from ``memories`` (``field`` is 'text' or 'normalized_text')."""
    column = "normalized_text" if field == "normalized_text" else "text"
    out: Dict[int, str] = {}
    for chunk in _chunks([int(i) for i in ids]):
        marks = ",".join("?" for _ in chunk)
        for row in conn.execute(
            f"SELECT id, {column}, text FROM memories WHERE id IN ({marks}) AND tombstone = 0",
            chunk,
        ):
            out[int(row[0])] = (row[1] or row[2] or "")
    return out
