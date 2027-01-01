import json
from contextlib import contextmanager
from datetime import datetime, timezone
import sqlite3

from core.logger import debug
from db.schema import TYPE_TABLES


_VALID_TYPES = frozenset(TYPE_TABLES) | {"general"}
_IN_CHUNK = 900


def _valid_type(mem_type: str) -> bool:
    return mem_type in _VALID_TYPES


def _importance(value, default=0.5) -> float:
    """Importance as float; only None falls back (0.0 is a real value)."""
    return float(default if value is None else value)


@contextmanager
def _transaction(conn):
    """
    Commit-or-rollback block that is atomic in both connection modes.

    `with conn:` alone is NOT atomic when the connection is in autocommit mode
    (isolation_level=None, used for sqlite-zstd): every statement commits on
    its own.  In that mode an explicit BEGIN IMMEDIATE is issued instead.
    """
    if conn.isolation_level is None and not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            conn.rollback()
            raise
        else:
            conn.commit()
    else:
        with conn:
            yield


def _with_derived_fields(kwargs):
    """Recompute derived text fields only when the caller did not supply them."""
    values = dict(kwargs)
    text = values.get("text")
    if text is not None:
        normalized = values.get("normalized_text")
        if normalized is None:
            normalized = " ".join(str(text).lower().split())
            values["normalized_text"] = normalized
        tokens = values.get("tokens")
        if tokens is None:
            tokens = str(normalized).split()
            values["tokens"] = tokens
        if values.get("token_count") is None:
            values["token_count"] = len(tokens)
    return values


def _prepare_insert_rows(records, start_id, now):
    """Prepare canonical memory rows and their typed shadow-table mirrors."""
    ids = []
    rows = []
    type_rows = []
    for offset, record in enumerate(records):
        mem_type = record.memory_type or "general"
        if not _valid_type(mem_type):
            raise ValueError(f"Invalid memory_type: {mem_type!r}")
        mem_id = int(start_id) + offset
        normalized_text = record.normalized_text or record.text
        tokens = record.tokens or normalized_text.split()
        token_count = record.token_count or len(tokens)
        data = (
            mem_id,
            record.text,
            normalized_text,
            json.dumps(tokens),
            int(token_count),
            mem_type,
            json.dumps(record.metadata or {}),
            json.dumps(record.entities or []),
            json.dumps(record.relationships or []),
            _importance(record.importance),
            now,
            now,
            0,
        )
        ids.append(mem_id)
        rows.append(data)
        if mem_type != "general":
            type_rows.append((f"memories_{mem_type}", data))
    return ids, rows, type_rows


def _next_memory_id(cur) -> int:
    """Allocate above live IDs and SQLite's AUTOINCREMENT high-water mark."""
    cur.execute("SELECT COALESCE(MAX(id), 0) FROM memories")
    live_max = int(cur.fetchone()[0] or 0)
    sequence_max = 0
    try:
        cur.execute(
            "SELECT COALESCE(MAX(seq), 0) FROM sqlite_sequence "
            "WHERE name LIKE 'memories%'"
        )
        sequence_max = int(cur.fetchone()[0] or 0)
    except sqlite3.OperationalError:
        pass
    return max(live_max, sequence_max) + 1


def _insert_prepared_rows(cur, rows, type_rows):
    """Insert prepared main-table and type-table rows without committing."""
    cur.executemany("""
        INSERT INTO memories (
            id,
            text,
            normalized_text,
            tokens,
            token_count,
            memory_type,
            metadata,
            entities,
            relationships,
            importance,
            created_at,
            last_accessed,
            tombstone
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, rows)

    for table, data in type_rows:
        cur.execute(f"""
            INSERT INTO {table} (
                id,
                text,
                normalized_text,
                tokens,
                token_count,
                memory_type,
                metadata,
                entities,
                relationships,
                importance,
                created_at,
                last_accessed,
                tombstone
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, data)


def insert(conn, lock, record):
    """Insert one memory and its type-table mirror atomically."""
    with lock:
        if getattr(conn, "in_transaction", False):
            raise RuntimeError("insert() cannot run inside an existing transaction")
        cur = conn.cursor()
        mem_type = record.memory_type or "general"
        if not _valid_type(mem_type): raise ValueError(f"Invalid memory_type: {mem_type!r}")
        now = datetime.now(timezone.utc).isoformat()
        normalized_text = record.normalized_text or record.text
        tokens = record.tokens or normalized_text.split()
        values = (record.text, normalized_text, json.dumps(tokens), int(record.token_count or len(tokens)),
                  mem_type, json.dumps(record.metadata or {}), json.dumps(record.entities or []),
                  json.dumps(record.relationships or []), _importance(record.importance), now, now, 0)
        cur.execute("BEGIN IMMEDIATE")
        try:
            memory_id = _next_memory_id(cur)
            cur.execute("""INSERT INTO memories (id,text,normalized_text,tokens,token_count,memory_type,metadata,entities,relationships,importance,created_at,last_accessed,tombstone) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""", (memory_id, *values))
            if mem_type != "general":
                cur.execute(f"""INSERT INTO memories_{mem_type} (id,text,normalized_text,tokens,token_count,memory_type,metadata,entities,relationships,importance,created_at,last_accessed,tombstone) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""", (memory_id, *values))
            conn.commit()
            return memory_id
        except Exception:
            conn.rollback()
            raise


def insert_many(conn, lock, records):
    """Insert a batch of memories and type-table mirrors atomically."""
    records = list(records)
    if not records: return []
    with lock:
        if getattr(conn, "in_transaction", False):
            raise RuntimeError("insert_many() cannot run inside an existing transaction")
        cur = conn.cursor(); now = datetime.now(timezone.utc).isoformat()
        cur.execute("BEGIN IMMEDIATE")
        try:
            next_id = _next_memory_id(cur)
            ids, rows, type_rows = _prepare_insert_rows(records, next_id, now)
            _insert_prepared_rows(cur, rows, type_rows)
            conn.commit()
            return ids
        except Exception:
            conn.rollback()
            raise


def insert_many_with_checkpoint(
    conn,
    lock,
    records,
    dataset_id,
    source_ids,
    source_path,
    source_fingerprint,
    committed_records,
    last_source_id=None,
    *,
    _test_fail_at=None,
):
    """
    Atomically insert memories, source mappings, and ingestion checkpoint.

    records and source_ids must have identical lengths and matching order.

    committed_records is the total number of successfully emitted source
    records consumed through this batch, not merely this batch's size.

    _test_fail_at is an internal fault-injection hook for transaction tests.
    """
    records = list(records)
    source_ids = [str(source_id) for source_id in source_ids]

    if len(records) != len(source_ids):
        raise ValueError(
            "records and source_ids must have identical lengths"
        )

    if not dataset_id or not source_path or not source_fingerprint:
        raise ValueError(
            "dataset_id, source_path, and source_fingerprint are required"
        )

    if not isinstance(committed_records, int) or committed_records < 0:
        raise ValueError("committed_records must be a non-negative integer")

    if len(set(source_ids)) != len(source_ids):
        raise ValueError("Duplicate source IDs within ingestion batch")

    if not records:
        raise ValueError("Empty ingestion batches are not supported")

    now = datetime.now(timezone.utc).isoformat()

    with lock:
        cur = conn.cursor()

        try:
            # Explicit transaction works with both implicit-transaction
            # SQLite and sqlite-zstd's autocommit connection mode.
            if conn.in_transaction:
                raise RuntimeError(
                    "Cannot begin ingestion transaction: "
                    "connection already has an active transaction"
                )

            cur.execute("BEGIN IMMEDIATE")

            cur.execute("""
                SELECT source_path, source_fingerprint, committed_records
                FROM ingestion_checkpoints
                WHERE dataset_id=?
            """, (dataset_id,))

            checkpoint = cur.fetchone()

            if checkpoint is not None:
                if checkpoint["source_path"] != source_path:
                    raise ValueError("Ingestion source path mismatch")

                if checkpoint["source_fingerprint"] != source_fingerprint:
                    raise ValueError("Ingestion source fingerprint mismatch")

                previous_count = int(checkpoint["committed_records"])

                if committed_records < previous_count:
                    raise ValueError(
                        "Checkpoint cannot move backwards: "
                        f"{committed_records} < {previous_count}"
                    )

            else:
                previous_count = 0

            expected_count = previous_count + len(records)
            if committed_records != expected_count:
                raise ValueError(
                    "Checkpoint must advance by exactly the committed batch size: "
                    f"expected {expected_count}, got {committed_records}"
                )
            if last_source_id is not None and str(last_source_id) != source_ids[-1]:
                raise ValueError(
                    "last_source_id must match the final source ID in the batch"
                )

            # Verify source IDs have not already been committed.
            placeholders = ",".join("?" for _ in source_ids)

            cur.execute(
                f"""
                SELECT source_id
                FROM ingestion_documents
                WHERE dataset_id=?
                  AND source_id IN ({placeholders})
                """,
                [dataset_id] + source_ids,
            )

            duplicates = [row[0] for row in cur.fetchall()]

            if duplicates:
                raise ValueError(
                    f"Source documents already ingested: {duplicates[:5]}"
                )

            next_id = _next_memory_id(cur)

            ids, rows, type_rows = _prepare_insert_rows(
                records, next_id, now
            )

            _insert_prepared_rows(cur, rows, type_rows)

            if _test_fail_at == "after_memories":
                raise RuntimeError("Injected failure after memory insertion")

            cur.executemany("""
                INSERT INTO ingestion_documents (
                    dataset_id,
                    source_id,
                    memory_id,
                    created_at
                )
                VALUES (?, ?, ?, ?)
            """, [
                (dataset_id, source_id, mem_id, now)
                for source_id, mem_id in zip(source_ids, ids)
            ])

            if _test_fail_at == "after_documents":
                raise RuntimeError("Injected failure after document mapping")

            cur.execute("""
                INSERT INTO ingestion_checkpoints (
                    dataset_id,
                    source_path,
                    source_fingerprint,
                    committed_records,
                    last_source_id,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(dataset_id) DO UPDATE SET
                    committed_records=excluded.committed_records,
                    last_source_id=excluded.last_source_id,
                    updated_at=excluded.updated_at
            """, (
                dataset_id,
                source_path,
                source_fingerprint,
                committed_records,
                last_source_id,
                now,
            ))

            if _test_fail_at == "after_checkpoint":
                raise RuntimeError("Injected failure after checkpoint update")

            conn.commit()

            return ids

        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise


def fetch(conn, mem_id):
    """Fetch a single memory by ID."""
    debug("\n========== FETCH ==========")
    debug("Requested ID:", mem_id)

    cur = conn.cursor()
    cur.execute("""
        SELECT *
        FROM memories
        WHERE id = ?
          AND tombstone = 0
    """, (int(mem_id),))

    row = cur.fetchone()

    if row is None:
        return None

    return _row_to_dict(row)


def fetch_many(conn, ids):
    """Fetch multiple memories by ID."""
    if not ids:
        return {}

    ids = [int(i) for i in ids]
    cur = conn.cursor()
    result = {}
    # Chunk to stay well below SQLite's bound-variable limit.
    for start in range(0, len(ids), _IN_CHUNK):
        chunk = ids[start:start + _IN_CHUNK]
        placeholders = ",".join("?" for _ in chunk)
        cur.execute(
            f"""
            SELECT *
            FROM memories
            WHERE id IN ({placeholders})
              AND tombstone = 0
            """,
            chunk,
        )
        for row in cur.fetchall():
            result[row["id"]] = _row_to_dict(row)

    return result


def fetch_all(conn):
    """Fetch all non-tombstone memories."""
    cur = conn.cursor()
    cur.execute("""
        SELECT *
        FROM memories
        WHERE tombstone = 0
    """)

    rows = cur.fetchall()
    return [_row_to_dict(row) for row in rows]


def fetch_many_by_type(conn, mem_type: str, limit: int = 50):
    """Fetch top N memories of a specific type by importance."""
    if not _valid_type(mem_type):
        raise ValueError(f"Invalid memory_type: {mem_type!r}")
    if int(limit) < 1:
        return []

    # General memories live only in the canonical memories table; typed
    # memories also have a shadow table for their specialized indexes.
    table = "memories" if mem_type == "general" else f"memories_{mem_type}"
    cur = conn.cursor()
    cur.execute(f"""
        SELECT *
        FROM {table}
        WHERE tombstone = 0 AND memory_type = ?
        ORDER BY importance DESC, created_at DESC
        LIMIT ?
    """, (mem_type, int(limit)))

    rows = cur.fetchall()
    return [_row_to_dict(row) for row in rows]


def search_attribute(conn, subject, attribute):
    """Search memories by subject and attribute."""
    if not subject or not attribute:
        return []

    try:
        cur = conn.execute(
            """
            SELECT *
            FROM memories
            WHERE subject = ?
              AND attribute = ?
              AND tombstone = 0
            """,
            (subject, attribute)
        )
        rows = cur.fetchall()
    except sqlite3.OperationalError as e:
        if "no such column" in str(e):
            cur = conn.execute(
                """
                SELECT *
                FROM memories
                WHERE json_extract(metadata,'$.subject') = ?
                  AND json_extract(metadata,'$.attribute') = ?
                  AND tombstone = 0
                """,
                (subject, attribute)
            )
            rows = cur.fetchall()
        else:
            raise

    debug("ATTRIBUTE HITS:", len(rows))
    return rows


def update(conn, mem_id, **kwargs):
    allowed = {
        "text",
        "normalized_text",
        "tokens",
        "token_count",
        "importance",
        "memory_type",
        "metadata",
        "entities",
        "relationships",
        "last_accessed",
    }

    fields = []
    values = []

    if kwargs.get("memory_type") is not None and not _valid_type(kwargs["memory_type"]):
        raise ValueError(f"Invalid memory_type: {kwargs['memory_type']!r}")

    kwargs = _with_derived_fields(kwargs)

    for key, value in kwargs.items():
        if key in allowed:
            fields.append(f"{key}=?")

            if key in {"tokens", "metadata", "entities", "relationships"} and value is not None:
                value = json.dumps(value)

            values.append(value)

    if not fields:
        return

    mem_id = int(mem_id)

    with _transaction(conn):
        row = conn.execute(
            "SELECT memory_type FROM memories WHERE id=?",
            (mem_id,),
        ).fetchone()

        if row is None:
            return

        old_type = row[0] or "general"
        new_type = kwargs.get("memory_type", old_type) or "general"

        conn.execute(
            f"""
            UPDATE memories
            SET {", ".join(fields)}
            WHERE id=?
            """,
            values + [mem_id],
        )

        if old_type != new_type:
            if old_type != "general" and old_type in _VALID_TYPES:
                old_table = f"memories_{old_type}"
                conn.execute(
                    f"DELETE FROM {old_table} WHERE id=?",
                    (mem_id,),
                )

            if new_type != "general":
                new_table = f"memories_{new_type}"

                conn.execute(
                    f"""
                    INSERT OR REPLACE INTO {new_table} (
                        id, text, normalized_text, tokens, token_count,
                        memory_type, metadata, entities, relationships,
                        importance, created_at, last_accessed, tombstone
                    )
                    SELECT
                        id, text, normalized_text, tokens, token_count,
                        memory_type, metadata, entities, relationships,
                        importance, created_at, last_accessed, tombstone
                    FROM memories
                    WHERE id=?
                    """,
                    (mem_id,),
                )

        elif new_type != "general":
            table = f"memories_{new_type}"

            conn.execute(
                f"""
                UPDATE {table}
                SET {", ".join(fields)}
                WHERE id=?
                """,
                values + [mem_id],
            )


def delete(conn, mem_id):
    """
    Soft delete a memory and its type-specific shadow row.

    Returns False if the memory does not exist or was already deleted,
    True otherwise (callers use this to skip needless index maintenance).
    """
    mem_id = int(mem_id)

    with _transaction(conn):
        row = conn.execute(
            "SELECT memory_type, tombstone FROM memories WHERE id=?",
            (mem_id,),
        ).fetchone()

        if row is None or row[1]:
            return False

        mem_type = row[0] or "general"

        conn.execute(
            """
            UPDATE memories
            SET tombstone = 1
            WHERE id=?
            """,
            (mem_id,),
        )

        if mem_type != "general" and mem_type in _VALID_TYPES:
            table = f"memories_{mem_type}"
            conn.execute(
                f"""
                UPDATE {table}
                SET tombstone = 1
                WHERE id=?
                """,
                (mem_id,),
            )

    return True


def count(conn):
    """Count non-tombstone memories."""
    cur = conn.cursor()
    cur.execute("""
        SELECT COUNT(*)
        FROM memories
        WHERE tombstone = 0
    """)
    return cur.fetchone()[0]


def latest(conn, limit=10, memory_type=None):
    """Get the latest memories."""
    cur = conn.cursor()
    cur.execute("""
        SELECT id, text, importance
        FROM memories
        WHERE tombstone = 0 AND (? IS NULL OR memory_type = ?)
        ORDER BY id DESC
        LIMIT ?
    """, (memory_type, memory_type, limit))
    return cur.fetchall()


def _row_to_dict(row):
    """Convert a SQLite row to a dictionary."""
    tokens = json.loads(row["tokens"]) if row["tokens"] else []
    normalized_text = row["normalized_text"] if row["normalized_text"] is not None else row["text"]

    return {
        "id": row["id"],
        "text": row["text"],
        "normalized_text": normalized_text,
        "tokens": tokens,
        "token_count": row["token_count"] or len(tokens),
        "memory_type": row["memory_type"],
        "metadata": json.loads(row["metadata"]) if row["metadata"] else {},
        "entities": json.loads(row["entities"]) if row["entities"] else [],
        "relationships": json.loads(row["relationships"]) if row["relationships"] else [],
        "importance": _importance(row["importance"]),
        "created_at": row["created_at"],
        "last_accessed": row["last_accessed"],
        "tombstone": row["tombstone"]
    }
