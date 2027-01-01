"""
MemoryDB — Facade for all database operations.
This is the public interface that all other modules import.
"""

from db.connection import DBConnection
from db.schema import init_schema
from db import compression
from db import crud
from db import maintenance


class MemoryDB:
    """
    Main database interface for the memory system.
    Delegates all operations to focused modules.
    """

    def __init__(self):
        self._conn = DBConnection()
        init_schema(self._conn.conn, self._conn.lock)
        # Enable transparent compression config after tables exist.
        # No rows are compressed yet; run_maintenance() does the work.
        # No-op when DB_COMPRESSION != "sqlite_zstd".
        compression.enable_transparent(self._conn)

    # ---- Connection ----

    @property
    def conn(self):
        """Raw connection (for advanced use only)."""
        return self._conn.conn

    @property
    def lock(self):
        """Connection lock (for advanced use only)."""
        return self._conn.lock

    # ---- CRUD ----

    def insert(self, record):
        return crud.insert(self._conn.conn, self._conn.lock, record)

    def insert_many(self, records):
        return crud.insert_many(self._conn.conn, self._conn.lock, records)

    def insert_many_with_checkpoint(
        self,
        records,
        dataset_id,
        source_ids,
        source_path,
        source_fingerprint,
        committed_records,
        last_source_id=None,
    ):
        """
        Atomically insert memories, source mappings, and ingestion checkpoint.

        All three operations commit together or roll back together.

        Args:
            records: Memory records to insert.
            dataset_id: Stable identifier for the ingestion dataset.
            source_ids: Source document IDs corresponding one-to-one with records.
            source_path: Source file path associated with this checkpoint.
            source_fingerprint: Fingerprint identifying the source contents.
            committed_records: Total source records committed through this batch.
            last_source_id: Source ID of the final record in this batch.

        Returns:
            List of inserted memory IDs.
        """
        return crud.insert_many_with_checkpoint(
            self._conn.conn,
            self._conn.lock,
            records,
            dataset_id,
            source_ids,
            source_path,
            source_fingerprint,
            committed_records,
            last_source_id,
        )

    def fetch(self, mem_id):
        with self._conn.lock:
            return crud.fetch(self._conn.conn, mem_id)

    def fetch_many(self, ids):
        with self._conn.lock:
            return crud.fetch_many(self._conn.conn, ids)

    def fetch_all(self):
        with self._conn.lock:
            return crud.fetch_all(self._conn.conn)

    def fetch_many_by_type(self, mem_type: str, limit: int = 50):
        with self._conn.lock:
            return crud.fetch_many_by_type(self._conn.conn, mem_type, limit)

    def search_attribute(self, subject, attribute):
        with self._conn.lock:
            return crud.search_attribute(self._conn.conn, subject, attribute)

    def update(self, mem_id, **kwargs):
        with self._conn.lock:
            return crud.update(self._conn.conn, mem_id, **kwargs)

    def delete(self, mem_id):
        with self._conn.lock:
            return crud.delete(self._conn.conn, mem_id)

    def count(self):
        with self._conn.lock:
            return crud.count(self._conn.conn)

    def latest(self, limit=10, memory_type=None):
        with self._conn.lock:
            return crud.latest(self._conn.conn, limit, memory_type)

    # ---- Maintenance ----

    def touch(self, mem_id, delta_importance=None):
        with self._conn.lock:
            return maintenance.touch(self._conn.conn, mem_id, delta_importance)

    def decay_memories(self, decay_rate=None, decay_days=None):
        with self._conn.lock:
            return maintenance.decay_memories(
                self._conn.conn,
                decay_rate=decay_rate,
                decay_days=decay_days,
            )

    def schema(self):
        with self._conn.lock:
            return maintenance.schema(self._conn.conn)

    def integrity_check(self):
        with self._conn.lock:
            return maintenance.integrity_check(self._conn.conn)

    def sanity_check(self):
        with self._conn.lock:
            return maintenance.sanity_check(self._conn.conn)

    # ---- Compression finalization ----

    def compression_finalize(self):
        """Compress pending rows + VACUUM. Call after bulk ingest."""
        compression.run_maintenance(self._conn)
        compression.finalize(self._conn)

    # ---- Utility ----

    def close(self):
        """Close the database connection."""
        self._conn.close()
