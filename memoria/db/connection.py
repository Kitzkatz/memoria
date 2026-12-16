
import os
import threading

from cache.config import settings
from core.logger import debug


# sqlite-zstd requires extension loading. Stdlib sqlite3 is often built
# without --enable-loadable-sqlite-extensions (true on this machine's
# Python 3.14), so prefer pysqlite3 when it's installed. Both modules
# expose the same DB-API surface; pysqlite3 just has enable_load_extension.
try:
    import pysqlite3 as sqlite3
except ImportError:
    import sqlite3


# SQLite WAL policy.
#
# wal_autocheckpoint is measured in pages, not bytes.
# journal_size_limit controls retained WAL size after checkpointing;
# it is NOT a hard limit on a WAL while transactions/readers prevent
# checkpoint progress.
WAL_AUTOCHECKPOINT_PAGES = 1000
WAL_SIZE_LIMIT_BYTES = 32 * 1024 * 1024
SQLITE_BUSY_TIMEOUT_MS = 30_000


class DBConnection:
    """Manages SQLite connection with WAL and serialized access."""

    def __init__(self):
        self.lock = threading.RLock()

        # sqlite-zstd manages its own transactions. Python's implicit
        # transaction management fights it, so use autocommit when
        # compression is active. isolation_level="" is the default
        # implicit-begin behavior for uncompressed DBs.
        compression_mode = (
            str(getattr(settings, "DB_COMPRESSION", "none")).lower()
            == "sqlite_zstd"
        )

        self.conn = sqlite3.connect(
            settings.DB_PATH,
            check_same_thread=False,
            isolation_level=None if compression_mode else "",
        )
        self.conn.row_factory = sqlite3.Row

        # Configure the shared connection used by normal Memoria operations
        # and bulk ingestion. These PRAGMAs are connection-specific except
        # journal_mode, which persists for the database.
        with self.lock:
            self.conn.execute("PRAGMA journal_mode=WAL;")
            self.conn.execute("PRAGMA synchronous=NORMAL;")
            self.conn.execute(
                f"PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_MS};"
            )
            self.conn.execute(
                f"PRAGMA wal_autocheckpoint={WAL_AUTOCHECKPOINT_PAGES};"
            )
            self.conn.execute(
                f"PRAGMA journal_size_limit={WAL_SIZE_LIMIT_BYTES};"
            )

            effective_policy = {
                "journal_mode": self.conn.execute(
                    "PRAGMA journal_mode;"
                ).fetchone()[0],
                "synchronous": self.conn.execute(
                    "PRAGMA synchronous;"
                ).fetchone()[0],
                "busy_timeout_ms": self.conn.execute(
                    "PRAGMA busy_timeout;"
                ).fetchone()[0],
                "wal_autocheckpoint_pages": self.conn.execute(
                    "PRAGMA wal_autocheckpoint;"
                ).fetchone()[0],
                "journal_size_limit_bytes": self.conn.execute(
                    "PRAGMA journal_size_limit;"
                ).fetchone()[0],
            }
            debug(f"[DB] SQLite WAL policy: {effective_policy}")

            if compression_mode:
                # sqlite-zstd recommends auto_vacuum=full for transparent
                # compression so compressed pages are reclaimed incrementally.
                try:
                    self.conn.execute("PRAGMA auto_vacuum=FULL;")
                except Exception as e:
                    debug(f"[DB] auto_vacuum pragma failed: {e}")

        # Load sqlite-zstd if configured. No-op when DB_COMPRESSION != "sqlite_zstd".
        from db import compression
        self.compression_loaded = compression.load_compression(self)

        debug("[DB] Using:", os.path.abspath(settings.DB_PATH))
        if self.compression_loaded:
            debug("[DB] sqlite-zstd compression active")

    def close(self):
        """Close the database connection."""
        with self.lock:
            if self.conn:
                self.conn.close()

    def execute(self, sql, params=None):
        """Execute a SQL statement with parameters."""
        with self.lock:
            cur = self.conn.cursor()
            if params:
                cur.execute(sql, params)
            else:
                cur.execute(sql)
            return cur

    def commit(self):
        """Commit the current transaction."""
        with self.lock:
            self.conn.commit()

    def cursor(self):
        """
        Get a cursor.

        Callers that perform multiple operations should hold
        ``self.lock`` around the entire operation.
        """
        with self.lock:
            return self.conn.cursor()

