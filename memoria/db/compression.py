"""
sqlite-zstd integration for Memoria.

Loads the extension onto the live DBConnection, enables transparent
row-level compression on the text columns, runs incremental maintenance
to compress the rows, and VACUUMs to reclaim space.

Every function swallows its own exceptions and logs. Compression is an
optimization, never a reason for a query to fail.
"""

import warnings
from pathlib import Path

from cache.config import settings
from core.logger import debug

COMPRESSED_COLUMNS = [
    ("memories", "text"),
    ("memories", "normalized_text"),
    ("memories", "tokens"),
]

# Verified working on 2026-11-14. sqlite-zstd requires dict_chooser, and the
# value must be a SQL string literal 'a' with each quote doubled for the JSON
# layer: "''a''". In Python that is the four-character sequence ' ' a ' '.
_DICT_CHOOSER = "''a''"


def is_active() -> bool:
    return str(getattr(settings, "DB_COMPRESSION", "none")).lower() == "sqlite_zstd"


def _warn_uncompressed(reason: str) -> None:
    """Compression was asked for and is not happening: say so even when debug output is off."""
    message = (f"DB_COMPRESSION=sqlite_zstd but {reason}; continuing with uncompressed SQLite. "
               "See docs/INSTALLATION.md (SQLite extensions).")
    debug(f"[Compression] {message}")
    warnings.warn(message, RuntimeWarning, stacklevel=3)


def load_compression(db_connection) -> bool:
    """Attach sqlite-zstd to a DBConnection. Returns True if loaded."""
    if not is_active():
        return False

    lib = str(getattr(settings, "DB_ZSTD_LIBRARY", "")).strip()
    if not lib or not Path(lib).exists():
        _warn_uncompressed(f"DB_ZSTD_LIBRARY is unset or missing ({lib!r})")
        return False

    try:
        conn = db_connection.conn
        conn.enable_load_extension(True)
        conn.load_extension(lib)
        conn.enable_load_extension(False)
        debug(f"[Compression] Loaded sqlite-zstd from {lib}")
        return True
    except Exception as e:
        _warn_uncompressed(f"loading {lib} failed ({type(e).__name__}: {e})")
        return False


def enable_transparent(db_connection) -> None:
    """
    Enable transparent row-level compression on the text columns.

    This only declares the compression config. No rows are compressed
    until run_maintenance() is called. Call after schema init.
    """
    if not is_active():
        return

    conn = db_connection.conn
    with db_connection.lock:
        for table, col in COMPRESSED_COLUMNS:
            try:
                config = (
                    f'{{"table": "{table}", "column": "{col}", '
                    f'"compression_level": 3, '
                    f'"dict_chooser": "{_DICT_CHOOSER}"}}'
                )
                conn.execute(f"SELECT zstd_enable_transparent('{config}')")
                debug(
                    f"[Compression] Enabled transparent compression on "
                    f"{table}.{col}"
                )
            except Exception as e:
                debug(
                    f"[Compression] zstd_enable_transparent({table}.{col}) "
                    f"failed: {e}"
                )
        try:
            conn.commit()
        except Exception as e:
            debug(f"[Compression] commit after enable_transparent failed: {e}")


def run_maintenance(db_connection) -> None:
    """
    Compress pending rows.

    zstd_incremental_maintenance(null, 1) compresses everything as fast
    as possible. Safe to interrupt; each chunk is atomic. Call after
    bulk ingest and before finalize().
    """
    if not is_active():
        return

    conn = db_connection.conn
    with db_connection.lock:
        try:
            debug("[Compression] Running zstd_incremental_maintenance(null, 1)")
            conn.execute("SELECT zstd_incremental_maintenance(null, 1)")
            conn.commit()
            debug("[Compression] Incremental maintenance complete")
        except Exception as e:
            debug(f"[Compression] zstd_incremental_maintenance failed: {e}")


def finalize(db_connection) -> None:
    """
    VACUUM to reclaim space.

    Without this, SQLite marks pages as free and reuses them, so the
    file never shrinks even though rows are compressed.
    """
    if not is_active():
        return
    if not bool(getattr(settings, "DB_ZSTD_RUN_VACUUM", True)):
        debug("[Compression] DB_ZSTD_RUN_VACUUM=False, skipping VACUUM")
        return
    conn = db_connection.conn
    with db_connection.lock:
        try:
            debug("[Compression] VACUUM (reclaiming compressed row space)")
            conn.execute("VACUUM")
            conn.commit()
        except Exception as e:
            debug(f"[Compression] VACUUM failed: {e}")
