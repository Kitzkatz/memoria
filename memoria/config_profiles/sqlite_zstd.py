"""Transparent SQLite row compression with the sqlite-zstd extension.

Requires the extension: set ``DB_ZSTD_LIBRARY`` to the path of the compiled
shared library (``libsqlite_zstd.so`` / ``.dylib`` / ``.dll``).  Without it
Memoria falls back to uncompressed storage.
"""

PROFILE = {
    "name": "sqlite_zstd",
    "description": "sqlite-zstd database compression; needs DB_ZSTD_LIBRARY.",
    "settings": {
        "DB_COMPRESSION": "sqlite_zstd",
    },
}
