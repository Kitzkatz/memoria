# Installation and operation

## Requirements

- Python 3.12 or newer (`pyproject.toml`).
- Linux is the primary documented operating environment; optional system integrations may need platform-specific adjustments.
- FAISS CPU and Sentence Transformers are part of the declared base dependencies.
- ONNX Runtime is optional and installed through the `onnx` extra.
- Probulator document/data integrations are installed through the `probulator` extra.

Low-memory CPU measurements in the README refer to a specific tested workload and machine; they are not a guarantee that every adapter or dataset fits in the same memory budget.

## Install from source

```bash
git clone https://github.com/KitzKatz/Memoria.git
cd Memoria/memoria
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Optional extras:

```bash
python -m pip install -e ".[onnx]"
python -m pip install -e ".[probulator]"
```

## Choosing a version

`pip install kitzkatz-memoria` installs the newest published release. To stay on the previous behaviour,
install it explicitly in its own environment: `pip install kitzkatz-memoria==1.0.0`.
There is no runtime switch between versions.

## Embedding model

Memoria ships no model weights. Download the default model once, from the checkout folder:

```bash
python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2').save('memory/models/all-MiniLM-L6-v2')"
```

The default `EMBEDDING_MODEL` finds it there. To keep it elsewhere (for example after a non-editable install),
save it to any folder and set `EMBEDDING_MODEL = "/that/folder"` in `config.toml`.

**If you already have indexes:** keep using the same model folder. The index identity includes its path and the
size and timestamp of its files. A moved or re-downloaded model reads as a different model, and the main index is
then set aside as `*.corrupt-<time>` and rebuilt.

## Basic verification

```bash
python --version
memory --help
python -m hub list
python -m distributed --help
python -m perf --help
```

Test collection:

```bash
pytest --collect-only -q
```

Test execution:

```bash
pytest -q
```

Successful collection verifies test discovery/imports in the current environment; it does not mean the tests passed.

## Basic use

```bash
memory info
memory store "A note to remember."
memory recall "What note did I store?"
```

## Start the Hub and MCP

```bash
python -m hub serve
memoria-mcp
```

The Hub defaults to loopback at port 5100. See [Hub documentation](HUB.md) before exposing it beyond the local machine.

## Distributed worker

The coordinator is enabled through settings in the Memoria process. A remote worker connects to its HTTP endpoint:

```bash
python -m distributed worker \
  --coordinator http://COORDINATOR_HOST:5200 \
  --token YOUR_SHARED_SECRET
```

Use a trusted network or encrypted tunnel. Distributed transport itself is HTTP, not HTTPS.

## SQLite extensions

Some deployments may use the optional sqlite-zstd extension. Build/install it against the same SQLite runtime used by Python. A version mismatch between the extension's compile-time SQLite and Python's SQLite can prevent extension initialization.

The extension is not built or installed by the normal Python package installation documented above.

## Operational data

Keep generated databases, benchmark caches, FAISS indexes, logs, and machine-specific paths outside source distributions unless intentionally included as reproducible fixtures.

## Verify an installation
    memory store "installation check"
    memory recall "installation"
    memoria-mcp --check                 # expects "ok": true

## Compression (sqlite-zstd) and ZFS
Both are optional. Memoria does not use or require ZFS.

sqlite-zstd is a separate SQLite extension, needed only for `DB_COMPRESSION = "sqlite_zstd"`. Verified on Linux x86-64
with the v0.3.5 release of `phiresky/sqlite-zstd` (`libsqlite_zstd.so`):

    export MEMORY_DB_COMPRESSION=sqlite_zstd
    export MEMORY_DB_ZSTD_LIBRARY=/path/to/libsqlite_zstd.so
    memory store "compression check"
    python -c "import sqlite3; print(sqlite3.connect('memory.db').execute(\"select type from sqlite_master where name='memories'\").fetchone())"

The last command (run where `memory.db` is) prints `('view',)` when compression is active. Your Python must allow
extension loading. If the library cannot be loaded, Memoria warns and continues uncompressed. The extension's own
`auto_vacuum` notice on first setup is informational.

## Network access
The HTTP API, GUI, Hub and MCP server listen on loopback only by default. Full rules: [Security](https://github.com/Kitzkatz/memoria/blob/main/memoria/Security.md).

### GUI
    export MEMORIA_INGEST_ROOTS="$HOME/projects:$HOME/papers"   # required for file ingestion
    python gui.py                                               # http://localhost:5000
    python gui.py --host ::1 --port 5050

### Use from another computer
    export MEMORIA_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
    python gui.py --host 0.0.0.0                  # or: memory serve --host 0.0.0.0   /   python main.py --host 0.0.0.0

Without a key of at least 16 characters the server refuses to start. Browse to the machine's IP address and enter the
key in the page. API clients send it as `X-API-Key`. If clients use a host name, or connect through a proxy, container
port mapping or NAT, also set `MEMORIA_ALLOWED_HOSTS` to the names or addresses they type (comma separated).
`/health` and the API docs also need the key from other computers. Traffic is not encrypted: use a TLS proxy, VPN or
SSH tunnel.

## Optional BP128 SIMD build
Needs a C++17 compiler (tested: GCC 9 to 14, Clang). Enable with `MEMORIA_BP128_SIMD=1`.

