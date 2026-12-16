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
