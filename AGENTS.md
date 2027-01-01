# Instructions for developers and coding agents

Memoria 2.0.0 (`kitzkatz-memoria`, Python 3.12+). Version source: `_version.py`.
Start with `docs/ARCHITECTURE.md` and `docs/SUBSYSTEMS.md`.

## Layout
| Area | Where |
|---|---|
| CLI, TUI, HTTP/GUI | `cli.py`, `tui.py`, `gui.py`, `app.py`, `routes/` |
| Storage, config | `db/`, `cache/config.py`, `cache/config_template.toml`, `config_profiles/` |
| Retrieval and fusion | `retrieval/`, `ranking/`, `graph/` |
| Dataset shards and consolidation | `retrieval/dataset_shards/` |
| Bulk ingestion, memory clamp | `massingest/`, `memclamp/` |
| Hub, MCP, distributed embedding | `hub/`, `memoria_mcp/`, `distributed/` |
| BP128 codec (C++ and Python) | `retrieval/backends/` |

## Install and test
    pip install -e ".[dev,probulator]"
    python -m pytest
    python tools/shard_triple_vet.py --only safety     # also: functional, resources, recovery, deletion, scaling
    MEMORIA_BP128_SIMD=1 python -m pytest tests/test_bp128_*.py   # needs a C++ compiler

`conftest.py` hides your `config.toml` and `MEMORY_*` variables from tests.
`MEMORIA_TEST_USE_USER_CONFIG=1` turns that off.

## Configuration
Settings come from `config.toml` in the user config directory and from `MEMORY_<SETTING>` variables.
Profiles are selected with `CONFIG_PROFILES`. See `docs/CONFIGURATION.md`.

## Invariants: do not break these
- Ingestion keeps at most one journaled-but-uncommitted batch, and never reorders source records.
- The SQLite checkpoint never passes the last durable journal frame.
- Recovery never deletes data it cannot explain. Only short or all-zero journal tails, and shard folders
  that hold no data, are cleared.
- Resume takes sizes that name on-disk data from the disk, never from a fresh machine probe.
- A database helper must not return with a transaction open.
- Failed consolidation leaves source shards intact.
- BP128 native and Python implementations are bit-identical; keep the SIMD build compiling on GCC 9.
- Existing low-memory workloads must keep fitting. Memory clamping is application-level accounting,
  not an operating-system limit.
- Do not skip, xfail or weaken a test to get a green run. Every fix needs a regression test.
