# 2.0.0 release verification ledger

See [COVERAGE_MATRIX.md](COVERAGE_MATRIX.md). Results were produced on Linux x86-64 (Python 3.12, CPU PyTorch 2.15, one core, 4 GB, AVX-512 Xeon). They have not been reproduced on AVX2-only Haswell hardware.

## Baseline

The original tree, with a clean configuration and one process per file: 1,834 passed, 37 skipped, 0 failed. A run in a different environment reported 1,825 passed, 37 skipped and 9 failed; those nine are analyzed below.

## Ledger
| Subsystem | Changes | Tests | Runtime | Status | Limitations | Release impact |
|---|---|---|---|---|---|---|
| Mass ingest | `--fts5` transaction; resume shard size (`massingest/cli.py`, `session.py`, `fts5_index.py`); NaN check; archive errors | pass | real model, kill -9, disk full | Verified at 6,000 records | scale untested | needs large-index run |
| Shard manager | crash after shard mkdir; zero journal tail (`catalog.py`, `journal.py`) | pass | triple vet 77/77 | Verified for tested paths | helpers not all read | non-blocking |
| Consolidation | interrupted re-encode (`index_manager.py`) | pass | 36 kill points; real 4-shard run | Verified | approximate ordering | non-blocking |
| BP128 | GCC 9 SIMD build (`bp128_codec.cpp`) | pass, g++ 9 and 13 | bench, emulated Haswell | Partially verified | Haswell compiler untested | confirm nine tests |
| Retrieval/storage | first-save sidecar; compression warning | pass | recall, sqlite-zstd | Partially verified | no quality benchmark | non-blocking |
| MemClamp | none | pass | stop and resume seen | Partially verified | page cache counted | non-blocking |
| HTTP API, GUI | cross-site and rebinding guard; chat TypeError; HTML injection; 400/501 | pass | all routes; fresh env import | Verified for listed risks | behaviour change for dotted DNS names | non-blocking once documented |
| CLI | chat TypeError; auto-store warning; LLM errors | pass | help for all commands | Partially verified | **auto-store unimplemented** | open item |
| Hub | none | pass | served; adapter flags | Partially verified | UI not browser-driven | non-blocking |
| MCP | none | pass | --check, host/origin probes | Verified on Linux | | non-blocking |
| Distributed | browser/host refusal; Content-Length | pass | selftest | Partially verified | single machine | non-blocking unless multi-host is promised |
| Distribution | none | wheel inspected | new interpreter (PyTorch preinstalled), `pip check` clean | Verified on Linux x86-64 | weights not shipped | open item |
| Docs and agent notes | `AGENTS.md`, guides aligned | names, flags, defaults checked | documented commands run | Partially verified | README benchmark figures not reproduced | non-blocking |

## Full suite
Final code, three ordered shared-process chunks, non-default user config, g++ 13: 823/7, 546/0, 525/30 (passed/skipped).
Total **1894 passed, 37 skipped, 0 failed** (1931 collected).


## The nine reported failures
| Tests | Root cause | Fix | Evidence |
|---|---|---|---|
| 3 BP128 SIMD / sanitizer | SIMD build does not compile on GCC 9 (`_mm256_cvtsi256_si32`). Reproduced; that this caused the reported failures is **not confirmed**. | Equivalent two-intrinsic form | g++ 9-14 and clang: library build, sanitizer self-test and Haswell self-test pass, default and SIMD. BP128 modules 159/159 on g++ 9 and 13 |
| 1 distributed | Test race: the in-process embedder could take every chunk | Rendezvous in the test; product code unchanged | 25/25 repeats; module passes |
| 5 kill/resume | A `bulk_ingest`-style caller config (FAISS_M=96) applied to 8-dim test vectors. Same five tests reproduced. | Root `conftest.py` isolates config; worker pins its index settings | Module 9/9 five times; IVF-PQ kill/resume cases added |

All nine passed together three times under a non-default user config with `CXX=g++-9`.

## Configuration warnings

The configuration loader warns about unknown or retired keys in `config.toml` and names the file to edit. A newly created configuration raises no warnings.

## Outstanding validation

- The nine tests above on AVX2-only Haswell hardware with its compiler.
- Large-index validation on a copy of real data, including one kill and resume.
- Multi-computer distributed embedding.

## Known behavior

- Querying `QX04217` ranks the matching record first; `item code QX04217` does not.
- `massingest status` reports `INCONSISTENT` after an ordinary kill until the run is resumed.
- The test suite can leave `memory.db` in the source root.
