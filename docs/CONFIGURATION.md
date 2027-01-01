# Configuration guide

The authoritative configuration definitions are in `cache/config.py`; the shipped template is `cache/config_template.toml`. This page summarizes selected operational settings and is not a replacement for those files.

## Configuration layers

The Hub configuration view reports effective values and their source (default, TOML, profile, environment, or per-run override). Use:

```bash
python -m hub config show
python -m hub config show --changed
python -m hub config profiles
python -m hub config diff PROFILE_NAME
```

Per-run Hub settings use `--override KEY=VALUE`; adapter fields use `--set FIELD=VALUE`.

## Loading older indexes

`SKIP_INDEX_INTEGRITY_CHECK = true` (or `MEMORY_SKIP_INDEX_INTEGRITY_CHECK=true`) loads indexes without the
embedding-model and checksum checks. It is off by default. Use it only for indexes built with the current model: a
different model of the same dimension loads and returns wrong results. Dimension and vector counts are still checked,
and consolidation and cleanup always verify. An index that an earlier run renamed to `*.corrupt-<time>` must be renamed
back first.

In the GUI, tick **Skip index integrity check** (it lasts for that session) and use **Restore set-aside index** to
bring back a renamed main index. In the Hub, tick the box on the Run form to apply it to that job.

## Distributed embedding (`DIST_*`)

| Setting | Default | Meaning |
|---|---:|---|
| `DIST_ENABLED` | `false` | Enable distributed embedding attachment |
| `DIST_COORDINATOR_URL` | empty | Coordinator URL setting |
| `DIST_BIND_HOST` | `127.0.0.1` | Coordinator bind host |
| `DIST_BIND_PORT` | `5200` | Coordinator port |
| `DIST_TOKEN` | empty | Shared secret; required for non-loopback bind |
| `DIST_CHUNK_SIZE` | `128` | Texts per distributed task |
| `DIST_LEASE_SECONDS` | `120` | Initial task lease duration |
| `DIST_MAX_ATTEMPTS` | `3` | Maximum task attempts |
| `DIST_FALLBACK_LOCAL` | `true` | Permit local fallback embedding |
| `DIST_MIN_WORKERS` | `0` | Minimum remote workers required before work proceeds |

See [Distributed embedding](DISTRIBUTED.md) for behavior and security details.

## Server access variables

| Variable | Default | Meaning |
|---|---|---|
| `MEMORIA_API_KEY` | unset | Token for the API, GUI and MCP HTTP; required (16+ characters) for any remote use |
| `MEMORIA_ALLOWED_HOSTS` | unset | Extra `Host` names or addresses clients may use, comma separated |
| `MEMORIA_INGEST_ROOTS` | unset (nothing) | Absolute directories the GUI may ingest from, separated by the OS path separator |
| `MEMORIA_GUI_HOST` | `127.0.0.1` | GUI bind address; `--host` overrides it |
| `MEMORIA_HUB_TOKEN` | unset | Hub token |
| `MEMORIA_HUB_ROOTS` | Memoria folder | Folders the Hub may read |

Details: [Security](https://github.com/Kitzkatz/memoria/blob/main/memoria/Security.md).

## MemClamp (`MEMCLAMP_*`)

| Setting | Default | Meaning |
|---|---:|---|
| `MEMCLAMP_ENABLED` | `true` | Enable clamp policy |
| `MEMCLAMP_STRATEGY` | `meminfo` | Built-in or registered strategy |
| `MEMCLAMP_RESERVE_MIB` | `0` | Explicit reserve; zero defers to legacy shard reserve |
| `MEMCLAMP_ON_LOW` | `raise` | `raise` or `wait` when below reserve |
| `MEMCLAMP_WAIT_SECONDS` | `900` | Maximum wait duration |
| `MEMCLAMP_POLL_SECONDS` | `5` | Wait polling interval |
| `MEMCLAMP_TRIM_AFTER_RELEASE` | `true` | Run GC and attempt `malloc_trim` after release |
| `MEMCLAMP_RSS_CAP_MIB` | `0` | Process RSS cap for `rss` strategy |
| `MEMCLAMP_BATCH_RESERVE_MIB` | `0` | Optional per-batch reserve gate |
| `MEMCLAMP_ADAPTER_OVERRIDES` | `[]` | `adapter=strategy` overrides |

`DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB` remains a legacy setting and defaults to 4096 MiB. With `MEMCLAMP_RESERVE_MIB=0`, the effective reserve falls back to this legacy value for strategies where a reserve applies. `none` and `external` are passive.

## Performance instrumentation (`PERF_*`)

| Setting | Default | Meaning |
|---|---:|---|
| `PERF_ENABLED` | `true` | Enable performance meter construction |
| `PERF_PEAK_GFLOPS` | `0.0` | User-supplied floating-point peak reference |
| `PERF_PEAK_GOPS` | `0.0` | User-supplied integer/quantized peak reference |
| `PERF_MODEL_CONFIG` | empty | Optional model configuration path |
| `PERF_TOKENS_PER_WORD` | `1.3` | Token estimate used by the analytic model |
| `PERF_MAX_SEQ_LENGTH` | `0` | Override sequence length; zero falls back to embedder configuration |

The meter uses an analytic model. Operation counts and utilization values are estimates, not retired hardware instructions or direct FLOP-counter readings.

## FTS5 sparse worker

`fts5_sparse` is a standalone lexical retrieval worker. Its query-mode setting is `FTSW_QUERY_MODE`, with supported values `or`, `and`, and `and_fallback`. Adapter-specific ingestion behavior may still build embeddings even when dense retrieval is not selected at query time.

## Profiles

Profiles live under `config_profiles/`. The Hub can show which settings each profile changes. Benchmark adapters may select profiles automatically based on dataset inputs; use `--no-profile` or adapter-specific profile opt-outs only where the corresponding CLI exposes that option.
