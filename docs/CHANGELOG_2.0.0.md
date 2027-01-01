# Memoria 2.0.0

Memoria 2.0.0 adds an operations layer and an agent interface around the 1.1.3 engine, hardens every network surface, and fixes defects found during release verification.

## Highlights

| Area | Summary |
|---|---|
| Operate | Memoria Hub, tenants and resumable mass ingestion |
| Integrate | MCP server with 13 tools |
| Scale | Multi-shard storage, consolidation and distributed embedding |
| Secure | Loopback by default, token authentication, strict Host and Origin checks |

## Added

- **MCP server** (`memoria-mcp`): 13 tools, resources and prompts over stdio, streamable HTTP or SSE, with input validation, size-bounded results, delete confirmation and typed output schemas. See [MCP](MCP.md).
- **Memoria Hub** (`memoria-hub`): adapter registry, command planner, job runner with dry run and script export, presets, job monitor, results comparison, settings inspection and diagnostics. See [Hub](HUB.md).
- **Tenants** (`hub tenant` and the Hub Tenants tab): one isolated instance per tenant. See [Tenants and workers](TENANTS_AND_WORKERS_2.0.0.md).
- **Mass ingestion** (`memory ingest`, `memoria-massingest`): staged, checkpointed, resumable and verified bulk loading of TSV, JSONL, JSON, CSV and text, with multi-shard storage and throughput reporting. See [Mass ingestion](MASS_INGEST.md).
- **Limited runs:** `massingest ingest --limit-shards N`.
- **MemClamp:** configurable memory measurement and reserve policy. See [MemClamp](MEMCLAMP.md).
- **Distributed embedding** (`memoria-dist`): optional coordinator and worker embedding, off by default. Each batch is split so every connected worker receives its own chunks. See [Distributed embedding](DISTRIBUTED.md).
- **Performance instrumentation** (`memoria-perf`): analytic encoder cost model and meter. Figures are estimates, not hardware counters.
- **`fts5_sparse` worker:** pure SQLite FTS5 retrieval.
- **BP128 posting-list codec** (experimental). See [BP128](BP128.md).
- **`SKIP_INDEX_INTEGRITY_CHECK`:** opt-in loading of indexes built by older versions, also available in the GUI and Hub.

## Changed

- MCP output shapes differ from 1.x. Tool names and input argument names are unchanged. See [MCP changes](MCP.md#changes-from-v1).
- Benchmark-specific adapters and submission workflows are not part of the public release. General evaluation, ingestion, sharding and recovery remain.
- No model weights are shipped. See [Installation](INSTALLATION.md#embedding-model).
- A missed `QUERY_RETRIEVAL_DEADLINE_MS` or a failed retrieval source is printed to stderr and reported in `diagnostics.retrieval_cutoff`.
- Tests that run too long are stopped (`MEMORIA_TEST_TIMEOUT`, default 180 seconds).

## Security

Server hardening for issues reported by Mohamad Njadat against 1.0.0. See the [security policy](https://github.com/Kitzkatz/memoria/blob/main/memoria/Security.md).

- A non-loopback bind, or any remote request, needs `MEMORIA_API_KEY` of at least 16 characters (Hub: `MEMORIA_HUB_TOKEN`).
- Host names other than loopback and the connection's own IP address must be listed in `MEMORIA_ALLOWED_HOSTS`.
- Cross-origin requests are refused for reads and writes. Listing a host no longer allows its other ports.
- Request bodies need `Content-Type: application/json`.
- GUI file ingestion is disabled until `MEMORIA_INGEST_ROOTS` is set.
- The Hub reads only its own folder unless `--root` or `MEMORIA_HUB_ROOTS` adds more.
- The Hub no longer accepts or prints `?token=`.
- The distributed coordinator refuses browser requests and, without a token, foreign host names.
- The GUI no longer renders replies or error text as HTML.

## Fixed

### Search and retrieval

- Searching right after storing could fail with "truth value of an array is ambiguous". This also affected 1.0.0.
- With BM25 off (`bulk_ingest`), queries skipped vector search and returned nothing.
- Rebuilding the vector index no longer drops memories that have no cached embedding.

### Ingestion, shards and recovery

- `--fts5` bulk ingestion no longer fails with "connection already has an active transaction".
- A crash while creating a shard folder no longer blocks later ingestion.
- A journal ending in zeros after a power cut is trimmed, and resume continues.
- Resume keeps the shard size the data was written with, even if free memory has changed.
- A crash while re-encoding a shard no longer blocks consolidation.
- `shard-consolidate` uses the profiles the dataset was ingested with.
- A crash during the first save of a vector index no longer quarantines it.
- Embeddings containing NaN or infinity are refused before anything is written.
- Truncated or corrupt compressed sources are reported plainly.
- Code and PDF ingestion no longer fail on a `memory_type` argument mismatch.

### Interfaces and tooling

- MCP: `memory_recent` returns results, goals can be listed and updated, `created_at` is populated and duplicate detection works.
- MCP read tools no longer expose internal exception text.
- `memory chat` and GUI chat no longer fail with a `TypeError`. Auto-store is not implemented and now says so.
- LLM connection failures are reported instead of producing an empty reply.
- `POST /memory/reflect` returns 501, and malformed JSON returns 400.
- Hub log windows stay in place while you read.
- TUI goal listing, end-of-input loops and CLI exit codes are corrected.
- A malformed `config.toml` is reported with its path.
- The BP128 SIMD build compiles on GCC 9.
- Unavailable sqlite-zstd compression now raises a warning.

## Upgrade notes

- Python 3.12 or newer is required.
- No data migration is required. Existing databases, FAISS indexes, checkpoints and shard journals remain valid.
- Keep the same embedding model folder. Moving or re-downloading the model, or switching `EMBEDDER_BACKEND`, changes the index identity: the index is set aside as `*.corrupt-<time>` and every memory is re-embedded.
- Review the Security section above before upgrading a networked deployment.

## Known limitations

- Very large corpora have not been validated end to end.
- BP128 is experimental and is not used by the production retrieval engine.
- Distributed embedding has been tested on a single machine only.
- There is no built-in TLS, role system or rate limiting.
- Chat auto-store is not implemented.

## Contributors

| Contributor | Contribution |
|---|---|
| [KitzKatz](https://github.com/Kitzkatz) | Creator and maintainer |
| Mohamad Njadat | Security reports that drove the 2.0.0 server hardening |
