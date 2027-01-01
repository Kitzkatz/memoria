# Memoria 1.1.3 — isolation and worker testability hardening

## Benchmark isolation

- LongMemEval and LoCoMo now use active SQLite, FAISS, embedding-cache, query
  history, feedback, and relevance paths under their own cache directories;
  benchmark runs no longer open the default user database by accident.
- Cache misses clear the active corpus before ingestion, including after a
  cache-hit scope. Cached LoCoMo databases are bound to the dataset checksum,
  embedding model, vector dimension, and cache version.
- LoCoMo rebuilds FAISS from a valid cached database when its FAISS file is
  missing or corrupt instead of discarding and re-ingesting the database.
- LongMemEval no longer loads unbound JSON graph caches. It rebuilds the
  in-memory graph from the active scope's SQLite graph table; explicit
  `--rebuild-graph` still re-extracts relationships.
- TF-IDF is rebuilt in place on database-scope changes so the ranking pipeline
  keeps the correct object and corpus statistics. The builder samples a
  bounded number of memories per type rather than materializing the full DB.
- Feedback and relevance state keyed by database-local memory IDs is cleared
  on scope changes without overwriting the user's normal persistent state.
  Persisted IDs are converted back to integers when those stores are loaded.
- CUAD contract activation clears graph/entity/feedback/relevance state and
  rebuilds TF-IDF for the newly active contract database.

## Worker selection and retrieval reliability

- All four retrieval benchmark adapters accept `worker:<name>` and
  `workers:<name1,name2,...>` through `--retrieval-mode`.
- Explicit worker selection enables required built-in BM25/inverted-index and
  phrase prerequisites before system initialization. Non-standalone
  `temporal` and `second_pass` selections are rejected clearly.
- Disabled legacy workers are no longer mistaken for importable third-party
  plugins; they are logged and skipped. `dual_pass` remains a plugin.
- FAISS parent-memory deduplication keeps the nearest chunk distance.
- Fusion degrades to a healthy source when another source raises and records
  the failure in diagnostics. Hydra also records workers that return error
  dictionaries.
- Graph retrieval refuses to query a stale graph after a failed refresh.
- Explicit graph rebuilds clear the dirty flag to avoid a redundant second
  rebuild on the first query.
- The inverted-index JSON loader restores integer document IDs and skip-pointer
  tuples.

## Database and FTS5

- Normal single and batch CRUD writes use `BEGIN IMMEDIATE`, making ID
  allocation safe across separate SQLite connections and rolling back
  main/type-table partial inserts. Allocation respects the AUTOINCREMENT
  high-water mark even after a hard delete.
- Bulk-ingestion checkpoint writes reject non-contiguous committed-record counts and a
  mismatched final source ID.
- `DEFER_FTS5_BUILD` is now a declared setting and template key, fixing the bulk adapter's
  deferred FTS5 initialization path.
- Added compressed-view incremental FTS5 backfill coverage.

## Packaging and GUI

- The wheel version is synchronized to 1.1.3.
- The wheel now includes `app`, `gui`, and `main`, the HTML template package,
  the bundled MiniLM model, and chat templates. Packaged relative model/template
  paths resolve correctly when launched outside the source checkout.
- Every GUI data/control route is protected when `MEMORIA_API_KEY` is set; the
  browser UI now accepts a key for the current tab and sends it as `X-API-Key`.
- System shutdown stops the scheduler and worker-owned executors before closing
  SQLite. Scheduler completed-task cleanup calls the actual Blackboard method.

## Regression coverage

Added tests for scope cache clearing, dataset/model cache identity, custom
worker selection and prerequisites, plugin-loader legacy names, FAISS chunk
selection, fusion/Hydra source failures, compressed-view FTS5 backfill,
TF-IDF bounded sampling and synchronization, CRUD rollback/concurrent ID
allocation, feedback/relevance persistence, GUI authentication coverage, and
wheel metadata/assets.

## Post-release audit fixes

Correctness
- `NumpyGraph.build()` now reads `graph.source`/`target` as integers (the
  columns are TEXT-affinity, so SQLite returned strings and every integer
  lookup on a DB-built graph came back empty).
- Bulk adapter: `apply_worker_prerequisites` is imported (every retrieval mode
  raised `NameError`).
- LoCoMo adapter: `build_faiss_from_texts` is defined (the "rebuild FAISS from
  cached DB" path raised `NameError`).
- `importance = 0.0` is stored and read back as 0.0 (was coerced to 0.5).
- `MemoryController.update(text=...)` normalizes through the extractor, so
  BM25/FTS5/embedding input matches ingest-time normalization.
- `update()`/`delete()`/`touch()`/`decay_memories()` are atomic in sqlite-zstd
  autocommit mode; `touch()` caps importance at 1.0; touch/decay keep the typed
  shadow tables in sync; decay compares same-format timestamps, honours the
  floor without raising smaller values, and covers rows with no `last_accessed`.
- `fetch_many` chunks its `IN (...)` list (SQLite variable limit).
- All `MemoryDB` read paths take the connection lock.

Settings
- `QUERY_RETRIEVAL_DEADLINE_MS` is optional (`None`/0/negative disable it;
  `MEMORY_QUERY_RETRIEVAL_DEADLINE_MS=none` works); default stays 125.
- New declared settings: `QUERY_CANCEL_PENDING`, `USE_TYPE_DETECTION`,
  `ENABLE_CORS`, `CORS_ORIGINS`, `PICKLE_CHECKSUM_REQUIRED`.
- Unknown keys in `config.toml` now warn instead of being silently dropped.
- `RANKING_BM25` is validated as non-negative.

Security
- API key comparison is done on bytes (non-ASCII header no longer 500s).
- CORS no longer combines a wildcard origin with credentials.
- Every pickle cache gets a `.sha256` sidecar that is verified before loading;
  tampered files are refused (and rebuilt). Files without a sidecar are adopted
  on first load unless `PICKLE_CHECKSUM_REQUIRED = true`.

Packaging / hygiene
- Version lives in `_version.py`; the stale "Version: 4.0" strings are gone.
- Removed unused dependencies (sqlalchemy, rank-bm25, aiohttp, orjson,
  tenacity, psutil); pytest moved to a `dev` extra; optional imports moved to
  `onnx` / `probulator` extras; `demo`/`regression` are no longer installed as
  top-level modules.
- Removed the shipped empty sqlite-zstd `memory.db`, `.bak`/`.orig` leftovers,
  smoke caches, `query_history.json`, `benchmark_archive.tar.gz`; added `.gitignore`.
- Swallowed exceptions in the ranker/vector store now log at debug level;
  `MemorySystem.__del__` no longer joins threads during interpreter shutdown.
