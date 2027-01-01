# Engineering update 1.1.2

## Durable ingestion and FAISS recovery

- Added a checksummed, append-only float32 embedding journal for bulk source
  batches, with `fsync` before the SQLite checkpoint transaction.
- Added restart reconciliation for orphan journal frames, committed source
  mappings, shard lifecycle state, and missing/stale FAISS indexes.
- Added legacy-cache migration from the monolithic FAISS index, with local
  re-embedding from stored normalized text when vector reconstruction is not
  available.
- Made IVF training-buffer persistence recoverable across process restarts;
  training sidecars are atomically written and retained when index writes fail.
- Made FAISS index writes durable with file and directory synchronization.
- Made shard lifecycle commit replay idempotent after a shard has been sealed.

## Physical dataset shards

- Integrated the dataset shard catalog, lifecycle, journal, and index manager
  into the bulk adapter's actual ingestion and retrieval paths.
- Added bounded LRU loading of physical shard indexes.
- Enabled 500,000-record physical shards (four resident indexes) in the
  `bulk_ingest` profile.
- Kept the existing logical memory-type shard manager separate.

## Large-scale evaluation

- Increased the adapter's default ingestion batch to 1,000 records.
- Deferred the startup BM25 corpus scan for the bulk adapter and reuse the
  BM25 pickle only when its document count matches the committed DB count.
- Disabled interactive query deadlines during benchmark runs and raised the
  candidate/result ceiling to 1,000.
- Added MRR@10 and Recall@1000; corrected MAP and recall to count only positive
  relevance judgments and deduplicate MAP hits.
- Added optional explicit `--vacuum`; `PRAGMA optimize` and WAL checkpointing
  run after finalization.

## Configuration and maintenance

- Repaired the TOML template and added a regression test requiring exact
  coverage of the active `Settings` model.
- Wired previously inactive phrase, graph-search, signal-registry, adaptive
  weight, decay, consolidation, and routing override settings into runtime
  behavior.
- Retired misleading legacy keys with compatibility mappings or startup
  warnings; see `CONFIG_AUDIT.md`.
- Changed adaptive weight persistence to update the user TOML atomically
  rather than rewriting Python source.
- Made embedding-cache persistence atomic while retaining the existing pickle
  format. The bulk adapter uses an isolated cache path and does not load or
  overwrite the general-purpose embedding pickle.

## Regression coverage

Added tests for journal checksums and partial-tail recovery, idempotent sealed
shard commits, physical shard rollover, orphan-batch reuse after a simulated
SQLite failure, FAISS training-buffer recovery, ranked-evaluation metric semantics, legacy
checkpoint compatibility, config-template parity, and adaptive-weight TOML
persistence.
