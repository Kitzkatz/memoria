# Memoria architecture

This document describes the main architectural boundaries visible in the source tree. It is an implementation-oriented overview, not a claim that every subsystem is enabled in every run.

## 1. Core system

Memoria separates persistence, ingestion, retrieval, routing, ranking, and orchestration so retrieval strategies can evolve without binding the stored memory representation to one search method.

```text
Client / CLI / Hub / MCP
          |
     Memory interface
          |
   Controller + storage
          |
  Ingestion / embedding
          |
  Persistent DB + indexes
          |
       Query path
          |
 Query processing / routing
          |
 Retrieval workers / Blackboard
          |
      Fusion + ranking
          |
       Results
```

The exact call path depends on the entry point and configuration.

## 2. Retrieval workers

The repository contains multiple retrieval paths, including FAISS semantic retrieval, BM25 and FTS5 lexical retrieval, graph retrieval, phrase and attribute retrieval, temporal retrieval, fusion, and second-pass/reranking components.

Worker selection is supported by benchmark adapters through `--retrieval-mode worker:<name>` and `--retrieval-mode workers:<name1,name2,...>`. Adapter-specific prerequisites still apply. Some workers are not standalone; consult [benchmark worker modes](benchmark_worker_modes.md).

## 3. Blackboard and scheduler

The Blackboard provides shared execution state for workers. The scheduler coordinates worker execution, completion policies, deadlines, and cleanup. This allows independent retrieval components to publish results without forcing each worker to know the implementation details of the others.

## 4. Storage

Persistence and retrieval indexes have distinct responsibilities. SQLite-backed records and metadata are used alongside vector and retrieval-specific indexes. Cache scope and dataset identity matter: benchmark adapters must keep their active database, vector index, embedding cache, feedback, and relevance state aligned to the dataset being evaluated.

## 5. Plugins

The plugin system exposes extension points across retrieval, ranking, query processing, routing, ingestion, storage, lifecycle, scheduling, evaluation, and feedback. Plugins can be discovered or explicitly activated according to the configured plugin policy.

```bash
memory plugin create
```

## 6. Distributed embedding boundary

Distributed embedding is deliberately placed behind the embedder interface. The ingestion process submits text chunks and receives vectors in original input order. The coordinator remains responsible for the Memoria process and persistence path; remote workers do not write to the coordinator's database or FAISS index.

See [Distributed embedding](DISTRIBUTED.md).

## 7. Operational boundary

The Hub orchestrates existing adapters as subprocesses. MemClamp supplies resource gates and release hooks to callers that integrate it. The `perf/` package estimates encoder operation counts and reports throughput/utilization estimates.

These components are adjacent to the core engine but do not replace its storage or retrieval responsibilities.

## 8. Compatibility notes (2.0.0)

2.0.0 adds the Hub, mass ingestion, MemClamp, distributed embedding, performance instrumentation, the pure FTS5 worker and generic ranked-retrieval evaluation **around** the existing engine. The retrieval, ranking, blackboard and storage code paths are unchanged, and every new subsystem is either off by default (`DIST_ENABLED`) or reproduces the previous behaviour with default settings (`MEMCLAMP_*`, `PERF_*`).

The ingestion, sharding, codebook and recovery logic that previously lived inside a benchmark-specific adapter is now general-purpose: `massingest/` drives it and `retrieval/dataset_shards/backend.py` (`DatasetShardBackend`) is the single durable-shard implementation. See [Mass ingestion](MASS_INGEST.md) and the [2.0.0 changelog](CHANGELOG_2.0.0.md).
