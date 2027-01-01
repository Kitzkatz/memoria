# Memoria 2.0.0

**Local-first, LLM-agnostic memory infrastructure with parallel hybrid retrieval, multi-signal ranking, declarative type routing, temporal retrieval, and a plugin-based architecture.**

Memoria provides a complete memory substrate without requiring a cloud service, API key, GPU, or even an LLM.

* **CPU-only** · **~4 GB RAM capable** · **No cloud dependency** · **No API keys required**
* **LLM optional** · **MIT licensed** · **Python**
* **CLI · TUI · GUI · API · MCP · Hub**
* **Pluggable retrieval and extension architecture**

## Documentation

Full documentation, architecture notes, configuration reference, adapter documentation, retrieval details, and benchmark methodology:

**https://kitzkatz.github.io/memoria/**

## What's new in 2.0.0

An operations layer around the 1.1.3 engine; retrieval, ranking and storage logic are unchanged. See the [2.0.0 changelog](docs/CHANGELOG_2.0.0.md).

* **Hub** — one control center for every adapter, ingestion workflow, diagnostics view, results comparison and settings view ([docs](docs/HUB.md)).
* **Mass ingestion** — `memory ingest FILE_OR_FOLDER`: resumable, verified bulk loading of JSONL, JSON, CSV, TSV and text, sized automatically for your machine; re-run the same command after any interruption ([docs](docs/MASS_INGEST.md)).
* **MemClamp** — configurable, pluggable memory gating ([docs](docs/MEMCLAMP.md)).
* **Distributed embedding** — optional multi-computer embedding behind the embedder interface, off by default ([docs](docs/DISTRIBUTED.md)).
* **FLOPs / GOPS instrumentation** — analytic encoder cost model and live meter (estimates, not hardware counters).
* **`fts5_sparse`** pure lexical worker.

### Benchmark worker development

CUAD, LongMemEval and LoCoMo share a worker-selection interface.
Use `--retrieval-mode worker:<name>` to isolate one registered worker, or
`--retrieval-mode workers:<name1,name2,...>` to test an explicit worker set.
See [`docs/benchmark_worker_modes.md`](docs/benchmark_worker_modes.md).

---

## What Is Memoria?

Memoria is memory infrastructure first — built to store, retrieve, rank, route, and manage information independently of whichever language model happens to consume it.

Rather than treating memory as a thin vector-search layer, Memoria combines multiple retrieval and ranking signals, with temporal retrieval running as a separately evaluable path that merges in at the end:

```text
                    ┌─────────────────────┐
                    │       Query         │
                    └──────────┬──────────┘
                               │
                 ┌─────────────┴─────────────┐
                 │                           │
          Base Retrieval              Temporal Retrieval
                 │                           │
        ┌────────┼────────┐                  │
        │        │        │                  │
      FAISS    BM25    Graph             Temporal
        │        │        │                  │
        └────────┴────────┘                  │
                 │                           │
               Fusion                        │
                 │                           │
            Base Ranking                     │
                 │                           │
                 └─────────────┬─────────────┘
                               │
                         Final RRF Fusion
                               │
                         Ranked Results
```

The system remains useful without an LLM. An LLM can be connected later as a consumer, generator, or optional reasoning layer.

---

# Results

## LongMemEval-S

Evaluated against **LongMemEval-S** on 500 questions: 470 were retrieval-evaluable, 30 were intentional abstentions. Of the 470, **468 returned results** and **2 were retrieval failures**.

| Metric          |     Result |
| ---------------- | ---------: |
| Recall@1          |  **89.8%** |
| Recall@3          |  **96.4%** |
| Recall@5          |  **97.9%** |
| Recall@10         |  **98.9%** |
| Recall@30         |  **99.6%** |
| Recall@50         |  **99.6%** |
| Session NDCG@10   | **0.9257** |

Full benchmark configuration, reproduction steps, and dataset handling are documented separately.

## Synthetic Benchmark

A separate 4,632-question synthetic benchmark:

| Metric                    |        Result |
| --------------------------- | ------------: |
| Questions                    |     **4,632** |
| Queries returning results     |    **99.46%** |
| Recall@1                      |    **32.60%** |
| Recall@3                      |    **39.98%** |
| Recall@5                      |    **52.03%** |
| Recall@10                     |    **78.76%** |
| Average query time             | **~122.3 ms** |

These two benchmarks measure different things — full methodology and interpretation live in the benchmark documentation.

---

# Benchmark Environment

The published numbers above were run on deliberately modest hardware, not a dedicated workstation:

**Intel Celeron N4020 @ 1.10 GHz · ~3.7 GiB RAM · no GPU · Debian Linux · CPU-only**

### Memory Usage

Measured peak resident memory on this system:

| Workload                   |     Peak RSS |
| --------------------------- | -----------: |
| LongMemEval — cached           | **2.65 GiB** |
| LongMemEval — uncached         | **2.65 GiB** |
| Average individual query        |  **580 MiB** |

These are real measurements from the benchmark environment, not estimates.

---

# Architecture

Memoria is organized around independent subsystems rather than a monolithic retrieval pipeline.

```text
                         MemorySystem
                              │
          ┌───────────────────┼───────────────────┐
          │                   │                   │
       Storage             Routing             Query
          │                   │                   │
      Database          Type / Signal       Processing
      Vector Store          Routing              │
          │                   │                  │
          └───────────────────┼──────────────────┘
                              │
                         Blackboard
                              │
                         Scheduler
                              │
              ┌───────────────┼───────────────┐
              │               │               │
            FAISS           BM25           Graph
              │               │               │
           Phrase         Attribute        Temporal
              │               │               │
              └───────────────┴───────────────┘
                              │
                           Fusion
                              │
                           Ranking
                              │
                         Final Results
```

Major subsystems: FAISS vector retrieval, BM25 lexical retrieval, graph retrieval, phrase retrieval, attribute retrieval, temporal retrieval, multi-signal fusion, ranking/reranking, declarative type routing, signal routing, blackboard scheduling, persistent storage, plugin hooks, and external adapters.

---

# Retrieval

Memoria runs multiple retrieval strategies in parallel rather than relying on a single embedding search.

**FAISS** — Semantic vector retrieval using local embeddings.

**BM25** — Lexical retrieval for exact terms, identifiers, names, and textual matches embeddings may underweight.

**Graph** — Relationship-oriented retrieval through stored graph structure.

**Phrase** — Phrase-sensitive matching for exact or near-exact textual relationships.

**Attribute** — Metadata and attribute-based retrieval.

**Temporal** — Runs independently of the base retrieval path, identifying temporal intent and producing its own ranking signal without calling the base Fusion worker. The result merges with the base retrieval/ranking path through a final fusion stage — keeping temporal retrieval independently measurable and ablatable rather than folded into the core pipeline.

---

# Ranking

Retrieval candidates are combined and ranked using multiple signals rather than vector similarity alone: semantic similarity, lexical relevance, graph relationships, phrase matches, attribute matches, temporal relevance, any additional registered signals, and reranking.

Individual signals can be evaluated independently and extended through plugins.

---

# Blackboard and Scheduler

Memoria uses a blackboard-based execution model to coordinate independent retrieval and processing workers. Workers publish results to shared execution state while the scheduler controls task execution and completion policies.

This supports parallel execution, completion policies, time budgets, worker isolation, extensible scheduling, and deterministic orchestration.

---

# Storage

Persistent memory storage is kept separate from retrieval implementation: relational storage, vector indexes, metadata, graph relationships, retrieval-specific indexes, and query/memory management. Retrieval workers can evolve without the underlying memory representation becoming tied to one strategy.

---

# Integrations

## Obsidian

A source-ingestion adapter for Obsidian vaults — markdown notes, frontmatter, wikilinks, note metadata, and structured ingestion into Memoria. Tested against real vault data and a dedicated adapter test suite.

## MCP

Memoria includes a Model Context Protocol server:

```bash
memoria-mcp
```

13 tools — search, store (single/batch, optional duplicate skipping), fetch, recent, update, delete (previews first; `confirm=true` to delete), goals, bulk-ingested datasets and stats — with compact size-bounded results, typed output schemas, resources and prompts. `memoria-mcp --check` verifies an installation; `--transport streamable-http` serves HTTP on localhost. See [docs/MCP.md](docs/MCP.md).

---

# Plugin System

A configuration-driven plugin architecture spanning analysis, evaluation, feedback, ingestion, lifecycle, query, ranking, retrieval, routing, scheduler, and storage.

Plugins can register retrieval workers, ranking signals, rerankers, query processors, type/signal routers, storage backends, vector stores, database backends, extractors, entity recognizers, benchmark adapters, feedback recorders, and scheduler policies.

Loading supports automatic discovery, explicit activation, allowlists, denylists, runtime enable/disable, local plugins, and entry-point plugins. The denylist takes precedence when both allow and deny rules apply.

### Plugin Generator

```bash
memory plugin create
```

Interactively creates a plugin module, optional tests, optional README documentation, and the corresponding hook configuration.

---

# Interfaces

Python API · CLI · TUI · GUI · HTTP API · MCP

### CLI

```bash
memory --help
```

```bash
memory info
memory store "Memoria stores this locally."
memory recall "What does Memoria store?"
```

---

# Installation

## PyPI

```bash
python -m pip install kitzkatz-memoria   # Python 3.12 or newer
```

## From Source

```bash
git clone https://github.com/KitzKatz/Memoria.git
cd Memoria/memoria
python -m pip install -e ".[dev]"      # extras: onnx, probulator
```

No external LLM or API key required for core memory and retrieval functionality.

---

# Quick Start

```bash
memory store "Memoria is a local-first memory system."
memory recall "What is Memoria?"
memory info
memoria-mcp
memory plugin create
python -m hub serve          # Hub GUI at http://127.0.0.1:5100
```

## Command-line entry points

| Command | Purpose |
|---|---|
| `memory` / `memory-tui` | CLI and terminal UI |
| `memoria-mcp` | MCP server |
| `memoria-hub` (`python -m hub`) | Hub control center and adapter runner |
| `memoria-massingest` (`python -m massingest`) | Mass-ingestion pipeline |
| `memoria-dist` (`python -m distributed`) | Distributed worker / status / self-test |
| `memoria-perf` (`python -m perf`) | FLOPs / GOPS estimates and probes |
| `memoria-probulate` | Probulator CLI |

---

# Configuration

Layered: built-in defaults → user configuration → environment variables.

Covers database, embeddings, retrieval, ranking, scheduling, temporal retrieval, plugins, interfaces, logging, and API services. Environment variables use the `MEMORY_` prefix.

```toml
PLUGIN_ENABLED = true
PLUGIN_DIR = "plugins"
PLUGIN_AUTO_LOAD = true

PLUGIN_ENABLED_PLUGINS = []
PLUGIN_DISABLED_PLUGINS = []
```

```bash
export MEMORY_PLUGIN_AUTO_LOAD=true
```

The distributed, MemClamp and performance subsystems use `DIST_*`, `MEMCLAMP_*` and `PERF_*`. See the [configuration guide](docs/CONFIGURATION.md); `cache/config.py` and `cache/config_template.toml` are authoritative.

---

# Benchmarking

Memoria includes infrastructure for evaluating retrieval, latency, ranking, and memory-system behavior — LongMemEval, LoCoMo, CUAD, Obsidian and GitHub ingestion, ranked-retrieval result analysis, synthetic workloads, benchmark analysis, result formatting, batch loading, memory extraction, and question extraction.

Do not compare metrics across datasets or protocols as if they were one measurement: retrieval quality, ingestion throughput (ONNX embed rate vs. FAISS add rate) and estimated FLOPs/GOPS are separate things.

Full reproduction commands, dataset preparation, cache behavior, and analysis tooling are documented separately rather than duplicated here.

---

# Performance

On the benchmark system described above, a representative query:

| Stage                 |       Average |
| ------------------------ | ------------: |
| Query processing          |      ~0.24 ms |
| Embedding                  |      ~79.8 ms |
| Retrieval                   |     ~101.9 ms |
| Scheduler wait                |      ~35.2 ms |
| Database                       |      ~30.9 ms |
| Ranking                         |      ~0.28 ms |
| Response construction            |       ~3.4 ms |
| **Total**                        | **~208.5 ms** |

Configured retrieval deadline: **~125 ms**. Actual latency varies with workload, cache state, memory size, candidate counts, and hardware — these numbers come from the Celeron N4020 / ~3.7 GiB RAM / CPU-only system above, not a GPU-equipped dev machine.

---

# Project Structure

```text
memoria/
├── blackboard/
├── benchmark/        # adapters (LongMemEval, LoCoMo, CUAD, Obsidian, GitHub, Probulator), ranking evaluation
├── cache/            # settings, caches, config template
├── config_profiles/  # bulk_ingest / onnx_embedder / sqlite_zstd settings profiles
├── core/
├── db/
├── distributed/      # remote embedding coordinator and workers
├── docs/
├── graph/
├── hub/              # adapter registry, job runner, GUI/API
├── ingestion/
├── massingest/       # staged bulk-ingestion pipeline
├── memclamp/         # memory policy and gates
├── memory/
├── memoria_mcp/
├── perf/             # compute-cost model and meter
├── plugins/
├── ranking/
├── retrieval/
├── routing/
├── routes/
├── shared/
├── system/
├── tools/
├── cli.py
├── tui.py
├── demo.py
├── pyproject.toml
└── README.md
```

The repository also contains test infrastructure, development tooling, and documentation. Benchmark datasets are not included; obtain them from their publishers.

---

# Documentation map

[Installation](docs/INSTALLATION.md) · [Architecture](docs/ARCHITECTURE.md) · [Configuration](docs/CONFIGURATION.md) · [Hub](docs/HUB.md) · [Mass ingestion](docs/MASS_INGEST.md) · [MemClamp](docs/MEMCLAMP.md) · [Distributed embedding](docs/DISTRIBUTED.md) · [Subsystems](docs/SUBSYSTEMS.md) · [Worker modes](docs/benchmark_worker_modes.md) · [CUAD](benchmark/CUAD_ADAPTER.md) · [Probulator](benchmark/probulator/README.md) · [Obsidian](benchmark/obsidian/README.md) · [Changelog](docs/CHANGELOG_2.0.0.md)

# Security notes

* Every server binds to loopback by default; a non-loopback bind is refused without a token.
* The API, GUI and MCP HTTP transports check `Host` and `Origin`, and require `MEMORIA_API_KEY` for any remote request.
* GUI file ingestion is disabled until `MEMORIA_INGEST_ROOTS` names the allowed directories.
* Full rules and how to report a vulnerability: [Security](Security.md).
* The distributed transport is a shared-secret token over plain HTTP: use a trusted LAN/VPN or an SSH tunnel.
* Treat benchmark datasets, pickle caches and generated indexes as data artifacts; they are git-ignored and should not be committed.

---

# Requirements

* Python 3.12+, Linux recommended
* x86-64 with AVX2 is the tested baseline; AVX-512 is never required
* ~4 GiB RAM recommended, CPU-only supported, GPU optional
* No cloud service, no API key, LLM optional

### Tested Hardware

**Intel Celeron N4020 @ 1.10 GHz · ~3.7 GiB RAM · no GPU · Debian Linux**

Despite the modest hardware, the full LongMemEval workload reached a measured peak RSS of **2.65 GiB**, with an average individual query peaking around **580 MiB**.

---

# License

MIT License.

---

## Memoria

**Memory infrastructure first.**
Local. Composable. Measurable. Extensible. Independent of any particular LLM.

Operations: [consolidation](docs/CONSOLIDATION_2.0.0.md), [mass ingestion](docs/MASS_INGESTION_2.0.0.md).
Multiple tenants and computers: [tenants and workers](docs/TENANTS_AND_WORKERS_2.0.0.md).
