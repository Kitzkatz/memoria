<div align="center">

# Memoria

### Memory infrastructure first.

Local-first, LLM-agnostic memory with hybrid retrieval, multi-signal ranking and a plugin architecture.

![Version](https://img.shields.io/badge/version-2.0.0-7c5cff?style=for-the-badge)
![Python](https://img.shields.io/badge/python-3.12%2B-3776ab?style=for-the-badge&logo=python&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-2ea44f?style=for-the-badge)
![CPU only](https://img.shields.io/badge/GPU-not%20required-ff8a3d?style=for-the-badge)

**[Documentation](https://kitzkatz.github.io/memoria/)** &nbsp;|&nbsp;
**[Quick start](#quick-start)** &nbsp;|&nbsp;
**[Changelog](https://github.com/Kitzkatz/memoria/blob/main/memoria/docs/CHANGELOG_2.0.0.md)** &nbsp;|&nbsp;
**[PyPI](https://pypi.org/project/kitzkatz-memoria/)**

</div>

---

Memoria stores, retrieves, ranks and routes memory independently of the language model that consumes it. It requires no cloud service, API key, GPU or LLM.

| Local | Composable | Measurable | Lightweight |
|:---:|:---:|:---:|:---:|
| Your data stays on your machine | Workers, signals and backends plug in | Every signal can be evaluated independently | CPU-only operation; GPU optional |

## Quick start

```bash
python -m pip install kitzkatz-memoria
```

Python 3.12 or newer is required.

Memoria ships without model weights. Download the default embedding model once by following the [installation and setup documentation](https://kitzkatz.github.io/memoria/getting-started/).

```bash
memory store "Memoria is a local-first memory system."
memory recall "What is Memoria?"
memory info

memoria-hub serve        # Control center at http://127.0.0.1:5100
memoria-mcp              # MCP server for AI agents
```

From source:

```bash
git clone https://github.com/Kitzkatz/memoria.git
cd memoria/memoria
python -m pip install -e ".[dev]"      # Optional extras: onnx, probulator
```

## New in 2.0.0

| Feature | What it does |
|---|---|
| Hub | Central control center for adapters, ingestion, diagnostics, results, settings and tenants |
| Mass ingestion | Resumable, verified bulk loading of JSONL, JSON, CSV, TSV and text |
| MCP server | 13 tools giving AI agents access to durable memory |
| Tenants | Isolated instances and tenant-aware operation |
| Distributed embedding | Optional embedding across multiple computers; disabled by default |
| MemClamp | Configurable memory budgeting and workload gating |
| Instrumentation | Estimated FLOPs and GOPS with a live meter |
| Server hardening | Loopback by default; token authentication required for remote access |

See the [documentation](https://kitzkatz.github.io/memoria/) for subsystem details.

Upgrading from 1.x? Read the [2.0.0 changelog and upgrade notes](https://github.com/Kitzkatz/memoria/blob/main/memoria/docs/CHANGELOG_2.0.0.md).

## How it works

```mermaid
flowchart TD
    Q([Query]) --> B[Base retrieval]
    Q --> T[Temporal retrieval]
    B --> F[FAISS]
    B --> M[BM25]
    B --> G[Graph]
    F --> U[Fusion]
    M --> U
    G --> U
    U --> K[Base ranking]
    K --> R[Final RRF fusion]
    T --> R
    R --> O([Ranked results])
```

# Results

## LongMemEval-S

Evaluated against **LongMemEval-S** on 500 questions: 470 were retrieval-evaluable, while 30 were intentional abstentions. Of the 470 evaluable questions, **468 returned results** and **2 were retrieval failures**.

| Metric | Result |
|---|---:|
| Recall@1 | **89.8%** |
| Recall@3 | **96.4%** |
| Recall@5 | **97.9%** |
| Recall@10 | **98.9%** |
| Recall@30 | **99.6%** |
| Recall@50 | **99.6%** |
| Session NDCG@10 | **0.9257** |

Benchmark datasets are not included; obtain them from their publishers.

## Synthetic benchmark

A separate 4,632-question synthetic benchmark:

| Metric | Result |
|---|---:|
| Questions | **4,632** |
| Queries returning results | **99.46%** |
| Recall@1 | **32.60%** |
| Recall@3 | **39.98%** |
| Recall@5 | **52.03%** |
| Recall@10 | **78.76%** |
| Average query time | **~122.3 ms** |

These benchmarks measure different things and should not be treated as directly interchangeable.

# Benchmark environment

The published results above were obtained on deliberately modest hardware, not a dedicated workstation:

**Intel Celeron N4020 @ 1.10 GHz · ~3.7 GiB RAM · no GPU · Debian Linux · CPU-only**

## Memory usage

Measured peak resident memory on this system:

| Workload | Peak RSS |
|---|---:|
| LongMemEval — cached | **2.65 GiB** |
| LongMemEval — uncached | **2.65 GiB** |
| Average individual query | **580 MiB** |

These are measurements from the benchmark environment, not estimates.

## Performance

A representative end-to-end query averaged approximately **208.5 ms** on the benchmark system.

Configured retrieval deadline: **~125 ms**.

Actual latency varies with workload, cache state, memory size, candidate counts and hardware. The configured retrieval deadline and end-to-end query latency describe different parts of execution.

# Architecture

Memoria is organized around independent subsystems rather than a monolithic retrieval pipeline.

```text
                         MemorySystem
                              |
          +-------------------+-------------------+
          |                   |                   |
       Storage             Routing              Query
          |                   |              Processing
      Database          Type / Signal             |
     Vector Store          Routing                |
          |                   |                   |
          +-------------------+-------------------+
                              |
                         Blackboard
                              |
                          Scheduler
                              |
              +---------------+---------------+
              |               |               |
            FAISS           BM25            Graph
              |               |               |
           Phrase         Attribute        Temporal
              |               |               |
              +---------------+---------------+
                              |
                            Fusion
                              |
                           Ranking
                              |
                         Final Results
```

Major subsystems include FAISS vector retrieval, BM25 lexical retrieval, graph retrieval, phrase retrieval, attribute retrieval, temporal retrieval, multi-signal fusion, ranking and reranking, declarative type routing, signal routing, blackboard scheduling, persistent storage, plugin hooks and external adapters.

# Retrieval

Memoria runs multiple retrieval strategies in parallel rather than relying on a single embedding search.

**FAISS** — Semantic vector retrieval using local embeddings.

**BM25** — Lexical retrieval for exact terms, identifiers, names and textual matches that embeddings may underweight.

**Graph** — Relationship-oriented retrieval through stored graph structure.

**Phrase** — Phrase-sensitive matching for exact or near-exact textual relationships.

**Attribute** — Metadata and attribute-based retrieval.

**Temporal** — Runs independently of the base retrieval path, identifying temporal intent and producing its own ranking signal without calling the base Fusion worker. Its result merges with the base retrieval and ranking path through a final fusion stage. This keeps temporal retrieval independently measurable and ablatable rather than folding it into the core pipeline.

# Ranking

Retrieval candidates are combined and ranked using multiple signals rather than vector similarity alone:

- Semantic similarity
- Lexical relevance
- Graph relationships
- Phrase matches
- Attribute matches
- Temporal relevance
- Additional registered signals
- Reranking

Individual signals can be evaluated independently and extended through plugins.

# Blackboard and scheduler

Memoria uses a blackboard-based execution model to coordinate independent retrieval and processing workers.

Workers publish results to shared execution state while the scheduler controls task execution and completion policies.

This supports parallel execution, completion policies, time budgets, worker isolation, extensible scheduling and deterministic orchestration.

# Storage

Persistent memory storage is kept separate from retrieval implementation:

- Relational storage
- Vector indexes
- Metadata
- Graph relationships
- Retrieval-specific indexes
- Query and memory management

Retrieval workers can evolve without tying the underlying memory representation to a single strategy.

# Integrations

## Obsidian

A source-ingestion adapter for Obsidian vaults, supporting Markdown notes, frontmatter, wikilinks, note metadata and structured ingestion into Memoria.

Tested against real vault data and a dedicated adapter test suite.

## MCP

Memoria includes a Model Context Protocol server:

```bash
memoria-mcp
```

The server exposes 13 tools covering search, store (single and batch, with optional duplicate skipping), fetch, recent, update, delete (preview first; `confirm=true` to delete), goals, bulk-ingested datasets and statistics.

It also provides compact size-bounded results, typed output schemas, resources and prompts.

```bash
memoria-mcp --check
```

Verifies an installation.

```bash
memoria-mcp --transport streamable-http
```

Serves HTTP on localhost.

See the [MCP and integration documentation](https://kitzkatz.github.io/memoria/api/).

# Plugin system

A configuration-driven plugin architecture spanning:

- Analysis and evaluation
- Feedback
- Ingestion
- Lifecycle
- Query processing
- Ranking and reranking
- Retrieval
- Routing
- Scheduler policies
- Storage

Plugins can register retrieval workers, ranking signals, rerankers, query processors, type and signal routers, storage backends, vector stores, database backends, extractors, entity recognizers, benchmark adapters, feedback recorders and scheduler policies.

Loading supports automatic discovery, explicit activation, allowlists, denylists, runtime enable/disable, local plugins and entry-point plugins.

The denylist takes precedence when both allow and deny rules apply.

## Plugin generator

```bash
memory plugin create
```

Interactively creates a plugin module, optional tests, optional README documentation and the corresponding hook configuration.

# Interfaces

Python API · CLI · TUI · GUI · HTTP API · MCP

## CLI

```bash
memory --help
```

Example operations:

```bash
memory info
memory store "Memoria stores this locally."
memory recall "What does Memoria store?"
```

## Command-line entry points

| Command | Purpose |
|---|---|
| `memory` / `memory-tui` | CLI and terminal UI |
| `memoria-mcp` | MCP server |
| `memoria-hub` | Hub control center and adapter runner |
| `memoria-massingest` | Mass-ingestion pipeline |
| `memoria-dist` | Distributed worker, status and self-test |
| `memoria-perf` | FLOPs and GOPS estimates and probes |
| `memoria-probulate` | Probulator CLI |

# Installation

## PyPI

```bash
python -m pip install kitzkatz-memoria
```

Python 3.12 or newer is required.

## From source

```bash
git clone https://github.com/Kitzkatz/memoria.git
cd memoria/memoria
python -m pip install -e ".[dev]"
```

Optional extras include `onnx` and `probulator`.

No external LLM or API key is required for core memory and retrieval functionality.

# Configuration

Settings are layered:

**Built-in defaults → user configuration → environment variables**

Configuration covers database, embeddings, retrieval, ranking, scheduling, temporal retrieval, plugins, interfaces, logging and API services.

Environment variables use the `MEMORY_` prefix.

Example plugin configuration:

```toml
PLUGIN_ENABLED = true
PLUGIN_DIR = "plugins"
PLUGIN_AUTO_LOAD = true

PLUGIN_ENABLED_PLUGINS = []
PLUGIN_DISABLED_PLUGINS = []
```

Example environment configuration:

```bash
export MEMORY_PLUGIN_AUTO_LOAD=true
```

The distributed, MemClamp and performance subsystems use `DIST_*`, `MEMCLAMP_*` and `PERF_*` settings respectively.

See the [configuration guide](https://kitzkatz.github.io/memoria/configuration/).

# Benchmarking

Memoria includes infrastructure for evaluating retrieval, latency, ranking and memory-system behavior.

Supported evaluation and ingestion workflows include LongMemEval, LoCoMo, CUAD, Obsidian and GitHub ingestion, ranked-retrieval result analysis, synthetic workloads, benchmark analysis, result formatting, batch loading, memory extraction and question extraction.

Do not compare metrics across datasets or protocols as if they were one measurement. Retrieval quality, ingestion throughput (ONNX embedding rate versus FAISS add rate) and estimated FLOPs/GOPS are separate measurements.

See the [benchmark documentation](https://kitzkatz.github.io/memoria/benchmarks/).

# Project structure

```text
memoria/
├── blackboard/
├── benchmark/        # Benchmark adapters and ranking evaluation
├── cache/            # Settings, caches and configuration templates
├── config_profiles/  # Workload and embedding configuration profiles
├── core/
├── db/
├── distributed/      # Remote embedding coordinator and workers
├── docs/
├── graph/
├── hub/              # Adapter registry, job runner and GUI/API
├── ingestion/
├── massingest/       # Staged bulk-ingestion pipeline
├── memclamp/         # Memory policy and gates
├── memory/
├── memoria_mcp/
├── perf/             # Compute-cost model and meter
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

The repository also contains test infrastructure, development tooling and documentation.

Benchmark datasets are not included; obtain them from their publishers.

# Security

Every server binds to loopback by default, and remote access requires a token.

There is no built-in TLS.

Read the [security policy](https://github.com/Kitzkatz/memoria/blob/main/memoria/Security.md) before exposing Memoria to a network or reporting a vulnerability.

# Requirements

- Python 3.12 or newer
- Linux recommended
- Tested baseline: x86-64 with AVX2
- AVX-512 is never required
- GPU optional

# Contributors

| Contributor | Contribution |
|---|---|
| [KitzKatz](https://github.com/Kitzkatz) | Creator and maintainer |
| @juliankang4 | Tokenizer, chunking and casefolding commits; issue and bug reports that enabled safer isolation in candidate storage |
| @Njadtmohmad | Security reports that drove the 2.0.0 server hardening |

# License

Released under the [MIT License](https://github.com/Kitzkatz/memoria/blob/main/memoria/LICENSE.md).

<div align="center">

**Local. Composable. Measurable. Extensible.**

</div>
