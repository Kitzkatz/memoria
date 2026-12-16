---
title: Memoria
---

# Memoria 2.0.0

**Local-first, LLM-agnostic memory infrastructure** with parallel hybrid retrieval, multi-signal ranking, temporal retrieval, plugins, and an operations layer (Hub, mass ingestion, MemClamp, distributed embedding, performance instrumentation).

No cloud service, API key, GPU or LLM is required. MIT licensed.

## Start here

- [Installation and operation](INSTALLATION.md)
- [Architecture](ARCHITECTURE.md)
- [Configuration](CONFIGURATION.md)

## Operations

- [Memoria Hub](HUB.md)
- [Mass ingestion](MASS_INGEST.md)
- [MemClamp](MEMCLAMP.md)
- [Distributed embedding](DISTRIBUTED.md)
- [Subsystem overview](SUBSYSTEMS.md)
- [BP128 lexical index](BP128.md) and [CPU optimization policy](CPU_OPTIMIZATION.md)

## Benchmarks

- [Benchmark worker modes](benchmark_worker_modes.md)
- [BP128 benchmark and measurements](BP128.md#measurements) (`python -m benchmark.bp128_bench`)
- [CUAD adapter](https://github.com/Kitzkatz/memoria/blob/main/memoria/benchmark/CUAD_ADAPTER.md)
- [Probulator](https://github.com/Kitzkatz/memoria/blob/main/memoria/benchmark/probulator/README.md)
- [Obsidian adapter](https://github.com/Kitzkatz/memoria/blob/main/memoria/benchmark/obsidian/README.md)

## Release notes

- [2.0.0](CHANGELOG_2.0.0.md) · [1.1.3](CHANGELOG_1.1.3.md) · [1.1.2](CHANGELOG_1.1.2.md)

Source: <https://github.com/Kitzkatz/memoria> · Package: [`kitzkatz-memoria`](https://pypi.org/project/kitzkatz-memoria/)
