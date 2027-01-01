---
title: Home
---

<section class="hero" markdown="1">

# Memory infrastructure first

Local-first, LLM-agnostic memory with hybrid retrieval, multi-signal ranking and a plugin architecture. No cloud, API key, GPU or LLM required.

[Get started](INSTALLATION.md){: .btn} [What's new in 2.0.0](CHANGELOG_2.0.0.md){: .btn .ghost}

</section>

```bash
pip install kitzkatz-memoria
```

## Start here

<div class="grid" markdown="1">
<div markdown="1">

### Learn

- [Installation](INSTALLATION.md)
- [Architecture](ARCHITECTURE.md)
- [Configuration](CONFIGURATION.md)
- [Subsystems](SUBSYSTEMS.md)

</div>
<div markdown="1">

### Ingest

- [Ingesting data](MASS_INGEST.md)
- [Mass ingestion runbook](MASS_INGESTION_2.0.0.md)
- [Consolidation](CONSOLIDATION_2.0.0.md)
- [MemClamp](MEMCLAMP.md)

</div>
<div markdown="1">

### Operate

- [Hub](HUB.md)
- [MCP server](MCP.md)
- [Tenants and workers](TENANTS_AND_WORKERS_2.0.0.md)
- [Distributed embedding](DISTRIBUTED.md)

</div>
<div markdown="1">

### Internals

- [Retrieval fusion](FUSION.md)
- [BP128](BP128.md)
- [CPU optimization](CPU_OPTIMIZATION.md)
- [Worker modes](benchmark_worker_modes.md)

</div>
</div>

## Benchmarks and adapters

- [Running the benchmarks](BENCHMARKS.md)
- [CUAD](https://github.com/Kitzkatz/memoria/blob/main/memoria/benchmark/CUAD_ADAPTER.md), [Probulator](https://github.com/Kitzkatz/memoria/blob/main/memoria/benchmark/probulator/README.md), [Obsidian](https://github.com/Kitzkatz/memoria/blob/main/memoria/benchmark/obsidian/README.md)

## Release information

- Changelogs: [2.0.0](CHANGELOG_2.0.0.md), [1.1.3](CHANGELOG_1.1.3.md), [1.1.2](CHANGELOG_1.1.2.md)
- [Release verification](RELEASE_VERIFICATION.md) and [coverage matrix](COVERAGE_MATRIX.md)
- [Security policy](https://github.com/Kitzkatz/memoria/blob/main/memoria/Security.md)

## Contributors

| Contributor | Contribution |
|---|---|
| [KitzKatz](https://github.com/Kitzkatz) | Creator and maintainer |
| Mohamad Njadat | Security reports that drove the 2.0.0 server hardening |
