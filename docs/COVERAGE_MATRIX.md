# 2.0.0 subsystem coverage matrix

Numbers are collected tests per file. "Runtime" means run here outside pytest, on Linux x86-64.

| Subsystem | Unit | Integration | Failure path | Boundary | Recovery | Runtime verification | Outstanding limitations |
|---|---|---|---|---|---|---|---|
| Mass ingest | sources 49, pipeline 31, dedupe 12, autoconfig 16 | realdb 6, cli_events 18, frontdoor 10 | verify 16, truncated archives, NaN vectors | 600 randomised sources | kill_resume 9, shard size on resume | real model 6,000 records; kill -9, disk full, changed memory | no large-corpus run |
| BP128 | backend 51, native 76 | equivalence 25, builds 5 | 1,500 corrupted inputs per kernel | every width 1-32, block edges | not applicable (immutable artifact) | quick bench, all kernels exact, peak 178 MiB; emulated Haswell self-test | experimental backend; no real Haswell timing |
| Shard manager | backend 12, journal 6, commands 23 | attach 12, source_retention 10 | unexplained files refused | zero and short journal tails | shard folder and re-encode crash points | triple vet 77/77 | not every helper read |
| Consolidation | consolidate_ingest 8 | recall before/after | memory reserve stop | codebook sample size | 36 injected kill points, reencode_crash 3 | real model, 4 shards | ordering changes under IVF-PQ |
| Retrieval and storage | hydra, fts5, temporal, crud 29 | query_handler e2e 8 | compression unavailable | tokenizer, case folding | FTS5 transaction, index first save | real recall, sqlite-zstd 0.3.5 | no quality benchmark rerun |
| MemClamp | memclamp 30 | shard_clamp_mmap 9 | low and unreadable memory | zero reserve | pause and resume | stop observed on 4 GB | cgroup counts page cache; not a kernel limit |
| HTTP API and GUI | api 61, gui 74, http_guard 14 | route_health | bad JSON, cross-site, rebound host | host name forms | not applicable | every OpenAPI route called | debug and benchmark routes have no dedicated assertions beyond api tests |
| CLI and chat | cli 71, memory_interface 27 | route_health | bad arguments, bad TOML, LLM down | not measured | not applicable | every subcommand --help | no real LLM server |
| Hub | registry 52, server 27, configview 50 | launch_jobs 29 | cross-site POST refused | not measured | lost jobs | served in fresh env; adapter flags checked | UI not driven in a browser |
| MCP | server 38, compat 8 | e2e 7, real 1 | rebound host and origin refused | not measured | not applicable | --check in fresh env | no third-party client |
| Distributed | distributed 56 | selftest, 3 workers | browser, host, Content-Length | chunk sizes | lease expiry, retries | one machine only | no multi-host run |
| Config | hub_configview, config_template 2 | profile tests | malformed TOML, unknown keys | not measured | not applicable | 30 documented defaults match | |
