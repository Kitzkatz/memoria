# Subsystems

Each lives in its own package, is off or behaviour-identical by default, and has its own tests.

| package | what | switch |
|---|---|---|
| `memclamp/` | the memory clamp (formerly hard-wired in the shard code), now configurable and pluggable | `MEMCLAMP_*` |
| `blackboard/fts5_pure.py` | `fts5_sparse`: a *pure* SQLite-FTS5 retrieval worker for every adapter | `--retrieval-mode fts5_sparse`, `FTSW_*` |
| `distributed/` | spread embedding over several computers | `DIST_ENABLED` (default off) |
| `perf/` | FLOPs / GOPS accounting | `PERF_*` (on; measurement only) |
| `benchmark/ranking_analysis.py` | ranked-retrieval result analysis used by `benchmark_analyzer.py` and the hub | - |
| `benchmark/ranking_eval.py` | topic/qrels loaders, rank metrics, ranked-run files, qrels/corpus checks | - |
| `config_profiles/bulk_ingest.py` | bulk-ingestion profile (default for sources of 1 GiB or more) | `--no-default-profile` to opt out |

## memclamp

The reserve gate (`MemAvailable` must exceed a reserve before a rolling shard conversion) and the
`gc` + `malloc_trim` after it were hard-coded in `retrieval/dataset_shards/index_manager.py`, and the
reserve was only readable through `getattr(settings, "DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB", 4096)`.
Now:

* every knob is a real setting (`MEMCLAMP_ENABLED`, `_STRATEGY`, `_RESERVE_MIB`, `_ON_LOW`, `_WAIT_SECONDS`,
  `_POLL_SECONDS`, `_TRIM_AFTER_RELEASE`, `_RSS_CAP_MIB`, `_BATCH_RESERVE_MIB`, `_ADAPTER_OVERRIDES`) and
  `DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB` is declared (default 4096, unchanged);
* **the defaults reproduce the previous behaviour, including the exact error messages**;
* strategies: `meminfo` (system MemAvailable), `cgroup` (container-aware), `rss` (process cap), `none`, `external`;
* `MEMCLAMP_ON_LOW = "wait"` polls until memory frees up instead of stopping the run;
* the ingestion pipeline can gate every batch (`MEMCLAMP_BATCH_RESERVE_MIB`) and releases memory at shard boundaries.

### Your own merge-and-flush adapter

The clamp never interferes with an adapter that owns its memory policy:

```toml
MEMCLAMP_ADAPTER_OVERRIDES = ["dataset_shards=external", "myadapter=external"]   # clamp stays out of the way
```

or plug your policy in as a strategy (its `on_release` runs where the clamp would `gc`/trim):

```python
import memclamp

class MergeFlush(memclamp.Strategy):
    name = "mergeflush"
    def available_mib(self):          # how much may I still use?  (None = unknown, inf = unconstrained)
        return my_budget.remaining_mib()
    def on_release(self):             # called after heavy steps
        my_merge_and_flush()

memclamp.register_strategy("mergeflush", lambda policy=None: MergeFlush())
# MEMCLAMP_ADAPTER_OVERRIDES = ["myadapter=mergeflush"]
```

`python -m hub clamp [--override ...]` shows the policy a run would use and live memory.

## Pure FTS5 worker

`fts5_sparse` is the lexical head of `fts5_fusion`/`fts5_hydra` promoted to a standalone worker: no dense vectors, no
graph, no fusion. Any adapter: `--retrieval-mode fts5_sparse` (or `worker:fts5_sparse`). Modes (`FTSW_QUERY_MODE`): `or`, `and`, `and_fallback`. Note: ingestion still embeds
records; the pure worker removes dense retrieval at query time, not ingestion.

## Distributed embedding

```
ingestion process (coordinator)                   other computers
DIST_ENABLED=true                                 python -m distributed worker \
  DistributedEmbedder -> chunk queue  <-- lease --   --coordinator http://HOST:5200 --token SECRET
  vectors reassembled in input order  <- result --
```

* only the coordinator touches the database; the pipeline sees one embedder, so checkpoints/journal/FAISS are unchanged;
* workers must reproduce the coordinator's probe vectors (same model/numerics) before they get work;
* chunks are leased with deadlines and retried; heartbeats keep slow chunks alive but are capped (`max_hold`) so a
  hung worker cannot hold a chunk forever; the local embedder is the last resort;
* results are checksummed, shape- and finiteness-checked;
* **trust model**: shared-secret token over plain HTTP - use a trusted LAN/VPN or an SSH tunnel. A non-loopback bind is refused without `DIST_TOKEN`.

Hook point: `python -m massingest ingest` (one call after the memory system is built).
`python -m distributed selftest` verifies the whole path on one machine.

## FLOPs / GOPS (`perf/`)

Analytic cost model for BERT-style encoders (MiniLM-L6: 22.6M params, ~1.6 GFLOP per 74-token passage), a live meter
reporting **executed vs useful** work (padding waste - the number that justifies length-sorting) and utilisation against a
peak you provide. Quantised backends (`uint8`/`int8`, including a `model_uint8.onnx` under the plain `onnx` backend, as in the
`onnx_embedder` profile) are reported as **GOPS**. `python -m perf estimate --docs 138000000 --measured-docs-per-s 127`.
`massingest` prints a `Compute` line with each progress block and a total in the final profile.

## Input handling

Corpus, topic and qrels readers consume a leading UTF-8 byte-order mark (common from Windows tools) so it can never
become part of the first id; decoding stays strict, so invalid UTF-8 is still rejected. Directories of bare compressed
shards (`part_00.gz`) are recognised as data; archives (`.tar.gz`) are not.

## Analyzer

`python benchmark/benchmark_analyzer.py result.json [--explain N] [--export out.json]` understands ranked-retrieval result files (a `per_query` mapping with metrics):
rank-of-first-relevant histogram, recall curve, failure triage, unjudged-hole accounting, graded behaviour, per-query metric
distributions. Metrics are recomputed from the ranked lists and cross-checked against `benchmark/ranking_eval.py`.
