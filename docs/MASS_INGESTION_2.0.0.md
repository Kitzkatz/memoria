# Mass ingestion (2.0.0)

## Basics

```bash
python -m massingest inspect --source /data/shards
python -m massingest ingest  --source /data/shards --dataset mydata --dry-run
python -m massingest ingest  --source /data/shards --dataset mydata --config-profile bulk_ingest
python -m massingest status  --source /data/shards --dataset mydata
python -m massingest verify  --source /data/shards --dataset mydata --deep
```

Shard files are read in natural filename order (`part_2` before `part_10`). `--shard-pattern 'part_*.jsonl.gz'`
narrows discovery. Do not add, remove or edit files in the folder between runs of one dataset.

`memory ingest /data/shards --dataset mydata` writes to the main store, which `memory recall` searches.
`python -m massingest ingest` defaults to `--store isolated`.

## A few source shards at a time

```bash
python -m massingest ingest --source /data/shards --dataset mydata --config-profile bulk_ingest --limit-shards 2
```

* A *source shard* is one input file. It is unrelated to `--batch-size` or `--shard-size` (vector shard).
* Each run takes the next 2 unconsumed files and prints available, selected, consumed and remaining.
* If interrupted, the next limited run finishes that same selection and adds no files to it.
* A run without `--limit-shards` takes everything left.
* Not allowed with `--consolidate` or `--on-duplicate skip`.
* A partly ingested main-store dataset may not be searchable yet. Finish it before relying on `recall`.

**Hub:** Run → **Mass ingest (any corpus)** → **Limit source shards this run**.

## Interruption

Ctrl-C, then run the same command again. After a hard kill (`kill -9`, power loss) `status` may say
`INCONSISTENT` until you resume; run the same command again, then `verify --deep`. If it still says so, stop.

## 2,000,000 documents (bulk_ingest configuration)

| Setting | Value | From |
|---|---|---|
| Model / dimension | all-MiniLM-L6-v2 / 384 | default |
| `FAISS_INDEX_TYPE` | ivfpq | bulk_ingest |
| `FAISS_NLIST` / `FAISS_NPROBE` | 1024 / 64 | bulk_ingest |
| `FAISS_M` / `FAISS_NBITS` | 96 / 8 | default |
| `SHARD_CODEBOOK_SAMPLE_SIZE` | 1,000,000 | default |
| `DATASET_SHARD_SIZE` / loaded | 500,000 / 4 | bulk_ingest |
| Memory clamp / merge reserve | 4096 / 4096 MiB | default |

Pass `--config-profile bulk_ingest` explicitly: automatic selection only happens for sources of 1 GiB or more.

```bash
# 0. model folder present (INSTALLATION.md), nothing overriding the defaults
python -m hub config show --profile bulk_ingest --changed
# 1. inspect and dry run
python -m massingest inspect --source /data/shards
python -m massingest ingest --source /data/shards --dataset run2m --config-profile bulk_ingest --dry-run
# 2. ingest (repeat the same line to resume)
python -m massingest ingest --source /data/shards --dataset run2m --config-profile bulk_ingest
# 3. verify, then consolidate with cleanup off
python -m massingest verify --source /data/shards --dataset run2m --deep
MEMORY_SHARD_DELETION_ENABLED=false MEMORY_SHARD_AUTO_CLEANUP=false \
  python -m massingest shard-consolidate --source /data/shards --dataset run2m --config-profile bulk_ingest
python -m massingest verify --source /data/shards --dataset run2m --deep
```

The `--source` folder must hold exactly the 2,000,000 records you mean to ingest. `--limit-docs` is not a
substitute: it leaves a larger dataset `PARTIAL`, and a partial dataset cannot be consolidated.

Consolidation embeds a 1,000,000-record training sample first, so it takes a long time on CPU.
Disk: extrapolating from a small test run, allow about 7 GB for vectors and journals plus your text database;
keep 20 GB free. This procedure has been exercised on small synthetic data, **not** at 2M.
