# Consolidation (2.0.0)

Consolidation merges a **completely ingested** dataset's vector shards into one published IVF-PQ index.
It is a separate step from ingestion and can be run at any later time.

## Four different things

| Step | What it does | Deletes anything? | When |
|---|---|---|---|
| Source retirement | Seals a full Flat vector shard, verifies it, marks it done | No (default) | Automatically during ingestion |
| Consolidation | Builds the shared index next to the Flat shards | No (default) | `shard-consolidate`, or `--consolidate` |
| Cleanup | Removes journals and staged files already covered by the published index | **Yes** | Only when you authorise it |
| Source deletion | Also removes the original Flat shards | **Yes, not reversible** | `shard-cleanup --include-sources` |

## Safe procedure (no cleanup)

Defaults: `SHARD_DELETION_ENABLED=false`, `SHARD_AUTO_CLEANUP=false`, `SHARD_AUTO_CONSOLIDATION=false`,
`SHARD_CLEANUP_CONFIRMATION=true`. A saved `config.toml` or `MEMORY_SHARD_*` variable can change them, so check first:

```bash
python -m hub config show --grep SHARD_
MEMORY_SHARD_DELETION_ENABLED=false MEMORY_SHARD_AUTO_CLEANUP=false \
  python -m massingest shard-consolidate --source /data/shards --dataset mydata --config-profile bulk_ingest
python -m massingest shard-status --source /data/shards --dataset mydata
python -m massingest verify --source /data/shards --dataset mydata --deep
```

Use the same `--source`, `--dataset`, `--store` and `--cache-dir` as the ingestion.
`memory shard-consolidate /data/shards --dataset mydata` is the same command for a `--store main` dataset
(`memory ingest` uses the main store; `python -m massingest ingest` defaults to isolated).

* **Profile:** datasets ingested with this release remember their profiles. For older datasets pass
  `--config-profile`. The command prints the `nlist`, `m`, `nbits`, `nprobe` and sample size it will use. Read that line.
* **Training sample:** `nlist=1024` needs at least 39,936 records.
* **Memory:** it pauses, keeping all sources, if free RAM is under `DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB` (4096).
  Free memory and run it again.

**Hub:** `python -m hub serve` → **Shards** → enter source, dataset, store and cache folder →
**Consolidate now**. Press **Show / refresh status** until consolidation reads `published`; it runs in the background.

## Cleanup (destructive, optional)

Verify first (`verify --deep` must say `COMPLETE (verified)`).

```bash
python -m massingest shard-cleanup --source /data/shards --dataset mydata          # preview, deletes nothing
export MEMORY_SHARD_DELETION_ENABLED=true
python -m massingest shard-cleanup --source /data/shards --dataset mydata          # preview, prints a token
python -m massingest shard-cleanup --source /data/shards --dataset mydata --confirm TOKEN
unset MEMORY_SHARD_DELETION_ENABLED
```

| Option | Effect |
|---|---|
| `SHARD_DELETION_ENABLED=true` | Master switch. Without it cleanup only previews. |
| `--confirm TOKEN` | Deletes exactly the previewed files. |
| `--include-sources` | **Also deletes the Flat originals.** Only the compressed vectors remain, and you cannot rebuild an exact index from them. Preview with this flag too, because the token covers the listed files. |
| `--yes` | Deletes without a token; only works with `SHARD_CLEANUP_CONFIRMATION=false`. |
| `SHARD_AUTO_CLEANUP=true` | Cleans journals automatically (needs deletion enabled and confirmation off). Leave off. |

Your source data files (`--source`) are never deleted by any of these.

**Hub:** Shards → **Preview cleanup**. **Delete previewed files** appears only after deletion is enabled in the
settings on that tab.
