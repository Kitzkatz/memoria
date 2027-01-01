# Ingesting data

Memoria ingests anything from a handful of notes to hundreds of millions of records with the same command. The
ingestion engine is resumable at every step, never mixes up two versions of a source, and never reports a partial
ingestion as complete.

```bash
memory ingest notes.jsonl            # ingest a file (or a folder of shards) into your Memoria store
memory ingest-status notes.jsonl     # not started / partial (resumable) / complete (verified)
memory ingest-verify notes.jsonl     # read-only integrity check;  --deep re-checks every index
```

Interrupted? Run the **same command again**. That is the whole recovery procedure for ordinary interruptions
(Ctrl-C, closed laptop, power loss, a killed process). A resume keeps the shard size the data was written with, even if
auto-config would now choose another.

Ingested data is searched automatically by `memory recall`, the HTTP API and the MCP server.

## Supported input

| format | records | id |
|---|---|---|
| `.jsonl` / `.ndjson` | one JSON object per line | `id`-like field (auto-detected, or `--id-field`) |
| `.json` | a JSON array, or an object holding one (`--list-key`) | same |
| `.csv` | header row required; quoted multi-line fields work | same, by column name |
| `.tsv` | `id<TAB>text` | first column |
| `.txt` | one document per non-blank line (or `id<TAB>text`) | `<file>:<line number>` |

Plain, `.gz`, `.bz2` and `.xz` are all accepted, as is a UTF-8 byte-order mark. Text is taken from a `text`-like field;
`--text-field title+body` joins several. A **directory** is read as an ordered set of shards in natural filename order
(`part_2` before `part_10`), including bare compressed files such as `part_00.gz`.

`python -m massingest inspect --source data/ --count` previews a source and counts its records before you commit to it.

## What you do not have to configure

* **Batch size, embedding batch size, shard size** are chosen from this machine's CPU threads, free memory and any
  container memory limit. Each choice is printed at start-up (`auto-config: ...`).
* Shards are always bounded, so memory does not grow with the size of the collection. Auto-config only ever *lowers* a
  shard setting that is still at its default; a value you set in `config.toml` is respected (with a warning if it looks
  too large for the machine).
* Sources of 1 GiB or more automatically get the `bulk_ingest` settings profile (IVF-PQ index, rolling shards, bulk
  SQLite loading, FTS5 instead of in-memory BM25).

Override anything: `--batch-size`, `--embed-batch-size`, `--shard-size`, `--shard-max-loaded`, `--no-shards`,
`--no-autoconfig`, `--config-profile NAME` (or `none`), `--no-default-profile`, `--limit-docs N`,
`--fts5` (keep the lexical index current while ingesting).

## Duplicates

Source ids must be unique within a dataset.

* **Default (`--on-duplicate error`)**: a batch that repeats an id is refused *before* it is embedded or written, so
  nothing partial is left behind and a resumed run cannot get stuck on it. Fix the source, or:
* **`--on-duplicate skip`**: keep the first occurrence of each id (`--dedupe-text` also drops identical text under
  different ids). The skip is a deterministic function of the source, so resuming gives the same result. Memory for this is
  bounded (derived from free RAM, `--dedupe-max-keys`); exceeding it is an error, never a silent pass-through.

Switching from `error` to `skip` after a refused run is safe. Switching from `skip` back to `error` fails loudly rather
than ingesting wrongly.

## Large shard sets: declare what you expect

```bash
memory ingest /data/shards/ --dataset big \
    --expected-shards 70 --expected-records 100000000 --shard-id-prefix 'docs_{shard:02d}_'
```

A missing shard, a record in the wrong shard, a malformed line or a wrong total fails loudly instead of producing a
silently incomplete corpus. Declaring any of these turns on `--strict`. `--expected-records` also lets the ingestion
verify the total before it is finalized: a source that ends early leaves the dataset **partial**, with everything
committed intact.

## How it stays safe

Per batch: embeddings are fsync'd to a write-ahead journal, then memories + the source ledger + the checkpoint commit in
**one SQLite transaction**, then vectors are added to the shard index; a shard is sealed and *retired* only after its
journal, the database ledger and the FAISS ids are proven to agree (and the journal is deleted only after that).

* **Source fingerprinting:** a checkpoint is honoured only if the source still has the same fingerprint (path, size,
  head/tail hashes for a file; full SHA-256 of every shard for a folder). A changed source is refused, never mixed in.
  `memory ingest-status` tells you which case you are in.
* **Atomic state:** the dataset registry (`dataset_shards/datasets.json`), manifests and retirement markers are written
  temp-file → fsync → rename.
* **Complete means verified:** a dataset is recorded `complete` only if the source ended naturally, any declared total
  matched, and checkpoint = source ledger = vector count. Anything else stays `partial`.
* **Searchable only when consistent:** at start-up the registered datasets are attached to search only if those three
  counts agree; otherwise they are skipped and the reason is logged. Attaching never modifies shard files, so a query
  process cannot interfere with an ingestion that is running.
* **Nothing is deleted unless you allow it:** retired embedding journals are kept unless `SHARD_DELETION_ENABLED =
  true`, and even then a journal is removed only after its shard index is verified. Consolidation removes no shard data.

### Reading `ingest-status` / `ingest-verify`

States: `NOT STARTED`, `PARTIAL (resumable)`, `COMPLETE (verified)`, `INCONSISTENT`. Every finding has a stable code and
says what to do. Exit status of `ingest-verify` is non-zero on any error.

| code | level | meaning / action |
|---|---|---|
| `uncommitted_batch` | info | embedded but not yet committed records; resuming reuses them |
| `journal_torn_tail` | warning | half-written journal frame after a crash; resuming repairs it |
| `index_behind_journal` | warning | the active shard's index file lags the committed records (refreshed on a schedule); the rest is in the journal; resuming rebuilds it |
| `shard_unretired` | warning | a shard was sealed but its retirement was interrupted; resuming completes it after verifying |
| `source_changed` | warning (complete) / error (partial) | the source differs from what was ingested; a finished dataset still reflects the old source, a partial one cannot be resumed |
| `ledger_mismatch`, `shard_count_mismatch` | error | counts disagree; **do not delete anything**, run `ingest-verify --deep` and keep the output |
| `index_missing`, `index_corrupt`, `vector_count_mismatch`, `memories_missing` | error | shard data damaged or removed (`--deep` finds corruption); re-ingest the affected dataset under a new name |
| `false_complete` | error | marked complete but the evidence says otherwise |

## Recovery cookbook

| situation | what to do |
|---|---|
| Ctrl-C, crash, `kill -9`, power loss | re-run the same command |
| not sure whether it finished | `memory ingest-status SOURCE` |
| want proof before relying on it | `memory ingest-verify SOURCE --deep` |
| "duplicate record id" | fix the source, or add `--on-duplicate skip` |
| "source differs from the one ingested" | the file changed: ingest it under a new `--dataset` name |
| status `INCONSISTENT` | keep all files, run `ingest-verify --deep --json`, and compare against the table above |

Automatically recovered after a kill: torn journal tails, embedded-but-uncommitted batches, index files behind the
database, shards sealed but not retired. These are covered by deterministic fault-injection tests and by a randomized
`kill -9` campaign (`tests/stress_kill_resume.py`).

## Stores

`memory ingest` writes to your normal Memoria store. For a private, throw-away database per dataset (benchmarking, trial
imports) use the engine directly with its default isolated store:

```bash
python -m massingest ingest --source corpus.jsonl.gz --dataset trial      # cache/massingest/trial/
python -m massingest ingest --source corpus.jsonl.gz --store main         # same as `memory ingest`
```

## Consolidation (optional)

`--consolidate` merges the retired shards into a single IVF-PQ index after the dataset is verified complete. It needs the
exact record count (counted for you if `--expected-records` is not given), trains a shared codebook from a deterministic
sample of the whole source, and cannot be combined with `--on-duplicate skip`.

The codebook sample is `SHARD_CODEBOOK_SAMPLE_SIZE` vectors (default 1,000,000), or the whole corpus if smaller. It
must be at least 39 x `FAISS_NLIST` (159,744 at the default 4096).

Consolidation keeps every per-shard Flat index and staged IVF-PQ file, including after publication. Plan disk space for
all three copies: with 384-dimensional vectors and `FAISS_M = 96` that is roughly 1.75 GB per million records, of which
about 1.5 GB is the Flat sources. Retained embedding journals (the default, `SHARD_DELETION_ENABLED = false`) add about
1.55 GB per million, for roughly 3.3 GB in total.

Searches that use the published index are approximate (IVF-PQ), so ordering can differ from the per-shard Flat
search. On a 6,000-record trial with `FAISS_NLIST=64`, all 40 sampled records stayed in their own top 10 and 37 of
40 queries kept the same first result.

### Settings, status and cleanup

| setting | default | effect |
|---|---|---|
| `SHARD_AUTO_CONSOLIDATION` | false | consolidate on every mass ingestion (skipped with `--on-duplicate skip` or `--no-shards`) |
| `SHARD_MANUAL_CONSOLIDATION` | true | allow `shard-consolidate` and `ingest --consolidate` |
| `SHARD_AUTO_CLEANUP` | false | remove retired journals and duplicate stages automatically; needs deletion enabled and confirmation off |
| `SHARD_DELETION_ENABLED` | false | permit any removal of shard data |
| `SHARD_CLEANUP_CONFIRMATION` | true | every deletion needs the preview's token (false: `--yes` is enough, and automatic cleanup may run) |

```bash
memory shard-status SOURCE
memory shard-consolidate SOURCE                          # a completed ingestion; needs the source and the embedder
memory shard-cleanup SOURCE                              # preview: files, sizes, token
memory shard-cleanup SOURCE --confirm TOKEN              # delete exactly what was previewed
memory shard-cleanup SOURCE --include-sources            # preview including Flat originals
```

Automatic cleanup never removes a Flat source. A shard whose source has been removed can no longer be searched on its
own; searches across all shards use the published index. Removing sources leaves only the compressed published vectors, so the
exact vectors can then be recreated only by embedding the text again. Every deletion is written to `deletions.jsonl`
in the dataset's shard directory.

### Memory clamp and mmap

`SHARD_MEMORY_CLAMP_MIB` (default 4096) limits the private memory one consolidation step adds; conversion batches are
sized from it and it is re-read at every batch boundary. `memory shard-clamp SOURCE --set MIB` changes it for one
dataset, also while a job runs. A step whose estimate does not fit stops with nothing lost; run the command again after
raising the clamp. It is not a kernel limit: FAISS allocates internally, so `shard-status` reports peak use and overruns.

With `SHARD_MMAP = true`, Flat sources and retired shards are mapped where FAISS supports it (`IO_FLAG_MMAP_IFC`);
otherwise the load falls back to memory and the status report says why. The published inverted lists are always mapped.
Mapped pages still occupy RAM while in use; they are reported separately as file-backed memory.

### Hub GUI

The **Shards** tab of `python -m hub serve` shows the same status, runs consolidation, previews and confirms cleanup, moves
a dataset's clamp, and saves the `SHARD_` settings to `config.toml` (the only keys the hub writes there).
`SHARD_CONSOLIDATION_THREADS` limits FAISS threads during consolidation.

### Triple check

`python tools/shard_triple_vet.py --scale quick|standard|large [--workdir DIR]` (also on the hub's Run tab) verifies
function, memory behaviour and crash/deletion safety on disposable data, and writes `report.json` in the work folder.
Each step is killed and reported if it passes `--max-ram-mib` (default 8192). Without `--only` it runs every group.

## Performance

`python -m benchmark.ingest_profile` profiles the real pipeline (real SQLite transactions, fsync'd journals, FAISS
shards, checkpoints; only the embedding model is replaced by a hash embedder whose speed you set with
`--embed-docs-per-s`). It reports **three different throughputs and never mixes them**: *embedding* (time inside the
embedder), *vector insertion* (FAISS add + shard persistence only) and *committed* (durable end to end), plus the SQLite
writer's own rate. Always measure your real model's rate separately; it is the number that decides everything else.

Measured on a 1-core 2.1 GHz Xeon VM (not your hardware; 384-dimensional vectors, 20k-250k records):

* Everything except embedding runs at **~7,500-8,500 committed records/s** and stays flat as the shard grows.
* With an emulated 150 docs/s model, committed throughput is **140 docs/s**: embedding is 94% of main-thread time, and the
  SQLite writer thread (which overlaps embedding) is busy ~0% of the time. Ingestion overhead is not the limit; the model is.

**A bottleneck found by profiling:** before this release the shard's whole FAISS index file was rewritten after *every*
batch (a side effect of `FAISS_SAVE_EVERY=100` with 512-record batches). That is quadratic in the shard size: committed
throughput fell from 10.6k to 4.7k records/s between 10k and 100k records, and a 500k-vector flat shard would have
written hundreds of GB over its lifetime. The embedding journal already makes every committed batch recoverable, so the
index file is now refreshed on a doubling schedule (`DATASET_SHARD_PERSIST_MIN_MIB`, default 64: save when the unsaved
vectors reach that size or the already-saved size, whichever is larger; always at shard seal, retire, finish and cancel).
Total bytes written are now linear in the data (about twice the final index), and a crash leaves at most about half of the
active shard to rebuild from the journal on resume. `ingest-verify --deep` reports a lagging index as the warning
`index_behind_journal`. Set the option to 0 to restore per-batch saves (slower; makes a *running* ingestion searchable).

## Engine reference

`massingest/` is the engine behind `memory ingest`; it can be driven directly (`python -m massingest ingest|status|verify|inspect`).

| module | purpose |
|---|---|
| `sources` | readers (TSV, JSONL, JSON, CSV, text), compression, shard directories, strict validation, shard-count index for instant resume-skip |
| `fingerprint` | source fingerprints, checkpoint ids, `FingerprintMemo` |
| `checkpoint` | validated resume points |
| `pipeline` | `MassIngestor`: embedding, journaling, commit, shard lifecycle |
| `dedupe` | duplicate policies |
| `autoconfig` | resource-aware defaults |
| `profiles` | default settings-profile selection |
| `session` | store layout, completion rule |
| `verify` | read-only status / verification |
| `frontdoor` | `memory ingest*` entry points |
| `backends`, `events`, `timing`, `cli` | glue, JSONL events, stage timing, command line |

The single durable-shard implementation is `retrieval/dataset_shards/backend.py`; `retrieval/dataset_shards/attach.py`
connects ingested datasets to search.

## Known limits

* **Verified here:** the pipeline, recovery paths, verification and attach logic are tested against real SQLite and real
  FAISS with a fake embedder (including `kill -9` campaigns). The real embedding model has been run end to end only at
  6,000 records, including `kill -9`, disk-full and IVF-PQ consolidation (`FAISS_NLIST=64`). Nothing near large-corpus
  scale has been run here; try `--limit-docs 1000` on your machine first.
* Deleting a memory removes it from the primary index and the database; its vector can remain in an ingested dataset's
  shard until that dataset is re-ingested (searches skip rows that no longer exist).
* BM25/TF-IDF structures are not built during ingestion (query-time concerns, excluded for huge corpora). Use `--fts5`.
* `--on-duplicate skip` re-reads the source from the start on resume (the instant shard-skip is bypassed) so the skip
  decisions stay identical.
