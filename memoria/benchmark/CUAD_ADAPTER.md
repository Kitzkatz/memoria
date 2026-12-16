# CUAD retrieval adapter

The CUAD adapter evaluates retrieval over a shared contract corpus. It is separate from the Dataset Probulator: the Probulator profiles and validates source data; this adapter ingests the corpus into an isolated, persistent Memoria benchmark database and runs benchmark questions.

## Dataset selection and schema

Pass a corpus JSON file and, optionally, a separate evaluation-question JSON file. For held-out evaluation, index the full contract corpus from `CUADv1.json` and query it with `test.json`. The adapter stores contract text and structural IDs, not QA labels from the corpus. If `--questions` is omitted, the corpus file also supplies the questions.

The native CUAD hierarchy is retained:

- `title` identifies a contract.
- `paragraphs[].context` is the source evidence text.
- `paragraphs[].qas[].id` and `.question` identify each query.
- `.is_impossible` is retained as the explicit no-answer label.
- `.answers[].text` and `.answer_start` are preserved. `answer_end` is derived only after verifying the exact source slice.

Contract contexts are split into overlapping, offset-preserving chunks. Defaults are 900 characters with 150 characters of overlap. Every chunk retains its source character range and contract/paragraph identity. Answer spans map to all chunks they intersect.

## Persistent preparation cache

The adapter uses a dedicated cache directory (`cache/cuad` by default), separate from Memoria's normal user database. It persists:

- `cuad.sqlite` — isolated benchmark memories and metadata.
- `bm25.pkl` — serialized lexical index.
- `faiss.index` — dense vector index when embeddings are enabled.
- `manifest.json` — dataset/chunk/embedder identity, completion state, and checkpointed memory count.

Ingestion is checkpointed after each successful batch. If interrupted, a later run resumes from the last recorded batch boundary when the database row count matches the checkpoint. A mismatch invalidates the partial cache rather than risking duplicate or misaligned IDs. Cache identity includes the corpus SHA-256, chunk settings, adapter/cache version, embedding model, and vector dimension. A changed identity rebuilds the isolated CUAD cache.

BM25-only runs automatically skip embedding work. A later dense/fusion run can reuse the same SQLite corpus and build the missing FAISS index without re-ingesting memories. A fresh dense/fusion ingestion persists its already-generated vectors instead of embedding them a second time.

## Visibility

During ingestion, the adapter reports completed memories, percentage, throughput in memories/second, elapsed time, and estimated remaining time after each batch. Dense-index construction reports the same. Query evaluation reports questions/second and average query latency. Cache hits, rebuilds, and partial-resume positions are explicit.

## Commands

Lexical smoke test (persistent cache; no embeddings):

```bash
python benchmark/cuad_adapter.py \
    --corpus cuad-main/data/CUADv1.json \
    --questions cuad-main/data/test.json \
    --limit 20 \
    --retrieval-mode bm25 \
    --skip-embedding \
    --cache-dir cache/cuad \
    --output benchmark_output/results/cuad_smoke.json
```

Prepare the complete corpus on stronger hardware, then transfer the entire `cache/cuad/` directory to the evaluation machine:

```bash
python benchmark/cuad_adapter.py \
    --corpus cuad-main/data/CUADv1.json \
    --questions cuad-main/data/test.json \
    --retrieval-mode fusion \
    --prepare-only \
    --cache-dir cache/cuad
```

Evaluate using the prepared cache (the adapter validates the manifest and reuses the DB/indexes):

```bash
python benchmark/cuad_adapter.py \
    --corpus cuad-main/data/CUADv1.json \
    --questions cuad-main/data/test.json \
    --retrieval-mode fusion \
    --cache-dir cache/cuad \
    --output benchmark_output/results/cuad_full.json
```

Use `--rebuild-cache` to explicitly discard and rebuild the CUAD cache. Use `--batch-size` to control ingestion/embedding batch size and `--progress-interval` to control progress reporting frequency. `--limit` limits evaluated questions only; it does not reduce the indexed corpus. `--chunk-chars` and `--chunk-overlap` change cache identity and must be recorded when comparing runs.

## Evaluation metrics

The adapter reports two separate evaluation layers.

### Memoria retrieval metrics

- Chunk Hit@K, Recall@K, and MRR.
- Complete answer-span chunk coverage@K.
- Paragraph Hit@K/NDCG and contract Hit@K/NDCG.
- Explicit no-answer question counts and candidate-return diagnostics. Candidate return on an unanswerable query is descriptive, not itself an answerability decision.

### Atticus CUAD-compatible scoring

The adapter also writes `nbest_predictions_.json` into a sibling directory named `<result_stem>_atticus/`, in the n-best prediction shape consumed by the official Atticus `evaluate.py`. This keeps predictions from separate runs from overwriting one another. It reports:

- AUPR.
- Precision at 80% recall.
- Precision at 90% recall.

The matching logic follows the upstream evaluator: lowercase text, remove `. , ; :`, replace `/` with spaces, compare word sets using Jaccard similarity with a 0.5 threshold, and apply the upstream `Parties` substring exception. The confidence sweep and precision-envelope calculation follow Atticus's script.

**Important limitation:** Memoria is a retrieval system, not a fine-tuned extractive-QA model. The adapter currently proposes sentence-like spans from retrieved passages and assigns deterministic rank-based confidence. These are retrieval-derived candidates scored with Atticus's metric protocol; they are not directly comparable to CUAD leaderboard results from trained span-extraction models. No gold answer text or offsets are used to generate predictions. The output is intended to measure whether retrieved evidence contains answer-like spans and to provide a reproducible starting point for adding a real span extractor later.

The `--official-max-candidates` option controls the maximum sentence-span candidates per question (default 50). `--limit` applies to the evaluation questions and therefore to the n-best prediction file as well; a limited smoke run is not a full CUAD test result.

No-answer questions are included in Atticus-compatible scoring: retrieved candidate spans on an unanswerable question count as false positives. They remain excluded from positive retrieval-recall denominators. Invalid-span questions can be retained with `--allow-invalid-spans`, but are excluded from positive retrieval metrics.
