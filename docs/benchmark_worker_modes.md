# Benchmark worker modes

CUAD, LongMemEval and LoCoMo share the same
`--retrieval-mode` worker-selection syntax. Existing named modes retain their
established meanings; `full` is deliberately not redefined across adapters.

```bash
# One worker, isolated
python benchmark/cuad_adapter.py --retrieval-mode worker:example_keyword_worker
python benchmark/longmemeval_adapter.py --retrieval-mode worker:example_keyword_worker
python benchmark/locomoeval_adapter.py --retrieval-mode worker:example_keyword_worker

# Explicit multi-worker experiment
python benchmark/longmemeval_adapter.py --retrieval-mode workers:faiss,bm25,example_keyword_worker
```

- `worker:<name>` selects exactly one worker.
- `workers:<a,b,...>` selects exactly that worker set; configured plugin workers
  are not silently appended.
- A custom worker named `example_keyword_worker` is loaded from
  `blackboard/worker_plugins/example_keyword_worker.py` and must implement the
  worker-plugin contract (`name`, `process`, `build_tasks`; optional `bind` and
  `shutdown`).
- Selecting built-in `bm25`, `fusion`, or `hydra` automatically enables BM25 and
  its inverted-index prerequisite. Selecting `phrase` enables phrase search
  and the inverted index. These settings are applied before system startup.
- Unknown extension workers compute/load the shared dense index by default,
  since they may consume query vectors or FAISS. On CUAD, LongMemEval, and
  LoCoMo, explicitly pass `--skip-embedding` only when your extension is known
  to be sparse-only. Known dense built-ins reject that combination.
- Include dependencies explicitly when your plugin needs them, for example
  `workers:faiss,bm25,my_plugin` or `workers:faiss,fts5_fusion,my_plugin`.
- `temporal` and `second_pass` are not standalone workers: temporal reweights
  an existing candidate list, and second-pass reranking runs inside Hydra.
- `graph`, `phrase`, and `attribute` are input-conditional. Inspect per-query
  `retrieval_submitted_sources` and source diagnostics when a query does not
  provide entities, phrases, or subject/attribute context.

The adapters keep active databases, FAISS indexes, embedding caches, query
history, feedback, and relevance persistence under their benchmark cache root.
Per-question/per-conversation/per-contract switches also rebuild or reset
scope-local derived indexes before querying.
