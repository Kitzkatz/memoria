# Running the benchmarks

Run every command from the `memoria/` folder of a source checkout (the folder that contains `pyproject.toml`).

## Before the first run

```bash
python -m pip install -e ".[dev]"
python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2').save('memory/models/all-MiniLM-L6-v2')"
```

Skip the second command if the model folder already exists. Replacing it changes the index identity.

## LongMemEval-S

### 1. Download the dataset

The file is about 264 MB.

```bash
mkdir -p ~/datasets
wget -P ~/datasets https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
```

### 2. Extract the question metadata (optional)

```bash
python benchmark/extract_questions.py --input ~/datasets/longmemeval_s_cleaned.json
```

This writes `benchmark_output/longmemeval_questions.json`, which the adapter reads automatically. Without it, the run prints a warning and answer-text matching is limited.

### 3. Run a short test

```bash
python benchmark/longmemeval_adapter.py --dataset ~/datasets/longmemeval_s_cleaned.json --limit 5
```

### 4. Run the full benchmark

```bash
python benchmark/longmemeval_adapter.py --dataset ~/datasets/longmemeval_s_cleaned.json --output benchmark_output/results/longmemeval_full.json
```

Per-question indexes are cached in `cache/faiss_indices`, so later runs reuse them. Without `--output`, results are written to `benchmark_output/results/longmemeval_<timestamp>.json`.

### 5. Read the results

```bash
python -m tools.benchmark_breakdown benchmark_output/results/longmemeval_full.json
python benchmark/benchmark_analyzer.py benchmark_output/results/longmemeval_full.json --explain 10
```

### Options

| Option | Effect |
|---|---|
| `--limit N` | Run only the first N questions |
| `--output FILE` | Name the result file |
| `--cache-dir DIR` | Move the index cache (default `cache/faiss_indices`) |
| `--rebuild-cache` | Discard cached indexes and rebuild them |
| `--retrieval-mode MODE` | `fusion` (default), another built-in mode, `worker:<name>` or `workers:<a,b>`. See [worker modes](benchmark_worker_modes.md). |

## Running from the Hub

The Hub reads files only inside the Memoria folder by default. A dataset anywhere else is refused with a message about `--root`. List both the dataset folder and the Memoria folder when starting the Hub, because `--root` replaces the default:

```bash
python -m hub serve --root ~/datasets --root "$PWD"
```

Open `http://127.0.0.1:5100`, go to **Run**, choose **LongMemEval**, select the dataset file and start the job.

The same setting is available as an environment variable (separate folders with `:`, or `;` on Windows):

```bash
export MEMORIA_HUB_ROOTS="$HOME/datasets:$PWD"
python -m hub serve
```

Running the adapter directly from the terminal, as in the steps above, is not affected by this restriction.

## LoCoMo

Obtain `locomo10.json` from the LoCoMo publishers.

```bash
python benchmark/locomoeval_adapter.py --dataset ~/datasets/locomo10.json --cache-dir cache/locomo --limit 5
python benchmark/locomoeval_adapter.py --dataset ~/datasets/locomo10.json --cache-dir cache/locomo
```

`--category N` (1 to 5) restricts the run to one question category.

## CUAD

Index the full corpus and evaluate the held-out questions:

```bash
python benchmark/cuad_adapter.py --corpus ~/datasets/CUADv1.json --questions ~/datasets/test.json --limit 20
python benchmark/cuad_adapter.py --corpus ~/datasets/CUADv1.json --questions ~/datasets/test.json
```

Details are in the [CUAD adapter guide](https://github.com/Kitzkatz/memoria/blob/main/memoria/benchmark/CUAD_ADAPTER.md).
