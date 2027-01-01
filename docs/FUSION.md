# Retrieval fusion: RRF, Hydra and normalization

Memoria combines a dense (FAISS) ranking with a lexical (BM25 / FTS5) ranking, and optionally a graph head. This page
explains how each fusion method works, what was found when its weights were investigated, and how to evaluate the options
on your own data.

> **Evidence level.** The measurements here come from `python -m benchmark.fusion_lab`: **synthetic** corpora (generated
> embeddings and text) with **real** FAISS search, real BM25, and Memoria's real `fuse_heads` / `SecondPassWorker`. They
> show *mechanisms* and *relative differences*. They are **not LongMemEval results**, and no LongMemEval run was possible
> here (no dataset, no embedding model). Nothing on this page should be quoted as a LongMemEval score. The shipped defaults
> are unchanged; section [Recommended evaluation](#recommended-evaluation) says how to decide on real data.

## The methods

| mode | what it does |
|---|---|
| `fusion` / `fts5_fusion` | **Reciprocal rank fusion.** Each head contributes `1/(rank + k)`; scores are ignored. `FUSION_SEMANTIC_WEIGHT` (0..1) now weights dense vs. lexical (see below). |
| `hydra` / `fts5_hydra` | **Score-level early fusion** of dense, sparse and graph heads, followed by an optional lexical second pass (`HYDRA_SECOND_PASS_*`). Weights `HYDRA_DENSE_WEIGHT`, `HYDRA_SPARSE_WEIGHT`, `HYDRA_GRAPH_WEIGHT`, each in [0, 1]. |

Hydra's per-head arithmetic lives in the pure function `blackboard.hydra.fuse_heads` (tested against the original inline
code on thousands of random inputs). Two settings choose how scores are made comparable:

| setting | values | meaning |
|---|---|---|
| `HYDRA_NORMALIZATION` | `max` (**default**), `minmax` | `max`: dense and sparse scores are divided by that head's best score (an absent candidate contributes 0; the weakest hit is not stretched to 0). `minmax`: every head's candidate list is stretched to [0, 1] (weakest hit → 0, best → 1; a head with no spread contributes nothing). The graph head always uses min-max. |
| `HYDRA_DENSE_SCORE` | `inverse_distance` (**default**), `cosine` | `1/(1 + squared_L2)` or `1 - squared_L2/2` (cosine for unit vectors). |

Select the min-max variant with the ready-made profile: `--config-profile hydra_minmax` (or
`MEMORY_CONFIG_PROFILES=hydra_minmax`).

### Weight validation

Hydra weights are non-negative numbers; only their *ratios* affect the ranking, so `[0, 1]` is the documented convention and
not a limit (`2.0 / 0.5` ranks exactly like `1.0 / 0.25`, and values above 1 are honoured as before). A negative, NaN or
non-numeric value falls back to the default. **That fallback is now logged once** (previously it was silent, so an invalid
weight in a sweep ran as the default and looked like "the weight has no effect"). All three weights at 0 is also reported.
`FUSION_SEMANTIC_WEIGHT` is inherently in [0, 1] (it is `w` vs. `1 - w`) and is clamped to that range.

## Findings

### 1. `FUSION_SEMANTIC_WEIGHT` was a no-op (fixed)

The conventional fusion worker accepted `semantic_weight` and stored it, but plain RRF never used it. Any sweep of this
setting could not show differentiation, however it was configured. It now scales dense contributions by `2w` and lexical
ones by `2(1 − w)`, so the default `0.5` is **exactly** the previous behaviour (both factors are exactly 1.0; scores are
bit-identical) and every other value now changes the ranking. Covered by tests that fail if the weight is ignored again.

### 2. With the shipped `max` normalization, Hydra is no better than RRF in these experiments

Dense scores `1/(1+d)` on unit-length embeddings span a narrow band: across a 20-candidate list the weakest was **94% of the
best** (a 6% spread). BM25's weakest was **~50% of the best** (a 50% spread). `max` keeps those spreads, so within the
candidate set BM25's variation decides the order unless the dense weight is several times the sparse one, and the dense head
mostly acts as a *membership bonus* ("was this document in the dense list at all"). `min-max` stretches both heads to the same
range, so the weights actually balance them.

Held-out result (tuned on one synthetic corpus, evaluated on two others; 800 queries; nDCG@10; difference vs. shipped RRF
with a 95% paired-bootstrap interval):

| method | nDCG@10 | vs RRF |
|---|---|---|
| dense only | 0.785 | +0.197 [+0.166, +0.227] |
| sparse only | 0.253 | −0.335 |
| **RRF, equal weights (shipped)** | 0.588 | — |
| RRF, weighted, tuned | 0.596 | +0.008 [−0.008, +0.024] |
| **Hydra, shipped (`max`), no second pass** | 0.609 | +0.021 [+0.011, +0.031] |
| Hydra, shipped (`max`) + second pass | 0.577 | −0.011 [−0.023, −0.001] |
| Hydra, `minmax` | **0.853** | **+0.265 [+0.244, +0.286]** |
| Hydra, `minmax` + second pass | 0.829 | +0.241 [+0.216, +0.267] |
| `max` + `cosine` dense score | 0.699 | +0.111 |
| `minmax` + `cosine` dense score | 0.854 | +0.266 |

* **The normalization is what matters**, not the dense score transform: under min-max `inverse_distance` and `cosine` tie
  (0.853 vs 0.854).
* **Robust across scenarios** (3,000 docs, held-out): lexical-heavy mix (min-max +0.17 vs RRF), semantic-heavy (+0.39),
  weak dense embeddings (+0.18), default mix (+0.31). The shipped `max` variant is within 0.00…+0.03 of RRF in every one.
  Result files accompany the release (`fusion_scenario_*.json`, `fusion_source_limit_*.json`).
* **Longer candidate lists hurt max-scaling and RRF, not min-max.** Candidate list length 10 → 100: Hydra `max`
  0.711 → 0.537, RRF 0.666 → 0.548, `minmax` 0.895 → 0.869.
* **Weights matter more under min-max.** Near the defaults (weights in {0.4, 0.5, 0.6}), nDCG varies by 0.140 under `max`
  and 0.310 under `minmax`.

### 3. Caveats that matter

* **Min-max is not free.** At the *default* weights (0.5 / 0.5) it scored **0.681, below dense-only (0.785)** in the main
  experiment: its win above came from weights tuned on a separate corpus (dense about 2× sparse). Fusion quality depends on
  setting the weights for your data.
* A min-max score of 0 means "this head's weakest returned hit", the same as "this head did not return it". That is the
  documented price of using the full [0, 1] range (the `max` mode keeps them distinct).
* The lexical second pass **never helped** in these synthetic runs (it lowered nDCG@10 by 0.01 to 0.05 in every scenario, with either normalization). Its coverage and Dice features do not
  weight terms by rarity; whether it helps on real conversational memory is unmeasured here.
* The synthetic generator is mine: signal strengths, noise and the single-target relevance are assumptions. Real dense
  distance distributions may be less compressed than the synthetic ones: *if* real top-20 neighbours have cosines around
  0.35–0.65 (an assumption, not a measurement), 1/(1+d) would span roughly 25%, versus 6% here, which would shrink the
  effect rather than remove it.
  `python -m benchmark.fusion_lab` prints the head spreads so you can see them; Hydra's per-query diagnostics already
  record each head's distances and ranks for measuring them on real runs.
* Hydra's graph head was only exercised by a toy entity-match head.

## Recommended evaluation

Run LongMemEval (or your own retrieval benchmark) twice on identical data, changing only the normalization, then sweep
weights with the hub (`--override` exports `MEMORY_*` settings; `--profile` selects a settings profile):

```bash
# baseline: shipped behaviour
python -m hub run longmemeval --set dataset=longmemeval_s_cleaned.json --set retrieval_mode=hydra

# min-max normalization, default weights
python -m hub run longmemeval --set dataset=longmemeval_s_cleaned.json --set retrieval_mode=hydra --profile hydra_minmax

# a weight sweep point (repeat for a grid; only the ratio matters)
python -m hub run longmemeval --set dataset=longmemeval_s_cleaned.json --set retrieval_mode=hydra --profile hydra_minmax \
    --override HYDRA_DENSE_WEIGHT=1.0 --override HYDRA_SPARSE_WEIGHT=0.5
```

Tune weights on a development subset and report on questions the tuning never saw. Compare against `retrieval_mode=fusion`
(RRF) and report which differences exceed noise. (The adapters' `--optimize` flag adjusts the *ranker's* feature weights in
`ranking/adaptive_weighter.py`, not the fusion or Hydra weights.) Make `hydra_minmax` the default only if it wins on your
real data.

## Reproducing the synthetic experiments

```bash
python -m benchmark.fusion_lab --quick                       # ~1 min
python -m benchmark.fusion_lab --docs 5000 --queries-per-type 100 --json fusion.json
python -m benchmark.fusion_lab --docs 3000 --queries-per-type 70 --mix 0.6,0.1,0.15,0.15      # lexical-heavy
python -m benchmark.fusion_lab --docs 3000 --queries-per-type 70 --dense-quality 0.6          # weaker embeddings
python -m benchmark.fusion_lab --docs 3000 --queries-per-type 70 --source-limit 100           # longer candidate lists
```

The lab is seeded and deterministic; weights are tuned on a dev corpus over interior weights only (both heads active) and
every method is scored on different corpora.
