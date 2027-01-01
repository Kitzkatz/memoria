"""Controlled fusion experiments on SYNTHETIC corpora with real dense (FAISS) and lexical (BM25) heads.

    python -m benchmark.fusion_lab                 # sensitivity + comparison report (~2 min)
    python -m benchmark.fusion_lab --quick         # small corpora, ~30 s
    python -m benchmark.fusion_lab --json out.json

**This is a synthetic benchmark. It is NOT LongMemEval and says nothing about LongMemEval scores.** Embeddings and
text are generated; what is real is the machinery under test: FAISS flat-L2 search, the BM25 backend, Memoria's
``fuse_heads`` and ``SecondPassWorker``. Because the data is synthetic, absolute numbers mean little and only
*differences between methods* on identically generated data are reported, always with paired bootstrap intervals.

Corpus (deterministic from the seed): documents have a topic (shared embedding direction + shared topical terms) and
two rare "key" terms. Four query types make the two signals independently informative:

* ``lexical``   the key terms match, the embedding is almost uninformative
* ``semantic``  only topical terms (ambiguous for BM25) but the embedding is close to the target
* ``balanced``  one key term + topical terms + a moderately close embedding
* ``decoy``     the embedding points at the target but a key term belongs to a *different* document

Protocol: weights are tuned on a DEV corpus and every method is evaluated on different TEST corpora (other seeds),
so no method is scored on data it was tuned on.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from benchmark import ranking_eval as E  # noqa: E402
from blackboard import hydra as H  # noqa: E402

TOP_K = 10
QUERY_TYPES = ("lexical", "semantic", "balanced", "decoy")


# ----------------------------------------------------------------------------------------
# synthetic corpus
# ----------------------------------------------------------------------------------------

@dataclass
class Corpus:
    tokens: List[List[str]]                       # per doc
    vectors: np.ndarray                           # (N, dim) float32, unit length
    queries: List[dict] = field(default_factory=list)
    keys: List[Tuple[str, str]] = field(default_factory=list)


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def build_corpus(docs: int, queries_per_type: int, seed: int, dim: int = 384, topics: int = 60,
                 mix: Dict[str, float] | None = None, dense_quality: float = 1.0) -> Corpus:
    rng = np.random.default_rng(seed)
    py = random.Random(seed)
    topic_vecs = unit(rng.standard_normal((topics, dim)))
    topic_terms = [[f"top{t}_{j}" for j in range(25)] for t in range(topics)]
    background = [f"bg{i}" for i in range(2000)]
    bg_w = [1.0 / (i + 1) ** 1.05 for i in range(2000)]
    content_words = background[100:1500]
    topic_of = np.array([py.randrange(topics) for _ in range(docs)])
    # doc vectors: topic direction plus doc-specific component -> in-topic cosine about 0.5
    vectors = unit(topic_vecs[topic_of] + 0.6 * unit(rng.standard_normal((docs, dim)))).astype(np.float32)   # in-topic cosine ~0.7
    pool = [f"key{i}" for i in range(max(50, int(docs * 0.12)))]       # each key term appears in ~15 documents
    keys, tokens = [], []
    for d in range(docs):
        k1, k2 = py.choice(pool), py.choice(pool)
        keys.append((k1, k2))
        words = [k1, k2] + py.choices(topic_terms[topic_of[d]], k=7) + py.choices(background, bg_w, k=12)
        py.shuffle(words)
        tokens.append(words)
    corpus = Corpus(tokens=tokens, vectors=vectors, keys=keys)
    mix = mix or {t: 1.0 for t in QUERY_TYPES}
    total = sum(mix.values())
    for qtype in QUERY_TYPES:
        for _ in range(int(round(queries_per_type * len(QUERY_TYPES) * mix.get(qtype, 0.0) / total))):
            t = py.randrange(docs)
            noise = unit(rng.standard_normal(dim))
            bgw = [py.choice(content_words) for _ in range(2)]            # mid-frequency filler, as real content words
            tt = topic_terms[topic_of[t]]

            def qvec(lo, hi):                                              # signal strength varies continuously per query
                alpha = py.uniform(lo, hi) * dense_quality       # <1 models a weaker embedding model
                return unit(alpha * vectors[t] + math.sqrt(max(1e-6, 1 - alpha * alpha)) * noise)
            if qtype == "lexical":
                toks = (list(keys[t]) if py.random() < 0.6 else [py.choice(keys[t])]) + bgw   # sometimes only one (ambiguous) key
                qv = qvec(0.05, 0.40)
            elif qtype == "semantic":
                toks = py.sample(tt, 3) + bgw[:1]
                qv = qvec(0.25, 0.60)
            elif qtype == "balanced":
                toks = [py.choice(keys[t])] + py.sample(tt, 2) + bgw[:1]
                qv = qvec(0.15, 0.45)
            else:  # decoy: the key term belongs to another document, the embedding points at t
                u = py.randrange(docs)
                while u == t:
                    u = py.randrange(docs)
                toks = [keys[u][0]] + py.sample(tt, 2) + bgw[:1]
                qv = qvec(0.20, 0.55)
            corpus.queries.append({"type": qtype, "tokens": toks, "vector": qv.astype(np.float32), "target": t + 1})
    return corpus


# ----------------------------------------------------------------------------------------
# heads (real FAISS, real BM25) -> per-query candidate lists in production formats
# ----------------------------------------------------------------------------------------

class Heads:
    def __init__(self, corpus: Corpus, workdir: Path, source_limit: int):
        import faiss
        from retrieval.backends.bp128 import BP128Backend
        self.corpus = corpus
        self.limit = source_limit
        self.index = faiss.IndexFlatL2(corpus.vectors.shape[1])
        self.index.add(corpus.vectors)
        rows = [{"id": i + 1, "tokens": toks} for i, toks in enumerate(corpus.tokens)]
        self.bm25 = BP128Backend.build(rows, workdir / "bm25")
        self.entity_docs: Dict[str, List[int]] = {}
        for i, (k1, k2) in enumerate(corpus.keys):
            for k in {k1, k2}:
                self.entity_docs.setdefault(k, []).append(i + 1)

    def run(self) -> List[dict]:
        qvecs = np.stack([q["vector"] for q in self.corpus.queries])
        dist, idx = self.index.search(qvecs, self.limit)
        out = []
        for q, drow, irow in zip(self.corpus.queries, dist, idx):
            dense = [(int(i) + 1, float(d)) for i, d in zip(irow, drow) if i >= 0]
            sparse, _ = self.bm25.search(q["tokens"], limit=self.limit)
            hits: Dict[int, int] = {}
            for tok in set(q["tokens"]):
                for doc in self.entity_docs.get(tok, ()):
                    hits[doc] = hits.get(doc, 0) + 1
            graph = sorted(hits.items(), key=lambda kv: (-kv[1], kv[0]))[: self.limit]
            out.append({"dense": dense, "sparse": sparse, "graph": [(d, float(s)) for d, s in graph]})
        return out


class _TokenDB:
    def __init__(self, tokens):
        self.tokens = tokens

    def fetch_many(self, ids):
        return {i: {"tokens": self.tokens[i - 1]} for i in ids}


# ----------------------------------------------------------------------------------------
# fusion methods: (head outputs, params) -> ranked doc ids
# ----------------------------------------------------------------------------------------

def m_dense(h, **_):
    return [d for d, _ in h["dense"]][:TOP_K]


def m_sparse(h, **_):
    return [d for d, _ in h["sparse"]][:TOP_K]


def m_rrf(h, w_d=1.0, w_s=1.0, k=60, **_):
    """Reciprocal rank fusion exactly as FusionWorker does it when w_d == w_s == 1; weighted otherwise."""
    score: Dict[int, float] = {}
    for rank, (d, _) in enumerate(h["dense"], start=1):
        score[d] = score.get(d, 0.0) + w_d / (rank + k)
    for rank, (d, _) in enumerate(h["sparse"], start=1):
        score[d] = score.get(d, 0.0) + w_s / (rank + k)
    return [d for d, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))][:TOP_K]


def make_hydra(normalization, dense_score, second_pass, token_db=None):
    sp = H.SecondPassWorker(token_db) if second_pass else None

    def method(h, w_d=0.5, w_s=0.5, w_g=0.25, **_):
        fusion = H.fuse_heads(h["dense"], h["sparse"], h["graph"], w_d, w_s, w_g, normalization, dense_score)
        ranked = fusion["ranked"]
        if sp is not None:
            ranked, _ = sp.rerank(ranked, h["_tokens"], top_k=TOP_K)
        return [d for d, _ in ranked][:TOP_K]
    return method


def metrics_for(ranked: Sequence[int], target: int) -> Tuple[float, float, float, float]:
    qrels = {target: 2}
    return (E.ndcg_at_k(ranked, qrels, 10), E.reciprocal_rank_at_k(ranked, qrels, 10),
            E.recall_at_k(ranked, qrels, 10), 1.0 if target in ranked[:1] else 0.0)


def evaluate(method: Callable, heads: List[dict], corpus: Corpus, **params) -> Dict[str, np.ndarray]:
    rows = [metrics_for(method(h, **params), q["target"]) for h, q in zip(heads, corpus.queries)]
    arr = np.array(rows, dtype=np.float64)
    return {"ndcg": arr[:, 0], "mrr": arr[:, 1], "recall10": arr[:, 2], "p1": arr[:, 3]}


def paired_bootstrap(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n: int = 1000) -> Tuple[float, float, float]:
    """Mean difference a-b with a 95% paired bootstrap interval."""
    diff = a - b
    idx = rng.integers(0, diff.size, size=(n, diff.size))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ----------------------------------------------------------------------------------------
# experiments
# ----------------------------------------------------------------------------------------

GRID = (0.0, 0.25, 0.5, 0.75, 1.0)          # sensitivity sweep (includes single-head extremes)
INTERIOR = (0.25, 0.5, 0.75, 1.0)            # tuning grid: both heads always active, weights in (0, 1]
NEAR_DEFAULT = (0.4, 0.5, 0.6)               # what a small 'weight test' around the defaults explores


def prepare(docs, qpt, seed, source_limit, workdir, mix=None, dense_quality=1.0):
    corpus = build_corpus(docs, qpt, seed, mix=mix, dense_quality=dense_quality)
    heads = Heads(corpus, workdir / f"c{seed}", source_limit)
    outputs = heads.run()
    for h, q in zip(outputs, corpus.queries):
        h["_tokens"] = q["tokens"]
    return corpus, outputs


def method_table(corpus) -> Dict[str, Callable]:
    db = _TokenDB(corpus.tokens)
    return {
        "dense only": m_dense,
        "sparse only": m_sparse,
        "rrf (equal weights, as shipped)": lambda h, **_: m_rrf(h, w_d=1.0, w_s=1.0),
        "rrf (weighted, tuned)": m_rrf,
        "hydra (shipped: max, no 2nd pass)": make_hydra("max", "inverse_distance", False),
        "hydra (shipped: max + 2nd pass)": make_hydra("max", "inverse_distance", True, db),
        "minmax sum": make_hydra("minmax", "inverse_distance", False),
        "minmax sum + 2nd pass": make_hydra("minmax", "inverse_distance", True, db),
        "max + cosine": make_hydra("max", "cosine", False),
        "minmax + cosine": make_hydra("minmax", "cosine", False),
        "max + cosine + 2nd pass": make_hydra("max", "cosine", True, db),
        "minmax + cosine + 2nd pass": make_hydra("minmax", "cosine", True, db),
    }


def head_statistics(corpus, heads) -> dict:
    """Dynamic range of each head's candidate scores: why a weight may not matter."""
    dense_ratio, sparse_ratio, dense_gap, dense_n, sparse_n = [], [], [], [], []
    for h in heads:
        if len(h["dense"]) >= 2:
            s = [1.0 / (1.0 + d) for _, d in h["dense"]]
            dense_ratio.append(min(s) / max(s))
            dense_gap.append(h["dense"][-1][1] - h["dense"][0][1])
        if len(h["sparse"]) >= 2:
            sparse_ratio.append(h["sparse"][-1][1] / h["sparse"][0][1])
        dense_n.append(len(h["dense"]))
        sparse_n.append(len(h["sparse"]))
    return {
        "dense_weakest_over_best_after_inverse_distance": float(np.mean(dense_ratio)),
        "dense_l2_gap_best_to_weakest": float(np.mean(dense_gap)),
        "sparse_weakest_over_best": float(np.mean(sparse_ratio)),
        "mean_dense_candidates": float(np.mean(dense_n)), "mean_sparse_candidates": float(np.mean(sparse_n)),
    }


def sensitivity(corpus, heads, methods, names, graph_w=0.25) -> Dict[str, dict]:
    """Does changing the weights change anything? nDCG range over the weight grid and how many top-10 lists move."""
    out = {}
    for name in names:
        fn = methods[name]
        scores, lists = {}, {}
        for w_d, w_s in itertools.product(GRID, GRID):
            if w_d == 0.0 and w_s == 0.0:
                continue
            res, tops = [], []
            for h, q in zip(heads, corpus.queries):
                ranked = fn(h, w_d=w_d, w_s=w_s, w_g=graph_w)
                res.append(metrics_for(ranked, q["target"])[0])
                tops.append(tuple(ranked))
            scores[(w_d, w_s)] = float(np.mean(res))
            lists[(w_d, w_s)] = tops
        ref = lists[(0.5, 0.5)]
        changed = {k: float(np.mean([a != b for a, b in zip(v, ref)])) for k, v in lists.items() if k != (0.5, 0.5)}
        interior = [v for (wd, ws), v in scores.items() if wd > 0 and ws > 0]
        near = {}
        for w_d, w_s in itertools.product(NEAR_DEFAULT, NEAR_DEFAULT):
            near[(w_d, w_s)] = [tuple(fn(h, w_d=w_d, w_s=w_s, w_g=graph_w)) for h in heads]
        near_ref = near[(0.5, 0.5)]
        near_changed = float(np.mean([np.mean([a != b for a, b in zip(v, near_ref)]) for k, v in near.items() if k != (0.5, 0.5)]))
        near_ndcg = [float(np.mean([metrics_for(list(r), q["target"])[0] for r, q in zip(v, corpus.queries)])) for v in near.values()]
        out[name] = {
            "near_default_ndcg_range": max(near_ndcg) - min(near_ndcg),
            "near_default_top10_changed": near_changed,
            "ndcg_min": min(scores.values()), "ndcg_max": max(scores.values()),
            "ndcg_range": max(scores.values()) - min(scores.values()),
            "ndcg_range_both_heads_active": max(interior) - min(interior),
            "top10_changed_vs_default_mean": float(np.mean(list(changed.values()))),
            "top10_changed_at_0.25_0.75": changed[(0.25, 0.75)],
            "top10_changed_at_0.75_0.25": changed[(0.75, 0.25)],
            "best_weights": max(scores, key=scores.get), "grid": {f"{k[0]},{k[1]}": v for k, v in scores.items()},
        }
    return out


def tune(corpus, heads, method, weight_grid) -> Tuple[dict, float]:
    best, best_score = None, -1.0
    for params in weight_grid:
        score = float(evaluate(method, heads, corpus, **params)["ndcg"].mean())
        if score > best_score:
            best, best_score = params, score
    return best, best_score


def weight_grid(three_heads: bool, rrf: bool = False):
    if rrf:
        return [{"w_d": a, "w_s": b} for a, b in itertools.product(INTERIOR, INTERIOR)]
    return [{"w_d": a, "w_s": b, "w_g": g} for a, b in itertools.product(INTERIOR, INTERIOR) for g in ((0.0, 0.25, 0.5) if three_heads else (0.0,))]


def run(args) -> dict:
    import tempfile
    work = Path(tempfile.mkdtemp(prefix="fusionlab-"))
    docs, qpt = (2500, 60) if args.quick else (6000, 250)
    docs, qpt = args.docs or docs, args.queries_per_type or qpt
    report: dict = {"synthetic": True, "docs": docs, "queries": qpt * len(QUERY_TYPES), "source_limit": args.source_limit, "top_k": TOP_K}
    try:
        mix = dict(zip(QUERY_TYPES, (float(x) for x in args.mix.split(',')))) if args.mix else None
        dq = args.dense_quality
        report.update(mix=mix, dense_quality=dq)
        dev_corpus, dev_heads = prepare(docs, qpt, args.seed, args.source_limit, work, mix, dq)
        report["head_statistics"] = head_statistics(dev_corpus, dev_heads)
        methods = method_table(dev_corpus)

        names = ["hydra (shipped: max, no 2nd pass)", "hydra (shipped: max + 2nd pass)", "minmax sum", "minmax sum + 2nd pass", "rrf (weighted, tuned)"]
        report["sensitivity"] = sensitivity(dev_corpus, dev_heads, methods, names)

        # held-out comparison: tune on dev, test on other corpora
        tests = [prepare(docs, qpt, args.seed + s, args.source_limit, work, mix, dq) for s in (1, 2)]
        rng = np.random.default_rng(0)
        tuned = {}
        compare = [n for n in methods if n not in ("dense only", "sparse only")]
        for name in compare:
            fn = methods[name]
            if name == "rrf (equal weights, as shipped)":
                params, default = {}, {}
            elif name == "rrf (weighted, tuned)":
                params, dev_score = tune(dev_corpus, dev_heads, fn, weight_grid(False, rrf=True))
                default = {"w_d": 1.0, "w_s": 1.0}
            else:
                params, dev_score = tune(dev_corpus, dev_heads, fn, weight_grid(True))
                default = {"w_d": 0.5, "w_s": 0.5, "w_g": 0.25}
            tuned[name] = (params, default)
        report["tuned_weights_on_dev"] = {n: v[0] for n, v in tuned.items()}
        rows = {}
        for name, fn in [(n, methods[n]) for n in ("dense only", "sparse only")] + [(n, methods[n]) for n in compare]:
            per = {"ndcg": [], "mrr": [], "recall10": [], "p1": []}
            per_type = {t: [] for t in QUERY_TYPES}
            for corpus, heads in tests:
                params = tuned.get(name, ({}, {}))[0] if name in tuned else {}
                res = evaluate(fn, heads, corpus, **params)
                for k in per:
                    per[k].append(res[k])
                for t in QUERY_TYPES:
                    mask = np.array([q["type"] == t for q in corpus.queries])
                    per_type[t].append(res["ndcg"][mask])
            rows[name] = {"tuned": {k: np.concatenate(v) for k, v in per.items()},
                          "by_type": {t: np.concatenate(v) for t, v in per_type.items()}}
            # also the shipped default weights, untuned
            if name in tuned:
                d = []
                for corpus, heads in tests:
                    d.append(evaluate(fn, heads, corpus, **tuned[name][1])["ndcg"])
                rows[name]["default_ndcg"] = np.concatenate(d)
        base = rows["rrf (equal weights, as shipped)"]["tuned"]["ndcg"]
        shipped = rows["hydra (shipped: max + 2nd pass)"]["default_ndcg"]
        table = {}
        for name, r in rows.items():
            mean = float(r["tuned"]["ndcg"].mean())
            row = {"ndcg10": mean, "mrr10": float(r["tuned"]["mrr"].mean()), "recall10": float(r["tuned"]["recall10"].mean()),
                   "p@1": float(r["tuned"]["p1"].mean()),
                   "by_type_ndcg": {t: float(v.mean()) for t, v in r["by_type"].items()}}
            row["vs_rrf_tuned"] = paired_bootstrap(r["tuned"]["ndcg"], base, rng)
            row["vs_shipped_default"] = paired_bootstrap(r["tuned"]["ndcg"], shipped, rng)
            if "default_ndcg" in r:
                row["default_weights_ndcg10"] = float(r["default_ndcg"].mean())
            table[name] = row
        report["heldout"] = table
        report["heldout_queries"] = int(base.size)
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)
    return report


def show(report: dict) -> None:
    print(f"SYNTHETIC corpora: {report['docs']} docs, {report['queries']} queries each; heads: FAISS flat-L2 + BM25; "
          f"source_limit={report['source_limit']}, top_k={report['top_k']}")
    hs = report["head_statistics"]
    print("\nHead score dynamic range (why a weight may not matter):")
    print(f"  dense  1/(1+d): weakest candidate is {100 * hs['dense_weakest_over_best_after_inverse_distance']:.0f}% of the best "
          f"(squared-L2 gap best->weakest only {hs['dense_l2_gap_best_to_weakest']:.3f})")
    print(f"  sparse BM25   : weakest candidate is {100 * hs['sparse_weakest_over_best']:.0f}% of the best")
    print("\nWeight sensitivity on the dev corpus (grid w_dense,w_sparse in {0,.25,.5,.75,1}; nDCG@10):")
    print(f"  {'method':<36}{'full grid':>10}{'both on':>9}{'near-default':>13}{'top10 moved (full / near)':>27}")
    print(f"  {'':<36}{'nDCG rng':>10}{'nDCG rng':>9}{'nDCG rng':>13}")
    for name, s in report["sensitivity"].items():
        print(f"  {name:<36}{s['ndcg_range']:>10.4f}{s['ndcg_range_both_heads_active']:>9.4f}{s['near_default_ndcg_range']:>13.4f}"
              f"{100 * s['top10_changed_vs_default_mean']:>16.0f}% /{100 * s['near_default_top10_changed']:>4.0f}%")
    print("  (near-default = weights in {0.4, 0.5, 0.6}; full grid = {0, .25, .5, .75, 1}^2)")
    print("\nTuned weights (dev corpus):")
    for name, w in report["tuned_weights_on_dev"].items():
        print(f"  {name:<36}{w}")
    print(f"\nHeld-out comparison ({report['heldout_queries']} queries on 2 unseen corpora; weights tuned on the dev corpus). "
          "Diff vs shipped RRF (equal weights) with 95% paired-bootstrap CI:")
    print(f"  {'method':<36}{'nDCG@10':>9}{'MRR@10':>8}{'R@10':>7}{'P@1':>7}   {'vs shipped RRF (nDCG)':<26}{'at default w':>13}")
    for name, r in report["heldout"].items():
        d, lo, hi = r["vs_rrf_tuned"]
        sig = "" if lo <= 0 <= hi else ("  +" if d > 0 else "  -")
        dflt = f"{r['default_weights_ndcg10']:.4f}" if "default_weights_ndcg10" in r else f"{r['ndcg10']:.4f}"
        print(f"  {name:<36}{r['ndcg10']:>9.4f}{r['mrr10']:>8.4f}{r['recall10']:>7.3f}{r['p@1']:>7.3f}   {d:+.4f} [{lo:+.4f},{hi:+.4f}]{sig:<3}{dflt:>14}")
    print("\nnDCG@10 by query type (held-out):")
    print(f"  {'method':<36}" + "".join(f"{t:>10}" for t in QUERY_TYPES))
    for name, r in report["heldout"].items():
        print(f"  {name:<36}" + "".join(f"{r['by_type_ndcg'][t]:>10.3f}" for t in QUERY_TYPES))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--source-limit", type=int, default=20, help="candidates per head (Hydra uses top_k * HYDRA_SOURCE_LIMIT_FACTOR)")
    ap.add_argument("--mix", default=None, help="lexical,semantic,balanced,decoy proportions, e.g. 0.6,0.1,0.15,0.15")
    ap.add_argument("--dense-quality", type=float, default=1.0, help="scales dense signal strength (0.6 = weaker embeddings)")
    ap.add_argument("--docs", type=int, default=None)
    ap.add_argument("--queries-per-type", type=int, default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    report = run(args)
    show(report)
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2, default=lambda o: float(o) if hasattr(o, "item") else str(o)))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
