"""``python -m perf``: estimate, probe and explain compute costs."""
from __future__ import annotations

import argparse
import json
import sys

from .meter import unit_for_backend
from .model import MINILM_L6, load_spec
from .probe import probe_gflops
from .report import estimate_run
from .retrieval import query_cost


def _spec(args):
    return load_spec(args.model) if args.model else MINILM_L6


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="perf", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("estimate", help="project FLOPs / time for a corpus")
    e.add_argument("--docs", type=int, required=True)
    e.add_argument("--avg-words", type=float, default=55.0)
    e.add_argument("--model", default=None, help="model dir or config.json (default: all-MiniLM-L6-v2)")
    e.add_argument("--max-seq", type=int, default=256)
    e.add_argument("--tokens-per-word", type=float, default=1.3)
    e.add_argument("--padding-efficiency", type=float, default=1.0)
    e.add_argument("--measured-docs-per-s", type=float, default=None)
    e.add_argument("--peak-gflops", type=float, default=None)
    e.add_argument("--json", action="store_true")
    q = sub.add_parser("query", help="arithmetic of one query (encode + FAISS search)")
    q.add_argument("--model", default=None)
    q.add_argument("--tokens", type=int, default=12)
    q.add_argument("--index", choices=("flat", "ivfpq"), default="ivfpq")
    q.add_argument("--ntotal", type=int, required=True)
    q.add_argument("--json", action="store_true")
    pr = sub.add_parser("probe", help="numpy float32 GEMM GFLOP/s on this machine")
    pr.add_argument("--seconds", type=float, default=1.0)
    args = p.parse_args(argv)

    if args.cmd == "probe":
        print(json.dumps(probe_gflops(args.seconds), indent=2))
        return 0
    spec = _spec(args)
    if args.cmd == "estimate":
        r = estimate_run(spec, docs=args.docs, avg_words=args.avg_words, tokens_per_word=args.tokens_per_word,
                         max_seq=args.max_seq, padding_efficiency=args.padding_efficiency,
                         peak_gflops=args.peak_gflops, measured_docs_per_s=args.measured_docs_per_s)
        if args.json:
            print(json.dumps(r, indent=2))
        else:
            print(f"{r['model']}: {r['params_millions']:.1f}M params, ~{r['tokens_per_doc']} tokens/doc")
            print(f"  {r['gflop_per_doc']:.3f} GFLOP/doc useful ({r['gflop_per_doc_executed']:.3f} executed)")
            print(f"  {r['docs']:,} docs -> {r['total_pflop']:.2f} PFLOP useful, {r['total_pflop_executed']:.2f} PFLOP executed")
            if "implied_gflops" in r:
                print(f"  at {args.measured_docs_per_s} docs/s the machine sustains {r['implied_gflops']:.1f} GFLOP/s "
                      f"(ETA {r['eta_seconds_at_measured'] / 86400:.1f} days)")
        return 0
    r = query_cost(spec, query_tokens=args.tokens, index_kind=args.index, ntotal=args.ntotal)
    print(json.dumps(r, indent=2) if args.json else
          f"encode {r['encode_flops'] / 1e6:.1f} MFLOP + search {r['search_ops'] / 1e6:.1f} Mops "
          f"({r['search_share'] * 100:.1f}% search)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
