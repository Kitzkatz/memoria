"""Small reproducible benchmark for the experimental BP128 reference backend."""
from __future__ import annotations

import argparse
import random
import tempfile
import time
from pathlib import Path

from retrieval.backends.bp128 import BP128Backend


def make_rows(documents: int, vocabulary: int, terms_per_doc: int, seed: int):
    rng = random.Random(seed)
    for doc_id in range(1, documents + 1):
        tokens = [f"t{rng.randrange(vocabulary)}" for _ in range(terms_per_doc)]
        # Add a repeatable common term so query execution has a nontrivial list.
        if doc_id % 3 == 0:
            tokens.extend(("common", "common"))
        yield {"id": doc_id, "tokens": tokens}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--documents", type=int, default=20_000)
    parser.add_argument("--vocabulary", type=int, default=10_000)
    parser.add_argument("--terms-per-doc", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="memoria-bp128-bench-") as temp:
        target = Path(temp) / "index"
        started = time.perf_counter()
        backend = BP128Backend.build(
            make_rows(args.documents, args.vocabulary, args.terms_per_doc, args.seed),
            target,
        )
        build_seconds = time.perf_counter() - started

        query_tokens = ["common", "t1", "t7", "t19"]
        query_started = time.perf_counter()
        ranked, diagnostics = backend.search(query_tokens, limit=100)
        query_ms = (time.perf_counter() - query_started) * 1000.0

        artifact_bytes = sum(p.stat().st_size for p in target.iterdir() if p.is_file())
        print(f"documents={args.documents}")
        print(f"vocabulary_parameter={args.vocabulary}")
        print(f"terms_per_document={args.terms_per_doc}")
        print(f"build_seconds={build_seconds:.3f}")
        print(f"build_documents_per_second={args.documents / build_seconds:.1f}")
        print(f"artifact_bytes={artifact_bytes}")
        print(f"query_ms={query_ms:.3f}")
        print(f"query_hits={len(ranked)}")
        print(f"query_diagnostics={diagnostics}")
        print("implementation=scalar-reference (not SIMD)")
        backend.close()


if __name__ == "__main__":
    main()
