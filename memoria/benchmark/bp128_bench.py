"""Repeatable BP128 benchmark: codec throughput, size, exactness and end-to-end retrieval.

    python -m benchmark.bp128_bench                      # codec + size + end-to-end, all available variants
    python -m benchmark.bp128_bench --quick              # small sizes, ~20 s
    python -m benchmark.bp128_bench --json out.json      # also write machine-readable results

Design rules (so numbers mean something):

* **Deterministic data.** Posting lists and queries come from a seeded generator; the seed and every
  size are recorded in the output.
* **One variant per fresh subprocess.** Each decoder variant runs with its own environment so no
  cached library, CPU-feature decision or warm state leaks between variants.
* **Exactness is checked, not assumed.** Every variant must decode to byte-identical postings
  (SHA-256 of the decoded arrays), and BP128 is lossless, so "reconstruction error" is exactly zero or
  the run fails.
* **Throughput is min-of-repeats over a time budget**, reported as postings (document, tf) pairs per
  second, with the timer resolution and repeat count recorded.
* **Nothing here is a Haswell claim** unless you ran it on a Haswell: the output records the CPU model
  and the instruction sets actually in use.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

#: decoder variants: name -> environment overrides applied to the worker subprocess
VARIANTS: Dict[str, Dict[str, str]] = {
    "python-reference": {"MEMORIA_BP128_NATIVE": "off"},
    # default build: portable width-specialised scalar kernels (what `native` means unless SIMD is requested)
    "native-auto": {"MEMORIA_BP128_NATIVE": "on", "MEMORIA_BP128_SIMD": "0"},
    # opt-in SIMD build: kernels chosen explicitly so each is measured on its own
    "native-avx2": {"MEMORIA_BP128_NATIVE": "on", "MEMORIA_BP128_SIMD": "1", "MEMORIA_BP128_KERNEL": "avx2"},
    "native-avx512": {"MEMORIA_BP128_NATIVE": "on", "MEMORIA_BP128_SIMD": "1", "MEMORIA_BP128_KERNEL": "avx512"},
}

SIZES_FULL = (1_000, 20_000, 200_000)       # postings per list
SIZES_QUICK = (1_000, 20_000)


# ----------------------------------------------------------------------------------------
# deterministic data
# ----------------------------------------------------------------------------------------

def make_postings(count: int, density: float, seed: int) -> List[Tuple[int, int]]:
    """Sorted ``(doc_id, tf)`` pairs. ``density`` is the mean doc-id gap (higher = sparser list)."""
    rng = random.Random(seed)
    postings, doc = [], 0
    p = 1.0 / max(density, 1.0)
    for _ in range(count):
        gap = 1 + int(math.log(1.0 - rng.random()) / math.log(1.0 - p)) if p < 1.0 else 1
        doc += gap
        tf = 1 + int(-math.log(1.0 - rng.random()) * 1.2)            # mostly 1-4, occasional large
        postings.append((doc, tf))
    return postings


def corpus(documents: int, vocabulary: int, terms_per_doc: int, seed: int):
    """Zipf-ish term frequencies -> rows for ``BP128Backend.build`` and a query list."""
    rng = random.Random(seed)
    words = [f"t{i}" for i in range(vocabulary)]
    weights = [1.0 / (i + 1) ** 1.05 for i in range(vocabulary)]
    rows = []
    for doc_id in range(1, documents + 1):
        length = max(3, int(rng.gauss(terms_per_doc, terms_per_doc / 4)))
        rows.append({"id": doc_id, "tokens": rng.choices(words, weights, k=length)})
    queries = []
    for _ in range(200):
        k = rng.choice((1, 2, 2, 3, 3, 4))
        queries.append(rng.choices(words[: max(20, vocabulary // 5)], weights[: max(20, vocabulary // 5)], k=k))
    return rows, queries


def digest(postings: Sequence[Tuple[int, int]]) -> str:
    h = hashlib.sha256()
    for doc, tf in postings:
        h.update(int(doc).to_bytes(8, "little"))
        h.update(int(tf).to_bytes(4, "little"))
    return h.hexdigest()


def varint_size(postings: Sequence[Tuple[int, int]]) -> int:
    total, prev = 0, 0
    for doc, tf in postings:
        for value in (doc - prev, tf):
            total += max(1, (value.bit_length() + 6) // 7)
        prev = doc
    return total


def timed(fn, budget: float, min_repeats: int = 3) -> Tuple[float, int]:
    """Best (minimum) wall time of ``fn`` over repeats that fill ``budget`` seconds."""
    best, repeats, spent = float("inf"), 0, 0.0
    while repeats < min_repeats or spent < budget:
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        best = min(best, dt)
        spent += dt
        repeats += 1
        if repeats >= 2000:
            break
    return best, repeats


# ----------------------------------------------------------------------------------------
# worker: measures ONE variant in this process
# ----------------------------------------------------------------------------------------

def worker(args) -> dict:
    from retrieval.backends import bp128 as B

    import numpy as np
    from retrieval.backends import native_codec as N

    out: dict = {"variant": args.variant, "codec": {}, "endtoend": {}}
    out["native_status"] = N.status()
    wants_native = args.variant != "python-reference"
    if wants_native and not N.available():                      # never time the Python fallback under a native name
        out["error"] = f"native codec unavailable for this variant: {N.status()['error']}"
        return out
    want_kernel = {"native-auto": "scalar", "native-avx2": "avx2", "native-avx512": "avx512"}.get(args.variant)
    if want_kernel and N.active_kernel() != want_kernel:
        out["error"] = f"kernel {want_kernel} not active (got {N.active_kernel()})"
        return out
    out["kernel"] = N.active_kernel() if wants_native else "python"

    sizes = () if args.skip_codec else (SIZES_QUICK if args.quick else SIZES_FULL)
    budget = 0.15 if args.quick else 0.6
    for count in sizes:
        for label, density in (("dense", 2.0), ("sparse", 200.0)):
            data = make_postings(count, density, args.seed + count)
            blob = B._encode_postings(data)
            df = len(data)
            mv = memoryview(blob)

            if wants_native:
                padded = blob + bytes(64)                               # a realistic file has bytes after the list

                def decode():
                    return B.decode_postings_arrays(padded, 0, len(blob), df)

                docs_a, tfs_a = decode()
                decoded = list(zip(docs_a.tolist(), tfs_a.tolist()))
            else:
                def decode():
                    return B._decode_postings(mv, 0, len(blob), df)

                decoded = decode()
            exact = decoded == data
            t_dec, reps = timed(decode, budget)
            entry = {
                "postings": df, "density": label, "exact": exact, "decoded_sha256": digest(decoded),
                "encoded_bytes": len(blob), "bytes_per_posting": len(blob) / df,
                "varint_bytes": varint_size(data), "raw_bytes": df * 12,
                "decode_postings_per_s": df / t_dec, "decode_repeats": reps,
            }
            if args.encode:
                if wants_native:
                    docs_in = np.array([d for d, _ in data], dtype=np.uint64)
                    tfs_in = np.array([t for _, t in data], dtype=np.uint32)
                    entry["encode_exact"] = N.encode_postings(docs_in, tfs_in)[0] == blob
                    t_enc, reps = timed(lambda: N.encode_postings(docs_in, tfs_in), budget / 2, min_repeats=2)
                else:
                    entry["encode_exact"] = True
                    t_enc, reps = timed(lambda: B._encode_postings(data), budget / 2, min_repeats=2)
                entry["encode_postings_per_s"] = df / t_enc
            out["codec"][f"{label}-{count}"] = entry

    if not args.no_endtoend:
        docs, vocab, tpd = (3000, 800, 12) if args.quick else (20000, 3000, 16)
        docs, vocab = args.docs or docs, args.vocab or vocab
        rows, queries = corpus(docs, vocab, tpd, args.seed)
        import shutil
        import tempfile
        tmp = Path(tempfile.mkdtemp(prefix="bp128bench-"))
        try:
            t0 = time.perf_counter()
            backend = B.BP128Backend.build(rows, tmp / "idx", inline_df=4)
            out["endtoend"]["build_seconds"] = time.perf_counter() - t0
            out["endtoend"]["documents"] = docs
            out["endtoend"]["max_df"] = max(int(e["df"]) for e in backend._lexicon.values())
            out["endtoend"]["index_bytes"] = sum(p.stat().st_size for p in (tmp / "idx").iterdir())

            def run_queries():
                return [backend.search(q, limit=10)[0] for q in queries]

            results = run_queries()
            out["endtoend"]["results_sha256"] = hashlib.sha256(json.dumps(results).encode()).hexdigest()
            lat = []
            for q in queries * (1 if args.quick else 3):
                t0 = time.perf_counter()
                backend.search(q, limit=10)
                lat.append(time.perf_counter() - t0)
            lat.sort()
            out["endtoend"].update(
                queries=len(lat), qps=len(lat) / sum(lat),
                p50_ms=1000 * lat[len(lat) // 2], p95_ms=1000 * lat[int(len(lat) * 0.95)],
            )
            backend.close()
            if args.fts5:
                out["endtoend"]["fts5"] = fts5_compare(rows, queries, tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return out


def fts5_compare(rows, queries, tmp: Path) -> dict:
    """Context only: SQLite FTS5 over the same tokens. Scores differ by design, so no overlap claim."""
    import sqlite3
    path = tmp / "fts.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE VIRTUAL TABLE t USING fts5(body, tokenize='unicode61')")
    conn.executemany("INSERT INTO t(rowid, body) VALUES (?, ?)", ((r["id"], " ".join(r["tokens"])) for r in rows))
    conn.commit()
    lat = []
    for q in queries:
        expr = " OR ".join(q)
        t0 = time.perf_counter()
        conn.execute("SELECT rowid FROM t WHERE t MATCH ? ORDER BY bm25(t) LIMIT 10", (expr,)).fetchall()
        lat.append(time.perf_counter() - t0)
    lat.sort()
    conn.close()
    return {"index_bytes": path.stat().st_size, "qps": len(lat) / sum(lat),
            "p50_ms": 1000 * lat[len(lat) // 2], "p95_ms": 1000 * lat[int(len(lat) * 0.95)]}


# ----------------------------------------------------------------------------------------
# orchestrator
# ----------------------------------------------------------------------------------------

def environment() -> dict:
    cpu, flags = "unknown", []
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8", errors="ignore"):
            if line.startswith("model name") and cpu == "unknown":
                cpu = line.split(":", 1)[1].strip()
            if line.startswith("flags") and not flags:
                have = set(line.split(":", 1)[1].split())
                flags = sorted(f for f in have if f in {"avx", "avx2", "bmi1", "bmi2", "avx512f", "avx512bw", "avx512vl", "avx512vbmi", "ssse3", "sse4_2"})
    except OSError:
        pass
    try:
        import numpy
        np_version = numpy.__version__
    except Exception:
        np_version = None
    return {"cpu": cpu, "isa": flags, "cores": os.cpu_count(), "python": platform.python_version(),
            "numpy": np_version, "platform": platform.platform(), "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def run_variant(name: str, extra: List[str]) -> dict:
    env = dict(os.environ)
    env.update(VARIANTS[name])
    env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run([sys.executable, "-m", "benchmark.bp128_bench", "--worker", "--variant", name, *extra],
                          capture_output=True, text=True, env=env, cwd=REPO)
    if proc.returncode != 0:
        return {"variant": name, "error": (proc.stderr or proc.stdout)[-800:]}
    return json.loads(proc.stdout.strip().splitlines()[-1])


def fmt(v: float) -> str:
    return f"{v / 1e6:8.2f}M" if v >= 1e6 else f"{v / 1e3:8.1f}k"


def report(results: List[dict]) -> bool:
    ok = True
    results = [r for r in results]
    ref = next((r for r in results if r["variant"] == "python-reference" and "codec" in r and not r.get("error")), None)
    if not any(r.get("codec") for r in results):
        keys = []
    else:
        keys = None
    if keys == []:
        return _report_endtoend_only(results)
    print("\nDecode throughput (postings/s; higher is better)")
    keys = sorted(next(r for r in results if "codec" in r and not r.get("error"))["codec"], key=lambda k: (k.split("-")[0], int(k.split("-")[1])))
    print(f"{'variant':<18}" + "".join(f"{k:>16}" for k in keys) + "   exact")
    for r in results:
        if "codec" not in r or r.get("error"):
            print(f"{r['variant']:<18}  UNAVAILABLE: {r.get('error', '')[:90]}")
            continue
        cells, exact = [], True
        for k in keys:
            e = r["codec"][k]
            exact &= bool(e["exact"]) and e.get("encode_exact", True) and (ref is None or e["decoded_sha256"] == ref["codec"][k]["decoded_sha256"])
            cells.append(fmt(e["decode_postings_per_s"]))
        ok &= exact
        speed = ""
        if ref and r is not ref:
            ratios = [r["codec"][k]["decode_postings_per_s"] / ref["codec"][k]["decode_postings_per_s"] for k in keys]
            speed = f"   x{min(ratios):.1f}-{max(ratios):.1f} vs python"
        print(f"{r['variant']:<18}" + "".join(f"{c:>16}" for c in cells) + f"   {'OK' if exact else 'MISMATCH'}{speed}")
    base = next(r for r in results if "codec" in r and not r.get("error"))
    print("\nSize (bytes per posting)")
    for k in keys:
        e = base["codec"][k]
        print(f"  {k:<14} bp128 {e['bytes_per_posting']:5.2f} | varint {e['varint_bytes'] / e['postings']:5.2f} | raw 12.00")
    if any("encode_postings_per_s" in r.get("codec", {}).get(keys[0], {}) for r in results):
        print("\nEncode throughput (postings/s; output byte-identical to the reference)")
        print(f"{'variant':<18}" + "".join(f"{k:>16}" for k in keys))
        for r in results:
            if "codec" in r and not r.get("error"):
                print(f"{r['variant']:<18}" + "".join(f"{fmt(r['codec'][k]['encode_postings_per_s']):>16}" for k in keys))
    first = next((r["endtoend"] for r in results if r.get("endtoend", {}).get("qps")), {})
    print(f"\nEnd to end (BM25 top-10; {first.get('documents', '?')} docs, longest posting list {first.get('max_df', '?')}; scoring path of this variant)")
    hashes = set()
    for r in results:
        if "endtoend" in r and r["endtoend"].get("qps") and not r.get("error"):
            e = r["endtoend"]
            hashes.add(e["results_sha256"])
            extra = ""
            if "fts5" in e:
                f = e["fts5"]
                extra = f" | FTS5 {f['qps']:.0f} q/s p50 {f['p50_ms']:.2f} ms, index {f['index_bytes'] / 1e6:.2f} MB (context; scores differ)"
            print(f"  {r['variant']:<18} build {e['build_seconds']:.1f}s | {e['qps']:8.1f} q/s | p50 {e['p50_ms']:.2f} ms p95 {e['p95_ms']:.2f} ms"
                  f" | index {e['index_bytes'] / 1e6:.2f} MB{extra}")
    if len(hashes) > 1:
        ok = False
        print("  !! query results differ between variants")
    elif hashes:
        print("  query results identical across variants")
    return ok


def _report_endtoend_only(results) -> bool:
    hashes = set()
    first = next((r["endtoend"] for r in results if r.get("endtoend", {}).get("qps")), {})
    print(f"\nEnd to end (BM25 top-10; {first.get('documents', '?')} docs, longest posting list {first.get('max_df', '?')})")
    for r in results:
        e = r.get("endtoend", {})
        if r.get("error") or not e.get("qps"):
            print(f"  {r['variant']:<18} UNAVAILABLE: {r.get('error', '')[:90]}")
            continue
        hashes.add(e["results_sha256"])
        print(f"  {r['variant']:<18} build {e['build_seconds']:.1f}s | {e['qps']:8.1f} q/s | p50 {e['p50_ms']:.2f} ms p95 {e['p95_ms']:.2f} ms | index {e['index_bytes'] / 1e6:.2f} MB")
    print("  query results identical across variants" if len(hashes) == 1 else "  !! query results differ between variants")
    return len(hashes) <= 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--variants", default=None, help="comma list (default: all)")
    ap.add_argument("--json", default=None, help="write full results here")
    ap.add_argument("--encode", action="store_true", help="also time the encoder")
    ap.add_argument("--no-endtoend", action="store_true")
    ap.add_argument("--skip-codec", action="store_true", help="skip the codec micro-benchmarks")
    ap.add_argument("--docs", type=int, default=None, help="end-to-end corpus size (default 20000; use 200000 for long posting lists)")
    ap.add_argument("--vocab", type=int, default=None)
    ap.add_argument("--fts5", action="store_true", help="include an SQLite FTS5 context row")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--variant", default="native-auto", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.worker:
        print(json.dumps(worker(args)))
        return 0
    names = args.variants.split(",") if args.variants else list(VARIANTS)
    extra = ["--seed", str(args.seed)] + (["--quick"] if args.quick else []) + (["--skip-codec"] if args.skip_codec else []) \
        + (["--docs", str(args.docs)] if args.docs else []) + (["--vocab", str(args.vocab)] if args.vocab else []) + (["--encode"] if args.encode else []) \
        + (["--no-endtoend"] if args.no_endtoend else []) + (["--fts5"] if args.fts5 else [])
    env = environment()
    print(f"CPU: {env['cpu']}  ISA: {' '.join(env['isa'])}  cores={env['cores']}  python={env['python']} numpy={env['numpy']}")
    print(f"seed={args.seed} quick={args.quick}  (min-of-repeats timing; each variant in a fresh process)")
    results = []
    for name in names:
        results.append(run_variant(name, extra))
    ok = report([r for r in results])
    if args.json:
        Path(args.json).write_text(json.dumps({"environment": env, "seed": args.seed, "quick": args.quick, "results": results}, indent=2))
        print(f"\nwrote {args.json}")
    print("\nRESULT:", "all variants exact" if ok else "MISMATCH DETECTED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
