"""Profile the real ingestion pipeline, reporting three DIFFERENT throughputs and never conflating them.

    python -m benchmark.ingest_profile                         # 20k records, instant embedder (isolates everything else)
    python -m benchmark.ingest_profile --embed-docs-per-s 150  # emulate a real model's speed (sleeps like ONNX does)
    python -m benchmark.ingest_profile --sweep-batch 64,256,512,1024
    python -m benchmark.ingest_profile --cprofile              # where the main thread's Python time goes

What runs is the production path: real SQLite transactions (memories + source ledger + checkpoint in one commit),
real fsync'd shard journals, real FAISS shard indexes, real checkpoints. Only the *embedding model* is replaced by a
deterministic hash embedder of the configured dimension, because a model is not installable everywhere; its speed is
either instant or emulated with ``--embed-docs-per-s``. Embedding rate is therefore a parameter here, not a result:
**measure your real model rate on your machine** (the ``embed`` row of a real ``memory ingest`` report).

Three throughputs, from separate stage totals:

* **embedding**   records / seconds spent inside the embedder (main thread)
* **vector insertion**  records / (FAISS add + shard persistence/commit) -- the vector side only, SQLite excluded
* **committed**   records durably committed (SQLite + journal + shard) / wall clock -- what a user actually gets

plus the SQLite writer thread's own rate and the journal (fsync) cost, which overlap with embedding by design.
"""
from __future__ import annotations

import argparse
import cProfile
import hashlib
import json
import os
import platform
import pstats
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def make_corpus(path: Path, records: int, seed: int, words: int = 40) -> int:
    """Deterministic JSONL: Zipf-ish vocabulary, lengths ~ N(words, words/3)."""
    rng = random.Random(seed)
    vocab = [f"term{i}" for i in range(5000)]
    weights = [1.0 / (i + 1) ** 1.05 for i in range(5000)]
    size = 0
    with open(path, "w", encoding="utf-8") as handle:
        for i in range(records):
            n = max(3, int(rng.gauss(words, words / 3)))
            line = json.dumps({"id": f"rec{i:09d}", "text": " ".join(rng.choices(vocab, weights, k=n))}) + "\n"
            handle.write(line)
            size += len(line)
    return size


class HashEmbedder:
    """Deterministic ``dimension``-d embedder; ``docs_per_s`` > 0 emulates a model's speed by sleeping (GIL released)."""

    def __init__(self, dimension: int, docs_per_s: float = 0.0):
        self.dimension, self.rate = dimension, docs_per_s

    def embed_many_array(self, texts, batch_size=None):
        import numpy as np
        if self.rate > 0:
            time.sleep(len(texts) / self.rate)
        out = np.empty((len(texts), self.dimension), dtype=np.float32)
        for i, text in enumerate(texts):
            seed = int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little")
            out[i] = np.random.default_rng(seed).standard_normal(self.dimension, dtype=np.float32)
        return out

    embed_many = embed_many_array


def worker(args) -> dict:
    from cache.config import settings
    work = Path(tempfile.mkdtemp(prefix="ingestprof-"))
    try:
        settings.DB_PATH = str(work / "memory.db")
        if args.dimension:
            settings.VECTOR_DIM = args.dimension
        corpus = work / "corpus.jsonl"
        make_corpus(corpus, args.records, args.seed)
        from db.facade import MemoryDB
        from massingest import backends, fingerprint
        from massingest.pipeline import IngestConfig
        from massingest.sources import SourceSpec
        from retrieval.dataset_shards.backend import DatasetShardBackend, shard_root

        db = MemoryDB()
        spec = SourceSpec(str(corpus))
        backend = DatasetShardBackend(shard_root(work), "prof", args.shard_size, int(settings.VECTOR_DIM),
                                      fingerprint.source_fingerprint(corpus))
        fts5 = None
        if args.fts5:
            from retrieval.fts5_index import ensure_fts5
            ensure_fts5(db.conn, db.lock, backfill=False)
        config = IngestConfig(dataset="prof", batch_size=args.batch_size, embed_batch_size=args.embed_batch_size,
                              progress_every=10 ** 9)
        embedder = HashEmbedder(int(settings.VECTOR_DIM), args.embed_docs_per_s)
        profiler = cProfile.Profile() if args.cprofile else None
        t0 = time.perf_counter()
        if profiler:
            profiler.enable()
        report = backends.run_ingest(spec=spec, config=config, db=db, embedder=embedder, shard_backend=backend,
                                     fts5=bool(args.fts5))
        if profiler:
            profiler.disable()
        wall = time.perf_counter() - t0
        sec = report.seconds
        n = report.stored
        embed_s, db_s = sec.get("embed", 0.0), sec.get("db", 0.0)
        insert_s = sec.get("faiss_store", 0.0) + sec.get("shard_commit", 0.0)
        out = {
            "records": n, "wall_s": wall, "batch_size": args.batch_size, "dimension": int(settings.VECTOR_DIM),
            "shard_size": args.shard_size, "embed_docs_per_s_param": args.embed_docs_per_s, "fts5": bool(args.fts5),
            "throughput": {
                "embedding_docs_per_s": n / embed_s if embed_s else None,
                "vector_insertion_docs_per_s": n / insert_s if insert_s else None,
                "sqlite_commit_docs_per_s": n / db_s if db_s else None,
                "committed_docs_per_s": n / wall,
            },
            "seconds": {k: round(v, 4) for k, v in sec.items() if v},
            "critical_path": report.critical_path,
            "batches": report.batches,
            "db_bytes": os.path.getsize(settings.DB_PATH),
            "shard_bytes": sum(p.stat().st_size for p in shard_root(work).rglob("*") if p.is_file()),
            "natural_eof": report.natural_eof,
        }
        if profiler:
            import io
            buf = io.StringIO()
            pstats.Stats(profiler, stream=buf).sort_stats("tottime").print_stats(14)
            out["cprofile"] = buf.getvalue()
        return out
    finally:
        shutil.rmtree(work, ignore_errors=True)


def environment() -> dict:
    cpu = "unknown"
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8", errors="ignore"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"cpu": cpu, "cores": os.cpu_count(), "python": platform.python_version(), "platform": platform.platform(),
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def run_child(args, **over) -> dict:
    cmd = [sys.executable, "-m", "benchmark.ingest_profile", "--worker",
           "--records", str(over.get("records", args.records)), "--seed", str(args.seed),
           "--batch-size", str(over.get("batch_size", args.batch_size)), "--shard-size", str(args.shard_size),
           "--embed-docs-per-s", str(over.get("embed_docs_per_s", args.embed_docs_per_s))]
    if args.dimension:
        cmd += ["--dimension", str(args.dimension)]
    if args.embed_batch_size:
        cmd += ["--embed-batch-size", str(args.embed_batch_size)]
    if over.get("fts5", args.fts5):
        cmd.append("--fts5")
    if over.get("cprofile", args.cprofile):
        cmd.append("--cprofile")
    env = dict(os.environ, PYTHONPATH=str(REPO))
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=REPO)
    if proc.returncode != 0:
        raise SystemExit(f"worker failed:\n{(proc.stderr or proc.stdout)[-1500:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def fmt(v) -> str:
    return "      n/a" if v is None else f"{v:9,.0f}"


def show(result: dict, label: str = "") -> None:
    t, s = result["throughput"], result["seconds"]
    wall = result["wall_s"]
    print(f"\n{label}records={result['records']:,} batch={result['batch_size']} dim={result['dimension']} "
          f"shard={result['shard_size']:,} embedder={'instant' if not result['embed_docs_per_s_param'] else str(result['embed_docs_per_s_param']) + ' docs/s (emulated)'}"
          f"{' fts5' if result['fts5'] else ''}  wall={wall:.2f}s")
    print(f"  embedding throughput        {fmt(t['embedding_docs_per_s'])} docs/s   (time inside the embedder)")
    print(f"  vector insertion throughput {fmt(t['vector_insertion_docs_per_s'])} docs/s   (FAISS add + shard persist/commit only)")
    print(f"  SQLite commit throughput    {fmt(t['sqlite_commit_docs_per_s'])} docs/s   (writer thread; overlaps embedding)")
    print(f"  COMMITTED throughput        {fmt(t['committed_docs_per_s'])} docs/s   (end to end, durable)")
    main = ("source", "prepare", "journal_lookup", "embed_sort", "embed", "journal_write", "db_wait", "faiss_store",
            "shard_commit", "fts5", "catalog", "finalize")
    parts = [(k, s[k]) for k in main if k in s]
    accounted = sum(v for _, v in parts)
    print("  main-thread time by stage:  " + "  ".join(f"{k} {100 * v / wall:4.1f}%" for k, v in parts if v / wall >= 0.005)
          + f"  (unaccounted {100 * max(0.0, wall - accounted) / wall:.1f}%)")
    print(f"  writer thread (db) busy {100 * s.get('db', 0) / wall:.0f}% of wall; main thread waited on it {100 * s.get('db_wait', 0) / wall:.1f}%")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--embed-batch-size", type=int, default=None)
    ap.add_argument("--shard-size", type=int, default=500_000)
    ap.add_argument("--dimension", type=int, default=None, help="vector dimension (default: settings.VECTOR_DIM = 384)")
    ap.add_argument("--embed-docs-per-s", type=float, default=0.0, help="emulate an embedding model of this speed (0 = instant)")
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--fts5", action="store_true", help="keep the FTS5 lexical index current while ingesting")
    ap.add_argument("--cprofile", action="store_true")
    ap.add_argument("--sweep-batch", default=None, help="comma list of batch sizes to compare")
    ap.add_argument("--json", default=None)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.worker:
        print(json.dumps(worker(args)))
        return 0
    env = environment()
    print(f"CPU: {env['cpu']} cores={env['cores']} python={env['python']}  seed={args.seed}")
    results = []
    if args.sweep_batch:
        for b in [int(x) for x in args.sweep_batch.split(",")]:
            results.append(run_child(args, batch_size=b, cprofile=False))
            show(results[-1], f"[batch {b}] ")
    else:
        results.append(run_child(args))
        show(results[0])
        if args.cprofile:
            print("\nmain-thread cProfile (top by own time):\n" + results[0]["cprofile"])
    if args.json:
        Path(args.json).write_text(json.dumps({"environment": env, "results": results}, indent=2))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
