"""``python -m distributed``: run a worker on this computer, inspect a coordinator, self-test.

    python -m distributed worker --coordinator http://10.0.0.5:5200 --token SECRET
    python -m distributed status --url http://10.0.0.5:5200 --token SECRET
    python -m distributed selftest
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
import urllib.request
from typing import Optional, Sequence


def _build_embedder(kind: str):
    if kind == "hash":
        from .testing import HashEmbedder
        return HashEmbedder()
    from ingestion.embedding_worker import Embedder          # the real embedder, per this machine's settings/profile
    return Embedder()


def _token(args):
    return args.token or os.environ.get("MEMORY_DIST_TOKEN") or None


def cmd_worker(args) -> int:
    from .worker import RemoteWorker, WorkerRejected

    embedder = _build_embedder(args.embedder)
    worker = RemoteWorker(args.coordinator, embedder, token=_token(args), name=args.name,
                          default_batch_size=args.batch_size, poll_wait=args.poll_wait, log=lambda m: print(m, flush=True))
    signal.signal(signal.SIGINT, lambda *_: worker.stop())
    signal.signal(signal.SIGTERM, lambda *_: worker.stop())
    try:
        stats = worker.run(max_idle=args.max_idle)
    except WorkerRejected as exc:
        print(f"[worker] rejected: {exc}", file=sys.stderr)
        return 3
    print(f"[worker] done: {stats['chunks']} chunks, {stats['docs']} docs in {stats['seconds']:.1f}s, {stats['errors']} errors")
    return 0


def cmd_status(args) -> int:
    req = urllib.request.Request(args.url.rstrip("/") + "/v1/status")
    if _token(args):
        req.add_header("Authorization", f"Bearer {_token(args)}")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
    except Exception as exc:
        print(f"[status] cannot reach {args.url}: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    print(f"queued={data['queued']} tasks={data['tasks']} counters={data['counters']}")
    for w in data["workers"]:
        state = "ready" if w["ready"] else f"REJECTED: {w['rejected']}" if w["rejected"] else "not ready"
        print(f"  {w['name']:<28} {state:<10} {w['docs']:>9,} docs  {w['docs_per_s']:>7.1f} docs/s  {w['failures']} failures")
    return 0


def cmd_selftest(args) -> int:
    import numpy as np

    from .coordinator import Coordinator, CoordinatorServer
    from .embedder import DistributedEmbedder
    from .protocol import PROBE_TEXTS
    from .testing import HashEmbedder
    from .worker import RemoteWorker

    local = HashEmbedder()
    coord = Coordinator(dim=local.dim, probe_vectors=local.embed_many_array(list(PROBE_TEXTS)), lease_seconds=30)
    server = CoordinatorServer(coord, port=0).start()
    workers = [RemoteWorker(server.url, HashEmbedder(), name=f"selftest-{i}", poll_wait=0.5) for i in range(args.workers)]
    threads = [threading.Thread(target=w.run, daemon=True) for w in workers]
    [t.start() for t in threads]
    emb = DistributedEmbedder(local, coord, chunk_size=16, use_local=False, stall_timeout=30)
    deadline = time.time() + 20
    while coord.ready_workers(include_local=False) < args.workers and time.time() < deadline:
        time.sleep(0.05)
    texts = [f"selftest passage number {i}" for i in range(400)]
    got = emb.embed_many_array(texts)
    same = bool(np.allclose(got, HashEmbedder().embed_many_array(texts)))
    st = coord.status()
    [w.stop() for w in workers]
    server.stop()
    print(f"selftest: {'OK' if same else 'FAILED'} — {len(texts)} texts over {args.workers} workers: "
          + ", ".join(f"{w['name']}={w['chunks']} chunks" for w in st["workers"]))
    return 0 if same else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="distributed", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker", help="embed chunks for a coordinator")
    w.add_argument("--coordinator", required=True, help="e.g. http://10.0.0.5:5200")
    w.add_argument("--token", default=None, help="default: the MEMORY_DIST_TOKEN environment variable")
    w.add_argument("--name", default=None)
    w.add_argument("--embedder", choices=("settings", "hash"), default="settings",
                   help="settings = this machine's real embedder; hash = deterministic test embedder")
    w.add_argument("--batch-size", type=int, default=None, help="encoder mini-batch size (default: the coordinator's)")
    w.add_argument("--poll-wait", type=float, default=10.0)
    w.add_argument("--max-idle", type=float, default=None, help="exit after this many idle seconds")
    s = sub.add_parser("status", help="show a coordinator's workers and queue")
    s.add_argument("--url", required=True)
    s.add_argument("--token", default=None)
    s.add_argument("--json", action="store_true")
    t = sub.add_parser("selftest", help="run a coordinator + workers on this machine and verify the result")
    t.add_argument("--workers", type=int, default=3)
    args = p.parse_args(argv)
    return {"worker": cmd_worker, "status": cmd_status, "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
