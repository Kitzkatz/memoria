"""Child process for the kill-and-resume test: a real ingestion (SQLite + FAISS + journal) with a fake embedder.

usage: python _ingest_worker.py WORKDIR SOURCE N_DELAY_MS [on_duplicate]
"""
import hashlib
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

DIM = 8


class HashEmbedder:
    """Deterministic embedder; the delay gives the parent a window to kill the process mid-run."""

    def __init__(self, delay):
        self.delay = delay

    def embed_many_array(self, texts, batch_size=None):
        time.sleep(self.delay)
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, text in enumerate(texts):
            digest = hashlib.sha256(text.encode()).digest()
            out[i] = np.frombuffer(digest[:DIM], dtype=np.uint8).astype(np.float32) / 255.0
        return out

    embed_many = embed_many_array


def main():
    workdir, source, delay_ms = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    policy = sys.argv[4] if len(sys.argv) > 4 else "error"
    from cache.config import settings
    settings.DB_PATH = str(workdir / "store" / "memory.db")
    (workdir / "store").mkdir(parents=True, exist_ok=True)
    # Pinned: 8-dimension test vectors cannot use whatever index profile the caller happens to run.
    settings.FAISS_INDEX_TYPE = os.environ.get("KILL_INDEX_TYPE", "flat")
    settings.FAISS_NLIST, settings.FAISS_M, settings.FAISS_NBITS, settings.FAISS_TRAIN_SAMPLE_SIZE = 1, 4, 2, 39
    from db.facade import MemoryDB
    from massingest import backends, fingerprint, session
    from massingest.pipeline import IngestConfig
    from massingest.sources import SourceSpec
    from retrieval.dataset_shards.backend import DatasetShardBackend, shard_root

    db = MemoryDB()
    spec = SourceSpec(str(source))
    fp = fingerprint.source_fingerprint(source)
    root = shard_root(workdir / "store")
    backend = DatasetShardBackend(root, "kill_ds", int(os.environ.get("KILL_SHARD_SIZE", "10")), DIM, fp)
    layout = session.resolve_layout("killtest", str(source), mode="main", settings_db_path=settings.DB_PATH)
    entry = session.registry_entry(layout, backend, fingerprint=fp, source_path=str(source), status="partial")
    from retrieval.dataset_shards import attach
    if attach.load_registry(root)["datasets"].get(layout.ledger_id) is None:
        attach.register_dataset(root, entry)
    report = backends.run_ingest(
        spec=spec, config=IngestConfig(dataset="killtest", batch_size=4, embed_batch_size=None, progress_every=1),
        db=db, embedder=HashEmbedder(delay_ms / 1000.0), shard_backend=backend, on_duplicate=policy)
    status = session.finish(db, backend, entry, report, root)
    print(f"DONE status={status} committed={report.committed_total}", flush=True)


if __name__ == "__main__":
    main()
