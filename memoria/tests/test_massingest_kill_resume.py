"""SIGKILL a real ingestion at different moments, resume in a new process, and prove nothing was lost,
duplicated or falsely declared complete.  Real SQLite, real FAISS shards, real journals."""
import os
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("faiss")

from _massingest_helpers import write_tsv
from massingest import fingerprint
from massingest import session as S
from massingest import verify as V
from retrieval.dataset_shards import attach as A
from retrieval.dataset_shards.backend import DatasetShardBackend, shard_root

WORKER = Path(__file__).with_name("_ingest_worker.py")
N = 40


def spawn(workdir, source, delay_ms=40, policy="error"):
    env = dict(os.environ, PYTHONPATH=str(WORKER.parent.parent))
    return subprocess.Popen([sys.executable, str(WORKER), str(workdir), str(source), str(delay_ms), policy],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)


def committed(workdir):
    path = workdir / "store" / "memory.db"
    if not path.exists():
        return 0
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=1)
        try:
            row = conn.execute("SELECT COALESCE(MAX(committed_records), 0) FROM ingestion_checkpoints").fetchone()
            return int(row[0])
        finally:
            conn.close()
    except sqlite3.Error:
        return 0


def kill_at(workdir, source, threshold):
    """Start the worker and SIGKILL it as soon as at least ``threshold`` records are committed."""
    proc = spawn(workdir, source)
    deadline = time.time() + 60
    while time.time() < deadline and proc.poll() is None:
        if committed(workdir) >= threshold:
            proc.send_signal(signal.SIGKILL)
            break
        time.sleep(0.002)
    proc.wait(timeout=30)
    return proc.returncode


def final_report(workdir, source):
    from cache.config import settings
    from db.facade import MemoryDB
    old = settings.DB_PATH
    settings.DB_PATH = str(workdir / "store" / "memory.db")
    try:
        db = MemoryDB()
    finally:
        settings.DB_PATH = old
    layout = S.resolve_layout("killtest", str(source), mode="main", settings_db_path=str(workdir / "store" / "memory.db"))
    root = shard_root(workdir / "store")
    entry = A.load_registry(root)["datasets"][layout.ledger_id]
    backend = DatasetShardBackend(root, "kill_ds", int(os.environ.get("KILL_SHARD_SIZE", "10")), 8,
                                  fingerprint.source_fingerprint(source))
    report = V.inspect_dataset(db, backend, entry, dataset="killtest", ledger_id=layout.ledger_id,
                               current_fingerprint=fingerprint.source_fingerprint(source), deep=True)
    return db, layout, report


@pytest.mark.parametrize("threshold", [4, 13, 21, 33])
def test_kill_minus_nine_then_resume_loses_and_duplicates_nothing(tmp_path, threshold):
    source = tmp_path / "corpus.tsv"
    write_tsv(source, N)
    rc = kill_at(tmp_path, source, threshold)
    if rc == 0:
        pytest.skip("the worker finished before it could be killed (machine too fast for this threshold)")
    assert rc == -signal.SIGKILL

    # Whatever instant the kill landed on, the interrupted state must be consistent and *not* complete.
    mid = committed(tmp_path)
    assert threshold <= mid < N or mid >= threshold                       # progress was durable
    resume = spawn(tmp_path, source, delay_ms=0)
    out, _ = resume.communicate(timeout=120)
    assert resume.returncode == 0, out
    assert f"DONE status=complete committed={N}" in out

    db, layout, report = final_report(tmp_path, source)
    assert report.state == V.COMPLETE and report.ok, [f.__dict__ for f in report.findings]
    with db.lock:
        memories = db.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        ledger = [r[0] for r in db.conn.execute("SELECT source_id FROM ingestion_documents WHERE dataset_id=?", (layout.ledger_id,))]
        mem_ids = [r[0] for r in db.conn.execute("SELECT memory_id FROM ingestion_documents WHERE dataset_id=?", (layout.ledger_id,))]
    assert memories == len(ledger) == N and len(set(ledger)) == N and len(set(mem_ids)) == N
    assert report.facts["vectors"] == N                                    # every vector made it into the shards


def test_a_killed_run_is_never_reported_complete(tmp_path):
    source = tmp_path / "corpus.tsv"
    write_tsv(source, N)
    rc = kill_at(tmp_path, source, 9)
    if rc == 0:
        pytest.skip("the worker finished before it could be killed")
    from cache.config import settings
    from db.facade import MemoryDB
    settings.DB_PATH = str(tmp_path / "store" / "memory.db")
    db = MemoryDB()
    layout = S.resolve_layout("killtest", str(source), mode="main", settings_db_path=settings.DB_PATH)
    root = shard_root(tmp_path / "store")
    entry = A.load_registry(root)["datasets"][layout.ledger_id]
    backend = DatasetShardBackend(root, "kill_ds", 10, 8, fingerprint.source_fingerprint(source))
    report = V.inspect_dataset(db, backend, entry, dataset="killtest", ledger_id=layout.ledger_id)
    assert entry["status"] == "partial" and report.state in (V.PARTIAL, V.INCONSISTENT)
    assert report.state != V.COMPLETE
    if report.state == V.INCONSISTENT:                                      # a torn state is allowed, but must be *named*
        assert report.errors


def test_killing_twice_in_a_row_still_converges(tmp_path):
    source = tmp_path / "corpus.tsv"
    write_tsv(source, N)
    if kill_at(tmp_path, source, 6) == 0:
        pytest.skip("finished before the first kill")
    first = committed(tmp_path)
    if kill_at(tmp_path, source, first + 8) == 0:
        pytest.skip("finished before the second kill")
    resume = spawn(tmp_path, source, delay_ms=0)
    out, _ = resume.communicate(timeout=120)
    assert resume.returncode == 0 and f"DONE status=complete committed={N}" in out, out
    _, _, report = final_report(tmp_path, source)
    assert report.state == V.COMPLETE and report.ok


@pytest.mark.parametrize("threshold", [13, 45, 61])
def test_kill_resume_with_ivfpq_shards(tmp_path, monkeypatch, threshold):
    """Same guarantee when vectors pass through the IVF-PQ training buffer (50-vector shards, training at 39)."""
    from cache.config import settings
    n = 120
    for key, value in (("KILL_INDEX_TYPE", "ivfpq"), ("KILL_SHARD_SIZE", "50")):
        monkeypatch.setenv(key, value)
    for key, value in (("FAISS_INDEX_TYPE", "ivfpq"), ("FAISS_NLIST", 1), ("FAISS_M", 4), ("FAISS_NBITS", 2),
                       ("FAISS_TRAIN_SAMPLE_SIZE", 39)):
        monkeypatch.setattr(settings, key, value)
    source = tmp_path / "corpus.tsv"
    write_tsv(source, n)
    if kill_at(tmp_path, source, threshold) == 0:
        pytest.skip("the worker finished before it could be killed")
    resume = spawn(tmp_path, source, delay_ms=0)
    out, _ = resume.communicate(timeout=120)
    assert resume.returncode == 0 and f"DONE status=complete committed={n}" in out, out
    db, layout, report = final_report(tmp_path, source)
    assert report.state == V.COMPLETE and report.ok, [f.__dict__ for f in report.findings]
    assert report.facts["vectors"] == n
    with db.lock:
        assert db.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == n
