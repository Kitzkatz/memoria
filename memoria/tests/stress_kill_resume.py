"""Randomized kill -9 / resume stress campaign (not part of the normal test run; it is slow).

    python tests/stress_kill_resume.py --seconds 300 --seed 1

Each iteration ingests a small synthetic corpus in a child process using real SQLite, real FAISS
shards and real journals, SIGKILLs it 1-3 times at random moments, resumes, and then requires:
the run completes, memories == source-ledger rows == records, ids are unique, every vector is
present, and a deep verification reports COMPLETE.  Exit status 1 if any iteration fails.
"""
import argparse
import random
import shutil
import signal
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import test_massingest_kill_resume as K            # noqa: E402
from _massingest_helpers import write_tsv          # noqa: E402
from massingest import verify as V                 # noqa: E402


def one_iteration(rng, workdir: Path, stats: dict) -> None:
    n = rng.choice([23, 30, 40, 57, 80])
    K.N = n
    source = workdir / "c.tsv"
    write_tsv(source, n)
    finished_early = False
    for _ in range(rng.choice([1, 1, 2, 3, 4])):
        proc = K.spawn(workdir, source, delay_ms=rng.choice([0, 2, 5, 20, 40, 80]))
        threshold = K.committed(workdir) + rng.randint(1, 15)
        deadline = time.time() + 60
        while time.time() < deadline and proc.poll() is None:
            if K.committed(workdir) >= threshold:
                proc.send_signal(signal.SIGKILL)
                break
            time.sleep(0.001)
        proc.wait(timeout=30)
        if proc.returncode == 0:
            finished_early = True
            break
        stats["kills"] += 1
    stats["early"] += finished_early
    resume = K.spawn(workdir, source, delay_ms=0)
    out, _ = resume.communicate(timeout=180)
    db, layout, report = K.final_report(workdir, source)
    with db.lock:
        memories = db.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        ids = [r[0] for r in db.conn.execute("SELECT source_id FROM ingestion_documents WHERE dataset_id=?", (layout.ledger_id,))]
    problems = []
    if resume.returncode != 0:
        problems.append(f"resume exit {resume.returncode}")
    if report.state != V.COMPLETE or not report.ok:
        problems.append(f"state={report.state} errors={[f.code for f in report.errors]}")
    if memories != n or len(set(ids)) != n:
        problems.append(f"memories={memories} unique_ledger={len(set(ids))} expected={n}")
    if report.facts.get("vectors") != n:
        problems.append(f"vectors={report.facts.get('vectors')}")
    if problems:
        stats["bad"].append((n, problems, out[-400:]))
    else:
        stats["ok"] += 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    stats = {"ok": 0, "kills": 0, "early": 0, "bad": []}
    deadline = time.time() + args.seconds
    iterations = 0
    while time.time() < deadline:
        iterations += 1
        workdir = Path(tempfile.mkdtemp(prefix="kill_stress_"))
        try:
            one_iteration(rng, workdir, stats)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
    print(f"iterations={iterations} kills_landed={stats['kills']} finished_early={stats['early']} "
          f"ok={stats['ok']} bad={len(stats['bad'])}")
    for item in stats["bad"][:10]:
        print("BAD", item)
    return 1 if stats["bad"] else 0


if __name__ == "__main__":
    sys.exit(main())
