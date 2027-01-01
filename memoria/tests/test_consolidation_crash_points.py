"""Kill consolidation at every filesystem step; a rerun must publish every vector and keep every source."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("faiss")
if not hasattr(os, "fork"):
    pytest.skip("needs os.fork", allow_module_level=True)

from test_massingest_pipeline import DIM  # noqa: E402
from test_shard_consolidate_ingest import consolidating_rig, ingest, runtime  # noqa: E402,F401

N = 100


def test_every_kill_point_recovers(runtime, tmp_path, monkeypatch):
    rig = consolidating_rig(runtime, tmp_path, monkeypatch, N)
    ingest(rig)
    driver = Path(__file__).with_name("_consolidation_crash_driver.py")
    run = subprocess.run(
        [sys.executable, str(driver), str(rig.root / "shards"), str(N), "40", str(DIM),
         runtime.source_fingerprint(rig.source)],
        capture_output=True, text=True, timeout=240)
    result = [line for line in run.stdout.splitlines() if line.startswith("OK ")]
    assert run.returncode == 0 and result, run.stdout[-2000:] + run.stderr[-4000:]
    assert int(result[0].split()[1]) > 10, "the injection did not reach consolidation's filesystem steps"
