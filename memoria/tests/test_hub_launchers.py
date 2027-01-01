"""The Obsidian / GitHub launchers (stats-only paths need no storage)."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def launch(script, *args):
    return subprocess.run([sys.executable, str(REPO / "hub" / "launchers" / script), *args],
                          capture_output=True, text=True, timeout=120, cwd=REPO)


def test_github_stats_only(tmp_path):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "pkg").mkdir()
    (repo / "pkg" / "a.py").write_text("def f():\n    return 1\n")
    out = launch("github_ingest.py", "--repo", str(repo), "--name", "demo", "--stats-only")
    assert out.returncode == 0, out.stderr
    counts = json.loads(out.stdout.split("records", 1)[1].strip())
    assert counts["repository"] == 1 and counts["file"] >= 1


def test_launchers_reject_missing_folders(tmp_path):
    assert launch("github_ingest.py", "--repo", str(tmp_path / "nope"), "--name", "x", "--stats-only").returncode == 2
    assert launch("obsidian_ingest.py", "--vault", str(tmp_path / "nope"), "--stats-only").returncode == 2


def test_obsidian_stats_only_or_clear_dependency_error(tmp_path):
    vault = tmp_path / "vault"
    (vault / ".obsidian").mkdir(parents=True)
    (vault / "n.md").write_text("---\ntags: [a]\n---\n# T\nbody [[Other]]\n")
    out = launch("obsidian_ingest.py", "--vault", str(vault), "--stats-only")
    if importlib.util.find_spec("obsidian_parser") is None:
        assert out.returncode == 2 and "required package is missing" in out.stderr
    else:
        assert out.returncode == 0, out.stderr
        assert "records" in out.stdout
