"""``python -m hub`` as a script: it must run exactly what the GUI would run."""
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from hub import cli

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    monkeypatch.setenv("MEMORIA_HUB_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("MEMORY_CONFIG_PROFILES", raising=False)
    # Other test modules (e.g. other test modules) set MEMORY_* overrides at
    # import time; they must not leak into the settings preflight exercised here.
    for key in [k for k in os.environ if k.startswith("MEMORY_")]:
        monkeypatch.delenv(key, raising=False)


# Neutralise machine-specific model/library settings so these
# tests behave the same on every machine (the preflight for them is covered in test_hub_configview).
SAFE = ("--override", "USE_BM25=false", "--override", "EMBEDDER_BACKEND=torch", "--override", "DB_COMPRESSION=none")


def run(capsys, *argv):
    code = cli.main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def big(tmp_path):
    """A source large enough (1 GiB, sparse - no disk used) to trigger the bulk defaults."""
    f = tmp_path / "big.jsonl"
    with f.open("wb") as handle:
        handle.truncate(1 << 30)
    return f


def test_list_shows_every_adapter(capsys):
    code, out, _ = run(capsys, "list")
    assert code == 0 and "longmemeval" in out and "massingest" in out and "obsidian" in out
    
    code, out, _ = run(capsys, "list", "-v")
    assert "--set source=" in out


def test_detect_prints_candidates_and_a_suggested_command(capsys, tmp_path):
    f = tmp_path / "lme.json"
    f.write_text(json.dumps([{"question_type": "x", "haystack_sessions": []}]))
    code, out, _ = run(capsys, "detect", str(f))
    assert code == 0 and "longmemeval" in out and "suggested: python -m hub run longmemeval --set dataset=" in out
    code, out, _ = run(capsys, "detect", str(f), "--json")
    assert json.loads(out)["candidates"][0]["adapter"] == "longmemeval"
    assert run(capsys, "detect", str(tmp_path / "ghost"))[0] == 2


def test_run_dry_run_prints_the_plan_and_runs_nothing(capsys, tmp_path):
    code, out, err = run(capsys, "run", "massingest", "--set", f"source={big(tmp_path)}", *SAFE, "--dry-run")
    assert code == 0, err
    assert "settings profiles: bulk_ingest" in err and "MEMORY_CONFIG_PROFILES=bulk_ingest" in err
    assert "-m massingest ingest --source" in err


def test_run_dry_run_honours_profile_choices(capsys, tmp_path):
    no_bm25 = SAFE
    sharding = ("--override", "DATASET_SHARDING_ENABLED=true")      # what the profile would otherwise provide
    code, _, err = run(capsys, "run", "massingest", "--set", f"source={big(tmp_path)}", "--no-profile", *no_bm25, *sharding, "--dry-run")
    assert code == 0 and "settings profiles: (none)" in err, err
    code, _, err = run(capsys, "run", "massingest", "--set", f"source={big(tmp_path)}", "--no-profile", *no_bm25, "--dry-run")
    assert code == 2 and "require physical dataset sharding" in err      # no profile -> sharding is off -> caught up front
    code, _, err = run(capsys, "run", "massingest", "--set", f"source={big(tmp_path)}", "--profile", "bulk_ingest", *no_bm25, "--dry-run")
    assert code == 0, err
    assert "selected in the hub" in err


def test_large_ingest_with_bm25_enabled_is_caught_before_launch(capsys, tmp_path):
    """An in-memory BM25 index over a large collection is unsafe; the hub says so up front."""
    code, _, err = run(capsys, "run", "massingest", "--set", f"source={big(tmp_path)}",
                       *SAFE[2:], "--override", "USE_BM25=true", "--dry-run")
    assert code == 2 and "BM25" in err and "ERROR" in err


def test_run_reports_validation_errors(capsys, tmp_path):
    code, _, err = run(capsys, "run", "longmemeval", "--set", f"dataset={tmp_path / 'ghost.json'}", "--dry-run")
    assert code == 2 and "ERROR" in err and "not found" in err
    code, _, err = run(capsys, "run", "massingest", "--set", f"source={tmp_path / 'x.tsv'}", "--override", "NOPE=1", "--dry-run")
    assert code == 2 and "Unknown setting" in err


def test_run_requires_an_adapter(capsys):
    with pytest.raises(SystemExit, match="adapter id"):
        cli.main(["run", "--dry-run"])


def test_set_and_override_need_key_value():
    with pytest.raises(SystemExit, match="KEY=VALUE"):
        cli.main(["run", "massingest", "--set", "oops", "--dry-run"])


def test_run_actually_executes_and_returns_the_childs_exit_code(capsys, tmp_path):
    f = tmp_path / "c.tsv"
    f.write_text("a\tone\nb\ttwo\n")
    code, out, err = run(capsys, "run", "massingest_inspect", "--set", f"source={f}", "--set", "count=true")
    assert code == 0, err
    bad = tmp_path / "empty.tsv"
    bad.write_text("")
    assert run(capsys, "run", "massingest_inspect", "--set", f"source={bad}")[0] == 3


def test_presets_drive_runs(capsys, tmp_path):
    (tmp_path / "c.tsv").write_text("a\tb\n")
    code, _, err = run(capsys, "run", "--preset", "ingest: 1k smoke test", "--set", f"source={tmp_path / 'c.tsv'}", "--dry-run")
    assert code == 0 and "--limit-docs 1000" in err and "settings profiles: (none)" in err


def test_export_writes_a_runnable_bash_script(capsys, tmp_path):
    f = tmp_path / "c.tsv"
    f.write_text("a\tone\n")
    code, out, _ = run(capsys, "export", "massingest_inspect", "--set", f"source={f}", "--shell", "bash")
    assert code == 0 and out.startswith("#!/usr/bin/env bash")
    script = tmp_path / "go.sh"
    script.write_text(out)
    result = subprocess.run(["bash", str(script)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0 and "format=tsv" in result.stdout, result.stderr
    assert run(capsys, "export", "longmemeval", "--set", "dataset=/ghost.json")[0] == 2


def test_config_commands(capsys):
    code, out, _ = run(capsys, "config", "profiles")
    assert code == 0 and "bulk_ingest" in out
    code, out, _ = run(capsys, "config", "diff", "bulk_ingest")
    assert code == 0 and "* DATASET_SHARDING_ENABLED" in out
    code, out, err = run(capsys, "config", "show", "--profile", "bulk_ingest", "--changed")
    assert code == 0 and "[profile:bulk_ingest]" in out and "profiles in effect" in err
    code, out, _ = run(capsys, "config", "show", "--grep", "faiss_", "--json", "--no-profile")
    assert all(row["name"].startswith("FAISS_") for row in json.loads(out))
    assert run(capsys, "config", "show", "--profile", "ghost")[0] == 2


def test_results_commands_and_regression_exit_code(capsys, tmp_path):
    def recs(top1):
        return [{"question_id": f"q{i}", "question_type": "t", "abstention": False,
                 "metrics": {"session": {"recall_any": {"1": i < top1, "5": True}}, "turn": {"recall_any": {"1": True, "5": True}}}} for i in range(4)]
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({"records": recs(4)}))
    b.write_text(json.dumps({"records": recs(2)}))
    code, out, _ = run(capsys, "results", "show", str(a))
    assert code == 0 and "session R@1" in out and "100.0" in out
    code, out, _ = run(capsys, "results", "compare", str(a), str(a))
    assert code == 0
    code, out, _ = run(capsys, "results", "compare", str(a), str(b))
    assert code == 1 and "REGRESSED" in out
    assert run(capsys, "results", "list", "--dir", str(tmp_path))[0] == 0


def test_doctor_runs(capsys):
    code, out, _ = run(capsys, "doctor")
    assert "Dependencies:" in out and ("OK" in out or "problem" in out)


def test_python_dash_m_hub_works_as_a_real_process():
    result = subprocess.run([sys.executable, "-m", "hub", "list"], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0 and "massingest" in result.stdout


def test_serve_parser_defaults_to_loopback():
    args = cli.build_parser().parse_args(["serve"])
    assert args.host == "127.0.0.1" and args.port == 5100 and args.token is None
