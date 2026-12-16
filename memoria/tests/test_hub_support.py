"""Results, presets, script export, file browsing and system info."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from hub import fsbrowse, results as RS, system
from hub.launch import LaunchPlan
from hub.presets import BUILTIN, PresetError, PresetStore
from hub.scripts import SHELLS, export_script


# ------------------------------------------------------------------ results

def bench_records(n=8, break_top1=0):
    out = []
    for i in range(n):
        top1 = (i % 2 == 0) and i >= break_top1
        out.append({
            "question_id": f"q{i}", "question_type": "single" if i % 2 else "multi", "abstention": False,
            "metrics": {"session": {"recall_any": {"1": top1, "5": True}}, "turn": {"recall_any": {"1": i % 3 == 0, "5": True}}},
            "diagnostics": {"source_diagnostics": {
                "top_hit": {"primary_source": "faiss" if i % 2 else "bm25", "placed_by": ["faiss", "bm25"]},
                "timings_ms": {"faiss": {"execution_ms": 10 + i, "wall_ms": 12}, "bm25": {"execution_ms": 5, "wall_ms": 6}}}}})
    return out


def write(path, obj):
    path.write_text(json.dumps(obj))
    return path


def test_benchmark_summary_has_breakdowns(tmp_path):
    s = RS.summarize(write(tmp_path / "r.json", {"records": bench_records(), "mode": "fusion"}))
    assert s["kind"] == "benchmark" and s["headline"]["queries"] == 8
    assert s["headline"]["session R@1"] == 50.0 and s["headline"]["session R@5"] == 100.0
    ids = [t["id"] for t in s["tables"]]
    assert {"by_type", "attribution", "latency", "per_question"} <= set(ids)
    attribution = next(t for t in s["tables"] if t["id"] == "attribution")
    assert {r[0] for r in attribution["rows"]} == {"bm25", "faiss"}
    by_type = next(t for t in s["tables"] if t["id"] == "by_type")
    assert {r[0] for r in by_type["rows"]} == {"single", "multi"}
    assert s["meta"]["mode"] == "fusion"


def test_benchmark_summary_accepts_a_bare_list(tmp_path):
    assert RS.summarize(write(tmp_path / "r.json", bench_records()))["kind"] == "benchmark"


def test_ranking_summary_flattens_metrics_and_lists_queries(tmp_path):
    data = {"summary": {"ndcg_cut_10": 0.5, "nested": {"mrr": 0.25}}, "per_query": {"q1": {"ndcg": 0.1, "note": "x"}, "q2": {"ndcg": 0.9}}}
    s = RS.summarize(write(tmp_path / "t.json", data))
    assert s["kind"] == "ranking" and s["headline"]["ndcg_cut_10"] == 0.5 and s["headline"]["nested.mrr"] == 0.25 and s["headline"]["queries"] == 2
    table = s["tables"][0]
    assert table["columns"][0] == "qid" and len(table["rows"]) == 2
    as_list = RS.summarize(write(tmp_path / "t2.json", {"summary": {}, "per_query": [{"qid": "a", "x": 1}]}))
    assert as_list["tables"][0]["rows"][0][0] == "a"


def test_ingest_report_summary(tmp_path):
    data = {"committed_total": 100, "stored": 100, "critical_path": {"rows": [{"stage": "embed", "seconds": 5.0, "wall_pct": 80.0, "ms_per_batch": 12.0}],
                                                                       "unaccounted_s": 1.0, "unaccounted_pct": 10.0}}
    s = RS.summarize(write(tmp_path / "i.json", data))
    assert s["kind"] == "ingest_report" and s["headline"]["committed_total"] == 100
    assert s["tables"][0]["rows"][-1][0] == "unaccounted"


def test_generic_summary_and_row_truncation(tmp_path):
    rows = [{"a": i, "b": "x"} for i in range(RS.MAX_ROWS + 50)]
    s = RS.summarize(write(tmp_path / "g.json", {"count": 3, "items": rows}))
    t = s["tables"][0]
    assert s["kind"] == "generic" and s["headline"]["count"] == 3 and t["truncated"] and len(t["rows"]) == RS.MAX_ROWS and t["total_rows"] == RS.MAX_ROWS + 50


def test_loading_errors_are_clean(tmp_path):
    with pytest.raises(RS.ResultError, match="not a file"):
        RS.summarize(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{nope")
    with pytest.raises(RS.ResultError, match="cannot read JSON"):
        RS.summarize(bad)
    big = write(tmp_path / "big.json", {"x": "y" * 100})
    with pytest.raises(RS.ResultError, match="refusing"):
        RS.summarize(big, max_bytes=10)


def test_compare_flags_regressions_and_ignores_text(tmp_path):
    a = write(tmp_path / "a.json", {"records": bench_records()})
    b = write(tmp_path / "b.json", {"records": bench_records(break_top1=4)})
    diff = RS.compare(a, b)
    assert "session R@1" in diff["regressions"] and "session R@5" not in diff["regressions"]
    row = next(r for r in diff["rows"] if r["metric"] == "session R@1")
    assert row["a"] == 50.0 and row["b"] == 25.0 and row["delta"] == -25.0 and row["pct"] == -50.0
    assert RS.compare(a, a)["regressions"] == []
    assert RS.compare(a, b, tolerance=30)["regressions"] == []


def test_discover_finds_newest_first(tmp_path):
    (tmp_path / "out").mkdir()
    old = write(tmp_path / "out" / "old.json", {})
    new = write(tmp_path / "out" / "new.json", {})
    os.utime(old, (1, 1))
    rows = RS.discover(tmp_path, ["out/*.json"])
    assert [r["name"] for r in rows] == ["new.json", "old.json"]
    assert RS.discover(tmp_path, [], extra_dirs=[tmp_path / "out"])[0]["name"] == "new.json"
    assert RS.discover(tmp_path, ["nothing/*.json"]) == []


@pytest.mark.parametrize("data,kind", [([], "list"), ({"x": 1}, "generic"), ("s", "unknown"), ({"results": []}, "results"),
                                       ({"per_query": {}}, "ranking")])
def test_detect_kind(data, kind):
    assert RS.detect_kind(data) == kind


# ------------------------------------------------------------------ presets

def test_builtin_presets_reference_real_adapters():
    from hub import registry
    for name, p in BUILTIN.items():
        spec = registry.get(p["adapter"])
        for key in p["values"]:
            spec.field(key)                                          # raises KeyError on a stale key


def test_preset_lifecycle(tmp_path):
    store = PresetStore(tmp_path)
    assert all(p["builtin"] for p in store.list())
    saved = store.save("my run", "longmemeval", {"limit": 5}, profiles=["bulk_ingest"], overrides={"TOP_K": 3}, notes="n")
    assert saved["builtin"] is False and store.get("my run")["values"] == {"limit": 5}
    assert any(p["name"] == "my run" for p in store.list())
    assert PresetStore(tmp_path).get("my run")["profiles"] == ["bulk_ingest"]          # persisted
    store.delete("my run")
    with pytest.raises(PresetError):
        store.get("my run")


def test_preset_guards(tmp_path):
    store = PresetStore(tmp_path)
    builtin = next(iter(BUILTIN))
    with pytest.raises(PresetError, match="built-in"):
        store.save(builtin, "longmemeval", {})
    with pytest.raises(PresetError, match="built-in"):
        store.delete(builtin)
    with pytest.raises(PresetError, match="names use"):
        store.save("../evil", "longmemeval", {})
    with pytest.raises(PresetError, match="names use"):
        store.save("", "longmemeval", {})
    with pytest.raises(KeyError):
        store.save("ok", "no_such_adapter", {})
    with pytest.raises(PresetError):
        store.delete("ghost")


def test_corrupt_presets_file_is_ignored(tmp_path):
    (tmp_path / "presets.json").write_text("{not json")
    assert all(p["builtin"] for p in PresetStore(tmp_path).list())


# ------------------------------------------------------------------ script export

def plan(**kw):
    base = dict(adapter="a", title="My run", command=["/usr/bin/python3", "-u", "x.py", "--q", "it's here"],
                env={"MEMORY_TOP_K": "5", "MEMORY_CONFIG_PROFILES": "bulk_ingest"}, cwd="/repo dir", profiles=None)
    base.update(kw)
    return LaunchPlan(**base)


def test_bash_script_is_valid_and_quotes_everything(tmp_path):
    script = export_script(plan(), "bash")
    assert script.startswith("#!/usr/bin/env bash") and "set -euo pipefail" in script
    assert "export MEMORY_CONFIG_PROFILES=bulk_ingest" in script and "cd '/repo dir'" in script
    path = tmp_path / "run.sh"
    path.write_text(script)
    assert subprocess.run(["bash", "-n", str(path)]).returncode == 0


def test_bash_script_really_runs_with_the_environment(tmp_path):
    p = plan(command=["python3", "-c", "import os,sys; print(os.environ['MEMORY_TOP_K'], sys.argv[1])", "it's here"],
             env={"MEMORY_TOP_K": "5"}, cwd=str(tmp_path))
    path = tmp_path / "run.sh"
    path.write_text(export_script(p, "bash"))
    out = subprocess.run(["bash", str(path)], capture_output=True, text=True, timeout=30)
    assert out.stdout.strip() == "5 it's here", out.stderr


def test_python_script_compiles_and_runs(tmp_path):
    p = plan(command=["python3", "-c", "import os; print(os.environ['MEMORY_TOP_K'])"], env={"MEMORY_TOP_K": "7"}, cwd=str(tmp_path))
    path = tmp_path / "run.py"
    path.write_text(export_script(p, "python"))
    out = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=30)
    assert out.stdout.strip() == "7", out.stderr


def test_powershell_script_escapes_quotes():
    script = export_script(plan(), "powershell")
    assert "$env:MEMORY_TOP_K = '5'" in script and "'it''s here'" in script and script.rstrip().endswith("exit $LASTEXITCODE")


def test_unknown_shell_rejected():
    with pytest.raises(ValueError):
        export_script(plan(), "fish")
    assert set(SHELLS) == {"bash", "powershell", "python"}


# ------------------------------------------------------------------ file browsing

def test_list_dir_sorts_dirs_first_and_hides_dotfiles(tmp_path):
    (tmp_path / "b_dir").mkdir()
    (tmp_path / "a.json").write_text("{}")
    (tmp_path / "z.bin").write_bytes(b"1")
    (tmp_path / ".hidden").write_text("")
    d = fsbrowse.list_dir(tmp_path, [tmp_path])
    assert [e["name"] for e in d["entries"]] == ["b_dir", "a.json", "z.bin"]
    assert next(e for e in d["entries"] if e["name"] == "a.json")["data"] is True
    assert next(e for e in d["entries"] if e["name"] == "z.bin")["data"] is False
    assert ".hidden" in [e["name"] for e in fsbrowse.list_dir(tmp_path, [tmp_path], show_hidden=True)["entries"]]
    assert d["parent"] is None                                   # the root itself has no browsable parent


def test_browsing_is_confined_to_roots(tmp_path):
    root = tmp_path / "root"
    (root / "sub").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    assert fsbrowse.list_dir(root / "sub", [root])["parent"] == str(root)
    with pytest.raises(fsbrowse.BrowseError, match="outside"):
        fsbrowse.list_dir(outside, [root])
    with pytest.raises(fsbrowse.BrowseError, match="outside"):
        fsbrowse.list_dir(root / ".." / "outside", [root])
    with pytest.raises(fsbrowse.BrowseError, match="not a directory"):
        (root / "f").write_text("x")
        fsbrowse.list_dir(root / "f", [root])


def test_symlink_escape_is_blocked(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "secret"
    outside.mkdir()
    (root / "link").symlink_to(outside)
    with pytest.raises(fsbrowse.BrowseError, match="outside"):
        fsbrowse.resolve_inside(root / "link", [root])


def test_default_roots_honour_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMORIA_HUB_ROOTS", os.pathsep.join([str(tmp_path), str(tmp_path / "x")]))
    assert fsbrowse.default_roots("/repo") == [tmp_path.resolve(), (tmp_path / "x").resolve()]
    monkeypatch.delenv("MEMORIA_HUB_ROOTS")
    roots = fsbrowse.default_roots(tmp_path)
    assert tmp_path.resolve() in roots and Path.home().resolve() in roots


def test_places_lists_repo_and_roots(tmp_path):
    places = fsbrowse.places(tmp_path, [tmp_path.resolve(), Path("/")])
    assert places[0]["label"] == "Memoria repo" and any(p["path"] == "/" for p in places)


# ------------------------------------------------------------------ system

def test_system_info_shape(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "_version.py").write_text('__version__ = "9.9.9"\n')
    info = system.system_info(repo, tmp_path)
    assert info["memoria_version"] == "9.9.9" and info["python"] and info["cpus"]
    assert info["dependencies"]["numpy"] is True and "faiss" in info["dependencies"]
    assert info["disk"] and info["disk"][0]["free_gb"] >= 0
    json.dumps(info)


def test_proc_rss_for_this_process_and_garbage():
    if os.path.exists("/proc/self/status"):
        assert system.proc_rss_mb(os.getpid()) > 1
    assert system.proc_rss_mb(None) is None and system.proc_rss_mb(2 ** 30) is None
