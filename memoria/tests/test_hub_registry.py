"""Adapter registry: command building, validation, dataset detection, and drift vs the real CLIs."""
import ast
import gzip
import json
import sys
from pathlib import Path

import pytest

from hub import registry as R
from hub.registry import AdapterSpec, Field

REPO = Path(__file__).resolve().parent.parent

# adapter id -> the real file whose argparse definitions the spec must match
CLI_SOURCES = {
    "longmemeval": "benchmark/longmemeval_adapter.py",
    "locomo": "benchmark/locomoeval_adapter.py",
    "cuad": "benchmark/cuad_adapter.py",
    "massingest": "massingest/cli.py",
    "massingest_inspect": "massingest/cli.py",
    "probulator": "benchmark/probulator/cli.py",
    "benchmark_breakdown": "tools/benchmark_breakdown.py",
    "db_diagnostics": "tools/db_diagnostics.py",
    "verify_cuad": "tools/verify_cuad_results.py",
    "distributed_worker": "distributed/__main__.py",
    "distributed_selftest": "distributed/__main__.py",
    "perf_estimate": "perf/__main__.py",
    "obsidian": "hub/launchers/obsidian_ingest.py",
    "github": "hub/launchers/github_ingest.py",
}


def real_flag_groups(relpath):
    """One list of option strings per add_argument call (so -o / --output-dir count once)."""
    tree = ast.parse((REPO / relpath).read_text(encoding="utf-8"))
    return [[a.value for a in n.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]


def real_flags(relpath):
    tree = ast.parse((REPO / relpath).read_text(encoding="utf-8"))
    flags = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
            names = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            kw = {k.arg: k.value for k in node.keywords}
            action = kw.get("action")
            action = action.value if isinstance(action, ast.Constant) else None
            for name in names:
                flags[name] = {"action": action, "positional": not name.startswith("-")}
    return flags


# ------------------------------------------------------------------ drift guard

@pytest.mark.parametrize("adapter_id", sorted(CLI_SOURCES))
def test_every_registry_flag_exists_in_the_real_cli(adapter_id):
    spec = R.get(adapter_id)
    real = real_flags(CLI_SOURCES[adapter_id])
    for f in spec.fields:
        if f.flag is None:
            assert any(v["positional"] for v in real.values()), f"{adapter_id}: positional {f.key} has no counterpart"
            continue
        assert f.flag in real, f"{adapter_id}: {f.flag} is not an argument of {CLI_SOURCES[adapter_id]}"
        is_switch = real[f.flag]["action"] in ("store_true", "store_false")
        assert is_switch == (f.kind == "bool"), f"{adapter_id}: {f.flag} bool/value mismatch"


@pytest.mark.parametrize("adapter_id", sorted(CLI_SOURCES))
def test_registry_exposes_every_real_flag_of_adapter_clis(adapter_id):
    if adapter_id in ("massingest", "massingest_inspect", "obsidian", "github", "distributed_worker", "distributed_selftest", "perf_estimate"):
        pytest.skip("shared/launcher CLIs are covered by their own tests")
    spec = R.get(adapter_id)
    exposed = {f.flag for f in spec.fields if f.flag}
    ignorable = {"--help", "-h", "--max-fields", "--max-reconciliation-pairs", "--hash-list", "--verbose-hashes"}
    missing = sorted(group[-1] if len(group) else "?" for group in real_flag_groups(CLI_SOURCES[adapter_id])
                     if group and group[0].startswith("-") and not (set(group) & (exposed | ignorable)))
    assert missing == [], f"{adapter_id}: real flags not reachable from the GUI: {missing}"


def test_entry_points_exist():
    for spec in R.REGISTRY.values():
        if spec.module:
            target = REPO.joinpath(*spec.entry[0].split("."))
            assert target.with_suffix(".py").exists() or (target / "__main__.py").exists() or spec.entry[0] == "pytest", spec.id
        else:
            assert (REPO / spec.entry[0]).is_file(), f"{spec.id}: {spec.entry[0]} missing"


def test_launcher_scripts_have_the_flags_the_registry_uses():
    for adapter_id in ("obsidian", "github"):
        launcher = real_flags(CLI_SOURCES[adapter_id])
        for f in R.get(adapter_id).fields:
            assert f.flag in launcher


# ------------------------------------------------------------------ structure

def test_registry_basics():
    assert {"longmemeval", "locomo", "cuad", "obsidian", "github", "massingest", "probulator"} <= set(R.REGISTRY)
    for spec in R.REGISTRY.values():
        assert spec.category in R.CATEGORIES and spec.title and spec.summary
        assert any(f.dataset_input for f in spec.fields) or spec.id in ("selftest", "distributed_selftest", "shard_triple_vet"), spec.id          # these take no dataset
    json.dumps(R.listing())                                            # fully serialisable for the API


def test_get_unknown_adapter():
    with pytest.raises(KeyError, match="Unknown adapter"):
        R.get("nope")


def test_spec_rejects_bad_definitions():
    with pytest.raises(ValueError):
        Field("k", "K", kind="banana")
    with pytest.raises(ValueError):
        Field("k", "K", kind="choice")
    with pytest.raises(ValueError):
        AdapterSpec(id="x", title="x", summary="x", category="nonsense", entry=("a.py",), fields=[])
    with pytest.raises(ValueError, match="Duplicate"):
        AdapterSpec(id="x", title="x", summary="x", category="tool", entry=("a.py",),
                    fields=[Field("a", "A", flag="--a"), Field("a", "A2", flag="--b")])


# ------------------------------------------------------------------ command building

def make(*fields, module=False, entry=("tool.py",)):
    return AdapterSpec(id="t", title="T", summary="s", category="tool", entry=entry, fields=list(fields), module=module)


def test_defaults_are_omitted_and_changes_emitted():
    s = make(Field("n", "N", "int", "--n", 5), Field("mode", "M", "choice", "--mode", "a", choices=("a", "b")))
    assert s.build_args({}) == []
    assert s.build_args({"n": 5, "mode": "a"}) == []
    assert s.build_args({"n": "9", "mode": "b"}) == ["--n", "9", "--mode", "b"]


def test_required_flag_is_always_emitted():
    s = make(Field("p", "P", "text", "--p", "x", required=True, must_exist=False))
    assert s.build_args({"p": "x"}) == ["--p", "x"]


def test_bool_switches_emit_only_when_true():
    s = make(Field("v", "V", "bool", "--v", False))
    assert s.build_args({"v": True}) == ["--v"] and s.build_args({"v": "true"}) == ["--v"]
    assert s.build_args({"v": False}) == [] and s.build_args({}) == []


def test_repeat_and_positional_ordering():
    s = make(Field("path", "P", "text", None, None, must_exist=False),
             Field("inc", "I", "text", "--include", None, repeat=True, must_exist=False))
    assert s.build_args({"path": "/d", "inc": "a, b"}) == ["--include", "a", "--include", "b", "/d"]
    assert s.build_args({"path": "/d", "inc": ["x"]}) == ["--include", "x", "/d"]


def test_empty_values_are_ignored():
    s = make(Field("a", "A", "text", "--a", None, must_exist=False))
    assert s.build_args({"a": ""}) == [] and s.build_args({"a": None}) == [] and s.build_args({"a": []}) == []


def test_build_command_script_vs_module():
    script = make(Field("a", "A", "text", "--a", None, must_exist=False), entry=("benchmark/x.py",))
    assert script.build_command({"a": "1"}, python="py") == ["py", "-u", "benchmark/x.py", "--a", "1"]
    mod = make(Field("a", "A", "text", "--a", None, must_exist=False), module=True, entry=("pkg.mod", "sub"))
    assert mod.build_command({"a": "1"}, python="py") == ["py", "-u", "-m", "pkg.mod", "sub", "--a", "1"]


def test_shell_line_quotes_arguments():
    s = make(Field("a", "A", "text", "--a", None, must_exist=False))
    assert "'two words'" in s.shell_line({"a": "two words"})



def test_real_massingest_command():
    cmd = R.get("massingest").build_command(
        {"source": "/d", "limit_docs": 100, "no_embed_length_sort": True, "expected_records": 1000,
         "shard_id_prefix": ["a_{shard}_", "b_{shard}_"]}, python="py")
    assert cmd[:5] == ["py", "-u", "-m", "massingest", "ingest"]
    assert cmd[5:] == ["--source", "/d", "--expected-records", "1000",
                       "--shard-id-prefix", "a_{shard}_", "--shard-id-prefix", "b_{shard}_",
                       "--limit-docs", "100", "--no-embed-length-sort"]


# ------------------------------------------------------------------ validation

def test_validate_required_types_choices_and_unknown(tmp_path, monkeypatch):
    # The default dataset is a relative file name: run from an empty folder so that
    # a copy of the dataset in the checkout cannot change the result.
    monkeypatch.chdir(tmp_path)
    s = R.get("longmemeval")
    assert any("Dataset file" in e and "not found" in e for e in s.validate({}))
    assert any("Dataset file is required" in e for e in s.validate({"dataset": ""}))
    f = tmp_path / "d.json"
    f.write_text("[]")
    assert s.validate({"dataset": str(f)}) == []
    assert any("whole number" in e for e in s.validate({"dataset": str(f), "limit": "abc"}))
    assert any("Unknown option" in e for e in s.validate({"dataset": str(f), "bogus": 1}))
    assert any("one of" in e for e in R.get("massingest").validate({"format": "weird"}))


def test_validate_path_kinds(tmp_path):
    s = R.get("longmemeval")
    (tmp_path / "f.txt").write_text("x")
    assert any("must be a file" in e for e in s.validate({"dataset": str(tmp_path)}))
    assert any("not found" in e for e in s.validate({"dataset": str(tmp_path / "nope.json")}))
    assert s.validate({"dataset": str(tmp_path / "f.txt")}) == []
    m = R.get("massingest")                                   # a "path" field accepts a file or a folder
    assert m.validate({"source": str(tmp_path)}) == [] and m.validate({"source": str(tmp_path / "f.txt")}) == []
    assert any("not found" in e for e in m.validate({"source": str(tmp_path / "nope.tsv")}))


def test_validate_bool_strings():
    s = make(Field("v", "V", "bool", "--v", False))
    assert s.validate({"v": "true"}) == [] and s.validate({"v": "maybe"}) != []


def test_relative_paths_resolve_against_repo_root(tmp_path):
    (tmp_path / "data.json").write_text("[]")
    assert R.get("longmemeval").validate({"dataset": "data.json"}, repo_root=tmp_path) == []


# ------------------------------------------------------------------ dataset detection

def jl(path, rows, opener=open):
    with opener(path, "wt", encoding="utf-8") as h:
        for r in rows:
            h.write(json.dumps(r) + "\n")


def adapters(info):
    return [c["adapter"] for c in info["candidates"]]


def test_detect_missing_path(tmp_path):
    info = R.detect_dataset(tmp_path / "nope")
    assert info["exists"] is False and info["candidates"] == []


def test_detect_longmemeval_locomo_cuad_and_results(tmp_path):
    (tmp_path / "lme.json").write_text(json.dumps([{"question_type": "x", "haystack_sessions": []}]))
    (tmp_path / "loco.json").write_text(json.dumps([{"sample_id": "s", "conversation": {}, "qa": []}]))
    (tmp_path / "cuad.json").write_text(json.dumps({"data": [{"paragraphs": [{"context": "c", "qas": []}]}]}))
    (tmp_path / "res.json").write_text(json.dumps({"records": [{"metrics": {}, "question_type": "t"}]}))
    assert adapters(R.detect_dataset(tmp_path / "lme.json"))[0] == "longmemeval"
    assert adapters(R.detect_dataset(tmp_path / "loco.json"))[0] == "locomo"
    assert adapters(R.detect_dataset(tmp_path / "cuad.json"))[0] == "cuad"
    assert "benchmark_breakdown" in adapters(R.detect_dataset(tmp_path / "res.json"))


def test_detect_autofill_targets_the_matching_field(tmp_path):
    p = tmp_path / "lme.json"
    p.write_text(json.dumps([{"question_type": "x", "haystack_sessions": []}]))
    info = R.detect_dataset(p)
    assert info["autofill"] == {"adapter": "longmemeval", "values": {"dataset": str(p)}}


def test_detect_shard_folder_suggests_massingest(tmp_path):
    for n in range(3):
        (tmp_path / f"part_{n}.jsonl.gz").write_bytes(b"")
    info = R.detect_dataset(tmp_path)
    assert "massingest" in adapters(info) and info["candidates"][0]["adapter"] == "massingest"


def test_detect_ranked_result_file_suggests_the_analyzer(tmp_path):
    f = tmp_path / "run.json"
    f.write_text(json.dumps({"summary": {}, "per_query": {"q1": {"retrieved": []}}}))
    info = R.detect_dataset(f)
    assert adapters(info)[0] == "analyzer" and "per_query" in info["candidates"][0]["reason"]


def test_detect_repo_vault_and_data_folders(tmp_path):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    vault = tmp_path / "vault"
    (vault / ".obsidian").mkdir(parents=True)
    notes = tmp_path / "notes"
    notes.mkdir()
    for i in range(4):
        (notes / f"n{i}.md").write_text("x")
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.jsonl").write_text("{}\n")
    assert adapters(R.detect_dataset(repo))[0] == "github" and R.detect_dataset(repo)["autofill"]["values"]["name"] == "repo"
    assert adapters(R.detect_dataset(vault))[0] == "obsidian"
    assert "obsidian" in adapters(R.detect_dataset(notes))
    assert "massingest" in adapters(R.detect_dataset(data))


def test_detect_sqlite_and_corpus_files(tmp_path):
    (tmp_path / "m.db").write_bytes(b"SQLite format 3")
    (tmp_path / "c.jsonl.gz").write_bytes(gzip.compress(b'{"id":"1","text":"a"}\n'))
    assert adapters(R.detect_dataset(tmp_path / "m.db")) == ["db_diagnostics"]
    assert "massingest" in adapters(R.detect_dataset(tmp_path / "c.jsonl.gz"))
