"""`memory ingest` front door: argument translation and child-process behaviour."""
import ast
import sys
from pathlib import Path

import pytest

from massingest import frontdoor as F

REPO = Path(__file__).resolve().parent.parent


def test_ingest_targets_the_main_store_by_default():
    argv = F.build_argv("ingest", "data.jsonl", ["--dataset", "notes"], python="py")
    assert argv == ["py", "-u", "-m", "massingest", "ingest", "--source", "data.jsonl", "--store", "main", "--dataset", "notes"]


def test_an_explicit_store_choice_is_respected():
    for rest in (["--store", "isolated"], ["--store=isolated"]):
        argv = F.build_argv("ingest", "d", rest, python="py")
        assert argv.count("--store") + sum(a.startswith("--store=") for a in argv) == 1 and "main" not in argv


@pytest.mark.parametrize("command,verb", [("ingest", "ingest"), ("ingest-status", "status"), ("ingest-verify", "verify")])
def test_each_command_maps_to_its_massingest_verb(command, verb):
    assert F.build_argv(command, "s", python="py")[4] == verb


def test_double_dash_separator_is_dropped_and_options_pass_through():
    argv = F.build_argv("ingest", "s", ["--", "--on-duplicate", "skip", "--fts5"], python="py")
    assert "--" not in argv and argv[-3:] == ["--on-duplicate", "skip", "--fts5"]


def test_unknown_command_is_rejected():
    with pytest.raises(ValueError):
        F.build_argv("delete-everything", "s")


def test_child_can_import_the_package_from_a_source_checkout():
    env = F.child_env({"PYTHONPATH": "/x"})
    assert env["PYTHONPATH"].split(":")[0] == str(REPO) and env["PYTHONPATH"].endswith("/x")


def test_run_returns_the_childs_exit_code_and_survives_ctrl_c(monkeypatch):
    class Child:
        calls = 0
        def wait(self):
            Child.calls += 1
            if Child.calls == 1:
                raise KeyboardInterrupt
            return 130
    seen = {}
    monkeypatch.setattr(F.subprocess, "Popen", lambda argv, env: seen.update(argv=argv) or Child())
    assert F.run("ingest", "data.jsonl", ["--dataset", "x"]) == 130
    assert seen["argv"][3:6] == ["massingest", "ingest", "--source"] and Child.calls == 2


def test_memory_cli_dispatches_ingest_before_building_the_memory_system():
    """The ingest commands must return before MemoryInterface() (which loads the model) is created."""
    tree = ast.parse((REPO / "cli.py").read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    lines = {}
    for node in ast.walk(main):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "MemoryInterface":
            lines["interface"] = node.lineno
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "run" and getattr(node.func.value, "id", "") == "frontdoor":
            lines["frontdoor"] = node.lineno
    assert lines["frontdoor"] < lines["interface"]
