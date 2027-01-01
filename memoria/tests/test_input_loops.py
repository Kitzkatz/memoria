"""Every interactive input path must stop at end of input. These run the real loops."""
import io
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import cli
import tui

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.time_limit(5)


class FakeMemory:
    def __init__(self):
        self.prompts = []

    def chat(self, prompt, auto_store=None):
        self.prompts.append(prompt)
        return "ok"


@pytest.fixture
def fake(monkeypatch):
    memory = FakeMemory()
    monkeypatch.setattr(cli, "MemoryInterface", lambda: memory)
    monkeypatch.setattr(tui, "MemoryInterface", lambda: memory)
    return memory


def _feed(monkeypatch, text):
    monkeypatch.setattr(sys, "stdin", io.StringIO(text))


@pytest.mark.parametrize("typed", ["", "\n\n", "nonsense\n", "chat\n", "chat\nhello\n", "exit\n", "quit\n"])
def test_tui_loop_ends(monkeypatch, capsys, fake, typed):
    _feed(monkeypatch, typed)
    tui.MemoryShell().cmdloop()
    assert "Goodbye" in capsys.readouterr().out


@pytest.mark.parametrize("typed", ["", "\n\n", "hello", "hello\n", "hello\nexit\n", "quit\n"])
def test_cli_chat_loop_ends(monkeypatch, capsys, fake, typed):
    _feed(monkeypatch, typed)
    monkeypatch.setattr(sys, "argv", ["memory", "chat"])
    assert not cli.main()
    assert "Goodbye" in capsys.readouterr().out
    assert fake.prompts == (["hello"] if typed.startswith("hello") else [])


@pytest.mark.parametrize("typed", ["", "demo\n", "demo\nabout\ny\n"])
def test_plugin_create_stops_at_end_of_input(monkeypatch, capsys, typed):
    _feed(monkeypatch, typed)
    monkeypatch.setattr(sys, "argv", ["memory", "plugin", "create"])
    assert cli.main() == 1
    assert "cancelled" in capsys.readouterr().out


@pytest.mark.skipif(not hasattr(__import__("signal"), "SIGALRM"), reason="needs SIGALRM")
@pytest.mark.time_limit(60)
def test_guard_stops_a_runaway_test(tmp_path):
    shutil.copy(ROOT / "conftest.py", tmp_path / "conftest.py")
    (tmp_path / "test_runaway.py").write_text(
        "def test_spins():\n"
        "    while True:\n"
        "        try:\n"
        "            pass\n"
        "        except Exception:\n"
        "            pass\n\n"
        "def test_after():\n"
        "    pass\n")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(tmp_path), str(tmp_path)],
        cwd=tmp_path, env={**os.environ, "MEMORIA_TEST_TIMEOUT": "2"}, capture_output=True, text=True, timeout=40)
    assert result.returncode == 1
    assert "1 failed, 1 passed" in result.stdout and "time limit" in result.stdout


@pytest.mark.time_limit(60)
def test_guard_does_not_hide_collection_errors(tmp_path):
    shutil.copy(ROOT / "conftest.py", tmp_path / "conftest.py")
    (tmp_path / "test_broken.py").write_text("import module_that_does_not_exist\n")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(tmp_path), str(tmp_path)],
        cwd=tmp_path, capture_output=True, text=True, timeout=40)
    assert result.returncode == 2
    assert "module_that_does_not_exist" in result.stdout and "closed file" not in result.stdout + result.stderr
