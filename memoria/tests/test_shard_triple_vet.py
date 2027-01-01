"""The audit program itself (its full run is `python tools/shard_triple_vet.py`)."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import shard_triple_vet as vet


def test_it_refuses_a_folder_it_did_not_create(tmp_path):
    (tmp_path / "precious").write_text("x")
    with pytest.raises(SystemExit, match="not empty"):
        vet.main(["--workdir", str(tmp_path)])
    assert (tmp_path / "precious").read_text() == "x"


def test_child_processes_cannot_see_the_real_config_or_data(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMORY_DB_PATH", "/somewhere/real.db")
    args = type("A", (), {"scale": "quick", "max_ram_mib": 100, "workdir": str(tmp_path / "w")})
    env = vet.Vet(args).env()
    assert "MEMORY_DB_PATH" not in env
    for key in ("HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "APPDATA"):
        assert env[key].startswith(str(tmp_path / "w"))
