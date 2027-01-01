"""The source tree and the distribution ship no model weights."""
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_packaging_excludes_model_weights():
    setuptools = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]
    assert not [p for p in setuptools["package-data"].get("memory", []) if p.startswith("models")]
    assert "memory.models*" in setuptools["packages"]["find"]["exclude"]
    assert "prune memory/models" in (ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
    assert "memory/models/" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
