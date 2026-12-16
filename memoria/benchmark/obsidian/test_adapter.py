"""Small structural tests for the Obsidian adapter."""

import os
from pathlib import Path

import pytest

from .adapter import ObsidianAdapter


@pytest.fixture
def vault_path():
    """Optional demo vault: set MEMORIA_OBSIDIAN_DEMO_VAULT to run this check."""
    path = os.environ.get("MEMORIA_OBSIDIAN_DEMO_VAULT", "")
    if not path or not Path(path).is_dir():
        pytest.skip("MEMORIA_OBSIDIAN_DEMO_VAULT not set; demo-vault check skipped")
    return path


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def test_demo_vault(vault_path: str):
    adapter = ObsidianAdapter(vault_path)
    records = adapter.records()

    require(bool(records), "Obsidian adapter returned no records")

    project = next(
        record for record in records
        if record["metadata"]["filename"] == "Example Project"
    )

    require(
        "project" in project["metadata"]["category"],
        "Example Project category does not include 'project'",
    )
    require(
        bool(project["metadata"]["links"]),
        "Example Project has no extracted links",
    )

    jane_links = [
        link for link in project["metadata"]["links"]
        if link["target"] == "@Jane Smith"
    ]
    require(bool(jane_links), "Example Project has no link to @Jane Smith")
