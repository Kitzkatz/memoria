"""MCP tools against the real memory system (no fake controller).

The fake-backed suites missed defects that only show up with real types: NumPy embeddings in the engine's cache,
``sqlite3.Row`` results, ``GoalRecord`` models and ISO timestamps. This runs a stdio server in a temporary directory.
"""
import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("sentence_transformers")

from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_tools_against_the_real_memory_system(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "MEMORIA_MCP_CONTROLLER_FACTORY"}
    env.update(PYTHONPATH=str(ROOT), HF_HUB_OFFLINE="1")
    params = StdioServerParameters(command=sys.executable, args=["-m", "memoria_mcp.server"], env=env, cwd=str(tmp_path))

    async def scenario():
        with open(tmp_path / "server.log", "w") as log:
            async with stdio_client(params, errlog=log) as (read, write), ClientSession(read, write) as session:
                await session.initialize()

                async def call(name, **arguments):
                    result = await session.call_tool(name, arguments)
                    assert not result.is_error, (name, result.content[0].text)
                    return json.loads(result.content[0].text)

                first = (await call("memory_store", text="The user prefers Neovim as an editor"))["id"]
                await call("memory_store_many", texts=["Deploys happen on Tuesdays", "The database is SQLite"])

                # searching right after storing hits the embedding cache
                found = await call("memory_search", query="which editor", limit=3)
                assert first in [hit["id"] for hit in found["results"]]

                again = await call("memory_store", text="deploys  happen on tuesdays", skip_if_duplicate=True)
                assert again["stored"] is False

                recent = await call("memory_recent", limit=2)
                assert [m["id"] for m in recent["memories"]] == [3, 2]
                assert recent["memories"][0]["created_at"] > 0

                await call("memory_update", mem_id=first, memory_type="code")
                typed = await call("memory_recent", limit=1, memory_type="code")
                assert [m["id"] for m in typed["memories"]] == [first]   # older than the newest rows

                goal = (await call("memory_goal_set", goal="ship it"))["goal"]["id"]
                await call("memory_goal_update", goal_id=goal, status="completed")
                goals = await call("memory_goals")
                assert [(g["id"], g["status"]) for g in goals["goals"]] == [(goal, "completed")]

    asyncio.run(asyncio.wait_for(scenario(), 180))
