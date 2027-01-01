"""v1 -> v2 compatibility of the MCP server: what must keep working, and the intentional breaks, stated as assertions."""
import asyncio
import functools
import sys
import types

import pytest

from mcp import Client

import _mcp_fake as F
from memoria_mcp import server as S
from memoria_mcp.config import Limits
from memoria_mcp.metrics import ToolMetrics


def amcp(fn):
    @functools.wraps(fn)
    def wrapper(*a, **k):
        return asyncio.run(fn(*a, **k))
    return wrapper


@pytest.fixture
def fake(monkeypatch):
    controller = F.FakeController()
    monkeypatch.setattr(S, "_controller", controller)
    monkeypatch.setattr(S, "_limits", Limits())
    monkeypatch.setattr(S, "_service_cache", None)
    monkeypatch.setattr(S, "_metrics", ToolMetrics())
    return controller


# ------------------------------------------------------------------ what v1 callers rely on

@amcp
async def test_every_v1_call_shape_is_still_accepted(fake):
    """The exact argument names agents were configured with in v1."""
    async with Client(S.mcp) as c:
        stored = await c.call_tool("memory_store", {"text": "v1 style memory", "metadata": {"source": "agent"}})
        many = await c.call_tool("memory_store_many", {"texts": ["a b", "c d"], "metadatas": [{"i": 1}, {"i": 2}]})
        searched = await c.call_tool("memory_search", {"query": "memory"})
        fetched = await c.call_tool("memory_fetch", {"mem_id": 1})
        updated = await c.call_tool("memory_update", {"mem_id": 1, "text": "edited", "importance": 0.7, "memory_type": "semantic",
                                                      "metadata": {"source": "agent2"}})
        deleted = await c.call_tool("memory_delete", {"mem_id": 2, "confirm": True})
    for result in (stored, many, searched, fetched, updated, deleted):
        assert not result.is_error, [x.text for x in result.content]
    assert stored.structured_content["id"] == 1 and many.structured_content["ids"] == [2, 3]
    assert searched.structured_content["results"][0]["text"] == "v1 style memory"            # same `results` / `text` / `id` keys
    assert fetched.structured_content["memory"]["text"] == "v1 style memory"
    assert fake.rows[1]["text"] == "edited" and 2 not in fake.rows


@amcp
async def test_the_controller_receives_the_same_calls_as_in_v1(fake):
    async with Client(S.mcp) as c:
        await c.call_tool("memory_store", {"text": "x", "metadata": {"k": 1}})
        await c.call_tool("memory_store_many", {"texts": ["y", "z"]})
    assert fake.calls.count("remember") == 1 and fake.calls.count("remember_many") == 1
    assert json_loads(fake.rows[1]["metadata"]) == {"k": 1}


def json_loads(value):
    import json
    return json.loads(value)


# ------------------------------------------------------------------ lazy, shared controller construction

def test_importing_the_server_does_not_load_the_memory_system():
    """A fresh interpreter that imports the server must not import the (heavy) memory system or build a controller."""
    import os
    import subprocess
    code = ("import sys; import memoria_mcp.server as s; "
            "print('memory.memory_controller' in sys.modules, s._controller is None)")
    env = {**os.environ, "PYTHONPATH": os.getcwd()}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60)
    assert out.stdout.split() == ["False", "True"], out.stderr


def test_the_default_controller_is_built_lazily_once(monkeypatch):
    built = []

    class Stub(F.FakeController):
        def __init__(self):
            super().__init__()
            built.append(1)

    module = types.ModuleType("memory.memory_controller")
    module.MemoryController = Stub
    monkeypatch.setitem(sys.modules, "memory.memory_controller", module)
    monkeypatch.delenv("MEMORIA_MCP_CONTROLLER_FACTORY", raising=False)
    monkeypatch.setattr(S, "_controller", None)
    assert built == []                                                   # nothing built until first use
    first, second = S._get_controller(), S._get_controller()
    assert first is second and len(built) == 1
    monkeypatch.setattr(S, "_controller", None)


# ------------------------------------------------------------------ intentional differences from v1 (see CHANGELOG)

@amcp
async def test_intentional_break_update_no_longer_accepts_internal_index_fields(fake):
    fake.remember("x")
    async with Client(S.mcp) as c:
        for field, value in (("tokens", ["a"]), ("normalized_text", "x"), ("token_count", 3), ("last_accessed", 1.0)):
            result = await c.call_tool("memory_update", {"mem_id": 1, field: value})
            assert result.is_error, field
    assert "tokens" not in fake.rows[1]


@amcp
async def test_intentional_break_fetch_of_a_missing_memory_is_found_false_not_null(fake):
    async with Client(S.mcp) as c:
        result = await c.call_tool("memory_fetch", {"mem_id": 12345})
    assert not result.is_error and result.structured_content["found"] is False


@amcp
async def test_intentional_break_delete_needs_confirm_true(fake):
    fake.remember("keep me")
    async with Client(S.mcp) as c:
        result = await c.call_tool("memory_delete", {"mem_id": 1})
    assert result.structured_content["requires_confirmation"] is True and 1 in fake.rows


@amcp
async def test_intentional_break_search_is_compact_and_capped(fake):
    for i in range(30):
        fake.remember(f"topic fact {i}")
    async with Client(S.mcp) as c:
        data = (await c.call_tool("memory_search", {"query": "topic"})).structured_content
    assert data["returned"] == 8 and data["matched"] == 30 and "tokens" not in data["results"][0]          # v1 returned up to 100, with tokens
