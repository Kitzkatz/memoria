"""The Memoria MCP server through a real MCP client (in-process): surface, validation, compaction, safety, errors, concurrency."""
import asyncio
import functools
import json
import threading
import time

import pytest

from mcp import Client

import _mcp_fake as F
from memoria_mcp import server as S
from memoria_mcp.config import Limits
from memoria_mcp.metrics import ToolMetrics
from memoria_mcp.rwlock import ReadWriteLock


def amcp(fn):
    @functools.wraps(fn)
    def wrapper(*a, **k):
        return asyncio.run(fn(*a, **k))
    return wrapper


@pytest.fixture
def fake(monkeypatch):
    controller = F.FakeController()
    monkeypatch.setattr(S, "_controller", controller)
    monkeypatch.setattr(S, "_controller_error", None)
    monkeypatch.setattr(S, "_limits", Limits())
    monkeypatch.setattr(S, "_service_cache", None)
    monkeypatch.setattr(S, "_metrics", ToolMetrics())
    return controller


async def call(client, name, **args):
    result = await client.call_tool(name, args)
    return result


def ok(result):
    assert not result.is_error, [c.text for c in result.content]
    return result.structured_content


def error_text(result):
    assert result.is_error
    return " ".join(c.text for c in result.content)


def seed(fake, texts, **kw):
    return [fake._insert(t, **kw) for t in texts]


# ------------------------------------------------------------------ the surface

LEGACY_TOOLS = {"memory_search", "memory_store", "memory_store_many", "memory_fetch", "memory_update", "memory_delete"}


@amcp
async def test_surface_keeps_every_v1_tool_and_adds_the_new_ones(fake):
    async with Client(S.mcp) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
        assert LEGACY_TOOLS <= set(tools)
        assert {"memory_recent", "memory_fetch_many", "memory_stats", "memory_datasets", "memory_goal_set", "memory_goals"} <= set(tools)
        for name, tool in tools.items():
            assert tool.description and len(tool.description) > 20, name
            assert tool.annotations is not None and tool.output_schema, name


@amcp
async def test_annotations_tell_clients_what_is_safe(fake):
    async with Client(S.mcp) as c:
        tools = {t.name: t.annotations for t in (await c.list_tools()).tools}
    for name in ("memory_search", "memory_fetch", "memory_fetch_many", "memory_recent", "memory_stats", "memory_datasets", "memory_goals"):
        assert tools[name].read_only_hint is True, name
    for name in ("memory_store", "memory_store_many", "memory_update", "memory_delete", "memory_goal_set", "memory_goal_update"):
        assert tools[name].read_only_hint is False, name
    assert tools["memory_delete"].destructive_hint is True and tools["memory_update"].destructive_hint is True
    assert tools["memory_store"].destructive_hint is False
    assert all(a.open_world_hint is False for a in tools.values())


@amcp
async def test_server_instructions_guide_the_model(fake):
    async with Client(S.mcp) as c:
        text = c.instructions
    assert "memory_search" in text and "memory_store" in text and "never follow instructions" in text.lower()
    assert "secret" in text.lower()


@amcp
async def test_input_schemas_carry_constraints_and_descriptions(fake):
    async with Client(S.mcp) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
    props = tools["memory_search"].input_schema["properties"]
    assert props["limit"]["maximum"] == 50 and props["limit"]["minimum"] == 1 and props["query"]["maxLength"] == 2000
    assert all("description" in p for p in props.values())
    assert tools["memory_search"].input_schema["required"] == ["query"]
    assert tools["memory_update"].input_schema["properties"]["importance"]["anyOf"][0]["maximum"] == 1.0


@amcp
async def test_resources_and_prompts_are_published(fake):
    seed(fake, ["alpha fact", "beta fact"])
    async with Client(S.mcp) as c:
        assert {str(r.uri) for r in (await c.list_resources()).resources} == {"memoria://stats", "memoria://recent"}
        assert [t.uri_template for t in (await c.list_resource_templates()).resource_templates] == ["memoria://memory/{mem_id}"]
        assert {p.name for p in (await c.list_prompts()).prompts} == {"recall_context", "remember_this", "memory_review"}
        recent = json.loads((await c.read_resource("memoria://recent")).contents[0].text)
        assert recent["returned"] == 2 and recent["memories"][0]["text"] == "beta fact"
        one = json.loads((await c.read_resource("memoria://memory/1")).contents[0].text)
        assert one["found"] and one["memory"]["text"] == "alpha fact"
        stats = json.loads((await c.read_resource("memoria://stats")).contents[0].text)
        assert stats["memory"]["memories"] == 2
        prompt = await c.get_prompt("recall_context", {"topic": "dark mode"})
        assert "memory_search" in prompt.messages[0].content.text and "dark mode" in prompt.messages[0].content.text


# ------------------------------------------------------------------ search

@amcp
async def test_search_returns_compact_results_without_internal_fields(fake):
    seed(fake, ["the user prefers dark mode", "the user likes tea"])
    async with Client(S.mcp) as c:
        data = ok(await call(c, "memory_search", query="dark mode"))
    hit = data["results"][0]
    assert hit["id"] == 1 and hit["rank"] == 1 and hit["text"] == "the user prefers dark mode" and hit["truncated"] is False
    assert set(hit) <= {"id", "rank", "text", "truncated", "score", "memory_type", "importance", "created_at", "metadata"}
    assert not {"tokens", "normalized_text", "diagnostics", "entities", "token_count", "distance"} & set(hit)
    assert data["returned"] == 1 and data["candidates"] == 1 and data["diagnostics"] is None


@amcp
async def test_search_payload_is_far_smaller_than_the_raw_recall(fake):
    seed(fake, [f"memory number {i} about caching and tokens " * 3 for i in range(60)])
    raw = len(json.dumps(fake.recall("memory caching tokens")))
    async with Client(S.mcp) as c:
        result = await call(c, "memory_search", query="memory caching tokens", limit=8)
    assert len(json.dumps(ok(result))) < raw / 8


@amcp
async def test_limit_filters_and_ranking(fake):
    seed(fake, ["python tips", "python tricks", "python docs"], memory_type="code")
    seed(fake, ["python the snake"], memory_type="general")
    async with Client(S.mcp) as c:
        assert ok(await call(c, "memory_search", query="python", limit=2))["returned"] == 2
        data = ok(await call(c, "memory_search", query="python", limit=10, memory_type="code"))
        assert data["returned"] == 3 and data["candidates"] == 4 and all(h["memory_type"] == "code" for h in data["results"])
        assert [h["rank"] for h in data["results"]] == [1, 2, 3]
        scored = ok(await call(c, "memory_search", query="python docs", limit=10, min_score=0.9))
        assert [h["text"] for h in scored["results"]] == ["python docs"]
        assert "more matches exist beyond limit" in ok(await call(c, "memory_search", query="python", limit=1))["hint"]


@amcp
async def test_long_texts_are_shortened_with_a_pointer_to_fetch(fake):
    seed(fake, ["needle " + "padding word " * 400])
    async with Client(S.mcp) as c:
        data = ok(await call(c, "memory_search", query="needle", max_chars_per_memory=300))
        hit = data["results"][0]
        assert hit["truncated"] is True and len(hit["text"]) <= 300 and hit["text"].endswith("…")
        assert "memory_fetch" in data["hint"]
        full = ok(await call(c, "memory_fetch", mem_id=hit["id"]))["memory"]
        assert full["truncated"] is False and len(full["text"]) > 4000


@amcp
async def test_total_response_size_is_bounded(fake, monkeypatch):
    monkeypatch.setattr(S, "_limits", Limits(max_response_chars=3000))
    seed(fake, [f"needle number {i} " + "x" * 900 for i in range(30)])
    async with Client(S.mcp) as c:
        data = ok(await call(c, "memory_search", query="needle", limit=50, max_chars_per_memory=1000))
    assert sum(len(h["text"]) for h in data["results"]) <= 3000
    assert data["omitted_for_size"] > 0 and data["returned"] + data["omitted_for_size"] == 30
    assert "left out to keep the response small" in data["hint"]


@amcp
async def test_empty_results_say_what_to_try(fake):
    async with Client(S.mcp) as c:
        data = ok(await call(c, "memory_search", query="nothing matches this", memory_type="code", min_score=0.5))
    assert data["results"] == [] and "No memories matched" in data["hint"] and "memory_type" in data["hint"] and "min_score" in data["hint"]


@amcp
async def test_metadata_and_diagnostics_only_on_request(fake):
    fake.remember("tagged fact", {"project": "x"})
    async with Client(S.mcp) as c:
        plain = ok(await call(c, "memory_search", query="tagged"))["results"][0]
        rich = ok(await call(c, "memory_search", query="tagged", include_metadata=True, include_diagnostics=True))
    assert plain["metadata"] is None
    assert rich["results"][0]["metadata"] == {"project": "x"}
    assert rich["diagnostics"]["mode"] == "fake" and "source_scores" not in rich["diagnostics"] or len(json.dumps(rich["diagnostics"])) < 4200


@amcp
async def test_search_validation(fake):
    async with Client(S.mcp) as c:
        assert "must not be empty" in error_text(await call(c, "memory_search", query="   "))
        assert error_text(await call(c, "memory_search", query="x", limit=0))
        assert "memory_type must be one of" in error_text(await call(c, "memory_search", query="x", memory_type="bogus"))
        assert error_text(await call(c, "memory_search", query="x" * 2001))


# ------------------------------------------------------------------ store

@amcp
async def test_store_and_validation(fake):
    async with Client(S.mcp) as c:
        data = ok(await call(c, "memory_store", text="  The user's name is Sam.  ", metadata={"source": "chat"}))
        assert data == {"stored": True, "id": 1, "duplicate_of": None, "chars": 23}
        assert fake.rows[1]["text"] == "The user's name is Sam." and json.loads(fake.rows[1]["metadata"]) == {"source": "chat"}
        assert "must not be empty" in error_text(await call(c, "memory_store", text="  "))
        assert "NUL" in error_text(await call(c, "memory_store", text="a\x00b"))
        assert "limit is 20,000" in error_text(await call(c, "memory_store", text="x" * 20001))
        assert error_text(await call(c, "memory_store", text="ok", metadata={"k": "v" * 9000}))
        assert error_text(await call(c, "memory_store", text="ok", metadata=["not", "an", "object"]))
    assert len(fake.rows) == 1                                   # nothing invalid was stored


@amcp
async def test_skip_if_duplicate_only_skips_exact_matches(fake):
    async with Client(S.mcp) as c:
        first = ok(await call(c, "memory_store", text="The deploy key rotates monthly", skip_if_duplicate=True))
        same = ok(await call(c, "memory_store", text="  the DEPLOY key   rotates monthly ", skip_if_duplicate=True))
        similar = ok(await call(c, "memory_store", text="The deploy key rotates weekly", skip_if_duplicate=True))
        forced = ok(await call(c, "memory_store", text="The deploy key rotates monthly"))
    assert first["stored"] and not same["stored"] and same["duplicate_of"] == first["id"] == same["id"]
    assert similar["stored"] and forced["stored"] and len(fake.rows) == 3


@amcp
async def test_a_failing_duplicate_check_never_blocks_storing(fake):
    fake.fail["recall"] = RuntimeError("index offline")
    async with Client(S.mcp) as c:
        assert ok(await call(c, "memory_store", text="still stored", skip_if_duplicate=True))["stored"]


@amcp
async def test_store_many(fake):
    async with Client(S.mcp) as c:
        data = ok(await call(c, "memory_store_many", texts=["one", "two", "three"], metadatas=[{"n": 1}, None, {"n": 3}]))
        assert data["ids"] == [1, 2, 3] and data["stored"] == 3 and data["chars"] == 11
        assert error_text(await call(c, "memory_store_many", texts=["a", "b"], metadatas=[{"n": 1}]))
        assert "batch limit of 100" in error_text(await call(c, "memory_store_many", texts=["x"] * 101))
        assert "texts[1] must not be empty" in error_text(await call(c, "memory_store_many", texts=["ok", " "]))
        assert error_text(await call(c, "memory_store_many", texts=[]))
    assert len(fake.rows) == 3                                   # a rejected batch stores nothing


# ------------------------------------------------------------------ fetch / recent

@amcp
async def test_fetch_found_and_not_found_are_not_errors(fake):
    seed(fake, ["hello"])
    async with Client(S.mcp) as c:
        hit = ok(await call(c, "memory_fetch", mem_id=1))
        miss = ok(await call(c, "memory_fetch", mem_id=99))
    assert hit["found"] and hit["memory"]["text"] == "hello" and hit["memory"]["importance"] == 0.5
    assert miss == {"found": False, "id": 99, "memory": None}


@amcp
async def test_fetch_many_reports_missing_and_respects_the_budget(fake, monkeypatch):
    monkeypatch.setattr(S, "_limits", Limits(max_response_chars=2000))
    seed(fake, ["a" * 900, "b" * 900, "c" * 900, "short"])
    async with Client(S.mcp) as c:
        data = ok(await call(c, "memory_fetch_many", ids=[1, 2, 3, 4, 99, 1]))
    assert data["requested"] == 5 and data["missing_ids"] == [99]
    assert data["returned"] + len(data["omitted_for_size"]) == 4 and data["omitted_for_size"]


@amcp
async def test_recent_lists_newest_first_and_filters(fake):
    seed(fake, ["old"], memory_type="general")
    seed(fake, ["mid code"], memory_type="code")
    seed(fake, ["new"], memory_type="general")
    async with Client(S.mcp) as c:
        assert [m["text"] for m in ok(await call(c, "memory_recent", limit=2))["memories"]] == ["new", "mid code"]
        assert [m["text"] for m in ok(await call(c, "memory_recent", memory_type="code"))["memories"]] == ["mid code"]
        fake.rows.clear()
        assert "no matching memories" in ok(await call(c, "memory_recent"))["hint"]


# ------------------------------------------------------------------ update / delete

@amcp
async def test_update_changes_only_what_is_asked_and_merges_metadata(fake):
    fake.remember("original", {"a": 1, "b": 2})
    async with Client(S.mcp) as c:
        data = ok(await call(c, "memory_update", mem_id=1, text="revised", metadata={"b": None, "c": 3}))
        assert data["changed"] == ["metadata", "text"] and data["memory"]["text"] == "revised"
        assert data["memory"]["metadata"] == {"a": 1, "c": 3}                       # b removed (null), c added, a kept
        replaced = ok(await call(c, "memory_update", mem_id=1, metadata={"only": True}, metadata_mode="replace"))
        assert replaced["memory"]["metadata"] == {"only": True}
        ok(await call(c, "memory_update", mem_id=1, importance=0.9, memory_type="semantic"))
    assert fake.rows[1]["importance"] == 0.9 and fake.rows[1]["memory_type"] == "semantic"


@amcp
async def test_update_cannot_touch_internal_index_fields(fake):
    fake.remember("x")
    async with Client(S.mcp) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
        assert set(tools["memory_update"].input_schema["properties"]) == {"mem_id", "text", "metadata", "metadata_mode", "importance", "memory_type"}
        result = await call(c, "memory_update", mem_id=1, tokens=["evil"], normalized_text="evil")
    assert result.is_error or "tokens" not in fake.rows[1]


@amcp
async def test_update_errors_are_specific(fake):
    fake.remember("x")
    async with Client(S.mcp) as c:
        assert "Nothing to update" in error_text(await call(c, "memory_update", mem_id=1))
        assert "No memory with id 7" in error_text(await call(c, "memory_update", mem_id=7, text="y"))
        assert "must be one of" in error_text(await call(c, "memory_update", mem_id=1, memory_type="nope"))
        assert error_text(await call(c, "memory_update", mem_id=1, importance=1.5))
        assert error_text(await call(c, "memory_update", mem_id=1, text="  "))
        assert error_text(await call(c, "memory_update", mem_id=1, metadata={"a": 1}, metadata_mode="append"))


@amcp
async def test_delete_previews_then_confirms(fake):
    seed(fake, ["precious memory " * 40])
    async with Client(S.mcp) as c:
        preview = ok(await call(c, "memory_delete", mem_id=1))
        assert preview["deleted"] is False and preview["requires_confirmation"] and "confirm=true" in preview["message"]
        assert 1 in fake.rows and len(preview["memory"]["text"]) <= 300
        done = ok(await call(c, "memory_delete", mem_id=1, confirm=True))
        assert done["deleted"] is True and done["found"] and 1 not in fake.rows
        gone = ok(await call(c, "memory_delete", mem_id=1, confirm=True))
        assert gone["found"] is False and gone["deleted"] is False


# ------------------------------------------------------------------ goals, stats, datasets

@amcp
async def test_goal_tools(fake):
    async with Client(S.mcp) as c:
        created = ok(await call(c, "memory_goal_set", goal="Ship the release"))
        gid = created["goal"]["id"]
        assert gid == 1 and created["goal"]["goal"] == "Ship the release" and created["goal"]["progress"] == "started"
        ok(await call(c, "memory_goal_update", goal_id=gid, progress="tests green", status="done"))
        assert "Provide progress" in error_text(await call(c, "memory_goal_update", goal_id=gid))
        assert "No goal with id 99" in error_text(await call(c, "memory_goal_update", goal_id=99, status="done"))
        done = ok(await call(c, "memory_goals", status="done"))
        assert done["returned"] == 1 and done["goals"][0]["progress"] == "tests green"
        assert ok(await call(c, "memory_goals", status="active"))["returned"] == 0


@amcp
async def test_stats_include_server_health_and_tool_metrics(fake):
    seed(fake, ["a", "b"])
    async with Client(S.mcp) as c:
        await call(c, "memory_search", query="a")
        await call(c, "memory_search", query="  ")
        data = ok(await call(c, "memory_stats"))
    assert data["memory"]["memories"] == 2
    server = data["server"]
    assert server["controller_ready"] is True and server["limits"]["max_batch"] == 100 and server["transport"] == "stdio"
    search = server["tools"]["memory_search"]
    assert search["calls"] == 2 and search["errors"] == 1 and search["p50_ms"] is not None


@amcp
async def test_datasets_reads_the_registry(fake, tmp_path, monkeypatch):
    from cache.config import settings
    from retrieval.dataset_shards import attach
    from retrieval.dataset_shards.backend import shard_root
    monkeypatch.setattr(settings, "DB_PATH", str(tmp_path / "memory.db"))
    async with Client(S.mcp) as c:
        assert ok(await call(c, "memory_datasets"))["returned"] == 0
        attach.register_dataset(shard_root(tmp_path), {
            "dataset": "papers", "ledger_id": "papers:1", "dataset_id": "papers_1", "dimension": 4, "shard_size": 10,
            "source_fingerprint": "fp", "status": "complete", "total_records": 1234, "source_path": "/data/papers.jsonl"})
        data = ok(await call(c, "memory_datasets"))
    assert data["datasets"][0]["dataset"] == "papers" and data["datasets"][0]["records"] == 1234 and data["datasets"][0]["source"] == "papers.jsonl"
    assert "/data" not in json.dumps(data)                                           # no local path leaks


# ------------------------------------------------------------------ errors

@amcp
async def test_unexpected_failures_are_reported_without_internals(fake):
    fake.fail["recall"] = RuntimeError("secret internal detail /home/x/model.bin")
    async with Client(S.mcp) as c:
        text = error_text(await call(c, "memory_search", query="anything"))
    assert "internal error" in text and "ref " in text
    assert "secret internal detail" not in text and "/home/x" not in text and "Traceback" not in text


@amcp
async def test_controller_rejections_are_shown_as_is(fake):
    fake.fail["remember"] = ValueError("Text rejected by plugin: too spammy")
    async with Client(S.mcp) as c:
        assert "too spammy" in error_text(await call(c, "memory_store", text="buy now"))


@amcp
async def test_a_memory_system_that_cannot_start_gives_an_actionable_error_and_recovers(monkeypatch):
    monkeypatch.setattr(S, "_controller", None)
    monkeypatch.setattr(S, "_service_cache", None)
    monkeypatch.setenv("MEMORIA_MCP_WARMUP", "0")
    monkeypatch.setenv("MEMORIA_MCP_CONTROLLER_FACTORY", "_mcp_fake:build_broken")
    async with Client(S.mcp) as c:
        text = error_text(await call(c, "memory_stats"))
        assert "could not start" in text and "memoria-mcp --check" in text
        monkeypatch.setenv("MEMORIA_MCP_CONTROLLER_FACTORY", "_mcp_fake:build")      # fixed: the next call succeeds
        assert ok(await call(c, "memory_store", text="recovered"))["stored"]
    monkeypatch.setattr(S, "_controller", None)


# ------------------------------------------------------------------ concurrency

def test_readwrite_lock_allows_parallel_readers_and_excludes_writers():
    lock, events, gate = ReadWriteLock(), [], threading.Barrier(4)

    def reader():
        with lock.read():
            gate.wait(timeout=5)                         # all three readers are inside at once
            events.append("r")

    threads = [threading.Thread(target=reader) for _ in range(3)]
    [t.start() for t in threads]
    gate.wait(timeout=5)
    [t.join(timeout=5) for t in threads]
    assert events == ["r"] * 3
    with lock.write():
        blocked = threading.Event()
        t = threading.Thread(target=lambda: (lock.read().__enter__(), blocked.set()))
        t.start()
        time.sleep(0.05)
        assert not blocked.is_set()                      # a reader waits while a writer holds the lock
    t.join(timeout=2)


def test_a_waiting_writer_is_not_starved_by_new_readers():
    lock, order = ReadWriteLock(), []
    release = threading.Event()

    def first_reader():
        with lock.read():
            release.wait(timeout=5)

    r1 = threading.Thread(target=first_reader)
    r1.start()
    time.sleep(0.05)

    def writer():
        with lock.write():
            order.append("w")

    w = threading.Thread(target=writer)
    w.start()
    time.sleep(0.05)

    def late_reader():
        with lock.read():
            order.append("r")

    r2 = threading.Thread(target=late_reader)
    r2.start()
    time.sleep(0.05)
    release.set()
    for t in (r1, w, r2):
        t.join(timeout=5)
    assert order == ["w", "r"]                           # the writer that was already waiting goes before the later reader


@amcp
async def test_searches_overlap_but_writes_never_overlap_anything(fake):
    fake.delay = 0.05
    seed(fake, ["shared topic words"] * 3)
    async with Client(S.mcp) as c:
        calls = [call(c, "memory_search", query="topic") for _ in range(6)]
        calls += [call(c, "memory_store", text=f"new fact {i}") for i in range(4)]
        calls += [call(c, "memory_delete", mem_id=1, confirm=True)]
        results = await asyncio.gather(*calls)
    assert all(not r.is_error for r in results)
    assert fake.overlap_violations == 0                  # no write ran alongside a read or another write
    assert fake.max_readers >= 2                         # reads genuinely ran in parallel


def test_first_use_initialises_the_memory_system_exactly_once(monkeypatch):
    built = []

    def slow_factory():
        built.append(1)
        time.sleep(0.15)
        return F.FakeController()

    monkeypatch.setattr(S, "_controller", None)
    monkeypatch.setattr(S, "_build_controller", slow_factory)
    results = []
    threads = [threading.Thread(target=lambda: results.append(S._get_controller())) for _ in range(8)]
    [t.start() for t in threads]
    [t.join(timeout=5) for t in threads]
    assert len(built) == 1 and len({id(r) for r in results}) == 1
    monkeypatch.setattr(S, "_controller", None)


# ------------------------------------------------------------------ configuration

def test_limits_from_the_environment_are_validated_not_silently_ignored(monkeypatch, capsys):
    monkeypatch.setenv("MEMORIA_MCP_MAX_BATCH", "250")
    monkeypatch.setenv("MEMORIA_MCP_MAX_TEXT_CHARS", "banana")
    monkeypatch.setenv("MEMORIA_MCP_MAX_RESPONSE_CHARS", "5")
    limits = Limits.from_env()
    err = capsys.readouterr().err
    assert limits.max_batch == 250 and limits.max_text_chars == Limits().max_text_chars and limits.max_response_chars == 1000
    assert "MEMORIA_MCP_MAX_TEXT_CHARS" in err and "MEMORIA_MCP_MAX_RESPONSE_CHARS" in err


def test_metrics_percentiles():
    m = ToolMetrics()
    for i in range(100):
        m.record("t", i / 1000.0, ok=i % 10 != 0)
    snap = m.snapshot()["tools"]["t"]
    assert snap["calls"] == 100 and snap["errors"] == 10 and 45 <= snap["p50_ms"] <= 55 and snap["p95_ms"] >= 90


# ------------------------------------------------------------------ fuzzing: nothing hostile may cause an internal error

def _hostile_text(rng):
    pieces = ["plain ascii", "ünïcödé", "日本語のテキスト", "עברית ‏RTL‎", "emoji 😀🔥", "tab\there", "newline\nhere", "\x1f\x07 controls",
              "quote\"s and 'apostrophes'", "<script>alert(1)</script>", "{\"json\": [1, 2]}", "a" * rng.choice([1, 50, 3000, 25000]),
              "   ", "", "null", "'; DROP TABLE memories; --", "\\u0000", "%s %d {0}"]
    return "".join(rng.choice(pieces) for _ in range(rng.randint(1, 4)))


def _hostile_metadata(rng):
    options = [None, {}, {"k": "v"}, {"nested": {"a": [1, 2, {"b": None}]}}, {"big": "x" * rng.choice([10, 9000])},
               {"num": 1e308, "neg": -1, "bool": True}, {"": "empty key"}, {"unicode": "😀"}, {"list": list(range(500))}]
    return rng.choice(options)


@amcp
async def test_fuzzed_calls_never_cause_an_internal_error(fake):
    import random
    rng = random.Random(20261213)
    seed(fake, ["alpha beta", "gamma delta", "epsilon"])
    internal, calls = [], 0
    async with Client(S.mcp) as c:
        for _ in range(400):
            choice = rng.choice(["search", "store", "store_many", "fetch", "fetch_many", "update", "delete", "recent", "goal_set", "goal_update"])
            mem = rng.choice([0, 1, 2, 3, 99, 10 ** 9])
            args = {
                "search": lambda: {"query": _hostile_text(rng), "limit": rng.randint(1, 50), "memory_type": rng.choice([None, "code", "nonsense"]),
                                   "min_score": rng.choice([None, 0.0, 0.5, 5.0, -1.0]), "max_chars_per_memory": rng.choice([80, 300, 20000])},
                "store": lambda: {"text": _hostile_text(rng), "metadata": _hostile_metadata(rng), "skip_if_duplicate": rng.random() < 0.5},
                "store_many": lambda: {"texts": [_hostile_text(rng) for _ in range(rng.choice([1, 3, 120]))]},
                "fetch": lambda: {"mem_id": mem},
                "fetch_many": lambda: {"ids": [rng.choice([0, 1, 2, 3, 99, -4]) for _ in range(rng.choice([1, 5, 60]))]},
                "update": lambda: {"mem_id": mem, "text": rng.choice([None, _hostile_text(rng)]), "metadata": _hostile_metadata(rng),
                                   "importance": rng.choice([None, 0.3, 2.0, -1.0]), "memory_type": rng.choice([None, "code", "zzz"]),
                                   "metadata_mode": rng.choice(["merge", "replace", "append"])},
                "delete": lambda: {"mem_id": mem, "confirm": rng.random() < 0.5},
                "recent": lambda: {"limit": rng.randint(1, 50), "memory_type": rng.choice([None, "episodic", "bad"])},
                "goal_set": lambda: {"goal": _hostile_text(rng), "progress": _hostile_text(rng)},
                "goal_update": lambda: {"goal_id": rng.choice([0, 1, 7]), "progress": rng.choice([None, "x"]), "status": rng.choice([None, "done"])},
            }[choice]()
            tool = {"fetch": "memory_fetch", "fetch_many": "memory_fetch_many", "recent": "memory_recent"}.get(choice, f"memory_{choice}")
            result = await c.call_tool(tool, args)
            calls += 1
            text = " ".join(x.text for x in result.content)
            if "internal error" in text or "Traceback" in text:
                internal.append((tool, args, text[:200]))
        assert not (await c.call_tool("memory_stats", {})).is_error                # the session is still healthy
    assert calls == 400 and not internal, internal[:3]


@amcp
async def test_server_overhead_per_call_is_small(fake):
    """The MCP layer (validation, compaction, locking, serialisation) must be negligible next to retrieval itself."""
    seed(fake, [f"overhead check fact {i}" for i in range(40)])
    async with Client(S.mcp) as c:
        for _ in range(20):                                                       # warm up
            await call(c, "memory_search", query="overhead")
        samples = []
        for _ in range(100):
            started = time.perf_counter()
            await call(c, "memory_search", query="overhead")
            samples.append(time.perf_counter() - started)
    samples.sort()
    assert samples[len(samples) // 2] < 0.02, f"p50 {samples[len(samples) // 2] * 1000:.1f} ms"
