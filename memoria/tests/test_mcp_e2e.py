"""The MCP server as a real process: stdio protocol with a noisy memory system, CLI modes, HTTP transport."""
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from mcp import Client, StdioServerParameters

REPO = Path(__file__).resolve().parent.parent
ENV = {**os.environ, "PYTHONPATH": f"{REPO}{os.pathsep}{REPO / 'tests'}"}


def server_params(factory, *extra):
    return StdioServerParameters(command=sys.executable, args=["-m", "memoria_mcp.server", *extra], cwd=str(REPO),
                                 env={**ENV, "MEMORIA_MCP_CONTROLLER_FACTORY": factory})


def run_cli(*args, factory=None, timeout=60):
    env = dict(ENV)
    if factory:
        env["MEMORIA_MCP_CONTROLLER_FACTORY"] = factory
    return subprocess.run([sys.executable, "-m", "memoria_mcp.server", *args], capture_output=True, text=True, env=env,
                          cwd=REPO, timeout=timeout)


def test_a_real_stdio_session_survives_a_memory_system_that_prints_to_stdout():
    """Memoria and its libraries print to stdout; on a stdio MCP server that must never reach the protocol stream."""
    async def session():
        async with asyncio.timeout(60):
            async with Client(server_params("_mcp_fake:build_noisy")) as client:
                first = await client.call_tool("memory_search", {"query": "dark mode"})
                stored = await client.call_tool("memory_store", {"text": "second fact about tea"})
                second = await client.call_tool("memory_search", {"query": "tea"})
                return first, stored, second
    first, stored, second = asyncio.run(session())
    assert not first.is_error and first.structured_content["results"][0]["text"].startswith("The user prefers dark mode")
    assert stored.structured_content["stored"] is True
    assert second.structured_content["returned"] == 1


def test_a_broken_memory_system_does_not_prevent_the_server_from_starting():
    async def session():
        async with asyncio.timeout(60):
            async with Client(server_params("_mcp_fake:build_broken")) as client:
                tools = await client.list_tools()
                failed = await client.call_tool("memory_stats", {})
                return len(tools.tools), failed
    count, failed = asyncio.run(session())
    assert count >= 13 and failed.is_error
    text = " ".join(c.text for c in failed.content)
    assert "could not start" in text and "--check" in text and "/secret/path" not in text.split("(", 1)[0]


def test_list_tools_cli_needs_no_memory_system():
    result = run_cli("--list-tools", factory="_mcp_fake:build_broken")
    assert result.returncode == 0, result.stderr
    names = {t["name"] for t in json.loads(result.stdout)}
    assert {"memory_search", "memory_store", "memory_delete", "memory_recent", "memory_stats"} <= names


def test_check_reports_success_and_failure_with_exit_codes():
    good = run_cli("--check", factory="_mcp_fake:build")
    report = json.loads(good.stdout)
    assert good.returncode == 0 and report["ok"] and report["search_smoke_test"] == "ok" and "memory_search" in report["tools"]
    bad = run_cli("--check", factory="_mcp_fake:build_broken")
    report = json.loads(bad.stdout)
    assert bad.returncode == 1 and not report["ok"] and "model file missing" in report["error"]


def test_version_flag():
    result = run_cli("--version")
    assert result.returncode == 0 and result.stdout.startswith("memoria-mcp ")


def test_http_refuses_to_listen_beyond_loopback_without_an_explicit_opt_in():
    result = run_cli("--transport", "streamable-http", "--host", "0.0.0.0", "--port", "8799", factory="_mcp_fake:build")
    assert result.returncode == 2 and "no authentication" in result.stderr and "--allow-remote" in result.stderr


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_streamable_http_transport_serves_tools_on_localhost():
    port = free_port()
    proc = subprocess.Popen([sys.executable, "-m", "memoria_mcp.server", "--transport", "streamable-http", "--port", str(port)],
                            env={**ENV, "MEMORIA_MCP_CONTROLLER_FACTORY": "_mcp_fake:build_noisy"}, cwd=REPO,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.time() + 40
        while time.time() < deadline:
            with socket.socket() as s:
                s.settimeout(0.3)
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            if proc.poll() is not None:
                pytest.fail(f"server exited early: {proc.stderr.read()[-800:]}")
            time.sleep(0.2)
        else:
            pytest.fail("HTTP server did not start")

        async def session():
            async with asyncio.timeout(40):
                async with Client(f"http://127.0.0.1:{port}/mcp") as client:
                    result = await client.call_tool("memory_search", {"query": "dark mode"})
                    stats = await client.call_tool("memory_stats", {})
                    return result, stats
        result, stats = asyncio.run(session())
        assert not result.is_error and result.structured_content["returned"] == 1
        assert stats.structured_content["server"]["transport"] == "streamable-http"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
