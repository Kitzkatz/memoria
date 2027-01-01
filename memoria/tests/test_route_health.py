"""Every endpoint must answer: these three were broken for all input or returned 500 for bad input."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from shared import http_guard
from shared.memory_interface import MemoryInterface


class _Controller:
    def chat(self, prompt, top_n=None, template=None, template_vars=None):
        return f"reply to {prompt}"


@pytest.mark.parametrize("auto_store", [None, False, True])
def test_chat_accepts_the_arguments_cli_and_gui_pass(auto_store, recwarn):
    interface = MemoryInterface.__new__(MemoryInterface)
    interface.controller = _Controller()
    assert interface.chat("hi", auto_store=auto_store) == "reply to hi"
    assert any("not implemented" in str(w.message) for w in recwarn) is bool(auto_store)


def test_reflect_says_not_implemented(monkeypatch):
    # The route module builds the real controller on import; a stand-in keeps this test small.
    import sys
    import types

    stub_module = types.ModuleType("memory.controller_instance")
    stub_module.controller = None
    monkeypatch.setitem(sys.modules, "memory.controller_instance", stub_module)
    monkeypatch.delitem(sys.modules, "routes.memory", raising=False)
    import routes.memory as memory

    class _Stub:
        def reflect(self):
            raise AttributeError("reflect")

    monkeypatch.setattr(memory, "mc", _Stub())
    app = FastAPI()
    app.include_router(memory.router)
    assert TestClient(app).post("/memory/reflect").status_code == 501
    sys.modules.pop("routes.memory", None)          # never leave the stubbed module for later tests


@pytest.mark.parametrize("body", [b"{bad", b"7", b'"text"'])
def test_malformed_bodies_are_a_client_error(body):
    app = FastAPI()
    http_guard.install(app)
    app.add_api_route("/x", lambda: {}, methods=["POST"])
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    assert client.post("/x", content=body).status_code == 400
    assert client.post("/x", json={"a": 1}).status_code == 200
    assert client.post("/x").status_code == 200


def test_gui_page_never_inserts_server_text_as_markup():
    """The chat reply can echo stored memory text, so nothing from the server reaches innerHTML raw."""
    import re
    from pathlib import Path

    page = (Path(__file__).parents[1] / "templates" / "index.html").read_text(encoding="utf-8")
    sinks = re.findall(r"\.innerHTML\s*=\s*(`[^`]*`|[^;\n]*);", page)
    assert len(sinks) > 10
    for sink in sinks:
        bare = re.sub(r"escapeHtml\([^()]*(\([^()]*\))?[^()]*\)", "", sink)
        assert not re.search(r"(data\.(error|response|message|results\[)|err\.message|r\.(text|memory_type))", bare), sink


@pytest.mark.parametrize("failure", ["refused", "timeout"])
def test_llm_failures_are_reported_and_still_return_empty(monkeypatch, failure):
    import requests

    from core import llm_adapter

    def post(*args, **kwargs):
        raise requests.exceptions.ConnectionError("no") if failure == "refused" else requests.exceptions.Timeout()

    reported = []
    monkeypatch.setattr(llm_adapter.requests, "post", post)
    monkeypatch.setattr(llm_adapter, "warn", lambda message, **kw: reported.append(message))
    llm_adapter.reset_failure_state()
    for _ in range(50):
        assert llm_adapter.LLMAdapter().chat("hi") == ""
    assert len(reported) == 1 and "LLM request to http" in reported[0]
    llm_adapter.reset_failure_state()


def test_an_unreachable_llm_is_left_alone_then_retried(monkeypatch):
    import requests

    from core import llm_adapter

    calls, reported, clock = [], [], [1000.0]

    class Reply:
        status_code = 200
        text = ""

        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "back"}

    def post(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise requests.exceptions.ConnectionError("HTTPConnectionPool: Max retries exceeded")
        return Reply()

    monkeypatch.setattr(llm_adapter.requests, "post", post)
    monkeypatch.setattr(llm_adapter.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(llm_adapter, "warn", lambda message, **kw: reported.append(message))
    llm_adapter.reset_failure_state()
    adapter = llm_adapter.LLMAdapter()
    assert [adapter.chat("a"), adapter.chat("b")] == ["", ""] and len(calls) == 1
    clock[0] += llm_adapter.RETRY_AFTER_SECONDS + 1
    assert adapter.chat("c") == "back" and len(calls) == 2            # a server started later is picked up
    assert len(reported) == 1 and "Max retries" not in reported[0]
    llm_adapter.reset_failure_state()


@pytest.mark.parametrize("length", ["-1", "abc"])
def test_coordinator_rejects_a_bad_content_length_at_once(length):
    import http.client

    from distributed.coordinator import Coordinator, CoordinatorServer

    server = CoordinatorServer(Coordinator(), port=0).start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.httpd.server_address[1], timeout=5)
        conn.putrequest("POST", "/v1/register")
        conn.putheader("Content-Length", length)
        conn.endheaders()
        assert conn.getresponse().status == 400
        conn.close()
    finally:
        server.stop()
