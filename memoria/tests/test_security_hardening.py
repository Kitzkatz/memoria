"""Attack paths against every Memoria server, each of which must be refused.

Nothing here touches real data: memory objects are fakes and files live in ``tmp_path``.
"""
from __future__ import annotations

import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import app as api_module
import cli
import gui
import main as main_module
import routes.maintenance as maintenance_routes
from hub.server import HubApp, serve
from ingestion.code_worker import CodeWorker
from shared import http_guard, ingest_paths, net_security

ROOT = Path(__file__).resolve().parents[1]
KEY = "test-key-" + "x" * 32
LOCAL = "http://127.0.0.1:8000"
LAN = "http://192.0.2.10:8000"          # TEST-NET address: the request "arrived" on a non-loopback interface
APPS = {"api": api_module.app, "gui": gui.app}


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in ("MEMORIA_API_KEY", "MEMORIA_ALLOWED_HOSTS", "MEMORIA_INGEST_ROOTS", "MEMORIA_GUI_HOST",
                 "MEMORIA_HUB_TOKEN"):
        monkeypatch.delenv(name, raising=False)


def client(app, base=LOCAL):
    return TestClient(app, base_url=base)       # no lifespan: the real memory engine is never started here


def endpoints(app):
    """Every (method, concrete path) the application serves, including ones added after these tests."""
    paths = app.openapi()["paths"]
    found = {(method.upper(), path) for path, operations in paths.items() for method in operations}
    found |= {("GET", p) for p in ("/docs", "/redoc", "/openapi.json")}
    return sorted((m, p.replace("{", "").replace("}", "")) for m, p in found)


class Untouchable:
    """Fails loudly if a refused request reaches the memory system."""

    def __getattr__(self, name):
        raise AssertionError(f"a refused request reached memory.{name}")


@pytest.fixture
def sealed(monkeypatch):
    monkeypatch.setattr(gui, "memory", Untouchable())
    for name in ("memory", "chat", "debug", "maintenance", "benchmark"):
        module = sys.modules[f"routes.{name}"]
        if hasattr(module, "mc"):
            monkeypatch.setattr(module, "mc", Untouchable())


# ---- bind defaults and startup refusal --------------------------------------------------------------

@pytest.fixture
def started(monkeypatch):
    calls = []
    record = lambda *args, **kwargs: calls.append(kwargs)
    monkeypatch.setattr(main_module.uvicorn, "run", record)
    monkeypatch.setattr(gui.uvicorn, "run", record)
    monkeypatch.setattr(cli.uvicorn, "run", record)
    monkeypatch.setattr(cli, "MemoryInterface", lambda: None)
    monkeypatch.setenv("MEMORY_DAEMON_CONFIG", "")           # `serve` sets it; restored afterwards
    monkeypatch.delenv("MEMORY_DAEMON_CONFIG")
    return calls


def launch(entry, monkeypatch, *args):
    if entry == "gui":
        return gui.main(list(args))
    argv = ["main.py", *args] if entry == "main" else ["memory", "serve", *args]
    monkeypatch.setattr(sys, "argv", argv)
    return main_module.main() if entry == "main" else cli.main()


@pytest.mark.parametrize("entry", ["main", "cli", "gui"])
def test_every_launcher_defaults_to_loopback(entry, started, monkeypatch):
    launch(entry, monkeypatch)
    assert started[0]["host"] == "127.0.0.1"


@pytest.mark.parametrize("entry", ["main", "cli", "gui"])
@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.0.2.10", "", "memoria.example"])
@pytest.mark.parametrize("key", [None, "", "short", "with spaces " * 3])
def test_remote_bind_without_a_valid_token_refuses_to_start(entry, host, key, started, monkeypatch):
    if key is not None:
        monkeypatch.setenv("MEMORIA_API_KEY", key)
    with pytest.raises(SystemExit) as refusal:
        launch(entry, monkeypatch, "--host", host)
    assert not started
    assert "Refusing to bind" in str(refusal.value)
    if key:
        assert key not in str(refusal.value)


@pytest.mark.parametrize("entry", ["main", "cli", "gui"])
def test_remote_bind_with_a_token_starts(entry, started, monkeypatch):
    monkeypatch.setenv("MEMORIA_API_KEY", KEY)
    launch(entry, monkeypatch, "--host", "0.0.0.0")
    assert started[0]["host"] == "0.0.0.0"


@pytest.mark.parametrize("entry", ["main", "cli", "gui"])
@pytest.mark.parametrize("host", ["::1", "[::1]", "localhost", "127.0.0.2"])
def test_other_loopback_spellings_need_no_token(entry, host, started, monkeypatch):
    launch(entry, monkeypatch, "--host", host)
    assert started[0]["host"] == host.strip("[]")


def test_gui_host_environment_variable_cannot_bypass_the_check(started, monkeypatch):
    monkeypatch.setenv("MEMORIA_GUI_HOST", "0.0.0.0")
    with pytest.raises(SystemExit):
        gui.main([])
    assert not started


@pytest.mark.parametrize("argv, environ", [
    (["/usr/bin/uvicorn", "app:app", "--host", "0.0.0.0"], {}),
    (["/usr/bin/uvicorn", "gui:app", "--host=0.0.0.0"], {}),
    (["/x/site-packages/uvicorn/__main__.py", "gui:app", "--host", "::"], {}),
    (["/usr/bin/uvicorn", "app:app"], {"UVICORN_HOST": "0.0.0.0"}),
    (["/usr/bin/gunicorn", "-b", "0.0.0.0:8000", "app:app"], {}),
])
def test_third_party_runners_are_checked(argv, environ, monkeypatch):
    monkeypatch.setattr(sys, "argv", argv)
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit):
        http_guard.install(FastAPI())
    monkeypatch.setenv("MEMORIA_API_KEY", KEY)
    http_guard.install(FastAPI())


@pytest.mark.parametrize("module", ["app:app", "gui:app"])
def test_uvicorn_command_line_cannot_expose_the_real_apps(module, tmp_path):
    env = {**os.environ, "MEMORY_DB_PATH": str(tmp_path / "t.db"), "MEMORY_VECTOR_INDEX_PATH": str(tmp_path / "t.index"),
           "MEMORY_CACHE_PATH": str(tmp_path / "t.pkl")}
    env.pop("MEMORIA_API_KEY", None)
    done = subprocess.run([sys.executable, "-m", "uvicorn", module, "--host", "0.0.0.0", "--port", "0"],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=150)
    assert done.returncode != 0 and "Refusing to bind" in done.stderr


# ---- authentication on every endpoint ---------------------------------------------------------------

@pytest.mark.parametrize("name", APPS)
def test_remote_requests_need_the_token_on_every_endpoint(name, monkeypatch, sealed):
    monkeypatch.setenv("MEMORIA_API_KEY", KEY)
    remote = client(APPS[name], LAN)
    found = endpoints(APPS[name])
    assert len(found) > 10
    for method, path in found:
        if (method, path) == ("GET", "/"):
            continue                                 # the static page, which asks for the key
        for headers in ({}, {"X-API-Key": "wrong"}, {"Authorization": "Bearer wrong"}):
            response = remote.request(method, path, headers=headers)
            assert response.status_code == 401, (method, path, headers, response.status_code)
        assert KEY not in response.text
        assert remote.request(method, f"{path}?api_key={KEY}&token={KEY}").status_code == 401, path


@pytest.mark.parametrize("name", APPS)
def test_remote_requests_are_disabled_when_no_token_is_configured(name, sealed):
    remote = client(APPS[name], LAN)
    for method, path in endpoints(APPS[name]) + [("GET", "/")]:
        assert remote.request(method, path).status_code == 403, (method, path)


@pytest.mark.parametrize("name", APPS)
@pytest.mark.parametrize("headers", [{"X-API-Key": KEY}, {"Authorization": f"Bearer {KEY}"}])
def test_the_token_opens_remote_access(name, headers, monkeypatch):
    monkeypatch.setenv("MEMORIA_API_KEY", KEY)
    assert client(APPS[name], LAN).get("/openapi.json", headers=headers).status_code == 200


@pytest.mark.parametrize("name", APPS)
def test_local_use_with_a_key_keeps_health_and_page_open_only(name, monkeypatch, sealed):
    monkeypatch.setenv("MEMORIA_API_KEY", KEY)
    public = {"/", "/health", "/docs", "/redoc", "/openapi.json"}
    for method, path in endpoints(APPS[name]):
        if method == "GET" and path in public:
            continue
        assert client(APPS[name]).request(method, path).status_code == 401, (method, path)


@pytest.mark.parametrize("name", APPS)
def test_a_proxied_request_counts_as_remote(name, sealed):
    response = client(APPS[name]).get("/health", headers={"X-Forwarded-For": "203.0.113.9"})
    assert response.status_code == 403


def test_a_route_added_later_is_protected_too(monkeypatch):
    app = FastAPI()
    app.add_api_route("/new", lambda: {"ok": 1})
    http_guard.install(app)
    monkeypatch.setenv("MEMORIA_API_KEY", KEY)
    assert client(app).get("/new").status_code == 401
    assert client(app).get("/new", headers={"X-API-Key": KEY}).status_code == 200


def test_a_key_put_in_a_url_is_kept_out_of_the_access_log(monkeypatch, caplog):
    monkeypatch.setenv("MEMORIA_API_KEY", KEY)
    http_guard.install(FastAPI())
    with caplog.at_level("INFO", logger="uvicorn.access"):
        logging.getLogger("uvicorn.access").info('%s - "%s %s HTTP/%s" %d', "c", "GET", f"/x?token={KEY}", "1.1", 401)
    assert "token=***" in caplog.text and KEY not in caplog.text


# ---- Host, Origin, content type ---------------------------------------------------------------------

@pytest.mark.parametrize("name", APPS)
@pytest.mark.parametrize("host", [
    "evil.example", "evil.example:8000", "127.0.0.1.evil.example", "localhost.evil.example", "evil.local",
    "rebind", "192.168.1.20:8000", "127.0.0.1@evil.example", "evil.example@127.0.0.1", "127.0.0.1/x", "",
])
def test_unexpected_hosts_are_rejected_even_with_the_token(name, host, monkeypatch, sealed):
    monkeypatch.setenv("MEMORIA_API_KEY", KEY)
    response = client(APPS[name]).get("/health", headers={"Host": host, "X-API-Key": KEY})
    assert response.status_code == 403


@pytest.mark.parametrize("name", APPS)
@pytest.mark.parametrize("origin", [
    "https://evil.example", "null", "http://127.0.0.1:9999", "http://localhost:8000", "https://127.0.0.1:8000",
    "http://127.0.0.1", "http://127.0.0.1:8000.evil.example", "file://", "",
])
@pytest.mark.parametrize("method", ["GET", "POST", "OPTIONS"])
def test_cross_origin_requests_are_rejected(name, origin, method, sealed):
    response = client(APPS[name]).request(method, "/health", headers={"Origin": origin})
    assert response.status_code == 403


@pytest.mark.parametrize("name", APPS)
def test_same_origin_and_non_browser_requests_work(name):
    for headers in ({}, {"Origin": LOCAL}):
        assert client(APPS[name]).get("/openapi.json", headers=headers).status_code == 200
    local6 = {"Host": "[::1]:8000", "Origin": "http://[::1]:8000"}
    assert client(APPS[name]).get("/openapi.json", headers=local6).status_code == 200


def test_listing_a_host_does_not_authorise_other_origins(monkeypatch):
    monkeypatch.setenv("MEMORIA_ALLOWED_HOSTS", "127.0.0.1,localhost")
    response = client(gui.app).get("/openapi.json", headers={"Origin": "http://localhost:3000"})
    assert response.status_code == 403


def test_cors_wildcard_is_not_an_allowed_origin(monkeypatch):
    monkeypatch.setattr(http_guard.settings, "ENABLE_CORS", True)
    monkeypatch.setattr(http_guard.settings, "CORS_ORIGINS", ["*", "http://app.example"])
    assert client(gui.app).get("/openapi.json", headers={"Origin": "http://evil.example"}).status_code == 403
    assert client(gui.app).get("/openapi.json", headers={"Origin": "http://app.example"}).status_code == 200


GUI_JSON_ROUTES = sorted(p for m, p in endpoints(gui.app) if m == "POST")


@pytest.mark.parametrize("path", GUI_JSON_ROUTES)
@pytest.mark.parametrize("content_type", [
    "text/plain", "application/x-www-form-urlencoded", "multipart/form-data; boundary=x", "application/xml", None,
])
def test_gui_json_routes_reject_other_content_types(path, content_type, sealed):
    headers = {"Content-Type": content_type} if content_type else {}
    body = json.dumps({"query": "q", "text": "t", "directory": "/", "filepath": "/etc/passwd", "skip": True})
    assert client(gui.app).post(path, content=body, headers=headers).status_code == 415


@pytest.mark.parametrize("headers", [
    {"Origin": "https://evil.example"}, {"Origin": "null"}, {"Origin": "http://localhost:9999"},
    {"Host": "evil.example", "Origin": "http://evil.example"},
    {"Content-Type": "application/x-www-form-urlencoded"}, {"Content-Type": "text/plain"},
])
def test_reset_index_cannot_be_triggered_from_a_web_page(headers, monkeypatch):
    calls = []

    class Store:
        def reset(self):
            calls.append("reset")

        def save(self):
            pass

        def count(self):
            return 0

    monkeypatch.setattr(maintenance_routes, "mc", type("C", (), {"system": type("S", (), {"vector_store": Store()})})())
    assert client(api_module.app).post("/maintenance/reset_index", headers=headers).status_code in (403, 415)
    assert client(api_module.app, LAN).post("/maintenance/reset_index").status_code == 403
    assert calls == []
    assert client(api_module.app).post("/maintenance/reset_index").status_code == 200      # local client still works
    assert calls == ["reset"]


# ---- ingestion boundaries ---------------------------------------------------------------------------

class Recorder:
    def __init__(self):
        self.paths = []

    def ingest_code(self, directory, max_files=1000):
        self.paths.append(directory)
        return {"files_processed": 1, "symbols_ingested": 1}

    def ingest_pdf(self, filepath, max_pages=100):
        self.paths.append(filepath)
        return 1


@pytest.fixture
def disk(tmp_path):
    allowed, outside = tmp_path / "allowed", tmp_path / "outside"
    (allowed / "code").mkdir(parents=True)
    (outside / "code").mkdir(parents=True)
    (tmp_path / "allowed-sibling").mkdir()
    (allowed / "code" / "ok.py").write_text("def ok():\n    pass\n")
    (allowed / "ok.pdf").write_bytes(b"%PDF-1.4")
    (outside / "code" / "secret.py").write_text("def secret_token():\n    pass\n")
    (outside / "secret.pdf").write_bytes(b"%PDF-1.4")
    (allowed / "dir-link").symlink_to(outside / "code", target_is_directory=True)
    (allowed / "file-link.pdf").symlink_to(outside / "secret.pdf")
    return allowed, outside


@pytest.fixture
def recorder(monkeypatch):
    memory = Recorder()
    monkeypatch.setattr(gui, "memory", memory)
    return memory


def ingest(route, path):
    key = "directory" if route == "/ingest_code" else "filepath"
    return client(gui.app).post(route, json={key: str(path)})


@pytest.mark.parametrize("route", ["/ingest_code", "/ingest_pdf"])
def test_nothing_is_authorised_by_default(route, disk, recorder, monkeypatch):
    allowed, _ = disk
    monkeypatch.chdir(allowed)                       # the working directory is not implicitly allowed
    target = "code" if route == "/ingest_code" else "ok.pdf"
    assert ingest(route, target).status_code == 403
    assert ingest(route, allowed / target).status_code == 403
    assert recorder.paths == []


@pytest.mark.parametrize("route, attack", [
    ("/ingest_code", "{outside}/code"), ("/ingest_code", "{allowed}/../outside/code"),
    ("/ingest_code", "{allowed}/dir-link"), ("/ingest_code", "{allowed}-sibling"), ("/ingest_code", "/"),
    ("/ingest_code", "{outside}/nothing"), ("/ingest_code", "{allowed}/ok.pdf"), ("/ingest_code", "{allowed}\0x"),
    ("/ingest_pdf", "{outside}/secret.pdf"), ("/ingest_pdf", "{allowed}/../outside/secret.pdf"),
    ("/ingest_pdf", "{allowed}/file-link.pdf"), ("/ingest_pdf", "{allowed}/dir-link/secret.py"),
    ("/ingest_pdf", "/etc/passwd"), ("/ingest_pdf", "{outside}/nothing.pdf"), ("/ingest_pdf", "{allowed}/code"),
])
def test_unauthorised_paths_are_rejected_with_one_generic_answer(route, attack, disk, recorder, monkeypatch):
    allowed, outside = disk
    monkeypatch.setenv("MEMORIA_INGEST_ROOTS", str(allowed))
    path = attack.format(allowed=allowed, outside=outside)
    response = ingest(route, path)
    assert response.status_code == 403
    assert recorder.paths == []
    assert response.json() == ingest(route, "/somewhere/else").json()      # says nothing about this path
    assert str(outside) not in response.text


@pytest.mark.parametrize("route, target", [("/ingest_code", "code"), ("/ingest_pdf", "ok.pdf")])
def test_authorised_ingestion_still_works(route, target, disk, recorder, monkeypatch):
    allowed, outside = disk
    monkeypatch.setenv("MEMORIA_INGEST_ROOTS", os.pathsep.join([str(outside / "none"), str(allowed)]))
    assert ingest(route, allowed / target).status_code == 200
    assert recorder.paths == [os.path.realpath(allowed / target)]


def test_relative_roots_are_ignored(disk, monkeypatch):
    allowed, _ = disk
    monkeypatch.chdir(allowed)
    monkeypatch.setenv("MEMORIA_INGEST_ROOTS", os.pathsep.join([".", "code"]))
    assert ingest_paths.ingest_roots() == []


def test_links_inside_a_code_tree_cannot_pull_in_outside_files(disk):
    allowed, outside = disk
    (allowed / "code" / "leak.py").symlink_to(outside / "code" / "secret.py")
    (allowed / "code" / "alias.py").symlink_to(allowed / "code" / "ok.py")          # stays inside: allowed
    stored = []
    memory = type("M", (), {"store": lambda self, text, **kw: stored.append((text, kw["metadata"]["source_file"]))})()
    result = CodeWorker(memory).ingest_codebase(str(allowed / "code"))
    assert result["files_processed"] == 2
    assert not any("secret" in text or "leak" in source for text, source in stored)


# ---- Hub --------------------------------------------------------------------------------------------

def hub(tmp_path, roots, token=None, environ=None):
    return HubApp(ROOT, home=tmp_path / "home", roots=roots, token=token,
                  user_config_path=tmp_path / "none.toml", environ=environ or {})


def ask(app, method, path, body=None, headers=None, **addresses):
    head = {"Host": "127.0.0.1:5100", "X-Hub-Request": "1", "Content-Type": "application/json", **(headers or {})}
    raw = b"" if body is None else json.dumps(body).encode()
    response = app.handle(method, path, head, raw, **addresses)
    return response.status, response.body.decode("utf-8", "replace")


@pytest.mark.parametrize("headers, status", [
    ({"Origin": "https://evil.example"}, 403), ({"Origin": "http://127.0.0.1:9999"}, 403),
    ({"Origin": "null"}, 403), ({"Host": "evil.example"}, 403), ({"Content-Type": "text/plain"}, 415),
    ({"Origin": "http://127.0.0.1:5100"}, 200), ({}, 200),
])
def test_hub_browser_protections(tmp_path, headers, status):
    assert ask(hub(tmp_path, [tmp_path]), "POST", "/api/config/snippet", {}, headers)[0] == status


def test_hub_remote_access_needs_a_strong_token(tmp_path):
    lan = {"headers": {"Host": "192.0.2.10:5100"}, "local": "192.0.2.10", "peer": "192.0.2.11"}
    assert ask(hub(tmp_path, [tmp_path]), "GET", "/api/meta", **lan)[0] == 403
    assert ask(hub(tmp_path, [tmp_path], token="short"), "GET", "/api/meta", **lan)[0] == 403
    secured = hub(tmp_path, [tmp_path], token=KEY)
    assert ask(secured, "GET", "/api/meta", **lan)[0] == 401
    assert ask(secured, "GET", f"/api/meta?token={KEY}", **lan)[0] == 401
    lan["headers"]["X-Hub-Token"] = KEY
    assert ask(secured, "GET", "/api/meta", **lan)[0] == 200
    for bad in (None, "short"):
        with pytest.raises(SystemExit) as refusal:
            serve(hub(tmp_path, [tmp_path], token=bad), "0.0.0.0", 0)
        assert "short" not in str(refusal.value).replace("shorter", "")


@pytest.mark.parametrize("request_body", [
    ("/api/preview", {"adapter": "massingest", "values": {"source": "{outside}/code"}}),
    ("/api/jobs", {"adapter": "massingest", "values": {"source": "{outside}/code"}}),
    ("/api/export", {"adapter": "massingest", "values": {"source": "{outside}/nothing"}}),
    ("/api/jobs", {"adapter": "massingest", "values": {"source": "{allowed}/dir-link"}}),
    ("/api/jobs", {"adapter": "massingest", "values": {"source": "{allowed}"}}),       # holds links leading out
    ("/api/jobs", {"adapter": "massingest", "values": {"source": "{allowed}/code", "cache_dir": "{outside}"}}),
    ("/api/jobs", {"adapter": "massingest", "values": {"source": "--config=/etc/passwd"}}),
    ("/api/shards/status", {"source": "{outside}/code"}),
    ("/api/shards/cleanup", {"source": "{allowed}/code", "cache_dir": "{outside}"}),
    ("/api/shards/consolidate", {"source": "/etc"}),
    ("/api/shards/clamp", {"source": "{outside}/code"}),
])
def test_hub_jobs_cannot_read_outside_the_roots(tmp_path, disk, request_body):
    allowed, outside = disk
    path, body = request_body
    body = json.loads(json.dumps(body).replace("{allowed}", str(allowed)).replace("{outside}", str(outside)))
    app = hub(tmp_path, [allowed])
    status, text = ask(app, "POST", path, body)
    assert status == 403 and str(outside) not in text
    assert app.jobs.list() == []


def test_hub_default_roots_exclude_the_home_directory(tmp_path, monkeypatch):
    monkeypatch.delenv("MEMORIA_HUB_ROOTS", raising=False)
    app = HubApp(ROOT, home=tmp_path / "home", user_config_path=tmp_path / "none.toml", environ={})
    assert app.roots == [ROOT]


def test_hub_never_returns_or_records_secrets(tmp_path, disk):
    allowed, _ = disk
    app = hub(tmp_path, [ROOT, allowed])
    secret = "dist-secret-" + "z" * 30
    for path, body in (
        ("/api/preview", {"adapter": "distributed_worker", "values": {"coordinator": "http://h:5200", "token": secret}}),
        ("/api/export", {"adapter": "distributed_worker", "values": {"coordinator": "http://h:5200", "token": secret}}),
        ("/api/config/effective", {"overrides": {"DIST_TOKEN": secret}}),
        ("/api/presets", {"name": "p", "adapter": "distributed_worker", "values": {"token": secret},
                          "overrides": {"DIST_TOKEN": secret}}),
    ):
        status, text = ask(app, "POST", path, body)
        assert status == 200 and secret not in text, path
    assert not any(secret in f.read_text(errors="replace") for f in (tmp_path / "home").rglob("*") if f.is_file())


def test_logged_worker_command_has_no_token():
    from distributed.attach import DistributedHandle

    handle = DistributedHandle.__new__(DistributedHandle)
    handle.token = "dist-secret-value"
    handle.server = type("S", (), {"url": "http://10.0.0.5:5200"})()
    assert "dist-secret-value" not in handle.worker_command()


def test_reachable_coordinator_authenticates_ping_too():
    from distributed.coordinator import Coordinator, CoordinatorServer

    server = CoordinatorServer(Coordinator(), host="0.0.0.0", port=0, token=KEY)
    try:
        assert server.dispatch("GET", "/v1/ping", {}, b"")[0] == 401
        assert server.dispatch("GET", "/v1/ping", {"authorization": f"Bearer {KEY}"}, b"")[0] == 200
    finally:
        server.httpd.server_close()


# ---- MCP HTTP transports ----------------------------------------------------------------------------

@pytest.mark.parametrize("key", [None, "short"])
def test_mcp_remote_bind_needs_a_token(key, monkeypatch):
    from memoria_mcp import server

    served = []
    monkeypatch.setattr(server, "_serve_http", lambda *a: served.append(a))
    if key:
        monkeypatch.setenv("MEMORIA_API_KEY", key)
    assert server.main(["--transport", "sse", "--host", "0.0.0.0", "--allow-remote"]) == 2
    assert served == []


@pytest.mark.parametrize("transport, path", [("streamable-http", "/mcp"), ("sse", "/messages/")])
def test_mcp_http_transports_are_guarded(transport, path, monkeypatch):
    from memoria_mcp import server

    app = server.http_app(transport, "127.0.0.1")
    for headers in ({"Origin": "https://evil.example"}, {"Host": "evil.example"}):
        assert client(app).post(path, json={}, headers=headers).status_code == 403
    assert client(app).post(path, content="{}", headers={"Content-Type": "text/plain"}).status_code == 415
    assert client(app, LAN).post(path, json={}).status_code == 403
    monkeypatch.setenv("MEMORIA_API_KEY", KEY)
    assert client(app, LAN).post(path, json={}).status_code == 401


# ---- real sockets -----------------------------------------------------------------------------------

def lan_address():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("10.255.255.255", 1))       # UDP connect: no packet is sent
            address = probe.getsockname()[0]
        except OSError:
            return None
    return None if address.startswith(("127.", "0.")) else address


def fetch(url, **headers):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(urllib.request.Request(url, headers=headers), timeout=5) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code


def test_a_wildcard_bind_from_custom_code_still_requires_the_token(monkeypatch):
    """The last line of defence: no launcher check ran, yet the network side stays closed."""
    address = lan_address()
    if address is None:
        pytest.skip("this machine has no non-loopback IPv4 address")
    import uvicorn

    app = FastAPI()
    app.add_api_route("/x", lambda: {"ok": 1})
    http_guard.install(app)
    server = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.time() + 20
        while not server.started and time.time() < deadline:
            time.sleep(0.05)
        port = server.servers[0].sockets[0].getsockname()[1]
        assert fetch(f"http://127.0.0.1:{port}/x") == 200
        assert fetch(f"http://{address}:{port}/x") == 403
        assert fetch(f"http://{address}:{port}/x", Host=f"127.0.0.1:{port}") == 403
        monkeypatch.setenv("MEMORIA_API_KEY", KEY)
        assert fetch(f"http://{address}:{port}/x") == 401
        assert fetch(f"http://{address}:{port}/x", **{"X-API-Key": KEY}) == 200
        assert fetch(f"http://{address}:{port}/x", Host="evil.example", **{"X-API-Key": KEY}) == 403
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def test_ipv6_loopback_hub_and_coordinator(tmp_path):
    try:
        with socket.socket(socket.AF_INET6) as probe:
            probe.bind(("::1", 0))
    except OSError:
        pytest.skip("IPv6 is not available on this machine")
    from distributed.coordinator import Coordinator, CoordinatorServer

    httpd = serve(hub(tmp_path, [tmp_path]), "::1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    coordinator = CoordinatorServer(Coordinator(), host="::1", port=0).start()
    try:
        assert fetch(f"http://[::1]:{httpd.server_address[1]}/api/health") == 200
        assert fetch(coordinator.url + "/v1/ping") == 200
    finally:
        httpd.shutdown()
        httpd.server_close()
        coordinator.stop()
