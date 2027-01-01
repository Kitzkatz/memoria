"""Web pages must not be able to drive the local HTTP servers."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from shared import http_guard

KEY = "k" * 32


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("MEMORIA_API_KEY", raising=False)
    monkeypatch.delenv("MEMORIA_ALLOWED_HOSTS", raising=False)
    app = FastAPI()
    http_guard.install(app)
    app.add_api_route("/x", lambda: {"ok": 1}, methods=["GET", "POST"])
    return TestClient(app, base_url="http://127.0.0.1:8000")


@pytest.mark.parametrize("headers", [
    {}, {"Origin": "http://127.0.0.1:8000"}, {"Host": "localhost:8000", "Origin": "http://localhost:8000"},
    {"Host": "[::1]:8000"},
])
def test_ordinary_clients_still_work(client, headers):
    assert client.post("/x", headers=headers).status_code == 200


@pytest.mark.parametrize("headers", [
    {"Origin": "https://evil.example"}, {"Origin": "null"}, {"Origin": "http://127.0.0.1:9999"},
    {"Host": "evil.example", "Origin": "http://evil.example"},
])
def test_cross_site_writes_are_refused(client, headers):
    assert client.post("/x", headers=headers).status_code == 403


@pytest.mark.parametrize("host", ["192.168.1.20:8000", "mybox:8000", "nas.local:8000", "box.lan:8000"])
def test_other_names_need_listing_and_a_key(client, monkeypatch, host):
    headers = {"Host": host}
    assert client.get("/x", headers=headers).status_code == 403
    monkeypatch.setenv("MEMORIA_API_KEY", KEY)
    assert client.get("/x", headers={**headers, "X-API-Key": KEY}).status_code == 403      # a key is not a Host
    monkeypatch.setenv("MEMORIA_ALLOWED_HOSTS", host.split(":")[0])
    assert client.get("/x", headers=headers).status_code == 401
    assert client.get("/x", headers={**headers, "X-API-Key": KEY}).status_code == 200
    monkeypatch.delenv("MEMORIA_API_KEY")
    assert client.get("/x", headers=headers).status_code == 403                            # listed, but no key


@pytest.mark.parametrize("module", ["app", "gui"])
def test_both_servers_install_the_guard(module):
    source = (__import__("pathlib").Path(__file__).parents[1] / f"{module}.py").read_text(encoding="utf-8")
    assert "http_guard.install(app)" in source
