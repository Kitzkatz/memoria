"""The hub's HTTP API: behaviour, security hardening, and a real-socket round trip."""
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from hub import registry
from hub.server import HubApp, STATIC_DIR, serve

REPO = Path(__file__).resolve().parent.parent
HOST = {"Host": "127.0.0.1:5100"}
POST = {**HOST, "X-Hub-Request": "1", "Content-Type": "application/json"}


@pytest.fixture
def data(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    (d / "c.tsv").write_text("".join(f"d{i}\tpassage {i}\n" for i in range(20)))
    (d / "lme.json").write_text(json.dumps([{"question_type": "x", "haystack_sessions": []}]))
    recs = [{"question_id": f"q{i}", "question_type": "t", "abstention": False,
             "metrics": {"session": {"recall_any": {"1": i % 2 == 0, "5": True}}, "turn": {"recall_any": {"1": True, "5": True}}}} for i in range(4)]
    (d / "res.json").write_text(json.dumps({"records": recs}))
    return d


@pytest.fixture
def app(tmp_path, data):
    return HubApp(REPO, home=tmp_path / "home", roots=[data, REPO], user_config_path=tmp_path / "none.toml", environ={})


def call(app, method, path, body=None, headers=None):
    h = dict(POST if method != "GET" else HOST)
    h.update(headers or {})
    resp = app.handle(method, path, h, json.dumps(body).encode() if body is not None else b"")
    try:
        return resp.status, json.loads(resp.body)
    except ValueError:
        return resp.status, resp.body


def wait_job(app, job_id, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        data = call(app, "GET", f"/api/jobs/{job_id}")[1]
        if data["job"]["status"] not in ("running", "starting", "cancelling"):
            return data
        time.sleep(0.1)
    raise AssertionError("job did not finish")


# ------------------------------------------------------------------ security

def test_foreign_host_header_is_rejected_dns_rebinding(app):
    for host in ("evil.example.com", "evil.example.com:5100", "127.0.0.1.evil.com", ""):
        status, body = call(app, "GET", "/api/health", headers={"Host": host})
        assert status == 403, host
    assert call(app, "GET", "/api/health", headers={"Host": "localhost:5100"})[0] == 200
    assert call(app, "GET", "/api/health", headers={"Host": "[::1]:5100"})[0] == 200


def test_static_pages_also_check_the_host(app):
    assert call(app, "GET", "/", headers={"Host": "evil.com"})[0] == 403


def test_mutating_requests_need_the_csrf_header(app):
    resp = app.handle("POST", "/api/preview", dict(HOST, **{"Content-Type": "text/plain"}), b'{"adapter":"massingest"}')
    assert resp.status == 403
    resp = app.handle("DELETE", "/api/presets/x", HOST, b"")
    assert resp.status == 403
    assert call(app, "GET", "/api/meta")[0] == 200


def test_token_is_enforced_when_configured(tmp_path, data):
    secured = HubApp(REPO, home=tmp_path / "h2", roots=[data], token="s3cret", user_config_path=tmp_path / "n.toml", environ={})
    assert call(secured, "GET", "/api/meta")[0] == 401
    assert call(secured, "GET", "/api/meta", headers={"X-Hub-Token": "wrong"})[0] == 401
    assert call(secured, "GET", "/api/meta", headers={"X-Hub-Token": "s3cret"})[0] == 200
    assert call(secured, "GET", "/api/meta?token=s3cret")[0] == 401      # never accepted from a URL
    assert call(secured, "POST", "/api/preview", {"adapter": "massingest"}, headers={"X-Hub-Token": "s3cret"})[0] == 200
    assert call(secured, "GET", "/")[0] == 200                          # the page itself holds no secrets


def test_non_loopback_bind_requires_a_token(app):
    with pytest.raises(SystemExit, match="non-loopback"):
        serve(app, "0.0.0.0", 0)


def test_no_cors_headers_are_ever_sent(app):
    resp = app.handle("GET", "/api/meta", HOST, b"")
    assert not any(k.lower().startswith("access-control") for k in (resp.headers or {}))


def test_file_endpoints_are_confined_to_roots(app, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "x.json").write_text("{}")
    assert call(app, "GET", f"/api/fs/list?path={outside}")[0] == 400
    assert call(app, "GET", f"/api/results/summary?path={outside}/x.json")[0] == 400
    assert call(app, "POST", "/api/detect", {"path": str(outside / "x.json")})[0] == 400
    assert call(app, "POST", "/api/source/preview", {"path": str(outside / "x.json")})[0] == 400
    assert call(app, "GET", f"/api/results/compare?a={outside}/x.json&b={outside}/x.json")[0] == 400


def test_static_path_traversal_is_blocked(app):
    for path in ("/../server.py", "/..%2fserver.py", "/static/../../cli.py", "/%2e%2e/cli.py"):
        assert call(app, "GET", path)[0] in (403, 404), path


def test_bad_bodies_are_clean_errors(app):
    assert app.handle("POST", "/api/preview", POST, b"{not json").status == 400
    assert app.handle("POST", "/api/preview", POST, b"[1,2]").status == 400
    assert app.handle("POST", "/api/preview", POST, b"x" * (5 * 1024 * 1024)).status == 413


def test_errors_never_leak_tracebacks(app):
    status, body = call(app, "POST", "/api/preview", {"adapter": "nope"})
    assert status == 400 and "Traceback" not in json.dumps(body)


def test_unknown_routes_and_methods(app):
    assert call(app, "GET", "/api/nope")[0] == 404
    assert call(app, "DELETE", "/api/meta")[0] == 405
    assert call(app, "POST", "/index.html")[0] == 403 or call(app, "POST", "/index.html")[0] == 405


# ------------------------------------------------------------------ static

def test_index_is_served_with_a_restrictive_csp(app):
    resp = app.handle("GET", "/", HOST, b"")
    assert resp.status == 200 and resp.content_type.startswith("text/html")
    assert b"Memoria Hub" in resp.body
    csp = resp.headers["Content-Security-Policy"]
    assert "default-src 'self'" in csp and "connect-src 'self'" in csp and "http" not in csp
    assert resp.headers["X-Content-Type-Options"] == "nosniff" and resp.headers["Cache-Control"] == "no-store"


# ------------------------------------------------------------------ read-only endpoints

def test_meta_adapters_system(app):
    meta = call(app, "GET", "/api/meta")[1]
    assert meta["adapters"] == len(registry.REGISTRY) and meta["auth"] is False
    adapters = call(app, "GET", "/api/adapters")[1]["adapters"]
    assert {"longmemeval", "massingest"} <=  {a["id"] for a in adapters}
    assert call(app, "GET", "/api/system")[1]["dependencies"]["numpy"] is True


def test_config_endpoints(app):
    schema = call(app, "GET", "/api/config/schema")[1]
    assert len(schema["fields"]) > 150 and "Paths" in schema["sections"]
    profiles = call(app, "GET", "/api/config/profiles")[1]
    assert "bulk_ingest" in {p["name"] for p in profiles["profiles"]}
    detail = call(app, "GET", "/api/config/profile/bulk_ingest")[1]
    assert detail["profile"]["name"] == "bulk_ingest" and any(r["changed"] for r in detail["diff"])
    assert call(app, "GET", "/api/config/profile/ghost")[0] == 400
    eff = call(app, "POST", "/api/config/effective", {"profiles": ["bulk_ingest"], "overrides": {"TOP_K": "9"}})[1]
    by = {s["name"]: s for s in eff["settings"]}
    assert by["TOP_K"]["source"] == "override" and by["TOP_K"]["value"] == 9 and eff["changed"] >= 1
    assert call(app, "POST", "/api/config/effective", {"overrides": {"NOPE": 1}})[0] == 400
    snippet = call(app, "POST", "/api/config/snippet", {"overrides": {"TOP_K": "9"}, "profiles": ["bulk_ingest"]})[1]
    assert "TOP_K = 9" in snippet["toml"]


def test_fs_detect_and_source_preview(app, data):
    listing = call(app, "GET", f"/api/fs/list?path={data}")[1]
    assert {e["name"] for e in listing["entries"]} == {"c.tsv", "lme.json", "res.json"}
    assert call(app, "GET", "/api/fs/places")[1]["places"]
    det = call(app, "POST", "/api/detect", {"path": str(data / "lme.json")})[1]
    assert det["candidates"][0]["adapter"] == "longmemeval"
    prev = call(app, "POST", "/api/source/preview", {"path": str(data / "c.tsv"), "n": 3, "count": True})[1]
    assert prev["format"] == "tsv" and len(prev["preview"]) == 3 and prev["records"] == 20 and "v2" not in prev


# ------------------------------------------------------------------ preview / export

def test_preview_shows_the_bulk_default_profile(app, tmp_path):
    big = tmp_path / "data" / "big.jsonl"
    with big.open("wb") as handle:
        handle.truncate(1 << 30)                                    # sparse: no disk used
    plan = call(app, "POST", "/api/preview", {"adapter": "massingest", "values": {"source": str(big)}})[1]
    assert plan["bulk_detected"] and plan["profiles"] == ["bulk_ingest"] and plan["env"]["MEMORY_CONFIG_PROFILES"] == "bulk_ingest"
    assert "--source" in plan["command"] and plan["shell"].startswith("python3 -u -m massingest ingest")


def test_preview_needs_an_adapter_and_valid_profiles(app):
    assert call(app, "POST", "/api/preview", {})[0] == 400
    assert call(app, "POST", "/api/preview", {"adapter": "massingest", "profiles": "x"})[0] == 400


def test_export_scripts(app, data):
    body = {"adapter": "massingest_inspect", "values": {"source": str(data / "c.tsv")}}
    for shell in ("bash", "powershell", "python"):
        out = call(app, "POST", "/api/export", {**body, "shell": shell})[1]
        assert out["ok"] and "massingest" in out["script"]
    assert call(app, "POST", "/api/export", {**body, "shell": "fish"})[0] == 400


# ------------------------------------------------------------------ jobs + presets + results

def test_job_lifecycle_through_the_api(app, data):
    body = {"adapter": "massingest_inspect", "values": {"source": str(data / "c.tsv"), "count": True}, "label": "inspect c"}
    status, started = call(app, "POST", "/api/jobs", body)
    assert status == 200 and started["job"]["label"] == "inspect c"
    job_id = started["job"]["id"]
    done = wait_job(app, job_id)
    assert done["job"]["status"] == "succeeded"
    log = call(app, "GET", f"/api/jobs/{job_id}/log?since=0")[1]
    assert any("Records: 20" in line for line in log["lines"])
    assert job_id in [j["id"] for j in call(app, "GET", "/api/jobs")[1]["jobs"]]
    assert call(app, "DELETE", f"/api/jobs/{job_id}", {})[0] == 200
    assert call(app, "GET", f"/api/jobs/{job_id}")[0] == 400


def test_invalid_job_returns_the_plan_errors(app, data):
    status, body = call(app, "POST", "/api/jobs", {"adapter": "longmemeval", "values": {"dataset": str(data / "nope.json")}})
    assert status == 400 and body["plan"]["errors"]


def test_massingest_jobs_get_an_events_file(app, data):
    status, started = call(app, "POST", "/api/jobs", {"adapter": "massingest", "values": {"source": str(data / "c.tsv"), "dry_run": True, "cache_dir": str(data / "cache")}})
    assert status == 200
    command = started["job"]["command"]
    assert command[command.index("--events-jsonl") + 1].endswith("events.jsonl")
    wait_job(app, started["job"]["id"])


def test_preset_api(app):
    saved = call(app, "POST", "/api/presets", {"name": "mine", "adapter": "longmemeval", "values": {"limit": 3}, "profiles": []})
    assert saved[0] == 200 and saved[1]["preset"]["values"] == {"limit": 3}
    assert "mine" in [p["name"] for p in call(app, "GET", "/api/presets")[1]["presets"]]
    assert call(app, "DELETE", "/api/presets/mine", {})[0] == 200
    assert call(app, "DELETE", "/api/presets/mine", {})[0] == 400
    assert call(app, "POST", "/api/presets", {"name": "x", "adapter": "ghost"})[0] == 400


def test_results_api(app, data):
    summary = call(app, "GET", f"/api/results/summary?path={data / 'res.json'}")[1]
    assert summary["kind"] == "benchmark" and summary["headline"]["queries"] == 4
    cmp = call(app, "GET", f"/api/results/compare?a={data / 'res.json'}&b={data / 'res.json'}")[1]
    assert cmp["regressions"] == []
    assert isinstance(call(app, "GET", "/api/results")[1]["results"], list)


# ------------------------------------------------------------------ real socket round trip

def test_real_http_round_trip(app):
    httpd = serve(app, "127.0.0.1", 0)
    port = httpd.server_address[1]
    app.allowed_hosts.add(f"127.0.0.1")
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=10) as r:
            assert json.loads(r.read()) == {"ok": True}
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=10) as r:
            assert b"Memoria Hub" in r.read()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/preview", data=b'{"adapter":"massingest_inspect"}',
                                     headers={"Content-Type": "application/json"}, method="POST")
        with pytest.raises(urllib.error.HTTPError) as err:                # no CSRF header
            urllib.request.urlopen(req, timeout=10)
        assert err.value.code == 403
        req.add_header("X-Hub-Request", "1")
        with urllib.request.urlopen(req, timeout=10) as r:
            assert json.loads(r.read())["adapter"] == "massingest_inspect"
    finally:
        httpd.shutdown()
        httpd.server_close()


# ------------------------------------------------------------------ UI <-> API drift guard

def test_every_api_path_the_ui_calls_exists():
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    used = set(re.findall(r'["`](/api/[A-Za-z0-9_/\-]+)', html))
    assert len(used) > 15
    app = HubApp(REPO, home=Path("/tmp/hub_drift_home"), environ={})
    patterns = [p for _, p, _ in app._routes]
    for path in used:
        probe = path.rstrip("/")
        assert any(p.match(probe) or p.match(probe + "/x") or p.match(probe + "/bulk_ingest") for p in patterns), f"UI calls {path} but no route matches"


def test_ui_is_self_contained_and_offline():
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert not re.search(r'(src|href)\s*=\s*["\']https?://', html)
    assert "cdn." not in html and "googleapis" not in html
    assert "innerHTML" not in html, "all dynamic text must go through textContent / createTextNode"
    assert "eval(" not in html


def test_ui_script_parses_when_node_is_available(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    script = re.search(r"<script>(.*)</script>", html, re.S).group(1)
    path = tmp_path / "ui.js"
    path.write_text(script)
    result = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
