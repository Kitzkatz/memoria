"""Hub integration of the new subsystems: clamp, FLOPs/GOPS, distributed status, FTS modes, compute progress."""
import json
import threading
import time
from pathlib import Path

import pytest

from distributed import Coordinator, CoordinatorServer, RemoteWorker
from distributed.protocol import PROBE_TEXTS
from distributed.testing import HashEmbedder
from hub import registry as R
from hub.progress import ProgressTracker
from hub.server import HubApp

REPO = Path(__file__).resolve().parent.parent
HOST = {"Host": "127.0.0.1:5100"}
POST = {**HOST, "X-Hub-Request": "1", "Content-Type": "application/json"}


@pytest.fixture
def app(tmp_path):
    return HubApp(REPO, home=tmp_path / "home", roots=[tmp_path, REPO], user_config_path=tmp_path / "none.toml", environ={})


def call(app, method, path, body=None):
    resp = app.handle(method, path, POST if method != "GET" else HOST, json.dumps(body).encode() if body is not None else b"")
    return resp.status, json.loads(resp.body)


# ------------------------------------------------------------------ clamp endpoint

def test_clamp_defaults_reproduce_the_original_policy(app):
    status, body = call(app, "GET", "/api/clamp")
    assert status == 200 and body["strategy"] == "meminfo" and body["reserve_mib"] == 4096 and body["active"] is True
    assert body["policy"]["on_low"] == "raise" and body["policy"]["trim_after_release"] is True
    assert set(body["strategies"]) >= {"meminfo", "cgroup", "rss", "none", "external"}
    assert body["system"]["total_mib"] is None or body["system"]["total_mib"] > 0


def test_clamp_follows_overrides_and_profiles(app):
    _, body = call(app, "POST", "/api/clamp", {"overrides": {"MEMCLAMP_STRATEGY": "none"}})
    assert body["active"] is False and body["unconstrained"] is True and body["reserve_mib"] == 0
    _, body = call(app, "POST", "/api/clamp", {"overrides": {"MEMCLAMP_RESERVE_MIB": "1500", "MEMCLAMP_ON_LOW": "wait"}})
    assert body["reserve_mib"] == 1500 and body["policy"]["on_low"] == "wait"
    _, body = call(app, "POST", "/api/clamp", {"overrides": {"DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB": "2048"}})
    assert body["reserve_mib"] == 2048                                          # the legacy name still works
    _, body = call(app, "POST", "/api/clamp", {"overrides": {"MEMCLAMP_ADAPTER_OVERRIDES": "locomo=external"}, "adapter": "locomo"})
    assert body["active"] is False and body["strategy"] == "external"
    _, other = call(app, "POST", "/api/clamp", {"overrides": {"MEMCLAMP_ADAPTER_OVERRIDES": "locomo=external"}, "adapter": "massingest"})
    assert other["active"] is True


def test_clamp_rejects_invalid_values(app):
    assert call(app, "POST", "/api/clamp", {"overrides": {"MEMCLAMP_ON_LOW": "explode"}})[0] == 400
    assert call(app, "POST", "/api/clamp", {"overrides": {"MEMCLAMP_ADAPTER_OVERRIDES": "noequals"}})[0] == 400
    assert call(app, "POST", "/api/clamp", {"overrides": {"NOT_A_SETTING": 1}})[0] == 400


# ------------------------------------------------------------------ FLOPs / GOPS endpoints

def test_perf_estimate_for_the_default_model(app):
    status, body = call(app, "POST", "/api/perf/estimate", {"docs": 100000000, "avg_words": 55, "measured_docs_per_s": 127, "peak": 400})
    assert status == 200 and body["unit"] == "GFLOP/s" and body["model"]["name"] == "all-MiniLM-L6-v2"
    est = body["estimate"]
    assert 200 < est["total_pflop"] < 250 and est["implied_gflops"] == pytest.approx(est["gflop_per_doc_executed"] * 127)
    assert 0 < est["utilisation"] < 1 and body["query"]["index"]["kind"] in ("flat", "ivfpq")


def test_perf_estimate_reports_gops_for_the_quantised_onnx_profile(app):
    _, body = call(app, "POST", "/api/perf/estimate", {"docs": 1000, "profiles": ["bulk_ingest", "onnx_embedder"], "overrides": {"PERF_PEAK_GOPS": "300"}, "measured_docs_per_s": 100})
    assert body["unit"] == "GOPS" and body["onnx_model"] == "model_uint8.onnx" and body["peak"] == 300.0
    assert body["query"]["index"]["kind"] == "ivfpq"                           # the profile's FAISS settings are used


def test_perf_estimate_validation(app):
    assert call(app, "POST", "/api/perf/estimate", {})[0] == 400
    assert call(app, "POST", "/api/perf/estimate", {"docs": 0})[0] == 400
    assert call(app, "POST", "/api/perf/estimate", {"docs": 5, "overrides": {"PERF_TOKENS_PER_WORD": "x"}})[0] == 400


def test_perf_probe_is_bounded(app):
    started = time.time()
    status, body = call(app, "GET", "/api/perf/probe?seconds=0.1")
    assert status == 200 and body["gflops"] > 0.1
    call(app, "GET", "/api/perf/probe?seconds=9999")                          # clamped to 3s, never hangs the hub
    assert time.time() - started < 10


# ------------------------------------------------------------------ distributed status proxy

@pytest.fixture
def coordinator():
    e = HashEmbedder()
    coord = Coordinator(dim=32, probe_vectors=e.embed_many_array(list(PROBE_TEXTS)), lease_seconds=30)
    server = CoordinatorServer(coord, port=0, token="s3cret").start()
    worker = RemoteWorker(server.url, HashEmbedder(), name="box-1", token="s3cret", poll_wait=0.2)
    t = threading.Thread(target=worker.run, daemon=True)
    t.start()
    end = time.time() + 15
    while coord.ready_workers(include_local=False) < 1 and time.time() < end:
        time.sleep(0.02)
    yield server
    worker.stop()
    server.stop()


def test_distributed_status_proxy(app, coordinator):
    status, body = call(app, "POST", "/api/distributed/status", {"url": coordinator.url, "token": "s3cret"})
    assert status == 200 and body["ok"] and [w["name"] for w in body["status"]["workers"]] == ["box-1"]
    assert body["status"]["workers"][0]["ready"] is True


def test_distributed_status_failure_modes_are_reported_inline(app, coordinator):
    _, wrong = call(app, "POST", "/api/distributed/status", {"url": coordinator.url, "token": "nope"})
    assert wrong["ok"] is False and "token" in wrong["error"]
    _, down = call(app, "POST", "/api/distributed/status", {"url": "http://127.0.0.1:9"})
    assert down["ok"] is False and "cannot reach" in down["error"]


def test_distributed_status_refuses_non_http_urls(app):
    for bad in ("file:///etc/passwd", "ftp://x", "", "javascript:alert(1)", "127.0.0.1:5200"):
        assert call(app, "POST", "/api/distributed/status", {"url": bad})[0] == 400


def test_new_endpoints_obey_the_hub_security_rules(app):
    for path in ("/api/clamp", "/api/perf/estimate", "/api/distributed/status"):
        assert app.handle("POST", path, {**HOST, "Content-Type": "application/json"}, b"{}").status == 403        # CSRF header required
        assert app.handle("POST", path, {"Host": "evil.example", "X-Hub-Request": "1"}, b"{}").status == 403       # host check


# ------------------------------------------------------------------ progress parsing

def test_compute_line_from_the_adapter_output():
    t = ProgressTracker("massingest")
    t.feed("       Compute          : 180.2 GOPS executed, 120.1 GOPS useful | padding efficiency 67% | 45% of 400 GOPS peak")
    s = t.snapshot()["state"]
    assert s["compute_rate"] == 180.2 and s["compute_unit"] == "GOPS" and s["compute_useful"] == 120.1 and s["padding_efficiency"] == 67.0
    assert s["compute_utilisation"] == 45.0 and s["compute_peak"] == 400.0


def test_compute_total_line_without_a_peak():
    t = ProgressTracker("massingest")
    t.feed("Compute (total)  : 95.5 GFLOP/s executed, 80.0 GFLOP/s useful | padding efficiency 84%")
    s = t.snapshot()["state"]
    assert s["compute_unit"] == "GFLOP/s" and s["padding_efficiency"] == 84.0 and "compute_utilisation" not in s


def test_compute_from_structured_events():
    t = ProgressTracker("massingest")
    t.feed_event({"type": "progress", "committed": 10, "compute": {"rate_executed": 150.0, "rate_useful": 100.0, "unit": "GOPS",
                                                                  "padding_efficiency": 0.667, "utilisation": 0.5, "peak": 300.0}})
    s = t.snapshot()["state"]
    assert s["compute_rate"] == 150.0 and s["padding_efficiency"] == 66.7 and s["compute_utilisation"] == 50.0 and s["compute_peak"] == 300.0


def test_the_real_reporter_output_is_parsed_back():
    from massingest.pipeline import ConsoleReporter
    from perf import EmbedMeter, MINILM_L6
    meter = EmbedMeter(MINILM_L6, unit="GOPS", peak=500.0)
    meter.record([60, 20, 80, 10], 2, 0.5)
    lines = []
    ConsoleReporter(lines.append)({"type": "progress", "committed": 4, "total": 8, "pct": 50.0, "completed_shards": 0, "shard_count": 4,
                                   "shard_target": 8, "shard_pct": 50.0, "shard_status": "open", "rate": 8.0, "eta": "1m", "embedded_docs": 4,
                                   "embed_s": 0.5, "embed_rate": 8.0, "db_docs": 4, "db_s": 0.1, "db_wait_s": 0.0, "faiss_docs": 4, "faiss_s": 0.0,
                                   "window": None, "compute": meter.window().as_dict()})
    t = ProgressTracker("massingest")
    for line in "\n".join(lines).splitlines():
        t.feed(line)
    s = t.snapshot()["state"]
    snap = meter.snapshot()
    assert s["committed"] == 4 and s["compute_unit"] == "GOPS" and s["compute_rate"] == pytest.approx(round(snap.rate_executed, 1))
    assert s["padding_efficiency"] == round(snap.padding_efficiency * 100)


# ------------------------------------------------------------------ registry / modes

def test_retrieval_mode_fields_suggest_the_pure_fts_worker():
    for adapter in ("longmemeval", "locomo", "cuad"):
        f = R.get(adapter).field("retrieval_mode")
        assert "fts5_sparse" in f.suggestions and "worker:fts5_sparse" in f.suggestions, adapter
        assert "fts5_sparse" in R.get(adapter).describe()["fields"][[x.key for x in R.get(adapter).fields].index("retrieval_mode")]["suggestions"]


def test_a_pure_fts_run_can_be_planned(tmp_path):
    from hub.configview import ConfigService
    from hub.launch import plan_launch
    f = tmp_path / "lme.json"
    f.write_text("[]")
    plan = plan_launch("longmemeval", {"dataset": str(f), "retrieval_mode": "worker:fts5_sparse"}, repo_root=REPO,
                       config=ConfigService(REPO, user_config_path=tmp_path / "n.toml", environ={}), environ={})
    assert plan.ok and "--retrieval-mode" in plan.command and "worker:fts5_sparse" in plan.command


def test_new_tool_commands():
    assert R.get("distributed_worker").build_command({"coordinator": "http://h:5200", "token": "t", "embedder": "hash"}, python="py") == \
        ["py", "-u", "-m", "distributed", "worker", "--coordinator", "http://h:5200", "--token", "t", "--embedder", "hash"]
    assert R.get("distributed_selftest").build_command({"workers": 5}, python="py")[-2:] == ["--workers", "5"]
    assert R.get("perf_estimate").build_command({"docs": 1000, "measured_docs_per_s": 127, "peak_gflops": 400}, python="py") == \
        ["py", "-u", "-m", "perf", "estimate", "--docs", "1000", "--measured-docs-per-s", "127", "--peak-gflops", "400"]
    assert R.get("distributed_worker").validate({}) and not R.get("distributed_worker").validate({"coordinator": "http://h:5200"})


def test_a_real_selftest_job_runs_through_the_hub(app):
    status, started = call(app, "POST", "/api/jobs", {"adapter": "distributed_selftest", "values": {"workers": 2}})
    assert status == 200
    job_id = started["job"]["id"]
    end = time.time() + 60
    while time.time() < end:
        data = call(app, "GET", f"/api/jobs/{job_id}")[1]
        if data["job"]["status"] not in ("running", "starting"):
            break
        time.sleep(0.2)
    assert data["job"]["status"] == "succeeded"
    assert any("selftest: OK" in line for line in call(app, "GET", f"/api/jobs/{job_id}/log")[1]["lines"])


def test_a_real_perf_estimate_job_runs_through_the_hub(app):
    status, started = call(app, "POST", "/api/jobs", {"adapter": "perf_estimate", "values": {"docs": 1000000, "measured_docs_per_s": 100}})
    job_id = started["job"]["id"]
    end = time.time() + 60
    while time.time() < end:
        if call(app, "GET", f"/api/jobs/{job_id}")[1]["job"]["status"] not in ("running", "starting"):
            break
        time.sleep(0.1)
    log = "\n".join(call(app, "GET", f"/api/jobs/{job_id}/log")[1]["lines"])
    assert "GFLOP/doc" in log and "sustains" in log


# ------------------------------------------------------------------ CLI

def test_hub_clamp_cli(capsys, monkeypatch, tmp_path):
    from hub import cli
    monkeypatch.setenv("MEMORIA_HUB_HOME", str(tmp_path / "home"))
    code = cli.main(["clamp", "--override", "MEMCLAMP_STRATEGY=none"])
    out = capsys.readouterr().out
    assert code == 0 and "disabled" in out and "unconstrained" in out
    code = cli.main(["clamp", "--json", "--override", "MEMCLAMP_RESERVE_MIB=1"])
    assert code == 0 and json.loads(capsys.readouterr().out)["reserve_mib"] == 1
    code = cli.main(["clamp", "--override", "MEMCLAMP_RESERVE_MIB=99999999"])
    assert code == 1 and "BELOW RESERVE" in capsys.readouterr().out


def test_ui_has_the_new_views_and_stays_offline():
    html = (REPO / "hub" / "static" / "index.html").read_text()
    for needle in ('["resources", "Resources"]', '["distributed", "Distributed"]', "viewResources", "viewDistributed", "renderClampCard",
                   "runEstimate", "padding_efficiency", "datalist"):
        assert needle in html, needle
    assert "innerHTML" not in html and "cdn." not in html
