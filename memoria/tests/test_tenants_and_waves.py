"""Tenant isolation, and distributed waves where no two workers embed the same chunk."""
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from distributed.coordinator import Coordinator, LOCAL
from distributed.embedder import DistributedEmbedder
from distributed.testing import HashEmbedder
from distributed.worker import RemoteWorker as Worker
from hub import tenants
from hub.server import HubApp

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.time_limit(60)


# ---- workers share one index, never one chunk ---------------------------------

def test_six_workers_each_get_their_own_chunk_in_every_wave():
    from distributed.protocol import PROBE_TEXTS
    from distributed.coordinator import CoordinatorServer

    model = HashEmbedder()
    coordinator = Coordinator(dim=32, probe_vectors=model.embed_many_array(list(PROBE_TEXTS)))
    server = CoordinatorServer(coordinator, "127.0.0.1", 0, "t").start()
    seen = []                                   # (worker, first text of the chunk)

    class Recording(HashEmbedder):
        def __init__(self, label):
            super().__init__()
            self.label = label

        def embed_many_array(self, texts, batch_size=None):
            if texts[0].startswith("doc "):
                seen.append((self.label, texts[0], len(texts)))
                time.sleep(0.3)                  # everyone is busy while the rest of the wave is taken
            return super().embed_many_array(texts, batch_size)

    workers = [Worker(server.url, Recording(f"w{i}"), token="t", name=f"w{i}", poll_wait=1.0) for i in range(6)]
    threads = [threading.Thread(target=w.run, daemon=True) for w in workers]
    try:
        for thread in threads:
            thread.start()
        deadline = time.time() + 20
        while coordinator.ready_workers() < 6 and time.time() < deadline:
            time.sleep(0.05)
        embedder = DistributedEmbedder(model, coordinator, chunk_size=10, use_local=False, stall_timeout=30)
        size = embedder.wave_size(25)
        assert size == 60                        # six chunks of ten: one per worker
        for wave in range(2):
            texts = [f"doc {wave * size + i}" for i in range(size)]
            vectors = embedder.embed_many_array(texts)
            assert np.allclose(vectors, HashEmbedder().embed_many_array(texts))
        starts = [text for _, text, _ in seen]
        assert sorted(starts, key=lambda s: int(s.split()[1])) == [f"doc {i}" for i in range(0, 120, 10)]
        for wave in (range(0, 60), range(60, 120)):
            assert {w for w, text, _ in seen if int(text.split()[1]) in wave} == {f"w{i}" for i in range(6)}
    finally:
        for worker in workers:
            worker.stop_event.set()
        server.stop()


def test_wave_size_rounds_to_whole_waves_and_ignores_departed_workers():
    now = [0.0]
    coordinator = Coordinator(clock=lambda: now[0])
    embedder = DistributedEmbedder(HashEmbedder(), coordinator, chunk_size=128, use_local=False)
    assert embedder.wave_size(512) == 512        # nobody connected: unchanged
    for i in range(3):
        coordinator.register(f"w{i}")
    assert embedder.wave_size(512) == 768        # 3 workers x 128, two chunks each
    now[0] = 100.0
    coordinator.heartbeat("w0")
    assert coordinator.ready_workers() == 1
    assert embedder.wave_size(100) == 128


# ---- tenants -------------------------------------------------------------------

@pytest.fixture
def store(tmp_path):
    return tenants.TenantStore(tmp_path / "home", ROOT)


def test_tenants_get_separate_data_paths(store):
    a, b = store.create("acme"), store.create("globex")
    assert a["gui_port"] != b["gui_port"]
    env_a, env_b = store.env("acme"), store.env("globex")
    for key in tenants.DATA_PATHS:
        assert env_a[f"MEMORY_{key}"].startswith(a["folder"])
        assert env_a[f"MEMORY_{key}"] != env_b[f"MEMORY_{key}"]
    # workers keep connecting as before unless a tenant was given its own coordinator
    assert "MEMORY_DIST_BIND_PORT" not in env_a and not store.secret_env("acme")


def test_tenant_process_really_uses_its_own_settings(store):
    store.create("acme", dist_port=5999, dist_token="secret-token", require_key=True)
    env = store.process_env("acme")
    code = "from cache.config import settings as s; print(s.DB_PATH); print(s.DIST_BIND_PORT); print(s.DIST_TOKEN)"
    out = subprocess.run([sys.executable, "-c", code], cwd=store.path("acme"), env=env, capture_output=True,
                         text=True, timeout=50).stdout.split()
    assert out == [str(store.path("acme") / "memory.db"), "5999", "secret-token"]
    assert env["MEMORIA_API_KEY"]
    assert "secret-token" not in json.dumps(store.env("acme"))


@pytest.mark.parametrize("name", ["", "../x", "A", "a b", "x" * 33, "a/b"])
def test_bad_tenant_names_are_refused(store, name):
    with pytest.raises(tenants.TenantError):
        store.create(name)


def test_duplicates_and_unconfirmed_delete_are_refused(store):
    first = store.create("acme")
    with pytest.raises(tenants.TenantError):
        store.create("acme")
    with pytest.raises(tenants.TenantError):
        store.create("other", gui_port=first["gui_port"])
    with pytest.raises(tenants.TenantError):
        store.delete("acme", "")
    assert store.get("acme")
    store.delete("acme", "acme")
    assert store.list() == []


def _call(app, method, path, body=None):
    response = app.handle(method, path, {"host": "127.0.0.1", "x-hub-request": "1", "content-type": "application/json"},
                          json.dumps(body).encode() if body is not None else b"")
    return response.status, json.loads(response.body)


def test_hub_api_scopes_runs_to_the_tenant_and_hides_secrets(tmp_path):
    app = HubApp(ROOT, home=tmp_path / "home", roots=[tmp_path], environ={"MEMORY_DB_PATH": "shared.db"})
    status, made = _call(app, "POST", "/api/tenants", {"name": "acme", "require_key": True, "dist_token": "tok-123456"})
    assert status == 200 and made["api_key"]
    status, listed = _call(app, "GET", "/api/tenants")
    assert made["api_key"] not in json.dumps(listed) and "tok-123456" not in json.dumps(listed)
    body = {"adapter": "massingest", "values": {"source": str(tmp_path), "dataset": "d"},
            "overrides": {"DB_PATH": "shared.db"}, "tenant": "acme"}
    status, plan = _call(app, "POST", "/api/preview", body)
    assert status == 200
    assert plan["cwd"] == str(app.tenants.path("acme"))
    assert plan["env"]["MEMORY_DB_PATH"] == str(app.tenants.path("acme") / "memory.db")
    assert "tok-123456" not in json.dumps(plan)
    status, _ = _call(app, "POST", "/api/preview", {**body, "tenant": "nobody"})
    assert status == 400
    status, _ = _call(app, "POST", "/api/tenants/acme/delete", {"confirm": "wrong"})
    assert status == 400


def test_tenant_cli(tmp_path):
    def run(*args):
        return subprocess.run([sys.executable, "-m", "hub", "tenant", "--home", str(tmp_path), *args], cwd=ROOT,
                              capture_output=True, text=True, timeout=50)

    assert run("create", "acme").returncode == 0
    assert run("create", "acme").returncode == 2
    assert "acme" in run("list").stdout
    assert "MEMORY_DB_PATH=" in run("env", "acme").stdout
    inside = run("run", "acme", "--", "python", "-c", "import os; print(os.getcwd(), os.environ['MEMORIA_TENANT'])")
    assert inside.stdout.split()[1] == "acme" and inside.returncode == 0
    assert run("run", "acme").returncode == 2
    assert run("delete", "acme").returncode == 2
    assert run("delete", "acme", "--confirm", "acme").returncode == 0
