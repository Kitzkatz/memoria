"""Distributed embedding: protocol, coordinator state machine, real-HTTP workers, failure injection,
and parity with local embedding through the real ingestion pipeline."""
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from distributed import (Coordinator, CoordinatorServer, DistributedEmbedder, DistributedError, DistributedStalled,
                         ProtocolError, RemoteWorker, attach_distributed, decode_vectors, encode_vectors, maybe_attach)
from distributed.coordinator import LOCAL
from distributed.protocol import PROBE_TEXTS, cosine_rows, validate_texts
from distributed.testing import HashEmbedder
from distributed.worker import WorkerRejected

REPO = Path(__file__).resolve().parent.parent


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make_coord(clock=None, *, embedder=None, **kw):
    embedder = embedder or HashEmbedder()
    probe = embedder.embed_many_array(list(PROBE_TEXTS))
    return Coordinator(dim=probe.shape[1], probe_vectors=probe, clock=clock or time.monotonic, **kw)


def admit(coord, worker_id="w1", embedder=None):
    reply = coord.register(worker_id, worker_id)
    vectors = (embedder or HashEmbedder()).embed_many_array(reply["probe_texts"])
    assert coord.verify_probe(worker_id, vectors)["ok"]


# ------------------------------------------------------------------ protocol

def test_vectors_round_trip_exactly():
    m = np.random.default_rng(1).random((7, 5)).astype(np.float32)
    payload = encode_vectors(m)
    json.dumps(payload)
    assert np.array_equal(decode_vectors(payload, expect_rows=7, expect_dim=5), m)


def test_decode_rejects_corruption_and_nonsense():
    good = encode_vectors(np.ones((2, 3), dtype=np.float32))
    for mutate, msg in (
        (lambda p: p.update(sha256="0" * 64), "checksum"),
        (lambda p: p.update(rows=3), "does not match shape"),
        (lambda p: p.update(data="!!!notbase64"), "malformed"),
        (lambda p: p.pop("dim"), "malformed"),
    ):
        bad = dict(good)
        mutate(bad)
        with pytest.raises(ProtocolError, match=msg):
            decode_vectors(bad)
    with pytest.raises(ProtocolError, match="expected 5"):
        decode_vectors(good, expect_rows=5)
    with pytest.raises(ProtocolError, match="expected dimension 9"):
        decode_vectors(good, expect_dim=9)
    nan = encode_vectors(np.array([[1.0, np.nan]], dtype=np.float32))
    with pytest.raises(ProtocolError, match="NaN"):
        decode_vectors(nan)
    with pytest.raises(ProtocolError):
        encode_vectors(np.ones(3))


def test_validate_texts_limits():
    assert validate_texts(["a"]) == ["a"]
    for bad in ([], "x", [1], ["a"] * 5000):
        with pytest.raises(ProtocolError):
            validate_texts(bad)


def test_cosine_rows():
    a = np.array([[1.0, 0.0], [0.0, 0.0]])
    assert cosine_rows(a, a) == [1.0, 0.0]
    assert cosine_rows(np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])) == [0.0]


# ------------------------------------------------------------------ coordinator state machine

def test_register_requires_a_passing_probe():
    coord = make_coord()
    reply = coord.register("w1", "box")
    assert reply["needs_probe"] and reply["probe_texts"] == list(PROBE_TEXTS)
    with pytest.raises(ProtocolError, match="not passed the probe"):
        coord.lease("w1")
    assert coord.verify_probe("w1", HashEmbedder().embed_many_array(PROBE_TEXTS))["ok"]
    assert coord.lease("w1") == []


def test_a_different_model_is_rejected():
    coord = make_coord()
    coord.register("w1")
    verdict = coord.verify_probe("w1", HashEmbedder(salt="other model").embed_many_array(PROBE_TEXTS))
    assert not verdict["ok"] and "model mismatch" in verdict["error"] and coord.counters["rejected_workers"] == 1
    with pytest.raises(ProtocolError, match="model mismatch"):
        coord.lease("w1")


def test_a_different_dimension_is_rejected():
    coord = make_coord()
    coord.register("w1")
    assert "probe shape" in coord.verify_probe("w1", HashEmbedder(dim=16).embed_many_array(PROBE_TEXTS))["error"]


def test_re_registering_forces_a_new_probe():
    coord = make_coord()
    admit(coord)
    assert coord.lease("w1") == []
    coord.register("w1")                                         # restarted worker: must prove itself again
    with pytest.raises(ProtocolError):
        coord.lease("w1")


def test_registration_validates_ids_and_unknown_workers():
    coord = make_coord()
    for bad in ("", None, "x" * 200):
        with pytest.raises(ProtocolError):
            coord.register(bad)
    with pytest.raises(ProtocolError, match="unknown worker"):
        coord.lease("ghost")


def test_no_probe_means_open_admission():
    coord = Coordinator(dim=4)
    assert coord.register("w1")["needs_probe"] is False
    assert coord.lease("w1") == []


def test_lease_complete_collect_cycle():
    coord = make_coord()
    admit(coord)
    tid = coord.submit(["a", "b", "c"], batch_size=2)
    [task] = coord.lease("w1")
    assert task["task_id"] == tid and task["texts"] == ["a", "b", "c"] and task["batch_size"] == 2 and task["attempt"] == 1
    assert coord.complete("w1", tid, np.ones((3, 32), dtype=np.float32), 0.5)
    coord.wait([tid], timeout=1)
    [done] = coord.collect([tid])
    assert done.status == "done" and done.vectors.shape == (3, 32)
    with pytest.raises(KeyError):
        coord.task(tid)                                          # collected tasks are forgotten (no leak)


def test_fifo_order_and_max_chunks():
    coord = make_coord()
    admit(coord)
    ids = [coord.submit([str(i)]) for i in range(5)]
    assert [t["task_id"] for t in coord.lease("w1", max_chunks=3)] == ids[:3]
    assert [t["task_id"] for t in coord.lease("w1", max_chunks=99)] == ids[3:]


def test_lease_expiry_requeues_to_another_worker():
    clock = Clock()
    coord = make_coord(clock, lease_seconds=10)
    admit(coord, "w1")
    admit(coord, "w2")
    tid = coord.submit(["x"])
    assert coord.lease("w1")
    assert coord.lease("w2") == []                               # leased, not available
    clock.t = 11.0
    [again] = coord.lease("w2")
    assert again["task_id"] == tid and again["attempt"] == 2
    assert coord.counters["lease_expired"] == 1 and coord.counters["requeued"] == 1
    assert coord.complete("w2", tid, np.ones((1, 32), dtype=np.float32))
    assert not coord.complete("w1", tid, np.ones((1, 32), dtype=np.float32))          # the dead worker's late result is ignored


def test_heartbeat_extends_leases():
    clock = Clock()
    coord = make_coord(clock, lease_seconds=10)
    admit(coord)
    coord.submit(["x"])
    coord.lease("w1")
    clock.t = 8.0
    assert coord.heartbeat("w1") == 1
    clock.t = 15.0                                               # past the original deadline, inside the extended one
    coord.reap()
    assert coord.counters["lease_expired"] == 0
    clock.t = 19.0
    coord.reap()
    assert coord.counters["lease_expired"] == 1


def test_heartbeats_cannot_extend_a_lease_forever():
    """A hung worker keeps heartbeating; the hold cap is what finally frees its chunk."""
    clock = Clock()
    coord = make_coord(clock, lease_seconds=10, max_hold_seconds=25)
    admit(coord)
    coord.submit(["x"])
    coord.lease("w1")
    for now in (8.0, 16.0, 24.0):
        clock.t = now
        assert coord.heartbeat("w1") == 1
        coord.reap()
        assert coord.counters["lease_expired"] == 0
    clock.t = 26.0                                              # beyond lease_start + max_hold: the last extension stops at 25
    coord.heartbeat("w1")
    coord.reap()
    assert coord.counters["lease_expired"] == 1 and coord.task(1).status == "queued"
    assert coord.status()["max_hold_seconds"] == 25


def test_default_max_hold_scales_with_the_lease():
    assert make_coord(lease_seconds=120).max_hold_seconds == 600
    assert make_coord(lease_seconds=2).max_hold_seconds == 60


def test_attempts_are_bounded_then_the_task_fails():
    coord = make_coord(max_attempts=2)
    admit(coord)
    tid = coord.submit(["poison"])
    for expected in (1, 2):
        [t] = coord.lease("w1")
        assert t["attempt"] == expected
        coord.fail("w1", tid, "boom")
    assert coord.task(tid).status == "failed" and "boom" in coord.task(tid).error and coord.counters["failed"] == 1
    assert coord.lease("w1") == []


def test_wrong_shape_results_are_rejected_and_retried():
    coord = make_coord()
    admit(coord)
    tid = coord.submit(["a", "b"])
    coord.lease("w1")
    with pytest.raises(ProtocolError, match="does not match 2 texts"):
        coord.complete("w1", tid, np.ones((1, 32), dtype=np.float32))
    assert coord.counters["rejected_results"] == 1 and coord.task(tid).status == "queued"
    coord.lease("w1")
    with pytest.raises(ProtocolError):
        coord.complete("w1", tid, np.ones((2, 7), dtype=np.float32))               # wrong dimension


def test_results_from_the_wrong_worker_or_state_are_ignored():
    coord = make_coord()
    admit(coord, "w1")
    admit(coord, "w2")
    tid = coord.submit(["a"])
    coord.lease("w1")
    assert not coord.complete("w2", tid, np.ones((1, 32), dtype=np.float32))
    assert not coord.complete("w1", 999, np.ones((1, 32), dtype=np.float32))
    coord.fail("w2", tid, "not mine")                                              # silently ignored
    assert coord.task(tid).status == "leased"


def test_wait_is_a_stall_timeout_that_resets_on_progress():
    clock = Clock()
    coord = make_coord(clock)
    admit(coord)
    ids = [coord.submit([str(i)]) for i in range(2)]
    t = threading.Thread(target=lambda: None)
    t.start()
    t.join()
    # Nothing finishes: the stall timer fires (the fake clock only advances when we say so).
    clock.t = 100.0

    class Bomb(Clock):
        pass

    with pytest.raises(DistributedStalled, match="no chunk finished"):
        coord.wait(ids, timeout=0.0)


def test_wait_returns_when_all_are_done_or_failed():
    coord = make_coord(max_attempts=1)
    admit(coord)
    a, b = coord.submit(["a"]), coord.submit(["b"])
    coord.lease("w1", 2)
    coord.complete("w1", a, np.ones((1, 32), dtype=np.float32))
    coord.fail("w1", b, "bad")
    coord.wait([a, b], timeout=1)


def test_cancel_forgets_tasks():
    coord = make_coord()
    admit(coord)
    ids = [coord.submit([str(i)]) for i in range(3)]
    coord.cancel(ids[:2])
    assert [t["task_id"] for t in coord.lease("w1", 9)] == [ids[2]]


def test_closed_coordinator_refuses_work_and_wakes_pollers():
    coord = make_coord()
    admit(coord)
    coord.close()
    assert coord.lease("w1", wait=5) == []
    with pytest.raises(DistributedError, match="closed"):
        coord.submit(["x"])


def test_status_reports_workers_and_throughput():
    coord = make_coord()
    admit(coord)
    tid = coord.submit(["a", "b"])
    coord.lease("w1")
    coord.complete("w1", tid, np.ones((2, 32), dtype=np.float32), 0.5)
    st = coord.status()
    w = st["workers"][0]
    assert w["id"] == "w1" and w["docs"] == 2 and w["docs_per_s"] == 4.0 and w["ready"]
    assert st["counters"]["completed"] == 1 and st["queued"] == 0
    json.dumps(st)


def test_validation_of_constructor_arguments():
    with pytest.raises(ValueError):
        Coordinator(lease_seconds=0)
    with pytest.raises(ValueError):
        Coordinator(max_attempts=0)


# ------------------------------------------------------------------ HTTP layer

@pytest.fixture
def served():
    coord = make_coord(lease_seconds=5)
    server = CoordinatorServer(coord, port=0).start()
    yield coord, server
    server.stop()


def http(url, path, payload=None, token=None, method=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url + path, data=data, headers=headers, method=method or ("POST" if data is not None else "GET"))
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_ping_and_status_over_http(served):
    coord, server = served
    assert http(server.url, "/v1/ping") == (200, {"ok": True, "version": 1})
    status, body = http(server.url, "/v1/status")
    assert status == 200 and body["queued"] == 0


def test_dispatch_error_handling(served):
    coord, server = served
    d = server.dispatch
    assert d("POST", "/v1/nope", {}, b"{}")[0] == 404
    assert d("PUT", "/v1/status", {}, b"")[0] == 405
    assert d("POST", "/v1/register", {}, b"{bad")[0] == 400
    assert d("POST", "/v1/register", {}, b"[1]")[0] == 400
    assert d("POST", "/v1/register", {}, b'{"version": 99, "worker_id": "w"}')[0] == 400
    assert d("POST", "/v1/lease", {}, b'{"worker_id": "ghost"}')[0] == 400
    assert d("POST", "/v1/result", {}, b'{"worker_id": "w"}')[0] == 400
    assert d("POST", "/v1/register", {}, b"x" * (65 * 1024 * 1024))[0] == 413


def test_token_is_enforced_but_ping_is_open():
    coord = make_coord()
    server = CoordinatorServer(coord, port=0, token="s3cret").start()
    try:
        assert http(server.url, "/v1/ping")[0] == 200
        assert http(server.url, "/v1/status")[0] == 401
        assert http(server.url, "/v1/status", token="wrong")[0] == 401
        assert http(server.url, "/v1/status", token="s3cret")[0] == 200
        assert http(server.url, "/v1/register", {"worker_id": "w"}, token="nope")[0] == 401
    finally:
        server.stop()


def test_non_loopback_bind_needs_a_token():
    with pytest.raises(ValueError, match="token"):
        CoordinatorServer(make_coord(), host="0.0.0.0", port=0)
    s = CoordinatorServer(make_coord(), host="0.0.0.0", port=0, token="t")
    assert s.url.startswith("http://127.0.0.1:")                # a wildcard bind is advertised as loopback for same-host tests
    s.httpd.server_close()


def test_corrupt_result_is_rejected_with_422_and_requeued(served):
    coord, server = served
    admit(coord)
    tid = coord.submit(["a", "b"])
    coord.lease("w1")
    bad = encode_vectors(np.ones((2, 32), dtype=np.float32))
    bad["sha256"] = "0" * 64
    status, body = http(server.url, "/v1/result", {"worker_id": "w1", "task_id": tid, "vectors": bad, "seconds": 0.1})
    assert status == 422 and body["requeued"] is True
    assert coord.task(tid).status == "queued" and coord.counters["rejected_results"] == 1


def test_wrong_shape_result_over_http(served):
    coord, server = served
    admit(coord)
    tid = coord.submit(["a", "b"])
    coord.lease("w1")
    status, body = http(server.url, "/v1/result", {"worker_id": "w1", "task_id": tid, "vectors": encode_vectors(np.ones((1, 32), dtype=np.float32))})
    assert status == 422 and coord.task(tid).status == "queued"


def test_negative_or_nan_seconds_are_rejected(served):
    coord, server = served
    admit(coord)
    tid = coord.submit(["a"])
    coord.lease("w1")
    status, _ = http(server.url, "/v1/result", {"worker_id": "w1", "task_id": tid, "vectors": encode_vectors(np.ones((1, 32), dtype=np.float32)), "seconds": -1})
    assert status == 400


# ------------------------------------------------------------------ workers + embedder end to end (real HTTP)

class Cluster:
    def __init__(self, n_workers=2, *, use_local=False, chunk_size=8, worker_embedders=None, lease=30, **emb_kw):
        self.local = HashEmbedder()
        probe = self.local.embed_many_array(list(PROBE_TEXTS))
        self.coord = Coordinator(dim=probe.shape[1], probe_vectors=probe, lease_seconds=lease, max_hold_seconds=lease * 2.5)
        self.server = CoordinatorServer(self.coord, port=0).start()
        embs = worker_embedders or [HashEmbedder() for _ in range(n_workers)]
        self.workers = [RemoteWorker(self.server.url, e, name=f"w{i}", poll_wait=0.3) for i, e in enumerate(embs)]
        self.threads = [threading.Thread(target=w.run, daemon=True) for w in self.workers]
        [t.start() for t in self.threads]
        self.embedder = DistributedEmbedder(self.local, self.coord, chunk_size=chunk_size, use_local=use_local, **emb_kw)
        self.wait_ready(n_workers)

    def wait_ready(self, n, timeout=20):
        end = time.time() + timeout
        while self.coord.ready_workers(include_local=False) < n and time.time() < end:
            time.sleep(0.02)
        assert self.coord.ready_workers(include_local=False) >= n

    def close(self):
        self.embedder.close()
        [w.stop() for w in self.workers]
        self.server.stop()
        [t.join(timeout=5) for t in self.threads]


@pytest.fixture
def cluster():
    made = []

    def build(*a, **kw):
        c = Cluster(*a, **kw)
        made.append(c)
        return c

    yield build
    for c in made:
        c.close()


def texts(n):
    return [f"passage {i} " + "word " * (i % 17) for i in range(n)]


def test_results_match_local_embedding_and_keep_input_order(cluster):
    c = cluster(3, chunk_size=7)
    t = texts(100)
    got = c.embedder.embed_many_array(t)
    assert got.shape == (100, 32) and got.dtype == np.float32
    assert np.array_equal(got, HashEmbedder().embed_many_array(t))


class _Rendezvous(HashEmbedder):
    """Holds its first real chunk until every party has one, so scheduling luck cannot starve a worker.

    The admission probe also goes through the embedder, so only test passages take part.
    """

    def __init__(self, barrier):
        super().__init__()
        self.barrier, self.met = barrier, False

    def embed_many_array(self, texts, batch_size=None):
        if not self.met and texts and texts[0].startswith("passage "):
            self.met = True
            self.barrier.wait()          # BrokenBarrierError after the timeout: a real failure
        return super().embed_many_array(texts, batch_size)


def test_work_is_actually_spread_over_workers(cluster):
    barrier = threading.Barrier(3, timeout=20)
    c = cluster(3, chunk_size=4, worker_embedders=[_Rendezvous(barrier) for _ in range(3)])
    c.embedder.embed_many_array(texts(240))
    done = [w["chunks"] for w in c.coord.status()["workers"]]
    assert len(done) == 3 and all(n > 0 for n in done) and sum(done) == 60


def test_local_embedder_participates_when_enabled(cluster):
    barrier = threading.Barrier(2, timeout=20)
    c = cluster(1, use_local=True, chunk_size=2, worker_embedders=[_Rendezvous(barrier)])
    c.embedder.local = _Rendezvous(barrier)
    got = c.embedder.embed_many_array(texts(120))
    assert np.array_equal(got, HashEmbedder().embed_many_array(texts(120)))
    assert c.embedder.local_chunks > 0 and any(w["chunks"] > 0 for w in c.coord.status()["workers"] if w["id"] != LOCAL)


def test_local_alone_works_with_no_workers(cluster):
    c = cluster(0, use_local=True, chunk_size=5)
    assert np.array_equal(c.embedder.embed_many_array(texts(33)), HashEmbedder().embed_many_array(texts(33)))


def test_no_workers_and_no_local_stalls_with_a_clear_error(cluster):
    c = cluster(0, use_local=False, chunk_size=5, stall_timeout=0.6)
    with pytest.raises(DistributedStalled, match="0 remote worker"):
        c.embedder.embed_many_array(texts(10))
    assert c.coord.status()["queued"] == 0                       # the abandoned chunks were cancelled


def test_batch_size_is_forwarded_to_workers(cluster):
    seen = []

    class Spy(HashEmbedder):
        def embed_many_array(self, texts, batch_size=None):
            seen.append(batch_size)
            return super().embed_many_array(texts, batch_size)

    c = cluster(1, worker_embedders=[Spy()], chunk_size=10)
    c.embedder.embed_many_array(texts(20), batch_size=4)
    assert 4 in seen


def test_embedder_passthrough_and_edge_cases(cluster):
    c = cluster(1, use_local=True)
    assert c.embedder.dim == 32                                  # attribute of the wrapped embedder
    assert c.embedder.embed_many_array([]).shape[0] == 0
    assert len(c.embedder.embed("one")) == 32 and len(c.embedder.embed_many(["a", "b"])) == 2
    with pytest.raises(ValueError):
        DistributedEmbedder(HashEmbedder(), Coordinator(), chunk_size=0)


def test_a_worker_with_a_different_model_is_refused_and_never_gets_work(cluster):
    c = cluster(1, chunk_size=4)
    bad = RemoteWorker(c.server.url, HashEmbedder(salt="other"), name="imposter", poll_wait=0.2)
    with pytest.raises(WorkerRejected, match="model mismatch"):
        bad.run()
    assert np.array_equal(c.embedder.embed_many_array(texts(20)), HashEmbedder().embed_many_array(texts(20)))
    names = {w["name"]: w for w in c.coord.status()["workers"]}
    assert names["imposter"]["chunks"] == 0 and names["imposter"]["rejected"]


def test_a_wrong_token_is_a_clear_refusal():
    coord = make_coord()
    server = CoordinatorServer(coord, port=0, token="right").start()
    try:
        with pytest.raises(WorkerRejected, match="token"):
            RemoteWorker(server.url, HashEmbedder(), token="wrong").run()
    finally:
        server.stop()


class Dying(HashEmbedder):
    """Leases work, then never answers (a computer that lost power)."""

    def embed_many_array(self, texts, batch_size=None):
        if len(texts) > 5:                                   # real chunks, not the registration probe
            time.sleep(60)
        return super().embed_many_array(texts, batch_size)


def test_a_dead_worker_is_covered_by_the_others(cluster):
    c = cluster(1, worker_embedders=[HashEmbedder()], chunk_size=6, lease=0.8)
    zombie = RemoteWorker(c.server.url, Dying(), name="zombie", poll_wait=0.2)
    zt = threading.Thread(target=zombie.run, daemon=True)
    zt.start()
    c.wait_ready(2)
    t = texts(120)
    got = c.embedder.embed_many_array(t)
    assert np.array_equal(got, HashEmbedder().embed_many_array(t))                 # every chunk eventually embedded, in order
    st = c.coord.status()
    assert st["counters"]["lease_expired"] >= 1 and st["counters"]["completed"] == 20
    zombie.stop()


def test_heartbeats_keep_a_slow_chunk_alive(cluster):
    class Slow(HashEmbedder):
        def embed_many_array(self, texts, batch_size=None):
            if len(texts) > 5:
                time.sleep(1.4)                              # longer than the lease
            return super().embed_many_array(texts, batch_size)

    c = cluster(1, worker_embedders=[Slow()], chunk_size=6, lease=1.0)
    got = c.embedder.embed_many_array(texts(6))
    assert np.array_equal(got, HashEmbedder().embed_many_array(texts(6)))
    assert c.coord.counters["lease_expired"] == 0 and c.coord.counters["requeued"] == 0


def test_a_poisonous_chunk_falls_back_to_the_local_embedder(cluster):
    class Exploding(HashEmbedder):
        def embed_many_array(self, texts, batch_size=None):
            if any("POISON" in t for t in texts):
                raise RuntimeError("cannot embed this")
            return super().embed_many_array(texts, batch_size)

    t = texts(20)
    t[7] = "POISON"
    c = cluster(1, worker_embedders=[Exploding()], use_local=False, chunk_size=4)
    c.coord.max_attempts = 2
    c.embedder.use_local = True                               # the last-resort fallback is the local embedder
    got = c.embedder.embed_many_array(t)
    assert np.array_equal(got, HashEmbedder().embed_many_array(t)) and c.embedder.fallback_chunks == 1


def test_a_poisonous_chunk_raises_without_a_local_fallback(cluster):
    class Exploding(HashEmbedder):
        def embed_many_array(self, texts, batch_size=None):
            if any("POISON" in t for t in texts):
                raise RuntimeError("cannot embed this")
            return super().embed_many_array(texts, batch_size)

    c = cluster(1, worker_embedders=[Exploding()], use_local=False, chunk_size=4)
    c.coord.max_attempts = 2
    with pytest.raises(DistributedError, match="failed after 2 attempt"):
        c.embedder.embed_many_array(["ok", "POISON", "fine", "fine"])


def test_workers_survive_a_coordinator_that_starts_late():
    coord = make_coord(lease_seconds=5)
    probe_port = CoordinatorServer(coord, port=0)
    port = probe_port.port
    probe_port.httpd.server_close()
    worker = RemoteWorker(f"http://127.0.0.1:{port}", HashEmbedder(), poll_wait=0.2, backoff_max=0.3)
    t = threading.Thread(target=worker.run, daemon=True)
    t.start()
    time.sleep(0.7)                                            # worker is retrying against a closed port
    server = CoordinatorServer(coord, port=port).start()
    try:
        end = time.time() + 15
        while coord.ready_workers(include_local=False) < 1 and time.time() < end:
            time.sleep(0.05)
        assert coord.ready_workers(include_local=False) == 1 and worker.stats["errors"] >= 1
    finally:
        worker.stop()
        server.stop()


def test_a_worker_rejoins_after_the_coordinator_restarts_state():
    coord = make_coord()
    server = CoordinatorServer(coord, port=0).start()
    worker = RemoteWorker(server.url, HashEmbedder(), poll_wait=0.2)
    t = threading.Thread(target=worker.run, daemon=True)
    t.start()
    try:
        end = time.time() + 15
        while coord.ready_workers(include_local=False) < 1 and time.time() < end:
            time.sleep(0.02)
        with coord._cond:
            coord._workers.clear()                              # coordinator "forgets" everyone (restart)
        end = time.time() + 15
        while coord.ready_workers(include_local=False) < 1 and time.time() < end:
            time.sleep(0.05)
        assert coord.ready_workers(include_local=False) == 1
    finally:
        worker.stop()
        server.stop()


def test_worker_exits_cleanly_when_idle_or_when_the_coordinator_closes():
    coord = make_coord()
    server = CoordinatorServer(coord, port=0).start()
    idle = RemoteWorker(server.url, HashEmbedder(), poll_wait=0.2)
    assert idle.run(max_idle=0.5)["chunks"] == 0
    closing = RemoteWorker(server.url, HashEmbedder(), poll_wait=0.2)
    t = threading.Thread(target=closing.run, daemon=True)
    t.start()
    time.sleep(0.4)
    coord.close()
    t.join(timeout=10)
    assert not t.is_alive()
    server.httpd.shutdown()
    server.httpd.server_close()


def test_concurrent_callers_get_their_own_results(cluster):
    c = cluster(3, chunk_size=5)
    inputs = {i: [f"caller {i} text {j}" for j in range(40)] for i in range(4)}
    out = {}

    def call(i):
        out[i] = c.embedder.embed_many_array(inputs[i])

    threads = [threading.Thread(target=call, args=(i,)) for i in inputs]
    [t.start() for t in threads]
    [t.join(timeout=60) for t in threads]
    for i, t in inputs.items():
        assert np.array_equal(out[i], HashEmbedder().embed_many_array(t)), i


# ------------------------------------------------------------------ through the real ingestion pipeline

def test_pipeline_output_is_identical_with_distributed_embedding(monkeypatch, tmp_path):
    from _massingest_helpers import FakeVectorStore, RecordingEmbedder, load_runtime, text_vector
    from test_massingest_pipeline import Rig

    runtime = load_runtime(monkeypatch)
    local_rig = Rig(runtime, tmp_path, monkeypatch, n=40, name="local")
    local_rig.run()

    dist_rig = Rig(runtime, tmp_path, monkeypatch, n=40, name="dist")
    texts_probe = list(PROBE_TEXTS)
    base = RecordingEmbedder()
    probe = base.embed_many_array(texts_probe)
    coord = Coordinator(dim=probe.shape[1], probe_vectors=probe, lease_seconds=30)
    server = CoordinatorServer(coord, port=0).start()
    workers = [RemoteWorker(server.url, RecordingEmbedder(), name=f"w{i}", poll_wait=0.2) for i in range(2)]
    threads = [threading.Thread(target=w.run, daemon=True) for w in workers]
    [t.start() for t in threads]
    end = time.time() + 20
    while coord.ready_workers(include_local=False) < 2 and time.time() < end:
        time.sleep(0.02)
    emb = DistributedEmbedder(RecordingEmbedder(), coord, chunk_size=4, use_local=False)
    dist_rig.embedder = emb
    try:
        report = dist_rig.run()
    finally:
        emb.close()
        [w.stop() for w in workers]
        server.stop()
    assert report.committed_total == 40
    assert [m["text"] for m in local_rig.db.memories()] == [m["text"] for m in dist_rig.db.memories()]
    lv, dv = local_rig.vectors_by_memory_id(), dist_rig.vectors_by_memory_id()
    assert sorted(lv) == sorted(dv)
    for key in lv:
        assert np.allclose(lv[key], dv[key])
    assert sum(w["chunks"] for w in coord.status()["workers"]) > 0


# ------------------------------------------------------------------ attach / settings

class FakeSystem:
    def __init__(self):
        self.embedder = HashEmbedder()


def test_maybe_attach_is_a_no_op_when_disabled():
    import types
    system = FakeSystem()
    original = system.embedder
    assert maybe_attach(system, types.SimpleNamespace(DIST_ENABLED=False)) is None
    assert maybe_attach(system, types.SimpleNamespace()) is None
    assert system.embedder is original


def test_maybe_attach_wires_the_embedder_and_closes_cleanly():
    import types
    system = FakeSystem()
    original = system.embedder
    logs = []
    handle = maybe_attach(system, types.SimpleNamespace(DIST_ENABLED=True, DIST_BIND_PORT=0, DIST_CHUNK_SIZE=8,
                                                       DIST_FALLBACK_LOCAL=True, DIST_LEASE_SECONDS=30), log=logs.append)
    try:
        assert isinstance(system.embedder, DistributedEmbedder) and handle.original_embedder is original
        assert any("python3 -m distributed worker --coordinator http://127.0.0.1:" in line for line in logs)
        got = system.embedder.embed_many_array(texts(25))
        assert np.array_equal(got, HashEmbedder().embed_many_array(texts(25)))
        worker = RemoteWorker(handle.url, HashEmbedder(), poll_wait=0.2)
        t = threading.Thread(target=worker.run, daemon=True)
        t.start()
        end = time.time() + 15
        while handle.coordinator.ready_workers(include_local=False) < 1 and time.time() < end:
            time.sleep(0.02)
        assert handle.status()["workers"]
        worker.stop()
    finally:
        handle.close()
    assert system.embedder is original


def test_non_loopback_attach_requires_a_token():
    import types
    with pytest.raises(ValueError, match="DIST_TOKEN"):
        maybe_attach(FakeSystem(), types.SimpleNamespace(DIST_ENABLED=True, DIST_BIND_HOST="0.0.0.0"))
    with pytest.raises(ValueError, match="DIST_TOKEN"):
        attach_distributed(FakeSystem(), host="0.0.0.0", port=0)


def test_min_workers_waits_then_gives_up():
    system = FakeSystem()
    logs = []
    started = time.time()
    handle = attach_distributed(system, port=0, min_workers=2, wait_timeout=0.5, log=logs.append)
    try:
        assert time.time() - started >= 0.5 and any("only 0/2 worker(s) joined" in line for line in logs)
    finally:
        handle.close()


def test_settings_declare_the_distributed_knobs_and_ingestion_calls_the_hook():
    from hub.configview import load_schema
    by = {f.name: f for f in load_schema(REPO)}
    assert by["DIST_ENABLED"].default is False and by["DIST_BIND_HOST"].default == "127.0.0.1" and by["DIST_TOKEN"].default == ""
    assert by["DIST_CHUNK_SIZE"].default == 128 and by["DIST_FALLBACK_LOCAL"].default is True
    src = (REPO / "massingest" / "cli.py").read_text()
    assert src.count("maybe_attach(system, settings)") == 1 and "from distributed.attach import maybe_attach" in src


def test_cli_selftest_and_status(capsys):
    from distributed.__main__ import main
    assert main(["selftest", "--workers", "2"]) == 0
    assert "selftest: OK" in capsys.readouterr().out
    coord = make_coord()
    server = CoordinatorServer(coord, port=0).start()
    try:
        assert main(["status", "--url", server.url]) == 0
        assert "queued=0" in capsys.readouterr().out
        assert main(["status", "--url", server.url, "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["queued"] == 0
    finally:
        server.stop()
    assert main(["status", "--url", "http://127.0.0.1:9"]) == 2
