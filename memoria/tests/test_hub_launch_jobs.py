"""Launch planning, the subprocess job manager, and live progress parsing."""
import json
import os
import sys
import textwrap
import time
from pathlib import Path

import pytest

from hub.configview import ConfigService
from hub.jobs import JobError, JobManager
from hub.launch import LaunchPlan, plan_launch
from hub.progress import ProgressTracker

REPO = Path(__file__).resolve().parent.parent


def big_source(root):
    """A 1 GiB sparse file: large enough for the bulk defaults, no disk used."""
    root.mkdir(parents=True, exist_ok=True)
    f = root / "big.jsonl"
    with f.open("wb") as handle:
        handle.truncate(1 << 30)
    return f


@pytest.fixture
def cfg(tmp_path):
    return ConfigService(REPO, user_config_path=tmp_path / "none.toml", environ={})


def plan(adapter, values, cfg, **kw):
    return plan_launch(adapter, values, repo_root=REPO, config=cfg, environ=kw.pop("environ", {}), **kw)


# ------------------------------------------------------------------ plan_launch

def test_large_source_gets_the_bulk_profile_by_default(tmp_path, cfg):
    p = plan("massingest", {"source": str(big_source(tmp_path / "b"))}, cfg)
    assert p.bulk_detected and p.profiles == ["bulk_ingest"]
    assert p.env["MEMORY_CONFIG_PROFILES"] == "bulk_ingest"
    assert "bulk_ingest" in p.profile_reason


def test_small_run_gets_no_profile(tmp_path, cfg):
    f = tmp_path / "c.tsv"
    f.write_text("a\tb\n")
    p = plan("massingest", {"source": str(f)}, cfg)
    assert p.profiles is None and "MEMORY_CONFIG_PROFILES" not in p.env and not p.bulk_detected


def test_explicit_selection_beats_the_default(tmp_path, cfg):
    big = str(big_source(tmp_path / "b"))
    none = plan("massingest", {"source": big}, cfg, profiles=[])
    assert none.profiles == [] and none.env["MEMORY_CONFIG_PROFILES"] == ""
    assert plan("massingest", {"source": big}, cfg, profiles=["bulk_ingest"]).profiles == ["bulk_ingest"]


def test_process_environment_beats_the_default(tmp_path, cfg):
    p = plan("massingest", {"source": str(big_source(tmp_path / "b"))}, cfg, environ={"MEMORY_CONFIG_PROFILES": "other"})
    assert p.profiles is None and "MEMORY_CONFIG_PROFILES" not in p.env


def test_user_toml_profiles_are_preserved_and_win(tmp_path):
    toml = tmp_path / "c.toml"
    toml.write_text('CONFIG_PROFILES = ["bulk_ingest"]\n')
    c = ConfigService(REPO, user_config_path=toml, environ={})
    p = plan("massingest", {"source": str(big_source(tmp_path / "b"))}, c)
    assert p.profiles == ["bulk_ingest"]


def test_overrides_become_env(tmp_path, cfg):
    f = tmp_path / "c.tsv"
    f.write_text("a\tb\n")
    p = plan("massingest", {"source": str(f)}, cfg, overrides={"TOP_K": "25", "USE_BM25": False})
    assert p.env["MEMORY_TOP_K"] == "25" and p.env["MEMORY_USE_BM25"] == "false"


def test_bad_inputs_become_plan_errors_not_exceptions(tmp_path, cfg):
    p = plan("longmemeval", {"dataset": str(tmp_path / "missing.json")}, cfg)
    assert not p.ok and any("not found" in e for e in p.errors)
    q = plan("massingest", {"source": str(tmp_path)}, cfg, profiles=["ghost"])
    assert any("Unknown settings profile" in e for e in q.errors)
    r = plan("massingest", {}, cfg, overrides={"NOPE": 1})
    assert any("Unknown setting" in e for e in r.errors)


def test_settings_unaware_tools_warn_about_overrides(tmp_path, cfg):
    f = tmp_path / "c.tsv"
    f.write_text("a\tb\n")
    p = plan("massingest_inspect", {"source": str(f)}, cfg, overrides={"TOP_K": 3})
    assert any("ignores settings" in w["message"] for w in p.warnings) and "MEMORY_TOP_K" not in p.env


def test_large_ingest_preflight_blocks_bm25(tmp_path, cfg):
    p = plan("massingest", {"source": str(big_source(tmp_path / "b"))}, cfg, overrides={"USE_BM25": True})
    assert any(w["setting"] == "USE_BM25" and w["level"] == "error" for w in p.warnings) and not p.ok


def test_events_flag_is_appended_only_when_requested(tmp_path, cfg):
    f = tmp_path / "c.tsv"
    f.write_text("a\tb\n")
    base = plan("massingest", {"source": str(f)}, cfg)
    assert "--events-jsonl" not in base.command
    with_events = plan("massingest", {"source": str(f)}, cfg, events_path="@EVENTS@")
    assert with_events.command[-2:] == ["--events-jsonl", "@EVENTS@"]


def test_plan_serialises(tmp_path, cfg):
    f = tmp_path / "c.tsv"
    f.write_text("a\tb\n")
    d = plan("massingest", {"source": str(f)}, cfg).as_dict()
    json.dumps(d)
    assert d["shell"].startswith("python3 -u -m massingest ingest")


# ------------------------------------------------------------------ job manager (real subprocesses)

def mkplan(tmp_path, code, *extra, env=None, events=None):
    cmd = [sys.executable, "-u", "-c", textwrap.dedent(code), *extra]
    return LaunchPlan(adapter="selftest", title="t", command=cmd, env=env or {}, cwd=str(tmp_path), profiles=None,
                      events_path=events)


@pytest.fixture
def mgr(tmp_path):
    m = JobManager(tmp_path / "home", max_concurrent=2)
    yield m
    for job_id in list(m._running):
        m.cancel(job_id, grace=0.5, wait=True)


def wait_for(cond, timeout=15.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_successful_job_streams_logs_and_persists(tmp_path, mgr):
    job = mgr.start(mkplan(tmp_path, "print('hello'); print('world')"), label="ok")
    mgr.wait(job.id, 15)
    j = mgr.get(job.id)
    assert j.status == "succeeded" and j.returncode == 0 and j.finished
    assert mgr.tail(job.id)["lines"] == ["hello", "world"]
    assert (Path(j.dir) / "log.txt").read_text() == "hello\nworld\n"
    assert json.loads((Path(j.dir) / "meta.json").read_text())["status"] == "succeeded"


def test_failed_job_status_and_exit_code(tmp_path, mgr):
    job = mgr.start(mkplan(tmp_path, "import sys; print('boom'); sys.exit(3)"))
    mgr.wait(job.id, 15)
    assert mgr.get(job.id).status == "failed" and mgr.get(job.id).returncode == 3


def test_environment_reaches_the_child(tmp_path, mgr):
    job = mgr.start(mkplan(tmp_path, "import os; print(os.environ['MEMORY_TOP_K'], os.environ['PYTHONUNBUFFERED'])", env={"MEMORY_TOP_K": "42"}))
    mgr.wait(job.id, 15)
    assert mgr.tail(job.id)["lines"] == ["42 1"]


def test_tail_pages_by_line_number(tmp_path, mgr):
    job = mgr.start(mkplan(tmp_path, "[print(i) for i in range(10)]"))
    mgr.wait(job.id, 15)
    first = mgr.tail(job.id, since=0, limit=4)
    assert first["lines"] == ["0", "1", "2", "3"] and first["next"] == 4
    assert mgr.tail(job.id, since=first["next"])["lines"] == [str(i) for i in range(4, 10)]


def test_concurrency_limit(tmp_path):
    m = JobManager(tmp_path / "home", max_concurrent=1)
    a = m.start(mkplan(tmp_path, "import time; time.sleep(30)"))
    with pytest.raises(JobError, match="already running"):
        m.start(mkplan(tmp_path, "print(1)"))
    m.cancel(a.id, grace=0.5, wait=True)


def test_refuses_plans_with_errors(tmp_path, mgr):
    bad = mkplan(tmp_path, "print(1)")
    bad.errors.append("nope")
    with pytest.raises(JobError, match="nope"):
        mgr.start(bad)


def test_unstartable_command_is_recorded_as_failed(tmp_path, mgr):
    p = LaunchPlan(adapter="selftest", title="t", command=["/definitely/not/a/binary"], env={}, cwd=str(tmp_path), profiles=None)
    with pytest.raises(JobError, match="could not start"):
        mgr.start(p)
    assert mgr.list()[0]["status"] == "failed"


GRACEFUL = """
import signal, sys, time
def stop(*_):
    print('graceful stop', flush=True); sys.exit(0)
signal.signal(signal.SIGINT, stop)
print('ready', flush=True)
time.sleep(60)
"""


def test_cancel_sends_sigint_so_adapters_can_checkpoint(tmp_path, mgr):
    job = mgr.start(mkplan(tmp_path, GRACEFUL))
    assert wait_for(lambda: "ready" in mgr.tail(job.id)["lines"])
    mgr.cancel(job.id, grace=10, wait=True)
    mgr.wait(job.id, 15)
    j = mgr.get(job.id)
    assert j.status == "cancelled" and j.cancel_requested
    assert "graceful stop" in mgr.tail(job.id)["lines"]


STUBBORN = """
import signal, time
signal.signal(signal.SIGINT, signal.SIG_IGN)
print('ready', flush=True)
time.sleep(60)
"""


def test_cancel_escalates_when_sigint_is_ignored(tmp_path, mgr):
    job = mgr.start(mkplan(tmp_path, STUBBORN))
    assert wait_for(lambda: "ready" in mgr.tail(job.id)["lines"])
    started = time.time()
    mgr.cancel(job.id, grace=0.5, wait=True)
    mgr.wait(job.id, 20)
    assert mgr.get(job.id).status == "cancelled" and time.time() - started < 20


def test_cancel_kills_the_whole_process_group(tmp_path, mgr):
    code = """
    import subprocess, sys, time
    child = subprocess.Popen([sys.executable, '-c', 'import time; print(\\"child\\", flush=True); time.sleep(60)'])
    print('pid', child.pid, flush=True)
    time.sleep(60)
    """
    job = mgr.start(mkplan(tmp_path, code))
    assert wait_for(lambda: any(l.startswith("pid ") for l in mgr.tail(job.id)["lines"]))
    child_pid = int(next(l for l in mgr.tail(job.id)["lines"] if l.startswith("pid ")).split()[1])
    mgr.cancel(job.id, grace=0.5, wait=True)
    mgr.wait(job.id, 20)

    def dead():
        try:
            os.kill(child_pid, 0)
            with open(f"/proc/{child_pid}/status") as h:          # zombie counts as dead
                return "Z (zombie)" in h.read()
        except (ProcessLookupError, FileNotFoundError):
            return True
    assert wait_for(dead, 10)


def test_history_survives_restart_and_running_jobs_are_marked_lost(tmp_path):
    home = tmp_path / "home"
    m1 = JobManager(home)
    done = m1.start(mkplan(tmp_path, "print('x')"))
    m1.wait(done.id, 15)
    running = m1.start(mkplan(tmp_path, "import time; time.sleep(60)"))
    # simulate a hub crash: a fresh manager sees the on-disk state
    m2 = JobManager(home)
    assert m2.get(done.id).status == "succeeded"
    assert m2.get(running.id).status == "lost" and "restarted" in m2.get(running.id).error
    assert m2.tail(done.id)["lines"] == ["x"]
    m1.cancel(running.id, grace=0.5, wait=True)


def test_remove_requires_a_finished_job(tmp_path, mgr):
    job = mgr.start(mkplan(tmp_path, "import time; time.sleep(30)"))
    with pytest.raises(JobError, match="cancel it first"):
        mgr.remove(job.id)
    mgr.cancel(job.id, grace=0.5, wait=True)
    mgr.wait(job.id, 20)
    mgr.remove(job.id)
    with pytest.raises(JobError, match="unknown job"):
        mgr.get(job.id)
    assert not Path(job.dir).exists()


def test_structured_events_feed_progress(tmp_path, mgr):
    code = """
    import json, sys, time
    path = sys.argv[-1]
    with open(path, 'a') as h:
        h.write(json.dumps({'type': 'progress', 'ts': time.time(), 'committed': 5120, 'total': 10240, 'pct': 50.0,
                            'rate': 123.4, 'eta': '1m', 'embed_rate': 99.0, 'completed_shards': 3,
                            'window': {'docs_per_s': 120.0, 'shares': {'embed': 0.8, 'journal_write': 0.1}, 'db_hidden_pct': 90.0}}) + chr(10))
        h.write(json.dumps({'type': 'done', 'stored': 5120, 'committed_total': 5120, 'elapsed_s': 41.5, 'docs_per_s': 123.4,
                            'critical_path': {'rows': [], 'unaccounted_s': 0, 'unaccounted_pct': 0}}) + chr(10))
    print('finished')
    """
    job = mgr.start(mkplan(tmp_path, code, "--events-jsonl", "@EVENTS@", events="@EVENTS@"), parser="massingest")
    mgr.wait(job.id, 15)
    state = mgr.progress(job.id)["state"]
    assert state["committed"] == 5120 and state["pct"] == 50.0 and state["embed_rate"] == 99.0
    assert state["main_thread"] == {"embed": 80.0, "journal_write": 10.0} and state["db_hidden_pct"] == 90.0
    assert state["done_event"]["stored"] == 5120 and "critical_path" in state
    assert Path(mgr.get(job.id).events_path).name == "events.jsonl" and "@EVENTS@" not in mgr.get(job.id).command


def test_progress_for_a_finished_job_is_rebuilt_from_its_log(tmp_path, mgr):
    job = mgr.start(mkplan(tmp_path, "print('       Overall progress : 100/200 (50.00%)'); print('       Active throughput: 12.5 committed docs/sec')"), parser="massingest")
    mgr.wait(job.id, 15)
    state = JobManager(tmp_path / "home").progress(job.id)["state"]
    assert state["committed"] == 100 and state["pct"] == 50.0 and state["rate"] == 12.5


# ------------------------------------------------------------------ progress parsing

INGEST_BLOCK = """
[INGEST] COMMIT CONFIRMED | 12:00:00
       Overall progress : 1,234,567/100,000,000 (12.35%)
       Completed shards : 2
       Shard progress   : 234,567/500,000 (46.91%) [open]
       Active throughput: 127.3 committed docs/sec
       Estimated remain : 12d 3h 4m
       Embedded         : 1,200,000 docs / 9,400.50s / 127.6 docs/sec
       SQLite committed : 1,234,567 docs / 800.25s (wait 1.00s)
       FAISS stored     : 1,234,567 vectors / 55.10s
       Window           : 5,120 docs in 40.2s = 127.4 docs/sec (ONNX 130.0 docs/sec while embedding)
       Main-thread time : embed 91% | journal_write 4% | fts5 2% | other 1%
       DB hidden behind embed: 97% (db 30.00s, blocked 0.90s)
"""


def test_ingest_progress_block_is_parsed():
    t = ProgressTracker("massingest")
    for line in INGEST_BLOCK.splitlines():
        t.feed(line)
    s = t.snapshot()["state"]
    assert s["committed"] == 1234567 and s["total"] == 10000000 and s["pct"] == 12.35
    assert s["completed_shards"] == 2 and s["shard_pct"] == 46.91 and s["rate"] == 127.3 and s["eta"] == "12d 3h 4m"
    assert s["embedded_docs"] == 1200000 and s["embed_rate"] == 127.6 and s["db_docs"] == 1234567 and s["faiss_docs"] == 1234567
    assert s["window_rate"] == 127.4 and s["main_thread"] == {"embed": 91.0, "journal_write": 4.0, "fts5": 2.0, "other": 1.0}
    assert s["db_hidden_pct"] == 97.0
    snap = t.snapshot()
    assert snap["series"][-1]["rate"] == 127.3 and snap["windows"]


def test_generic_progress_and_metrics():
    t = ProgressTracker("generic")
    for line in ["starting", "[12/50] question q12", "Recall@1: 0.898", "Recall@5 = 97.9%", "MRR@10 0.51"]:
        t.feed(line)
    snap = t.snapshot()
    assert snap["state"]["done"] == 12 and snap["state"]["total"] == 50 and snap["state"]["pct"] == 24.0
    assert snap["metrics"]["Recall@1"] == "0.898" and snap["metrics"]["Recall@5"] == "97.9%" and "MRR@10" in snap["metrics"]
    assert snap["last_line"] == "MRR@10 0.51"


def test_unrecognised_output_never_raises():
    t = ProgressTracker("massingest")
    for line in ["", "\x00\x01 garbage", "Overall progress : nonsense", "x" * 10000]:
        t.feed(line)
    assert t.snapshot()["state"]["lines"] == 4


def test_series_is_bounded():
    t = ProgressTracker("massingest", series_len=5)
    for i in range(50):
        t.feed(f"       Active throughput: {i}.0 committed docs/sec")
    assert len(t.snapshot()["series"]) == 5
