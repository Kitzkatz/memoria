"""Subprocess job manager: run adapters, stream their output, cancel them, remember them."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional

from massingest.events import read_events

from .launch import LaunchPlan
from .progress import ProgressTracker
from .state import atomic_write_json, read_json

TERMINAL = ("succeeded", "failed", "cancelled", "lost")
LOG_RING = 5000


class JobError(RuntimeError):
    pass


@dataclass
class Job:
    id: str
    adapter: str
    title: str
    label: str
    command: List[str]
    status: str = "starting"
    created: float = field(default_factory=time.time)
    started: Optional[float] = None
    finished: Optional[float] = None
    returncode: Optional[int] = None
    pid: Optional[int] = None
    dir: str = ""
    profiles: Optional[List[str]] = None
    overrides: Dict[str, Any] = field(default_factory=dict)
    values: Dict[str, Any] = field(default_factory=dict)
    env: Dict[str, str] = field(default_factory=dict)
    events_path: Optional[str] = None
    parser: str = "generic"
    cancel_requested: bool = False
    error: Optional[str] = None

    def meta(self) -> dict:
        d = {k: getattr(self, k) for k in (
            "id", "adapter", "title", "label", "command", "status", "created", "started", "finished",
            "returncode", "pid", "dir", "profiles", "overrides", "values", "env", "events_path", "parser",
            "cancel_requested", "error")}
        d["elapsed"] = ((self.finished or time.time()) - self.started) if self.started else 0.0
        return d


class _Running:
    def __init__(self, job: Job, proc, tracker: ProgressTracker):
        self.job = job
        self.proc = proc
        self.tracker = tracker
        self.lines: Deque[str] = deque(maxlen=LOG_RING)
        self.total_lines = 0
        self.lock = threading.Lock()
        self.threads: List[threading.Thread] = []


class JobManager:
    def __init__(self, home, *, max_concurrent: int = 2, popen: Callable = subprocess.Popen, repo_root=None):
        self.home = Path(home)
        self.jobs_dir = self.home / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.max_concurrent = max_concurrent
        self._popen = popen
        self.repo_root = Path(repo_root) if repo_root else None
        self._lock = threading.RLock()
        self._running: Dict[str, _Running] = {}
        self._jobs: Dict[str, Job] = {}
        self._load_history()

    # ---- persistence --------------------------------------------------
    def _load_history(self) -> None:
        for meta_path in sorted(self.jobs_dir.glob("*/meta.json")):
            meta = read_json(meta_path)
            if not isinstance(meta, dict) or "id" not in meta:
                continue
            allowed = {k: meta[k] for k in Job.__dataclass_fields__ if k in meta}
            job = Job(**allowed)
            if job.status not in TERMINAL:
                job.status = "lost"
                job.error = "hub restarted while this job was running (the process may still be alive)"
                job.finished = job.finished or time.time()
                self._persist(job)
            self._jobs[job.id] = job

    def _persist(self, job: Job) -> None:
        if job.dir:
            atomic_write_json(Path(job.dir) / "meta.json", job.meta())

    # ---- start --------------------------------------------------------
    def active_count(self) -> int:
        with self._lock:
            return sum(1 for j in self._jobs.values() if j.status in ("starting", "running", "cancelling"))

    def start(self, plan: LaunchPlan, *, label: str = "", parser: str = "generic", extra_env: Optional[Dict[str, str]] = None) -> Job:
        if not plan.ok:
            raise JobError("; ".join(plan.errors + [w["message"] for w in plan.warnings if w["level"] == "error"]) or "plan is not runnable")
        with self._lock:
            if self.active_count() >= self.max_concurrent:
                raise JobError(f"{self.max_concurrent} job(s) already running; wait for one to finish or cancel it")
            job_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
            job_dir = self.jobs_dir / job_id
            job_dir.mkdir(parents=True)
            command = list(plan.command)
            events_path = plan.events_path
            if events_path:
                events_path = str(job_dir / "events.jsonl")
                command = _swap_events_path(command, plan.events_path, events_path)
            job = Job(
                id=job_id, adapter=plan.adapter, title=plan.title, label=label or plan.title, command=command,
                dir=str(job_dir), profiles=plan.profiles, overrides=plan.overrides, values=plan.values,
                env=dict(plan.env), events_path=events_path, parser=parser,
            )
            env = dict(os.environ)
            env.update(plan.env)
            env.update(extra_env or {})
            env["PYTHONUNBUFFERED"] = "1"
            kwargs: Dict[str, Any] = dict(
                cwd=plan.cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", bufsize=1,
            )
            if os.name == "posix":
                kwargs["start_new_session"] = True
            try:
                proc = self._popen(command, **kwargs)
            except OSError as exc:
                job.status, job.error, job.finished = "failed", f"could not start: {exc}", time.time()
                self._jobs[job.id] = job
                self._persist(job)
                raise JobError(job.error) from exc
            job.pid = getattr(proc, "pid", None)
            job.status = "running"
            job.started = time.time()
            run = _Running(job, proc, ProgressTracker(parser))
            self._running[job.id] = run
            self._jobs[job.id] = job
            self._persist(job)
            reader = threading.Thread(target=self._pump, args=(run,), name=f"job-{job.id}", daemon=True)
            run.threads.append(reader)
            reader.start()
            return job

    # ---- output pump --------------------------------------------------
    def _pump(self, run: _Running) -> None:
        job = run.job
        log_path = Path(job.dir) / "log.txt"
        try:
            with open(log_path, "a", encoding="utf-8") as log:
                for line in run.proc.stdout:
                    log.write(line)
                    log.flush()
                    with run.lock:
                        run.lines.append(line.rstrip("\n"))
                        run.total_lines += 1
                    run.tracker.feed(line)
            rc = run.proc.wait()
        except Exception as exc:  # pragma: no cover - defensive
            rc = -1
            job.error = f"output reader failed: {exc}"
        job.returncode = rc
        job.finished = time.time()
        if job.cancel_requested:
            job.status = "cancelled"
        else:
            job.status = "succeeded" if rc == 0 else "failed"
        self._ingest_events(run)
        self._persist(job)
        with self._lock:
            self._running.pop(job.id, None)

    def _ingest_events(self, run: _Running) -> None:
        if run.job.events_path:
            for ev in read_events(run.job.events_path):
                run.tracker.feed_event(ev)

    # ---- queries ------------------------------------------------------
    def get(self, job_id: str) -> Job:
        with self._lock:
            if job_id not in self._jobs:
                raise JobError(f"unknown job {job_id}")
            return self._jobs[job_id]

    def list(self) -> List[dict]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created, reverse=True)
        return [j.meta() for j in jobs]

    def tail(self, job_id: str, since: int = 0, limit: int = 2000) -> dict:
        """Log lines after position ``since`` (a monotonically increasing line number)."""
        job = self.get(job_id)
        run = self._running.get(job_id)
        if run is not None:
            with run.lock:
                total = run.total_lines
                lines = list(run.lines)
            first = total - len(lines)
            start = max(since, first)
            out = lines[start - first:][:limit]
            return {"lines": out, "next": start + len(out), "total": total, "status": job.status}
        path = Path(job.dir) / "log.txt"
        if not path.is_file():
            return {"lines": [], "next": 0, "total": 0, "status": job.status}
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            all_lines = handle.read().splitlines()
        out = all_lines[since:since + limit]
        return {"lines": out, "next": since + len(out), "total": len(all_lines), "status": job.status}

    def progress(self, job_id: str) -> dict:
        job = self.get(job_id)
        run = self._running.get(job_id)
        if run is not None:
            if job.events_path:
                self._ingest_events_incremental(run)
            snap = run.tracker.snapshot()
        else:
            tracker = ProgressTracker(job.parser)
            log = Path(job.dir) / "log.txt"
            if log.is_file():
                with open(log, "r", encoding="utf-8", errors="replace") as handle:
                    for line in handle:
                        tracker.feed(line)
            if job.events_path:
                for ev in read_events(job.events_path):
                    tracker.feed_event(ev)
            snap = tracker.snapshot()
        snap["job"] = job.meta()
        return snap

    def _ingest_events_incremental(self, run: _Running) -> None:
        seen = getattr(run, "events_seen", 0)
        events = read_events(run.job.events_path, since=seen)
        for ev in events:
            run.tracker.feed_event(ev)
        run.events_seen = seen + len(events)

    # ---- control ------------------------------------------------------
    def cancel(self, job_id: str, *, grace: float = 20.0, wait: bool = False) -> Job:
        """Ask nicely (SIGINT: adapters checkpoint and exit resumably), then insist."""
        job = self.get(job_id)
        run = self._running.get(job_id)
        if run is None or job.status in TERMINAL:
            return job
        job.cancel_requested = True
        job.status = "cancelling"
        self._persist(job)
        self._signal(run, signal.SIGINT if os.name == "posix" else None)

        def escalate():
            deadline = time.time() + grace
            while time.time() < deadline:
                if run.proc.poll() is not None:
                    return
                time.sleep(0.1)
            self._signal(run, signal.SIGTERM if os.name == "posix" else None)
            time.sleep(min(5.0, grace))
            if run.proc.poll() is None:
                self._signal(run, signal.SIGKILL if os.name == "posix" else None, kill=True)

        t = threading.Thread(target=escalate, daemon=True)
        t.start()
        if wait:
            t.join(timeout=grace + 10)
            for th in run.threads:
                th.join(timeout=5)
        return job

    @staticmethod
    def _signal(run: _Running, sig, kill: bool = False) -> None:
        proc = run.proc
        try:
            if os.name == "posix" and sig is not None:
                os.killpg(os.getpgid(proc.pid), sig)
            elif kill:
                proc.kill()
            else:
                proc.terminate()
        except (ProcessLookupError, PermissionError, OSError):
            pass

    def wait(self, job_id: str, timeout: Optional[float] = None) -> Job:
        run = self._running.get(job_id)
        if run:
            for th in run.threads:
                th.join(timeout)
        return self.get(job_id)

    def remove(self, job_id: str) -> None:
        job = self.get(job_id)
        if job.status not in TERMINAL:
            raise JobError("cannot delete a running job; cancel it first")
        import shutil
        with self._lock:
            self._jobs.pop(job_id, None)
        shutil.rmtree(job.dir, ignore_errors=True)

    def shutdown(self, *, cancel: bool = False) -> None:
        if cancel:
            for job_id in list(self._running):
                self.cancel(job_id, grace=3.0)


def _swap_events_path(command: List[str], old: str, new: str) -> List[str]:
    return [new if part == old else part for part in command]


__all__ = ["JobManager", "Job", "JobError", "TERMINAL"]
