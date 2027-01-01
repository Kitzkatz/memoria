"""Scheduler records must not outlive the query that consumed them."""
import threading
import time

from blackboard.core import Blackboard
from blackboard.scheduler import Scheduler, SourceCoveragePolicy
from _helpers import require


def _scheduler():
    s = Scheduler(Blackboard(), max_workers=4)
    s.register_worker("ok", lambda p: {"source": "ok", "candidates": [(1, 0.5)]})
    return s


def test_release_drops_terminal_records_everywhere():
    s = _scheduler()
    ids = [s.submit("ok", {}), s.submit("ok", {})]
    s.execute(ids, deadline=1.0)
    s.release_tasks(ids)
    require(not s.executions and not s.futures, "scheduler records released")
    require(s.blackboard.stats()["tasks"] == 0, "blackboard tasks released")


def test_no_growth_across_many_queries():
    s = _scheduler()
    for _ in range(300):
        ids = [s.submit("ok", {})]
        s.execute(ids, deadline=1.0)
        s.release_tasks(ids)
    require(len(s.executions) == 0 and len(s.futures) == 0, "no per-query accumulation")


def test_late_task_is_discarded_when_it_finishes_not_kept_forever():
    s = _scheduler()
    gate = threading.Event()
    s.register_worker("slow", lambda p: (gate.wait(2), {"source": "slow", "candidates": [(2, 0.1)]})[1])
    ids = [s.submit("ok", {}), s.submit("slow", {})]
    r = s.execute(ids, policy=SourceCoveragePolicy(set(), 2), deadline=0.05, cancel_pending=False)
    require(r.finish_reason == "deadline" and len(r.pending_ids) == 1, "slow source cut off by deadline")
    outstanding = s.release_tasks(ids)
    require(outstanding == [ids[1]], "only the running task is outstanding")
    require([x["source"] for x in r.results] == ["ok"], "late result never enters the finished query")
    gate.set()
    for _ in range(100):
        if not s.executions:
            break
        time.sleep(0.02)
    require(not s.executions and not s.futures, "late task cleaned up after it finished")
    require(s.blackboard.stats()["tasks"] == 0, "late blackboard task cleaned up")
