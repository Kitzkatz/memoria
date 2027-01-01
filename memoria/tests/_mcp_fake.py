"""A stand-in for MemoryController used by the MCP tests (in-process and, via MEMORIA_MCP_CONTROLLER_FACTORY, in subprocesses).

It returns the same *verbose* shapes the real system does (token lists, duplicated normalized_text, per-result diagnostics)
so compaction is genuinely exercised, and it can raise, print to stdout, or sleep on demand.
"""
import json
import re
import threading
import time

from memory.models import GoalRecord

TYPES = ("general", "semantic", "episodic", "procedural", "code", "science", "relevance")


class FakeDB:
    def __init__(self, owner):
        self.owner = owner

    def latest(self, n, memory_type=None):
        rows = sorted(self.owner.rows.values(), key=lambda r: (-r["created_at"], -r["id"]))
        rows = [r for r in rows if memory_type is None or r.get("memory_type") == memory_type]
        return [{k: r.get(k) for k in ("id", "text", "importance")} for r in rows[: int(n)]]


class FakeSystem:
    def __init__(self, owner):
        self.db = FakeDB(owner)


class FakeController:
    def __init__(self, noisy=False, delay=0.0):
        self.rows, self.goals, self.next_id, self.next_goal = {}, {}, 1, 1
        self.system = FakeSystem(self)
        self.calls = []
        self.noisy, self.delay = noisy, delay
        self.fail = {}                       # method name -> exception to raise
        self._clock = 1_700_000_000.0
        self._lock = threading.Lock()
        self.active_readers = 0
        self.max_readers = 0
        self.overlap_violations = 0
        self.active_writers = 0

    # -- instrumentation for concurrency tests
    def _enter(self, write):
        with self._lock:
            if write:
                if self.active_readers or self.active_writers:
                    self.overlap_violations += 1
                self.active_writers += 1
            else:
                if self.active_writers:
                    self.overlap_violations += 1
                self.active_readers += 1
                self.max_readers = max(self.max_readers, self.active_readers)
        if self.delay:
            time.sleep(self.delay)

    def _exit(self, write):
        with self._lock:
            if write:
                self.active_writers -= 1
            else:
                self.active_readers -= 1

    def _maybe_fail(self, name):
        if name in self.fail:
            raise self.fail[name]

    # -- controller API
    def remember(self, text, metadata=None):
        self.calls.append("remember")
        self._enter(True)
        try:
            self._maybe_fail("remember")
            return self._insert(text, metadata)
        finally:
            self._exit(True)

    def _insert(self, text, metadata=None, memory_type="general", importance=0.5):
        mid, self.next_id = self.next_id, self.next_id + 1
        self._clock += 1
        self.rows[mid] = {"id": mid, "text": text, "memory_type": memory_type, "importance": importance,
                          "created_at": self._clock, "last_accessed": self._clock, "metadata": json.dumps(metadata) if metadata else None}
        return mid

    def remember_many(self, texts, metadatas=None, skip_embedding_build=False):
        self.calls.append("remember_many")
        self._enter(True)
        try:
            self._maybe_fail("remember_many")
            return [self._insert(t, (metadatas or [None] * len(texts))[i]) for i, t in enumerate(texts)]
        finally:
            self._exit(True)

    def fetch(self, mem_id):
        self.calls.append("fetch")
        self._enter(False)
        try:
            self._maybe_fail("fetch")
            row = self.rows.get(mem_id)
            return dict(row) if row else None
        finally:
            self._exit(False)

    def update(self, mem_id, **fields):
        self.calls.append("update")
        self._enter(True)
        try:
            self._maybe_fail("update")
            if mem_id not in self.rows:
                return False
            row = self.rows[mem_id]
            for key, value in fields.items():
                if key == "memory_type" and value not in TYPES:
                    raise ValueError(f"Invalid memory_type: {value}")
                row[key] = json.dumps(value) if key == "metadata" else value
            return True
        finally:
            self._exit(True)

    def delete(self, mem_id):
        self.calls.append("delete")
        self._enter(True)
        try:
            self._maybe_fail("delete")
            return self.rows.pop(mem_id, None) is not None
        finally:
            self._exit(True)

    def recall(self, query):
        self.calls.append("recall")
        self._enter(False)
        try:
            if self.noisy:
                print("STRAY STDOUT FROM RECALL")                     # would corrupt a stdio MCP stream
                from core.logger import info
                info("noisy log line from core.logger")
            self._maybe_fail("recall")
            words = set(re.findall(r"\w+", query.lower()))
            scored = []
            for row in self.rows.values():
                overlap = len(words & set(re.findall(r"\w+", row["text"].lower())))
                if overlap:
                    scored.append((overlap / (len(words) or 1), row))
            scored.sort(key=lambda s: (-s[0], s[1]["id"]))
            results = []
            for rank, (score, row) in enumerate(scored, start=1):
                tokens = re.findall(r"\w+", row["text"].lower())
                results.append({**row, "rank": rank, "normalized_text": row["text"].lower(), "tokens": tokens, "token_count": len(tokens),
                                "distance": 1 - score, "score": score, "final_score": score, "entities": [], "relationships": [],
                                "diagnostics": {"per_result": "x" * 200}, "mmr_score": 0.1})
            return {"results": results, "diagnostics": {"mode": "fake", "timings_ms": {"total": 1.5}, "source_scores": {str(i): [0.1] * 50 for i in range(30)}}}
        finally:
            self._exit(False)

    def stats(self):
        self.calls.append("stats")
        return {"memories": len(self.rows), "goals": len(self.goals), "by_type": {"general": len(self.rows)}}

    def set_goal(self, goal, progress="started"):
        gid, self.next_goal = self.next_goal, self.next_goal + 1
        self.goals[gid] = {"id": gid, "goal": goal, "progress": progress, "status": "active", "created_at": 1.0}
        return gid

    def update_goal(self, goal_id, progress=None, status=None):
        goal = self.goals[goal_id]
        if progress is not None:
            goal["progress"] = progress
        if status is not None:
            goal["status"] = status

    def list_goals(self, status=None):
        return [GoalRecord(**g) for g in self.goals.values() if status is None or g["status"] == status]


def build():
    return FakeController()


def build_noisy():
    controller = FakeController(noisy=True)
    controller._insert("The user prefers dark mode in every editor", {"source": "test"})
    return controller


def build_broken():
    raise RuntimeError("model file missing: /secret/path/model.onnx")
