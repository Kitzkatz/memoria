"""Regression tests for the 1.1.3 audit fixes."""

import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from _helpers import require


def _record(**overrides):
    values = dict(
        text="Alice likes tea",
        normalized_text="alice likes tea",
        tokens=["alice", "likes", "tea"],
        token_count=3,
        memory_type="semantic",
        metadata={},
        entities=[],
        relationships=[],
        importance=0.5,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _conn(isolation_level=""):
    from db.schema import init_schema

    conn = sqlite3.connect(":memory:", isolation_level=isolation_level, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    init_schema(conn, threading.RLock())
    return conn


# -- importance: 0.0 is a real value --------------------------------------

def test_zero_importance_is_stored_and_read_back_as_zero():
    from db import crud

    conn = _conn()
    mem_id = crud.insert(conn, threading.RLock(), _record(importance=0.0))
    require(crud.fetch(conn, mem_id)["importance"] == 0.0, "0.0 must not become 0.5")
    require(crud._importance(None) == 0.5, "None still defaults to 0.5")


# -- atomic update/delete in autocommit mode -------------------------------

def test_transaction_rolls_back_in_autocommit_mode():
    from db import crud

    conn = _conn(isolation_level=None)
    lock = threading.RLock()
    mem_id = crud.insert(conn, lock, _record())
    try:
        with crud._transaction(conn):
            conn.execute("UPDATE memories SET importance = 0.9 WHERE id = ?", (mem_id,))
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    require(crud.fetch(conn, mem_id)["importance"] == 0.5, "autocommit update must roll back")


def test_fetch_many_handles_more_ids_than_sqlite_variable_limit():
    from db import crud

    conn = _conn()
    mem_id = crud.insert(conn, threading.RLock(), _record())
    found = crud.fetch_many(conn, [mem_id] + list(range(10_000, 10_000 + 40_000)))
    require(list(found) == [mem_id], "chunked fetch_many must still find the row")


# -- touch / decay -----------------------------------------------------------

def test_touch_caps_importance_and_updates_shadow_table():
    from db import crud, maintenance

    conn = _conn()
    mem_id = crud.insert(conn, threading.RLock(), _record(importance=0.995))
    maintenance.touch(conn, mem_id, 0.02)
    main = conn.execute("SELECT importance FROM memories WHERE id=?", (mem_id,)).fetchone()[0]
    shadow = conn.execute("SELECT importance FROM memories_semantic WHERE id=?", (mem_id,)).fetchone()[0]
    require(main == 1.0 and shadow == 1.0, f"capped + synced, got {main}/{shadow}")


def test_decay_uses_consistent_timestamps_floor_and_shadow_sync():
    from db import crud, maintenance

    conn = _conn()
    lock = threading.RLock()
    old = crud.insert(conn, lock, _record(importance=0.5))
    fresh = crud.insert(conn, lock, _record(importance=0.5))
    tiny = crud.insert(conn, lock, _record(importance=0.05))
    long_ago = (datetime.now(timezone.utc) - timedelta(days=90)).isoformat()
    for mem_id in (old, tiny):
        conn.execute("UPDATE memories SET last_accessed=? WHERE id=?", (long_ago, mem_id))
    conn.commit()

    maintenance.decay_memories(conn, decay_rate=0.1, decay_days=30)

    def imp(table, mem_id):
        return conn.execute(f"SELECT importance FROM {table} WHERE id=?", (mem_id,)).fetchone()[0]

    require(abs(imp("memories", old) - 0.4) < 1e-9, "old memory decays")
    require(abs(imp("memories_semantic", old) - 0.4) < 1e-9, "shadow row follows")
    require(imp("memories", fresh) == 0.5, "recently accessed memory is untouched")
    require(imp("memories", tiny) == 0.05, "decay never raises importance to the floor")


# -- pickle checksums --------------------------------------------------------

def test_pickle_checksum_detects_tampering_and_adopts_legacy(tmp_path, monkeypatch):
    import pickle
    from cache import pickle_integrity as pi

    monkeypatch.setattr(pi, "_required", lambda: False)
    path = tmp_path / "cache.pkl"
    path.write_bytes(pickle.dumps({"a": 1}))

    pi.verify_pickle(path)  # legacy file: adopted
    require(pi.checksum_path(path).is_file(), "sidecar written on first use")
    pi.verify_pickle(path)  # now verified

    path.write_bytes(pickle.dumps({"a": 2}))
    try:
        pi.verify_pickle(path)
    except pi.PickleIntegrityError:
        pass
    else:
        raise AssertionError("tampered pickle must be refused")

    pi.write_checksum(path)
    pi.verify_pickle(path)


def test_pickle_checksum_required_mode_refuses_unsigned_files(tmp_path, monkeypatch):
    from cache import pickle_integrity as pi

    monkeypatch.setattr(pi, "_required", lambda: True)
    path = tmp_path / "unsigned.pkl"
    path.write_bytes(b"x")
    try:
        pi.verify_pickle(path)
    except pi.PickleIntegrityError:
        pass
    else:
        raise AssertionError("unsigned pickle must be refused when required")


# -- version single source of truth -----------------------------------------

def test_version_constant_matches_pyproject():
    import tomllib

    import _version

    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    require(project["project"]["version"] == _version.__version__, "pyproject/_version drift")
    require("_version" in project["tool"]["setuptools"]["py-modules"], "_version must be packaged")


# -- API key with non-ASCII input (needs fastapi) ---------------------------

def test_api_key_check_rejects_non_ascii_header_with_401(monkeypatch):
    from fastapi import HTTPException

    from app import require_api_key

    monkeypatch.setenv("MEMORIA_API_KEY", "secret")
    request = SimpleNamespace(headers={"x-api-key": "caf\u00e9"})
    try:
        require_api_key(request)
    except HTTPException as exc:
        require(exc.status_code == 401, "must be 401, not a 500 TypeError")
    else:
        raise AssertionError("wrong key must be rejected")

    require_api_key(SimpleNamespace(headers={"x-api-key": "secret"}))


# -- settings (needs pydantic) ------------------------------------------------

def test_new_settings_are_declared_and_deadline_is_optional(monkeypatch):
    import cache.config as config_module

    fields = config_module.Settings.model_fields
    for name in (
        "ENABLE_CORS", "CORS_ORIGINS", "USE_TYPE_DETECTION",
        "QUERY_CANCEL_PENDING", "PICKLE_CHECKSUM_REQUIRED",
    ):
        require(name in fields, f"{name} must be a declared setting")
    require(fields["QUERY_RETRIEVAL_DEADLINE_MS"].default == 125, "default unchanged")

    monkeypatch.setenv("MEMORY_QUERY_RETRIEVAL_DEADLINE_MS", "none")
    require(
        config_module._environment_overrides()["QUERY_RETRIEVAL_DEADLINE_MS"] is None,
        '"none" disables the deadline',
    )
    monkeypatch.setenv("MEMORY_QUERY_RETRIEVAL_DEADLINE_MS", "250")
    require(config_module._environment_overrides()["QUERY_RETRIEVAL_DEADLINE_MS"] == 250.0, "numeric still works")
    cfg = config_module.Settings(QUERY_RETRIEVAL_DEADLINE_MS=None)
    require(cfg.QUERY_RETRIEVAL_DEADLINE_MS is None, "None is accepted")
