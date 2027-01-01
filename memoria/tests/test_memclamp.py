"""memclamp: readers, strategies, waiting, the pluggable registry, settings wiring and the shard-manager gate."""
import importlib
import sys
import types
from pathlib import Path

import pytest

import memclamp as M
from memclamp import clamp as C, policy as P, sources as S, strategies as ST

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def fresh():
    M.reset_clamps()
    yield
    M.reset_clamps()
    for name in list(M.registered_strategies()):
        if M.registered_strategies()[name] == "plugin":
            M.unregister_strategy(name)


def meminfo(tmp_path, available_kib, total_kib=16 * 1024 * 1024):
    p = tmp_path / "meminfo"
    p.write_text(f"MemTotal:       {total_kib} kB\nMemFree:        1 kB\nMemAvailable:   {available_kib} kB\nSwapTotal:      0 kB\n")
    return str(p)


class Clock:
    def __init__(self):
        self.t = 0.0
        self.sleeps = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


# ------------------------------------------------------------------ readers

def test_meminfo_parsing_and_missing_file(tmp_path):
    info = S.meminfo_mib(meminfo(tmp_path, 2048 * 1024))
    assert info["MemAvailable"] == 2048 and info["MemTotal"] == 16 * 1024
    assert S.meminfo_mib(str(tmp_path / "nope")) == {}
    bad = tmp_path / "bad"
    bad.write_text("MemAvailable: lots kB\nGarbage\n")
    assert S.meminfo_mib(str(bad)) == {}


def test_cgroup_v2_limit_and_unlimited(tmp_path):
    (tmp_path / "memory.max").write_text(str(4 * 1048576 * 1024) + "\n")
    (tmp_path / "memory.current").write_text(str(1 * 1048576 * 1024) + "\n")
    assert S.cgroup_limits_mib(str(tmp_path), str(tmp_path / "v1")) == {"limit": 4096.0, "usage": 1024.0}
    (tmp_path / "memory.max").write_text("max\n")
    assert S.cgroup_limits_mib(str(tmp_path), str(tmp_path / "v1"))["limit"] is None


def test_cgroup_v1_fallback_and_absent(tmp_path):
    v1 = tmp_path / "v1"
    v1.mkdir()
    (v1 / "memory.limit_in_bytes").write_text(str(2 * 1048576 * 1024))
    (v1 / "memory.usage_in_bytes").write_text(str(512 * 1048576))
    assert S.cgroup_limits_mib(str(tmp_path / "none"), str(v1)) == {"limit": 2048.0, "usage": 512.0}
    assert S.cgroup_limits_mib(str(tmp_path / "none"), str(tmp_path / "none2")) is None


def test_process_rss_reads_this_process():
    if Path("/proc/self/status").exists():
        assert S.process_rss_mib() > 1
    assert S.process_rss_mib(2 ** 30) is None


# ------------------------------------------------------------------ strategies

def test_meminfo_strategy(tmp_path):
    assert ST.MeminfoStrategy(meminfo(tmp_path, 3 * 1024 * 1024)).available_mib() == 3072
    assert ST.MeminfoStrategy(str(tmp_path / "gone")).available_mib() is None


def test_cgroup_strategy_takes_the_tighter_bound(tmp_path):
    cg = tmp_path / "cg"
    cg.mkdir()
    (cg / "memory.max").write_text(str(2048 * 1048576))
    (cg / "memory.current").write_text(str(1500 * 1048576))
    mi = meminfo(tmp_path, 8 * 1024 * 1024)
    assert ST.CgroupStrategy(mi, str(cg), str(tmp_path / "v1")).available_mib() == 548
    (cg / "memory.max").write_text("max")
    assert ST.CgroupStrategy(mi, str(cg), str(tmp_path / "v1")).available_mib() == 8192


def test_rss_strategy():
    assert ST.RssStrategy(0).available_mib() == float("inf")
    assert ST.RssStrategy(1000, reader=lambda: 400.0).available_mib() == 600.0
    assert ST.RssStrategy(1000, reader=lambda: 1500.0).available_mib() == 0.0
    assert ST.RssStrategy(1000, reader=lambda: None).available_mib() is None


def test_none_and_external_are_passive():
    for strat in (ST.NoneStrategy(), ST.ExternalStrategy()):
        assert strat.passive and strat.available_mib() == float("inf")
    assert "adapter" in ST.ExternalStrategy().describe()


def test_registry_builtin_and_plugin():
    assert M.registered_strategies() == {"meminfo": "builtin", "cgroup": "builtin", "rss": "builtin", "none": "builtin", "external": "builtin"}

    class MergeFlush(M.Strategy):
        name = "mergeflush"
        flushed = 0

        def available_mib(self):
            return 10_000.0

        def on_release(self):
            MergeFlush.flushed += 1

    M.register_strategy("mergeflush", lambda policy=None: MergeFlush())
    assert M.registered_strategies()["mergeflush"] == "plugin"
    clamp = M.MemoryClamp(M.ClampPolicy(strategy="mergeflush"), trim=lambda: True)
    assert clamp.available_mib() == 10_000.0
    clamp.release()
    assert MergeFlush.flushed == 1                                   # the adapter's own flush hook ran


def test_registry_guards():
    with pytest.raises(ValueError, match="already registered"):
        M.register_strategy("meminfo", lambda p=None: ST.NoneStrategy())
    with pytest.raises(ValueError, match="lower-case"):
        M.register_strategy("Bad-Name", lambda p=None: ST.NoneStrategy())
    with pytest.raises(ValueError, match="Unknown memclamp strategy"):
        M.build_strategy("ghost")
    M.register_strategy("wrong", lambda p=None: object())
    with pytest.raises(TypeError):
        M.build_strategy("wrong")
    M.register_strategy("wrong", lambda p=None: ST.NoneStrategy(), replace=True)


# ------------------------------------------------------------------ policy

def test_defaults_reproduce_the_original_behaviour():
    p = M.ClampPolicy()
    assert p.enabled and p.strategy == "meminfo" and p.effective_reserve_mib == 4096 and p.on_low == "raise" and p.trim_after_release


def test_reserve_resolution_and_disable():
    assert M.ClampPolicy(reserve_mib=1000).effective_reserve_mib == 1000
    assert M.ClampPolicy(legacy_reserve_mib=2048).effective_reserve_mib == 2048
    assert M.ClampPolicy(enabled=False).effective_reserve_mib == 0
    assert M.ClampPolicy(strategy="none").effective_reserve_mib == 0
    assert M.ClampPolicy(strategy="external").effective_reserve_mib == 0


def test_policy_validation():
    for bad in (dict(on_low="explode"), dict(reserve_mib=-1), dict(poll_seconds=0), dict(strategy=" ")):
        with pytest.raises(ValueError):
            M.ClampPolicy(**bad).validate()


def test_adapter_overrides_parse_and_apply():
    assert P.parse_overrides(["a=external", " b = rss "]) == {"a": "external", "b": "rss"}
    for bad in (["noequals"], ["=x"], ["a="]):
        with pytest.raises(ValueError):
            P.parse_overrides(bad)
    pol = M.ClampPolicy(adapter_overrides={"locomo": "external"})
    assert pol.for_adapter("locomo").strategy == "external" and pol.for_adapter("shards").strategy == "meminfo" and pol.for_adapter(None).strategy == "meminfo"
    assert M.MemoryClamp(pol, adapter="locomo").active is False and M.MemoryClamp(pol, adapter="shards").active is True


def test_policy_from_settings_object_and_missing_attrs():
    ns = types.SimpleNamespace(MEMCLAMP_STRATEGY="cgroup", MEMCLAMP_RESERVE_MIB=777, MEMCLAMP_ON_LOW="wait",
                               MEMCLAMP_ADAPTER_OVERRIDES=["x=none"], DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB=1234)
    pol = M.policy_from_settings(ns)
    assert pol.strategy == "cgroup" and pol.effective_reserve_mib == 777 and pol.on_low == "wait" and pol.adapter_overrides == {"x": "none"}
    assert M.policy_from_settings(types.SimpleNamespace()).effective_reserve_mib == 4096
    assert M.policy_from_settings(types.SimpleNamespace(DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB=1234)).effective_reserve_mib == 1234


# ------------------------------------------------------------------ the clamp

def make(tmp_path, available_mib, **policy):
    clock = Clock()
    strat = ST.MeminfoStrategy(meminfo(tmp_path, int(available_mib * 1024)))
    clamp = M.MemoryClamp(M.ClampPolicy(**policy), strat, sleep=clock.sleep, clock=clock.now, trim=lambda: True)
    return clamp, clock, strat


def test_measure_returns_available_without_raising(tmp_path):
    clamp, _, _ = make(tmp_path, 8000, reserve_mib=4096)
    assert clamp.measure() == 8000
    low, _, _ = make(tmp_path, 100, reserve_mib=4096)
    assert low.measure() == 100 and low.stats["low"] == 1                 # the caller decides what to do


def test_ensure_raises_when_low_and_when_unreadable(tmp_path):
    clamp, _, _ = make(tmp_path, 100, reserve_mib=4096)
    with pytest.raises(M.ClampLowMemory, match="below the 4096 MiB reserve"):
        clamp.ensure(label="converting shard-1")
    gone = M.MemoryClamp(M.ClampPolicy(), ST.MeminfoStrategy(str(tmp_path / "gone")))
    with pytest.raises(M.ClampUnreadable, match="unbounded-memory"):
        gone.ensure()
    assert M.MemoryClamp(M.ClampPolicy(strategy="none")).ensure() == float("inf")


def test_wait_mode_polls_until_memory_frees(tmp_path):
    clamp, clock, strat = make(tmp_path, 100, reserve_mib=4096, on_low="wait", wait_seconds=60, poll_seconds=5)
    readings = iter([100, 100, 9000])
    strat.available_mib = lambda: float(next(readings))
    assert clamp.measure() == 9000
    assert clock.sleeps == [5, 5] and clamp.stats["waits"] == 1 and clamp.stats["waited_s"] == 10.0


def test_wait_mode_gives_up_after_the_timeout(tmp_path):
    clamp, clock, _ = make(tmp_path, 100, reserve_mib=4096, on_low="wait", wait_seconds=20, poll_seconds=5)
    assert clamp.measure() == 100
    assert sum(clock.sleeps) >= 20
    with pytest.raises(M.ClampLowMemory):
        clamp.ensure()


def test_checkpoint_is_off_unless_a_batch_reserve_is_set(tmp_path):
    clamp, _, _ = make(tmp_path, 100, reserve_mib=4096)
    assert clamp.checkpoint() is None
    gated, _, _ = make(tmp_path, 100, batch_reserve_mib=500)
    with pytest.raises(M.ClampLowMemory):
        gated.checkpoint("next batch")
    ok, _, _ = make(tmp_path, 9000, batch_reserve_mib=500)
    assert ok.checkpoint() == 9000


def test_release_honours_trim_setting_and_passive_strategies(tmp_path):
    trims = []
    clamp = M.MemoryClamp(M.ClampPolicy(), ST.MeminfoStrategy(meminfo(tmp_path, 1)), trim=lambda: trims.append(1) or True)
    assert clamp.release()["trimmed"] and trims == [1] and clamp.stats["trims"] == 1
    off = M.MemoryClamp(M.ClampPolicy(trim_after_release=False), ST.MeminfoStrategy(meminfo(tmp_path, 1)), trim=lambda: trims.append(2) or True)
    assert off.release() == {"released": True, "trimmed": False, "collected": None} and trims == [1]
    passive = M.MemoryClamp(M.ClampPolicy(strategy="external"), trim=lambda: trims.append(3) or True)
    assert passive.release() == {"released": False, "trimmed": False} and trims == [1]


def test_status_is_serialisable_and_flags_pressure(tmp_path):
    import json
    clamp, _, _ = make(tmp_path, 100, reserve_mib=4096)
    st = clamp.status()
    json.dumps(st)
    assert st["below_reserve"] and st["available_mib"] == 100 and st["strategy"] == "meminfo" and st["reserve_mib"] == 4096
    none = M.MemoryClamp(M.ClampPolicy(strategy="none")).status()
    assert none["unconstrained"] and none["available_mib"] is None and not none["active"]


def test_get_clamp_with_explicit_settings_is_always_fresh():
    ns = types.SimpleNamespace(MEMCLAMP_STRATEGY="none")
    assert M.get_clamp("x", ns).active is False
    ns.MEMCLAMP_STRATEGY = "meminfo"
    assert M.get_clamp("x", ns).active is True


def test_reserve_mib_replaces_the_scattered_getattr_reads():
    assert M.reserve_mib(types.SimpleNamespace()) == 4096.0
    assert M.reserve_mib(types.SimpleNamespace(DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB=2048)) == 2048.0
    assert M.reserve_mib(types.SimpleNamespace(MEMCLAMP_RESERVE_MIB=1, DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB=2048)) == 1.0
    assert M.reserve_mib(types.SimpleNamespace(MEMCLAMP_ENABLED=False)) == 0.0
    assert M.reserve_mib(types.SimpleNamespace(MEMCLAMP_ADAPTER_OVERRIDES=["shards=external"]), adapter="shards") == 0.0
    assert M.reserve_mib(types.SimpleNamespace(MEMCLAMP_ADAPTER_OVERRIDES=["shards=external"]), adapter="other") == 4096.0


# ------------------------------------------------------------------ settings wiring (static)

def test_settings_and_template_declare_the_clamp_fields():
    from hub.configview import load_schema
    names = {f.name: f for f in load_schema(REPO)}
    for name in ("MEMCLAMP_ENABLED", "MEMCLAMP_STRATEGY", "MEMCLAMP_RESERVE_MIB", "MEMCLAMP_ON_LOW", "MEMCLAMP_WAIT_SECONDS",
                 "MEMCLAMP_POLL_SECONDS", "MEMCLAMP_TRIM_AFTER_RELEASE", "MEMCLAMP_RSS_CAP_MIB", "MEMCLAMP_BATCH_RESERVE_MIB",
                 "MEMCLAMP_ADAPTER_OVERRIDES", "DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB"):
        assert name in names, name
    assert names["DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB"].default == 4096                 # unchanged default
    assert names["MEMCLAMP_STRATEGY"].default == "meminfo" and names["MEMCLAMP_ON_LOW"].default == "raise"
    import tomllib
    template = tomllib.loads((REPO / "cache" / "config_template.toml").read_text())
    assert template["MEMCLAMP_STRATEGY"] == "meminfo" and template["DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB"] == 4096


def test_every_setting_default_matches_the_policy_default():
    from hub.configview import load_schema
    by = {f.name: f.default for f in load_schema(REPO)}
    ns = types.SimpleNamespace(**{k: v for k, v in by.items() if k.startswith("MEMCLAMP_") or k == "DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB"})
    assert M.policy_from_settings(ns).as_dict() == {**M.ClampPolicy().as_dict()}


# ------------------------------------------------------------------ the shard manager gate (real class)

def manager_class(monkeypatch):
    from _massingest_helpers import load_runtime
    load_runtime(monkeypatch)
    return importlib.import_module("retrieval.dataset_shards.index_manager").DatasetShardIndexManager


def bare(cls):
    return cls.__new__(cls)


def test_shard_gate_keeps_the_original_messages_by_default(monkeypatch, tmp_path):
    cls = manager_class(monkeypatch)
    mod = sys.modules["retrieval.dataset_shards.index_manager"]
    monkeypatch.setattr(mod.settings, "MEMCLAMP_STRATEGY", "meminfo", raising=False)
    monkeypatch.setattr(cls, "_available_memory_mib", staticmethod(lambda: 100.0))
    monkeypatch.setattr(ST.MeminfoStrategy, "available_mib", lambda self: 100.0)
    with pytest.raises(RuntimeError, match=r"Rolling conversion paused before s1: MemAvailable 100 MiB is below the 4096 MiB reserve"):
        bare(cls)._preflight_memory(4096.0, "s1")
    monkeypatch.setattr(ST.MeminfoStrategy, "available_mib", lambda self: None)
    with pytest.raises(RuntimeError, match="Cannot read MemAvailable before converting s1"):
        bare(cls)._preflight_memory(4096.0, "s1")
    monkeypatch.setattr(ST.MeminfoStrategy, "available_mib", lambda self: 99999.0)
    assert bare(cls)._preflight_memory(4096.0, "s1") is None


def test_shard_gate_is_silenced_by_external_or_none_and_names_other_strategies(monkeypatch):
    cls = manager_class(monkeypatch)
    mod = sys.modules["retrieval.dataset_shards.index_manager"]
    monkeypatch.setattr(ST.MeminfoStrategy, "available_mib", lambda self: 1.0)
    monkeypatch.setattr(mod.settings, "MEMCLAMP_STRATEGY", "external", raising=False)
    assert bare(cls)._preflight_memory(4096.0, "s1") is None                 # the adapter's own system owns memory
    monkeypatch.setattr(mod.settings, "MEMCLAMP_STRATEGY", "none", raising=False)
    assert bare(cls)._preflight_memory(4096.0, "s1") is None
    monkeypatch.setattr(mod.settings, "MEMCLAMP_STRATEGY", "meminfo", raising=False)
    monkeypatch.setattr(mod.settings, "MEMCLAMP_ADAPTER_OVERRIDES", ["dataset_shards=external"], raising=False)
    assert bare(cls)._preflight_memory(4096.0, "s1") is None                 # per-subsystem opt-out
    monkeypatch.setattr(mod.settings, "MEMCLAMP_ADAPTER_OVERRIDES", [], raising=False)
    monkeypatch.setattr(mod.settings, "MEMCLAMP_STRATEGY", "rss", raising=False)
    monkeypatch.setattr(mod.settings, "MEMCLAMP_RSS_CAP_MIB", 10, raising=False)
    monkeypatch.setattr(ST, "RssStrategy", ST.RssStrategy)
    with pytest.raises(RuntimeError, match=r"available memory \(rss\)"):
        bare(cls)._preflight_memory(4096.0, "s1")


def test_shard_backend_reserve_reads_go_through_memclamp(monkeypatch):
    __import__("_massingest_helpers").load_runtime(monkeypatch)
    from cache.config import settings
    from retrieval.dataset_shards import backend
    adapter = types.SimpleNamespace(settings=settings, _merge_reserve_mib=backend.merge_reserve_mib)
    monkeypatch.setattr(adapter.settings, "DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB", 1500, raising=False)
    monkeypatch.setattr(adapter.settings, "MEMCLAMP_RESERVE_MIB", 0, raising=False)
    assert adapter._merge_reserve_mib() == 1500.0
    monkeypatch.setattr(adapter.settings, "MEMCLAMP_RESERVE_MIB", 900, raising=False)
    assert adapter._merge_reserve_mib() == 900.0
    monkeypatch.setattr(adapter.settings, "MEMCLAMP_ADAPTER_OVERRIDES", ["shards=external"], raising=False)
    assert adapter._merge_reserve_mib() == 0.0


# ------------------------------------------------------------------ massingest integration

def test_massingest_gates_each_batch_with_the_clamp(monkeypatch, tmp_path):
    from _massingest_helpers import load_runtime
    from test_massingest_pipeline import Rig
    runtime = load_runtime(monkeypatch)
    rig = Rig(runtime, tmp_path, monkeypatch, n=12)
    calls = []

    class Spy:
        def checkpoint(self, label):
            calls.append(label)

        def release(self):
            calls.append("release")

    report = rig.run(clamp=Spy())
    batches = report.batches
    assert report.committed_total == 12 and batches >= 3
    assert calls.count("embedding the next batch") == batches        # one gate per embedded batch
    assert calls.count("release") == 2                               # 10 + 2 records -> shard 1 sealed mid-run, shard 2 at the end

    class Tight(Spy):
        def checkpoint(self, label):
            raise M.ClampLowMemory("no memory")

    rig2 = Rig(runtime, tmp_path, monkeypatch, n=12, name="tight")
    with pytest.raises(M.ClampLowMemory):
        rig2.run(clamp=Tight())
    assert rig2.checkpoint() is None                       # nothing committed: safe to resume after freeing memory
