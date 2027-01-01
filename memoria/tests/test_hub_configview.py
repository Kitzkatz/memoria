"""Settings schema / profiles / effective-value layering, parsed from the real repo."""
import json
from pathlib import Path

import pytest

from hub.configview import (ConfigError, ConfigService, SettingField, coerce, discover_profiles,
                            load_schema, read_user_toml, to_env_value, PROFILES_ENV)

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def svc(tmp_path):
    return ConfigService(REPO, user_config_path=tmp_path / "none.toml", environ={})


def F(kind, name="X", annotation=None, default=None):
    return SettingField(name=name, annotation=annotation or kind, kind=kind, default=default, default_repr=repr(default))


# ------------------------------------------------------------------ schema (real repo)

def test_schema_covers_the_real_settings_class(svc):
    names = {f.name for f in svc.schema}
    assert len(names) > 150
    for expected in ("TOP_K", "WORKERS_TO_USE", "DATASET_SHARD_SIZE", "EMBEDDER_BACKEND", "FAISS_INDEX_TYPE", "CONFIG_PROFILES"):
        assert expected in names


def test_schema_types_defaults_and_sections(svc):
    by = svc.by_name
    assert by["WORKERS_TO_USE"].kind == "list_str" and isinstance(by["WORKERS_TO_USE"].default, list)
    assert by["DATASET_SHARD_SIZE"].kind == "int"
    assert by["FAISS_INDEX_TYPE"].section == "FAISS index type"        # closing banner dashes must not leak into the next section
    assert by["FAISS_INDEX_TYPE"].default == "flat"
    assert "Paths" in svc.sections() and "Sharding" in svc.sections()


def test_schema_matches_the_settings_class_field_for_field():
    import ast
    tree = ast.parse((REPO / "cache" / "config.py").read_text())
    expected = [s.target.id for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "Settings"
                for s in n.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)]
    assert [f.name for f in load_schema(REPO)] == expected


def test_schema_requires_a_settings_class(tmp_path):
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / "config.py").write_text("x = 1\n")
    with pytest.raises(ConfigError, match="No Settings class"):
        load_schema(tmp_path)


# ------------------------------------------------------------------ coercion

@pytest.mark.parametrize("kind,raw,expected", [
    ("bool", "true", True), ("bool", "Yes", True), ("bool", "0", False), ("bool", False, False),
    ("int", "500_000", 500000), ("int", 7, 7), ("float", "0.5", 0.5),
    ("optional_float", "none", None), ("optional_float", "125", 125.0), ("optional_int", "", None),
    ("optional_str", "None", None), ("optional_str", "x", "x"),
    ("list_str", "a, b ,c", ["a", "b", "c"]), ("list_str", '["x","y"]', ["x", "y"]), ("list_str", ["p"], ["p"]), ("list_str", "", []),
    ("str", "plain", "plain"),
])
def test_coerce(kind, raw, expected):
    assert coerce(F(kind), raw) == expected


@pytest.mark.parametrize("kind,raw", [("int", "abc"), ("float", "x"), ("int", True), ("list_str", "[1,")])
def test_coerce_rejects_garbage(kind, raw):
    with pytest.raises(ConfigError):
        coerce(F(kind), raw)


@pytest.mark.parametrize("kind,value,expected", [
    ("bool", True, "true"), ("bool", False, "false"), ("optional_float", None, "none"), ("int", 3, "3"),
    ("list_str", ["a", "b"], '["a", "b"]'), ("str", "x y", "x y")])
def test_to_env_value(kind, value, expected):
    assert to_env_value(F(kind), value) == expected


def test_env_values_round_trip_through_coerce():
    for kind, value in (("bool", True), ("list_str", ["fusion", "hydra"]), ("optional_float", None), ("int", 12), ("float", 0.25)):
        f = F(kind)
        assert coerce(f, to_env_value(f, value)) == value


# ------------------------------------------------------------------ profiles

def test_real_profiles_parse_cleanly(svc):
    profiles = {p.name: p for p in svc.profiles()}
    assert "bulk_ingest" in profiles
    assert profiles["bulk_ingest"].problems == [], profiles["bulk_ingest"].problems
    assert profiles["bulk_ingest"].settings["DATASET_SHARDING_ENABLED"] is True


def test_every_shipped_profile_only_sets_known_settings(svc):
    for p in svc.profiles():
        assert not p.problems, (p.name, p.problems)


def test_broken_profiles_are_reported_not_fatal(tmp_path):
    repo = tmp_path / "repo"
    (repo / "cache").mkdir(parents=True)
    (repo / "cache" / "config.py").write_text("class Settings:\n    A: int = 1\n")
    d = repo / "config_profiles"
    d.mkdir()
    (d / "good.py").write_text('PROFILE = {"name": "good", "description": "ok", "settings": {"A": 2}}\n')
    (d / "unknown.py").write_text('PROFILE = {"name": "unknown", "settings": {"NOPE": 1}}\n')
    (d / "syntax.py").write_text("PROFILE = {\n")
    (d / "noprofile.py").write_text("x = 1\n")
    (d / "selfref.py").write_text('PROFILE = {"name": "selfref", "settings": {"CONFIG_PROFILES": ["x"]}}\n')
    (d / "mismatch.py").write_text('PROFILE = {"name": "other", "settings": {}}\n')
    (d / "_private.py").write_text("PROFILE = {}\n")
    got = {p.name: p.problems for p in discover_profiles(repo, load_schema(repo))}
    assert got["good"] == [] and "_private" not in got
    assert any("unknown settings" in x for x in got["unknown"])
    assert any("cannot parse" in x for x in got["syntax"])
    assert any("missing" in x for x in got["noprofile"])
    assert any("cannot select other profiles" in x for x in got["selfref"])
    assert any("does not match" in x for x in got["mismatch"])


def test_profile_diff_marks_real_changes(svc):
    rows = {r["name"]: r for r in svc.profile_diff("bulk_ingest")}
    assert rows["DATASET_SHARDING_ENABLED"]["changed"] is True and rows["DATASET_SHARDING_ENABLED"]["known"]
    with pytest.raises(ConfigError):
        svc.profile_diff("ghost")


# ------------------------------------------------------------------ effective layering

def effective(svc, **kw):
    return {e.name: e for e in svc.effective(**kw)}


def test_defaults_only(svc):
    e = effective(svc, profiles=[])
    assert all(x.source == "default" for x in e.values())
    assert not any(x.changed for x in e.values())


def test_precedence_default_toml_profile_env_override(tmp_path):
    toml = tmp_path / "config.toml"
    toml.write_text("TOP_K = 11\nFAISS_NPROBE = 5\nDATASET_SHARD_SIZE = 1234\nWORKERS_TO_USE = [\"bm25\"]\n")
    env = {"MEMORY_FAISS_NPROBE": "9"}
    s = ConfigService(REPO, user_config_path=toml, environ=env)
    e = {x.name: x for x in s.effective(profiles=["bulk_ingest"], overrides={"TOP_K": "77"})}
    assert e["TOP_K"].value == 77 and e["TOP_K"].source == "override"
    assert e["FAISS_NPROBE"].value == 9 and e["FAISS_NPROBE"].source == "env"
    shard = e["DATASET_SHARD_SIZE"]
    assert shard.source.startswith("profile:") or shard.source == "toml"      # profile layers over toml when it sets the key
    assert e["WORKERS_TO_USE"].value == ["bm25"] and e["WORKERS_TO_USE"].source == "toml"


def test_profile_overrides_toml_for_the_same_key(tmp_path):
    key = next(k for k in ConfigService(REPO, environ={}).profile("bulk_ingest").settings)
    toml = tmp_path / "c.toml"
    toml.write_text(f"{key} = {json.dumps(ConfigService(REPO, environ={}).by_name[key].default)}\n")
    s = ConfigService(REPO, user_config_path=toml, environ={})
    assert {x.name: x for x in s.effective(profiles=["bulk_ingest"])}[key].source == "profile:bulk_ingest"


def test_env_selected_profiles_are_honoured(tmp_path):
    s = ConfigService(REPO, user_config_path=tmp_path / "n.toml", environ={PROFILES_ENV: "bulk_ingest"})
    assert s.selected_profiles(None) == ["bulk_ingest"]
    assert any(x.source == "profile:bulk_ingest" for x in s.effective())
    s2 = ConfigService(REPO, user_config_path=tmp_path / "n.toml", environ={PROFILES_ENV: '["bulk_ingest"]'})
    assert s2.selected_profiles(None) == ["bulk_ingest"]


def test_toml_selected_profiles(tmp_path):
    toml = tmp_path / "c.toml"
    toml.write_text('CONFIG_PROFILES = ["bulk_ingest"]\n')
    assert ConfigService(REPO, user_config_path=toml, environ={}).selected_profiles(None) == ["bulk_ingest"]


def test_unknown_profile_or_setting_is_an_error(svc):
    with pytest.raises(ConfigError, match="Unknown settings profile"):
        svc.effective(profiles=["ghost"])
    with pytest.raises(ConfigError, match="Unknown setting"):
        svc.effective(profiles=[], overrides={"NOT_A_SETTING": 1})


def test_invalid_env_value_is_flagged_not_fatal(tmp_path):
    s = ConfigService(REPO, user_config_path=tmp_path / "n.toml", environ={"MEMORY_TOP_K": "banana"})
    assert {x.name: x for x in s.effective(profiles=[])}["TOP_K"].source == "env(invalid)"


def test_corrupt_user_toml_is_ignored(tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text("= = =")
    assert read_user_toml(bad) == {}
    assert read_user_toml(tmp_path / "missing.toml") == {}


# ------------------------------------------------------------------ job env + snippet

def test_env_for_job_builds_reproducible_variables(svc):
    env = svc.env_for_job(["bulk_ingest"], {"TOP_K": 100, "USE_BM25": False, "WORKERS_TO_USE": "fusion,hydra"})
    assert env == {PROFILES_ENV: "bulk_ingest", "MEMORY_TOP_K": "100", "MEMORY_USE_BM25": "false",
                   "MEMORY_WORKERS_TO_USE": '["fusion", "hydra"]'}
    assert svc.env_for_job(None, {}) == {}
    assert svc.env_for_job([], {}) == {PROFILES_ENV: ""}


def test_env_for_job_rejects_unknowns(svc):
    with pytest.raises(ConfigError):
        svc.env_for_job(["ghost"])
    with pytest.raises(ConfigError):
        svc.env_for_job(None, {"NOPE": 1})
    with pytest.raises(ConfigError):
        svc.env_for_job(None, {"TOP_K": "abc"})


def test_toml_snippet(svc):
    text = svc.toml_snippet({"TOP_K": "9", "USE_BM25": "false", "WORKERS_TO_USE": "a,b"}, ["bulk_ingest"])
    assert 'CONFIG_PROFILES = ["bulk_ingest"]' in text and "TOP_K = 9" in text and "USE_BM25 = false" in text
    assert 'WORKERS_TO_USE = ["a", "b"]' in text
    import tomllib
    parsed = tomllib.loads("\n".join(l for l in text.splitlines()))
    assert parsed["TOP_K"] == 9


# ------------------------------------------------------------------ preflight

def test_preflight_flags_missing_onnx_and_zstd(svc, tmp_path):
    eff = {"EMBEDDER_BACKEND": "onnx", "EMBEDDER_ONNX_PATH": str(tmp_path / "nope"), "DB_COMPRESSION": "sqlite_zstd",
           "DB_ZSTD_LIBRARY": str(tmp_path / "missing.so")}
    issues = {i["setting"]: i for i in svc.preflight(eff)}
    assert issues["EMBEDDER_ONNX_PATH"]["level"] == "error"
    assert issues["DB_ZSTD_LIBRARY"]["level"] == "warning"


def test_preflight_ok_when_paths_exist(svc, tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "m.onnx").write_bytes(b"")
    eff = {"EMBEDDER_BACKEND": "onnx_uint8", "EMBEDDER_ONNX_PATH": str(tmp_path / "model"), "EMBEDDER_ONNX_MODEL": "m.onnx"}
    assert svc.preflight(eff) == []
    eff["EMBEDDER_ONNX_MODEL"] = "gone.onnx"
    assert [i["setting"] for i in svc.preflight(eff)] == ["EMBEDDER_ONNX_MODEL"]


def test_preflight_large_ingest_requirements(svc, tmp_path):
    big = tmp_path / "big.jsonl"
    with big.open("wb") as handle:
        handle.truncate(1 << 30)                                   # sparse: no disk used
    eff = {"USE_BM25": True, "DATASET_SHARDING_ENABLED": False, "DATASET_SHARD_SIZE": 10}
    issues = {i["setting"] for i in svc.preflight(eff, adapter="massingest", values={"source": str(big)})}
    assert issues == {"USE_BM25", "DATASET_SHARDING_ENABLED", "DATASET_SHARD_SIZE"}
    ok = {"USE_BM25": False, "DATASET_SHARDING_ENABLED": True, "DATASET_SHARD_SIZE": 500_000}
    assert svc.preflight(ok, adapter="massingest", values={"source": str(big)}) == []
    small = tmp_path / "small.tsv"
    small.write_text("a\tb\n")
    assert svc.preflight(eff, adapter="massingest", values={"source": str(small)}) == []   # small runs are not nagged
    assert svc.preflight(eff, adapter="massingest", values={}) == []
