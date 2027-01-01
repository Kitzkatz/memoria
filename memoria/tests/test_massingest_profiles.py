"""Default settings-profile selection for bulk-ingestion runs."""
import ast
import importlib
from pathlib import Path

import pytest

from massingest import profiles as P

REPO = Path(__file__).resolve().parent.parent
THRESHOLD = 64                       # bytes; tests use tiny "large" sources


# ---------------------------------------------------------------- helpers

def make_source(root: Path, size=THRESHOLD, name="corpus.jsonl") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    path.write_bytes(b"x" * size)
    return path


def make_shard_dir(root: Path, shards=3, each=THRESHOLD) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for n in range(shards):
        (root / f"part_{n}.jsonl.gz").write_bytes(b"x" * each)
    (root / "README.md").write_bytes(b"x" * 10_000)           # not data: must not count
    return root


def make_profiles_dir(root: Path, *names) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name in names:
        (root / f"{name}.py").write_text("PROFILE = {}\n")
    return root


def resolve(argv, env=None, **kw):
    kw.setdefault("user_profiles", [])
    kw.setdefault("threshold", THRESHOLD)
    return P.resolve_default_profiles(argv, {} if env is None else env, **kw)


@pytest.fixture
def pdir(tmp_path):
    return make_profiles_dir(tmp_path / "config_profiles", "bulk_ingest", "other", "mine")


# ---------------------------------------------------------------- size detection

def test_source_size_counts_a_file_or_only_the_data_files_of_a_directory(tmp_path):
    f = make_source(tmp_path / "a", size=100)
    assert P.source_size_bytes(f) == 100
    d = make_shard_dir(tmp_path / "b", shards=3, each=50)
    assert P.source_size_bytes(d) == 150
    assert P.source_size_bytes(tmp_path / "missing") == 0


def test_detection_uses_the_threshold(tmp_path):
    small = make_source(tmp_path / "s", size=THRESHOLD - 1)
    big = make_source(tmp_path / "b", size=THRESHOLD)
    assert P.detect_bulk_invocation(["--source", str(small)], THRESHOLD) == 0
    assert P.detect_bulk_invocation(["--source", str(big)], THRESHOLD) == THRESHOLD
    assert P.detect_bulk_invocation([], THRESHOLD) == 0


def test_default_threshold_is_one_gibibyte():
    assert P.BULK_THRESHOLD_BYTES == 1 << 30


# ---------------------------------------------------------------- resolution

def test_large_source_defaults_to_the_bulk_profile(tmp_path, pdir):
    d = resolve(["--source", str(make_source(tmp_path / "x"))], profiles_dir=pdir)
    assert d.applied and d.bulk_detected and d.source_bytes == THRESHOLD
    assert d.profiles == ["bulk_ingest"] and d.env_value == "bulk_ingest"


def test_large_shard_directory_defaults_to_the_bulk_profile(tmp_path, pdir):
    d = resolve(["--source", str(make_shard_dir(tmp_path / "d"))], profiles_dir=pdir)
    assert d.applied and d.profiles == ["bulk_ingest"]


def test_small_source_changes_nothing(tmp_path, pdir):
    d = resolve(["--source", str(make_source(tmp_path / "x", size=3))], profiles_dir=pdir)
    assert not d.applied and d.profiles is None and d.env_value is None and not d.bulk_detected


def test_user_profiles_are_kept_and_win_over_default(tmp_path, pdir):
    src = make_source(tmp_path / "x")
    d = resolve(["--source", str(src)], user_profiles=["mine", "bulk_ingest", "other"], profiles_dir=pdir)
    assert d.profiles == ["bulk_ingest", "mine", "other"]      # default first -> later user profiles win
    assert d.notes and "mine" in d.notes[0]


def test_env_var_always_wins_even_when_empty(tmp_path, pdir):
    src = make_source(tmp_path / "x")
    for env in ({P.ENV_VAR: "other"}, {P.ENV_VAR: ""}):
        d = resolve(["--source", str(src)], env, profiles_dir=pdir)
        assert not d.applied and d.profiles is None


def test_no_default_profile_flag_wins(tmp_path, pdir):
    d = resolve(["--source", str(make_source(tmp_path / "x")), "--no-default-profile"], profiles_dir=pdir)
    assert not d.applied and d.profiles is None


def test_explicit_profile_overrides_default(tmp_path, pdir):
    d = resolve(["--source", str(make_source(tmp_path / "x")), "--config-profile", "other"], profiles_dir=pdir)
    assert d.applied and d.profiles == ["other"]


def test_explicit_profile_is_repeatable_and_comma_separated(pdir):
    d = resolve(["--config-profile", "other,mine", "--config-profile=bulk_ingest"], profiles_dir=pdir)
    assert d.profiles == ["other", "mine", "bulk_ingest"]


def test_explicit_none_disables_all_profiles(tmp_path, pdir):
    d = resolve(["--source", str(make_source(tmp_path / "x")), "--config-profile", "none"],
                user_profiles=["mine"], profiles_dir=pdir)
    assert d.applied and d.profiles == [] and d.env_value == ""


def test_explicit_unknown_profile_is_an_error(pdir):
    with pytest.raises(ValueError, match="Unknown settings profile"):
        resolve(["--config-profile", "ghost"], profiles_dir=pdir)


def test_explicit_invalid_name_is_an_error(pdir):
    with pytest.raises(ValueError, match="Invalid settings profile name"):
        resolve(["--config-profile", "../etc"], profiles_dir=pdir)


def test_missing_bulk_profile_file_is_reported_not_applied(tmp_path):
    empty = make_profiles_dir(tmp_path / "empty_profiles")
    d = resolve(["--source", str(make_source(tmp_path / "x"))], profiles_dir=empty)
    assert d.bulk_detected and not d.applied and d.profiles is None
    assert "missing" in d.reason


def test_resolve_never_mutates_the_environment(tmp_path, pdir):
    env = {}
    resolve(["--source", str(make_source(tmp_path / "x"))], env, profiles_dir=pdir)
    assert env == {}


def test_apply_exports_env_var(tmp_path, pdir):
    env = {}
    d = P.apply_default_profiles(["--source", str(make_source(tmp_path / "x"))], env,
                                 user_profiles=["mine"], profiles_dir=pdir, threshold=THRESHOLD)
    assert env[P.ENV_VAR] == "bulk_ingest,mine" and d.applied


def test_apply_leaves_env_alone_when_not_applicable(tmp_path, pdir):
    env = {}
    P.apply_default_profiles(["--source", str(make_source(tmp_path / "x", size=1))], env,
                             user_profiles=[], profiles_dir=pdir, threshold=THRESHOLD)
    assert env == {}


# ---------------------------------------------------------------- shipped profiles

@pytest.mark.parametrize("name", ["bulk_ingest", "onnx_embedder", "sqlite_zstd"])
def test_shipped_profiles_exist_and_only_use_known_settings(name):
    assert P.profile_available(name)
    from cache.config import settings
    profile = importlib.import_module(f"config_profiles.{name}").PROFILE
    assert profile["name"] == name and profile["settings"]
    assert [k for k in profile["settings"] if not hasattr(settings, k)] == []


def test_shipped_profiles_contain_no_machine_specific_paths():
    for name in ("bulk_ingest", "onnx_embedder", "sqlite_zstd"):
        text = (REPO / "config_profiles" / f"{name}.py").read_text()
        assert "/home/" not in text and "C:\\" not in text, name


def test_bulk_profile_bounds_memory_with_sharded_ivfpq():
    s = importlib.import_module("config_profiles.bulk_ingest").PROFILE["settings"]
    assert s["DATASET_SHARDING_ENABLED"] is True and s["FAISS_INDEX_TYPE"] == "ivfpq"
    assert s["DATASET_SHARD_SIZE"] >= 100_000 and s["USE_BM25"] is False


# ---------------------------------------------------------------- user config

def test_user_config_profiles_reads_toml(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text('CONFIG_PROFILES = ["mine", "BadName", "other"]\n')
    assert P.user_config_profiles(cfg) == ["mine", "other"]


def test_user_config_profiles_is_forgiving(tmp_path):
    assert P.user_config_profiles(tmp_path / "missing.toml") == []
    bad = tmp_path / "bad.toml"
    bad.write_text("= = =")
    assert P.user_config_profiles(bad) == []
    scalar = tmp_path / "scalar.toml"
    scalar.write_text('CONFIG_PROFILES = "solo"\n')
    assert P.user_config_profiles(scalar) == ["solo"]


def test_parse_profile_names_dedupes_and_drops_none():
    assert P.parse_profile_names(["a,b", "a", "none", " c "]) == ["a", "b", "c"]
    assert P.parse_profile_names(["none"]) == []


# ---------------------------------------------------------------- adapter wiring (static)


# ---------------------------------------------------------------- CLI wiring

def _cli_tree():
    return ast.parse((REPO / "massingest" / "cli.py").read_text())


def test_cli_does_not_import_settings_at_module_level():
    """Profiles must be exported before cache.config builds the settings singleton."""
    for node in _cli_tree().body:
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        assert not any(n.startswith(("cache", "retrieval", "db", "shared")) for n in names), names


def test_cli_applies_default_profiles_before_any_settings_import():
    main = next(n for n in _cli_tree().body if isinstance(n, ast.FunctionDef) and n.name == "main")
    calls = [n for n in ast.walk(main) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "apply_default_profiles"]
    assert len(calls) == 1
