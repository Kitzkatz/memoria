"""Read-only view of Memoria's settings system, for the hub UI and headless runs.

Everything is derived from the repository itself, without importing
``cache.config`` (which needs pydantic and builds the live singleton):

* the **schema** (name, type, default, section, doc comment) comes from an AST
  walk of ``class Settings`` in ``cache/config.py``;
* **profiles** come from ``config_profiles/*.py`` (``PROFILE`` literal);
* the **effective view** replays the documented precedence

      defaults -> user config.toml -> ordered profiles -> MEMORY_* env -> hub overrides

  and records, per setting, which layer won.

Nothing here writes ``config.toml``.  Changes made in the UI become per-job
``MEMORY_<NAME>`` environment variables, which is the same mechanism the settings
loader already honours, so a run can be reproduced from the command line.
"""
from __future__ import annotations

from massingest import profiles as _profiles

import ast
import json
import os
import re
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

ENV_PREFIX = "MEMORY_"
PROFILES_ENV = "MEMORY_CONFIG_PROFILES"
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_DASH_RE = re.compile(r"^\s*#\s*-{5,}\s*$")
_TRUE = ("true", "1", "yes", "on")
_NONE = ("", "none", "null", "off", "false", "disabled")


class ConfigError(ValueError):
    """An override or profile selection that cannot be applied."""


# ----------------------------------------------------------------------
# schema
# ----------------------------------------------------------------------

@dataclass
class SettingField:
    name: str
    annotation: str
    kind: str                 # bool | int | float | str | list_str | optional_float | optional_int | optional_str | other
    default: Any
    default_repr: str
    section: str = ""
    doc: str = ""
    line: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


def _kind(annotation: str) -> str:
    a = annotation.replace(" ", "")
    table = {
        "bool": "bool", "int": "int", "float": "float", "str": "str",
        "List[str]": "list_str", "list[str]": "list_str",
        "Optional[float]": "optional_float", "float|None": "optional_float",
        "Optional[int]": "optional_int", "int|None": "optional_int",
        "Optional[str]": "optional_str", "str|None": "optional_str",
    }
    return table.get(a, "other")


def _default_of(node: Optional[ast.expr]):
    """Return (value, repr) of a field default, understanding pydantic ``Field``."""
    if node is None:
        return None, "None"
    try:
        if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "Field":
            for kw in node.keywords:
                if kw.arg == "default_factory":
                    body = kw.value.body if isinstance(kw.value, ast.Lambda) else None
                    if body is not None:
                        return ast.literal_eval(body), ast.unparse(body)
                    return [], "[]"       # list / dict / set factory
                if kw.arg == "default":
                    return ast.literal_eval(kw.value), ast.unparse(kw.value)
            return None, "None"
        return ast.literal_eval(node), ast.unparse(node)
    except (ValueError, SyntaxError):
        return None, ast.unparse(node)


def load_schema(repo_root) -> List[SettingField]:
    """Ordered settings schema, parsed from ``cache/config.py``."""
    path = Path(repo_root) / "cache" / "config.py"
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    tree = ast.parse(source)

    # section banners:  # -----  /  # Title  /  # -----   (a small state machine, because the
    # closing dash line of one banner must not be mistaken for the opening of the next)
    banners: List[tuple] = []
    state = 0                              # 0 outside, 1 expecting title, 2 inside banner
    for index, line in enumerate(lines):
        is_dash = bool(_DASH_RE.match(line))
        stripped = line.strip()
        if state == 0:
            state = 1 if is_dash else 0
        elif state == 1:
            if is_dash or not stripped.startswith("#"):
                state = 0
            else:
                title = stripped.lstrip("#").strip()
                if title:
                    banners.append((index + 1, title))
                state = 2
        else:
            if is_dash or not stripped.startswith("#"):
                state = 0

    def section_for(lineno: int) -> str:
        current = ""
        for at, title in banners:
            if at < lineno:
                current = title
        return current

    def doc_for(lineno: int) -> str:
        collected: List[str] = []
        i = lineno - 2                       # zero-based index of the line above
        while i >= 0:
            raw = lines[i].strip()
            if not raw.startswith("#") or _DASH_RE.match(lines[i]):
                break
            collected.append(raw.lstrip("#").strip())
            i -= 1
        return " ".join(reversed([c for c in collected if c]))

    fields: List[SettingField] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "Settings":
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    annotation = ast.unparse(stmt.annotation)
                    value, rep = _default_of(stmt.value)
                    fields.append(SettingField(
                        name=stmt.target.id, annotation=annotation, kind=_kind(annotation),
                        default=value, default_repr=rep, section=section_for(stmt.lineno),
                        doc=doc_for(stmt.lineno), line=stmt.lineno,
                    ))
            break
    if not fields:
        raise ConfigError(f"No Settings class found in {path}")
    return fields


# ----------------------------------------------------------------------
# coercion (mirrors cache.config._environment_overrides)
# ----------------------------------------------------------------------

def coerce(field_: SettingField, raw: Any) -> Any:
    """Convert a UI/env value to the field's Python type; raises ``ConfigError``."""
    kind = field_.kind
    try:
        if kind == "bool":
            if isinstance(raw, bool):
                return raw
            return str(raw).strip().lower() in _TRUE
        if kind == "int":
            if isinstance(raw, bool):
                raise ValueError("bool is not an int")
            return int(str(raw).replace("_", "")) if isinstance(raw, str) else int(raw)
        if kind in ("float",):
            return float(raw)
        if kind == "optional_float":
            if raw is None or str(raw).strip().lower() in _NONE:
                return None
            return float(raw)
        if kind == "optional_int":
            if raw is None or str(raw).strip().lower() in _NONE:
                return None
            return int(raw)
        if kind == "optional_str":
            if raw is None or str(raw).strip().lower() in ("none", "null"):
                return None
            return str(raw)
        if kind == "list_str":
            if isinstance(raw, (list, tuple)):
                return [str(x) for x in raw]
            text = str(raw).strip()
            if text.startswith("["):
                parsed = json.loads(text)
                if not isinstance(parsed, list):
                    raise ValueError("expected a JSON list")
                return [str(x) for x in parsed]
            return [item.strip() for item in text.split(",") if item.strip()]
        return raw if not isinstance(raw, str) else raw
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid value for {field_.name} ({field_.annotation}): {raw!r}") from exc


def to_env_value(field_: SettingField, value: Any) -> str:
    """Serialise a coerced value the way the env loader parses it back."""
    if field_.kind == "bool":
        return "true" if value else "false"
    if field_.kind in ("optional_float", "optional_int", "optional_str") and value is None:
        return "none"
    if field_.kind == "list_str":
        return json.dumps(list(value))
    return str(value)


# ----------------------------------------------------------------------
# profiles
# ----------------------------------------------------------------------

@dataclass
class ProfileInfo:
    name: str
    description: str
    settings: Dict[str, Any]
    path: str
    problems: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def discover_profiles(repo_root, schema: Optional[Sequence[SettingField]] = None) -> List[ProfileInfo]:
    """Parse ``config_profiles/*.py`` (``PROFILE`` literal) without importing them."""
    directory = Path(repo_root) / "config_profiles"
    known = {f.name for f in schema} if schema is not None else None
    out: List[ProfileInfo] = []
    if not directory.is_dir():
        return out
    for path in sorted(directory.glob("*.py")):
        if path.name.startswith("_"):
            continue
        name = path.stem
        info = ProfileInfo(name=name, description="", settings={}, path=str(path))
        if not _NAME_RE.fullmatch(name):
            info.problems.append("invalid profile name")
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            profile = None
            for node in tree.body:
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PROFILE" for t in node.targets):
                    profile = ast.literal_eval(node.value)
            if not isinstance(profile, dict):
                info.problems.append("PROFILE is missing or not a literal mapping")
            else:
                info.description = str(profile.get("description", ""))
                settings = profile.get("settings", {})
                if isinstance(settings, dict):
                    info.settings = settings
                else:
                    info.problems.append("PROFILE['settings'] is not a mapping")
                if profile.get("name", name) != name:
                    info.problems.append("PROFILE name does not match the file name")
                if "CONFIG_PROFILES" in info.settings:
                    info.problems.append("a profile cannot select other profiles")
                if known is not None:
                    unknown = sorted(set(info.settings) - known)
                    if unknown:
                        info.problems.append(f"unknown settings: {unknown}")
        except (OSError, SyntaxError, ValueError) as exc:
            info.problems.append(f"cannot parse: {exc}")
        out.append(info)
    return out


# ----------------------------------------------------------------------
# user config.toml
# ----------------------------------------------------------------------

def default_user_config_path() -> Path:
    try:
        from platformdirs import user_config_path
        return Path(user_config_path("memoria")) / "config.toml"
    except Exception:
        return Path.home() / ".config" / "memoria" / "config.toml"


def read_user_toml(path=None) -> Dict[str, Any]:
    p = Path(path) if path else default_user_config_path()
    if not p.is_file():
        return {}
    try:
        with p.open("rb") as handle:
            data = tomllib.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, tomllib.TOMLDecodeError):
        return {}


# ----------------------------------------------------------------------
# service
# ----------------------------------------------------------------------

@dataclass
class EffectiveSetting:
    name: str
    value: Any
    default: Any
    source: str               # default | toml | profile:<name> | env | override
    kind: str
    section: str
    doc: str
    changed: bool

    def as_dict(self) -> dict:
        return asdict(self)


class ConfigService:
    def __init__(self, repo_root, *, user_config_path=None, environ: Optional[Mapping[str, str]] = None):
        self.repo_root = Path(repo_root)
        self.user_config_path = Path(user_config_path) if user_config_path else default_user_config_path()
        self.environ = os.environ if environ is None else environ
        self._schema: Optional[List[SettingField]] = None

    # ---- schema / profiles -------------------------------------------
    @property
    def schema(self) -> List[SettingField]:
        if self._schema is None:
            self._schema = load_schema(self.repo_root)
        return self._schema

    @property
    def by_name(self) -> Dict[str, SettingField]:
        return {f.name: f for f in self.schema}

    def profiles(self) -> List[ProfileInfo]:
        return discover_profiles(self.repo_root, self.schema)

    def profile(self, name: str) -> ProfileInfo:
        for p in self.profiles():
            if p.name == name:
                return p
        raise ConfigError(f"Unknown settings profile: {name!r}")

    def sections(self) -> List[str]:
        seen: List[str] = []
        for f in self.schema:
            if f.section not in seen:
                seen.append(f.section)
        return seen

    def profile_diff(self, name: str) -> List[dict]:
        """What a profile changes relative to the built-in defaults."""
        info = self.profile(name)
        by = self.by_name
        rows = []
        for key, value in info.settings.items():
            f = by.get(key)
            rows.append({
                "name": key, "profile_value": value,
                "default": f.default if f else None, "known": f is not None,
                "changed": bool(f) and f.default != value,
            })
        return rows

    # ---- effective view ----------------------------------------------
    def selected_profiles(self, explicit: Optional[Sequence[str]] = None) -> List[str]:
        """Profiles in effect: explicit selection, else env, else user TOML."""
        if explicit is not None:
            return [p for p in explicit if p]
        if PROFILES_ENV in self.environ:
            raw = self.environ[PROFILES_ENV]
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    return [str(p) for p in parsed]
            except ValueError:
                pass
            return [p.strip() for p in raw.split(",") if p.strip()]
        value = read_user_toml(self.user_config_path).get("CONFIG_PROFILES", [])
        return [str(p) for p in value] if isinstance(value, list) else []

    def effective(
        self,
        profiles: Optional[Sequence[str]] = None,
        overrides: Optional[Mapping[str, Any]] = None,
        *,
        include_env: bool = True,
        include_toml: bool = True,
    ) -> List[EffectiveSetting]:
        by = self.by_name
        toml_values = read_user_toml(self.user_config_path) if include_toml else {}
        chosen = self.selected_profiles(profiles)
        infos = {p.name: p for p in self.profiles()}
        for name in chosen:
            if name not in infos:
                raise ConfigError(f"Unknown settings profile: {name!r}")

        values: Dict[str, Any] = {f.name: f.default for f in self.schema}
        source: Dict[str, str] = {f.name: "default" for f in self.schema}

        for name, raw in toml_values.items():
            if name in by:
                values[name] = coerce(by[name], raw)
                source[name] = "toml"
        for profile_name in chosen:
            for name, raw in infos[profile_name].settings.items():
                if name in by:
                    values[name] = coerce(by[name], raw)
                    source[name] = f"profile:{profile_name}"
        if include_env:
            for key, raw in self.environ.items():
                if key.startswith(ENV_PREFIX) and key[len(ENV_PREFIX):] in by and key != PROFILES_ENV:
                    name = key[len(ENV_PREFIX):]
                    try:
                        values[name] = coerce(by[name], raw)
                        source[name] = "env"
                    except ConfigError:
                        source[name] = "env(invalid)"
        for name, raw in (overrides or {}).items():
            if name not in by:
                raise ConfigError(f"Unknown setting: {name!r}")
            values[name] = coerce(by[name], raw)
            source[name] = "override"

        return [
            EffectiveSetting(
                name=f.name, value=values[f.name], default=f.default, source=source[f.name],
                kind=f.kind, section=f.section, doc=f.doc, changed=values[f.name] != f.default,
            )
            for f in self.schema
        ]

    def effective_map(self, *args, **kwargs) -> Dict[str, Any]:
        return {e.name: e.value for e in self.effective(*args, **kwargs)}

    # ---- applying to a job -------------------------------------------
    def env_for_job(
        self,
        profiles: Optional[Sequence[str]] = None,
        overrides: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, str]:
        """``MEMORY_*`` variables that reproduce a selection when passed to a subprocess."""
        env: Dict[str, str] = {}
        by = self.by_name
        if profiles is not None:
            known = {p.name for p in self.profiles()}
            for name in profiles:
                if name not in known:
                    raise ConfigError(f"Unknown settings profile: {name!r}")
            env[PROFILES_ENV] = ",".join(profiles)
        for name, raw in (overrides or {}).items():
            if name not in by:
                raise ConfigError(f"Unknown setting: {name!r}")
            env[ENV_PREFIX + name] = to_env_value(by[name], coerce(by[name], raw))
        return env

    def toml_snippet(self, overrides: Mapping[str, Any], profiles: Optional[Sequence[str]] = None) -> str:
        by = self.by_name
        lines = ["# Paste into your Memoria config.toml"]
        if profiles:
            lines.append("CONFIG_PROFILES = " + json.dumps(list(profiles)))
        for name, raw in overrides.items():
            if name not in by:
                raise ConfigError(f"Unknown setting: {name!r}")
            value = coerce(by[name], raw)
            lines.append(f"{name} = {_toml_literal(value)}")
        return "\n".join(lines) + "\n"

    # ---- preflight ----------------------------------------------------
    def preflight(self, effective: Mapping[str, Any], *, adapter: str = "", values: Optional[Mapping[str, Any]] = None) -> List[dict]:
        """Machine-specific problems that would otherwise surface hours into a run."""
        problems: List[dict] = []

        def add(level, setting, message):
            problems.append({"level": level, "setting": setting, "message": message})

        def path_exists(value) -> bool:
            if not value:
                return False
            p = Path(str(value)).expanduser()
            return p.exists() or (self.repo_root / p).exists()

        backend = str(effective.get("EMBEDDER_BACKEND", "torch"))
        if backend.startswith("onnx"):
            onnx_dir = effective.get("EMBEDDER_ONNX_PATH")
            if not onnx_dir:
                add("error", "EMBEDDER_ONNX_PATH", "ONNX backend selected but EMBEDDER_ONNX_PATH is empty.")
            elif not path_exists(onnx_dir):
                add("error", "EMBEDDER_ONNX_PATH", f"ONNX model directory not found: {onnx_dir}")
            else:
                model = effective.get("EMBEDDER_ONNX_MODEL")
                if model and not (Path(str(onnx_dir)).expanduser() / str(model)).exists():
                    add("error", "EMBEDDER_ONNX_MODEL", f"{model} not found inside {onnx_dir}")
        if str(effective.get("DB_COMPRESSION", "none")).lower() == "sqlite_zstd":
            lib = effective.get("DB_ZSTD_LIBRARY")
            if not lib or not path_exists(lib):
                add("warning", "DB_ZSTD_LIBRARY",
                    f"sqlite-zstd library not found ({lib or 'unset'}); the DB silently falls back to uncompressed storage.")
        if effective.get("SECOND_EMBEDDER_PATH") and not path_exists(effective.get("SECOND_EMBEDDER_PATH")):
            add("warning", "SECOND_EMBEDDER_PATH", f"Second embedder path not found: {effective.get('SECOND_EMBEDDER_PATH')}")
        if effective.get("USE_CROSS_ENCODER") and not path_exists(effective.get("CROSS_ENCODER_MODEL_PATH")):
            add("warning", "CROSS_ENCODER_MODEL_PATH", "Cross-encoder enabled but its model path was not found.")

        if adapter == "massingest":
            source = (values or {}).get("source")
            large = bool(source) and _profiles.source_size_bytes(source) >= _profiles.BULK_THRESHOLD_BYTES
            if large and effective.get("USE_BM25"):
                add("error", "USE_BM25",
                    "An in-memory BM25 index is not safe for a large collection. Disable USE_BM25 "
                    "(use FTS5 for lexical retrieval) or select the bulk_ingest profile.")
            if large and not effective.get("DATASET_SHARDING_ENABLED"):
                add("error", "DATASET_SHARDING_ENABLED",
                    "Large ingestions require physical dataset sharding (select the bulk_ingest profile).")
            if large and int(effective.get("DATASET_SHARD_SIZE") or 0) < 100_000:
                add("error", "DATASET_SHARD_SIZE", "A shard size below 100,000 is unsafe for a large collection.")
        return problems


def _toml_literal(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_literal(v) for v in value) + "]"
    if value is None:
        return '""   # None: remove the key to restore the default'
    return json.dumps(str(value))


__all__ = [
    "ConfigService", "ConfigError", "SettingField", "ProfileInfo", "EffectiveSetting",
    "load_schema", "discover_profiles", "coerce", "to_env_value", "read_user_toml",
    "default_user_config_path", "PROFILES_ENV", "ENV_PREFIX",
]
