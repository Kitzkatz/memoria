"""The hub's HTTP layer: a JSON API plus the single-page UI, standard library only.

``HubApp.handle`` is a pure ``(method, path, query, headers, body) -> response``
function, so the whole API is testable without sockets; :func:`serve` wraps it in
``ThreadingHTTPServer``.

Because this server can launch processes and read files, it is hardened:

* binds to loopback by default and *refuses* a non-loopback bind without a token;
* every request's ``Host`` header must be a loopback name, the address the
  connection arrived on, or explicitly allowed, which defeats DNS-rebinding;
* an ``Origin``, when sent, must be the Hub's own; request bodies must be JSON;
* every non-GET request must carry ``X-Hub-Request: 1``, which a cross-site page
  cannot add without a CORS preflight (the server never grants one) -- this is the
  CSRF defence;
* token in the ``X-Hub-Token`` header (never in the URL), required for any use
  from another computer;
* file browsing, result reading and job inputs are confined to configured roots;
* only registry-defined commands can be launched; there is no "run this string".
"""
from __future__ import annotations

import json
import mimetypes
import types
import urllib.error
import urllib.request
import os
import re
import secrets
import socket
import sys
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

from massingest import sources as _sources
from shared import net_security as _net

from . import confine as _confine
from . import fsbrowse, registry, results as _results, system as _system
from . import shards as _shards
from . import tenants as _tenants
from .configview import ConfigError, ConfigService
from .jobs import JobError, JobManager
from .launch import plan_launch
from .presets import PresetError, PresetStore
from .scripts import SHELLS, export_script
from .state import hub_home as _hub_home
from .system import proc_rss_mb

STATIC_DIR = Path(__file__).resolve().parent / "static"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}
TOKEN_VARIABLE = "MEMORIA_HUB_TOKEN"
SECRET_SETTINGS = ("DIST_TOKEN",)
MAX_BODY = 4 * 1024 * 1024


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass
class Response:
    status: int
    body: bytes
    content_type: str = "application/json; charset=utf-8"
    headers: Optional[Dict[str, str]] = None


def _json(data: Any, status: int = 200) -> Response:
    return Response(status, json.dumps(data, default=str).encode("utf-8"))


class HubApp:
    def __init__(
        self,
        repo_root,
        *,
        home=None,
        token: Optional[str] = None,
        roots: Optional[List[Path]] = None,
        allowed_hosts: Optional[set] = None,
        max_concurrent: int = 2,
        user_config_path=None,
        environ: Optional[dict] = None,
        popen: Optional[Callable] = None,
    ):
        self.repo_root = Path(repo_root).resolve()
        self.home = _hub_home(home)
        self.token = token or None
        self.roots = [Path(r).resolve() for r in (roots or fsbrowse.default_roots(self.repo_root))]
        self.allowed_hosts = LOOPBACK_HOSTS | set(allowed_hosts or ())
        self.environ = os.environ if environ is None else environ
        self.config = ConfigService(self.repo_root, user_config_path=user_config_path, environ=self.environ)
        kwargs = {"popen": popen} if popen else {}
        self.jobs = JobManager(self.home, max_concurrent=max_concurrent, repo_root=self.repo_root, **kwargs)
        self.presets = PresetStore(self.home)
        self.tenants = _tenants.TenantStore(self.home, self.repo_root)
        self.guis = _tenants.GuiProcesses(self.tenants, self.environ)
        self._routes: List[Tuple[str, "re.Pattern", Callable]] = []
        self._register()

    # ---- routing ---------------------------------------------------------
    def route(self, method: str, pattern: str, fn: Callable) -> None:
        self._routes.append((method, re.compile("^" + pattern + "$"), fn))

    def _register(self) -> None:
        r = self.route
        r("GET", r"/api/health", lambda **_: {"ok": True})
        r("GET", r"/api/meta", self._meta)
        r("GET", r"/api/adapters", lambda **_: {"adapters": registry.listing()})
        r("GET", r"/api/tenants", self._tenant_list)
        r("POST", r"/api/tenants", self._tenant_create)
        r("POST", r"/api/tenants/(?P<name>[a-z0-9_-]+)/start", self._tenant_start)
        r("POST", r"/api/tenants/(?P<name>[a-z0-9_-]+)/stop", self._tenant_stop)
        r("POST", r"/api/tenants/(?P<name>[a-z0-9_-]+)/delete", self._tenant_delete)
        r("GET", r"/api/system", lambda **_: _system.system_info(self.repo_root, self.home))
        r("GET", r"/api/config/schema", self._config_schema)
        r("GET", r"/api/config/profiles", self._config_profiles)
        r("GET", r"/api/config/profile/(?P<name>[a-z][a-z0-9_]*)", self._config_profile)
        r("POST", r"/api/config/effective", self._config_effective)
        r("POST", r"/api/config/snippet", self._config_snippet)
        r("GET", r"/api/fs/list", self._fs_list)
        r("GET", r"/api/fs/places", lambda **_: {"places": fsbrowse.places(self.repo_root, self.roots)})
        r("POST", r"/api/detect", self._detect)
        r("POST", r"/api/source/preview", self._source_preview)
        r("POST", r"/api/preview", self._preview)
        r("POST", r"/api/export", self._export)
        r("GET", r"/api/jobs", lambda **_: {"jobs": self.jobs.list()})
        r("POST", r"/api/jobs", self._job_start)
        r("GET", r"/api/jobs/(?P<job_id>[0-9a-z\-]+)", self._job_get)
        r("GET", r"/api/jobs/(?P<job_id>[0-9a-z\-]+)/log", self._job_log)
        r("POST", r"/api/jobs/(?P<job_id>[0-9a-z\-]+)/cancel", self._job_cancel)
        r("DELETE", r"/api/jobs/(?P<job_id>[0-9a-z\-]+)", self._job_delete)
        r("GET", r"/api/presets", lambda **_: {"presets": self.presets.list()})
        r("POST", r"/api/presets", self._preset_save)
        r("DELETE", r"/api/presets/(?P<name>.+)", self._preset_delete)
        r("GET", r"/api/shards/settings", lambda **_: {"settings": _shards.settings_view(self.config)})
        r("POST", r"/api/shards/settings", lambda body, **_: {"path": str(_shards.save_settings(self.config, body.get("values") or {}))})
        r("POST", r"/api/shards/status", lambda body, **_: _shards.status(self._scoped(body), self._shard_paths(body)))
        r("POST", r"/api/shards/cleanup", lambda body, **_: _shards.cleanup(self._scoped(body), self._shard_paths(body)))
        r("POST", r"/api/shards/clamp", lambda body, **_: _shards.clamp(self._scoped(body), self._shard_paths(body)))
        r("POST", r"/api/shards/consolidate", lambda body, **_: _shards.consolidate(self._scoped(body), self._shard_paths(body), self.home))
        r("POST", r"/api/shards/log", lambda body, **_: _shards.log_tail(self.home, body.get("name")))
        r("GET", r"/api/clamp", self._clamp)
        r("POST", r"/api/clamp", self._clamp)
        r("POST", r"/api/perf/estimate", self._perf_estimate)
        r("GET", r"/api/perf/probe", self._perf_probe)
        r("POST", r"/api/distributed/status", self._distributed_status)
        r("GET", r"/api/results", self._results_list)
        r("GET", r"/api/results/summary", self._results_summary)
        r("GET", r"/api/results/compare", self._results_compare)

    # ---- entry point ----------------------------------------------------------
    def handle(self, method: str, raw_path: str, headers: Dict[str, str], body: bytes = b"",
               local: Optional[str] = None, peer: Optional[str] = None) -> Response:
        """``local``/``peer`` are the socket addresses of the connection, when there is one."""
        headers = {k.lower(): v for k, v in headers.items()}
        parsed = urlparse(raw_path)
        path = unquote(parsed.path)
        query = {k: v[-1] for k, v in parse_qs(parsed.query, keep_blank_values=True).items()}
        try:
            name = self._check_host(headers, local)
            self._check_origin(headers)
            if path.startswith("/api/"):
                remote = (_net.address_is_remote(local) or _net.address_is_remote(peer)
                          or any(h in headers for h in ("forwarded", "x-forwarded-for", "x-real-ip"))
                          or not (_net.is_loopback_host(name) or name == _net.normalize_host(local or "")))
                if remote and not _net.token_is_strong(self.token):
                    raise ApiError(403, f"remote access needs a token of at least {_net.MIN_REMOTE_TOKEN} characters")
                self._check_auth(headers)
                if method not in ("GET", "HEAD") and headers.get("x-hub-request") != "1":
                    raise ApiError(403, "missing X-Hub-Request header")
                media = headers.get("content-type", "").split(";", 1)[0].strip().lower()
                if method not in ("GET", "HEAD") and (media or body) and media != "application/json":
                    raise ApiError(415, "Content-Type must be application/json")
                return self._dispatch(method, path, query, body)
            if method not in ("GET", "HEAD"):
                raise ApiError(405, "method not allowed")
            return self._static(path)
        except _confine.Refused as exc:
            return _json({"error": str(exc)}, 403)
        except ApiError as exc:
            return _json({"error": exc.message}, exc.status)
        except (JobError, ConfigError, PresetError, fsbrowse.BrowseError, _results.ResultError, KeyError, ValueError) as exc:
            return _json({"error": str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc)}, 400)
        except FileNotFoundError as exc:
            return _json({"error": str(exc)}, 404)
        except Exception as exc:  # pragma: no cover - defensive: never leak a traceback to the browser
            return _json({"error": f"internal error: {type(exc).__name__}"}, 500)

    def _check_host(self, headers, local) -> str:
        name = _net.host_name(headers.get("host", ""))
        allowed = {_net.normalize_host(h) for h in self.allowed_hosts} | _net.listed_hosts(self.environ)
        if local:
            allowed.add(_net.normalize_host(local))
        if not name or name not in allowed:
            raise ApiError(403, "forbidden host header")
        return name

    def _check_origin(self, headers) -> None:
        origin = headers.get("origin")
        if origin is None:
            return
        host = headers.get("host", "")
        # The Hub speaks plain HTTP; https covers a TLS proxy in front of it.
        if not (_net.same_origin(origin, "http", host) or _net.same_origin(origin, "https", host)):
            raise ApiError(403, "cross-origin request refused")

    def _check_auth(self, headers) -> None:
        if not self.token:
            return
        if not _net.token_matches(str(headers.get("x-hub-token") or ""), self.token):
            raise ApiError(401, "missing or invalid hub token")

    def _dispatch(self, method, path, query, body) -> Response:
        data: Dict[str, Any] = {}
        if method in ("POST", "PUT", "DELETE") and body:
            if len(body) > MAX_BODY:
                raise ApiError(413, "request body too large")
            try:
                data = json.loads(body.decode("utf-8"))
            except ValueError as exc:
                raise ApiError(400, f"invalid JSON body: {exc}") from exc
            if not isinstance(data, dict):
                raise ApiError(400, "JSON body must be an object")
        path_exists = False
        for m, pattern, fn in self._routes:
            match = pattern.match(path)
            if not match:
                continue
            path_exists = True
            if m != method and not (method == "HEAD" and m == "GET"):
                continue
            result = fn(query=query, body=data, **match.groupdict())
            return result if isinstance(result, Response) else _json(result)
        if path_exists:
            raise ApiError(405, "method not allowed")
        raise ApiError(404, "unknown endpoint")

    def _static(self, path: str) -> Response:
        rel = "index.html" if path in ("", "/") else path.lstrip("/")
        target = (STATIC_DIR / rel).resolve()
        if STATIC_DIR.resolve() not in target.parents and target != STATIC_DIR.resolve():
            raise ApiError(404, "not found")
        if not target.is_file():
            raise ApiError(404, "not found")
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        extra = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                 "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:"}
        return Response(200, target.read_bytes(), ctype + ("; charset=utf-8" if ctype.startswith("text/") else ""), extra)

    # ---- handlers -----------------------------------------------------------------
    def _meta(self, **_):
        return {"name": "Memoria Hub", "repo_root": str(self.repo_root), "home": str(self.home),
                "auth": bool(self.token), "adapters": len(registry.REGISTRY), "shells": list(SHELLS),
                "roots": [str(r) for r in self.roots], "max_concurrent": self.jobs.max_concurrent,
                "active_jobs": self.jobs.active_count(), "user_config": str(self.config.user_config_path)}

    def _config_schema(self, **_):
        return {"fields": [f.as_dict() for f in self.config.schema], "sections": self.config.sections()}

    def _config_profiles(self, **_):
        return {"profiles": [p.as_dict() for p in self.config.profiles()],
                "active": self.config.selected_profiles(None)}

    def _config_profile(self, name, **_):
        info = self.config.profile(name)
        return {"profile": info.as_dict(), "diff": self.config.profile_diff(name)}

    def _config_effective(self, body, **_):
        profiles = body.get("profiles")
        eff = self.config.effective(profiles=profiles, overrides=body.get("overrides") or {})
        rows = [e.as_dict() for e in eff]
        for row in rows:
            if row["name"] in SECRET_SETTINGS and row["value"]:
                row["value"] = "<set>"              # a secret is never sent back to the page
        return {"settings": rows, "profiles": self.config.selected_profiles(profiles),
                "changed": sum(1 for e in eff if e.changed)}

    def _config_snippet(self, body, **_):
        return {"toml": self.config.toml_snippet(body.get("overrides") or {}, body.get("profiles"))}

    def _fs_list(self, query, **_):
        return fsbrowse.list_dir(query.get("path") or str(self.repo_root), self.roots,
                                 show_hidden=query.get("hidden") == "1")

    def _detect(self, body, **_):
        path = fsbrowse.resolve_inside(body.get("path", ""), self.roots)
        return registry.detect_dataset(path)

    def _source_preview(self, body, **_):
        path = fsbrowse.resolve_inside(body.get("path", ""), self.roots)
        spec = _sources.SourceSpec(
            str(path), format=body.get("format") or "auto", id_field=body.get("id_field") or None,
            text_field=body.get("text_field") or None, strict=bool(body.get("strict")),
            list_key=body.get("list_key") or None)
        files = spec.shard_files()
        info: Dict[str, Any] = {"path": str(path), "files": len(files),
                                "format": spec.format if spec.format != "auto" else _sources.sniff_format(files[0])}
        info["preview"] = _sources.preview(spec, n=min(int(body.get("n", 5)), 25))
        if body.get("count"):
            info["records"] = _sources.count_records(spec, limit=int(body.get("count_limit", 5_000_000)))
        return info

    def _plan(self, body, *, events: bool = False):
        adapter = body.get("adapter")
        if not adapter:
            raise ApiError(400, "adapter is required")
        spec = registry.get(adapter)
        profiles = body.get("profiles")
        if profiles is not None and not isinstance(profiles, list):
            raise ApiError(400, "profiles must be a list or null")
        values = dict(body.get("values") or {})
        if adapter == "distributed_worker":
            values.pop("token", None)        # travels in the environment, never on a command line
        # Checked before validation, which would otherwise reveal whether an outside path exists.
        values = _confine.check_values(adapter, values, self.roots, self.repo_root)
        plan = plan_launch(
            adapter, values, repo_root=self.repo_root, config=self.config,
            profiles=profiles,
            overrides={k: v for k, v in (body.get("overrides") or {}).items() if k not in SECRET_SETTINGS},
            events_path="@EVENTS@" if (events and spec.events_flag) else None, environ=self.environ)
        tenant = body.get("tenant")
        if tenant:          # applied last, so no override can point a tenant at another tenant's data
            plan.env.update(self.tenants.env(tenant, {**self.environ, **plan.env}))
            plan.cwd = str(self.tenants.path(tenant))
        return plan

    def _shard_paths(self, body):
        base = self._scoped(body).repo_root
        out = dict(body)
        for key in ("source", "cache_dir"):
            value = str(body.get(key) or "").strip()
            if value:
                out[key] = _confine.check(value, self.roots, base)
        return out

    # ---- tenants ----------------------------------------------------------
    def _scoped(self, body):
        """The config object shard actions run with: the Hub's, or pointed at one tenant."""
        tenant = body.get("tenant")
        if not tenant:
            return self.config
        return types.SimpleNamespace(repo_root=self.tenants.path(tenant),
                               environ=self.tenants.process_env(tenant, self.environ))

    def _tenant_jobs(self, name):
        return [j for j in self.jobs.list()
                if j.get("status") in ("starting", "running", "cancelling")
                and (j.get("env") or {}).get("MEMORIA_TENANT") == name]

    def _tenant_list(self, **_):
        rows = []
        for tenant in self.tenants.list():
            tenant["has_token"] = bool(tenant.pop("dist_token", ""))        # secrets are not listed
            tenant["has_api_key"] = bool(tenant.pop("api_key", ""))
            tenant["status"] = self.guis.status(tenant)
            tenant["running_jobs"] = len(self._tenant_jobs(tenant["name"]))
            rows.append(tenant)
        return {"tenants": rows}

    def _tenant_create(self, body, **_):
        made = self.tenants.create(str(body.get("name") or ""), body.get("gui_port") or None,
                                   body.get("dist_port") or None, str(body.get("dist_token") or ""),
                                   require_key=bool(body.get("require_key")))
        return {**self._tenant_list(), "api_key": made.get("api_key") or None}      # shown once, on creation

    def _tenant_start(self, name, **_):
        self.guis.start(name)
        return self._tenant_list()

    def _tenant_stop(self, name, **_):
        self.guis.stop(name)
        return self._tenant_list()

    def _tenant_delete(self, name, body, **_):
        if self._tenant_jobs(name):
            raise ApiError(409, "this tenant has a running job; cancel it or wait for it")
        self.tenants.delete(name, str(body.get("confirm") or ""))
        return self._tenant_list()

    def _preview(self, body, **_):
        return self._plan(body).as_dict()

    def _export(self, body, **_):
        shell = body.get("shell", "bash")
        if shell not in SHELLS:
            raise ApiError(400, f"shell must be one of {list(SHELLS)}")
        plan = self._plan(body)
        return {"script": export_script(plan, shell), "shell": shell, "ok": plan.ok, "errors": plan.errors}

    def _job_start(self, body, **_):
        plan = self._plan(body, events=True)
        if not plan.ok:
            return _json({"error": "launch plan has errors", "plan": plan.as_dict()}, 400)
        spec = registry.get(plan.adapter)
        tenant, extra = body.get("tenant"), None
        if tenant:
            extra = self.tenants.secret_env(tenant)          # kept out of the job record and exports
            values = body.get("values") or {}
            if (plan.adapter == "massingest" and values.get("store") == "main" and not values.get("dry_run")
                    and _tenants.port_in_use(self.tenants.get(tenant)["gui_port"])):
                raise ApiError(409, "stop this tenant's GUI before ingesting into its main store "
                                    "(both would write the same index)")
        secret = (body.get("overrides") or {}).get("DIST_TOKEN")
        if secret:
            extra = {**(extra or {}), "MEMORY_DIST_TOKEN": str(secret)}
        token = (body.get("values") or {}).get("token")
        if plan.adapter == "distributed_worker" and token:
            extra = {**(extra or {}), "MEMORY_DIST_TOKEN": str(token)}
        job = self.jobs.start(plan, label=str(body.get("label") or ""), parser=spec.parser, extra_env=extra)
        return {"job": job.meta()}

    def _job_get(self, job_id, **_):
        data = self.jobs.progress(job_id)
        data["rss_mb"] = proc_rss_mb(self.jobs.get(job_id).pid) if self.jobs.get(job_id).status in ("running", "cancelling") else None
        return data

    def _job_log(self, job_id, query, **_):
        return self.jobs.tail(job_id, since=int(query.get("since", 0)), limit=int(query.get("limit", 2000)))

    def _job_cancel(self, job_id, **_):
        return {"job": self.jobs.cancel(job_id).meta()}

    def _job_delete(self, job_id, **_):
        self.jobs.remove(job_id)
        return {"deleted": job_id}

    def _preset_save(self, body, **_):
        values = dict(body.get("values") or {})
        values.pop("token", None)            # presets are plain files
        overrides = {k: v for k, v in (body.get("overrides") or {}).items() if k not in SECRET_SETTINGS}
        saved = self.presets.save(
            str(body.get("name", "")), str(body.get("adapter", "")), values,
            profiles=body.get("profiles"), overrides=overrides, notes=str(body.get("notes", "")))
        return {"preset": saved}

    def _preset_delete(self, name, **_):
        self.presets.delete(unquote(name))
        return {"deleted": name}

    # ---- clamp / perf / distributed -----------------------------------------------
    def _effective_ns(self, body):
        profiles = body.get("profiles")
        eff = self.config.effective_map(profiles=profiles if isinstance(profiles, list) else None,
                                        overrides=body.get("overrides") or {})
        return types.SimpleNamespace(**eff), eff

    def _clamp(self, body=None, query=None, **_):
        import memclamp
        ns, _eff = self._effective_ns(body or {})
        clamp = memclamp.MemoryClamp(memclamp.policy_from_settings(ns), adapter=(body or {}).get("adapter") or (query or {}).get("adapter"))
        out = clamp.status()
        out["strategies"] = memclamp.registered_strategies()
        return out

    def _perf_estimate(self, body, **_):
        import perf
        ns, eff = self._effective_ns(body)
        spec = perf.spec_from_settings(ns, self.repo_root)
        unit = perf.unit_for_settings(ns)
        docs = int(body.get("docs") or 0)
        if docs < 1:
            raise ApiError(400, "docs must be a positive integer")
        peak = float(body.get("peak") or (eff.get("PERF_PEAK_GOPS") if unit == "GOPS" else eff.get("PERF_PEAK_GFLOPS")) or 0) or None
        measured = float(body["measured_docs_per_s"]) if body.get("measured_docs_per_s") else None
        max_seq = int(eff.get("PERF_MAX_SEQ_LENGTH") or 0) or int(eff.get("EMBEDDER_MAX_SEQ_LENGTH") or 0) or 256
        est = perf.estimate_run(spec, docs=docs, avg_words=float(body.get("avg_words") or 55), tokens_per_word=float(eff.get("PERF_TOKENS_PER_WORD") or 1.3),
                                max_seq=max_seq, padding_efficiency=float(body.get("padding_efficiency") or 1.0), peak_gflops=peak,
                                measured_docs_per_s=measured)
        q = perf.query_cost(spec, query_tokens=int(body.get("query_tokens") or 12), index_kind=str(eff.get("FAISS_INDEX_TYPE", "flat")),
                            ntotal=docs, dim=spec.hidden, nlist=int(eff.get("FAISS_NLIST", 4096)), nprobe=int(eff.get("FAISS_NPROBE", 32)),
                            m=int(eff.get("FAISS_M", 96)), nbits=int(eff.get("FAISS_NBITS", 8)))
        return {"estimate": est, "query": q, "unit": unit, "model": spec.as_dict(), "peak": peak,
                "backend": eff.get("EMBEDDER_BACKEND"), "onnx_model": eff.get("EMBEDDER_ONNX_MODEL")}

    def _perf_probe(self, query, **_):
        import perf
        return perf.probe_gflops(min(max(float(query.get("seconds", 0.6)), 0.1), 3.0))

    def _distributed_status(self, body, **_):
        url = str(body.get("url") or "").strip().rstrip("/")
        if not url.lower().startswith(("http://", "https://")):
            raise ApiError(400, "url must start with http:// or https://")
        req = urllib.request.Request(url + "/v1/status")
        if body.get("token"):
            req.add_header("Authorization", f"Bearer {body['token']}")
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                raw = resp.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                return {"ok": False, "error": "status response too large"}
            return {"ok": True, "status": json.loads(raw.decode("utf-8"))}
        except urllib.error.HTTPError as exc:
            return {"ok": False, "error": "coordinator refused the token" if exc.code == 401 else f"coordinator returned HTTP {exc.code}"}
        except Exception as exc:
            return {"ok": False, "error": f"cannot reach {url}: {type(exc).__name__}"}

    def _results_list(self, query, **_):
        patterns: List[str] = []
        for spec in registry.REGISTRY.values():
            patterns += list(spec.result_globs)
        extra = [d for d in (query.get("dir") or "").split(os.pathsep) if d]
        for d in extra:
            fsbrowse.resolve_inside(d, self.roots)
        rows = _results.discover(self.repo_root, patterns, extra_dirs=extra)
        return {"results": rows}

    def _results_summary(self, query, **_):
        path = fsbrowse.resolve_inside(query.get("path", ""), self.roots)
        return _results.summarize(path)

    def _results_compare(self, query, **_):
        a = fsbrowse.resolve_inside(query.get("a", ""), self.roots)
        b = fsbrowse.resolve_inside(query.get("b", ""), self.roots)
        return _results.compare(a, b, tolerance=float(query.get("tolerance", 0)))


# ----------------------------------------------------------------------
# socket wrapper
# ----------------------------------------------------------------------

def make_handler(app: HubApp):
    class Handler(BaseHTTPRequestHandler):
        server_version = "MemoriaHub/1"

        def _serve(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(min(length, MAX_BODY + 1)) if length else b""
            resp = app.handle(self.command, self.path, dict(self.headers.items()), body,
                              local=self.connection.getsockname()[0], peer=self.client_address[0])
            self.send_response(resp.status)
            self.send_header("Content-Type", resp.content_type)
            self.send_header("Content-Length", str(len(resp.body)))
            for key, value in (resp.headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(resp.body)

        do_GET = do_POST = do_DELETE = do_HEAD = _serve

        def log_message(self, fmt, *args):  # quiet by default
            if os.environ.get("MEMORIA_HUB_ACCESS_LOG"):
                sys.stderr.write("[hub] " + fmt % args + "\n")

    return Handler


class _IPv6Server(ThreadingHTTPServer):
    address_family = socket.AF_INET6


def serve(app: HubApp, host: str = "127.0.0.1", port: int = 5100) -> ThreadingHTTPServer:
    host = _net.require_safe_bind(host, app.token, f"--token / {TOKEN_VARIABLE}")
    if host and not _net.is_loopback_host(host):
        app.allowed_hosts.add(host)
    server = _IPv6Server if ":" in host else ThreadingHTTPServer
    httpd = server((host, port), make_handler(app))
    httpd.daemon_threads = True
    return httpd


__all__ = ["HubApp", "serve", "Response", "ApiError"]
