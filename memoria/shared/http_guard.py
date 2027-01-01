"""Access control for the HTTP API, the GUI and the MCP HTTP transports.

One ASGI middleware in front of every route (including ones added later), so the rules do not depend on
how the server was started. In order:

1. ``Host`` must be a loopback name, the address the connection arrived on, or a name in
   ``MEMORIA_ALLOWED_HOSTS``. This stops DNS rebinding.
2. ``Origin``, when sent, must be exactly the server's own origin (or one listed in ``CORS_ORIGINS`` while
   ``ENABLE_CORS`` is on; ``"*"`` never counts). Command line and library clients send none.
3. A request that reaches the server from, or for, another computer needs ``MEMORIA_API_KEY`` (at least 16
   characters). Only the static GUI page is public, so a browser can load it and ask for the key.
   On loopback the key is enforced on the same endpoints whenever it is set.
4. A body must be declared ``application/json`` and hold a JSON object or list.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from urllib.parse import quote

from fastapi.responses import JSONResponse

from cache.config import settings
from shared import net_security as net

KEY_VARIABLE = "MEMORIA_API_KEY"
_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
_PAGE_PATHS = {"/", "/favicon.ico"}                               # the GUI shell; holds no data
_LOCAL_PUBLIC = _PAGE_PATHS | {"/health", "/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"}
_FORWARDED = ("forwarded", "x-forwarded-for", "x-forwarded-host", "x-real-ip")


def _cors_origins() -> list:
    if not getattr(settings, "ENABLE_CORS", False):
        return []
    return [o for o in (getattr(settings, "CORS_ORIGINS", None) or []) if o != "*"]


def _supplied_key(headers: dict) -> str:
    supplied = headers.get("x-api-key", "")
    if not supplied:
        auth = headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            supplied = auth[7:].strip()
    return supplied


def evaluate(scope: dict) -> tuple | None:
    """``(status, reason)`` if the request described by an ASGI scope must be refused."""
    headers: dict = {}
    for raw_name, raw_value in scope.get("headers", []):
        name = raw_name.decode("latin-1").lower()
        if name in headers and name in ("host", "origin"):
            return 400, "Duplicate Host or Origin header."
        headers[name] = raw_value.decode("latin-1")

    method = scope.get("method", "GET").upper()
    path = scope.get("path", "")
    server = (scope.get("server") or (None, None))[0]
    client = (scope.get("client") or (None, None))[0]

    host = headers.get("host", "")
    name = net.host_name(host)
    arrived_at = net.normalize_host(str(server)) if server else ""
    if not name or not (name in net.LOOPBACK_NAMES or name == arrived_at or name in net.listed_hosts()):
        return 403, "Host not allowed. Add the name clients use to MEMORIA_ALLOWED_HOSTS."

    origin = headers.get("origin")
    cors = _cors_origins()
    if origin is not None:
        scheme = {"ws": "http", "wss": "https"}.get(scope.get("scheme", "http"), scope.get("scheme", "http"))
        if origin not in cors and not net.same_origin(origin, scheme, host):
            return 403, "Cross-origin request refused."

    remote = (
        net.address_is_remote(server)
        or net.address_is_remote(client)
        or any(h in headers for h in _FORWARDED)                   # a proxy is relaying someone else
        or (name != arrived_at and not net.is_loopback_host(name))  # reached under a public/LAN name
    )
    preflight = method == "OPTIONS" and origin in cors and "access-control-request-method" in headers
    public_paths = _PAGE_PATHS if remote else _LOCAL_PUBLIC
    public = preflight or (method in ("GET", "HEAD") and (path in public_paths or path.startswith("/static/")))

    key = os.environ.get(KEY_VARIABLE, "")
    if remote and not net.token_is_strong(key):
        return 403, (f"Remote access is disabled: set {KEY_VARIABLE} to a secret of at least "
                     f"{net.MIN_REMOTE_TOKEN} characters.")
    if key and not public and not net.token_matches(_supplied_key(headers), key):
        return 401, "Invalid or missing API key"
    return None


class Guard:
    """Pure ASGI middleware applying :func:`evaluate` and the JSON body rule."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        refusal = evaluate(scope)
        if scope["type"] == "websocket":
            if refusal:
                return await send({"type": "websocket.close", "code": 1008})
            return await self.app(scope, receive, send)
        if refusal:
            return await JSONResponse({"detail": refusal[1]}, status_code=refusal[0])(scope, receive, send)
        if scope["method"].upper() in ("GET", "HEAD", "OPTIONS"):
            return await self.app(scope, receive, send)

        chunks = []
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunks.append(message.get("body", b""))
            if not message.get("more_body"):
                break
        body = b"".join(chunks)

        content_type = next((v.decode("latin-1") for k, v in scope["headers"] if k.lower() == b"content-type"), "")
        media = content_type.split(";", 1)[0].strip().lower()
        is_json = media == "application/json" or (media.startswith("application/") and media.endswith("+json"))
        unsupported = JSONResponse({"detail": "Content-Type must be application/json."}, status_code=415)
        if media and not is_json:
            return await unsupported(scope, receive, send)
        if body:
            try:
                if not isinstance(json.loads(body), (dict, list)):
                    raise ValueError
            except (ValueError, RecursionError):
                return await JSONResponse({"detail": "Request body is not a valid JSON object."},
                                          status_code=400)(scope, receive, send)
            if not media:                                     # never guess the type of an undeclared body
                return await unsupported(scope, receive, send)

        replayed = False

        async def replay():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        return await self.app(scope, replay, send)


def requested_bind(argv, environ) -> str | None:
    """The host asked of ``uvicorn``/``gunicorn`` when a server is started with their own command line."""
    if not argv:
        return None
    program = Path(argv[0])
    runner = next((n for n in ("uvicorn", "gunicorn") if n in (program.stem, program.parent.name)), None)
    if runner is None:
        return None
    host = environ.get("UVICORN_HOST") if runner == "uvicorn" else None
    flags = ("--host",) if runner == "uvicorn" else ("-b", "--bind")
    for i, arg in enumerate(argv[1:], 1):
        flag, eq, value = arg.partition("=")
        if flag not in flags:
            continue
        value = value if eq else (argv[i + 1] if i + 1 < len(argv) else "")
        if runner == "gunicorn":
            if value.startswith(("unix:", "fd:")):
                continue
            value = value.rsplit(":", 1)[0] if value.count(":") == 1 or value.startswith("[") else value
        host = value
    return host


class _RedactKey(logging.Filter):
    """A client that wrongly puts the key in a URL is refused, but must not get it written to the access log."""

    def filter(self, record):
        key = os.environ.get(KEY_VARIABLE, "")
        if key and isinstance(record.args, tuple):
            record.args = tuple(
                a.replace(key, "***").replace(quote(key, safe=""), "***") if isinstance(a, str) else a
                for a in record.args)
        return True


_redactor = _RedactKey()


def install(app) -> None:
    """Put the guard in front of ``app``. Call after other middleware so that it runs first."""
    host = requested_bind(sys.argv, os.environ)
    if host is not None:
        net.require_safe_bind(host, os.environ.get(KEY_VARIABLE), KEY_VARIABLE)
    logging.getLogger("uvicorn.access").addFilter(_redactor)
    app.add_middleware(Guard)
