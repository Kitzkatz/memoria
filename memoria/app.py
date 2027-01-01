"""
Memoria — FastAPI application.

Routes:
- /memory: Store and retrieve memories
- /chat: Chat with the memory system
- /debug: Debug endpoints
- /maintenance: System maintenance
- /benchmark: Benchmark endpoints
"""

import os
import secrets

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from fastapi.encoders import jsonable_encoder
from pathlib import Path

from routes.memory import router as memory_router
from routes.chat import router as chat_router
from routes.debug import router as debug_router
from routes.maintenance import router as maintenance_router
from routes.benchmark import router as benchmark_router

from core.logger import info, debug
from cache.config import settings
from _version import __version__
from shared import http_guard


# ─────────────────────────────────────────────
# Numpy JSON Encoder Fix
# ─────────────────────────────────────────────

def convert_numpy(obj):
    """Convert numpy types to Python types for JSON serialization."""
    if obj is None:
        return None
    if isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {convert_numpy(k): convert_numpy(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [convert_numpy(v) for v in obj]
    return obj


def jsonable_encoder_numpy(obj, *args, **kwargs):
    """Wrapper for jsonable_encoder that handles numpy types."""
    return jsonable_encoder(convert_numpy(obj), *args, **kwargs)


# Patch FastAPI's jsonable_encoder to handle numpy types
import fastapi.encoders
fastapi.encoders.jsonable_encoder = jsonable_encoder_numpy


# ─────────────────────────────────────────────
# App Setup
# ─────────────────────────────────────────────

app = FastAPI(
    title="Memoria",
    version=__version__,
    description="Local-first, LLM-agnostic memory system with feedback learning",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ─────────────────────────────────────────────
# CORS (optional — enable for web clients)
# ─────────────────────────────────────────────

if getattr(settings, "ENABLE_CORS", False):
    _cors_origins = list(getattr(settings, "CORS_ORIGINS", None) or ["*"])
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        # Browsers reject a wildcard origin combined with credentials.
        allow_credentials="*" not in _cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    info("[App] CORS enabled", category="app")

# Installed after CORS so that it runs first: preflights are checked too.
http_guard.install(app)


# ─────────────────────────────────────────────
# Static Files
# ─────────────────────────────────────────────

STATIC_DIR = Path(__file__).parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
else:
    debug("[App] Static directory not found", category="app")


# ─────────────────────────────────────────────
# Templates
# ─────────────────────────────────────────────

TEMPLATES_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────

def require_api_key(request: Request):
    """
    Optional API-key check. Disabled unless MEMORIA_API_KEY is set, so
    local/default usage is unchanged. Accepts `X-API-Key: <key>` or
    `Authorization: Bearer <key>`.
    """
    expected = os.environ.get("MEMORIA_API_KEY")
    if not expected:
        return

    supplied = request.headers.get("x-api-key")
    if not supplied:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            supplied = auth[7:].strip()

    if not supplied or not secrets.compare_digest(
        supplied.encode("utf-8"), expected.encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


_auth = [Depends(require_api_key)]

app.include_router(memory_router, dependencies=_auth)
app.include_router(chat_router, dependencies=_auth)
app.include_router(debug_router, dependencies=_auth)
app.include_router(maintenance_router, dependencies=_auth)
app.include_router(benchmark_router, dependencies=_auth)


# ─────────────────────────────────────────────
# Root Endpoint
# ─────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def gui(request: Request):
    """Serve the main GUI interface."""
    html_path = Path(__file__).parent / "templates" / "index.html"
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()
        auth_config = (
            "<script>window.MEMORIA_AUTH_REQUIRED = "
            + ("true" if bool(os.environ.get("MEMORIA_API_KEY")) else "false")
            + ";</script>"
        )
        html = html.replace("<!-- MEMORIA_AUTH_CONFIG -->", auth_config)
        return HTMLResponse(html)
    except FileNotFoundError:
        return HTMLResponse(
            f"<html><body><h1>Memoria V{__version__}</h1>"
            "<p>Running. No GUI found. Use /docs for API.</p>"
            f"<p>Version: {__version__}</p></body></html>"
        )


# ─────────────────────────────────────────────
# Health Check
# ─────────────────────────────────────────────

@app.get("/health")
async def health():
    """Simple health check endpoint."""
    return {
        "status": "ok",
        "version": __version__,
        "service": "Memoria"
    }


# ─────────────────────────────────────────────
# Startup
# ─────────────────────────────────────────────

info("========================================", category="app")
info(f"      Memoria V{__version__}", category="app")
info("========================================", category="app")
info(f"   Docs: http://localhost:8000/docs", category="app")
info(f"   GUI:  http://localhost:8000/", category="app")
info("========================================", category="app")
