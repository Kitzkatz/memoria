#!/usr/bin/env python3
"""
Memoria — Main Entry Point

Usage:
    python main.py
    python main.py --host 0.0.0.0 --port 8000
"""

import argparse
import os
from core.logger import debug, info
import uvicorn
from app import app
from _version import __version__
from shared.net_security import require_safe_bind


def main():
    parser = argparse.ArgumentParser(description="Memoria Server")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host to bind (default: loopback). Other addresses require MEMORIA_API_KEY")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload (development)")
    args = parser.parse_args()

    args.host = require_safe_bind(args.host, os.environ.get("MEMORIA_API_KEY"), "MEMORIA_API_KEY")

    info("========================================")
    info(f"      🧠 Memoria V{__version__}")
    info("========================================")
    info(f"   Host: {args.host}")
    info(f"   Port: {args.port}")
    info(f"   Docs: http://localhost:{args.port}/docs")
    info("   LLM:  llama.cpp (external)")
    info("========================================")

    uvicorn.run(
        "app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info"
    )


if __name__ == "__main__":
    main()
