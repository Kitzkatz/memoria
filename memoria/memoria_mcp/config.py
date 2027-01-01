"""Limits for the MCP server, overridable with environment variables (never silently: bad values are reported)."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass


def _int_env(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        print(f"[memoria-mcp] ignoring {name}={raw!r}: not an integer (using {default})", file=sys.stderr)
        return default
    if not minimum <= value <= maximum:
        clamped = min(maximum, max(minimum, value))
        print(f"[memoria-mcp] {name}={value} is outside {minimum}..{maximum}; using {clamped}", file=sys.stderr)
        return clamped
    return value


@dataclass(frozen=True)
class Limits:
    max_text_chars: int = 20_000          # one memory's text
    max_batch: int = 100                  # memory_store_many items
    max_metadata_bytes: int = 8_192       # serialized metadata
    max_response_chars: int = 24_000      # total text a single search/recent/fetch_many response may carry
    default_search_limit: int = 8
    max_search_limit: int = 50
    max_fetch_many: int = 50

    @classmethod
    def from_env(cls) -> "Limits":
        return cls(
            max_text_chars=_int_env("MEMORIA_MCP_MAX_TEXT_CHARS", cls.max_text_chars, 100, 1_000_000),
            max_batch=_int_env("MEMORIA_MCP_MAX_BATCH", cls.max_batch, 1, 5_000),
            max_metadata_bytes=_int_env("MEMORIA_MCP_MAX_METADATA_BYTES", cls.max_metadata_bytes, 64, 1_000_000),
            max_response_chars=_int_env("MEMORIA_MCP_MAX_RESPONSE_CHARS", cls.max_response_chars, 1_000, 1_000_000),
            default_search_limit=_int_env("MEMORIA_MCP_DEFAULT_SEARCH_LIMIT", cls.default_search_limit, 1, 50),
            max_search_limit=_int_env("MEMORIA_MCP_MAX_SEARCH_LIMIT", cls.max_search_limit, 1, 200),
            max_fetch_many=_int_env("MEMORIA_MCP_MAX_FETCH_MANY", cls.max_fetch_many, 1, 500),
        )

    def as_dict(self) -> dict:
        return dict(self.__dict__)
