"""Context-local per-query profile overrides (safe across concurrent queries)."""

from contextvars import ContextVar, Token
from typing import Any

_ACTIVE_QUERY_PROFILE: ContextVar[dict[str, Any] | None] = ContextVar(
    "memoria_active_query_profile", default=None
)


def set_active_query_profile(profile: dict[str, Any] | None) -> Token:
    return _ACTIVE_QUERY_PROFILE.set(profile)


def reset_active_query_profile(token: Token) -> None:
    _ACTIVE_QUERY_PROFILE.reset(token)


def get_active_query_profile() -> dict[str, Any] | None:
    return _ACTIVE_QUERY_PROFILE.get()
