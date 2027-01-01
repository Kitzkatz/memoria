"""Shared helpers for the newer test modules (no pytest fixtures needed)."""

import contextlib

from cache.config import settings


def require(condition, message="assertion failed"):
    if not condition:
        raise AssertionError(message)


@contextlib.contextmanager
def override(**values):
    """Temporarily set settings attributes; always restores them."""
    missing = object()
    previous = {k: getattr(settings, k, missing) for k in values}

    for key, value in values.items():
        setattr(settings, key, value)

    try:
        yield
    finally:
        for key, value in previous.items():
            if value is missing:
                try:
                    delattr(settings, key)
                except AttributeError:
                    pass
            else:
                setattr(settings, key, value)
