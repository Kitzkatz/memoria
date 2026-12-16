"""
Contract tests: every public method a test fake defines must exist on the
real class, so fakes cannot hide calls to methods that do not exist
(this is how VectorStore.add() went unnoticed).
"""

import inspect

import pytest


def public_methods(cls):
    return {
        name for name, member in inspect.getmembers(cls)
        if not name.startswith("_") and callable(member)
    }


def require_subset(fake, real):
    extra = public_methods(fake) - public_methods(real)
    if extra:
        raise RuntimeError(
            f"{fake.__name__} defines methods missing on {real.__name__}: {sorted(extra)}"
        )


def test_api_fakes_match_real_classes():
    pytest.importorskip("faiss")

    from retrieval.vector_store import VectorStore
    from cache.embedding_cache import EmbeddingCache
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "_contract_test_api", Path(__file__).with_name("test_api.py")
    )
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)

    require_subset(api.FakeVectorStore, VectorStore)
    require_subset(api.FakeCache, EmbeddingCache)
