"""Small contracts for interchangeable lexical retrieval backends.

Index construction and query execution are intentionally separate protocols:
an ingestion pattern can feed any artifact builder, while retrieval consumes a
query backend without depending on how its artifacts were produced.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Protocol, Sequence


class LexicalQueryBackend(Protocol):
    def search(
        self,
        tokens: Sequence[str],
        limit: int,
        weighted_phrases: Iterable[Mapping[str, Any]] | None = None,
    ) -> tuple[list[tuple[int, float]], dict[str, Any]]:
        """Return ranked (document_id, score) pairs and query diagnostics."""
        ...


class LexicalArtifactBuilder(Protocol):
    @classmethod
    def build(
        cls,
        rows: Iterable[Mapping[str, Any]],
        directory: str,
        **options: Any,
    ) -> LexicalQueryBackend:
        """Build and publish a backend-specific artifact from tokenized rows."""
        ...
