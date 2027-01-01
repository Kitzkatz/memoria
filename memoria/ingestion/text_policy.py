"""
Truncation and chunking policy.

One place decides what text gets embedded and what text gets served, so
every ingestion path (store, store_many, update sync, rebuilds, ingest
tools) behaves the same way.

Settings (all off by default; defaults reproduce the old behaviour):

    TEXT_TRUNCATION_STAGES  list, any of "pre", "post"; [] = none.
        "pre"   embed a truncated copy; the stored text stays whole.
        "post"  embed the whole text (or its chunks); truncate only what
                is served back to the caller.
        both    embed the pre-truncated text AND serve the post-truncated
                version *of that pre-truncated text*.
    TRUNCATION_UNIT         "words" or "chars"
    PRE_TRUNCATION_MAX      units kept for embedding   ("pre")
    POST_TRUNCATION_MAX     units kept when serving    ("post")
    CHUNKING_ENABLED        split the embedding text into overlapping chunks
    CHUNK_SIZE / CHUNK_OVERLAP / CHUNK_MIN_UNITS / CHUNK_MAX_PER_MEMORY

Chunking is orthogonal to truncation: with no truncation every chunk of
the whole text is embedded; with "pre" the chunks come from the
pre-truncated text.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, List, Optional, Sequence, Tuple

from cache.config import settings

_WORD_RE = re.compile(r"\S+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")

VALID_STAGES = ("pre", "post")


# ----------------------------------------------------------------------
# Settings access
# ----------------------------------------------------------------------

def _get(name: str, default: Any, cfg: Any = None) -> Any:
    return getattr(cfg if cfg is not None else settings, name, default)


def truncation_stages(cfg: Any = None) -> frozenset:
    """Normalised set of enabled truncation stages (subset of pre/post)."""
    raw = _get("TEXT_TRUNCATION_STAGES", [], cfg)

    if isinstance(raw, str):
        raw = [part for part in re.split(r"[,\s+]+", raw) if part]

    stages = set()
    for item in raw or []:
        name = str(item).strip().lower()
        if name in ("both", "pre_post", "pre+post", "prepost"):
            stages.update(VALID_STAGES)
        elif name in VALID_STAGES:
            stages.add(name)

    return frozenset(stages)


def _unit(cfg: Any = None) -> str:
    unit = str(_get("TRUNCATION_UNIT", "words", cfg)).lower()
    return unit if unit in ("words", "chars") else "words"


def _positive_int(name: str, default: int, cfg: Any = None) -> int:
    try:
        value = int(_get(name, default, cfg))
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


# ----------------------------------------------------------------------
# Truncation
# ----------------------------------------------------------------------

def count_units(text: str, unit: str = "words") -> int:
    if not text:
        return 0
    return len(text) if unit == "chars" else len(_WORD_RE.findall(text))


def truncate_text(
    text: str,
    max_units: int,
    unit: str = "words",
    ellipsis: str = "",
) -> Tuple[str, bool]:
    """Truncate to ``max_units``; returns (text, was_truncated).

    Word truncation slices the *original* string at a word boundary, so
    spacing and newlines inside the kept part are preserved.
    """
    if not text or max_units <= 0:
        return text, False

    if unit == "chars":
        if len(text) <= max_units:
            return text, False
        return text[:max_units].rstrip() + ellipsis, True

    count = 0
    end = 0
    for match in _WORD_RE.finditer(text):
        count += 1
        if count > max_units:
            return text[:end].rstrip() + ellipsis, True
        end = match.end()

    return text, False


def pre_truncate(text: str, cfg: Any = None) -> str:
    """Text that gets embedded, after the optional "pre" truncation."""
    if "pre" not in truncation_stages(cfg):
        return text

    truncated, _ = truncate_text(
        text,
        _positive_int("PRE_TRUNCATION_MAX", 256, cfg),
        _unit(cfg),
    )
    return truncated


def served_text(text: str, cfg: Any = None) -> Tuple[str, bool]:
    """Text handed back to callers, plus whether it was shortened.

    Stored text is never modified. "post" shortens what is served; when
    "pre" is also enabled the served text is the post-truncation of the
    pre-truncated text (so it can never be longer than what was embedded).
    """
    stages = truncation_stages(cfg)

    if "post" not in stages:
        return text, False

    base = pre_truncate(text, cfg) if "pre" in stages else text
    shortened = base != text

    out, cut = truncate_text(
        base,
        _positive_int("POST_TRUNCATION_MAX", 400, cfg),
        _unit(cfg),
        ellipsis=str(_get("POST_TRUNCATION_ELLIPSIS", "...", cfg)),
    )

    return out, (shortened or cut)


# ----------------------------------------------------------------------
# Chunking
# ----------------------------------------------------------------------

def _split_units(text: str, size: int, unit: str) -> List[str]:
    """Break one over-long sentence into <= size unit pieces."""
    if unit == "chars":
        return [text[i:i + size] for i in range(0, len(text), size)]

    words = _WORD_RE.findall(text)
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


def chunk_text(
    text: str,
    size: int,
    overlap: int = 0,
    unit: str = "words",
    min_units: int = 0,
    max_chunks: int = 0,
) -> List[str]:
    """Sentence-aware chunking with overlap.

    Sentences are packed greedily up to ``size`` units. A sentence longer
    than ``size`` is hard-split. The next chunk starts ``overlap`` units
    back (rounded to whole sentences/pieces) to keep context across the
    boundary. A tiny trailing chunk (< ``min_units``) is merged into the
    previous one. Short texts come back as a single chunk, unchanged.
    """
    if not text or size <= 0 or count_units(text, unit) <= size:
        return [text]

    overlap = max(0, min(overlap, size - 1))

    pieces: List[str] = []
    for sentence in _SENTENCE_RE.split(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        if count_units(sentence, unit) > size:
            pieces.extend(_split_units(sentence, size, unit))
        else:
            pieces.append(sentence)

    lengths = [count_units(piece, unit) for piece in pieces]
    joiner = " "

    chunks: List[str] = []
    start = 0

    while start < len(pieces):
        end = start
        used = 0

        while end < len(pieces) and (
            used + lengths[end] <= size or end == start
        ):
            used += lengths[end]
            end += 1

        chunks.append(joiner.join(pieces[start:end]))

        if end >= len(pieces):
            break

        # Step back to cover ``overlap`` units, but always make progress.
        back = end
        carried = 0
        while back > start + 1 and carried + lengths[back - 1] <= overlap:
            carried += lengths[back - 1]
            back -= 1

        start = back if back > start else end

    if (
        min_units > 0
        and len(chunks) > 1
        and count_units(chunks[-1], unit) < min_units
    ):
        tail = chunks.pop()
        chunks[-1] = chunks[-1] + joiner + tail

    if max_chunks and len(chunks) > max_chunks:
        chunks = chunks[:max_chunks]

    return chunks


def embedding_inputs(text: str, cfg: Any = None) -> List[str]:
    """The strings to embed for one memory (always at least one).

    With the default settings this is exactly ``[text]``, so callers keep
    their old single-embed behaviour byte for byte.
    """
    base = pre_truncate(text, cfg)

    if not bool(_get("CHUNKING_ENABLED", False, cfg)):
        return [base]

    return chunk_text(
        base,
        _positive_int("CHUNK_SIZE", 200, cfg),
        int(_get("CHUNK_OVERLAP", 40, cfg) or 0),
        _unit(cfg),
        int(_get("CHUNK_MIN_UNITS", 20, cfg) or 0),
        int(_get("CHUNK_MAX_PER_MEMORY", 64, cfg) or 0),
    )


def policy_is_default(cfg: Any = None) -> bool:
    """True when no truncation/chunking is configured."""
    return not truncation_stages(cfg) and not bool(
        _get("CHUNKING_ENABLED", False, cfg)
    )


# ----------------------------------------------------------------------
# Embedding helpers shared by every ingestion path
# ----------------------------------------------------------------------

@dataclass
class EmbeddedMemory:
    """Representative vector plus (when chunked) the per-chunk vectors."""

    vector: List[float]
    chunks: List[List[float]] = field(default_factory=list)

    @property
    def chunked(self) -> bool:
        return len(self.chunks) > 1


def pool_vectors(vectors: Sequence[Sequence[float]]) -> List[float]:
    """Mean of chunk vectors, re-normalised to the chunks' mean length.

    Embedders in Memoria produce unit-ish vectors; keeping the pooled
    vector at the same norm keeps L2 distances to the query comparable.
    """
    count = len(vectors)
    dim = len(vectors[0])
    mean = [0.0] * dim

    for vec in vectors:
        for i, value in enumerate(vec):
            mean[i] += value

    mean = [value / count for value in mean]

    target = sum(
        math.sqrt(sum(v * v for v in vec)) for vec in vectors
    ) / count
    norm = math.sqrt(sum(v * v for v in mean))

    if norm > 0 and target > 0:
        scale = target / norm
        mean = [v * scale for v in mean]

    return mean


def embed_memory(embedder: Any, text: str, cfg: Any = None) -> Optional[EmbeddedMemory]:
    """Embed one memory under the configured policy.

    Default policy -> exactly one ``embedder.embed(text)`` call, the same
    call the code made before this module existed.
    """
    inputs = embedding_inputs(text, cfg)

    if len(inputs) == 1:
        vector = embedder.embed(inputs[0])
        return EmbeddedMemory(vector) if vector else None

    vectors = _embed_batch(embedder, inputs)
    vectors = [v for v in vectors if v]

    if not vectors:
        return None

    return EmbeddedMemory(pool_vectors(vectors), vectors)


def embed_memories(
    embedder: Any,
    texts: Sequence[str],
    cfg: Any = None,
) -> List[Optional[EmbeddedMemory]]:
    """Batch version: one embed_many call for all inputs of all texts."""
    grouped = [embedding_inputs(text, cfg) for text in texts]

    flat = [piece for pieces in grouped for piece in pieces]
    vectors = _embed_batch(embedder, flat)

    results: List[Optional[EmbeddedMemory]] = []
    cursor = 0

    for pieces in grouped:
        part = vectors[cursor:cursor + len(pieces)]
        cursor += len(pieces)

        if len(pieces) == 1:
            results.append(EmbeddedMemory(part[0]) if part and part[0] else None)
            continue

        part = [v for v in part if v]
        results.append(
            EmbeddedMemory(pool_vectors(part), part) if part else None
        )

    return results


def _embed_batch(embedder: Any, texts: Sequence[str]) -> List[Any]:
    if not texts:
        return []

    embed_many = getattr(embedder, "embed_many", None)

    if callable(embed_many):
        return list(embed_many(list(texts)))

    return [embedder.embed(text) for text in texts]


def reembed_rows(
    embedder: Any,
    rows: Iterable[Any],
    cfg: Any = None,
) -> Tuple[List[int], List[List[float]], dict, List[int], List[List[float]]]:
    """Re-embed DB rows under the configured policy.

    Used by the rebuild paths (maintenance route, startup fallback) so they
    produce exactly what the store path would.

    Returns (ids, vectors, chunk_vectors, cache_ids, cache_vectors):
        ids/vectors     one representative vector per memory
        chunk_vectors   {mem_id: [chunk vectors]} for chunked memories
        cache_ids/_vectors  everything the embedding cache should hold
                        (representatives plus composite chunk IDs)
    """
    from retrieval.chunk_ids import chunk_vector_id

    ids: List[int] = []
    vectors: List[List[float]] = []
    chunk_vectors: dict = {}
    cache_ids: List[int] = []
    cache_vectors: List[List[float]] = []

    for row in rows:
        text = row.get("normalized_text") or row.get("text", "")

        if not text:
            continue

        embedded = embed_memory(embedder, text, cfg)

        if embedded is None:
            continue

        mem_id = row["id"]
        ids.append(mem_id)
        vectors.append(embedded.vector)
        cache_ids.append(mem_id)
        cache_vectors.append(embedded.vector)

        if embedded.chunked:
            chunk_vectors[mem_id] = embedded.chunks
            for k, vec in enumerate(embedded.chunks):
                cache_ids.append(chunk_vector_id(mem_id, k))
                cache_vectors.append(vec)

    return ids, vectors, chunk_vectors, cache_ids, cache_vectors
