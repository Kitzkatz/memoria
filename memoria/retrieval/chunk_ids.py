"""
Composite vector IDs for chunked memories.

A memory keeps ONE representative vector under its plain integer ID (so
fetch(), the embedding cache, MMR and every other single-vector consumer
keep working). When a memory is split into several chunks, each chunk
vector is stored under

    chunk_vector_id(mem_id, k) = (k + 1) * CHUNK_ID_STRIDE + mem_id

Search decodes chunk IDs back to the parent memory and keeps the best
distance per memory (max-sim over chunks).
"""

CHUNK_ID_STRIDE = 1 << 32


def chunk_vector_id(mem_id: int, chunk_index: int) -> int:
    return (int(chunk_index) + 1) * CHUNK_ID_STRIDE + int(mem_id)


def parent_memory_id(vector_id: int) -> int:
    return int(vector_id) % CHUNK_ID_STRIDE


def is_chunk_id(vector_id: int) -> bool:
    return int(vector_id) >= CHUNK_ID_STRIDE
