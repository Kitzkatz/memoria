"""Bulk-ingestion profile: bounded-memory IVF-PQ index, dataset sharding, bulk SQLite loading.

Selected automatically for large ``massingest --source`` inputs (see
``massingest/profiles.py``); select it explicitly with
``--config-profile bulk_ingest`` or ``MEMORY_CONFIG_PROFILES=bulk_ingest``.

It deliberately contains no machine-specific paths and requires no external
assets, so it is safe on any host.  Layer ``onnx_embedder`` (quantized ONNX
embedding) and ``sqlite_zstd`` (database compression) on top when you have
their prerequisites.

Measured on an Intel i7-4770 with ``all-MiniLM-L6-v2``: sharding keeps FAISS
memory bounded because only ``DATASET_SHARD_MAX_LOADED`` shards of
``DATASET_SHARD_SIZE`` vectors are resident at once.  The in-memory BM25 index
is disabled: for large corpora use FTS5 for lexical retrieval instead.
"""

PROFILE = {
    "name": "bulk_ingest",
    "description": "Large-collection ingestion: IVF-PQ index, rolling dataset shards, bulk SQLite loading, FTS5 instead of in-memory BM25.",
    "settings": {
        "BULK_INGEST": True,
        "USE_BM25": False,
        "FAISS_INDEX_TYPE": "ivfpq",
        "FAISS_NLIST": 1024,
        "FAISS_NPROBE": 64,
        "DATASET_SHARDING_ENABLED": True,
        "DATASET_SHARD_SIZE": 500_000,
        "DATASET_SHARD_MAX_LOADED": 4,
    },
}
