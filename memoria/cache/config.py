"""
Configuration for the Memoria system.

Configuration precedence:

    Built-in defaults
        ↓
    User TOML configuration
        ↓
    Ordered settings profiles
        ↓
    MEMORY_* environment variables

The user configuration is stored in the platform-appropriate application
configuration directory and is created from the packaged template on first
run.

Environment variables use the existing MEMORY_<SETTING_NAME> convention.
"""

from __future__ import annotations

import json
import os
import shutil
import tomllib
import warnings
from importlib.resources import files
from pathlib import Path
from typing import Any, List, Optional

from platformdirs import user_config_path
from pydantic import BaseModel, Field, field_validator

from config_profiles import load_settings_profiles


APP_NAME = "memoria"
CONFIG_FILENAME = "config.toml"
TEMPLATE_FILENAME = "config_template.toml"


def _user_config_path() -> Path:
    """Return the persistent user configuration file path."""
    return user_config_path(APP_NAME) / CONFIG_FILENAME


def _ensure_user_config() -> Path:
    """
    Ensure a user configuration exists.

    On first run, copy the packaged configuration template into the user's
    configuration directory. Existing user configuration is never overwritten.
    """
    config_path = _user_config_path()

    if config_path.exists():
        return config_path

    config_path.parent.mkdir(parents=True, exist_ok=True)

    template = files("cache").joinpath(TEMPLATE_FILENAME)

    if not template.is_file():
        raise FileNotFoundError(
            f"Packaged configuration template not found: {TEMPLATE_FILENAME}"
        )

    with template.open("rb") as source, config_path.open("wb") as destination:
        shutil.copyfileobj(source, destination)

    return config_path


def _load_user_config() -> dict[str, Any]:
    """Load the persistent user TOML configuration."""
    config_path = _ensure_user_config()

    with config_path.open("rb") as handle:
        try:
            data = tomllib.load(handle)
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"Invalid TOML in {config_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(
            f"Configuration file must contain a TOML table: {config_path}"
        )

    return data


def _environment_overrides() -> dict[str, Any]:
    """
    Read MEMORY_* environment variables.

    Values are converted using the type of the corresponding Settings field.
    JSON is accepted for list values, while comma-separated values are also
    supported for convenience.
    """
    overrides: dict[str, Any] = {}

    for key, value in os.environ.items():
        if not key.startswith("MEMORY_"):
            continue

        setting_name = key[7:]
        field = Settings.model_fields.get(setting_name)

        if field is None:
            continue

        annotation = field.annotation

        try:
            if annotation is bool:
                overrides[setting_name] = value.lower() in (
                    "true",
                    "1",
                    "yes",
                    "on",
                )

            elif annotation is int:
                overrides[setting_name] = int(value)

            elif annotation == Optional[float]:
                # "none"/"off"/"" disable an optional numeric setting.
                if value.strip().lower() in ("", "none", "null", "off", "false", "disabled"):
                    overrides[setting_name] = None
                else:
                    overrides[setting_name] = float(value)

            elif annotation is float:
                overrides[setting_name] = float(value)

            elif annotation == list[str] or annotation == List[str]:
                try:
                    parsed = json.loads(value)

                    if not isinstance(parsed, list):
                        raise ValueError(
                            f"Expected a JSON list for {key}, got {type(parsed).__name__}"
                        )

                    overrides[setting_name] = parsed

                except json.JSONDecodeError:
                    overrides[setting_name] = [
                        item.strip()
                        for item in value.split(",")
                        if item.strip()
                    ]

            else:
                overrides[setting_name] = value

        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid environment value for {key}: {value!r}"
            ) from exc

    return overrides


class Settings(BaseModel):
    """Main configuration class for Memoria."""

    # -------------------------
    # Paths
    # -------------------------

    DB_PATH: str = "memory.db"
    VECTOR_INDEX_PATH: str = "memory.index"
    CACHE_PATH: str = "cache/embedding_cache.pkl"
    DATASET_SHARD_ROOT: str = "dataset_shards"

    # -------------------------
    # Models
    # -------------------------

    EMBEDDING_MODEL: str = "memory/models/all-MiniLM-L6-v2"
    CHAT_TEMPLATE_DIR: str = "memory/chat_templates"
    CHAT_TEMPLATE_FILE: str = "llama3.txt"
    VECTOR_DIM: int = 384
    CHAT_MODEL: str = "mistral"
    # Ask the LLM to add entities, relationships and metadata to every stored memory.
    LLM_ENRICHMENT: bool = False
    LLM_URL: str = "http://localhost:8080"
    LLM_ENDPOINT: str = "/v1/completions"
    LLM_MAX_TOKENS: int = 256
    LLM_TEMPERATURE: float = 0.7
    LLM_TIMEOUT: int = 600
    LLM_STOP_TOKENS: List[str] = Field(
        default_factory=lambda: ["<|eot_id|>"]
    )
    
    BULK_INGEST: bool = False
    # -------------------------
    # Compression
    # -------------------------

    # "none"        — stock SQLite, no compression
    # "sqlite_zstd" — row-level transparent compression via sqlite-zstd.
    #                 Requires DB_ZSTD_LIBRARY. Falls back to "none" with
    #                 a debug log if the library is missing or fails to load.
    DB_COMPRESSION: str = "none"
    DB_ZSTD_LIBRARY: str = ""
    # Load indexes without identity/checksum checks (for indexes built by older versions).
    # Deleting paths (consolidation, cleanup) always verify.
    SKIP_INDEX_INTEGRITY_CHECK: bool = False
    DB_ZSTD_RUN_VACUUM: bool = True

    # -------------------------
    # Embedder backend
    # -------------------------

    # "torch"    — SentenceTransformer default. Highest precision, slowest.
    # "onnx"     — ONNX Runtime CPU. 2-3x faster, minimal quality loss.
    # "onnx_int8"— int8-quantized ONNX. 5-10x faster, small loss.
    #              Requires EMBEDDER_ONNX_PATH pointing at a quantized
    #              export produced by optimum-cli.
    EMBEDDER_BACKEND: str = "torch"
    EMBEDDER_TORCH_THREADS: int = 4
    EMBEDDER_BATCH_SIZE: int = 256
    EMBEDDER_ONNX_THREADS: int = 4
    EMBEDDER_ONNX_INTER_OP_THREADS: int = 1
    EMBEDDER_ONNX_EXECUTION_MODE: str = "sequential"
    EMBEDDER_ONNX_MODEL: str = ""
    EMBEDDER_MAX_SEQ_LENGTH: int = 0
    EMBEDDER_ONNX_PATH: str = ""
    EMBEDDER_QUERY_CACHE_MAX_SIZE: int = 10000
    
    # -------------------------
    # Retrieval
    # -------------------------

    TOP_K: int = 5000
    TOP_N: int = 550
    QUERY_RESULTS_LIMIT: int = 100
    GRAPH_TOP_K: int = 50
    GRAPH_SEARCH_LIMIT: int = 200
    GRAPH_DEPTH: int = 3
    GRAPH_SEARCH_DEPTH: int = 1

    USE_QUERY_EXPANSION: bool = False
    SYNONYM_PATH: str = "retrieval/synonyms.json"

    # -------------------------
    # Indexing
    # -------------------------

    USE_INVERTED_INDEX: bool = True
    USE_PHRASE_SEARCH: bool = True
    USE_BM25: bool = True
    DEFER_BM25_BUILD: bool = False
    DEFER_FTS5_BUILD: bool = False
    USE_FUSION: bool = True
    USE_TEMPORAL_WORKER: bool = False

    FUSION_SEMANTIC_WEIGHT: float = 0.5
    RRF_K: int = 10

    MMR_ENABLED: bool = True
    USE_BLACKBOARD: bool = True
    USE_CASE_FOLDING: bool = True

    # -------------------------
    # Retrieval Workers
    # -------------------------

    WORKERS_TO_USE: List[str] = ["fusion"]

    # Named retrieval profiles from retrieval/profiles/ (see
    # docs/retrieval_extensions.md). Empty = none: the lexical query is
    # untouched. Must be declared here: undeclared keys in config.toml are
    # silently ignored by the settings model.
    CONFIG_PROFILES: List[str] = []
    RETRIEVAL_PROFILES: List[str] = []

    # -------------------------
    # Truncation + Chunking
    #
    # Every default below reproduces the previous behaviour.
    # TEXT_TRUNCATION_STAGES works like WORKERS_TO_USE: list the stages
    # you want. []            = no truncation
    #           ["pre"]       = embed a truncated copy, store/serve whole
    #           ["post"]      = embed whole (or chunked), serve truncated
    #           ["pre","post"] = embed truncated, serve the truncation of
    #                            that truncated text
    # -------------------------

    TEXT_TRUNCATION_STAGES: List[str] = []
    TRUNCATION_UNIT: str = "words"          # "words" | "chars"
    PRE_TRUNCATION_MAX: int = 256
    POST_TRUNCATION_MAX: int = 400
    POST_TRUNCATION_ELLIPSIS: str = "..."

    CHUNKING_ENABLED: bool = False
    CHUNK_SIZE: int = 200
    CHUNK_OVERLAP: int = 40
    CHUNK_MIN_UNITS: int = 20
    CHUNK_MAX_PER_MEMORY: int = 64
    CHUNK_SEARCH_OVERSAMPLE: int = 4

    # -------------------------
    # Hydra early fusion + second pass
    # (used only when "hydra" is listed in WORKERS_TO_USE)
    # -------------------------

    HYDRA_DENSE_WEIGHT: float = 0.5
    HYDRA_SPARSE_WEIGHT: float = 0.5
    HYDRA_GRAPH_WEIGHT: float = 0.25
    # "max" (shipped): dense/sparse are divided by each head's best score; "minmax": every head is min-max scaled over its
    # own candidate list. Measured on synthetic corpora (docs/FUSION.md): max-scaling lets the head with the widest score
    # spread (BM25) decide the ranking regardless of weights; min-max lets the weights balance the heads.
    HYDRA_NORMALIZATION: str = "max"
    HYDRA_DENSE_SCORE: str = "inverse_distance"   # or "cosine" (1 - squared_L2/2, valid for unit-length embeddings)
    HYDRA_SOURCE_LIMIT_FACTOR: int = 2
    HYDRA_SECOND_PASS_ENABLED: bool = True
    HYDRA_DIAGNOSTIC_TOP_N: int = 10

    SECOND_PASS_POOL: int = 50
    SECOND_PASS_ALPHA: float = 0.35
    SECOND_PASS_MIN_KEEP: int = 10
    SECOND_PASS_MIN_COVERAGE: float = 0.0

    # -------------------------
    # FTS5 lexical workers
    # (used only when "fts5_fusion" / "fts5_hydra" is listed in WORKERS_TO_USE)
    # -------------------------

    # Optionally skip query terms present in >= FTS5_PRUNE_DF_RATIO of all
    # documents. Several-fold faster on question-style queries, but it moves the
    # ordering away from the legacy BM25 (which still weights common terms), so
    # it is off by default. A/B it on your benchmark before enabling.
    FTS5_PRUNE_COMMON_TERMS: bool = False
    FTS5_PRUNE_DF_RATIO: float = 0.5

    # -------------------------
    # Dual-pass worker ("dual_pass" in WORKERS_TO_USE)
    # Base fuser first, then an optional second (domain) embedder filters and
    # lightly re-ranks the base pool. Leave SECOND_EMBEDDER_PATH unset (None)
    # and the worker is a transparent pass-through of DUAL_PASS_BASE.
    # -------------------------

    # Second embedder: SentenceTransformer name or local path. None = disabled.
    SECOND_EMBEDDER_PATH: str | None = None
    SECOND_EMBEDDER_DEVICE: str = "cpu"
    SECOND_EMBEDDER_BATCH_SIZE: int = 8
    # Characters kept before tokenization, and an optional token cap
    # (None = the model's own limit). Lower both for speed on a small CPU.
    SECOND_EMBEDDER_MAX_CHARS: int = 2000
    SECOND_EMBEDDER_MAX_SEQ_LENGTH: int | None = None
    # e5 / bge style models want prefixes, e.g. "query: " and "passage: ".
    SECOND_EMBEDDER_QUERY_PREFIX: str = ""
    SECOND_EMBEDDER_DOC_PREFIX: str = ""
    # True if the model returns unit vectors (cosine == dot product).
    SECOND_EMBEDDER_NORMALIZE: bool = True
    # Which memory column to embed: "text" (raw) or "normalized_text".
    SECOND_EMBEDDER_TEXT_FIELD: str = "text"

    # Pass 1: "hydra" | "fusion" | "fts5_hydra" | "fts5_fusion". List only
    # "dual_pass" in WORKERS_TO_USE (not the base) so the base runs once.
    DUAL_PASS_BASE: str = "hydra"
    # Candidates handed to the second pass (and the most it ever embeds).
    DUAL_PASS_POOL: int = 40
    # Rerank weight of the second embedder: 0 = pure filter (base order kept),
    # 1 = second embedder decides the order of the pool.
    DUAL_PASS_ALPHA: float = 0.35
    # Filter: drop candidates whose cosine is below max(MIN_SIM, MIN_REL_SIM x
    # best cosine in the pool). 0 disables each. The base fuser's top
    # PROTECT_TOP hits are never dropped and at least MIN_KEEP survive.
    DUAL_PASS_MIN_SIM: float = 0.0
    DUAL_PASS_MIN_REL_SIM: float = 0.0
    DUAL_PASS_MIN_KEEP: int = 10
    DUAL_PASS_PROTECT_TOP: int = 3
    # Cap on new document embeddings computed per query (cache fills over time).
    DUAL_PASS_MAX_NEW_EMBEDS: int = 64
    # Skip the second pass when the base fuser has a clear winner:
    # (1 - top2/top1) >= value. 0 = always run.
    DUAL_PASS_SKIP_BASE_LEAD: float = 0.0
    # Embed every memory up front when an adapter loads/snapshots a database.
    DUAL_PASS_PRECOMPUTE: bool = False
    DUAL_PASS_QUERY_CACHE_SIZE: int = 256
    FTS5_MAX_QUERY_TERMS: int = 64

    # -------------------------
    # Per-source diagnostics (timings + contributions)
    # -------------------------

    SOURCE_DIAGNOSTICS_ENABLED: bool = True
    SOURCE_DIAGNOSTICS_TOP_K: int = 5

    # Optional ceiling (ms) on how long a query waits for retrieval sources.
    # Sources still running at the ceiling are excluded from that query and
    # reported as pending in the diagnostics.  125 is the long-standing
    # default.  None, 0 or a negative value disables the ceiling (TOML has no
    # null, so use 0 there; the MEMORY_ env var also accepts "none"/"off").
    # Disabling makes results independent of machine speed (useful for
    # benchmarks) but lets a hung worker stall the query.
    QUERY_RETRIEVAL_DEADLINE_MS: Optional[float] = 125

    # When the deadline above is hit, also cancel sources that have not
    # started yet.  Sources already running always finish in the background.
    QUERY_CANCEL_PENDING: bool = False

    # Detect the memory type of a query and route its signals accordingly.
    USE_TYPE_DETECTION: bool = True

    # -------------------------
    # HTTP API
    # -------------------------

    # CORS is off by default.  Credentials are only allowed when CORS_ORIGINS
    # lists explicit origins (a wildcard with credentials is rejected by
    # browsers and unsafe for a local-first memory API).
    ENABLE_CORS: bool = False
    CORS_ORIGINS: List[str] = ["*"]

    # -------------------------
    # Cache integrity
    # -------------------------

    # Pickle caches carry a SHA-256 sidecar that is verified before loading.
    # Caches without a sidecar are adopted on first load unless this is true.
    PICKLE_CHECKSUM_REQUIRED: bool = False

    # -------------------------
    # Temporal worker upgrades (all off by default)
    # -------------------------

    TEMPORAL_CONTENT_BLEND: float = 0.0     # 0 = off, 0..1 weight of KL/Dice
    TEMPORAL_KL_MU: float = 100.0           # Dirichlet smoothing
    TEMPORAL_BURST_ENABLED: bool = False
    TEMPORAL_BURST_LINKAGE: str = "single"  # single | average | complete
    TEMPORAL_BURST_MIN_SIZE: int = 3
    TEMPORAL_BURST_DENSITY_RATIO: float = 2.0
    TEMPORAL_BURST_BOOST: float = 0.15

    # -------------------------
    # Cross-Encoder
    # -------------------------

    USE_CROSS_ENCODER: bool = False
    CROSS_ENCODER_MODEL_PATH: str = "memory/models/cross-encoder"
    CROSS_ENCODER_TOP_K: int = 10

    # -------------------------
    # Routing
    # -------------------------

    USE_ROUTING: bool = True
    ROUTING_MATRIX_OVERRIDE: bool = True


    # -------------------------
    # Ranking
    # -------------------------

    RANKING_ENABLED: bool = True
    RANKING_CANDIDATE_LIMIT: int = 200
    CONTEXT_MAX_MEMORIES: int = 50
    CONTEXT_MIN_SCORE: float = 0.15
    CONTEXT_TOKEN_BUDGET: int = 10000

    # -------------------------
    # Memory
    # -------------------------

    MEMORY_DECAY_DAYS: int = 30
    MEMORY_DECAY_RATE: float = 0.001
    IMPORTANCE_DELTA: float = 0.01

    # -------------------------
    # Sharding
    # -------------------------

    NUM_SHARDS: int = 5
    USE_SHARDING: bool = False
    TOP_K_PER_SHARD: int = 200

    # -------------------------
    # Physical Dataset Sharding
    # -------------------------

    DATASET_SHARDING_ENABLED: bool = False
    # Route dense search to datasets ingested with `memory ingest` (registry in the shard root).
    DATASET_AUTO_ATTACH: bool = True
    DATASET_SHARD_SIZE: int = 500_000
    DATASET_SHARD_MAX_LOADED: int = 2
    # While a shard is being filled its FAISS file is rewritten only when the unsaved vectors reach this many MiB
    # or the already-saved size, whichever is larger (total bytes written <= ~2x the final index). The journal rebuilds
    # anything unsaved after a crash. 0 = rewrite after every batch (the pre-2.0 behaviour; quadratic cost).
    DATASET_SHARD_PERSIST_MIN_MIB: int = 64
    # Free memory the rolling shard merge must find before converting a shard
    # (legacy name of MEMCLAMP_RESERVE_MIB; see the memclamp subsystem).
    DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB: int = 4096
    # Consolidate during every mass ingestion, without --consolidate.
    SHARD_AUTO_CONSOLIDATION: bool = False
    # Allow consolidation the user asks for (shard-consolidate, ingest --consolidate).
    SHARD_MANUAL_CONSOLIDATION: bool = True
    # Remove redundant files (retired journals, stages duplicating a Flat source) automatically.
    # Needs SHARD_DELETION_ENABLED and SHARD_CLEANUP_CONFIRMATION = false. Never removes Flat sources.
    SHARD_AUTO_CLEANUP: bool = False
    # Permit removal of shard data at all. Off keeps everything.
    SHARD_DELETION_ENABLED: bool = False
    # Manual cleanup needs the token from its preview (off: --yes is enough).
    SHARD_CLEANUP_CONFIRMATION: bool = True
    # Working memory a consolidation step may add, in MiB. Re-read at batch boundaries;
    # ``shard-clamp`` sets a per-dataset value that wins over this one.
    SHARD_MEMORY_CLAMP_MIB: int = 4096
    SHARD_MEMORY_CLAMP_MIN_MIB: int = 256
    SHARD_MEMORY_CLAMP_MAX_MIB: int = 0          # 0 = physical memory
    SHARD_MEMORY_HEADROOM_MIB: int = 1024        # always left free for everything else
    SHARD_RUNTIME_CLAMP_ADJUSTMENT: bool = True
    # FAISS threads used while consolidating; 0 keeps the FAISS default.
    SHARD_CONSOLIDATION_THREADS: int = 0
    # Memory-map shard indexes where FAISS supports it.
    SHARD_MMAP: bool = True
    # Vectors used to train the shared consolidation codebook. A smaller corpus is used in full;
    # either way at least 39 x FAISS_NLIST vectors are needed.
    SHARD_CODEBOOK_SAMPLE_SIZE: int = 1_000_000

    # -------------------------
    # Finalizer
    # -------------------------

    FINALIZER_USE_SIGMOID: bool = False
    FINALIZER_SIGMOID_SCALE: float = 0.5

    # -------------------------
    # Embedding Cache
    # -------------------------

    SKIP_EMBEDDING: bool = False
    EMBEDDING_CACHE_MAX_SIZE: int = 100000
    # -------------------------
    # FAISS index type
    # -------------------------
    # "flat"  — IndexIDMap2(IndexFlatL2), exact, ~1536 B/vector at dim=384
    # "ivfpq" — IndexIDMap2(IndexIVFPQ), ~96 B/vector at m=96,nbits=8
    #           requires at least FAISS_NLIST vectors before training
    FAISS_INDEX_TYPE: str = "flat"
    FAISS_NLIST: int = 4096
    FAISS_M: int = 96
    FAISS_NBITS: int = 8
    FAISS_NPROBE: int = 32
    FAISS_TRAIN_SAMPLE_SIZE: int = 200000
    FAISS_SAVE_EVERY: int = 100
    # -------------------------
    # Debug
    # -------------------------

    DEBUG: bool = False
    RANKER_DIAGNOSTICS: bool = False

    # -------------------------
    # Boosting
    # -------------------------

    ENTITY_BOOST: float = 0.50

    # -------------------------
    # Adaptive Weighter
    # -------------------------

    AUTO_STORE_MEMORIES: bool = False
    AUTO_STORE_THRESHOLD: float = 0.7
    AUTO_STORE_MAX_PER_SESSION: int = 10
    AUTO_STORE_TYPES: List[str] = ["general", "chat"]

    USE_ADAPTIVE_WEIGHTS: bool = True
    ADAPTIVE_WEIGHT_STEP: float = 0.02
    ADAPTIVE_WEIGHT_MAX: float = 0.40
    ADAPTIVE_WEIGHT_MIN: float = 0.01

    # -------------------------
    # Ranking Weights
    # -------------------------

    SIGNAL_REGISTRY_PATH: str = "ranking/signal_registry.json"
    ENABLE_SIGNAL_REGISTRY: bool = True

    RANKING_SEMANTIC: float = 0.40
    RANKING_IMPORTANCE: float = 0.01
    RANKING_RECENCY: float = 0.01
    RANKING_TOKEN: float = 0.15
    RANKING_FEEDBACK: float = 0.01
    RANKING_ENTITY: float = 0.01
    RANKING_SUBJECT: float = 0.10
    RANKING_ATTRIBUTE: float = 0.01
    RANKING_TFIDF: float = 0.15
    RANKING_BM25: float = 0.15

    # -------------------------
    # Score Normalizer
    # -------------------------

    SCORE_NORMALIZER_METHOD: str = "zscore"

    # -------------------------
    # Finalizer Weights
    # -------------------------

    FINALIZER_RELEVANCE: float = 1.0
    FINALIZER_IMPORTANCE: float = 0.0
    FINALIZER_RECENCY: float = 0.0
    FINALIZER_DIVERSITY: float = 0.0
    FINALIZER_ATTRIBUTE: float = 0.0
    FINALIZER_BM25: float = 0.0

    # -------------------------
    # Consolidator
    # -------------------------

    CONSOLIDATE_THRESHOLD: float = 0.85
    CONSOLIDATE_BATCH_SIZE: int = 500
    CONSOLIDATE_AUTO: bool = False
    CONSOLIDATE_INTERVAL: int = 3600

    # -------------------------
    # Feedback Loop
    # -------------------------

    FEEDBACK_PERSIST_PATH: str = "feedback_data.json"
    RELEVANCE_PERSIST_PATH: str = "relevance_data.json"
    QUERY_HISTORY_PERSIST_PATH: str = "query_history.json"
    QUERY_HISTORY_MAX: int = 1000

    # -------------------------
    # Memory Pruner
    # -------------------------

    PRUNE_THRESHOLD: float = 0.1
    PRUNE_MAX_AGE_DAYS: int = 365
    PRUNE_BATCH_SIZE: int = 100
    PRUNE_INTERVAL_SECONDS: int = 3600
    PRUNE_AUTO_START: bool = False

    CHAT_TEMPLATE: str = "llama3"

    # -------------------------
    # CLI
    # -------------------------

    CLI_DEFAULT_LIMIT: int = 3
    CLI_OUTPUT_FORMAT: str = "table"
    CLI_SHOW_SCORES: bool = True
    CLI_TABLE_WIDTH: int = 80

    # -------------------------
    # Plugin System
    # -------------------------

    PLUGIN_ENABLED: bool = True
    PLUGIN_DIR: str = "plugins"
    PLUGIN_AUTO_LOAD: bool = True
    PLUGIN_ENABLED_PLUGINS: List[str] = Field(default_factory=list)
    PLUGIN_DISABLED_PLUGINS: List[str] = Field(default_factory=list)

    # -------------------------
    # Memory clamp (memclamp subsystem)
    # -------------------------
    # Keeps long ingestion / consolidation runs from exhausting RAM. The defaults
    # reproduce the original behaviour exactly: heavy steps (rolling shard
    # conversion) wait for the system's MemAvailable to exceed the reserve, and
    # gc + malloc_trim run afterwards.
    # Strategy: "meminfo" (system MemAvailable), "cgroup" (container aware),
    # "rss" (cap on this process, see MEMCLAMP_RSS_CAP_MIB), "none" (off), or
    # "external" (the adapter manages memory itself; memclamp stays inactive).
    # Custom strategies register through memclamp.register_strategy().
    MEMCLAMP_ENABLED: bool = True
    MEMCLAMP_STRATEGY: str = "meminfo"
    # Free memory a heavy step must find. 0 = use DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB.
    MEMCLAMP_RESERVE_MIB: int = 0
    # "raise" stops with a resumable error; "wait" polls until memory frees up.
    MEMCLAMP_ON_LOW: str = "raise"
    MEMCLAMP_WAIT_SECONDS: int = 900
    MEMCLAMP_POLL_SECONDS: int = 5
    MEMCLAMP_TRIM_AFTER_RELEASE: bool = True
    MEMCLAMP_RSS_CAP_MIB: int = 0
    # Optional per-batch gate for ingestion loops (0 = off).
    MEMCLAMP_BATCH_RESERVE_MIB: int = 0
    # "adapter=strategy" entries, e.g. ["myadapter=external"].
    MEMCLAMP_ADAPTER_OVERRIDES: List[str] = Field(default_factory=list)

    # -------------------------
    # Pure FTS5 worker ("fts5_sparse" in WORKERS_TO_USE)
    # SQLite FTS5 only: no dense vectors, no graph, no fusion.
    # -------------------------

    # "or" (any term), "and" (all terms), "and_fallback" (all terms first,
    # topped up with any-term matches when fewer than the limit match).
    FTSW_QUERY_MODE: str = "or"
    # Candidates returned per query; 0 = TOP_K.
    FTSW_LIMIT: int = 0
    # Query terms used; 0 = FTS5_MAX_QUERY_TERMS.
    FTSW_MAX_TERMS: int = 0

    # -------------------------
    # Distributed workflow (distributed subsystem)
    # Spreads embedding across several computers. Off by default.
    # -------------------------

    DIST_ENABLED: bool = False
    # Worker side: URL of the coordinator, e.g. "http://10.0.0.5:5200".
    DIST_COORDINATOR_URL: str = ""
    DIST_BIND_HOST: str = "127.0.0.1"
    DIST_BIND_PORT: int = 5200
    # Shared secret; required whenever DIST_BIND_HOST is not loopback.
    DIST_TOKEN: str = ""
    DIST_CHUNK_SIZE: int = 128
    DIST_LEASE_SECONDS: int = 120
    DIST_MAX_ATTEMPTS: int = 3
    # Embed locally when no worker takes a chunk in time (never stalls).
    DIST_FALLBACK_LOCAL: bool = True
    # Wait for this many workers before the first batch (0 = do not wait).
    DIST_MIN_WORKERS: int = 0

    # -------------------------
    # Performance accounting (perf subsystem: FLOPs / GOPS)
    # -------------------------

    PERF_ENABLED: bool = True
    # Hardware peak for utilisation %; 0 = unknown.
    PERF_PEAK_GFLOPS: float = 0.0
    PERF_PEAK_GOPS: float = 0.0
    # Path to the model's config.json; "" = look inside EMBEDDER_ONNX_PATH / EMBEDDING_MODEL.
    PERF_MODEL_CONFIG: str = ""
    # Wordpiece tokens per whitespace word when no tokenizer is available.
    PERF_TOKENS_PER_WORD: float = 1.3
    # Sequence cap used for the estimate; 0 = EMBEDDER_MAX_SEQ_LENGTH, else 256.
    PERF_MAX_SEQ_LENGTH: int = 0

    # -------------------------
    # Validation
    # -------------------------

    @field_validator(
        "RANKING_SEMANTIC",
        "RANKING_IMPORTANCE",
        "RANKING_RECENCY",
        "RANKING_TOKEN",
        "RANKING_FEEDBACK",
        "RANKING_ENTITY",
        "RANKING_SUBJECT",
        "RANKING_ATTRIBUTE",
        "RANKING_TFIDF",
        "RANKING_BM25",
    )
    @classmethod
    def validate_positive_weights(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"Weight must be >= 0, got {v}")
        return v

    def validate_ranking_weights(self) -> bool:
        weights = [
            self.RANKING_SEMANTIC,
            self.RANKING_IMPORTANCE,
            self.RANKING_RECENCY,
            self.RANKING_TOKEN,
            self.RANKING_FEEDBACK,
            self.RANKING_ENTITY,
            self.RANKING_SUBJECT,
            self.RANKING_ATTRIBUTE,
            self.RANKING_TFIDF,
            self.RANKING_BM25,
        ]

        total = sum(weights)

        if not 0.99 <= total <= 1.01:
            raise ValueError(
                f"Ranking weights sum to {total}, expected ~1.0"
            )

        return True

    def model_post_init(self, __context):
        self.validate_ranking_weights()


def _build_settings() -> Settings:
    """
    Build settings using the complete precedence chain:

        defaults < user TOML < ordered settings profiles < MEMORY_* environment
    """
    config = _load_user_config()
    environment = _environment_overrides()

    # Compatibility aliases for keys retired from the active Settings model.
    legacy_aliases = {
        "RETRIEVAL_DEADLINE": (
            "QUERY_RETRIEVAL_DEADLINE_MS",
            lambda value: float(value) * 1000.0,
        ),
    }
    for legacy_name, (current_name, convert) in legacy_aliases.items():
        if legacy_name not in config:
            continue
        if current_name not in config and current_name not in environment:
            try:
                config[current_name] = convert(config[legacy_name])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid legacy setting {legacy_name}: {config[legacy_name]!r}"
                ) from exc
            warnings.warn(
                f"{legacy_name} is deprecated; use {current_name} instead.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            warnings.warn(
                f"{legacy_name} is ignored because {current_name} is set; "
                f"remove the legacy key.",
                RuntimeWarning,
                stacklevel=2,
            )

    retired_unsupported = {
        "CLI_HISTORY_FILE": "the CLI is non-interactive; query history uses QUERY_HISTORY_PERSIST_PATH",
        "DB_ZSTD_DICTIONARY": "the current sqlite-zstd integration does not support custom dictionaries",
        "DB_ZSTD_TRAIN_ROWS": "the current sqlite-zstd integration does not expose dictionary training rows",
        "MIN_RETRIEVAL_SOURCES": "V4 currently waits for all submitted retrieval sources",
        "RETRIEVAL_MIN_CANDIDATES": "the V4 candidate cap is controlled by RANKING_CANDIDATE_LIMIT",
        "ROUTING_FALLBACK_ENABLED": "fallback pools are not executed by the current V4 query path",
        "FEEDBACK_WEIGHT": "the current feedback signal weight is RANKING_FEEDBACK; the old value is not directly equivalent",
    }
    for name, reason in retired_unsupported.items():
        if name in config:
            warnings.warn(
                f"{name} in {_user_config_path()} is no longer an active setting: {reason}.",
                RuntimeWarning,
                stacklevel=2,
            )

    known_keys = set(Settings.model_fields) | set(legacy_aliases) | set(retired_unsupported)
    for name, value in config.items():
        if name not in known_keys and not isinstance(value, dict):
            warnings.warn(
                f"Unknown setting {name!r} in {_user_config_path()} is ignored (typo?).",
                RuntimeWarning,
                stacklevel=2,
            )

    values = {}

    for name in Settings.model_fields:
        if name in config:
            values[name] = config[name]

    selected_profiles = environment.get(
        "CONFIG_PROFILES", values.get("CONFIG_PROFILES", [])
    )
    values.update(
        load_settings_profiles(
            selected_profiles,
            allowed_settings=set(Settings.model_fields),
        )
    )
    values.update(environment)

    return Settings(**values)


# -------------------------
# Settings Instance
# -------------------------

def _resolve_packaged_paths(settings: Settings) -> Settings:
    """Resolve bundled relative assets when the caller's CWD is elsewhere."""
    package_root = Path(__file__).resolve().parents[1]
    for field_name in ("EMBEDDING_MODEL", "CHAT_TEMPLATE_DIR"):
        configured = getattr(settings, field_name, None)
        if not configured:
            continue
        candidate = Path(str(configured)).expanduser()
        if candidate.is_absolute() or candidate.exists():
            continue
        packaged = package_root / candidate
        if not packaged.exists() and field_name == "CHAT_TEMPLATE_DIR":
            packaged = package_root / "memory" / candidate
        if packaged.exists():
            setattr(settings, field_name, str(packaged))
    return settings


settings = _resolve_packaged_paths(_build_settings())


# -------------------------
# Safety Guard
# -------------------------

class Safety:
    @staticmethod
    def assert_test_mode():
        if os.getenv("ENV") != "test":
            raise RuntimeError(
                "[SAFETY] Refusing destructive operation outside test mode. "
                "Set ENV=test to override."
            )

    @staticmethod
    def assert_not_production():
        if os.getenv("ENV") == "production":
            raise RuntimeError(
                "[SAFETY] Refusing destructive operation in production mode."
            )

    @staticmethod
    def is_test_mode() -> bool:
        return os.getenv("ENV") == "test"

    @staticmethod
    def is_production() -> bool:
        return os.getenv("ENV") == "production"
