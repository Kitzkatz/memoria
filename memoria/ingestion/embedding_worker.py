
from collections import OrderedDict
import os
from pathlib import Path

import numpy as np

from cache.config import settings
from core.logger import debug


def _read_int_setting(
    env_names: tuple,
    setting_names: tuple,
    default: int,
    minimum: int = 1,
) -> int:
    """Read an integer with environment variables taking precedence."""
    for name in env_names:
        value = os.environ.get(name)
        if value is not None:
            try:
                return max(minimum, int(value))
            except (TypeError, ValueError):
                debug(
                    f"[Embedder] Invalid integer environment setting "
                    f"{name}={value!r}; continuing to fallback"
                )

    for name in setting_names:
        value = getattr(settings, name, None)
        if value is not None:
            try:
                return max(minimum, int(value))
            except (TypeError, ValueError):
                debug(
                    f"[Embedder] Invalid setting {name}={value!r}; "
                    "continuing to fallback"
                )

    return max(minimum, int(default))


def _configured_torch_threads() -> int:
    """
    Resolve Torch thread count.

    OMP_NUM_THREADS takes precedence. ONNX thread settings are deliberately
    not used to configure ONNX Runtime sessions.
    """
    return _read_int_setting(
        env_names=(
            "OMP_NUM_THREADS",
            "MEMORY_EMBEDDER_TORCH_THREADS",
            "EMBEDDER_TORCH_THREADS",
        ),
        setting_names=(
            "EMBEDDER_TORCH_THREADS",
            "EMBEDDER_ONNX_THREADS",  # Legacy fallback.
        ),
        default=4,
    )


def _configured_onnx_threads() -> int:
    """Resolve the actual ONNX Runtime intra-op thread count."""
    return _read_int_setting(
        env_names=(
            "MEMORY_EMBEDDER_ONNX_THREADS",
            "EMBEDDER_ONNX_THREADS",
        ),
        setting_names=(
            "EMBEDDER_ONNX_THREADS",
        ),
        default=1,
        minimum=0,
    )


def _configured_onnx_inter_op_threads() -> int:
    """Resolve the actual ONNX Runtime inter-op thread count."""
    return _read_int_setting(
        env_names=(
            "MEMORY_EMBEDDER_ONNX_INTER_OP_THREADS",
            "EMBEDDER_ONNX_INTER_OP_THREADS",
        ),
        setting_names=(
            "EMBEDDER_ONNX_INTER_OP_THREADS",
        ),
        default=1,
        minimum=0,
    )


def _configured_onnx_execution_mode(ort):
    """
    Resolve ONNX Runtime graph execution mode.

    Supported values:
        sequential
        parallel
    """
    value = os.environ.get(
        "MEMORY_EMBEDDER_ONNX_EXECUTION_MODE",
        os.environ.get("EMBEDDER_ONNX_EXECUTION_MODE"),
    )

    if value is None:
        value = getattr(
            settings,
            "EMBEDDER_ONNX_EXECUTION_MODE",
            "sequential",
        )

    value = str(value).strip().lower()

    modes = {
        "sequential": ort.ExecutionMode.ORT_SEQUENTIAL,
        "parallel": ort.ExecutionMode.ORT_PARALLEL,
    }

    if value not in modes:
        raise ValueError(
            "Invalid ONNX execution mode "
            f"{value!r}. Expected 'sequential' or 'parallel'."
        )

    return value, modes[value]


def _create_onnx_session_options(ort):
    """
    Construct explicit ONNX Runtime session options.

    These options are passed through SentenceTransformers and Optimum
    into ORTModelForFeatureExtraction.from_pretrained().
    """
    intra_threads = _configured_onnx_threads()
    inter_threads = _configured_onnx_inter_op_threads()

    execution_mode_name, execution_mode = (
        _configured_onnx_execution_mode(ort)
    )

    options = ort.SessionOptions()

    options.intra_op_num_threads = intra_threads
    options.inter_op_num_threads = inter_threads
    options.execution_mode = execution_mode

    # Preserve ONNX Runtime's normal optimization behavior.
    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    debug(
        "[Embedder] ONNX SessionOptions: "
        f"intra_op={intra_threads}, "
        f"inter_op={inter_threads}, "
        f"execution_mode={execution_mode_name}, "
        "graph_optimization=ORT_ENABLE_ALL"
    )

    return options


def _require_local_model(model_name: str) -> None:
    """Explain a missing model folder instead of passing a path to the model hub as if it were a repo id.

    Memoria ships no weights. Names such as ``org/model`` are left to Sentence Transformers.
    """
    name = str(model_name)
    looks_local = Path(name).expanduser().is_absolute() or name.startswith(("memory/models/", "./", "../", "~"))
    if looks_local and not Path(name).expanduser().is_dir():
        raise FileNotFoundError(
            f"Embedding model folder not found: {name}. Memoria does not ship model weights. "
            "Download the model once (docs/INSTALLATION.md, 'Embedding model') and point EMBEDDING_MODEL at the folder."
        )


def _create_torch_model(model_name: str):
    """Build a SentenceTransformer on the torch backend."""
    import torch

    n_threads = _configured_torch_threads()

    try:
        torch.set_num_threads(n_threads)
        torch.set_num_interop_threads(1)
        debug(f"[Embedder] torch threads={n_threads}")
    except RuntimeError:
        pass

    _require_local_model(model_name)
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def _resolve_onnx_load_path(onnx_path: str, model_file: str = ""):
    """
    Resolve an ONNX path into (model_dir, candidate_file_names).

    If model_file is supplied, only that model is considered.
    Otherwise, the legacy automatic candidate order is retained.
    """
    p = Path(onnx_path)
    model_file = str(model_file or "").strip()

    if p.is_dir():
        if not (p / "config.json").exists():
            debug(f"[Embedder] ONNX dir {p} has no config.json")
            return None, None

        onnx_subdir = p / "onnx"

        if model_file:
            requested = Path(model_file)

            if requested.is_absolute():
                raise ValueError(
                    "EMBEDDER_ONNX_MODEL must be relative to the model "
                    "directory, for example 'model_int8.onnx' or "
                    "'onnx/model_int8.onnx'."
                )

            candidates = [str(requested)]

            if len(requested.parts) == 1:
                candidates.insert(0, str(Path("onnx") / requested))

            for candidate in candidates:
                if (p / candidate).is_file():
                    debug(
                        f"[Embedder] Explicit ONNX model selected: "
                        f"{p / candidate}"
                    )
                    return str(p), [candidate]

            raise FileNotFoundError(
                f"Explicit ONNX model '{model_file}' was not found "
                f"inside {p}. Checked: "
                + ", ".join(str(p / candidate) for candidate in candidates)
            )

        candidates = []

        if onnx_subdir.is_dir():
            for name in (
                "model_quantized.onnx",
                "model_int8.onnx",
                "model.onnx",
            ):
                if (onnx_subdir / name).is_file():
                    candidates.append(f"onnx/{name}")

        return str(p), candidates

    if p.is_file() and p.suffix.lower() == ".onnx":
        if model_file and Path(model_file).name != p.name:
            raise ValueError(
                f"EMBEDDER_ONNX_PATH points directly to '{p.name}', "
                f"but EMBEDDER_ONNX_MODEL requests '{model_file}'. "
                "Use a model directory when selecting by filename."
            )

        for candidate_dir in (
            p.parent,
            p.parent.parent,
            p.parent.parent.parent,
        ):
            if (candidate_dir / "config.json").exists():
                if p.parent.name == "onnx":
                    return str(candidate_dir), [f"onnx/{p.name}", p.name]

                return str(candidate_dir), [p.name]

        debug(
            f"[Embedder] ONNX file {p} found but no config.json in "
            f"{p.parent}, {p.parent.parent}, or {p.parent.parent.parent}. "
            "The full model directory is required."
        )
        return None, None

    debug(
        f"[Embedder] ONNX path {onnx_path} is neither a file nor a directory"
    )
    return None, None


def _create_onnx_model(model_name: str, backend: str):
    """Return a SentenceTransformer on ONNX, or None if automatic loading fails."""
    try:
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
    except ImportError:
        debug(
            f"[Embedder] EMBEDDER_BACKEND={backend} but onnxruntime "
            "is not installed"
        )
        return None

    onnx_path = str(
        getattr(settings, "EMBEDDER_ONNX_PATH", "")
    ).strip()

    if not onnx_path:
        debug(
            f"[Embedder] EMBEDDER_BACKEND={backend} but "
            "EMBEDDER_ONNX_PATH is empty; cannot load ONNX"
        )
        return None

    selected_model = str(
        getattr(settings, "EMBEDDER_ONNX_MODEL", "") or ""
    ).strip()

    model_dir, file_names = _resolve_onnx_load_path(
        onnx_path,
        selected_model,
    )

    if model_dir is None:
        if selected_model:
            raise RuntimeError(
                "An explicit ONNX model was configured, but its model "
                "directory could not be resolved. Refusing automatic "
                "model substitution."
            )

        return None

    if selected_model and not file_names:
        raise RuntimeError(
            f"Explicit ONNX model '{selected_model}' could not be resolved."
        )

    from sentence_transformers import SentenceTransformer

    session_options = _create_onnx_session_options(ort)

    last_error = None

    if selected_model:
        # Explicit selection: never try another model or the default.
        attempts = [(file_names[0], file_names[0])]
    else:
        # Automatic selection: preserve the existing fallback behavior.
        attempts = (
            [(fname, fname) for fname in file_names]
            + [("<default>", None)]
        )

    for label, fname in attempts:
        kwargs = {
            "provider": "CPUExecutionProvider",
            "session_options": session_options,
        }

        if fname is not None:
            kwargs["file_name"] = fname

        try:
            debug(
                f"[Embedder] Attempting ONNX model: "
                f"{label} (directory={model_dir})"
            )

            model = SentenceTransformer(
                model_dir,
                backend="onnx",
                model_kwargs=kwargs,
            )

            debug(
                f"[Embedder] ONNX loaded successfully: "
                f"{label} "
                "(provider=CPUExecutionProvider, "
                f"intra_op={session_options.intra_op_num_threads}, "
                f"inter_op={session_options.inter_op_num_threads})"
            )

            return model

        except Exception as e:
            last_error = e

            debug(
                f"[Embedder] ONNX load failed for {label}: {e}"
            )

    if selected_model:
        raise RuntimeError(
            f"Explicit ONNX model '{selected_model}' failed to load. "
            "No alternate model was attempted."
        ) from last_error

    debug(
        f"[Embedder] All automatic ONNX load attempts failed: {last_error}"
    )

    return None


def _create_model(model_name: str):
    """Return (model, actual_backend)."""
    backend = str(
        getattr(settings, "EMBEDDER_BACKEND", "torch")
    ).lower()

    if backend == "torch":
        return _create_torch_model(model_name), "torch"

    if backend in ("onnx", "onnx_int8"):
        model = _create_onnx_model(model_name, backend)

        if model is not None:
            return model, "onnx"

        debug("[Embedder] ONNX unavailable; falling back to torch")

        return _create_torch_model(model_name), "torch"

    raise ValueError(f"Unknown EMBEDDER_BACKEND: {backend}")


class Embedder:
    def __init__(self, model_name: str = None, max_chars: int = 512):
        """
        Embedder with fast character-based truncation, configurable skip,
        bounded LRU query embedding cache, and configurable backend.
        """
        model_name = model_name or settings.EMBEDDING_MODEL

        self.max_chars = max_chars
        self.skip = getattr(settings, "SKIP_EMBEDDING", False)

        self._query_cache = OrderedDict()
        self._query_cache_max_size = getattr(
            settings,
            "EMBEDDER_QUERY_CACHE_MAX_SIZE",
            10000,
        )

        self.model, self.actual_backend = _create_model(model_name)

        requested = getattr(settings, "EMBEDDER_BACKEND", "torch")
        selected_model = getattr(settings, "EMBEDDER_ONNX_MODEL", "")

        debug(
            f"[Embedder] Loaded model: {model_name} "
            f"(requested={requested}, actual={self.actual_backend}, "
            f"onnx_model={selected_model or 'automatic'})"
        )

        # MEMORY_* environment variable takes precedence over TOML settings.
        max_seq_env = os.environ.get(
            "MEMORY_EMBEDDER_MAX_SEQ_LENGTH",
            os.environ.get("EMBEDDER_MAX_SEQ_LENGTH"),
        )

        if max_seq_env is not None:
            max_seq = int(max_seq_env or "0")
        else:
            max_seq = int(
                getattr(settings, "EMBEDDER_MAX_SEQ_LENGTH", 0) or 0
            )

        if max_seq > 0:
            old = getattr(self.model, "max_seq_length", None)

            try:
                self.model.max_seq_length = max_seq

                debug(
                    f"[Embedder] max_seq_length: {old} -> {max_seq}"
                )

            except Exception as e:
                debug(
                    f"[Embedder] max_seq_length override failed: {e}"
                )

    def embed(self, text: str, max_chars: int = None):
        """Embed a single text, with optional truncation."""
        if self.skip or not text:
            return []

        if text in self._query_cache:
            vec = self._query_cache.pop(text)
            self._query_cache[text] = vec
            return vec

        length = max_chars if max_chars is not None else self.max_chars

        truncated = text[:length] if len(text) > length else text

        vec = self.model.encode(
            truncated,
            show_progress_bar=False,
        ).tolist()

        self._query_cache[text] = vec
        self._trim_query_cache()

        return vec

    def embed_many(
        self,
        texts: list,
        max_chars: int = None,
        batch_size: int = None,
    ):
        """
        Batch embed multiple texts with truncation.

        If skip is True, returns empty vectors for all texts.
        """
        if self.skip or not texts:
            return [[] for _ in texts]

        length = max_chars if max_chars is not None else self.max_chars

        result = [None] * len(texts)
        to_encode = []
        to_encode_indices = []

        for i, text in enumerate(texts):
            if not text:
                result[i] = []

            elif text in self._query_cache:
                vec = self._query_cache.pop(text)
                self._query_cache[text] = vec
                result[i] = vec

            else:
                truncated = text[:length] if len(text) > length else text

                to_encode.append(truncated)
                to_encode_indices.append(i)

        if to_encode:
            if batch_size is None:
                batch_size = int(
                    getattr(settings, "EMBEDDER_BATCH_SIZE", 256)
                )

            embeddings = self.model.encode(
                to_encode,
                show_progress_bar=False,
                batch_size=batch_size,
            ).tolist()

            for idx, vec in zip(to_encode_indices, embeddings):
                text = texts[idx]

                result[idx] = vec
                self._query_cache[text] = vec

            self._trim_query_cache()

        return result

    def embed_many_array(
        self,
        texts: list,
        max_chars: int = None,
        batch_size: int = None,
    ) -> np.ndarray:
        """
        Bulk-embed texts into a contiguous float32 NumPy matrix.

        This is intended for ingestion paths that pass embeddings directly
        to NumPy-aware caches or vector indexes. Unlike embed_many(), it
        deliberately bypasses the Python-list query cache.

        Row order always matches input order. Empty input strings receive
        zero-filled rows so that the output remains aligned with `texts`.
        If embedding is disabled, the returned matrix has zero columns,
        matching embed()/embed_many()'s empty-vector skip behavior.
        """
        if not texts:
            dimension = self.model.get_sentence_embedding_dimension()
            if dimension is None:
                dimension = int(getattr(settings, "VECTOR_DIM", 384))
            return np.empty((0, int(dimension)), dtype=np.float32)

        if self.skip:
            return np.empty((len(texts), 0), dtype=np.float32)

        length = max_chars if max_chars is not None else self.max_chars

        if batch_size is None:
            batch_size = int(
                getattr(settings, "EMBEDDER_BATCH_SIZE", 256)
            )

        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        dimension = self.model.get_sentence_embedding_dimension()
        if dimension is None:
            dimension = int(getattr(settings, "VECTOR_DIM", 384))
        dimension = int(dimension)

        to_encode = []
        encoded_indices = []
        has_empty_text = False

        for index, text in enumerate(texts):
            if not text:
                has_empty_text = True
                continue

            to_encode.append(
                text[:length] if len(text) > length else text
            )
            encoded_indices.append(index)

        if not to_encode:
            return np.zeros((len(texts), dimension), dtype=np.float32)

        embeddings = self.model.encode(
            to_encode,
            show_progress_bar=False,
            batch_size=batch_size,
            convert_to_numpy=True,
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)

        expected_shape = (len(to_encode), dimension)
        if embeddings.shape != expected_shape:
            raise RuntimeError(
                "Unexpected embedding shape: "
                f"got {embeddings.shape}, expected {expected_shape}"
            )

        # Fast path: avoid allocating and copying a second full matrix when
        # every input produced an embedding.
        if not has_empty_text:
            return np.ascontiguousarray(embeddings, dtype=np.float32)

        # Preserve positional alignment when the input contains blank texts.
        result = np.zeros((len(texts), dimension), dtype=np.float32)
        result[encoded_indices] = embeddings
        return result

    def _trim_query_cache(self):
        """Evict least-recently-used query embeddings when the cache is full."""
        if len(self._query_cache) <= self._query_cache_max_size:
            return

        to_remove = (
            len(self._query_cache) - self._query_cache_max_size
        )

        for _ in range(to_remove):
            self._query_cache.popitem(last=False)

        debug(
            f"[Embedder] Query cache trimmed to "
            f"{len(self._query_cache)} entries (LRU)",
            category="cache",
        )

    def clear_cache(self):
        self._query_cache.clear()

    def __repr__(self) -> str:
        return (
            f"Embedder("
            f"model={settings.EMBEDDING_MODEL}, "
            f"requested={getattr(settings, 'EMBEDDER_BACKEND', 'torch')}, "
            f"actual={getattr(self, 'actual_backend', 'unknown')}, "
            f"onnx_model={getattr(settings, 'EMBEDDER_ONNX_MODEL', '') or 'automatic'}, "
            f"cache_size={len(self._query_cache)}, "
            f"cache_max={self._query_cache_max_size}"
            f")"
        )

