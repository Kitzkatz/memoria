"""Analytic operation counts for BERT-style sentence encoders (all-MiniLM and friends).

Counted as 2 operations per multiply-accumulate (the usual FLOP convention).  Per layer and
per token, with hidden size ``h``, feed-forward size ``i`` and sequence length ``n``:

    Q,K,V projections   3 * 2h^2   = 6h^2
    attention output        2h^2
    attention scores QK^T   2nh
    attention x V           2nh
    feed-forward        2 * 2hi    = 4hi
    ------------------------------------------------
    per layer per token  8h^2 + 4hi + 4nh

Embedding lookup, LayerNorm, GELU and softmax are O(h) / O(n) per token and are reported
separately as ``elementwise`` (not part of the matmul total) because they run at a different
speed than GEMMs.  Mean pooling + L2 normalise are added per sequence.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class ModelSpec:
    layers: int = 6
    hidden: int = 384
    intermediate: int = 1536
    heads: int = 12
    vocab: int = 30522
    max_positions: int = 512
    name: str = "bert"

    def __post_init__(self):
        for field_name in ("layers", "hidden", "intermediate", "heads"):
            if int(getattr(self, field_name)) < 1:
                raise ValueError(f"{field_name} must be positive")
        if self.hidden % self.heads:
            raise ValueError("hidden size must be divisible by the number of heads")

    # ---- counts ---------------------------------------------------------
    @property
    def parameters(self) -> int:
        """Encoder parameters (weights+biases of attention/FFN/LayerNorm) plus embeddings."""
        h, i, L = self.hidden, self.intermediate, self.layers
        per_layer = 4 * (h * h + h) + 2 * h * i + i + h + 4 * h
        embeddings = self.vocab * h + self.max_positions * h + 2 * h + 2 * h
        return L * per_layer + embeddings

    def flops_per_token(self, seq_len: int) -> int:
        h, i = self.hidden, self.intermediate
        return self.layers * (8 * h * h + 4 * h * i + 4 * int(seq_len) * h)

    def flops(self, seq_len: int) -> int:
        """Matmul FLOPs to encode ONE sequence of ``seq_len`` tokens (incl. pooling + normalise)."""
        n = max(1, int(seq_len))
        return n * self.flops_per_token(n) + 2 * n * self.hidden + 3 * self.hidden

    def elementwise(self, seq_len: int) -> int:
        """Non-GEMM operations (LayerNorm x2, GELU, softmax) for one sequence -- an estimate."""
        n, h, i = max(1, int(seq_len)), self.hidden, self.intermediate
        per_layer = n * (2 * 8 * h + 8 * i) + self.heads * n * n * 5
        return self.layers * per_layer

    def as_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["parameters"] = self.parameters
        return d


#: sentence-transformers/all-MiniLM-L6-v2 -- the repository's default model
MINILM_L6 = ModelSpec(layers=6, hidden=384, intermediate=1536, heads=12, vocab=30522, max_positions=512, name="all-MiniLM-L6-v2")


def spec_from_config(cfg: Dict[str, Any], name: str = "bert") -> ModelSpec:
    """Build a spec from a HuggingFace ``config.json`` mapping."""
    try:
        return ModelSpec(
            layers=int(cfg["num_hidden_layers"]), hidden=int(cfg["hidden_size"]),
            intermediate=int(cfg.get("intermediate_size", 4 * int(cfg["hidden_size"]))),
            heads=int(cfg["num_attention_heads"]), vocab=int(cfg.get("vocab_size", 30522)),
            max_positions=int(cfg.get("max_position_embeddings", 512)), name=name)
    except KeyError as exc:
        raise ValueError(f"config.json is missing {exc}") from exc


def find_model_config(*candidates) -> Optional[Path]:
    """First existing ``config.json`` among files/directories (also looks one level down)."""
    for raw in candidates:
        if not raw:
            continue
        p = Path(str(raw)).expanduser()
        for probe in (p, p / "config.json", p / "model" / "config.json"):
            if probe.is_file() and probe.name == "config.json":
                return probe
    return None


def load_spec(path) -> ModelSpec:
    p = find_model_config(path)
    if p is None:
        raise FileNotFoundError(f"no config.json at {path}")
    return spec_from_config(json.loads(p.read_text(encoding="utf-8")), name=p.parent.name)


def spec_from_settings(settings: Any, repo_root=None) -> ModelSpec:
    """Model spec per PERF_MODEL_CONFIG -> EMBEDDER_ONNX_PATH -> EMBEDDING_MODEL -> MiniLM-L6 default."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parent.parent
    emb = str(getattr(settings, "EMBEDDING_MODEL", "") or "")
    candidates = [getattr(settings, "PERF_MODEL_CONFIG", ""), getattr(settings, "EMBEDDER_ONNX_PATH", ""), emb,
                  str(root / emb) if emb and not Path(emb).is_absolute() else ""]
    found = find_model_config(*candidates)
    if found is not None:
        try:
            return spec_from_config(json.loads(found.read_text(encoding="utf-8")), name=found.parent.name)
        except (OSError, ValueError):
            pass
    return MINILM_L6
