"""Live compute meter for an embedding loop."""
from __future__ import annotations

import math
import threading
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Optional, Sequence

from .model import ModelSpec, spec_from_settings

QUANTIZED_MARKERS = ("uint8", "int8", "quant", "int4", "qint")


def unit_for_backend(backend: Optional[str]) -> str:
    """``GOPS`` for quantised integer backends, ``GFLOP/s`` otherwise."""
    name = str(backend or "").lower()
    return "GOPS" if any(m in name for m in QUANTIZED_MARKERS) else "GFLOP/s"


def estimate_tokens(words: int, tokens_per_word: float = 1.3, max_seq: int = 256) -> int:
    """Wordpiece length estimate from a whitespace word count ([CLS] + [SEP] included)."""
    return int(min(max_seq, max(2, math.ceil(max(0, words) * tokens_per_word) + 2)))


@dataclass
class MeterSnapshot:
    docs: int = 0
    batches: int = 0
    seconds: float = 0.0
    tokens_useful: int = 0
    tokens_padded: int = 0
    gflop_useful: float = 0.0
    gflop_executed: float = 0.0
    rate_useful: float = 0.0           # G(FLOP|OP)/s of useful work
    rate_executed: float = 0.0         # G(FLOP|OP)/s the hardware actually performed (padding included)
    padding_efficiency: float = 1.0    # useful / executed (1.0 = no padding waste)
    utilisation: Optional[float] = None
    peak: Optional[float] = None
    unit: str = "GFLOP/s"
    docs_per_s: float = 0.0
    tokens_per_s: float = 0.0
    model: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EmbedMeter:
    """Accumulates (token counts, seconds) and reports achieved compute.

    ``record`` takes token counts **in the order texts were fed to the encoder** and the encoder's
    mini-batch size: padding is computed per mini-batch (every sequence in a mini-batch is padded to
    its longest), which is exactly what a dynamic-shape ONNX/torch encoder executes.
    """

    def __init__(self, spec: ModelSpec, *, unit: str = "GFLOP/s", peak: float = 0.0, max_seq: int = 256,
                 tokens_per_word: float = 1.3):
        self.spec = spec
        self.unit = unit
        self.peak = float(peak) if peak and peak > 0 else None
        self.max_seq = int(max_seq)
        self.tokens_per_word = float(tokens_per_word)
        self._lock = threading.Lock()
        self._docs = self._batches = 0
        self._seconds = 0.0
        self._tok_useful = self._tok_padded = 0
        self._flop_useful = self._flop_exec = 0.0
        self._mark: Optional[Dict[str, float]] = None
        self._cache: Dict[int, int] = {}

    # ---- helpers --------------------------------------------------------
    def tokens_for_words(self, words: int) -> int:
        return estimate_tokens(words, self.tokens_per_word, self.max_seq)

    def _flops(self, n: int) -> int:
        v = self._cache.get(n)
        if v is None:
            v = self._cache[n] = self.spec.flops(n)
        return v

    # ---- recording ---------------------------------------------------------
    def record(self, token_counts: Sequence[int], minibatch: Optional[int], seconds: float) -> None:
        """Account one embedded batch. ``token_counts`` are *token* (not word) lengths."""
        counts = [min(self.max_seq, max(1, int(c))) for c in token_counts]
        if not counts:
            return
        size = int(minibatch) if minibatch and int(minibatch) > 0 else len(counts)
        useful_tokens = sum(counts)
        padded_tokens = 0
        f_useful = 0.0
        f_exec = 0.0
        for i in range(0, len(counts), size):
            chunk = counts[i:i + size]
            longest = max(chunk)
            padded_tokens += longest * len(chunk)
            f_exec += len(chunk) * self._flops(longest)
            f_useful += sum(self._flops(c) for c in chunk)
        with self._lock:
            self._docs += len(counts)
            self._batches += 1
            self._seconds += max(0.0, float(seconds))
            self._tok_useful += useful_tokens
            self._tok_padded += padded_tokens
            self._flop_useful += f_useful
            self._flop_exec += f_exec

    def record_words(self, word_counts: Sequence[int], minibatch: Optional[int], seconds: float) -> None:
        self.record([self.tokens_for_words(w) for w in word_counts], minibatch, seconds)

    # ---- reporting -----------------------------------------------------------
    def _snap(self, docs, batches, seconds, tu, tp, fu, fe) -> MeterSnapshot:
        rate_u = fu / seconds / 1e9 if seconds > 0 else 0.0
        rate_e = fe / seconds / 1e9 if seconds > 0 else 0.0
        return MeterSnapshot(
            docs=docs, batches=batches, seconds=seconds, tokens_useful=tu, tokens_padded=tp,
            gflop_useful=fu / 1e9, gflop_executed=fe / 1e9, rate_useful=rate_u, rate_executed=rate_e,
            padding_efficiency=(fu / fe) if fe > 0 else 1.0,
            utilisation=(rate_e / self.peak) if self.peak else None, peak=self.peak, unit=self.unit,
            docs_per_s=docs / seconds if seconds > 0 else 0.0, tokens_per_s=tu / seconds if seconds > 0 else 0.0,
            model=self.spec.name)

    def snapshot(self) -> MeterSnapshot:
        with self._lock:
            return self._snap(self._docs, self._batches, self._seconds, self._tok_useful, self._tok_padded,
                              self._flop_useful, self._flop_exec)

    def window(self) -> MeterSnapshot:
        """Delta since the previous ``window()`` call (first call: since the start)."""
        with self._lock:
            cur = {"d": self._docs, "b": self._batches, "s": self._seconds, "tu": self._tok_useful,
                   "tp": self._tok_padded, "fu": self._flop_useful, "fe": self._flop_exec}
            prev = self._mark or {k: 0 for k in cur}
            self._mark = cur
            return self._snap(cur["d"] - prev["d"], cur["b"] - prev["b"], cur["s"] - prev["s"], cur["tu"] - prev["tu"],
                              cur["tp"] - prev["tp"], cur["fu"] - prev["fu"], cur["fe"] - prev["fe"])


def unit_for_settings(settings: Any, backend: Optional[str] = None) -> str:
    """``GOPS`` when the configured backend or ONNX model file is quantised (integer maths)."""
    backend = backend if backend is not None else getattr(settings, "EMBEDDER_BACKEND", "torch")
    model_file = getattr(settings, "EMBEDDER_ONNX_MODEL", "")      # e.g. model_uint8.onnx under the plain "onnx" backend
    return "GOPS" if "GOPS" in (unit_for_backend(backend), unit_for_backend(model_file)) else "GFLOP/s"


def meter_from_settings(settings: Any, *, backend: Optional[str] = None, repo_root=None) -> Optional[EmbedMeter]:
    """A meter configured from PERF_* settings, or ``None`` when PERF_ENABLED is false."""
    if not bool(getattr(settings, "PERF_ENABLED", True)):
        return None
    unit = unit_for_settings(settings, backend)
    peak = float(getattr(settings, "PERF_PEAK_GOPS" if unit == "GOPS" else "PERF_PEAK_GFLOPS", 0.0) or 0.0)
    max_seq = int(getattr(settings, "PERF_MAX_SEQ_LENGTH", 0) or 0) or int(getattr(settings, "EMBEDDER_MAX_SEQ_LENGTH", 0) or 0) or 256
    return EmbedMeter(spec_from_settings(settings, repo_root), unit=unit, peak=peak, max_seq=max_seq,
                      tokens_per_word=float(getattr(settings, "PERF_TOKENS_PER_WORD", 1.3) or 1.3))
