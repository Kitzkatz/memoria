"""Human-readable summaries and run projections."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .meter import MeterSnapshot, estimate_tokens
from .model import ModelSpec


def format_snapshot(s: MeterSnapshot, *, label: str = "Compute") -> List[str]:
    line = (f"{label:<17}: {s.rate_executed:.1f} {s.unit} executed, {s.rate_useful:.1f} {s.unit} useful "
            f"| padding efficiency {s.padding_efficiency * 100:.0f}%")
    if s.utilisation is not None:
        line += f" | {s.utilisation * 100:.0f}% of {s.peak:.0f} {s.unit} peak"
    return [line, f"{'':<17}  {s.gflop_executed:,.1f} G{'OP' if s.unit == 'GOPS' else 'FLOP'} executed over {s.docs:,} docs "
                  f"({s.tokens_per_s:,.0f} useful tokens/s)"]


def estimate_run(spec: ModelSpec, *, docs: int, avg_words: float, tokens_per_word: float = 1.3, max_seq: int = 256,
                 padding_efficiency: float = 1.0, achieved_gflops: Optional[float] = None,
                 peak_gflops: Optional[float] = None, measured_docs_per_s: Optional[float] = None) -> Dict[str, Any]:
    """Project the arithmetic (and, given a rate, the time) of embedding ``docs`` documents."""
    tokens = estimate_tokens(int(round(avg_words)), tokens_per_word, max_seq)
    per_doc = float(spec.flops(tokens))
    pad = padding_efficiency if 0 < padding_efficiency <= 1 else 1.0
    executed_per_doc = per_doc / pad
    out: Dict[str, Any] = {
        "docs": int(docs), "avg_words": avg_words, "tokens_per_doc": tokens, "model": spec.name,
        "gflop_per_doc": per_doc / 1e9, "gflop_per_doc_executed": executed_per_doc / 1e9,
        "total_pflop": per_doc * docs / 1e15, "total_pflop_executed": executed_per_doc * docs / 1e15,
        "params_millions": spec.parameters / 1e6,
    }
    if measured_docs_per_s and measured_docs_per_s > 0:
        out["implied_gflops"] = executed_per_doc * measured_docs_per_s / 1e9
        out["eta_seconds_at_measured"] = docs / measured_docs_per_s
    if achieved_gflops and achieved_gflops > 0:
        out["eta_seconds_at_achieved"] = executed_per_doc * docs / (achieved_gflops * 1e9)
    if peak_gflops and peak_gflops > 0:
        out["eta_seconds_at_peak"] = executed_per_doc * docs / (peak_gflops * 1e9)
        if "implied_gflops" in out:
            out["utilisation"] = out["implied_gflops"] / peak_gflops
    return out
