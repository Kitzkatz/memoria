"""perf: FLOPs / GOPS accounting for embedding, retrieval and whole ingestion runs.

Answers "how much arithmetic is this run doing, and how much of the machine is it using?":

* an analytic cost model for BERT-style encoders (``model``) and FAISS search (``retrieval``);
* a live :class:`EmbedMeter` that turns (token counts, wall seconds) into achieved GFLOP/s,
  *executed* vs *useful* work (padding waste -- the number that justifies length-sorting),
  and utilisation against a peak you provide or the built-in numpy sgemm probe;
* projections (``estimate_run``) for corpora you have not ingested yet.

Quantised (uint8/int8) backends execute integer multiply-accumulates; the meter reports those
as **GOPS** (same operation count, integer units) and everything else as **GFLOP/s**.

Pure standard library + numpy (only for the optional probe). Importing never imports ``cache.config``.
"""
from .meter import EmbedMeter, MeterSnapshot, meter_from_settings, unit_for_backend, unit_for_settings
from .model import ModelSpec, MINILM_L6, find_model_config, load_spec, spec_from_settings
from .probe import probe_gflops
from .report import estimate_run, format_snapshot
from .retrieval import faiss_ops, query_cost

__all__ = [
    "ModelSpec", "MINILM_L6", "load_spec", "find_model_config", "spec_from_settings",
    "EmbedMeter", "MeterSnapshot", "meter_from_settings", "unit_for_backend", "unit_for_settings",
    "faiss_ops", "query_cost", "estimate_run", "format_snapshot", "probe_gflops",
]
