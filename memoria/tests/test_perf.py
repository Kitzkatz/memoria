"""FLOPs / GOPS accounting: the cost model, the live meter, projections, and the integrations."""
import json
import math
import types
from pathlib import Path

import pytest

import perf
from perf import (EmbedMeter, MINILM_L6, ModelSpec, estimate_run, faiss_ops, format_snapshot, load_spec,
                  meter_from_settings, probe_gflops, query_cost, spec_from_settings, unit_for_backend)
from perf.meter import estimate_tokens

REPO = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------ cost model

def test_minilm_flop_formula_by_hand():
    h, i, L, n = 384, 1536, 6, 74
    per_token = L * (8 * h * h + 4 * h * i + 4 * n * h)
    assert MINILM_L6.flops_per_token(n) == per_token == 21_915_648
    assert MINILM_L6.flops(n) == n * per_token + 2 * n * h + 3 * h
    assert 1.6e9 < MINILM_L6.flops(74) < 1.7e9


def test_flops_scale_with_layers_and_grow_superlinearly_in_length():
    deep = ModelSpec(layers=12, hidden=384, intermediate=1536, heads=12)
    assert deep.flops_per_token(64) == 2 * MINILM_L6.flops_per_token(64)
    assert MINILM_L6.flops(256) > 4 * MINILM_L6.flops(64)            # attention term is quadratic
    assert MINILM_L6.flops(0) == MINILM_L6.flops(1)                  # never zero


def test_parameter_count_matches_the_real_model():
    assert 22.0e6 < MINILM_L6.parameters < 23.2e6                    # all-MiniLM-L6-v2 has ~22.7M parameters
    bert_base = ModelSpec(layers=12, hidden=768, intermediate=3072, heads=12, vocab=30522, max_positions=512)
    assert 108e6 < bert_base.parameters < 111e6                      # BERT-base ~110M


def test_spec_validation():
    with pytest.raises(ValueError):
        ModelSpec(layers=0)
    with pytest.raises(ValueError, match="divisible"):
        ModelSpec(hidden=100, heads=12)


def test_elementwise_is_reported_separately_and_small():
    assert 0 < MINILM_L6.elementwise(74) < 0.05 * MINILM_L6.flops(74)


def test_model_config_loads_and_matches_the_builtin_spec(tmp_path):
    folder = tmp_path / "all-MiniLM-L6-v2"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({
        "num_hidden_layers": 6, "hidden_size": 384, "intermediate_size": 1536, "num_attention_heads": 12,
        "vocab_size": 30522, "max_position_embeddings": 512}))
    spec = load_spec(folder)
    assert (spec.layers, spec.hidden, spec.intermediate, spec.heads) == (6, 384, 1536, 12)
    assert spec.parameters == MINILM_L6.parameters and spec.name == "all-MiniLM-L6-v2"


def test_load_spec_errors_and_lookup(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_spec(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"hidden_size": 8}))
    with pytest.raises(ValueError, match="missing"):
        load_spec(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 4}))
    spec = load_spec(tmp_path / "config.json")
    assert spec.intermediate == 256 and spec.layers == 2                     # BERT default 4*hidden
    assert perf.find_model_config(None, "", tmp_path) == tmp_path / "config.json"


def test_spec_from_settings_precedence(tmp_path):
    custom = tmp_path / "cfg"
    custom.mkdir()
    (custom / "config.json").write_text(json.dumps({"num_hidden_layers": 3, "hidden_size": 128, "intermediate_size": 512, "num_attention_heads": 4}))
    assert spec_from_settings(types.SimpleNamespace(PERF_MODEL_CONFIG=str(custom))).layers == 3
    assert spec_from_settings(types.SimpleNamespace(EMBEDDER_ONNX_PATH=str(custom))).layers == 3
    assert spec_from_settings(types.SimpleNamespace(EMBEDDING_MODEL="memory/models/all-MiniLM-L6-v2"), REPO).hidden == 384
    assert spec_from_settings(types.SimpleNamespace()) == MINILM_L6                            # nothing configured -> default


# ------------------------------------------------------------------ retrieval costs

def test_faiss_flat_cost():
    assert faiss_ops("flat", 1_000_000, 384)["ops"] == 2.0 * 1_000_000 * 384


def test_faiss_ivfpq_is_far_cheaper_than_flat_and_scales_with_nprobe():
    n = 100_000_000
    flat = faiss_ops("flat", n, 384)["ops"]
    pq = faiss_ops("ivfpq", n, 384, nlist=4096, nprobe=32, m=96)
    assert pq["ops"] < flat / 20 and pq["scan"] > 0 and pq["coarse"] == 2.0 * 4096 * 384
    assert faiss_ops("ivfpq", n, 384, nprobe=64)["ops"] > pq["ops"]
    assert faiss_ops("ivfpq", n, 384, nprobe=10_000_000)["ops"] == faiss_ops("ivfpq", n, 384, nprobe=4096)["ops"]    # capped at nlist
    with pytest.raises(ValueError):
        faiss_ops("hnsw", 1, 1)


def test_query_cost_splits_encode_and_search():
    q = query_cost(MINILM_L6, query_tokens=12, index_kind="flat", ntotal=1_000_000)
    assert q["encode_flops"] == MINILM_L6.flops(12) and q["total"] == q["encode_flops"] + q["search_ops"]
    assert 0.5 < q["search_share"] < 1                                       # a flat scan of 1M vectors outweighs one query encode
    big = query_cost(MINILM_L6, query_tokens=12, index_kind="flat", ntotal=100_000_000)
    assert big["search_share"] > 0.99


# ------------------------------------------------------------------ meter

def test_unit_selection_by_backend():
    assert unit_for_backend("onnx_uint8") == "GOPS" and unit_for_backend("ONNX_INT8") == "GOPS"
    assert unit_for_backend("torch") == "GFLOP/s" and unit_for_backend("onnx") == "GFLOP/s" and unit_for_backend(None) == "GFLOP/s"


def test_token_estimate():
    assert estimate_tokens(10, 1.3) == math.ceil(13) + 2
    assert estimate_tokens(0) == 2 and estimate_tokens(10_000, 1.3, 256) == 256


def test_meter_no_padding_when_lengths_match():
    m = EmbedMeter(MINILM_L6)
    m.record([50] * 8, 4, 1.0)
    s = m.snapshot()
    assert s.padding_efficiency == 1.0 and s.gflop_useful == s.gflop_executed
    assert s.gflop_useful == pytest.approx(8 * MINILM_L6.flops(50) / 1e9)
    assert s.rate_executed == pytest.approx(s.gflop_executed) and s.docs == 8 and s.docs_per_s == 8.0 and s.tokens_per_s == 400.0


def test_padding_waste_is_measured_per_minibatch():
    m = EmbedMeter(MINILM_L6)
    m.record([10, 100, 10, 100], 2, 1.0)             # unsorted: each pair is padded to 100
    s = m.snapshot()
    expected_exec = 4 * MINILM_L6.flops(100)
    expected_useful = 2 * MINILM_L6.flops(10) + 2 * MINILM_L6.flops(100)
    assert s.gflop_executed == pytest.approx(expected_exec / 1e9) and s.gflop_useful == pytest.approx(expected_useful / 1e9)
    assert s.padding_efficiency < 0.6 and s.tokens_padded == 400 and s.tokens_useful == 220


def test_length_sorting_raises_padding_efficiency():
    lengths = [12, 190, 25, 160, 18, 140, 30, 110] * 8
    unsorted, sorted_ = EmbedMeter(MINILM_L6), EmbedMeter(MINILM_L6)
    unsorted.record(lengths, 4, 1.0)
    sorted_.record(sorted(lengths, reverse=True), 4, 1.0)
    assert sorted_.snapshot().padding_efficiency > unsorted.snapshot().padding_efficiency + 0.25
    assert sorted_.snapshot().gflop_useful == pytest.approx(unsorted.snapshot().gflop_useful)         # same useful work either way
    assert sorted_.snapshot().gflop_executed < unsorted.snapshot().gflop_executed * 0.8


def test_default_minibatch_is_the_whole_batch():
    m = EmbedMeter(MINILM_L6)
    m.record([10, 100], None, 1.0)
    assert m.snapshot().tokens_padded == 200


def test_token_counts_are_clamped_to_the_sequence_cap():
    m = EmbedMeter(MINILM_L6, max_seq=64)
    m.record([5000, 1], 1, 1.0)
    assert m.snapshot().tokens_useful == 65


def test_utilisation_needs_a_peak():
    m = EmbedMeter(MINILM_L6, peak=0.0)
    m.record([50] * 4, 4, 1.0)
    assert m.snapshot().utilisation is None
    p = EmbedMeter(MINILM_L6, peak=10.0)
    p.record([50] * 4, 4, 1.0)
    s = p.snapshot()
    assert s.utilisation == pytest.approx(s.rate_executed / 10.0) and s.peak == 10.0


def test_window_is_a_true_delta():
    m = EmbedMeter(MINILM_L6)
    m.record([50] * 4, 4, 1.0)
    first = m.window()
    m.record([100] * 4, 4, 2.0)
    second = m.window()
    assert first.docs == 4 and second.docs == 4 and second.seconds == 2.0
    assert second.gflop_executed == pytest.approx(4 * MINILM_L6.flops(100) / 1e9)
    assert m.snapshot().docs == 8 and m.window().docs == 0


def test_empty_and_zero_second_batches_do_not_divide_by_zero():
    m = EmbedMeter(MINILM_L6)
    m.record([], 4, 1.0)
    m.record([30], 4, 0.0)
    s = m.snapshot()
    assert s.docs == 1 and s.rate_executed == 0.0 and s.docs_per_s == 0.0


def test_record_words_converts_words_to_tokens():
    m = EmbedMeter(MINILM_L6, tokens_per_word=2.0, max_seq=256)
    m.record_words([10, 20], 2, 1.0)
    assert m.snapshot().tokens_useful == 22 + 42


def test_meter_is_thread_safe():
    import threading
    m = EmbedMeter(MINILM_L6)

    def work():
        for _ in range(500):
            m.record([20, 30], 2, 0.001)

    threads = [threading.Thread(target=work) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert m.snapshot().docs == 6000 and m.snapshot().batches == 3000


def test_meter_from_settings():
    on = meter_from_settings(types.SimpleNamespace(EMBEDDER_BACKEND="onnx_uint8", PERF_PEAK_GOPS=400.0, PERF_PEAK_GFLOPS=100.0, PERF_MAX_SEQ_LENGTH=128))
    assert on.unit == "GOPS" and on.peak == 400.0 and on.max_seq == 128
    fp = meter_from_settings(types.SimpleNamespace(EMBEDDER_BACKEND="torch", PERF_PEAK_GFLOPS=100.0, EMBEDDER_MAX_SEQ_LENGTH=200))
    assert fp.unit == "GFLOP/s" and fp.peak == 100.0 and fp.max_seq == 200
    quant_file = meter_from_settings(types.SimpleNamespace(EMBEDDER_BACKEND="onnx", EMBEDDER_ONNX_MODEL="model_uint8.onnx", PERF_PEAK_GOPS=300.0))
    assert quant_file.unit == "GOPS" and quant_file.peak == 300.0                  # the onnx_embedder profile configuration
    assert meter_from_settings(types.SimpleNamespace(EMBEDDER_BACKEND="onnx", EMBEDDER_ONNX_MODEL="model.onnx")).unit == "GFLOP/s"
    assert meter_from_settings(types.SimpleNamespace(PERF_ENABLED=False)) is None
    assert meter_from_settings(types.SimpleNamespace()).max_seq == 256


def test_snapshot_formatting_and_serialisation():
    m = EmbedMeter(MINILM_L6, unit="GOPS", peak=500.0)
    m.record([60] * 8, 4, 0.5)
    snap = m.snapshot()
    json.dumps(snap.as_dict())
    lines = format_snapshot(snap)
    assert "GOPS executed" in lines[0] and "padding efficiency 100%" in lines[0] and "of 500 GOPS peak" in lines[0]
    assert "GOP executed over 8 docs" in lines[1]


# ------------------------------------------------------------------ projections + probe

def test_estimate_run_for_a_large_corpus():
    r = estimate_run(MINILM_L6, docs=100_000_000, avg_words=55, measured_docs_per_s=127, peak_gflops=400.0)
    assert r["tokens_per_doc"] == estimate_tokens(55)
    assert r["total_pflop"] == pytest.approx(r["gflop_per_doc"] * 100_000_000 / 1e6)
    assert r["implied_gflops"] == pytest.approx(r["gflop_per_doc_executed"] * 127)
    assert r["eta_seconds_at_measured"] == pytest.approx(100_000_000 / 127)
    assert 0 < r["utilisation"] < 1 and r["eta_seconds_at_peak"] < r["eta_seconds_at_measured"]


def test_estimate_run_padding_efficiency_inflates_executed_work():
    ideal = estimate_run(MINILM_L6, docs=1000, avg_words=50)
    wasteful = estimate_run(MINILM_L6, docs=1000, avg_words=50, padding_efficiency=0.5)
    assert wasteful["total_pflop_executed"] == pytest.approx(2 * ideal["total_pflop_executed"])
    assert wasteful["total_pflop"] == pytest.approx(ideal["total_pflop"])
    nonsense = estimate_run(MINILM_L6, docs=1, avg_words=5, padding_efficiency=7)          # >1 is ignored, not trusted
    assert nonsense["gflop_per_doc_executed"] == nonsense["gflop_per_doc"]


def test_probe_returns_a_plausible_rate():
    r = probe_gflops(0.05, size=128)
    assert r["gflops"] > 0.1 and r["runs"] >= 3 and "numpy" in r["method"]


def test_cli(capsys):
    from perf.__main__ import main
    assert main(["estimate", "--docs", "1000000", "--avg-words", "50", "--measured-docs-per-s", "100"]) == 0
    out = capsys.readouterr().out
    assert "GFLOP/doc" in out and "PFLOP" in out and "sustains" in out
    assert main(["estimate", "--docs", "10", "--json"]) == 0 and json.loads(capsys.readouterr().out)["docs"] == 10
    assert main(["query", "--ntotal", "1000000", "--index", "flat"]) == 0 and "encode" in capsys.readouterr().out
    assert main(["probe", "--seconds", "0.05"]) == 0


# ------------------------------------------------------------------ integrations

def test_settings_declare_the_perf_knobs():
    from hub.configview import load_schema
    by = {f.name: f for f in load_schema(REPO)}
    assert by["PERF_ENABLED"].default is True and by["PERF_PEAK_GFLOPS"].default == 0.0 and by["PERF_TOKENS_PER_WORD"].default == 1.3
    assert by["PERF_MODEL_CONFIG"].section.startswith("Performance accounting")


def test_massingest_reports_compute(monkeypatch, tmp_path):
    from _massingest_helpers import load_runtime
    from test_massingest_pipeline import Rig
    from massingest.pipeline import ConsoleReporter
    runtime = load_runtime(monkeypatch)
    rig = Rig(runtime, tmp_path, monkeypatch, n=24)
    meter = EmbedMeter(MINILM_L6, peak=100.0)
    events, lines = [], []
    sink = ConsoleReporter(lines.append)
    report = rig.run(perf=meter, events=lambda e: (events.append(e), sink(e)))
    assert report.compute["docs"] == 24 and report.compute["gflop_executed"] > 0 and report.compute["padding_efficiency"] <= 1.0
    progress = [e for e in events if e["type"] == "progress"]
    assert progress and progress[-1]["compute"]["unit"] == "GFLOP/s"
    assert any(e["compute"] for e in progress)
    assert "padding efficiency" in "\n".join(lines) and "[INGEST] Compute" in "\n".join(lines)


def test_massingest_without_a_meter_is_unchanged(monkeypatch, tmp_path):
    from _massingest_helpers import load_runtime
    from test_massingest_pipeline import Rig
    runtime = load_runtime(monkeypatch)
    rig = Rig(runtime, tmp_path, monkeypatch, n=8)
    assert rig.run().compute == {}


def test_length_sorting_improves_measured_padding_in_the_real_pipeline(monkeypatch, tmp_path):
    from _massingest_helpers import load_runtime
    from test_massingest_pipeline import Rig
    runtime = load_runtime(monkeypatch)
    results = {}
    for name, flag in (("sorted", True), ("plain", False)):
        rig = Rig(runtime, tmp_path, monkeypatch, n=48, name=name, shard_size=1000)
        meter = EmbedMeter(MINILM_L6, max_seq=512)
        rig.run(perf=meter, cfg={"embed_length_sort": flag, "batch_size": 16, "embed_batch_size": 4})
        results[name] = meter.snapshot().padding_efficiency
    assert results["sorted"] > results["plain"]


def test_meter_from_settings_respects_perf_enabled(monkeypatch):
    from types import SimpleNamespace
    from perf import meter_from_settings
    assert meter_from_settings(SimpleNamespace(PERF_ENABLED=False)) is None
