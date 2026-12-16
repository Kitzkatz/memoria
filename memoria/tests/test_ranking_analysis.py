"""Ranked-retrieval result analysis: the pure module, the BenchmarkAnalyzer integration, and the hub view."""
import contextlib
import io
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from _massingest_helpers import load_runtime
from benchmark import ranking_eval
from benchmark import ranking_analysis as TA

REPO = Path(__file__).resolve().parent.parent


def q(query, retrieved, qrels, scores=None, **metrics):
    scores = scores or {pid: round(1.0 - 0.01 * i, 4) for i, pid in enumerate(retrieved)}
    return {"query": query, "retrieved": retrieved, "retrieved_scores": scores, "qrels": qrels, **metrics}


def sample(binary=True):
    """Hand-built run: 6 queries covering first-rank 1, 2, 4, 12, not found, and an error."""
    ids = [str(i) for i in range(100, 130)]
    g = (lambda r: 1) if binary else (lambda r: r)
    per_query = {
        "q1": q("hit at 1", ["7", "8", "9"] + ids[:7], {"7": g(3), "8": 0}, **{"RR@10": 1.0, "ndcg_cut_10": 0.9}),
        "q2": q("hit at 2", ["50", "7", "9"] + ids[:7], {"7": g(2), "9": 0, "50": 0}, **{"RR@10": 0.5, "ndcg_cut_10": 0.6}),
        "q3": q("hit at 4", ["1", "2", "3", "7"] + ids[:6], {"7": g(2)}, **{"RR@10": 0.25, "ndcg_cut_10": 0.4}),
        "q4": q("hit at 12", ids[:11] + ["7"], {"7": g(2), "8": g(2)}, **{"RR@10": 0.0, "ndcg_cut_10": 0.0}),
        "q5": q("never found", ids[:10], {"7": g(2)}, **{"RR@10": 0.0, "ndcg_cut_10": 0.0}),
        "q6": {"query": "boom", "error": "retrieval timeout"},
    }
    return {"summary": {"ndcg_cut_10": 0.38, "RR@10": 0.35, "queries": 5}, "per_query": per_query}


# ------------------------------------------------------------------ detection

def test_is_ranking():
    assert TA.is_ranking_result(sample())
    assert not TA.is_ranking_result({"records": [{"metrics": {}}], "per_query": {"a": {}}})            # benchmark records win
    assert not TA.is_ranking_result({"per_query": {}}) and not TA.is_ranking_result([]) and not TA.is_ranking_result({"summary": {}})
    assert not TA.is_ranking_result({"per_query": {"a": 3}})
    assert TA.is_ranking_result({"per_query": {"a": {"error": "x"}}})


def test_analyze_rejects_non_ranking():
    with pytest.raises(ValueError, match="not a ranking result"):
        TA.analyze_ranking({"records": []})


# ------------------------------------------------------------------ per-query facts

def test_analyze_query_facts():
    d = TA.analyze_query(sample()["per_query"]["q2"], threshold=1)
    assert d["first_relevant_rank"] == 2 and d["relevant_total"] == 1 and d["hits_at"][1] == 0 and d["hits_at"][3] == 1
    assert d["judged_at_10"] == 3 and d["unjudged_at_10"] == 7 and d["top1_score"] == 1.0
    assert d["top1_gap"] == pytest.approx(0.01) and d["top1_grade"] == 0


def test_unjudged_top1_and_missed_relevant():
    d = TA.analyze_query(sample()["per_query"]["q5"], threshold=1)
    assert d["first_relevant_rank"] is None and d["relevant_missed"] == ["7"] and d["top1_grade"] is None and d["unjudged_at_10"] == 10


def test_threshold_decides_relevance():
    graded = sample(binary=False)["per_query"]["q2"]                     # grade of "7" is 2
    assert TA.analyze_query(graded, 2)["first_relevant_rank"] == 2
    assert TA.analyze_query(graded, 3)["first_relevant_rank"] is None


def test_infer_threshold():
    assert TA.infer_threshold(sample(binary=True)["per_query"]) == 1
    assert TA.infer_threshold(sample(binary=False)["per_query"]) == 2
    assert TA.infer_threshold({}, {"binary_relevance_threshold": 3}) == 3
    assert TA.infer_threshold({"a": {"qrels": {"x": "bad"}}}) == 1


# ------------------------------------------------------------------ whole-run analysis

def test_histogram_recall_and_mrr():
    a = TA.analyze_ranking(sample(), threshold=1)
    h = a["rank_histogram"]
    assert (h["1"], h["2"], h["4-5"], h["11-20"], h["not found"]) == (1, 1, 1, 1, 1) and sum(h.values()) == 5
    assert a["headline"]["queries_total"] == 6 and a["headline"]["queries_ok"] == 5 and a["headline"]["queries_failed"] == 1
    assert a["headline"]["queries_judged"] == 5
    assert a["headline"]["mrr_at_10_recomputed"] == pytest.approx((1 + 0.5 + 0.25 + 0 + 0) / 5)
    assert a["recall_curve"]["1"]["hit_rate"] == pytest.approx(1 / 5) and a["recall_curve"]["10"]["hit_rate"] == pytest.approx(3 / 5)
    assert a["recall_curve"]["100"]["hit_rate"] == pytest.approx(4 / 5)
    assert a["recall_curve"]["10"]["mean_recall"] <= a["recall_curve"]["100"]["mean_recall"]       # recall is monotone in k


def test_failure_triage():
    f = TA.analyze_ranking(sample(), threshold=1)["failures"]
    assert f["never_found_count"] == 1 and f["never_found"][0]["qid"] == "q5"
    assert f["found_past_10_count"] == 1 and f["found_past_10"][0]["qid"] == "q4" and f["found_past_10"][0]["first_relevant_rank"] == 12
    assert {r["qid"] for r in f["near_misses"]} == {"q2", "q3"} and f["near_miss_count"] == 2
    assert [r["qid"] for r in f["near_misses"]][0] == "q3"                      # worst near-miss first
    assert TA.analyze_ranking(sample(), worst=1)["failures"]["near_misses"].__len__() == 1


def test_errors_are_reported_not_fatal():
    a = TA.analyze_ranking(sample())
    assert a["error_count"] == 1 and a["errors"][0] == {"qid": "q6", "error": "retrieval timeout"}


def test_unjudged_holes():
    u = TA.analyze_ranking(sample(), threshold=1)["unjudged"]
    assert u["mean_unjudged_at_10"] > 5 and u["queries_with_unjudged_top1"] == 3           # q3, q4, q5 have an unjudged top-1


def test_graded_section_only_for_graded_qrels():
    assert TA.analyze_ranking(sample(binary=True))["graded"] is None
    g = TA.analyze_ranking(sample(binary=False))["graded"]
    assert g["threshold"] == 2 and g["queries_with_strong_relevant"] >= 1
    assert 0 <= g["strong_in_top10_rate"] <= 1 and "0" in g["top1_grade_counts"]


def test_score_separation_and_distributions():
    a = TA.analyze_ranking(sample(), threshold=1)
    assert a["score_separation"]["top1_score_when_hit"] == 1.0
    d = a["distributions"]["RR@10"]
    assert d["n"] == 5 and d["mean"] == pytest.approx(0.35) and d["zeros"] == 2 and d["min"] == 0 and d["max"] == 1.0
    assert "retrieved" not in a["distributions"] and "query" not in a["distributions"]
    json.dumps(a)                                                                 # fully serialisable


def test_empty_and_unjudged_runs_do_not_crash():
    only_unjudged = {"summary": {}, "per_query": {"a": q("x", ["1", "2"], {})}}
    a = TA.analyze_ranking(only_unjudged)
    assert a["headline"]["queries_judged"] == 0 and a["recall_curve"] == {} and a["headline"]["mrr_at_10_recomputed"] == 0.0
    assert TA.format_ranking_report(a)


def test_percentile_edge_cases():
    assert TA._percentile([], 0.5) == 0.0 and TA._percentile([4.0], 0.9) == 4.0
    assert TA._percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5


# ------------------------------------------------------------------ cross-check against the evaluation module's metrics

def test_recomputed_metrics_match_the_evaluation_metric_functions():
    adapter = ranking_eval
    rng = random.Random(7)
    universe = [str(i) for i in range(400)]
    per_query = {}
    for n in range(60):
        relevant = rng.sample(universe, rng.randint(1, 4))
        qrels = {pid: rng.choice([1, 2, 3]) for pid in relevant}
        qrels.update({pid: 0 for pid in rng.sample(universe, 5)})
        ranked = rng.sample(universe, 100)
        for pid in rng.sample(relevant, rng.randint(0, len(relevant))):
            ranked[rng.randint(0, 99)] = pid
        ranked = list(dict.fromkeys(ranked))
        per_query[f"q{n}"] = q(f"query {n}", ranked, qrels)
    a = TA.analyze_ranking({"summary": {}, "per_query": per_query}, threshold=2)
    judged = [e for e in per_query.values() if any(g >= 2 for g in e["qrels"].values())]
    mine = sum(1.0 / TA.analyze_query(e, 2)["first_relevant_rank"] if TA.analyze_query(e, 2)["first_relevant_rank"] and TA.analyze_query(e, 2)["first_relevant_rank"] <= 10 else 0.0 for e in judged) / len(judged)
    theirs = sum(adapter.reciprocal_rank_at_k(e["retrieved"], e["qrels"], 10, relevance_threshold=2) for e in judged) / len(judged)
    assert a["headline"]["mrr_at_10_recomputed"] == pytest.approx(mine)
    assert a["headline"]["mrr_at_10_recomputed"] == pytest.approx(theirs)          # identical to the evaluation module's RR@10
    for k in (1, 10, 100):
        mean_recall = sum(adapter.recall_at_k(e["retrieved"], e["qrels"], k, relevance_threshold=2) for e in judged) / len(judged)
        assert a["recall_curve"][str(k)]["mean_recall"] == pytest.approx(mean_recall)


# ------------------------------------------------------------------ reports

def test_report_text_contains_every_section():
    a = TA.analyze_ranking(sample(binary=False))
    text = "\n".join(TA.format_ranking_report(a))
    for needle in ("[RANKING ANALYSIS]", "Rank of first relevant document", "hit rate", "Failures: never found 1", "Unjudged in top 10", "Graded:", "Errors:"):
        assert needle in text, needle
    fail = "\n".join(TA.format_ranking_failures(a))
    assert "[RANKING FAILURES]" in fail and "qid q5: not retrieved" in fail and "first relevant at rank 12" in fail


def test_compare_table():
    a, b = TA.analyze_ranking(sample()), TA.analyze_ranking(sample(binary=False))
    text = "\n".join(TA.compare_ranking({"run_a": a, "run_b": b}))
    assert "[RANKING COMPARISON]" in text and "run_a" in text and "mrr_at_10_recomputed" in text


# ------------------------------------------------------------------ BenchmarkAnalyzer integration

@pytest.fixture
def analyzer_mod(monkeypatch):
    load_runtime(monkeypatch)
    import importlib
    return importlib.import_module("benchmark.benchmark_analyzer")


def write(path, obj):
    path.write_text(json.dumps(obj))
    return str(path)


def test_analyzer_loads_and_analyzes_ranking_results(analyzer_mod, tmp_path):
    az = analyzer_mod.BenchmarkAnalyzer(write(tmp_path / "t.json", sample()))
    assert az.load() and az.is_ranking_result and az._detect_benchmark() == "ranking" and az.records() == []
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = az.analyze()
    assert result["benchmark"] == "ranking" and result["total"] == 6 and "[RANKING ANALYSIS]" in buf.getvalue()
    assert result["summary"]["queries_judged"] == 5


def test_analyzer_explain_and_export_for_ranking(analyzer_mod, tmp_path):
    az = analyzer_mod.BenchmarkAnalyzer(write(tmp_path / "t.json", sample()))
    az.load()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        az.explain_failures(5)
        az.analyze()
    assert "[RANKING FAILURES]" in buf.getvalue() and "q5" in buf.getvalue()
    out = tmp_path / "summary.json"
    with contextlib.redirect_stdout(io.StringIO()):
        az.export_summary(str(out))
    exported = json.loads(out.read_text())
    assert exported["summary"]["queries_total"] == 6 and exported["metrics"]["rank_histogram"]["not found"] == 1


def test_analyzer_still_handles_benchmark_records_and_compares_ranking(analyzer_mod, tmp_path):
    rec = {"records": [{"question_id": "a", "question_type": "x", "metrics": {"session": {"recall_any": {"1": True}}}}]}
    az = analyzer_mod.BenchmarkAnalyzer(write(tmp_path / "r.json", rec))
    assert az.load() and not az.is_ranking_result and az._detect_benchmark() == "longmemeval"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        analyzer_mod.BenchmarkAnalyzer.compare_ablations([write(tmp_path / "a.json", sample()), write(tmp_path / "b.json", sample(binary=False))])
    assert "[RANKING COMPARISON]" in buf.getvalue()


def test_analyzer_cli_runs_on_ranking_as_a_real_process(tmp_path):
    path = write(tmp_path / "t.json", sample())
    out = subprocess.run([sys.executable, str(REPO / "benchmark" / "benchmark_analyzer.py"), path, "--explain", "2"],
                         capture_output=True, text=True, cwd=REPO, timeout=120)
    if "No module named" in out.stderr:
        pytest.skip("analyzer needs project dependencies not installed here")
    assert out.returncode == 0, out.stderr
    assert "[RANKING ANALYSIS]" in out.stdout and "[RANKING FAILURES]" in out.stdout


# ------------------------------------------------------------------ hub

def test_hub_results_view_uses_the_analysis(tmp_path):
    from hub import results as RS
    path = write(tmp_path / "t.json", sample())
    s = RS.summarize(path)
    assert s["kind"] == "ranking" and s["headline"]["queries_judged"] == 5
    ids = [t["id"] for t in s["tables"]]
    assert {"rank_histogram", "recall_curve", "failures", "distributions", "per_query"} <= set(ids)
    failures = next(t for t in s["tables"] if t["id"] == "failures")
    assert {r[0] for r in failures["rows"]} == {"never found", "found past 10", "near miss"}


def test_hub_registry_and_detection_know_the_analyzer(tmp_path):
    from hub import registry as R
    cmd = R.get("analyzer").build_command({"results": "r.json", "explain": 5, "export": "s.json"}, python="py")
    assert cmd == ["py", "-u", "benchmark/benchmark_analyzer.py", "r.json", "--explain", "5", "--export", "s.json"]
    path = write(tmp_path / "t.json", sample())
    info = R.detect_dataset(path)
    assert info["candidates"][0]["adapter"] == "analyzer" and "result" in info["candidates"][0]["reason"].lower()
    assert info["autofill"]["adapter"] == "analyzer"
