import json
import os
import tempfile

from _helpers import require
from tools import benchmark_breakdown as bb


def record(qtype, session_r1, session_r5, primary=None, placed=None, timings=None, sub=None, turn_r1=None):
    rec = {
        "query": "q", "question_id": f"{qtype}-x", "question_type": qtype,
        "metrics": {
            "session": {"recall_any": {"1": session_r1, "5": session_r5}},
            "turn": {"recall_any": {"1": turn_r1 if turn_r1 is not None else session_r1, "5": session_r5}},
        },
        "diagnostics": {},
    }
    if primary:
        rec["diagnostics"]["source_diagnostics"] = {
            "top_hit": {"primary_source": primary, "placed_by": placed or [primary]},
            "timings_ms": timings or {},
            "sub_timings_ms": sub or {},
        }
    return rec


def dataset():
    rows = []
    # single-session-user: 4 queries, all correct @1
    rows += [record("single-session-user", 1.0, 1.0, "faiss", ["faiss", "bm25"],
                    {"fusion": {"execution_ms": 10.0, "wall_ms": 12.0}}, {"fusion": {"faiss": 6.0, "bm25": 4.0}})
             for _ in range(4)]
    # temporal-reasoning: 4 queries, 1 correct @1, all correct @5
    rows += [record("temporal-reasoning", 1.0 if i == 0 else 0.0, 1.0, "bm25", ["bm25"],
                    {"fusion": {"execution_ms": 10.0, "wall_ms": 12.0}, "temporal": {"execution_ms": 30.0, "wall_ms": 31.0}},
                    {"fusion": {"faiss": 6.0, "bm25": 4.0}}) for i in range(4)]
    # abstention rows and rows without metrics are excluded from recall
    rows.append({"question_type": "temporal-reasoning", "abstention": True})
    rows.append({"question_type": "knowledge-update", "metrics": None})
    return rows


def test_recall_is_split_by_question_type_and_drag_is_computed():
    analysis = bb.analyze(dataset(), (1, 5))

    require(analysis["queries"] == 8, "abstentions and metric-less rows are excluded")
    require(analysis["abstentions_excluded"] == 1, "abstention count is reported")
    require(abs(analysis["overall"]["session"]["R@1"] - 5 / 8) < 1e-9, analysis["overall"])
    require(analysis["overall"]["session"]["R@5"] == 1.0, "R@5 overall")

    user = analysis["by_question_type"]["single-session-user"]
    temporal = analysis["by_question_type"]["temporal-reasoning"]
    require(user["n"] == 4 and user["recall"]["session"]["R@1"] == 1.0, "per-type recall")
    require(temporal["recall"]["session"]["R@1"] == 0.25, "temporal drags")

    # drag = (overall - type) * share ; temporal: (0.625 - 0.25) * 0.5
    require(abs(temporal["drag"]["session"]["R@1"] - 0.1875) < 1e-9, temporal["drag"])
    require(user["drag"]["session"]["R@1"] < 0, "a type above the average has negative drag")
    drags = sum(t["drag"]["session"]["R@1"] for t in analysis["by_question_type"].values())
    require(abs(drags) < 1e-9, "drags sum to zero across types")


def test_top_hit_attribution_counts_winner_sole_and_correct():
    analysis = bb.analyze(dataset(), (1, 5))
    attribution = analysis["attribution"]

    require(attribution["queries_with_diagnostics"] == 8, "all evaluable rows carried diagnostics")
    require(attribution["won"] == {"faiss": 4, "bm25": 4}, attribution["won"])
    require(attribution["won_and_correct_at_1"] == {"faiss": 4, "bm25": 1}, "faiss won and was right 4x; bm25 only once")
    require(attribution["sole_source"] == {"bm25": 4}, "bm25 was the only retriever for the temporal rows")
    require(attribution["placed_by_any"] == {"faiss": 4, "bm25": 8}, attribution["placed_by_any"])

    by_type = analysis["by_question_type"]["temporal-reasoning"]["attribution"]
    require(by_type["won"] == {"bm25": 4}, "attribution is also split per question type")


def test_latency_per_source_and_the_latency_vs_value_flag():
    analysis = bb.analyze(dataset(), (1, 5))
    latency = analysis["latency_ms"]

    require(latency["fusion"]["mean_execution_ms"] == 10.0 and latency["temporal"]["queries"] == 4, latency)
    require(latency["fusion.faiss"]["mean_execution_ms"] == 6.0, "fusion's internal per-source timings are listed")

    rows = {r["source"]: r for r in analysis["latency_vs_value"]}
    require(set(rows) == {"faiss", "bm25", "temporal"}, f"one row per RETRIEVER, got {set(rows)}")
    require("fusion" not in rows, "a fuser is never judged against top-hit wins")
    # temporal costs 30ms of 40ms total (6 faiss + 4 bm25 + 30), but never placed a correct top hit
    require(rows["temporal"]["mostly_adds_latency"] is True, rows["temporal"])
    require(abs(rows["temporal"]["latency_share"] - 0.75) < 1e-6, "latency share")
    require(rows["faiss"]["mostly_adds_latency"] is False and rows["bm25"]["mostly_adds_latency"] is False,
            "cheap retrievers that place hits are not flagged")
    require(abs(rows["faiss"]["correct_top_hit_share"] - 0.8) < 1e-6, "faiss placed 4 of the 5 correct top hits")


def test_fuser_overhead_is_reported_separately_and_never_flagged():
    rows = [
        record("a", 1.0, 1.0, "faiss", ["faiss"], {"hydra": {"execution_ms": 20.0, "wall_ms": 21.0}},
               {"hydra": {"faiss": 5.0, "bm25": 5.0, "fuse": 2.0, "second_pass": 8.0, "total": 20.0}})
        for _ in range(3)
    ]
    analysis = bb.analyze(rows, (1, 5))
    require(analysis["fuser_overhead_ms"] == {"hydra.fuse": 2.0, "hydra.second_pass": 8.0}, analysis["fuser_overhead_ms"])
    names = {r["source"] for r in analysis["latency_vs_value"]}
    require(names == {"faiss", "bm25"}, "overhead is not a retriever row")
    require("Fuser overhead" in bb.format_report(analysis), "and shows up in the report")


def test_records_without_source_diagnostics_still_count_for_recall():
    rows = [record("a", 1.0, 1.0), record("a", 0.0, 1.0)]
    analysis = bb.analyze(rows, (1, 5))
    require(analysis["by_question_type"]["a"]["recall"]["session"]["R@1"] == 0.5, "recall works without diagnostics")
    require(analysis["attribution"]["queries_with_diagnostics"] == 0 and analysis["latency_vs_value"] == [], "n/a, no crash")
    require("n/a" in bb.format_report(analysis), "the report says so")


def test_missing_question_type_and_boolean_metrics():
    rows = [{"metrics": {"session": {"recall_any": {1: True, 5: False}}, "turn": {"recall_any": {}}}}]
    analysis = bb.analyze(rows, (1, 5))
    require("unknown" in analysis["by_question_type"], "untyped rows are grouped under 'unknown'")
    require(analysis["overall"]["session"]["R@1"] == 1.0 and analysis["overall"]["session"]["R@5"] == 0.0, "bool/int keys")
    require(analysis["overall"]["turn"]["R@1"] is None, "missing metric is None, not 0")


def test_report_and_cli_round_trip():
    data = {"records": dataset()}
    handle, path = tempfile.mkstemp(suffix=".json")
    os.close(handle)
    out = path + ".out.json"
    try:
        with open(path, "w") as f:
            json.dump(data, f)
        require(bb.main([path, "--k", "1,5", "--json", out]) == 0, "CLI exits 0")
        with open(out) as f:
            saved = json.load(f)
        require(saved["queries"] == 8 and "single-session-user" in saved["by_question_type"], "JSON written")
        report = bb.format_report(bb.analyze(bb.load_records(path), (1, 5)))
        for needle in ("single-session-user", "temporal-reasoning", "OVERALL", "mostly adds latency", "Top-hit attribution"):
            require(needle in report, f"report mentions {needle!r}")
    finally:
        for p in (path, out):
            if os.path.exists(p):
                os.remove(p)
