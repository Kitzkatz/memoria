import json
import os
import random
import sqlite3
import tempfile
from datetime import datetime, timedelta, timezone

from _helpers import require
from tools import db_diagnostics as dd

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


def row(i, tokens, when=None, mtype="general"):
    return {"id": i, "memory_type": mtype, "tokens": tokens,
            "created_at": (when or BASE + timedelta(days=i)).isoformat()}


def test_near_duplicates_cluster_by_dice():
    base = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    rows = [
        row(1, base),
        row(2, base + ["eta"]),                       # near-dup of 1
        row(3, base[:5] + ["theta"]),                 # near-dup of 1 and 2
        row(10, ["unrelated", "words", "about", "cooking", "dinner", "tonight"]),
        row(11, ["another", "topic", "entirely", "different", "from", "others"]),
    ]
    report = dd.near_duplicates(rows, threshold=0.75, min_shared=3)

    require(report["clusters"] == 1, report)
    cluster = report["top_clusters"][0]
    require(set(cluster["ids"]) == {1, 2, 3} and cluster["size"] == 3, cluster)
    require(0.75 <= cluster["mean_dice"] <= 1.0, "mean Dice reported")
    require(10 not in cluster["ids"], "unrelated memories are left alone")


def test_near_duplicates_threshold_and_scaling_guards():
    a = ["a", "b", "c", "d"]
    b = ["a", "b", "x", "y"]            # dice = 0.5
    rows = [row(1, a), row(2, b)]
    require(dd.near_duplicates(rows, threshold=0.9, min_shared=1)["clusters"] == 0, "below threshold")
    require(dd.near_duplicates(rows, threshold=0.4, min_shared=1)["clusters"] == 1, "above threshold")

    # very common terms (df > max_df) are never used to generate pairs
    common = [row(i, ["the", "and", f"u{i}"]) for i in range(1, 30)]
    require(dd.near_duplicates(common, threshold=0.1, max_df=5, min_shared=1)["duplicate_pairs"] == 0, "no O(N^2) blow-up")
    require(dd.near_duplicates([], threshold=0.8)["clusters"] == 0, "empty corpus")


def test_atypicality_ranks_unusual_vocabulary_highest():
    rng = random.Random(0)
    common = ["the", "cat", "sat", "on", "mat", "and", "dog"]
    rows = [row(i, [rng.choice(common) for _ in range(12)]) for i in range(1, 40)]
    rows.append(row(100, ["quantum", "chromodynamics", "lattice", "gauge", "fermion", "boson", "gluon", "quark"]))

    report = dd.atypicality(rows, top_n=3)
    require(report["most_atypical"][0]["id"] == 100, report["most_atypical"])
    require(report["most_atypical"][0]["kl"] > report["most_generic"][0]["kl"], "atypical > generic")
    require(report["vocabulary"] > len(common), "vocabulary counted")
    require(all(item["kl"] >= 0 for item in report["most_generic"]), "KL is never negative")
    require(dd.atypicality([], top_n=3)["corpus_tokens"] == 0, "empty")


def test_atypicality_by_type_separates_lexically_distinct_types():
    rows = [row(i, ["alpha", "beta"] * 6, mtype="semantic") for i in range(1, 15)]
    rows += [row(100 + i, ["alpha", "beta", "zzz", "yyy"] * 3, mtype="code") for i in range(1, 15)]
    by_type = dd.atypicality(rows)["by_type"]
    require(set(by_type) == {"semantic", "code"} and all(v["kl_vs_corpus"] >= 0 for v in by_type.values()), by_type)


def test_timeline_reports_bursts_kl_burstiness_and_drift():
    rows = []
    rng = random.Random(2)
    for i in range(30):                                   # one a day for a month
        rows.append(row(i, ["early", "topic"], BASE + timedelta(days=i)))
    for k in range(25):                                   # burst of 25 within an hour
        rows.append(row(100 + k, ["late", "burst"], BASE + timedelta(days=40, minutes=2 * k)))
    report = dd.timeline(rows)

    require(report["memories_with_time"] == 55, report)
    require(report["bursts"]["count"] >= 1 and report["bursts"]["top"][0]["size"] == 25, report["bursts"])
    require(report["time_kl_vs_uniform_nats"] > 0.5, "a burst makes the timeline far from uniform")
    require(report["burstiness"] > 0, "positive burstiness")
    require(report["vocabulary_drift_js_nats"] > 0.3, "early and late halves use different words")

    quiet = dd.timeline([row(i, ["same"], BASE + timedelta(days=i)) for i in range(40)])
    require(quiet["bursts"]["count"] == 0 and quiet["vocabulary_drift_js_nats"] < 1e-9, quiet)
    require(dd.timeline([row(1, ["a"])])["memories_with_time"] == 1, "too few points handled")


def test_load_rows_reads_live_rows_and_the_cli_writes_json():
    handle, path = tempfile.mkstemp(suffix=".db")
    os.close(handle)
    out = path + ".json"
    try:
        conn = sqlite3.connect(path)
        conn.execute("CREATE TABLE memories (id INTEGER PRIMARY KEY, memory_type TEXT, tokens TEXT, "
                     "created_at TEXT, normalized_text TEXT, tombstone INTEGER DEFAULT 0)")
        for i in range(1, 7):
            conn.execute("INSERT INTO memories VALUES (?,?,?,?,?,0)",
                         (i, "general", json.dumps(["alpha", "beta", f"t{i}"]), (BASE + timedelta(days=i)).isoformat(), "x"))
        conn.execute("INSERT INTO memories VALUES (99,'general',?,?,?,1)",
                     (json.dumps(["deleted"]), BASE.isoformat(), "x"))
        conn.execute("INSERT INTO memories VALUES (50,'general','not json',?,'plain fallback text',0)", (BASE.isoformat(),))
        conn.commit()
        conn.close()

        rows = dd.load_rows(path)
        ids = {r["id"] for r in rows}
        require(99 not in ids and {1, 6, 50} <= ids, "tombstoned rows are skipped")
        require([r for r in rows if r["id"] == 50][0]["tokens"] == ["plain", "fallback", "text"], "bad JSON falls back")

        require(dd.main(["--db", path, "--json", out]) == 0, "CLI exits 0")
        with open(out) as f:
            report = json.load(f)
        require(report["memories"] == len(rows) and "near_duplicates" in report and "timeline" in report, "report shape")
        text = dd.format_report(report)
        require("Near-duplicates" in text and "Atypicality" in text and "Timeline" in text, "text report sections")
    finally:
        for p in (path, out):
            if os.path.exists(p):
                os.remove(p)
