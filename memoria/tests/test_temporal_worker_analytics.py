from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from _helpers import override, require
from blackboard.temporal import TemporalWorker

REF = "2024-03-20T12:00:00+00:00"
QUERY = "what did we discuss last week about alpha"
START = datetime(2024, 3, 13, 12, tzinfo=timezone.utc)

OFF = dict(TEMPORAL_BURST_ENABLED=False, TEMPORAL_CONTENT_BLEND=0.0)


class Index:
    def __init__(self, stamps):
        self.stamps = stamps

    def search_constraints(self, constraints, limit):
        return [(mid, 1.0) for mid in self.stamps][:limit]

    def get_temporal_data(self, mid):
        stamp = self.stamps.get(mid)
        return {"created_at": stamp.isoformat()} if stamp else None


class DB:
    def __init__(self, tokens):
        self.tokens = tokens
        self.fail = False

    def fetch_many(self, ids):
        if self.fail:
            raise RuntimeError("db down")
        return {i: {"tokens": self.tokens.get(i, [])} for i in ids}


def spread(n, hours=8):
    """n memories evenly spread, one every `hours`."""
    return {i: START + timedelta(hours=hours * i) for i in range(1, n + 1)}


def run(stamps, tokens=None, db=None, **cfg):
    worker = TemporalWorker(Index(stamps), db=db)
    payload = {"query": QUERY, "tokens": tokens or ["discuss", "last", "week", "alpha"],
               "reference_time": REF, "top_k": 50}
    with override(**{**OFF, **cfg}):
        return worker.process(payload)


def order(result):
    return [mid for mid, _ in result["candidates"]]


# --------------------------------------------------------------- defaults

def test_everything_is_off_by_default_and_output_is_unchanged():
    stamps = spread(10)
    baseline = run(stamps)
    require(baseline["active"] is True and baseline["count"] == 10, "temporal retrieval works")
    require("analytics" not in baseline["diagnostics"], "no analytics key unless enabled")
    require(TemporalWorker._analytics_enabled() is False, "real defaults are off")

    again = run(stamps, TEMPORAL_BURST_ENABLED=False, TEMPORAL_CONTENT_BLEND=0.0)
    require(order(again) == order(baseline) and again["candidates"] == baseline["candidates"], "bit-identical")


# ------------------------------------------------------------------ bursts

def burst_stamps():
    stamps = {i: START + timedelta(hours=10 * i) for i in range(1, 6)}           # 5 sparse
    for k in range(12):                                                          # 12 within minutes
        stamps[100 + k] = START + timedelta(days=3, minutes=2 * k)
    return stamps


def test_burst_members_are_boosted_and_reported():
    stamps = burst_stamps()
    base = run(stamps)
    boosted = run(stamps, TEMPORAL_BURST_ENABLED=True, TEMPORAL_BURST_BOOST=0.3)

    analytics = boosted["diagnostics"]["analytics"]
    require(analytics["applied"] and analytics["burst_count"] >= 1, analytics)
    require(analytics["bursts"][0]["size"] == 12, "the 12-event burst is found")

    base_scores, new_scores = dict(base["candidates"]), dict(boosted["candidates"])
    members = set(range(100, 112))
    require(all(new_scores[m] > base_scores[m] for m in members), "every burst member gains score")
    require(all(new_scores[i] == base_scores[i] for i in range(1, 6)), "non-members are untouched")
    require(all(0.0 <= v <= 1.0 for v in new_scores.values()), "scores stay within [0, 1]")
    require(set(order(boosted)) == set(order(base)), "no candidates added or lost")


def test_burst_boost_scales_with_setting_and_zero_is_a_no_op():
    stamps = burst_stamps()
    base = dict(run(stamps)["candidates"])
    zero = dict(run(stamps, TEMPORAL_BURST_ENABLED=True, TEMPORAL_BURST_BOOST=0.0)["candidates"])
    small = dict(run(stamps, TEMPORAL_BURST_ENABLED=True, TEMPORAL_BURST_BOOST=0.05)["candidates"])
    large = dict(run(stamps, TEMPORAL_BURST_ENABLED=True, TEMPORAL_BURST_BOOST=0.4)["candidates"])
    require(zero == base, "boost 0 changes nothing")
    require(large[100] - base[100] > small[100] - base[100] > 0, "bigger boost, bigger lift")


def test_no_bursts_means_no_changes():
    stamps = spread(20)  # perfectly regular
    base = run(stamps)
    result = run(stamps, TEMPORAL_BURST_ENABLED=True)
    require(result["diagnostics"]["analytics"].get("burst_count") == 0, "regular timeline: no bursts")
    require(result["candidates"] == base["candidates"], "scores untouched")


# ---------------------------------------------------------- content blend

def test_content_blend_uses_kl_and_dice_to_separate_time_ties():
    stamps = spread(6)
    docs = {
        1: ["unrelated", "chatter", "here"],
        2: ["alpha", "discuss", "details"],            # matches the content words
        3: ["something", "else", "entirely"],
        4: ["alpha", "alpha", "notes"],
        5: ["weather", "was", "nice"],
        6: ["more", "unrelated", "text"],
    }
    base = run(stamps, db=DB(docs))
    blended = run(stamps, db=DB(docs), TEMPORAL_CONTENT_BLEND=0.6, TEMPORAL_KL_MU=10.0)

    top = order(blended)[:2]
    require(set(top) == {2, 4}, f"content-matching memories rise to the top, got {order(blended)}")
    require(set(order(base)[:2]) != {2, 4}, "the purely temporal baseline does not already favour them")
    analytics = blended["diagnostics"]["analytics"]
    require(analytics["content_blend"] == 0.6 and analytics["query_content_tokens"] >= 1, analytics)


def test_temporal_words_are_removed_from_the_content_query():
    constraints = [SimpleNamespace(text="last week")]
    tokens = TemporalWorker._content_tokens(
        {"tokens": ["discuss", "last", "week", "alpha"]}, {}, constraints
    )
    require(tokens == ["discuss", "alpha"], tokens)
    require(TemporalWorker._content_tokens({"tokens": []}, {}, constraints) == [], "no tokens")


def test_blend_grows_when_the_time_filter_is_uninformative():
    docs = {i: ["alpha"] if i == 1 else ["x"] for i in range(1, 25)}
    spread_out = run(spread(24, hours=7), db=DB(docs), TEMPORAL_CONTENT_BLEND=0.4)
    clustered = {i: START + timedelta(minutes=i) for i in range(1, 25)}
    # clustered inside one bin of the histogram -> confidence 1.0
    tight = run(clustered, db=DB(docs), TEMPORAL_CONTENT_BLEND=0.4)

    wide = spread_out["diagnostics"]["analytics"]["content_blend_effective"]
    narrow = tight["diagnostics"]["analytics"]["content_blend_effective"]
    require(wide > narrow, f"an evenly spread result should lean harder on content ({wide} vs {narrow})")
    require(abs(narrow - 0.4) < 1e-6, "a fully concentrated result keeps the configured blend")
    require(wide <= 0.8 + 1e-9, "never more than double the configured blend")


def test_content_blend_needs_a_database_and_never_breaks_retrieval():
    stamps = spread(6)
    without_db = run(stamps, db=None, TEMPORAL_CONTENT_BLEND=0.5)
    require(without_db["count"] == 6 and not without_db["diagnostics"]["analytics"]["applied"], "silently skipped")

    broken = DB({})
    broken.fail = True
    result = run(stamps, db=broken, TEMPORAL_CONTENT_BLEND=0.5)
    require(result["count"] == 6, "a DB failure must not lose temporal results")
    require("error" in result["diagnostics"]["analytics"], "but it is reported")


# --------------------------------------------------------------- ordering

def test_ordering_queries_are_never_reranked():
    stamps = burst_stamps()
    worker = TemporalWorker(Index(stamps), db=DB({}))
    payload = {"query": "what was the first thing we discussed", "tokens": ["first", "discussed"],
               "reference_time": REF, "top_k": 50}
    with override(TEMPORAL_BURST_ENABLED=True, TEMPORAL_CONTENT_BLEND=0.9):
        with_analytics = worker.process(payload)
    with override(**OFF):
        plain = worker.process(payload)

    require(with_analytics["candidates"] == plain["candidates"], "first/last keep index order exactly")
    require(with_analytics["diagnostics"]["analytics"].get("skipped"), "and say why")


def test_distribution_statistics_are_reported_when_enabled():
    result = run(burst_stamps(), TEMPORAL_BURST_ENABLED=True)
    analytics = result["diagnostics"]["analytics"]
    for key in ("time_kl_nats", "burstiness", "temporal_confidence"):
        require(key in analytics, f"{key} reported")
    require(analytics["burstiness"] > 0, "a bursty timeline has positive burstiness")
