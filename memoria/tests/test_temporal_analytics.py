import itertools
import random
from datetime import datetime, timezone

from _helpers import require
from blackboard.temporal_analytics import (
    agglomerative_1d,
    auto_cut_height,
    burstiness,
    cut_dendrogram,
    detect_bursts,
    histogram,
    histogram_kl_vs_uniform,
    temporal_confidence,
    to_epoch,
)

BASE = 1_700_000_000.0


def _brute_force_single_linkage(times, threshold):
    """Reference: connected components of points closer than threshold."""
    order = sorted(range(len(times)), key=lambda i: times[i])
    ts = [times[i] for i in order]
    labels = [0]
    for a, b in zip(ts, ts[1:]):
        labels.append(labels[-1] + (1 if b - a > threshold else 0))
    return labels


def _same_partition(a, b):
    mapping = {}
    for x, y in zip(a, b):
        if mapping.setdefault(x, y) != y:
            return False
    return len(set(a)) == len(set(b))


def test_to_epoch_handles_all_input_types():
    require(to_epoch(5) == 5.0, "number")
    require(to_epoch(None) is None, "None")
    require(to_epoch("garbage") is None, "bad string")
    iso = to_epoch("2024-01-01T00:00:00Z")
    require(iso == datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp(), "ISO Z string")
    naive = to_epoch(datetime(2024, 1, 1))
    require(naive == iso, "naive datetimes are treated as UTC")
    require(to_epoch(float("nan")) is None, "NaN rejected")


def test_single_linkage_matches_brute_force_for_every_cut():
    rng = random.Random(4)
    times = [BASE + rng.choice([1, 2, 3, 50, 60, 1000, 1010, 99999]) + rng.random() for _ in range(40)]

    order, merges = agglomerative_1d(times, "single")
    require(len(merges) == len(times) - 1, "a full dendrogram has n-1 merges")

    heights = [m[0] for m in merges]
    require(heights == sorted(heights), "single-linkage heights are monotone")

    for threshold in (0.5, 1.5, 10, 100, 5000, 1e9):
        labels = cut_dendrogram(len(times), merges, threshold)
        reference = _brute_force_single_linkage(times, threshold)
        require(_same_partition(labels, reference), f"partition differs at cut {threshold}")


def test_all_linkages_produce_valid_monotone_dendrograms():
    rng = random.Random(9)
    times = sorted(BASE + rng.random() * 1000 for _ in range(25))

    for linkage in ("single", "average", "complete"):
        order, merges = agglomerative_1d(times, linkage)
        require(len(merges) == 24, f"{linkage}: merge count")
        heights = [m[0] for m in merges]
        require(all(b >= a - 1e-9 for a, b in zip(heights, heights[1:])), f"{linkage}: monotone")
        require(merges[-1][3] == 25, f"{linkage}: root cluster holds everything")

        one = cut_dendrogram(25, merges, heights[-1])
        require(set(one) == {0}, f"{linkage}: cutting at the top gives one cluster")
        many = cut_dendrogram(25, merges, -1.0)
        require(len(set(many)) == 25, f"{linkage}: cutting below zero gives singletons")


def test_complete_linkage_is_stricter_than_single():
    # an evenly spaced chain: single links it all, complete splits it
    times = [BASE + i * 10 for i in range(10)]
    _, single = agglomerative_1d(times, "single")
    _, complete = agglomerative_1d(times, "complete")
    cut = 15.0
    require(len(set(cut_dendrogram(10, single, cut))) == 1, "single chains the points together")
    require(len(set(cut_dendrogram(10, complete, cut))) > 1, "complete refuses to chain")


def test_unsorted_input_is_handled():
    times = [BASE + 300, BASE, BASE + 1, BASE + 301, BASE + 2]
    order, merges = agglomerative_1d(times, "single")
    require(sorted(order) == list(range(5)), "order is a permutation")
    labels = cut_dendrogram(5, merges, 5.0)
    require(len(set(labels)) == 2, "two natural groups")


def test_auto_cut_finds_the_scale_jump():
    times = [BASE + i for i in range(10)] + [BASE + 100_000 + i for i in range(10)]
    _, merges = agglomerative_1d(times, "single")
    cut = auto_cut_height(merges)
    require(cut is not None and 1 <= cut < 100_000, f"cut must sit below the big gap, got {cut}")
    labels = cut_dendrogram(20, merges, cut)
    require(len(set(labels)) == 2, "two clusters at the auto cut")


def test_auto_cut_returns_none_without_structure():
    times = [BASE + i * 60 for i in range(30)]   # perfectly regular
    _, merges = agglomerative_1d(times, "single")
    require(auto_cut_height(merges) is None, "regular spacing has no multi-scale structure")


def test_detect_bursts_finds_planted_burst():
    rng = random.Random(1)
    background = [BASE + i * 86_400 + rng.random() * 3600 for i in range(30)]
    burst = [BASE + 10 * 86_400 + 40_000 + i * 20 for i in range(15)]
    result = detect_bursts(background + burst)

    require(len(result["bursts"]) >= 1, "the planted burst must be detected")
    top = result["bursts"][0]
    require(top["size"] >= 15, f"burst should hold the 15 planted events, got {top['size']}")
    require(top["ratio"] > 10, "burst density must be far above baseline")
    require(0.0 < top["strength"] < 1.0, "strength is 1 - 1/ratio")
    planted_indices = set(range(30, 45))
    require(planted_indices <= set(top["members"]), "all planted events are members")
    for index in top["members"]:
        require(result["labels"][index] == top["id"], "labels map members to the burst")


def test_detect_bursts_quiet_on_regular_and_tiny_inputs():
    regular = [BASE + i * 3600 for i in range(40)]
    require(detect_bursts(regular)["bursts"] == [], "regular spacing has no bursts")
    require(detect_bursts([])["bursts"] == [], "empty")
    require(detect_bursts([BASE, BASE + 1])["bursts"] == [], "below min_size")
    require(detect_bursts([None, "bad", BASE])["points"] == 1, "unparseable stamps are skipped")


def test_detect_bursts_handles_identical_timestamps():
    stamps = [BASE] * 20 + [BASE + 86_400 * i for i in range(1, 10)]
    result = detect_bursts(stamps)
    require(result["bursts"], "20 events at one instant are a burst")
    require(result["bursts"][0]["size"] == 20, "tied timestamps cluster together")
    require(result["bursts"][0]["span_s"] == 0.0, "zero real span")
    require(result["bursts"][0]["ratio"] == result["bursts"][0]["ratio"], "no NaN")


def test_detect_bursts_linkages_agree_on_clear_structure():
    stamps = [BASE + i * 86_400 for i in range(20)] + [BASE + 5 * 86_400 + 30_000 + i * 15 for i in range(12)]
    found = {}
    for linkage in ("single", "average", "complete"):
        result = detect_bursts(stamps, linkage=linkage)
        require(result["bursts"], f"{linkage}: should find the burst")
        found[linkage] = set(result["bursts"][0]["members"])
    require(found["single"] == found["average"] == found["complete"], "same burst members for all linkages")


def test_detect_bursts_is_order_invariant():
    rng = random.Random(3)
    stamps = [BASE + i * 86_400 for i in range(20)] + [BASE + 6 * 86_400 + 500 + i * 10 for i in range(10)]
    shuffled = stamps[:]
    rng.shuffle(shuffled)

    a = detect_bursts(stamps)["bursts"][0]
    b = detect_bursts(shuffled)["bursts"][0]
    require((a["start"], a["end"], a["size"]) == (b["start"], b["end"], b["size"]), "input order must not matter")


def test_histogram_and_kl_vs_uniform():
    even = [BASE + i for i in range(120)]
    spiky = [BASE] * 100 + [BASE + 119] * 20

    require(histogram_kl_vs_uniform(histogram(even, 12)) < 0.01, "an even spread is ~uniform")
    require(histogram_kl_vs_uniform(histogram(spiky, 12)) > 1.0, "a spiky one is far from uniform")
    require(sum(histogram(even, 12)) == 120, "histogram conserves counts")
    require(histogram([], 12) == [], "empty")
    require(histogram([BASE, BASE], 4) == [2, 0, 0, 0], "zero width goes in the first bin")


def test_burstiness_sign():
    regular = [BASE + i * 60 for i in range(50)]
    rng = random.Random(0)
    bursty = sorted(
        [BASE + i * 100_000 + rng.random() * 30 for i in range(5) for _ in range(10)]
    )
    require(burstiness(regular) < -0.9, "perfectly regular is about -1")
    require(burstiness(bursty) > 0.3, "clustered arrivals are bursty")
    require(burstiness([BASE]) == 0.0, "too few events")


def test_temporal_confidence_orders_concentration():
    spread = [10] * 12
    concentrated = [100, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    require(temporal_confidence(spread) < 0.01, "even = uninformative")
    require(temporal_confidence(concentrated) > 0.5, "concentrated = informative")
    require(temporal_confidence([7]) == 1.0, "single bin")
    require(temporal_confidence([0, 0]) == 0.0, "nothing observed")
