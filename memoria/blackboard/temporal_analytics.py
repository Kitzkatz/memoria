"""
Temporal analytics for Memoria.

Pure functions (no settings, no DB, no third-party imports) used by the
TemporalWorker and by the offline diagnostics script:

    agglomerative_1d       exact hierarchical clustering of timestamps
    cut_dendrogram         flat clusters from a dendrogram at a height
    auto_cut_height        data-driven cut (largest relative merge jump)
    detect_bursts          density bursts from the dendrogram
    histogram_kl_vs_uniform / burstiness / temporal_confidence
"""

from __future__ import annotations

import math
import statistics
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from retrieval.distribution_metrics import (
    kl_divergence,
    normalized_entropy,
)

Merge = Tuple[float, int, int, int]  # (height, left_id, right_id, size)


# ----------------------------------------------------------------------
# Time helpers
# ----------------------------------------------------------------------

def to_epoch(value: Any) -> Optional[float]:
    """datetime / ISO string / number -> epoch seconds (UTC), else None."""
    if value is None:
        return None

    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None

    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    return dt.timestamp()


# ----------------------------------------------------------------------
# Hierarchical clustering of 1-D points
# ----------------------------------------------------------------------

def agglomerative_1d(
    times: Sequence[float],
    linkage: str = "single",
) -> Tuple[List[int], List[Merge]]:
    """Exact agglomerative clustering of points on a line.

    In one dimension every cluster is a contiguous run of the sorted
    points, so only *adjacent* clusters ever merge. That makes the result
    identical to a general agglomerative algorithm but far cheaper:

        single   : O(n log n)   (merge order = ascending gap order)
        average  : O(n^2)       (distance = difference of cluster means)
        complete : O(n^2)       (distance = max - min of the union)

    Returns (order, merges). ``order`` is the argsort of ``times``;
    merges follow scipy's convention: leaf ids are 0..n-1 in *sorted*
    order, merge k creates cluster id n+k.
    """
    n = len(times)
    order = sorted(range(n), key=lambda i: times[i])
    ts = [float(times[i]) for i in order]

    if n < 2:
        return order, []

    linkage = linkage if linkage in ("single", "average", "complete") else "single"

    if linkage == "single":
        gaps = sorted(
            ((ts[i + 1] - ts[i], i) for i in range(n - 1)),
        )
        parent = list(range(2 * n - 1))
        size = [1] * n + [0] * (n - 1)

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        # Leaf i starts as cluster i; find() resolves it to its current root.
        owner = list(range(n))
        merges: List[Merge] = []
        next_id = n

        for height, i in gaps:
            a = find(owner[i])
            b = find(owner[i + 1])
            if a == b:
                continue
            new_size = size[a] + size[b]
            size[next_id] = new_size
            parent[a] = next_id
            parent[b] = next_id
            merges.append((height, a, b, new_size))
            next_id += 1

        return order, merges

    # average / complete: adjacent-merge loop over (start, end, sum, cnt)
    clusters = [[i, i, ts[i], 1, i] for i in range(n)]  # s, e, sum, cnt, id
    merges = []
    next_id = n

    def distance(left: List[float], right: List[float]) -> float:
        if linkage == "average":
            return right[2] / right[3] - left[2] / left[3]
        return ts[right[1]] - ts[left[0]]

    while len(clusters) > 1:
        best = min(
            range(len(clusters) - 1),
            key=lambda k: (distance(clusters[k], clusters[k + 1]), k),
        )
        left, right = clusters[best], clusters[best + 1]
        height = distance(left, right)
        merged = [
            left[0], right[1],
            left[2] + right[2], left[3] + right[3], next_id,
        ]
        merges.append((height, left[4], right[4], merged[3]))
        clusters[best:best + 2] = [merged]
        next_id += 1

    return order, merges


def cut_dendrogram(
    n: int,
    merges: Sequence[Merge],
    height: float,
) -> List[int]:
    """Flat cluster label per *sorted* leaf, merging all links <= height."""
    parent = list(range(n + len(merges)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    next_id = n
    for h, left, right, _ in merges:
        if h <= height:
            parent[find(left)] = next_id
            parent[find(right)] = next_id
        next_id += 1

    roots: Dict[int, int] = {}
    labels = []
    for leaf in range(n):
        root = find(leaf)
        labels.append(roots.setdefault(root, len(roots)))

    return labels


def auto_cut_height(
    merges: Sequence[Merge],
    min_ratio: float = 2.0,
) -> Optional[float]:
    """Pick a cut height from the merge-height series.

    Sort the strictly positive merge heights; the natural cut sits just
    below the largest *relative* jump between consecutive heights (the
    classic "elbow" of a dendrogram). Returns None when no jump reaches
    ``min_ratio`` (i.e. the data has no multi-scale structure), and 0.0
    when everything is already at height 0 (identical timestamps).
    """
    heights = sorted(h for h, *_ in merges)

    if not heights:
        return None

    positive = [h for h in heights if h > 0]

    if not positive:
        return 0.0

    best_ratio = 0.0
    best_cut: Optional[float] = None

    for lower, upper in zip(positive, positive[1:]):
        ratio = upper / lower
        if ratio > best_ratio:
            best_ratio = ratio
            best_cut = lower

    # A jump from the zero-height group (ties) up to the first positive
    # height is also a legitimate scale gap.
    if len(positive) < len(heights) and best_ratio < min_ratio:
        return 0.0

    if best_ratio >= min_ratio:
        return best_cut

    return None


# ----------------------------------------------------------------------
# Burst detection
# ----------------------------------------------------------------------

def detect_bursts(
    timestamps: Sequence[Any],
    linkage: str = "single",
    min_size: int = 3,
    density_ratio: float = 2.0,
    min_span_seconds: float = 1.0,
    cut_height: Optional[float] = None,
    max_points: int = 2000,
) -> Dict[str, Any]:
    """Find bursts: dense temporal clusters well above the base rate.

    1. Build the exact dendrogram of the timestamps.
    2. Cut it at ``cut_height`` (or automatically, see auto_cut_height).
    3. A cluster is a burst when it has >= ``min_size`` members and its
       event density is >= ``density_ratio`` x the overall density.

    Returns {"bursts": [...], "labels": {input_index: burst_id or None},
             "cut_height": float|None, "clusters": int, "linkage": str,
             "baseline_rate": events/second}.

    Each burst: id, start, end (epoch s), size, span_s, density, ratio,
    strength = 1 - 1/ratio (0..1), members (input indices, time order).
    """
    points = []
    for index, value in enumerate(timestamps):
        epoch = to_epoch(value)
        if epoch is not None:
            points.append((index, epoch))

    result: Dict[str, Any] = {
        "bursts": [],
        "labels": {},
        "cut_height": None,
        "clusters": 0,
        "linkage": linkage,
        "baseline_rate": 0.0,
        "points": len(points),
    }

    n = len(points)

    if n < max(2, min_size):
        return result

    if n > max_points and linkage != "single":
        linkage = "single"  # keep it O(n log n) for big inputs
        result["linkage"] = linkage

    epochs = [epoch for _, epoch in points]
    order, merges = agglomerative_1d(epochs, linkage)

    cut = cut_height if cut_height is not None else auto_cut_height(merges)

    if cut is None:
        # No multi-scale structure: treat as one cluster, not a burst.
        result["clusters"] = 1
        return result

    result["cut_height"] = cut
    labels = cut_dendrogram(n, merges, cut)
    result["clusters"] = (max(labels) + 1) if labels else 0

    sorted_epochs = [epochs[i] for i in order]
    total_span = max(sorted_epochs[-1] - sorted_epochs[0], min_span_seconds)
    baseline_rate = n / total_span
    result["baseline_rate"] = baseline_rate

    groups: Dict[int, List[int]] = {}
    for sorted_pos, label in enumerate(labels):
        groups.setdefault(label, []).append(sorted_pos)

    bursts = []

    for members in groups.values():
        if len(members) < min_size:
            continue

        start = sorted_epochs[members[0]]
        end = sorted_epochs[members[-1]]
        span = max(end - start, min_span_seconds)
        density = len(members) / span
        ratio = density / baseline_rate

        if ratio < density_ratio:
            continue

        bursts.append(
            {
                "start": start,
                "end": end,
                "size": len(members),
                "span_s": end - start,
                "density": density,
                "ratio": ratio,
                "strength": 1.0 - 1.0 / ratio,
                "members": [points[order[p]][0] for p in members],
            }
        )

    bursts.sort(key=lambda b: (-b["strength"], b["start"]))

    for burst_id, burst in enumerate(bursts):
        burst["id"] = burst_id
        for member in burst["members"]:
            result["labels"][member] = burst_id

    result["bursts"] = bursts
    return result


# ----------------------------------------------------------------------
# Time-distribution statistics
# ----------------------------------------------------------------------

def histogram(
    epochs: Sequence[float],
    bins: int = 24,
    lo: Optional[float] = None,
    hi: Optional[float] = None,
) -> List[int]:
    """Equal-width histogram of epoch values."""
    if not epochs or bins <= 0:
        return []

    lo = min(epochs) if lo is None else lo
    hi = max(epochs) if hi is None else hi
    width = (hi - lo) / bins if hi > lo else 0.0
    counts = [0] * bins

    for value in epochs:
        if width <= 0:
            counts[0] += 1
            continue
        index = int((value - lo) / width)
        counts[min(max(index, 0), bins - 1)] += 1

    return counts


def histogram_kl_vs_uniform(counts: Sequence[float]) -> float:
    """KL(observed || uniform) in nats; 0 = perfectly even over time."""
    total = float(sum(counts))
    bins = len(counts)

    if total <= 0 or bins == 0:
        return 0.0

    observed = {str(i): c / total for i, c in enumerate(counts) if c > 0}
    uniform = {str(i): 1.0 / bins for i in range(bins)}

    return kl_divergence(observed, uniform)


def burstiness(epochs: Sequence[float]) -> float:
    """Goh–Barabási burstiness B = (σ-μ)/(σ+μ) of inter-event times.

    -1 = perfectly regular, 0 = Poisson-like, +1 = extremely bursty.
    """
    ordered = sorted(epochs)
    gaps = [b - a for a, b in zip(ordered, ordered[1:])]

    if len(gaps) < 2:
        return 0.0

    mean = statistics.fmean(gaps)
    sigma = statistics.pstdev(gaps)

    if mean + sigma <= 0:
        return 0.0

    return (sigma - mean) / (sigma + mean)


def temporal_confidence(counts: Sequence[float]) -> float:
    """0..1: how concentrated the candidate times are (1 - norm. entropy).

    A temporal result whose candidates are spread evenly over the window
    says little; one concentrated in a few places says a lot.
    """
    if sum(counts) <= 0:
        return 0.0

    if len([c for c in counts if c > 0]) <= 1:
        return 1.0

    return max(0.0, 1.0 - normalized_entropy(counts))
