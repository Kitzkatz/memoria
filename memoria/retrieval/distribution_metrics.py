"""
Distribution and set-similarity primitives.

Pure Python, no third-party imports, so it can be used from workers, the
temporal analytics module and the offline diagnostics script alike.

    dice_coefficient      set overlap, 2|A∩B| / (|A|+|B|)
    term_distribution     token list -> probability dict
    kl_divergence         KL(P || Q) with a probability floor on Q
    js_divergence         symmetric, bounded (0..ln 2) relative of KL
    dirichlet_kl_score    KL-divergence retrieval model (Lafferty & Zhai):
                          rank-equivalent to -KL(query LM || Dirichlet-
                          smoothed document LM)
    normalized_entropy    entropy / ln(support), 0..1
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Iterable, Mapping, Sequence

_EPS = 1e-12


def dice_coefficient(a: Iterable, b: Iterable) -> float:
    """Sørensen–Dice coefficient of two token collections (as sets).

    Returns 0.0 when either side is empty: for retrieval, "no evidence"
    must never look like a perfect match.
    """
    set_a = set(a)
    set_b = set(b)

    if not set_a or not set_b:
        return 0.0

    return 2.0 * len(set_a & set_b) / (len(set_a) + len(set_b))


def term_distribution(tokens: Sequence[str]) -> Dict[str, float]:
    """Maximum-likelihood unigram distribution of a token list."""
    counts = Counter(tokens)
    total = sum(counts.values())

    if total <= 0:
        return {}

    return {term: count / total for term, count in counts.items()}


def kl_divergence(
    p: Mapping[str, float],
    q: Mapping[str, float],
    epsilon: float = _EPS,
) -> float:
    """KL(P || Q) in nats.

    Terms absent from Q are floored at ``epsilon`` so the result stays
    finite; callers that need a meaningful value should smooth Q first.
    """
    total = 0.0

    for term, p_value in p.items():
        if p_value <= 0.0:
            continue

        q_value = max(q.get(term, 0.0), epsilon)
        total += p_value * math.log(p_value / q_value)

    return max(0.0, total)


def js_divergence(
    p: Mapping[str, float],
    q: Mapping[str, float],
) -> float:
    """Jensen–Shannon divergence in nats (bounded by ln 2)."""
    support = set(p) | set(q)
    midpoint = {
        term: 0.5 * (p.get(term, 0.0) + q.get(term, 0.0))
        for term in support
    }

    return 0.5 * kl_divergence(p, midpoint) + 0.5 * kl_divergence(q, midpoint)


def dirichlet_kl_score(
    query_tokens: Sequence[str],
    doc_tokens: Sequence[str],
    background: Mapping[str, float],
    mu: float = 100.0,
    floor: float = 1e-9,
) -> float:
    """KL-divergence retrieval score (higher is better).

    score = sum_w p(w|q) * log p_mu(w|d)
    p_mu(w|d) = (tf(w,d) + mu * p(w|C)) / (|d| + mu)

    Equal to -KL(p(.|q) || p_mu(.|d)) up to the query entropy, which is
    constant for a given query, so it ranks documents identically.
    """
    query_dist = term_distribution(query_tokens)

    if not query_dist:
        return float("-inf")

    doc_counts = Counter(doc_tokens)
    doc_len = len(doc_tokens)
    denominator = doc_len + mu

    score = 0.0

    for term, weight in query_dist.items():
        p_background = max(background.get(term, 0.0), floor)
        p_doc = (doc_counts.get(term, 0) + mu * p_background) / denominator
        score += weight * math.log(max(p_doc, floor))

    return score


def normalized_entropy(counts: Iterable[float]) -> float:
    """Shannon entropy divided by ln(#nonzero bins); 1.0 = uniform."""
    values = [float(c) for c in counts if c and c > 0]
    total = sum(values)

    if total <= 0 or len(values) <= 1:
        return 0.0

    entropy = -sum((v / total) * math.log(v / total) for v in values)

    return entropy / math.log(len(values))
