"""Hydra with per-head min-max normalization instead of best-score scaling.

Why this exists: with the shipped ``max`` normalization the dense head's scores (``1/(1+squared_L2)`` on unit vectors) span
only a few percent across a candidate list while BM25 spans ~50%, so BM25's variation decides the ranking and the weights
barely matter. Min-max stretches every head's own candidate list to [0, 1], so ``HYDRA_*_WEIGHT`` (each in [0, 1]) really
balance the heads. See docs/FUSION.md for the measurements (synthetic corpora only; validate on your own data).

Select it with ``--config-profile hydra_minmax`` or ``MEMORY_CONFIG_PROFILES=hydra_minmax``.
"""

PROFILE = {
    "name": "hydra_minmax",
    "description": "Hydra fusion with true min-max normalization of each head (weights in [0, 1] balance the heads).",
    "settings": {
        "HYDRA_NORMALIZATION": "minmax",
    },
}
