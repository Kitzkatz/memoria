"""
score_finalizer.py

Combines ranking signals into final memory confidence.
"""

import math

from cache.config import settings


class ScoreFinalizer:
    def __init__(
        self,
        relevance_weight=None,
        importance_weight=None,
        recency_weight=None,
        diversity_weight=None,
        attribute_weight=None,
        bm25_weight=None,
        debug=False,
        sigmoid_scale: float = 1.0,
        use_sigmoid: bool = True,
    ):
        # Use `is not None` so explicit 0.0 values work correctly.
        self.weights = {
            "relevance": (
                relevance_weight
                if relevance_weight is not None
                else settings.FINALIZER_RELEVANCE
            ),
            "importance": (
                importance_weight
                if importance_weight is not None
                else settings.FINALIZER_IMPORTANCE
            ),
            "recency": (
                recency_weight
                if recency_weight is not None
                else settings.FINALIZER_RECENCY
            ),
            "diversity": (
                diversity_weight
                if diversity_weight is not None
                else settings.FINALIZER_DIVERSITY
            ),
            "attribute": (
                attribute_weight
                if attribute_weight is not None
                else settings.FINALIZER_ATTRIBUTE
            ),
            "bm25": (
                bm25_weight
                if bm25_weight is not None
                else getattr(settings, "FINALIZER_BM25", 0.10)
            ),
        }

        self.debug = debug
        self.sigmoid_scale = sigmoid_scale
        self.use_sigmoid = use_sigmoid

    def finalize(self, candidates, weights=None):
        """
        Combine ranking signals into final_score.

        AttributeBooster stores its signals in candidate.diagnostics:

            entity_boost
            attribute_boost
            total_boost

        The finalizer uses `attribute_boost` as the attribute signal.
        """

        active_weights = weights if weights is not None else self.weights

        # Pre-compute enabled signals for speed.
        use_bm25 = active_weights.get("bm25", 0.0) > 0.001
        use_attribute = active_weights.get("attribute", 0.0) > 0.001
        use_diversity = active_weights.get("diversity", 0.0) > 0.001

        for candidate in candidates:
            # --------------------------------------------------
            # Relevance
            # --------------------------------------------------

            normalized_relevance = float(candidate.normalized_score or 0.0)
            if not math.isfinite(normalized_relevance):
                normalized_relevance = 0.0

            if self.use_sigmoid:
                scale = max(float(self.sigmoid_scale), 1e-6)
                logistic_input = max(-60.0, min(60.0, normalized_relevance / scale))
                relevance = 1.0 / (1.0 + math.exp(-logistic_input))
            else:
                # Z-scores are unbounded. Dividing by five and clipping made
                # every below-average candidate score exactly zero, creating
                # large ranking ties. Keep the mapping bounded and strictly
                # monotonic for distinct z-scores instead.
                normalizer = candidate.diagnostics.get("normalizer", {})
                method = normalizer.get("method", getattr(settings, "SCORE_NORMALIZER_METHOD", "zscore"))
                if str(method).startswith("minmax"):
                    relevance = max(0.0, min(1.0, normalized_relevance))
                else:
                    relevance = 0.5 + math.atan(normalized_relevance) / math.pi

            # --------------------------------------------------
            # Core signals
            # --------------------------------------------------

            importance = max(0.0, min(1.0, float(candidate.importance_score or 0.0)))
            recency = max(0.0, min(1.0, float(candidate.recency_score or 0.0)))

            # --------------------------------------------------
            # Diversity
            # --------------------------------------------------

            if use_diversity:
                diversity = max(0.0, min(1.0, float(candidate.diversity_score or 0.0)))
            else:
                diversity = 0.0

            # --------------------------------------------------
            # Attribute
            #
            # AttributeBooster now stores this in diagnostics.
            # Do NOT read candidate.attribute_score directly.
            # --------------------------------------------------

            if use_attribute:
                attribute = candidate.diagnostics.get(
                    "attribute_boost",
                    0.0,
                )
                try:
                    attribute = float(attribute or 0.0)
                except (TypeError, ValueError):
                    attribute = 0.0

                # Zero attribute evidence must contribute zero, not the
                # 0.5 baseline introduced by a logistic transform.
                attribute_squashed = (
                    attribute / (1.0 + abs(attribute))
                    if math.isfinite(attribute)
                    else 0.0
                )
            else:
                attribute = 0.0
                attribute_squashed = 0.0

            # --------------------------------------------------
            # BM25
            # --------------------------------------------------

            if use_bm25:
                bm25 = getattr(
                    candidate,
                    "bm25_score",
                    0.0,
                )

                if candidate.diagnostics.get("bm25_normalized"):
                    bm25_squashed = max(0.0, min(1.0, float(bm25)))
                else:
                    # Backward compatibility for callers passing raw BM25.
                    raw_bm25 = max(0.0, float(bm25))
                    bm25_squashed = raw_bm25 / (1.0 + raw_bm25)

                candidate.diagnostics.setdefault("bm25_raw", candidate.diagnostics.get("bm25_raw_score", bm25))
                candidate.diagnostics[
                    "squashed_bm25"
                ] = bm25_squashed
            else:
                bm25 = 0.0
                bm25_squashed = 0.0

            # --------------------------------------------------
            # Final score
            # --------------------------------------------------

            final = (
                relevance * active_weights.get("relevance", 0.0)
                + importance * active_weights.get("importance", 0.0)
                + recency * active_weights.get("recency", 0.0)
                + (1.0 - diversity) * active_weights.get("diversity", 0.0)
                + attribute_squashed * active_weights.get("attribute", 0.0)
                + bm25_squashed * active_weights.get("bm25", 0.0)
            )

            candidate.final_score = final if math.isfinite(final) else 0.0

            # --------------------------------------------------
            # Diagnostics
            # --------------------------------------------------

            candidate.diagnostics["attribute_raw"] = attribute
            candidate.diagnostics[
                "squashed_attribute"
            ] = attribute_squashed

            candidate.diagnostics[
                "squashed_relevance"
            ] = relevance

            candidate.diagnostics[
                "finalizer_weights"
            ] = dict(active_weights)

            candidate.diagnostics[
                "use_sigmoid"
            ] = self.use_sigmoid

            candidate.diagnostics[
                "sigmoid_scale"
            ] = self.sigmoid_scale

            if self.debug:
                candidate.diagnostics[
                    "finalizer_components"
                ] = {
                    "relevance": (
                        relevance
                        * active_weights.get("relevance", 0.0)
                    ),
                    "importance": (
                        importance
                        * active_weights.get("importance", 0.0)
                    ),
                    "recency": (
                        recency
                        * active_weights.get("recency", 0.0)
                    ),
                    "diversity": (
                        (1.0 - diversity)
                        * active_weights.get("diversity", 0.0)
                    ),
                    "attribute": (
                        attribute_squashed
                        * active_weights.get("attribute", 0.0)
                    ),
                    "bm25": (
                        bm25_squashed
                        * active_weights.get("bm25", 0.0)
                    ),
                }

        candidates.sort(
            key=lambda c: c.final_score,
            reverse=True,
        )

        return candidates
