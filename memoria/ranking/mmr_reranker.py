from core.logger import debug
"""
mmr_reranker.py

Vector-space Maximal Marginal Relevance
"""

import numpy as np
from typing import Optional
from cache.config import settings


class MMRReranker:

    def __init__(
        self,
        lambda_param: float = 0.50,
        debug: bool = False,
        adaptive_lambda: bool = True,
        enabled: Optional[bool] = None
    ):
        self.lambda_param = lambda_param
        self.debug = debug
        self.adaptive_lambda = adaptive_lambda

        # Toggle MMR on/off via config or parameter
        if enabled is None:
            self.enabled = getattr(settings, "MMR_ENABLED", True)
        else:
            self.enabled = enabled

        self.last_diagnostics = {}

    # ---------------------------------
    # Diagnostics
    # ---------------------------------

    def _build_diagnostics(self, before_ids, after, lambda_used):
        after_ids = [c.memory.id for c in after]

        moves = 0
        for idx, item in enumerate(after_ids):
            if item in before_ids:
                old = before_ids.index(item)
                moves += abs(old - idx)

        return {
            "candidate_count": len(before_ids),
            "returned_count": len(after),
            "reordered": before_ids != after_ids,
            "total_moves": moves,
            "lambda": lambda_used,
            "avg_mmr_score": round(
                sum(c.mmr_score for c in after) / max(len(after), 1),
                4
            ),
            "avg_diversity": round(
                sum(c.diversity_score for c in after) / max(len(after), 1),
                4
            ),
            "enabled": self.enabled,
        }

    # ---------------------------------
    # Maximal Marginal Relevance (Vectorized)
    # ---------------------------------

    def rerank(self, candidates, k=20):
        # --- If MMR is disabled, just return top k by normalized_score ---
        if not self.enabled:
            sorted_candidates = sorted(
                candidates,
                key=lambda c: c.normalized_score,
                reverse=True
            )
            result = sorted_candidates[:k]

            # Set consistency fields
            for c in result:
                c.mmr_score = c.normalized_score
                c.diversity_score = 0.0

            self.last_diagnostics = {
                "candidate_count": len(candidates),
                "returned_count": len(result),
                "reordered": False,
                "total_moves": 0,
                "lambda": 0.0,
                "avg_mmr_score": round(
                    sum(c.mmr_score for c in result) / max(len(result), 1),
                    4
                ),
                "avg_diversity": 0.0,
                "enabled": False,
            }

            if self.debug:
                debug("[MMR] Disabled — returning top k by score")

            return result

        if not candidates:
            return []

        # Copy candidates so we never mutate the caller's list
        working = [c.model_copy() for c in candidates]
        working.sort(key=lambda c: c.normalized_score, reverse=True)

        # Cap at 50 for MMR efficiency
        working = working[:50]
        before_ids = [c.memory.id for c in working]

        k = min(k, len(working))

        # ---- Extract embeddings ----
        embeddings = []
        for c in working:
            emb = c.embedding
            if emb is None:
                emb = np.zeros(384)
            elif not isinstance(emb, np.ndarray):
                emb = np.array(emb)
            embeddings.append(emb)

        embeddings = np.array(embeddings, dtype=np.float32)

        # ---- Compute similarity matrix once ----
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1e-8
        normalized = embeddings / norms
        sim_matrix = np.dot(normalized, normalized.T)

        # ---- Adaptive Lambda ----
        # Lambda is the relevance/diversity tradeoff: values near 1.0 make
        # MMR almost identical to relevance sorting. The previous settings
        # (0.95+ followed by another +0.10) effectively disabled diversity for
        # small candidate pools, which are the common interactive case.
        current_lambda = self.lambda_param
        if self.adaptive_lambda:
            candidate_count = len(working)
            if candidate_count <= 10:
                current_lambda = 0.70
            elif candidate_count <= 30:
                current_lambda = 0.75
            elif candidate_count <= 75:
                current_lambda = 0.80
            else:
                current_lambda = 0.85
        current_lambda = max(0.0, min(1.0, float(current_lambda)))

        # ---- Seed with highest relevance ----
        selected_indices = []
        remaining_indices = list(range(len(working)))

        first_idx = max(
            remaining_indices,
            key=lambda i: working[i].normalized_score
        )

        # The seed is the highest-relevance candidate. Give it the
        # corresponding MMR score so the final MMR sort does not
        # demote it to its default score of 0.0.
        working[first_idx].mmr_score = (
            working[first_idx].normalized_score
        )
        working[first_idx].diversity_score = 0.0

        selected_indices.append(first_idx)
        remaining_indices.remove(first_idx)

        # ---- Greedy MMR Selection ----
        effective_lambda = current_lambda

        while remaining_indices and len(selected_indices) < k:
            best_idx = -1
            best_score = float("-inf")

            sim_to_selected = sim_matrix[remaining_indices][:, selected_indices]

            if len(selected_indices) == 1:
                max_similarities = sim_to_selected.flatten()
            else:
                max_similarities = np.max(sim_to_selected, axis=1)

            for idx_in_batch, remaining_idx in enumerate(remaining_indices):
                relevance = working[remaining_idx].normalized_score
                diversity_penalty = max_similarities[idx_in_batch]

                mmr_score = (
                    effective_lambda * relevance
                    - (1.0 - effective_lambda) * diversity_penalty
                )

                working[remaining_idx].mmr_score = mmr_score
                working[remaining_idx].diversity_score = diversity_penalty

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = remaining_idx

            if best_idx == -1:
                break

            selected_indices.append(best_idx)
            remaining_indices.remove(best_idx)

        # Build result
        selected = [working[i] for i in selected_indices]

        # --- Sort by MMR score so the best MMR candidates come first ---
        selected.sort(key=lambda c: c.mmr_score, reverse=True)

        self.last_diagnostics = self._build_diagnostics(
            before_ids,
            selected,
            effective_lambda
        )

        if self.debug:
            debug(
                f"[MMR] Enabled — selected {len(selected)} candidates, "
                f"lambda={effective_lambda:.2f}"
            )

        return selected
