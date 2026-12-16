from core.logger import debug
from ranking.memory_ranker import MemoryRanker
from ranking.score_normalizer import ScoreNormalizer
from ranking.attribute_booster import AttributeBooster
from ranking.mmr_reranker import MMRReranker
from core.context_builder import ContextBuilder
from ranking.score_finalizer import ScoreFinalizer
from cache.config import settings
from ranking.bm25_ranker import BM25
import math
import time


class RankingPipeline:
    """
    Ranking Orchestrator

    This class contains ZERO retrieval logic.
    It assumes candidate memories already exist.

    Every stage receives and returns the same list
    of CandidateRecord objects.

    BM25 maintains its own explicit mapping between real memory IDs
    and internal corpus positions.
    """

    def __init__(
        self,
        attribute_map,
        db=None,
        bm25_ranker=None,
        tfidf_ranker=None,
        numpy_graph=None,
        feedback_loop=None,
        ranker=None,
        normalizer=None,
        booster=None,
        context_builder=None,
        mmr=None,
        finalizer=None,
        plugin_manager=None,
    ):
        # ---- Plugin support ----
        self.plugin_manager = plugin_manager
        self.custom_signals = []
        self.custom_rerankers = []

        if self.plugin_manager:
            self._register_custom_signals()
            self._register_custom_rerankers()

        self.ranker = ranker or MemoryRanker(
            tfidf_ranker=tfidf_ranker,
            feedback_loop=feedback_loop,
            numpy_graph=numpy_graph
        )

        self.normalizer = normalizer or ScoreNormalizer()

        if booster is None:
            self.booster = AttributeBooster(
                attribute_map=attribute_map,
                boost_value=0.15,
                entity_boost=getattr(settings, "ENTITY_BOOST", 0.50)
            )
        else:
            self.booster = booster

        self.context_builder = context_builder or ContextBuilder()

        self.mmr = mmr or MMRReranker(
            lambda_param=0.5,
            enabled=getattr(settings, "MMR_ENABLED", True)
        )

        self.finalizer = finalizer or ScoreFinalizer(
            use_sigmoid=getattr(settings, "FINALIZER_USE_SIGMOID", True),
            sigmoid_scale=getattr(settings, "FINALIZER_SIGMOID_SCALE", 1.0)
        )

        # --- BM25 Setup ---
        #
        # BM25 owns the mapping between:
        #
        #     real memory ID <-> internal corpus position
        #
        # RankingPipeline therefore does not maintain a second
        # id_to_idx mapping.
        self.bm25 = None

        if bm25_ranker is not None:
            self.bm25 = bm25_ranker
            debug(
                f"Using provided BM25 ranker with "
                f"{len(self.bm25.doc_ids)} memories"
            )

        elif getattr(settings, "USE_BM25", False) and db is not None:
            all_memories = db.fetch_all()

            # Only index memories that actually have tokenized content.
            bm25_rows = [
                memory
                for memory in all_memories
                if memory.get("tokens")
            ]

            if bm25_rows:
                corpus_tokens = [
                    memory["tokens"]
                    for memory in bm25_rows
                ]

                memory_ids = [
                    memory["id"]
                    for memory in bm25_rows
                ]

                self.bm25 = BM25()

                # IMPORTANT:
                # Pass the actual memory IDs into BM25 rather than
                # allowing corpus positions to masquerade as IDs.
                self.bm25.build(
                    corpus_tokens,
                    doc_ids=memory_ids,
                )

                debug(
                    f"BM25 built on {len(memory_ids)} memories"
                )
            else:
                debug("BM25: No tokenized memories found")

    def _register_custom_signals(self):
        """Collect custom ranking signals from plugins."""
        try:
            signals = self.plugin_manager.memoria_register_ranking_signal()

            for signal_config in signals:
                if (
                    isinstance(signal_config, dict)
                    and "name" in signal_config
                    and "score_func" in signal_config
                ):
                    self.custom_signals.append(signal_config)

                    debug(
                        f"[Plugin] Registered custom ranking signal: "
                        f"{signal_config['name']}"
                    )

        except Exception as e:
            debug(
                f"[Plugin] Failed to register custom ranking signals: {e}"
            )

    def _register_custom_rerankers(self):
        """Collect custom rerankers from plugins."""
        try:
            rerankers = self.plugin_manager.memoria_register_reranker()

            for reranker_config in rerankers:
                if (
                    isinstance(reranker_config, dict)
                    and "name" in reranker_config
                    and "reranker" in reranker_config
                ):
                    self.custom_rerankers.append(reranker_config)

                    debug(
                        f"[Plugin] Registered custom reranker: "
                        f"{reranker_config['name']}"
                    )

        except Exception as e:
            debug(
                f"[Plugin] Failed to register custom rerankers: {e}"
            )

    # ----------------------------------------------------
    # Ranking Pipeline
    # ----------------------------------------------------

    @staticmethod
    def _unit_score(value):
        """Map a non-negative raw retrieval score to [0, 1)."""
        try:
            value = float(value)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(value) or value <= 0.0:
            return 0.0
        return value / (1.0 + value)

    def _prepare_retrieval_scores(self, candidates):
        """Normalize heterogeneous retriever scores for the semantic signal.

        Fusion RRF scores and FAISS similarity scores have different scales.
        Convert them to a shared candidate-relative range without overwriting
        CandidateRecord.retrieval_score, which remains the raw retriever value.
        """
        if not candidates:
            return

        raw_scores = []
        for candidate in candidates:
            raw = candidate.diagnostics.get(
                "ranking_retrieval_score_raw",
                candidate.retrieval_score,
            )
            retrieval_sources = candidate.diagnostics.get("retrieval_sources", [])
            if isinstance(retrieval_sources, str):
                retrieval_sources = [retrieval_sources]
            try:
                raw = float(raw or 0.0)
            except (TypeError, ValueError):
                raw = 0.0
            if candidate.diagnostics.get("source") == "bm25":
                raw = 0.0
            elif raw <= 0.0 and "bm25" in retrieval_sources:
                raw = 0.0
            if not math.isfinite(raw):
                raw = 0.0
            candidate.diagnostics.setdefault(
                "retrieval_score_raw",
                float(candidate.retrieval_score or 0.0),
            )
            candidate.diagnostics["ranking_retrieval_score_raw"] = raw
            raw_scores.append(raw)

        low = min(raw_scores)
        high = max(raw_scores)
        spread = high - low

        for candidate, raw in zip(candidates, raw_scores):
            if spread > 1e-12:
                normalized = (raw - low) / spread
            elif high > 0.0:
                normalized = 1.0
            else:
                normalized = 0.0
            candidate.diagnostics["ranking_retrieval_score"] = normalized
            candidate.diagnostics["retrieval_score_normalized"] = normalized

    def _prepare_bm25_scores(self, query, candidates):
        """Populate bounded BM25 scores before the main ranker consumes them."""
        if not candidates:
            return 0.0

        start = time.perf_counter()
        use_bm25 = (
            self.bm25 is not None
            and getattr(settings, "USE_BM25", False)
            and bool(query.tokens)
        )

        raw_scores = {}
        if use_bm25:
            candidate_ids = [candidate.memory.id for candidate in candidates]
            raw_scores = self.bm25.score_ids(query.tokens, candidate_ids)

        for candidate in candidates:
            raw = raw_scores.get(candidate.memory.id, 0.0)
            try:
                raw = max(0.0, float(raw))
            except (TypeError, ValueError):
                raw = 0.0
            if not math.isfinite(raw):
                raw = 0.0
            candidate.diagnostics["bm25_raw_score"] = raw
            candidate.bm25_score = self._unit_score(raw)
            candidate.diagnostics["bm25_score"] = candidate.bm25_score
            candidate.diagnostics["bm25_normalized"] = True

        elapsed_ms = (time.perf_counter() - start) * 1000
        debug(f"[Pipeline] bm25: {elapsed_ms:.2f}ms")
        return elapsed_ms

    def run(self, query, candidates):
        diagnostics = {}
        t_total_start = time.perf_counter()

        # ---- Plugin hook: pre-ranking ----
        if self.plugin_manager:
            try:
                self.plugin_manager.memoria_ranking_pre(
                    query=query,
                    candidates=candidates,
                )
            except Exception as e:
                debug(f"[Plugin] ranking_pre error: {e}")

        # --- Prepare comparable retrieval signals before scoring ---
        self._prepare_retrieval_scores(candidates)
        bm25_ms = self._prepare_bm25_scores(query, candidates)
        diagnostics["bm25_ms"] = round(bm25_ms, 2)

        # --- Ranker ---
        t0 = time.perf_counter()

        candidates = self.ranker.rank(
            candidates,
            query
        )

        t_rank = (time.perf_counter() - t0) * 1000

        debug(
            f"[Pipeline] rank: {t_rank:.2f}ms, "
            f"{len(candidates)} candidates"
        )

        diagnostics["rank_count"] = len(candidates)
        diagnostics["rank_ms"] = round(t_rank, 2)

        # Cross-encoder scores are produced upstream for the retrieved top-k.
        # Keep those candidates ahead of the context-budget stage so they are
        # not filtered out before the rerank signal can be applied.
        cross_encoder_candidates = [
            candidate for candidate in candidates
            if "cross_encoder_score" in candidate.diagnostics
        ]
        if cross_encoder_candidates:
            cross_encoder_candidates.sort(
                key=lambda candidate: float(candidate.diagnostics.get("cross_encoder_score", float("-inf"))),
                reverse=True,
            )
            cross_encoder_ids = {candidate.memory.id for candidate in cross_encoder_candidates}
            candidates = cross_encoder_candidates + [
                candidate for candidate in candidates
                if candidate.memory.id not in cross_encoder_ids
            ]

        # --- Normalizer ---
        t0 = time.perf_counter()

        candidates = self.normalizer.normalize(
            candidates
        )

        t_normalize = (time.perf_counter() - t0) * 1000

        debug(
            f"[Pipeline] normalize: "
            f"{t_normalize:.2f}ms"
        )

        # --- Booster ---
        t0 = time.perf_counter()

        candidates = self.booster.boost(
            query,
            candidates
        )

        t_boost = (time.perf_counter() - t0) * 1000

        debug(
            f"[Pipeline] booster: "
            f"{t_boost:.2f}ms"
        )

        # BM25 was prepared before the main ranker so its configured signal
        # participates in base_score as well as finalization.

        diagnostics["boosted_top"] = [
            {
                "id": candidate.memory.id,
                "score": candidate.normalized_score
            }
            for candidate in candidates[:5]
        ]

        # --- Context Builder ---
        t0 = time.perf_counter()

        candidates = self.context_builder.build(
            candidates
        )

        t_context = (time.perf_counter() - t0) * 1000

        debug(
            f"[Pipeline] context_builder: "
            f"{t_context:.2f}ms, "
            f"{len(candidates)} candidates"
        )

        # --- MMR ---
        if getattr(settings, "MMR_ENABLED", False):
            t0 = time.perf_counter()

            before_mmr = [
                candidate.memory.id
                for candidate in candidates
            ]

            candidates = self.mmr.rerank(
                candidates,
                k=self.context_builder.max_memories
            )

            t_mmr = (time.perf_counter() - t0) * 1000

            debug(
                f"[Pipeline] mmr: "
                f"{t_mmr:.2f}ms"
            )

            after_mmr = [
                candidate.memory.id
                for candidate in candidates
            ]

            diagnostics["before_mmr"] = before_mmr
            diagnostics["after_mmr"] = after_mmr
            diagnostics["mmr_changed"] = (
                before_mmr != after_mmr
            )
            diagnostics["mmr_moves"] = self.mmr.last_diagnostics.get(
                "total_moves",
                0
            )

        else:
            t_mmr = 0

            before_mmr = [
                candidate.memory.id
                for candidate in candidates
            ]

            diagnostics["before_mmr"] = before_mmr
            diagnostics["after_mmr"] = before_mmr
            diagnostics["mmr_changed"] = False
            diagnostics["mmr_moves"] = 0

            debug(
                "[Pipeline] mmr: skipped "
                "(disabled via settings)"
            )

        # --- Finalizer ---
        t0 = time.perf_counter()

        candidates = self.finalizer.finalize(
            candidates
        )

        if getattr(settings, "MMR_ENABLED", False) and self.mmr.enabled:
            candidates.sort(
                key=lambda candidate: candidate.mmr_score,
                reverse=True,
            )

        t_finalize = (time.perf_counter() - t0) * 1000

        debug(
            f"[Pipeline] finalizer: "
            f"{t_finalize:.2f}ms"
        )

        diagnostics["finalizer_ms"] = round(
            t_finalize,
            2
        )

        # --- MMR diagnostics ---
        diagnostics["mmr_top"] = [
            {
                "id": candidate.memory.id,
                "score": candidate.mmr_score
            }
            for candidate in candidates[:5]
        ]

        # ---- Apply custom rerankers ----
        if self.custom_rerankers:
            for reranker_config in self.custom_rerankers:
                try:
                    name = reranker_config["name"]
                    reranker_fn = reranker_config["reranker"]

                    candidates = reranker_fn(
                        candidates,
                        query
                    )

                    debug(
                        f"[Plugin] Applied custom reranker: "
                        f"{name}"
                    )

                except Exception as e:
                    debug(
                        f"[Plugin] Custom reranker "
                        f"'{reranker_config.get('name', 'unknown')}' "
                        f"failed: {e}"
                    )

        # ---- Apply custom signals ----
        if self.custom_signals:
            for signal_config in self.custom_signals:
                name = signal_config["name"]
                score_func = signal_config["score_func"]

                for candidate in candidates:
                    try:
                        val = score_func(
                            candidate.memory,
                            query.text
                        )

                        if "custom_signals" not in candidate.diagnostics:
                            candidate.diagnostics[
                                "custom_signals"
                            ] = {}

                        candidate.diagnostics[
                            "custom_signals"
                        ][name] = val

                    except Exception as e:
                        debug(
                            f"[Plugin] Custom signal "
                            f"'{name}' failed for candidate "
                            f"{candidate.memory.id}: {e}"
                        )

        # ---- Plugin hook: post-ranking ----
        if self.plugin_manager:
            try:
                self.plugin_manager.memoria_ranking_post(
                    query=query,
                    candidates=candidates,
                    scored_candidates=candidates,
                )
            except Exception as e:
                debug(
                    f"[Plugin] ranking_post error: {e}"
                )

        t_total = (
            time.perf_counter() - t_total_start
        ) * 1000

        debug(
            f"[Pipeline] TOTAL pipeline time: "
            f"{t_total:.2f}ms"
        )

        diagnostics["pipeline_total_ms"] = round(
            t_total,
            2
        )

        return candidates, diagnostics
