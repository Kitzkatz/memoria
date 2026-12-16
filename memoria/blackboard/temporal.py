"""Standalone temporal retrieval worker for Memoria.

Temporal retrieval is intentionally independent of semantic retrieval.

Pipeline:

    query
        -> TemporalParser
        -> TemporalIndex candidate retrieval
        -> temporal relevance scoring
        -> ordered temporal candidates

This worker does NOT:
    - perform FAISS retrieval
    - perform BM25 retrieval
    - perform semantic retrieval
    - perform session resolution
    - mutate CandidateRecord objects
    - invoke FusionWorker

The query handler is responsible for combining this ranked result with
the existing FAISS+BM25 fusion result.
"""

from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from cache.config import settings
from core.logger import debug

from retrieval.distribution_metrics import (
    dice_coefficient,
    dirichlet_kl_score,
)

from .temporal_analytics import (
    burstiness,
    detect_bursts,
    histogram,
    histogram_kl_vs_uniform,
    temporal_confidence,
    to_epoch,
)
from .temporal_index import TemporalIndex
from .temporal_parser import TemporalConstraint, TemporalParser
from .workers import Worker, _get_shard_config


class TemporalWorker(Worker):
    """Standalone temporal retrieval worker."""

    def __init__(self, temporal_index: TemporalIndex, db=None):
        self.temporal_index = temporal_index
        # Optional: only needed for the KL/Dice content blend.
        self.db = db
        self.parser = TemporalParser()

    # ================================================================
    # MAIN ENTRY POINT
    # ================================================================

    def process(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        start_time = time.perf_counter()

        query = str(
            payload.get("query")
            or payload.get("query_text")
            or ""
        ).strip()

        limit = int(
            payload.get(
                "top_k",
                payload.get(
                    "limit",
                    getattr(settings, "TOP_K", 50),
                ),
            )
            or 50
        )
        limit = max(0, limit)

        shard_id, num_shards = _get_shard_config(payload)

        if not query or limit <= 0:
            return self._empty_result(
                query=query,
                elapsed_ms=self._elapsed_ms(start_time),
                shard_id=shard_id,
                num_shards=num_shards,
            )

        reference_time = self._get_reference_time(payload)

        parsed = self._parser_for(reference_time).parse(
            query,
            reference_time=reference_time,
        )

        constraints = parsed.get("constraints", [])
        has_temporal_intent = bool(
            parsed.get("has_temporal_intent", False)
        )

        # ------------------------------------------------------------
        # No temporal intent at all.
        # ------------------------------------------------------------

        if not has_temporal_intent and not constraints:
            return self._empty_result(
                query=query,
                elapsed_ms=self._elapsed_ms(start_time),
                shard_id=shard_id,
                num_shards=num_shards,
                diagnostics={
                    "has_temporal_intent": False,
                    "constraint_count": 0,
                },
            )

        # ------------------------------------------------------------
        # Temporal language exists, but it could not be resolved into
        # an actual temporal constraint.
        #
        # Example:
        #     "when did I meet Melanie?"
        #
        # Do NOT manufacture semantic retrieval here.
        # The normal FAISS/BM25 branch handles the semantic question.
        # ------------------------------------------------------------

        if not constraints:
            return self._empty_result(
                query=query,
                elapsed_ms=self._elapsed_ms(start_time),
                shard_id=shard_id,
                num_shards=num_shards,
                diagnostics={
                    "has_temporal_intent": has_temporal_intent,
                    "constraint_count": 0,
                    "unresolved_temporal_intent": True,
                },
            )

        # ------------------------------------------------------------
        # Temporal candidate discovery.
        #
        # Temporal retrieval is global over the temporal index.
        # It is intentionally NOT sharded like FAISS/BM25 retrieval.
        # ------------------------------------------------------------

        source_limit = limit

        candidates = self._retrieve_candidates(
            constraints,
            source_limit,
        )

        if not candidates:
            return {
                "source": "temporal",
                "active": True,
                "candidates": [],
                "count": 0,
                "diagnostics": self._diagnostics(
                    parsed,
                    constraints,
                    reference_time,
                    elapsed_ms=self._elapsed_ms(start_time),
                    shard_id=shard_id,
                    num_shards=num_shards,
                    source_limit=source_limit,
                    candidate_count=0,
                    scored_count=0,
                ),
            }

        # ------------------------------------------------------------
        # Temporal relevance scoring.
        # ------------------------------------------------------------

        scored = self._score_temporal(
            candidates,
            constraints,
            reference_time,
        )

        # Optional analytics stage (burst detection, time-distribution
        # KL, KL/Dice content blend). Off unless enabled in settings.
        analytics = None
        if self._analytics_enabled():
            try:
                scored, analytics = self._enhance(
                    scored,
                    constraints,
                    parsed,
                    payload,
                )
            except Exception as exc:  # never break retrieval
                debug(f"[TemporalWorker] analytics skipped: {exc}")
                analytics = {"error": str(exc)}

        # Temporal results are global and must not pass through the
        # generic semantic shard filter.

        # _score_temporal already sorts by score and then original index
        # position. Re-sorting by memory ID here would destroy chronological
        # order for equal-scoring candidates.
        scored = scored[:limit]

        elapsed_ms = self._elapsed_ms(start_time)

        debug(
            f"[TemporalWorker]: "
            f"temporal={elapsed_ms:.2f}ms, "
            f"constraints={len(constraints)}, "
            f"source_limit={source_limit}, "
            f"retrieved={len(candidates)}, "
            f"scored={len(scored)}"
        )

        return {
            "source": "temporal",
            "active": True,
            "candidates": scored,
            "count": len(scored),
            "diagnostics": self._diagnostics(
                parsed,
                constraints,
                reference_time,
                elapsed_ms=elapsed_ms,
                shard_id=shard_id,
                num_shards=num_shards,
                source_limit=source_limit,
                candidate_count=len(candidates),
                scored_count=len(scored),
                analytics=analytics,
            ),
        }

    # ================================================================
    # ANALYTICS: bursts, time-distribution KL, KL/Dice content blend
    # ================================================================

    _ORDERING = {"first", "oldest", "last", "newest", "most_recent", "latest"}

    @staticmethod
    def _analytics_enabled() -> bool:
        return bool(
            getattr(settings, "TEMPORAL_BURST_ENABLED", False)
            or float(getattr(settings, "TEMPORAL_CONTENT_BLEND", 0.0) or 0.0) > 0.0
        )

    def _enhance(
        self,
        scored: List[Tuple[int, float]],
        constraints: List[TemporalConstraint],
        parsed: Dict[str, Any],
        payload: Dict[str, Any],
    ) -> Tuple[List[Tuple[int, float]], Dict[str, Any]]:
        """Refine temporal scores without ever overriding ordering queries.

        1. Time-distribution statistics (KL vs uniform, burstiness) give a
           0..1 temporal_confidence: how informative the time filter was.
        2. Hierarchical-clustering burst detection finds dense event
           clusters; members get a bounded boost scaled by burst strength.
        3. KL-divergence retrieval (Dirichlet-smoothed) plus Dice overlap
           between the query's content words and each memory re-weigh
           candidates the time filter alone cannot separate. The blend
           weight grows when temporal_confidence is low.
        """
        analytics: Dict[str, Any] = {"applied": False}

        if not scored:
            return scored, analytics

        has_ordering = any(
            str(getattr(c, "relation", "")).lower() in self._ORDERING
            for c in constraints
        )

        if has_ordering:
            analytics["skipped"] = "ordering constraint keeps index order"
            return scored, analytics

        # ---- per-candidate timestamps --------------------------------
        epochs: Dict[int, float] = {}
        for memory_id, _ in scored:
            data = self.temporal_index.get_temporal_data(memory_id) or {}
            epoch = to_epoch(data.get("created_at"))
            if epoch is not None:
                epochs[memory_id] = epoch

        ids = list(epochs)
        times = [epochs[i] for i in ids]

        # ---- 1. distribution statistics -------------------------------
        confidence = 0.0
        if len(times) >= 2:
            # Measure concentration against the time window the query asked
            # for (intersection of its bounded constraints), not just the
            # candidates' own span: a tight cluster inside a wide window is
            # informative, an even spread over it is not.
            window_lo, window_hi = self._constraint_window(constraints)
            counts = histogram(times, bins=12, lo=window_lo, hi=window_hi)
            confidence = temporal_confidence(counts)
            analytics.update(
                {
                    "time_kl_nats": round(histogram_kl_vs_uniform(counts), 4),
                    "burstiness": round(burstiness(times), 4),
                    "temporal_confidence": round(confidence, 4),
                    "window_used": window_lo is not None,
                }
            )

        scores = {memory_id: score for memory_id, score in scored}
        order = {memory_id: pos for pos, (memory_id, _) in enumerate(scored)}

        # ---- 2. bursts -------------------------------------------------
        if getattr(settings, "TEMPORAL_BURST_ENABLED", False) and len(times) >= 3:
            result = detect_bursts(
                times,
                linkage=str(getattr(settings, "TEMPORAL_BURST_LINKAGE", "single")),
                min_size=int(getattr(settings, "TEMPORAL_BURST_MIN_SIZE", 3)),
                density_ratio=float(
                    getattr(settings, "TEMPORAL_BURST_DENSITY_RATIO", 2.0)
                ),
            )

            boost = max(0.0, float(getattr(settings, "TEMPORAL_BURST_BOOST", 0.15)))

            for burst in result["bursts"]:
                weight = boost * burst["strength"]
                for member in burst["members"]:
                    memory_id = ids[member]
                    scores[memory_id] = min(1.0, scores[memory_id] + weight)

            analytics["bursts"] = [
                {
                    "start": b["start"],
                    "end": b["end"],
                    "size": b["size"],
                    "ratio": round(b["ratio"], 2),
                    "strength": round(b["strength"], 3),
                }
                for b in result["bursts"][:5]
            ]
            analytics["burst_count"] = len(result["bursts"])
            analytics["burst_cut_height_s"] = result["cut_height"]
            analytics["burst_linkage"] = result["linkage"]
            analytics["applied"] = True

        # ---- 3. KL + Dice content blend --------------------------------
        beta = float(getattr(settings, "TEMPORAL_CONTENT_BLEND", 0.0) or 0.0)
        query_tokens = self._content_tokens(payload, parsed, constraints)

        if beta > 0.0 and self.db is not None and query_tokens:
            rows = self.db.fetch_many(list(scores)) or {}
            doc_tokens = {
                memory_id: (rows.get(memory_id) or {}).get("tokens") or []
                for memory_id in scores
            }

            # Pool language model as the smoothing background.
            pool: Dict[str, int] = {}
            total = 0
            for tokens in doc_tokens.values():
                for token in tokens:
                    pool[token] = pool.get(token, 0) + 1
                total += len(tokens)
            vocab = max(len(pool), 1)
            background = {
                token: (count + 0.5) / (total + 0.5 * vocab)
                for token, count in pool.items()
            }

            mu = float(getattr(settings, "TEMPORAL_KL_MU", 100.0) or 100.0)
            kl = {
                memory_id: dirichlet_kl_score(query_tokens, tokens, background, mu)
                for memory_id, tokens in doc_tokens.items()
            }
            dice = {
                memory_id: dice_coefficient(query_tokens, tokens)
                for memory_id, tokens in doc_tokens.items()
            }

            finite = [v for v in kl.values() if math.isfinite(v)]
            lo, hi = (min(finite), max(finite)) if finite else (0.0, 0.0)
            span = hi - lo

            # Less informative time filter -> lean harder on content.
            beta_eff = min(1.0, beta * (1.0 + (1.0 - confidence)))

            for memory_id in scores:
                kl_norm = (
                    (kl[memory_id] - lo) / span
                    if span > 0 and math.isfinite(kl[memory_id]) else 0.0
                )
                content = 0.5 * kl_norm + 0.5 * dice[memory_id]
                scores[memory_id] = (
                    (1.0 - beta_eff) * scores[memory_id] + beta_eff * content
                )

            analytics["content_blend"] = round(beta, 4)
            analytics["content_blend_effective"] = round(beta_eff, 4)
            analytics["query_content_tokens"] = len(query_tokens)
            analytics["applied"] = True

        if not analytics["applied"]:
            return scored, analytics

        reranked = sorted(
            scores.items(),
            key=lambda item: (-item[1], order[item[0]], item[0]),
        )
        return [(memory_id, float(score)) for memory_id, score in reranked], analytics

    @staticmethod
    def _constraint_window(
        constraints: List[TemporalConstraint],
    ) -> Tuple[Optional[float], Optional[float]]:
        """Epoch interval shared by all bounded constraints, if any."""
        lo: Optional[float] = None
        hi: Optional[float] = None

        for constraint in constraints:
            start = to_epoch(getattr(constraint, "start", None))
            end = to_epoch(getattr(constraint, "end", None))
            if start is None or end is None:
                continue
            lo = start if lo is None else max(lo, start)
            hi = end if hi is None else min(hi, end)

        if lo is None or hi is None or hi <= lo:
            return None, None

        return lo, hi

    @staticmethod
    def _content_tokens(
        payload: Dict[str, Any],
        parsed: Dict[str, Any],
        constraints: Optional[List[TemporalConstraint]] = None,
    ) -> List[str]:
        """Query tokens minus the words of the temporal expressions."""
        tokens = [str(t) for t in (payload.get("tokens") or []) if t]
        if not tokens:
            return []

        expression_words = set()
        for constraint in constraints or []:
            for word in str(getattr(constraint, "text", "") or "").lower().split():
                expression_words.add(word)
        for expression in parsed.get("expressions", []) or []:
            text = (
                expression.get("text")
                if isinstance(expression, dict)
                else getattr(expression, "text", expression)
            )
            for word in str(text or "").lower().split():
                expression_words.add(word)

        return [t for t in tokens if t.lower() not in expression_words]

    # ================================================================
    # TEMPORAL CANDIDATE DISCOVERY
    # ================================================================

    def _retrieve_candidates(
        self,
        constraints: List[TemporalConstraint],
        limit: int,
    ) -> List[Tuple[int, float]]:
        """Retrieve candidate IDs from the temporal index."""

        return self.temporal_index.search_constraints(
            constraints,
            limit,
        )

    # ================================================================
    # TEMPORAL SCORING
    # ================================================================

    def _score_temporal(
        self,
        candidates: List[Tuple[int, float]],
        constraints: List[TemporalConstraint],
        reference_time: Optional[datetime],
    ) -> List[Tuple[int, float]]:
        """Score candidates using temporal relevance only.

        The TemporalIndex supplies ordering for pure ordering constraints
        such as first/oldest and most_recent/latest/newest. That ordering
        is preserved here instead of being destroyed by a memory-ID
        tiebreaker.
        """

        scored: List[Tuple[int, float, int]] = []

        ordering_relations = {
            "first",
            "oldest",
            "last",
            "newest",
            "most_recent",
            "latest",
        }

        has_ordering_constraint = any(
            str(getattr(constraint, "relation", "")).lower()
            in ordering_relations
            for constraint in constraints
        )

        for position, (memory_id, _) in enumerate(
            candidates,
            start=1,
        ):
            memory = self.temporal_index.get_temporal_data(
                memory_id
            )

            if not memory:
                continue

            created_at = memory.get("created_at")

            if not created_at:
                continue

            dt = self._parse_datetime(created_at)

            if dt is None:
                continue

            score, matched = self._calculate_score(
                dt,
                constraints,
                reference_time,
            )

            # An explicit oldest/first/latest/newest/last request is an
            # ordering instruction, not a soft preference to be mixed with
            # interval-centrality scores. Use the index position directly.
            if has_ordering_constraint:
                score = 1.0 / position
            elif score <= 0.0:
                # The index has already enforced the temporal eligibility
                # constraints. Do not throw away valid older/boundary matches
                # merely because a proximity heuristic returned zero.
                score = 0.1 / position

            scored.append(
                (
                    int(memory_id),
                    score,
                    position,
                )
            )

            if matched:
                debug(
                    f"[Temporal] memory={memory_id} "
                    f"score={score:.4f} "
                    f"matched={matched}"
                )

        # Score remains primary. Original temporal-index position is
        # the secondary key, so equal temporal scores preserve the
        # index's intended ordering.
        scored.sort(
            key=lambda item: (
                -item[1],
                item[2],
                item[0],
            )
        )

        return [
            (memory_id, score)
            for memory_id, score, _ in scored
        ]

    # ================================================================
    # SCORE CALCULATION
    # ================================================================

    def _calculate_score(
        self,
        dt: datetime,
        constraints: List[TemporalConstraint],
        reference_time: Optional[datetime],
    ) -> Tuple[float, List[str]]:
        """Calculate temporal relevance for one memory."""

        score = 0.0
        matched: List[str] = []

        dt = self._normalize_datetime(dt)

        if reference_time is not None:
            reference_time = self._normalize_datetime(
                reference_time
            )

        exact_boost = self._setting(
            "TEMPORAL_EXACT_MATCH_BOOST",
            1.0,
        )

        adjacent_boost = self._setting(
            "TEMPORAL_ADJACENT_BOOST",
            0.5,
        )

        recency_scale = self._setting(
            "TEMPORAL_RECENCY_SCALE",
            14.0,
        )

        conv_boost = self._setting(
            "TEMPORAL_CONVERSATIONAL_BOOST",
            0.5,
        )

        if recency_scale <= 0:
            recency_scale = 14.0

        for constraint in constraints:
            relation = str(
                getattr(constraint, "relation", "")
            ).lower()

            start = getattr(
                constraint,
                "start",
                None,
            )

            end = getattr(
                constraint,
                "end",
                None,
            )

            # --------------------------------------------------------
            # BETWEEN / explicit ranges
            # --------------------------------------------------------

            if relation in {
                "between",
                "during",
            }:
                if (
                    isinstance(start, datetime)
                    and isinstance(end, datetime)
                ):
                    start = self._normalize_datetime(start)
                    end = self._normalize_datetime(end)

                    if start <= dt < end:
                        score += self._interval_score(
                            dt,
                            start,
                            end,
                        )
                        matched.append(relation)

                continue

            # --------------------------------------------------------
            # BEFORE / UNTIL
            # --------------------------------------------------------

            if relation in {
                "before",
                "until",
            }:
                boundary = end or start

                if isinstance(boundary, datetime):
                    boundary = self._normalize_datetime(
                        boundary
                    )

                    if dt < boundary:
                        score += self._boundary_score(
                            boundary,
                            dt,
                        )
                        matched.append(relation)

                continue

            # --------------------------------------------------------
            # AFTER / SINCE
            # --------------------------------------------------------

            if relation in {
                "after",
                "since",
            }:
                boundary = start or end

                if isinstance(boundary, datetime):
                    boundary = self._normalize_datetime(
                        boundary
                    )

                    if dt >= boundary:
                        score += self._boundary_score(
                            dt,
                            boundary,
                        )
                        matched.append(relation)

                continue

            # --------------------------------------------------------
            # MOST RECENT / LATEST
            # --------------------------------------------------------

            if relation in {
                "most_recent",
                "latest",
            }:
                if reference_time is not None:
                    age_days = max(
                        0.0,
                        (
                            reference_time - dt
                        ).total_seconds() / 86400.0,
                    )

                    recency = math.exp(
                        -age_days / recency_scale
                    )

                    score += recency * conv_boost
                    matched.append("most_recent")

                continue

            # --------------------------------------------------------
            # FIRST / OLDEST
            # --------------------------------------------------------

            if relation in {
                "first",
                "oldest",
            }:
                # Candidate discovery supplies oldest-first ordering.
                # _score_temporal() preserves that ordering.
                continue

            # --------------------------------------------------------
            # LAST / NEWEST
            # --------------------------------------------------------

            if relation in {
                "last",
                "newest",
            }:
                if reference_time is not None:
                    age_days = max(
                        0.0,
                        (
                            reference_time - dt
                        ).total_seconds() / 86400.0,
                    )

                    recency = math.exp(
                        -age_days / recency_scale
                    )

                    score += recency * conv_boost
                    matched.append("last")

                continue

            # --------------------------------------------------------
            # Conversational recency metadata.
            #
            # This is backward-compatible with the richer old parser.
            # The current parser does not need to provide it yet.
            # --------------------------------------------------------

            metadata = getattr(
                constraint,
                "metadata",
                None,
            )

            if isinstance(metadata, dict):
                if metadata.get("conversational"):
                    recency_level = metadata.get(
                        "recency_level"
                    )

                    if reference_time is not None:
                        age_days = max(
                            0.0,
                            (
                                reference_time - dt
                            ).total_seconds() / 86400.0,
                        )

                        if (
                            recency_level == "very_recent"
                            and age_days <= 2
                        ):
                            score += conv_boost
                            matched.append(
                                "very_recent"
                            )

                        elif (
                            recency_level == "recent"
                            and age_days <= 7
                        ):
                            score += conv_boost * 0.6
                            matched.append(
                                "recent"
                            )

                        elif (
                            recency_level == "historical"
                            and age_days > 30
                        ):
                            score += conv_boost * 0.6
                            matched.append(
                                "historical"
                            )

        return (
            min(1.0, score),
            matched,
        )

    # ================================================================
    # SCORING HELPERS
    # ================================================================

    @staticmethod
    def _boundary_score(
        dt: datetime,
        target: datetime,
    ) -> float:
        """Score proximity to a before/after boundary."""

        days = abs(
            (
                dt - target
            ).total_seconds()
        ) / 86400.0

        return 0.5 * max(
            0.0,
            1.0 - days / 30.0,
        )

    @staticmethod
    def _interval_score(
        dt: datetime,
        start: datetime,
        end: datetime,
    ) -> float:
        """Score position within a temporal interval."""

        duration = max(
            1.0,
            (
                end - start
            ).total_seconds() / 86400.0,
        )

        distance_from_start = (
            dt - start
        ).total_seconds() / 86400.0

        normalized = (
            distance_from_start / duration
        )

        center_distance = abs(
            normalized - 0.5
        )

        return max(
            0.0,
            1.0 - center_distance,
        )

    # ================================================================
    # REFERENCE TIME
    # ================================================================

    def _get_reference_time(
        self,
        payload: Dict[str, Any],
    ) -> Optional[datetime]:
        """Read the temporal anchor supplied by the caller.

        There is intentionally NO datetime.now() fallback.
        """

        value = (
            payload.get("reference_time")
            or payload.get("query_time")
            or payload.get("conversation_time")
        )

        if value is None:
            return None

        if isinstance(value, datetime):
            return self._normalize_datetime(value)

        if isinstance(value, str):
            try:
                return self._normalize_datetime(
                    datetime.fromisoformat(
                        value.replace("Z", "+00:00")
                    )
                )
            except ValueError:
                debug(
                    "[TemporalWorker] "
                    f"Invalid reference_time={value!r}"
                )

        return None

    def _parser_for(
        self,
        reference_time: Optional[datetime],
    ) -> TemporalParser:
        """Return the existing parser instance.

        The parser receives reference_time through parse(), not through
        its constructor.
        """

        return self.parser

    # ================================================================
    # DATETIME HELPERS
    # ================================================================

    @staticmethod
    def _normalize_datetime(
        value: datetime,
    ) -> datetime:
        if value.tzinfo is None:
            return value.replace(
                tzinfo=timezone.utc
            )

        return value.astimezone(
            timezone.utc
        )

    @classmethod
    def _parse_datetime(
        cls,
        value: Any,
    ) -> Optional[datetime]:

        if isinstance(value, datetime):
            return cls._normalize_datetime(value)

        if not isinstance(value, str):
            return None

        try:
            dt = datetime.fromisoformat(
                value.replace("Z", "+00:00")
            )
        except ValueError:
            return None

        return cls._normalize_datetime(dt)

    # ================================================================
    # SETTINGS / DIAGNOSTICS
    # ================================================================

    @staticmethod
    def _setting(
        name: str,
        default: float,
    ) -> float:
        value = getattr(
            settings,
            name,
            default,
        )

        try:
            value = float(value)
        except (TypeError, ValueError):
            return default

        if not math.isfinite(value):
            return default

        return value

    @staticmethod
    def _elapsed_ms(
        start_time: float,
    ) -> float:
        return (
            time.perf_counter() - start_time
        ) * 1000.0

    def _diagnostics(
        self,
        parsed: Dict[str, Any],
        constraints: List[TemporalConstraint],
        reference_time: Optional[datetime],
        *,
        elapsed_ms: float,
        shard_id: int,
        num_shards: int,
        source_limit: int,
        candidate_count: int,
        scored_count: int,
        analytics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:

        data = {
            "expressions": parsed.get(
                "expressions",
                [],
            ),
            "has_temporal_intent": bool(
                parsed.get(
                    "has_temporal_intent",
                    False,
                )
            ),
            "has_temporal_constraint": bool(
                constraints
            ),
            "constraint_count": len(
                constraints
            ),
            "constraints": [
                {
                    "relation": getattr(
                        constraint,
                        "relation",
                        "",
                    ),
                    "text": getattr(
                        constraint,
                        "text",
                        "",
                    ),
                    "start": (
                        constraint.start.isoformat()
                        if getattr(
                            constraint,
                            "start",
                            None,
                        )
                        else None
                    ),
                    "end": (
                        constraint.end.isoformat()
                        if getattr(
                            constraint,
                            "end",
                            None,
                        )
                        else None
                    ),
                }
                for constraint in constraints
            ],
            "reference_time": (
                reference_time.isoformat()
                if reference_time
                else None
            ),
            "source_limit": source_limit,
            "candidate_count": candidate_count,
            "scored_count": scored_count,
            "elapsed_ms": elapsed_ms,
            "shard_id": shard_id,
            "num_shards": num_shards,
        }

        if analytics is not None:
            data["analytics"] = analytics

        return data

    @staticmethod
    def _empty_result(
        *,
        query: str,
        elapsed_ms: float,
        shard_id: int,
        num_shards: int,
        diagnostics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:

        data = {
            "query": query,
            "candidate_count": 0,
            "scored_count": 0,
            "elapsed_ms": elapsed_ms,
            "shard_id": shard_id,
            "num_shards": num_shards,
        }

        if diagnostics:
            data.update(diagnostics)

        return {
            "source": "temporal",
            "active": False,
            "candidates": [],
            "count": 0,
            "diagnostics": data,
        }
