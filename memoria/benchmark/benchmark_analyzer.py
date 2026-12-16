"""
V4 benchmark result analyzer.

Reads benchmark JSON files only.
Does not execute queries or touch the memory system.

Supports both LongMemEval (session/turn metrics) and CUAD (chunk/paragraph
metrics). Detects which benchmark produced a run by inspecting the file
header and record metric shapes, then prints and exports the matching
metric set. Both benchmarks additionally report per-category breakdowns
(when the adapter records a `category` field) and aggregated source
diagnostics (per-worker timings, top-hit attribution, hydra state).
"""

import json
import sys
from pathlib import Path
from collections import Counter, defaultdict

from core.logger import info, error

try:  # Ranked-result support lives in a pure module (no heavy imports)
    from benchmark.ranking_analysis import (
        analyze_ranking, compare_ranking, format_ranking_failures, format_ranking_report, is_ranking_result,
    )
except ImportError:  # run as a script from inside benchmark/
    from ranking_analysis import (
        analyze_ranking, compare_ranking, format_ranking_failures, format_ranking_report, is_ranking_result,
    )

DEFAULT_RESULTS_DIR = "benchmark_output/results"
MMR_DISPLAY_LIMIT = 10


class BenchmarkAnalyzer:
    def __init__(self, filepath: str, questions_path: str = None, plugin_manager=None):
        self.filepath = Path(filepath)
        self.questions_path = Path(questions_path) if questions_path else None
        self.plugin_manager = plugin_manager
        self.data = None
        self.questions_data = None

    def load(self) -> bool:
        try:
            with open(self.filepath, "r", encoding="utf8") as f:
                self.data = json.load(f)

            if self.questions_path:
                if not self.questions_path.exists():
                    error(f"[Analyzer] Questions file not found: {self.questions_path}", category="benchmark")
                else:
                    with open(self.questions_path, "r", encoding="utf8") as qf:
                        qlist = json.load(qf)
                        self.questions_data = {}
                        for idx, q in enumerate(qlist):
                            qid = q.get("question_id", f"q_{idx}")
                            self.questions_data[qid] = q

            if "results" in self.data and "records" not in self.data:
                self._convert_results_to_records()

            if is_ranking_result(self.data):
                info(
                    f"[Analyzer] Loaded ranked-retrieval result with {len(self.data['per_query'])} queries from {self.filepath}",
                    category="benchmark",
                )
                return True

            info(
                f"[Analyzer] Loaded {len(self.records())} records from {self.filepath}",
                category="benchmark",
            )
            return True

        except FileNotFoundError:
            error(f"[Analyzer] File not found: {self.filepath}", category="benchmark")
        except json.JSONDecodeError as e:
            error(f"[Analyzer] Invalid JSON: {e}", category="benchmark")

        return False

    def records(self) -> list:
        return self.data.get("records", []) if self.data else []

    def _convert_results_to_records(self):
        results = self.data.get("results", [])
        if not results:
            return

        records = []
        for idx, entry in enumerate(results):
            qid = entry.get("question_id", f"q_{idx}")
            rank = entry.get("rank")
            retrieved = entry.get("retrieved", False)
            expected_rank = rank if retrieved else None

            expected_text = ""
            expected_ids = []
            category = entry.get("category", "unknown")
            if self.questions_data and qid in self.questions_data:
                q_info = self.questions_data[qid]
                expected_text = q_info.get("expected", "")
                expected_ids = q_info.get("expected_ids", [])
                category = (
                    q_info.get("question_type")
                    or q_info.get("category")
                    or category
                )

            candidates = []
            candidate_count = entry.get("candidate_count", 0)
            if expected_rank is not None and candidate_count > 0:
                candidates.append({
                    "rank": expected_rank,
                    "synthetic": True,
                    "text": "dummy",
                    "metadata": {},
                })

            records.append({
                "query": entry.get("question", entry.get("query", "")),
                "expected": expected_text,
                "expected_ids": expected_ids,
                "expected_rank": expected_rank,
                "retrieved": retrieved,
                "candidates": candidates,
                "candidate_count": candidate_count,
                "runtime_ms": entry.get("query_time", 0.0) * 1000,
                "diagnostics": {},
                "category": category,
            })

        self.data["records"] = records

    # ------------------------------------------------------------------
    # Main entry
    # ------------------------------------------------------------------

    @property
    def is_ranking_result(self) -> bool:
        return bool(self.data) and is_ranking_result(self.data)

    def _analyze_ranking(self) -> dict:
        analysis = analyze_ranking(self.data)
        for line in format_ranking_report(analysis):
            print(line)
        return {"total": analysis["total"], "summary": analysis["headline"], "metrics": analysis, "benchmark": "ranking"}

    def analyze(self, show_mmr_details: bool = False) -> dict:
        if self.is_ranking_result:
            return self._analyze_ranking()
        records = self.records()
        total = len(records)

        if not total:
            info("[Analyzer] No records to analyze", category="benchmark")
            return {"total": 0}

        if self.plugin_manager:
            try:
                self.plugin_manager.memoria_analysis_pre(records=records, context={})
            except Exception as e:
                error(f"[Plugin] analysis_pre error: {e}", category="benchmark")

        metrics = {
            "total": total,
            "retrieved": 0,
            "top1": 0,
            "top3": 0,
            "recall_counts": {1: 0, 3: 0, 5: 0, 10: 0},
            "rank_distribution": Counter(),
            "candidate_counts": [],
            "runtime": [],
            "component_totals": defaultdict(list),
            "top3_scores": [],
            "not_top3_scores": [],
            "final_scores": [],
            "mmr_changed": 0,
            "mmr_total": 0,
            "mmr_moves": [],
            "policy_names": Counter(),
            "finish_reasons": Counter(),
            "submitted_sources": Counter(),
            "completed_sources": Counter(),
            "pending_sources": Counter(),
            "failed_sources": Counter(),
            "source_combinations": Counter(),
            "retrieval_wait_times": [],
            "retrieval_times": [],
            "never_retrieved_records": [],
        }

        timing_keys = (
            "query_process_ms", "embedding_ms", "retrieval_ms",
            "faiss_ms", "database_ms", "ranking_ms",
            "response_ms", "feedback_ms", "formatting_ms",
            "total_query_ms", "retrieval_wait_ms",
        )

        for record in records:
            self._analyze_record(record, metrics, timing_keys, show_mmr_details)

        benchmark = self._detect_benchmark()

        self._print_analysis(metrics)

        if benchmark == "cuad":
            self._print_cuad_metrics()
        else:
            self._print_official_metrics()

        self._print_category_metrics(benchmark)

        source_totals, hydra_totals = self._collect_source_diagnostics()
        self._print_source_diagnostics(source_totals, hydra_totals)

        summary = self._build_summary(metrics)
        summary["benchmark"] = benchmark
        summary["category_metrics"] = self._build_category_summary(benchmark)
        summary["source_diagnostics"] = self._build_source_diagnostics_summary(
            source_totals, hydra_totals
        )

        if benchmark == "cuad":
            summary["cuad"] = self._build_cuad_summary()
            for key in (
                "recall@1", "recall@3", "recall@5", "recall@10",
                "accuracy", "top1_accuracy", "top3_accuracy",
            ):
                summary.pop(key, None)

        if self.plugin_manager:
            try:
                self.plugin_manager.memoria_analysis_post(
                    metrics=metrics,
                    summary=summary,
                )
            except Exception as e:
                error(f"[Plugin] analysis_post error: {e}", category="benchmark")

        return {"metrics": metrics, "summary": summary}

    # ------------------------------------------------------------------
    # Record aggregation (unchanged from original)
    # ------------------------------------------------------------------

    def _analyze_record(self, record, metrics, timing_keys, show_mmr_details):
        rank = record.get("expected_rank")

        if rank:
            metrics["retrieved"] += 1
            metrics["rank_distribution"][rank] += 1
            if rank == 1:
                metrics["top1"] += 1
            if rank <= 3:
                metrics["top3"] += 1
            for k in metrics["recall_counts"]:
                if rank <= k:
                    metrics["recall_counts"][k] += 1
        else:
            metrics["never_retrieved_records"].append(record)

        diagnostics = record.get("diagnostics", {})

        runtime = record.get("runtime_ms")
        if runtime is not None:
            metrics["runtime"].append(runtime)

        for key in timing_keys:
            value = diagnostics.get(key)
            if value is not None:
                metrics["component_totals"][key].append(float(value))

        retrieval = diagnostics.get("retrieval_ms")
        if retrieval is not None:
            metrics["retrieval_times"].append(float(retrieval))

        wait = diagnostics.get("retrieval_wait_ms")
        if wait is not None:
            metrics["retrieval_wait_times"].append(float(wait))

        policy = diagnostics.get("retrieval_policy")
        if policy:
            metrics["policy_names"][policy] += 1

        reason = diagnostics.get("retrieval_finish_reason")
        if reason:
            metrics["finish_reasons"][reason] += 1

        sources = {
            "submitted_sources": diagnostics.get("retrieval_submitted_sources", []),
            "completed_sources": diagnostics.get("retrieval_completed_sources", []),
            "pending_sources": diagnostics.get("retrieval_pending_sources", []),
            "failed_sources": diagnostics.get("retrieval_failed_sources", []),
        }
        for key, values in sources.items():
            for source in values:
                metrics[key][source] += 1

        submitted = sources["submitted_sources"]
        if submitted:
            metrics["source_combinations"][tuple(sorted(submitted))] += 1

        candidates = record.get("candidates", [])
        metrics["candidate_counts"].append(
            record.get("candidate_count", len(candidates))
        )

        if candidates:
            best = candidates[0]
            if not best.get("synthetic", False):
                metrics["final_scores"].append(best.get("final_score", 0))
                score = best.get("score", 0)
                if rank and rank <= 3:
                    metrics["top3_scores"].append(score)
                else:
                    metrics["not_top3_scores"].append(score)

        before = diagnostics.get("before_mmr", [])
        after = diagnostics.get("after_mmr", [])
        if before and after:
            metrics["mmr_total"] += 1
            if diagnostics.get("mmr_changed", False):
                metrics["mmr_changed"] += 1
            metrics["mmr_moves"].append(diagnostics.get("mmr_moves", 0))
            if show_mmr_details:
                self._print_mmr_details(record, before, after)

    @staticmethod
    def _avg(metrics, key):
        values = metrics["component_totals"].get(key, [])
        return sum(values) / len(values) if values else None

    @staticmethod
    def _pct(value, total):
        return value / max(total, 1) * 100

    # ------------------------------------------------------------------
    # Generic analysis print
    # ------------------------------------------------------------------

    def _print_analysis(self, metrics):
        total = metrics["total"]
        retrieved = metrics["retrieved"]

        print("\n" + "=" * 60)
        print("[BENCHMARK ANALYSIS]")
        print("=" * 60)

        print(f"\nQuestions: {total}")
        print(f"Failed:    {total - retrieved}")
        print(f"\nRetrieved: {retrieved} ({self._pct(retrieved, total):.2f}%)")
        print(f"Top 1:     {metrics['top1']} ({self._pct(metrics['top1'], total):.2f}%)")
        print(f"Top 3:     {metrics['top3']} ({self._pct(metrics['top3'], total):.2f}%)")

        if metrics["top3_scores"]:
            print(
                f"Top3 avg final score: "
                f"{sum(metrics['top3_scores']) / len(metrics['top3_scores']):.4f}"
            )

        print("\n[FINAL SCORE]")
        scores = metrics["final_scores"]
        if scores:
            print(f"Average: {sum(scores) / len(scores):.4f}")
            print(f"Max:     {max(scores):.4f}")
            print(f"Min:     {min(scores):.4f}")
        else:
            print("Average: N/A")

        print("\n[RANK DISTRIBUTION]")
        for rank, count in sorted(metrics["rank_distribution"].items()):
            print(f"Rank {rank}: {count}")

        print("\n[RANK BUCKETS]")
        buckets = {"1": 0, "2-3": 0, "4-5": 0, "6-10": 0, "11+": 0}
        for rank, count in metrics["rank_distribution"].items():
            if rank == 1:
                buckets["1"] += count
            elif rank <= 3:
                buckets["2-3"] += count
            elif rank <= 5:
                buckets["4-5"] += count
            elif rank <= 10:
                buckets["6-10"] += count
            else:
                buckets["11+"] += count
        for name, count in buckets.items():
            print(f"{name}: {count} ({self._pct(count, retrieved):.2f}%)")

        print("\n[SCORE ANALYSIS]")
        candidates = metrics["candidate_counts"]
        avg_candidates = sum(candidates) / max(len(candidates), 1)
        print(f"Average Candidates Returned: {avg_candidates:.2f}")
        if metrics["top3_scores"]:
            scores = metrics["top3_scores"]
            print(f"Successful avg score: {sum(scores) / len(scores):.4f}")
        if metrics["not_top3_scores"]:
            scores = metrics["not_top3_scores"]
            print(f"Non-top3 avg score: {sum(scores) / len(scores):.4f}")

        print("\n[TIMING]")
        timing_order = (
            "query_process_ms", "embedding_ms", "retrieval_ms",
            "retrieval_wait_ms", "database_ms", "ranking_ms",
            "response_ms", "feedback_ms", "formatting_ms",
            "faiss_ms", "total_query_ms",
        )
        for key in timing_order:
            value = self._avg(metrics, key)
            if value is not None:
                print(f"{key}: {value:.3f} ms")

        self._print_timing_accounting(metrics)
        self._print_retrieval_diagnostics(metrics)

        print("\n[MMR ANALYSIS]")
        mmr_total = metrics["mmr_total"]
        mmr_changed = metrics["mmr_changed"]
        print(f"MMR tracked: {mmr_total}")
        print(f"MMR reordered: {mmr_changed} ({self._pct(mmr_changed, mmr_total):.2f}%)")
        if metrics["mmr_moves"]:
            moves = metrics["mmr_moves"]
            print(f"Average MMR moves: {sum(moves) / len(moves):.2f}")

        print("\n[RECALL@K]")
        for k, count in metrics["recall_counts"].items():
            print(f"Recall@{k}: {count} ({self._pct(count, total):.2f}%)")

        print("\n" + "=" * 60)

    def _print_timing_accounting(self, metrics):
        total = self._avg(metrics, "total_query_ms")
        if total is None:
            return

        keys = (
            "query_process_ms",
            "embedding_ms",
            "retrieval_ms",
            "ranking_ms",
            "response_ms",
            "feedback_ms",
        )
        values = {key: self._avg(metrics, key) or 0.0 for key in keys}
        accounted = sum(values.values())
        unaccounted = total - accounted

        print("\n[TIMING ACCOUNTING]")
        labels = {
            "query_process_ms": "Query processing",
            "embedding_ms": "Embedding",
            "retrieval_ms": "Retrieval",
            "ranking_ms": "Ranking",
            "response_ms": "Response",
            "feedback_ms": "Feedback",
        }
        for key in keys:
            print(f"{labels[key] + ':':18} {values[key]:.3f} ms")
        print(f"{'Accounted:':18} {accounted:.3f} ms")
        print(f"{'Total:':18} {total:.3f} ms")
        print(f"{'Unaccounted:':18} {unaccounted:.3f} ms")
        print(f"{'Unaccounted %:':18} {unaccounted / total * 100:.2f}%")

    def _print_retrieval_diagnostics(self, metrics):
        print("\n[V4 RETRIEVAL POLICY]")
        if metrics["policy_names"]:
            print("Policies:")
            for name, count in metrics["policy_names"].most_common():
                print(f"  {name}: {count}")
        if metrics["finish_reasons"]:
            print("\nFinish reasons:")
            for reason, count in metrics["finish_reasons"].most_common():
                print(f"  {reason}: {count}")

        print("\n[RETRIEVAL SOURCES]")
        labels = (
            ("submitted_sources", "Submitted"),
            ("completed_sources", "Completed"),
            ("pending_sources", "Pending"),
            ("failed_sources", "Failed"),
        )
        for key, label in labels:
            if metrics[key]:
                print(f"{label}:")
                for source, count in metrics[key].most_common():
                    print(f"  {source}: {count}")

        if metrics["source_combinations"]:
            print("\nSubmitted source combinations:")
            for sources, count in metrics["source_combinations"].most_common():
                print(f"  {'+'.join(sources)}: {count}")

        waits = metrics["retrieval_wait_times"]
        if waits:
            print("\n[SCHEDULER WAIT]")
            print(f"Average: {sum(waits) / len(waits):.3f} ms")
            print(f"Max:     {max(waits):.3f} ms")
            print(f"Min:     {min(waits):.3f} ms")

    def _print_mmr_details(self, record, before, after):
        print(f"\nQuery: {record.get('query', '')[:80]}")
        print("[MMR BEFORE]")
        for mem_id in before[:MMR_DISPLAY_LIMIT]:
            print(f"  {mem_id}")
        print("[MMR AFTER]")
        for mem_id in after[:MMR_DISPLAY_LIMIT]:
            print(f"  {mem_id}")
        print("-" * 40)

    # ------------------------------------------------------------------
    # Benchmark detection
    # ------------------------------------------------------------------

    def _detect_benchmark(self) -> str:
        if not self.data:
            return "unknown"
        if is_ranking_result(self.data):
            return "ranking"
        header = str(self.data.get("benchmark", "")).lower()
        if "cuad" in header:
            return "cuad"
        if "longmemeval" in header or "long_mem_eval" in header:
            return "longmemeval"
        for rec in self.records():
            m = rec.get("metrics")
            if isinstance(m, dict):
                if "chunk" in m:
                    return "cuad"
                if "session" in m:
                    return "longmemeval"
        return "unknown"

    # ------------------------------------------------------------------
    # LongMemEval session/turn metrics
    # ------------------------------------------------------------------

    def _print_official_metrics(self):
        records = self.records()
        if not records:
            return
        has_metrics = any("metrics" in rec for rec in records)
        if not has_metrics:
            return

        print("\n[OFFICIAL SESSION/TURN METRICS]")

        k_values = (1, 3, 5, 10, 30, 50)
        session_recall_any = {k: 0 for k in k_values}
        session_recall_all = {k: 0 for k in k_values}
        session_ndcg_any = {k: 0.0 for k in k_values}
        turn_recall_any = {k: 0 for k in k_values}
        turn_recall_all = {k: 0 for k in k_values}
        turn_ndcg_any = {k: 0.0 for k in k_values}
        evaluable_count = 0

        for rec in records:
            if rec.get("abstention", False):
                continue
            metrics = rec.get("metrics") or {}
            if not metrics:
                continue
            evaluable_count += 1
            sess = metrics.get("session", {})
            turn = metrics.get("turn", {})
            for k in k_values:
                session_recall_any[k] += 1 if (
                    sess.get("recall_any", {}).get(k, False)
                    or sess.get("recall_any", {}).get(str(k), False)
                ) else 0
                session_recall_all[k] += 1 if (
                    sess.get("recall_all", {}).get(k, False)
                    or sess.get("recall_all", {}).get(str(k), False)
                ) else 0
                session_ndcg_any[k] += (
                    sess.get("ndcg_any", {}).get(k, 0.0)
                    or sess.get("ndcg_any", {}).get(str(k), 0.0)
                    or 0.0
                )
                turn_recall_any[k] += 1 if (
                    turn.get("recall_any", {}).get(k, False)
                    or turn.get("recall_any", {}).get(str(k), False)
                ) else 0
                turn_recall_all[k] += 1 if (
                    turn.get("recall_all", {}).get(k, False)
                    or turn.get("recall_all", {}).get(str(k), False)
                ) else 0
                turn_ndcg_any[k] += (
                    turn.get("ndcg_any", {}).get(k, 0.0)
                    or turn.get("ndcg_any", {}).get(str(k), 0.0)
                    or 0.0
                )

        if evaluable_count == 0:
            print("  No evaluable records found.")
            return

        print(f"  Evaluable questions: {evaluable_count}")
        print("\n  SESSION-LEVEL:")
        for k in k_values:
            print(
                f"    K={k:>2}: recall_any={session_recall_any[k]/evaluable_count*100:>5.1f}%  "
                f"recall_all={session_recall_all[k]/evaluable_count*100:>5.1f}%  "
                f"ndcg_any={session_ndcg_any[k]/evaluable_count:.4f}"
            )
        print("\n  TURN-LEVEL:")
        for k in k_values:
            print(
                f"    K={k:>2}: recall_any={turn_recall_any[k]/evaluable_count*100:>5.1f}%  "
                f"recall_all={turn_recall_all[k]/evaluable_count*100:>5.1f}%  "
                f"ndcg_any={turn_ndcg_any[k]/evaluable_count:.4f}"
            )

    # ------------------------------------------------------------------
    # CUAD chunk/paragraph metrics
    # ------------------------------------------------------------------

    def _print_cuad_metrics(self):
        records = self.records()
        if not records:
            return
        has_metrics = any(
            isinstance(rec.get("metrics"), dict)
            for rec in records
            if not rec.get("abstention")
        )
        if not has_metrics and not (self.data or {}).get("aggregate_metrics"):
            return

        print("\n[CUAD METRICS]")

        aggregate = (self.data or {}).get("aggregate_metrics") or {}
        atticus = (self.data or {}).get("atticus_official_compatible_metrics") or {}

        if aggregate:
            chunk = aggregate.get("chunk") or {}
            paragraph = aggregate.get("paragraph") or {}
            span_complete = aggregate.get("answer_span_complete_at_k") or {}
            k_order = ("1", "3", "5", "10", "20", "30", "50")

            def _fmt(v):
                return "  n/a " if v is None else f"{float(v):.4f}"

            print("\n  CHUNK-LEVEL:")
            hit = chunk.get("hit_at_k") or {}
            recall = chunk.get("recall_at_k") or {}
            for k in k_order:
                if k in hit or k in recall:
                    print(
                        f"    K={int(k):>2}: hit={_fmt(hit.get(k))}  recall={_fmt(recall.get(k))}"
                    )
            if chunk.get("mrr") is not None:
                print(f"    MRR: {_fmt(chunk['mrr'])}")

            print("\n  PARAGRAPH-LEVEL:")
            p_hit = paragraph.get("hit_at_k") or {}
            p_ndcg = paragraph.get("ndcg_at_k") or {}
            for k in k_order:
                if k in p_hit or k in p_ndcg:
                    print(
                        f"    K={int(k):>2}: hit={_fmt(p_hit.get(k))}  ndcg={_fmt(p_ndcg.get(k))}"
                    )
            if paragraph.get("mrr") is not None:
                print(f"    MRR: {_fmt(paragraph['mrr'])}")

            if span_complete:
                print("\n  ANSWER-SPAN COMPLETE@K:")
                for k in k_order:
                    if k in span_complete:
                        print(f"    K={int(k):>2}: {_fmt(span_complete[k])}")

        if atticus:
            print("\n  ATTICUS-COMPATIBLE:")
            print(f"    AUPR:            {atticus.get('aupr', 0.0):.4f}")
            print(f"    Precision@80% R: {atticus.get('prec_at_80_recall', 0.0):.4f}")
            print(f"    Precision@90% R: {atticus.get('prec_at_90_recall', 0.0):.4f}")
            print(f"    Scoring:         {atticus.get('scoring', 'n/a')}")

        if not aggregate:
            evaluable = 0
            chunk_hits = defaultdict(int)
            chunk_recalls = defaultdict(float)
            paragraph_hits = defaultdict(int)
            paragraph_ndcgs = defaultdict(float)
            span_totals = defaultdict(int)
            for rec in records:
                if rec.get("abstention") or rec.get("is_impossible"):
                    continue
                m = rec.get("metrics")
                if not isinstance(m, dict):
                    continue
                evaluable += 1
                cm = m.get("chunk") or {}
                pm = m.get("paragraph") or {}
                for k, v in (cm.get("hit_at_k") or {}).items():
                    if v:
                        chunk_hits[k] += 1
                for k, v in (cm.get("recall_at_k") or {}).items():
                    chunk_recalls[k] += float(v or 0.0)
                for k, v in (pm.get("hit_at_k") or {}).items():
                    if v:
                        paragraph_hits[k] += 1
                for k, v in (pm.get("ndcg_at_k") or {}).items():
                    paragraph_ndcgs[k] += float(v or 0.0)
                for k, v in (m.get("answer_span_complete_at_k") or {}).items():
                    if v:
                        span_totals[k] += 1
            if evaluable:
                print(f"\n  (recomputed from records; evaluable={evaluable})")
                print("  CHUNK-LEVEL:")
                for k in sorted(chunk_hits, key=lambda x: int(x)):
                    print(
                        f"    K={int(k):>2}: hit={chunk_hits[k]/evaluable:.4f}  "
                        f"recall={chunk_recalls[k]/evaluable:.4f}"
                    )
                print("  PARAGRAPH-LEVEL:")
                for k in sorted(paragraph_hits, key=lambda x: int(x)):
                    print(
                        f"    K={int(k):>2}: hit={paragraph_hits[k]/evaluable:.4f}  "
                        f"ndcg={paragraph_ndcgs[k]/evaluable:.4f}"
                    )

    def _build_cuad_summary(self) -> dict:
        aggregate = (self.data or {}).get("aggregate_metrics") or {}
        atticus = (self.data or {}).get("atticus_official_compatible_metrics") or {}
        chunk = aggregate.get("chunk") or {}
        paragraph = aggregate.get("paragraph") or {}
        span_complete = aggregate.get("answer_span_complete_at_k") or {}

        def _pick(mapping, key):
            if not isinstance(mapping, dict):
                return None
            v = mapping.get(key)
            if v is None:
                return None
            try:
                return round(float(v), 4)
            except (TypeError, ValueError):
                return None

        k_order = ("1", "3", "5", "10", "20", "30", "50")

        def _pick_k(mapping):
            return {k: _pick(mapping, k) for k in k_order}

        return {
            "chunk_hit_at_k": _pick_k(chunk.get("hit_at_k")),
            "chunk_recall_at_k": _pick_k(chunk.get("recall_at_k")),
            "chunk_mrr": _pick(chunk, "mrr"),
            "paragraph_hit_at_k": _pick_k(paragraph.get("hit_at_k")),
            "paragraph_ndcg_at_k": _pick_k(paragraph.get("ndcg_at_k")),
            "paragraph_mrr": _pick(paragraph, "mrr"),
            "answer_span_complete_at_k": _pick_k(span_complete),
            "atticus": {
                "aupr": round(atticus.get("aupr", 0.0), 4) if atticus else None,
                "prec_at_80_recall": round(atticus.get("prec_at_80_recall", 0.0), 4) if atticus else None,
                "prec_at_90_recall": round(atticus.get("prec_at_90_recall", 0.0), 4) if atticus else None,
                "scoring": atticus.get("scoring") if atticus else None,
            },
        }

    # ------------------------------------------------------------------
    # Per-category metrics
    # ------------------------------------------------------------------

    def _print_category_metrics(self, benchmark: str):
        """Print session/turn (LongMemEval) or chunk/paragraph (CUAD) per category."""
        records = self.records()
        if not records:
            return

        # Bucket evaluable records by category.
        buckets: dict[str, list] = defaultdict(list)
        for rec in records:
            if rec.get("abstention"):
                continue
            if not isinstance(rec.get("metrics"), dict):
                continue
            category = str(rec.get("category") or "unknown")
            buckets[category].append(rec)

        if not buckets:
            return

        print("\n[PER-CATEGORY METRICS]")

        if benchmark == "cuad":
            self._print_category_cuad(buckets)
        else:
            self._print_category_longmemeval(buckets)

    def _print_category_longmemeval(self, buckets: dict):
        k_values = (1, 3, 5, 10, 30, 50)
        # Per category, accumulate session and turn metrics at every K.
        headers = ["category", "n"]
        for level in ("session", "turn"):
            for metric in ("R@1", "R@3", "R@5", "R@10", "NDCG@10"):
                headers.append(f"{level}_{metric}")

        rows = []
        for category in sorted(buckets):
            recs = buckets[category]
            n = len(recs)
            s_r1 = s_r3 = s_r5 = s_r10 = 0
            t_r1 = t_r3 = t_r5 = t_r10 = 0
            s_ndcg10 = 0.0
            t_ndcg10 = 0.0
            for rec in recs:
                m = rec["metrics"]
                sess = m.get("session", {})
                turn = m.get("turn", {})
                s_r1 += 1 if (sess.get("recall_any", {}).get(1) or sess.get("recall_any", {}).get("1")) else 0
                s_r3 += 1 if (sess.get("recall_any", {}).get(3) or sess.get("recall_any", {}).get("3")) else 0
                s_r5 += 1 if (sess.get("recall_any", {}).get(5) or sess.get("recall_any", {}).get("5")) else 0
                s_r10 += 1 if (sess.get("recall_any", {}).get(10) or sess.get("recall_any", {}).get("10")) else 0
                t_r1 += 1 if (turn.get("recall_any", {}).get(1) or turn.get("recall_any", {}).get("1")) else 0
                t_r3 += 1 if (turn.get("recall_any", {}).get(3) or turn.get("recall_any", {}).get("3")) else 0
                t_r5 += 1 if (turn.get("recall_any", {}).get(5) or turn.get("recall_any", {}).get("5")) else 0
                t_r10 += 1 if (turn.get("recall_any", {}).get(10) or turn.get("recall_any", {}).get("10")) else 0
                s_ndcg10 += (sess.get("ndcg_any", {}).get(10) or sess.get("ndcg_any", {}).get("10") or 0.0)
                t_ndcg10 += (turn.get("ndcg_any", {}).get(10) or turn.get("ndcg_any", {}).get("10") or 0.0)

            def _pct(v):
                return f"{v/n*100:5.1f}%"

            rows.append((
                category,
                n,
                _pct(s_r1), _pct(s_r3), _pct(s_r5), _pct(s_r10), f"{s_ndcg10/n:5.3f}",
                _pct(t_r1), _pct(t_r3), _pct(t_r5), _pct(t_r10), f"{t_ndcg10/n:5.3f}",
            ))

        if not rows:
            return

        print(
            f"  {'category':<28}{'n':>5}  "
            f"{'S@1':>6}{'S@3':>6}{'S@5':>6}{'S@10':>7}{'SN10':>7}  "
            f"{'T@1':>6}{'T@3':>6}{'T@5':>6}{'T@10':>7}{'TN10':>7}"
        )
        for row in rows:
            category, n, *rest = row
            print(
                f"  {category[:28]:<28}{n:>5}  "
                f"{rest[0]:>6}{rest[1]:>6}{rest[2]:>6}{rest[3]:>7}{rest[4]:>7}  "
                f"{rest[5]:>6}{rest[6]:>6}{rest[7]:>6}{rest[8]:>7}{rest[9]:>7}"
            )

    def _print_category_cuad(self, buckets: dict):
        k_values = ("1", "3", "5", "10", "20", "30", "50")
        rows = []
        for category in sorted(buckets):
            recs = buckets[category]
            n = len(recs)
            chunk_hit = defaultdict(int)
            chunk_recall = defaultdict(float)
            paragraph_hit = defaultdict(int)
            span_complete = defaultdict(int)
            for rec in recs:
                m = rec["metrics"]
                cm = m.get("chunk") or {}
                pm = m.get("paragraph") or {}
                sc = m.get("answer_span_complete_at_k") or {}
                for k, v in (cm.get("hit_at_k") or {}).items():
                    if v:
                        chunk_hit[k] += 1
                for k, v in (cm.get("recall_at_k") or {}).items():
                    chunk_recall[k] += float(v or 0.0)
                for k, v in (pm.get("hit_at_k") or {}).items():
                    if v:
                        paragraph_hit[k] += 1
                for k, v in sc.items():
                    if v:
                        span_complete[k] += 1
            rows.append((category, n, chunk_hit, chunk_recall, paragraph_hit, span_complete))

        if not rows:
            return

        print(
            f"  {'category':<32}{'n':>5}  "
            f"{'CH@1':>7}{'CH@5':>7}{'CH@10':>8}{'CR@10':>8}{'PH@10':>8}{'SC@10':>8}"
        )
        for category, n, chunk_hit, chunk_recall, paragraph_hit, span_complete in rows:
            ch1 = chunk_hit.get("1", 0) / n * 100
            ch5 = chunk_hit.get("5", 0) / n * 100
            ch10 = chunk_hit.get("10", 0) / n * 100
            cr10 = chunk_recall.get("10", 0.0) / n
            ph10 = paragraph_hit.get("10", 0) / n * 100
            sc10 = span_complete.get("10", 0) / n * 100
            print(
                f"  {category[:32]:<32}{n:>5}  "
                f"{ch1:>6.1f}%{ch5:>6.1f}%{ch10:>7.1f}%{cr10:>8.3f}{ph10:>7.1f}%{sc10:>7.1f}%"
            )

    def _build_category_summary(self, benchmark: str) -> dict:
        """Serialize the per-category aggregation for export."""
        records = self.records()
        buckets: dict[str, list] = defaultdict(list)
        for rec in records:
            if rec.get("abstention"):
                continue
            if not isinstance(rec.get("metrics"), dict):
                continue
            category = str(rec.get("category") or "unknown")
            buckets[category].append(rec)

        if not buckets:
            return {}

        if benchmark == "cuad":
            return self._build_category_summary_cuad(buckets)
        return self._build_category_summary_longmemeval(buckets)

    def _build_category_summary_longmemeval(self, buckets: dict) -> dict:
        out = {}
        for category, recs in buckets.items():
            n = len(recs)
            if n == 0:
                continue
            s_any = {1: 0, 3: 0, 5: 0, 10: 0, 30: 0, 50: 0}
            t_any = {1: 0, 3: 0, 5: 0, 10: 0, 30: 0, 50: 0}
            s_ndcg = {1: 0.0, 3: 0.0, 5: 0.0, 10: 0.0, 30: 0.0, 50: 0.0}
            t_ndcg = {1: 0.0, 3: 0.0, 5: 0.0, 10: 0.0, 30: 0.0, 50: 0.0}
            for rec in recs:
                m = rec["metrics"]
                sess = m.get("session", {})
                turn = m.get("turn", {})
                for k in s_any:
                    val = sess.get("recall_any", {}).get(k)
                    if val is None:
                        val = sess.get("recall_any", {}).get(str(k))
                    if val:
                        s_any[k] += 1
                    val = turn.get("recall_any", {}).get(k)
                    if val is None:
                        val = turn.get("recall_any", {}).get(str(k))
                    if val:
                        t_any[k] += 1
                    s_ndcg[k] += (
                        sess.get("ndcg_any", {}).get(k)
                        or sess.get("ndcg_any", {}).get(str(k))
                        or 0.0
                    )
                    t_ndcg[k] += (
                        turn.get("ndcg_any", {}).get(k)
                        or turn.get("ndcg_any", {}).get(str(k))
                        or 0.0
                    )
            out[category] = {
                "n": n,
                "session_recall_any": {str(k): round(s_any[k]/n, 4) for k in s_any},
                "session_ndcg_any": {str(k): round(s_ndcg[k]/n, 4) for k in s_ndcg},
                "turn_recall_any": {str(k): round(t_any[k]/n, 4) for k in t_any},
                "turn_ndcg_any": {str(k): round(t_ndcg[k]/n, 4) for k in t_ndcg},
            }
        return out

    def _build_category_summary_cuad(self, buckets: dict) -> dict:
        out = {}
        k_order = ("1", "3", "5", "10", "20", "30", "50")
        for category, recs in buckets.items():
            n = len(recs)
            if n == 0:
                continue
            chunk_hit = {k: 0 for k in k_order}
            chunk_recall = {k: 0.0 for k in k_order}
            paragraph_hit = {k: 0 for k in k_order}
            paragraph_ndcg = {k: 0.0 for k in k_order}
            span_complete = {k: 0 for k in k_order}
            for rec in recs:
                m = rec["metrics"]
                cm = m.get("chunk") or {}
                pm = m.get("paragraph") or {}
                sc = m.get("answer_span_complete_at_k") or {}
                for k in k_order:
                    if cm.get("hit_at_k", {}).get(k):
                        chunk_hit[k] += 1
                    chunk_recall[k] += float(cm.get("recall_at_k", {}).get(k) or 0.0)
                    if pm.get("hit_at_k", {}).get(k):
                        paragraph_hit[k] += 1
                    paragraph_ndcg[k] += float(pm.get("ndcg_at_k", {}).get(k) or 0.0)
                    if sc.get(k):
                        span_complete[k] += 1
            out[category] = {
                "n": n,
                "chunk_hit_at_k": {k: round(chunk_hit[k]/n, 4) for k in k_order},
                "chunk_recall_at_k": {k: round(chunk_recall[k]/n, 4) for k in k_order},
                "paragraph_hit_at_k": {k: round(paragraph_hit[k]/n, 4) for k in k_order},
                "paragraph_ndcg_at_k": {k: round(paragraph_ndcg[k]/n, 4) for k in k_order},
                "answer_span_complete_at_k": {k: round(span_complete[k]/n, 4) for k in k_order},
            }
        return out

    # ------------------------------------------------------------------
    # Source diagnostics
    # ------------------------------------------------------------------

    def _collect_source_diagnostics(self):
        records = self.records()

        totals = {
            "records_with_diagnostics": 0,
            "records_without_diagnostics": 0,
            "worker_tasks": Counter(),
            "worker_execution_ms": defaultdict(list),
            "worker_wall_ms": defaultdict(list),
            "worker_queue_ms": defaultdict(list),
            "worker_failed": Counter(),
            "candidates_per_source": defaultdict(list),
            "top_hit_source": Counter(),
            "fuser_used": Counter(),
        }
        hydra = {
            "records": 0,
            "graph_active": 0,
            "graph_inactive_reasons": Counter(),
            "second_pass_applied": 0,
            "second_pass_moved": [],
            "second_pass_dropped": [],
            "dense_share": [],
            "sparse_share": [],
            "graph_share": [],
            "source_counts": defaultdict(list),
            "parallel": Counter(),
        }

        for rec in records:
            if rec.get("abstention"):
                continue
            diag = rec.get("diagnostics") or {}
            sd = diag.get("source_diagnostics")
            if not sd:
                totals["records_without_diagnostics"] += 1
                continue
            totals["records_with_diagnostics"] += 1

            timings = sd.get("timings_ms") or {}
            for source, info in timings.items():
                if not isinstance(info, dict):
                    continue
                totals["worker_tasks"][source] += int(info.get("tasks", 0) or 0)
                for field, bucket in (
                    ("execution_ms", "worker_execution_ms"),
                    ("wall_ms", "worker_wall_ms"),
                    ("queue_ms", "worker_queue_ms"),
                ):
                    if info.get(field) is not None:
                        try:
                            totals[bucket][source].append(float(info[field]))
                        except (TypeError, ValueError):
                            pass
                if info.get("failed"):
                    totals["worker_failed"][source] += int(info["failed"])

            cps = sd.get("candidates_per_source") or {}
            for source, count in cps.items():
                totals["candidates_per_source"][source].append(int(count or 0))

            if sd.get("fuser_used"):
                totals["fuser_used"][sd["fuser_used"]] += 1

            candidates = rec.get("candidates") or []
            if candidates:
                cd = (candidates[0] or {}).get("diagnostics") or {}
                sources = cd.get("retrieval_sources") or []
                if sources:
                    top = sources[0] if isinstance(sources, (list, tuple)) else sources
                    totals["top_hit_source"][str(top)] += 1
                        # Hydra diagnostics live at source_diagnostics["hydra"] (top level).
            # Fall back to worker_diagnostics["hydra"] for forward compat.
            hd = sd.get("hydra")
            if not hd:
                wd = sd.get("worker_diagnostics") or {}
                hd = wd.get("hydra")
            if not hd:
                continue
            hydra["records"] += 1
            if hd.get("parallel") is not None:
                hydra["parallel"][bool(hd["parallel"])] += 1
            if hd.get("graph_active"):
                hydra["graph_active"] += 1
            else:
                reason = hd.get("graph_reason") or "unknown"
                hydra["graph_inactive_reasons"][reason] += 1
            sp = hd.get("second_pass") or {}
            if sp.get("applied"):
                hydra["second_pass_applied"] += 1
                if sp.get("moved") is not None:
                    hydra["second_pass_moved"].append(int(sp["moved"]))
                if sp.get("dropped") is not None:
                    hydra["second_pass_dropped"].append(int(sp["dropped"]))
            share = hd.get("contribution_share_top_n") or {}
            for key in ("dense", "sparse", "graph"):
                if share.get(key) is not None:
                    hydra[f"{key}_share"].append(float(share[key]))
            sc = hd.get("source_counts") or {}
            for source, count in sc.items():
                hydra["source_counts"][source].append(int(count or 0))

        return totals, hydra

    def _print_source_diagnostics(self, totals, hydra):
        print("\n[SOURCE DIAGNOSTICS]")
        with_d = totals["records_with_diagnostics"]
        without_d = totals["records_without_diagnostics"]
        if with_d == 0:
            print(f"  No records carry source_diagnostics ({without_d} without).")
            return
        print(f"  Records with diagnostics:    {with_d}")
        print(f"  Records without diagnostics: {without_d}")

        if totals["fuser_used"]:
            print("\n  Fuser used:")
            for name, count in totals["fuser_used"].most_common():
                print(f"    {name:<12}{count:>6}")

        if totals["worker_tasks"]:
            def _avg(vals):
                return (sum(vals) / len(vals)) if vals else 0.0
            print("\n  Per-source task activity:")
            print(
                f"    {'source':<12}{'tasks':>8}{'avg_exec':>10}"
                f"{'avg_wall':>10}{'avg_queue':>11}{'failed':>8}"
            )
            for source in sorted(totals["worker_tasks"]):
                tasks = totals["worker_tasks"][source]
                avg_exec = _avg(totals["worker_execution_ms"].get(source, []))
                avg_wall = _avg(totals["worker_wall_ms"].get(source, []))
                avg_queue = _avg(totals["worker_queue_ms"].get(source, []))
                failed = totals["worker_failed"][source]
                print(
                    f"    {source:<12}{tasks:>8}{avg_exec:>10.2f}"
                    f"{avg_wall:>10.2f}{avg_queue:>11.2f}{failed:>8}"
                )

        if totals["candidates_per_source"]:
            print("\n  Candidates per source (mean):")
            for source in sorted(totals["candidates_per_source"]):
                vals = totals["candidates_per_source"][source]
                avg = sum(vals) / len(vals) if vals else 0.0
                print(f"    {source:<12}{avg:>8.1f}")

        if totals["top_hit_source"]:
            total_top = sum(totals["top_hit_source"].values())
            print("\n  Top-hit source attribution:")
            for source, count in totals["top_hit_source"].most_common():
                pct = (count / total_top * 100.0) if total_top else 0.0
                print(f"    {source:<12}{count:>6}  ({pct:5.1f}%)")

        if hydra["records"]:
            n = hydra["records"]
            print(f"\n  Hydra ({n} records):")
            if hydra["parallel"]:
                par = hydra["parallel"].get(True, 0)
                ser = hydra["parallel"].get(False, 0)
                print(f"    execution:           parallel={par}, serial={ser}")
            ga = hydra["graph_active"]
            print(f"    graph_active:        {ga:>4}  ({ga/n*100:5.1f}%)")
            for reason, count in hydra["graph_inactive_reasons"].most_common():
                print(f"      inactive: {reason}: {count}")
            sp = hydra["second_pass_applied"]
            print(f"    second_pass applied: {sp:>4}  ({sp/n*100:5.1f}%)")
            if hydra["second_pass_moved"]:
                avg_moved = sum(hydra["second_pass_moved"]) / len(hydra["second_pass_moved"])
                print(f"    second_pass moved:   avg {avg_moved:5.2f} candidates")
            if hydra["second_pass_dropped"]:
                avg_drop = sum(hydra["second_pass_dropped"]) / len(hydra["second_pass_dropped"])
                print(f"    second_pass dropped: avg {avg_drop:5.2f} candidates")
            print("    contribution share (top-N):")
            for key in ("dense", "sparse", "graph"):
                vals = hydra[f"{key}_share"]
                if vals:
                    avg = sum(vals) / len(vals)
                    print(f"      {key:<8}{avg:.4f}")
            if hydra["source_counts"]:
                print("    candidate counts (mean):")
                for source in sorted(hydra["source_counts"]):
                    vals = hydra["source_counts"][source]
                    avg = sum(vals) / len(vals) if vals else 0.0
                    print(f"      {source:<8}{avg:>8.1f}")

    def _build_source_diagnostics_summary(self, totals, hydra) -> dict:
        def _mean(vals):
            return round(sum(vals) / len(vals), 3) if vals else None

        summary = {
            "records_with_diagnostics": totals["records_with_diagnostics"],
            "records_without_diagnostics": totals["records_without_diagnostics"],
            "fuser_used": dict(totals["fuser_used"]),
            "worker_tasks": dict(totals["worker_tasks"]),
            "worker_failed": dict(totals["worker_failed"]),
            "worker_avg_execution_ms": {
                source: _mean(vals)
                for source, vals in totals["worker_execution_ms"].items()
            },
            "worker_avg_wall_ms": {
                source: _mean(vals)
                for source, vals in totals["worker_wall_ms"].items()
            },
            "candidates_per_source_mean": {
                source: _mean(vals)
                for source, vals in totals["candidates_per_source"].items()
            },
            "top_hit_source": dict(totals["top_hit_source"]),
        }

        if hydra["records"]:
            n = hydra["records"]
            summary["hydra"] = {
                "records": n,
                "parallel_true": hydra["parallel"].get(True, 0),
                "parallel_false": hydra["parallel"].get(False, 0),
                "graph_active": hydra["graph_active"],
                "graph_active_pct": round(hydra["graph_active"] / n * 100, 2),
                "graph_inactive_reasons": dict(hydra["graph_inactive_reasons"]),
                "second_pass_applied": hydra["second_pass_applied"],
                "second_pass_applied_pct": round(hydra["second_pass_applied"] / n * 100, 2),
                "second_pass_moved_mean": _mean(hydra["second_pass_moved"]),
                "second_pass_dropped_mean": _mean(hydra["second_pass_dropped"]),
                "contribution_share_dense": _mean(hydra["dense_share"]),
                "contribution_share_sparse": _mean(hydra["sparse_share"]),
                "contribution_share_graph": _mean(hydra["graph_share"]),
                "source_counts_mean": {
                    source: _mean(vals)
                    for source, vals in hydra["source_counts"].items()
                },
            }

        return summary

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def _build_summary(self, metrics):
        total = metrics["total"]
        retrieved = metrics["retrieved"]

        timing = {
            key: self._avg(metrics, key)
            for key in (
                "query_process_ms",
                "embedding_ms",
                "retrieval_ms",
                "ranking_ms",
                "response_ms",
                "feedback_ms",
                "total_query_ms",
            )
        }

        accounted = None
        unaccounted = None
        if timing["total_query_ms"] is not None:
            accounted = sum(
                timing[key] or 0.0
                for key in (
                    "query_process_ms",
                    "embedding_ms",
                    "retrieval_ms",
                    "ranking_ms",
                    "response_ms",
                    "feedback_ms",
                )
            )
            unaccounted = timing["total_query_ms"] - accounted

        def rounded(value):
            return round(value, 3) if value is not None else None

        scores = metrics["final_scores"]
        candidates = metrics["candidate_counts"]

        return {
            "total_questions": total,
            "retrieved": retrieved,
            "accuracy": round(self._pct(retrieved, total), 2),
            "top1_accuracy": round(self._pct(metrics["top1"], total), 2),
            "top3_accuracy": round(self._pct(metrics["top3"], total), 2),
            "avg_final_score": round(sum(scores) / max(len(scores), 1), 4),
            "avg_candidates": round(sum(candidates) / max(len(candidates), 1), 2),
            "mmr_reordered_pct": round(
                self._pct(metrics["mmr_changed"], metrics["mmr_total"]), 2
            ),
            "recall@1": round(self._pct(metrics["recall_counts"][1], total), 2),
            "recall@3": round(self._pct(metrics["recall_counts"][3], total), 2),
            "recall@5": round(self._pct(metrics["recall_counts"][5], total), 2),
            "recall@10": round(self._pct(metrics["recall_counts"][10], total), 2),
            **{key: rounded(value) for key, value in timing.items()},
            "unaccounted_ms": rounded(unaccounted),
            "retrieval_policies": dict(metrics["policy_names"]),
            "retrieval_finish_reasons": dict(metrics["finish_reasons"]),
            "submitted_sources": dict(metrics["submitted_sources"]),
            "completed_sources": dict(metrics["completed_sources"]),
            "pending_sources": dict(metrics["pending_sources"]),
            "failed_sources": dict(metrics["failed_sources"]),
        }

    # ------------------------------------------------------------------
    # Failure explanation (unchanged)
    # ------------------------------------------------------------------

    def explain_failures(self, limit=20):
        if self.is_ranking_result:
            for line in format_ranking_failures(analyze_ranking(self.data, worst=limit), limit):
                print(line)
            return
        records = self.records()
        shown = 0
        never_found = 0
        near_misses = []

        for record in records:
            rank = record.get("expected_rank")
            candidates = record.get("candidates", [])
            if rank and rank <= 3:
                continue
            if not candidates or rank is None:
                never_found += 1
                if shown < limit:
                    self._print_never_found(record, candidates[0] if candidates else None)
                    shown += 1
                continue
            expected_idx = rank - 1
            if expected_idx >= len(candidates):
                continue
            expected = candidates[expected_idx]
            top = candidates[0]
            near_misses.append((record, top, expected))
            if shown < limit:
                self._print_near_miss(record, top, expected, rank)
                shown += 1

        print("\n" + "=" * 60)
        print("[FAILURE SUMMARY]")
        print(f"Never retrieved at all: {never_found}")
        print(f"Retrieved but outranked (near misses): {len(near_misses)}")
        print("=" * 60)
        if near_misses:
            self._signal_diff_summary(near_misses)

    def _print_never_found(self, record, top=None):
        print("\n" + "-" * 60)
        print(f"Query: {record.get('query')}")
        print(f"Expected: {record.get('expected')}")
        print("Result: NEVER RETURNED (not in candidate pool)")
        if top:
            print(f"Top pick instead: {top.get('text', '')[:80]}")
            print(f"  final_score={top.get('final_score', 0):.4f}")
        d = record.get("diagnostics", {})
        print(f"\nPolicy: {d.get('retrieval_policy')}")
        print(f"Finish reason: {d.get('retrieval_finish_reason')}")
        print(f"Submitted: {d.get('retrieval_submitted_sources', [])}")
        print(f"Completed: {d.get('retrieval_completed_sources', [])}")
        print(f"Pending: {d.get('retrieval_pending_sources', [])}")
        print(f"Failed: {d.get('retrieval_failed_sources', [])}")

    def _print_near_miss(self, record, top, expected, rank):
        print("\n" + "-" * 60)
        print(f"Query: {record.get('query')}")
        print(f"Expected: {record.get('expected')}")
        print(f"Expected landed at rank: {rank}\n")
        self._print_signal_comparison(top, expected)

    def _ranker_signals(self, candidate):
        return candidate.get("diagnostics", {}).get("ranker", {})

    def _print_signal_comparison(self, winner, expected):
        fields = ("semantic", "importance", "recency", "token", "feedback")
        print(f"{'signal':<18}{'winner':>10}{'expected':>10}{'delta':>10}")
        for field in fields:
            w = self._ranker_signals(winner).get(field, 0.0)
            e = self._ranker_signals(expected).get(field, 0.0)
            print(f"{field:<18}{w:>10.4f}{e:>10.4f}{w - e:>10.4f}")
        for field in ("attribute_boost", "score", "final_score", "mmr_score"):
            w = winner.get(field, winner.get("diagnostics", {}).get(field, 0.0))
            e = expected.get(field, expected.get("diagnostics", {}).get(field, 0.0))
            print(f"{field:<18}{w:>10.4f}{e:>10.4f}{w - e:>10.4f}")

    def _signal_diff_summary(self, near_misses):
        fields = ("semantic", "importance", "recency", "token", "feedback")
        totals = Counter()
        counts = Counter()
        attr_total = 0.0
        attr_count = 0
        for _, winner, expected in near_misses:
            w_ranker = self._ranker_signals(winner)
            e_ranker = self._ranker_signals(expected)
            for field in fields:
                if field in w_ranker and field in e_ranker:
                    totals[field] += w_ranker[field] - e_ranker[field]
                    counts[field] += 1
            w_attr = winner.get("diagnostics", {}).get("attribute_boost")
            e_attr = expected.get("diagnostics", {}).get("attribute_boost")
            if w_attr is not None and e_attr is not None:
                attr_total += w_attr - e_attr
                attr_count += 1
        print("\n[AVG SIGNAL ADVANTAGE — winner minus expected]")
        for field in fields:
            if counts[field]:
                print(f"{field:<18}{totals[field] / counts[field]:>10.4f}")
        if attr_count:
            print(f"{'attribute_boost':<18}{attr_total / attr_count:>10.4f}")

    def export_summary(self, output_path):
        analysis = self.analyze()
        with open(output_path, "w", encoding="utf8") as f:
            json.dump(
                {
                    "file": str(self.filepath),
                    "summary": analysis.get("summary", {}),
                    "metrics": analysis.get("metrics", {}),
                },
                f,
                indent=2,
                default=str,
            )
        info(f"[Analyzer] Summary exported to {output_path}", category="benchmark")

    # ------------------------------------------------------------------
    # Ablation comparison (unchanged)
    # ------------------------------------------------------------------

    @staticmethod
    def compare_ablations(filepaths: list):
        print("\n" + "=" * 70)
        print("[ABLATION COMPARISON]")
        print("=" * 70)
        print(f"{'Mode':<20} {'R@1':>8} {'R@3':>8} {'R@5':>8} {'R@10':>8} {'NDCG@10':>10}")
        print("-" * 70)

        results = {}
        ranking_runs = {}
        for fp in filepaths:
            analyzer = BenchmarkAnalyzer(fp)
            if not analyzer.load():
                continue
            if analyzer.is_ranking_result:
                ranking_runs[Path(fp).stem] = analyze_ranking(analyzer.data)
                continue
            records = analyzer.records()

            k_values = (1, 3, 5, 10)
            recall_any = {k: 0 for k in k_values}
            ndcg_any = {k: 0.0 for k in k_values}
            evaluable = 0

            for rec in records:
                if rec.get("abstention", False):
                    continue
                metrics = rec.get("metrics", {})
                if not metrics:
                    continue
                evaluable += 1
                sess = metrics.get("session", {})
                recall_dict = sess.get("recall_any", {})
                ndcg_dict = sess.get("ndcg_any", {})
                for k in k_values:
                    recall_any[k] += 1 if (
                        recall_dict.get(k, False) or recall_dict.get(str(k), False)
                    ) else 0
                    ndcg_any[k] += ndcg_dict.get(k, 0.0) or ndcg_dict.get(str(k), 0.0)

            if evaluable:
                mode = Path(fp).stem
                results[mode] = {
                    "r1": recall_any[1]/evaluable*100,
                    "r3": recall_any[3]/evaluable*100,
                    "r5": recall_any[5]/evaluable*100,
                    "r10": recall_any[10]/evaluable*100,
                    "ndcg10": ndcg_any[10]/evaluable,
                }

        print()
        for mode, vals in results.items():
            print(
                f"{mode:<20} {vals['r1']:>7.1f}% {vals['r3']:>7.1f}% "
                f"{vals['r5']:>7.1f}% {vals['r10']:>7.1f}% {vals['ndcg10']:>9.4f}"
            )
        if ranking_runs:
            for line in compare_ranking(ranking_runs):
                print(line)


def analyze_all(results_dir=DEFAULT_RESULTS_DIR):
    dir_path = Path(results_dir)
    if not dir_path.exists():
        error(f"[Analyzer] Directory not found: {dir_path}", category="benchmark")
        return {}
    results = {}
    for filepath in sorted(dir_path.glob("*.json")):
        info(f"[Analyzer] Analyzing: {filepath.name}", category="benchmark")
        analyzer = BenchmarkAnalyzer(str(filepath))
        if analyzer.load():
            results[filepath.name] = analyzer.analyze().get("summary", {})
    return results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python benchmark_analyzer.py file.json [--questions questions.json] [--explain N] [--export summary.json]")
        print("  python benchmark_analyzer.py --all [--export summary.json]")
        print("  python benchmark_analyzer.py --compare file1.json file2.json ...")
        sys.exit(1)

    if sys.argv[1] == "--all":
        results = analyze_all()
        print(json.dumps(results, indent=2))
        sys.exit(0)

    if sys.argv[1] == "--compare":
        files = sys.argv[2:]
        if not files:
            print("Error: --compare requires at least one file")
            sys.exit(1)
        BenchmarkAnalyzer.compare_ablations(files)
        sys.exit(0)

    filepath = sys.argv[1]
    questions_path = None
    explain_limit = None
    export_path = None

    i = 2
    while i < len(sys.argv):
        if sys.argv[i] == "--questions" and i + 1 < len(sys.argv):
            questions_path = sys.argv[i + 1]
            i += 2
        elif sys.argv[i] == "--explain" and i + 1 < len(sys.argv):
            explain_limit = int(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == "--export" and i + 1 < len(sys.argv):
            export_path = sys.argv[i + 1]
            i += 2
        else:
            i += 1

    analyzer = BenchmarkAnalyzer(filepath, questions_path)
    if not analyzer.load():
        sys.exit(1)

    analyzer.analyze()
    if explain_limit is not None:
        analyzer.explain_failures(explain_limit)
    if export_path:
        analyzer.export_summary(export_path)
