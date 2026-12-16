#!/usr/bin/env python3
"""
LongMemEval-S adapter.
"""

import json
import hashlib
import os
import sys
import time
import shutil
import subprocess
import pickle
from cache.pickle_integrity import verify_pickle, write_checksum
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.logger import debug
from shared.memory_interface import MemoryInterface
from benchmark.batch_loader import BatchLoader
from benchmark.worker_modes import (
    EXTRA_MODE_NAMES, apply_mode, apply_worker_prerequisites,
    mode_requires_dense, mode_is_sparse_only, needs_graph_refresh, refresh_graph,
)
from cache.config import settings
from ranking.adaptive_weighter import adaptive_weighter_pipeline


K_VALUES = (1, 3, 5, 10, 30, 50)


def compute_checksum(filepath):
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def get_git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return None


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def load_questions_file(questions_path="benchmark_output/longmemeval_questions.json"):
    path = Path(questions_path)
    if not path.exists():
        print(
            f"Warning: Questions file not found at {path}. "
            "Answer-text matching will be limited."
        )
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"Warning: Could not load questions file: {e}")
        return None


def get_question_metadata(question, questions_data):
    if not questions_data:
        return None
    question_id = question.get("question_id")
    for item in questions_data:
        if item.get("question_id") == question_id:
            return item
    return None


def get_expected_text(question, questions_data):
    expected = question.get("expected")
    if expected:
        return expected
    metadata = get_question_metadata(question, questions_data)
    if metadata:
        return metadata.get("expected", "")
    return ""


def is_abstention(question, questions_data=None):
    if question.get("_abs", False):
        return True
    expected = get_expected_text(question, questions_data)
    if expected and "don't know" in expected.lower():
        return True
    expected_ids = question.get("answer_session_ids", [])
    for eid in expected_ids:
        if "_abs" in str(eid):
            return True
    return False


def build_texts_and_metadata(
    question,
    haystack_session_ids=None,
    questions_data=None,
    q_idx=0,
):
    texts = []
    metadatas = []
    answer_session_ids = set(question.get("answer_session_ids", []))
    question_id = question.get("question_id", f"q_{q_idx}")
    session_ids = haystack_session_ids if haystack_session_ids is not None else []
    expected_text = get_expected_text(question, questions_data)

    if q_idx == 0:
        print(
            f"\n[DEBUG] question_id={question_id}, "
            f"answer_ids={sorted(answer_session_ids)}"
        )
        print(f"[DEBUG] haystack_session_ids count: {len(session_ids)}")
        print(f"[DEBUG] expected_text='{expected_text[:80] if expected_text else 'None'}'")
        print(f"[DEBUG] Number of sessions: {len(question.get('haystack_sessions', []))}")
        print("-" * 60)

    for session_idx, session_data in enumerate(question.get("haystack_sessions", [])):
        session_id = None
        if session_idx < len(session_ids) and session_ids[session_idx]:
            session_id = session_ids[session_idx]
        if not session_id and isinstance(session_data, dict):
            session_id = session_data.get("id") or session_data.get("session_id")
        if not session_id:
            session_id = f"distractor_{question_id}_{session_idx}"

        if isinstance(session_data, dict):
            turns = session_data.get("turns", [])
        else:
            turns = session_data or []

        answer_turn_indices = set()
        if session_id in answer_session_ids and expected_text:
            for turn_idx, turn in enumerate(turns):
                content = (
                    turn.get("content", "") if isinstance(turn, dict) else str(turn)
                )
                if not content:
                    continue
                if expected_text.strip() in content:
                    answer_turn_indices.add(turn_idx)

        has_answer_session = session_id in answer_session_ids

        for turn_idx, turn in enumerate(turns):
            if isinstance(turn, dict):
                content = turn.get("content", "")
                role = turn.get("role", "unknown")
            else:
                content = str(turn)
                role = "unknown"

            if not content or not content.strip():
                continue

            turn_id = f"{session_id}_{turn_idx}"
            texts.append(content)

            is_gold = False
            if expected_text:
                is_gold = turn_idx in answer_turn_indices
            elif has_answer_session:
                is_gold = (turn_idx == 0)

            metadatas.append({
                "session_id": session_id,
                "turn_id": turn_id,
                "turn_index": turn_idx,
                "role": role,
                "has_answer_session": has_answer_session,
                "is_gold_turn": is_gold,
            })

    return texts, metadatas


def _dcg(relevances):
    total = 0.0
    for rank, relevance in enumerate(relevances, start=1):
        if relevance:
            total += 1.0 / __import__("math").log2(rank + 1)
    return total


def evaluate_retrieval(
    ranked_results,
    gold_session_ids,
    gold_turn_ids,
    k_values=K_VALUES,
):
    gold_session_set = set(gold_session_ids)
    gold_turn_set = set(gold_turn_ids)

    ranked_sessions = []
    seen_sessions = set()
    for result in ranked_results:
        metadata = result.get("metadata", {})
        session_id = metadata.get("session_id")
        if session_id and session_id not in seen_sessions:
            seen_sessions.add(session_id)
            ranked_sessions.append(session_id)

    ranked_turns = []
    for result in ranked_results:
        metadata = result.get("metadata", {})
        turn_id = metadata.get("turn_id")
        if turn_id:
            ranked_turns.append(turn_id)

    metrics = {"session": {}, "turn": {}}

    for mode, ranked_ids, gold_set in (
        ("session", ranked_sessions, gold_session_set),
        ("turn", ranked_turns, gold_turn_set),
    ):
        recall_any = {}
        recall_all = {}
        ndcg = {}

        for k in k_values:
            top_k = ranked_ids[:k]
            found_any = any(item in gold_set for item in top_k)
            found_all = bool(gold_set) and gold_set.issubset(set(top_k))

            if not gold_set:
                ndcg_value = None
            else:
                relevances = [1 if item in gold_set else 0 for item in top_k]
                dcg = _dcg(relevances)
                ideal_relevances = [1 for _ in range(min(k, len(gold_set)))]
                idcg = _dcg(ideal_relevances)
                ndcg_value = dcg / idcg if idcg > 0 else 0.0

            recall_any[k] = found_any
            recall_all[k] = found_all
            ndcg[k] = ndcg_value

        metrics[mode] = {
            "recall_any": recall_any,
            "recall_all": recall_all,
            "ndcg_any": ndcg,
        }

    return metrics


def get_cache_signature():
    return {
        "embedding_model": str(getattr(settings, "EMBEDDING_MODEL", "")),
        "embedding_dimension": int(getattr(settings, "VECTOR_DIM", 0)),
    }


def write_cache_manifest(cache_dir, question_id, dataset_hash, memory_count, vector_count):
    manifest_path = cache_dir / f"{question_id}.manifest.json"
    manifest = {
        "question_id": question_id,
        "dataset_hash": dataset_hash,
        **get_cache_signature(),
        "memory_count": memory_count,
        "vector_count": vector_count,
        "created_at": utc_now(),
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def validate_cache_manifest(cache_dir, question_id, dataset_hash):
    manifest_path = cache_dir / f"{question_id}.manifest.json"
    if not manifest_path.exists():
        return False
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("dataset_hash") != dataset_hash:
            return False
        signature = get_cache_signature()
        if manifest.get("embedding_model") != signature["embedding_model"]:
            return False
        if manifest.get("embedding_dimension") != signature["embedding_dimension"]:
            return False
        return True
    except Exception:
        return False


def check_retrieval(response, expected_session_ids):
    expected = set(expected_session_ids)
    results = response.get("results", [])
    for rank, result in enumerate(results, start=1):
        metadata = result.get("metadata", {})
        if metadata.get("session_id") in expected:
            return True, rank
    return False, None


def clear_db_fast(controller):
    """Reset the active LongMemEval corpus and every derived retrieval index."""
    from benchmark.scope import clear_scope_state
    return clear_scope_state(controller, label="LongMemEval")


def rebuild_indices_from_db(system, include_bm25=True):
    if hasattr(system, "inverted_index") and system.inverted_index:
        system.inverted_index.build()

    if include_bm25 and hasattr(system, "bm25_ranker") and system.bm25_ranker:
        rows = system.db.fetch_all()
        bm25_rows = [row for row in rows if row.get("tokens")]
        if bm25_rows:
            corpus_tokens = [row["tokens"] for row in bm25_rows]
            memory_ids = [row["id"] for row in bm25_rows]
            system.bm25_ranker.build(corpus_tokens, doc_ids=memory_ids)
        else:
            system.bm25_ranker.build([], doc_ids=[])

    temporal = getattr(system, "temporal_index", None)
    if temporal is not None:
        temporal.build()

    from retrieval.index_hooks import prepare_active_database
    prepare_active_database(system)


def rebuild_bm25_from_db(system):
    if not hasattr(system, "bm25_ranker") or system.bm25_ranker is None:
        return
    rows = system.db.fetch_all()
    bm25_rows = [row for row in rows if row.get("tokens")]
    if bm25_rows:
        corpus_tokens = [row["tokens"] for row in bm25_rows]
        memory_ids = [row["id"] for row in bm25_rows]
        system.bm25_ranker.build(corpus_tokens, doc_ids=memory_ids)
        debug(f"[BM25] Built on {len(corpus_tokens)} memories")
    else:
        system.bm25_ranker.build([], doc_ids=[])


def rebuild_graph_from_db(system):
    """
    Re-extract relationships from stored memory text using the current
    extractor, rewrite the graph table, and rebuild the in-memory numpy
    graph. Does NOT touch FAISS, embeddings, or BM25.
    """
    rows = system.db.fetch_all()
    if not rows:
        numpy_graph = getattr(system, "numpy_graph", None)
        if numpy_graph is not None:
            numpy_graph.rebuild()
            if hasattr(numpy_graph, "_dirty"):
                numpy_graph._dirty = False
        debug("[RebuildGraph] No memories to rebuild; cleared active graph")
        return 0

    extractor = system.extractor

    with system.db.lock:
        cur = system.db.conn.cursor()
        cur.execute("DELETE FROM graph")
        system.db.conn.commit()

    debug("[RebuildGraph] Cleared graph table")

    updated = 0
    relationships_written = 0

    for row in rows:
        mem_id = row["id"]
        text = row.get("text") or ""
        if not text:
            continue
        record = extractor.extract(text)
        if record.relationships:
            system.relationship_builder.build(mem_id, record.relationships)
            relationships_written += len(record.relationships)
        updated += 1

    debug(
        f"[RebuildGraph] Re-extracted {updated} memories, "
        f"{relationships_written} relationships"
    )

    numpy_graph = getattr(system, "numpy_graph", None)
    if numpy_graph is not None:
        numpy_graph.rebuild()
        if hasattr(numpy_graph, "_dirty"):
            numpy_graph._dirty = False
        debug(
            f"[RebuildGraph] NumpyGraph rebuilt: "
            f"{numpy_graph.num_entities} entities, "
            f"{numpy_graph.num_edges} edges"
        )
    else:
        debug(
            "[RebuildGraph] No numpy_graph on system — "
            "skipping in-memory rebuild"
        )

    return updated


def save_bm25_cache(bm25_ranker, cache_path):
    with open(cache_path, "wb") as f:
        pickle.dump({
            "corpus_tokens": bm25_ranker.corpus,
            "doc_ids": bm25_ranker.doc_ids,
            "idf": bm25_ranker.idf,
            "avg_doc_length": bm25_ranker.avg_doc_length,
            "k1": bm25_ranker.k1,
            "b": bm25_ranker.b,
        }, f)
    write_checksum(cache_path)


def load_bm25_cache(bm25_ranker, cache_path):
    if not Path(cache_path).exists():
        return False
    try:
        verify_pickle(cache_path)
        with open(cache_path, "rb") as f:
            data = pickle.load(f)
        if callable(getattr(bm25_ranker, "load_state", None)):
            bm25_ranker.load_state(data)
        else:
            bm25_ranker.corpus = data["corpus_tokens"]
            bm25_ranker.doc_ids = data["doc_ids"]
            bm25_ranker.idf = data["idf"]
            bm25_ranker.avg_doc_length = data["avg_doc_length"]
            if "k1" in data: bm25_ranker.k1 = data["k1"]
            if "b" in data: bm25_ranker.b = data["b"]
        return True
    except Exception as e:
        print(f"BM25 cache load error: {e}")
        return False


def build_faiss_from_texts(controller, texts, mem_ids):
    extractor = controller.system.extractor
    records = [extractor.extract(text) for text in texts]
    normalized_texts = [record.normalized_text for record in records]
    vectors = controller.system.embedder.embed_many(normalized_texts)
    controller.system.vector_store.store_many(mem_ids, vectors, persist=False)
    controller.system.embedding_cache.add_many(mem_ids, vectors)
    return vectors


def configure_retrieval_mode(mode):
    if mode == "dense":
        settings.WORKERS_TO_USE = ["faiss"]
        settings.RANKING_ENABLED = False
    elif mode == "bm25":
        settings.WORKERS_TO_USE = ["bm25"]
        settings.RANKING_ENABLED = False
    elif mode == "raw":
        settings.WORKERS_TO_USE = ["faiss", "bm25"]
        settings.RANKING_ENABLED = False
    elif mode == "fusion":
        settings.WORKERS_TO_USE = ["fusion"]
        settings.RANKING_ENABLED = False
        if hasattr(settings, "RRF_K"):
            settings.RRF_K = 10
    elif mode == "full":
        settings.WORKERS_TO_USE = ["faiss", "bm25", "graph", "phrase", "attribute"]
        settings.RANKING_ENABLED = True
    elif mode == "dual_pass":
        settings.WORKERS_TO_USE = ["dual_pass"]
        settings.RANKING_ENABLED = False
    elif mode in ("fts5_fusion", "fts5_hydra", "fts5_sparse"):
        settings.WORKERS_TO_USE = [mode]
        settings.RANKING_ENABLED = False
        if mode == "fts5_fusion" and hasattr(settings, "RRF_K"):
            settings.RRF_K = 10
    elif apply_mode(settings, mode):
        pass
    else:
        raise ValueError(f"Unknown retrieval mode: {mode}")

    apply_worker_prerequisites(settings, settings.WORKERS_TO_USE)


def main():

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="longmemeval_s_cleaned.json")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-embedding", action="store_true")
    parser.add_argument("--no-parallel", action="store_true")
    parser.add_argument("--optimize", action="store_true")
    parser.add_argument("--dry-run-weights", action="store_true")
    parser.add_argument("--step-size", type=float, default=0.02)
    parser.add_argument("--cache-dir", default="cache/faiss_indices")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument(
        "--rebuild-graph",
        action="store_true",
        help=(
            "Re-extract relationships from cached DB text and rebuild graph "
            "edges. Does NOT touch FAISS or embeddings."
        ),
    )
    parser.add_argument("--output", type=str)
    parser.add_argument(
        "--retrieval-mode",
        default="fusion",
        help=("Built-in mode, worker:<name>, or "
              "workers:<name1,name2,...>. Custom names load "
              "blackboard.worker_plugins.<name>."),
    )

    # Named modes from *EXTRA_MODE_NAMES remain supported alongside worker:<name>.
    args = parser.parse_args()
    if args.skip_embedding and mode_requires_dense(args.retrieval_mode, include_standard=True, settings=settings):
        parser.error("--skip-embedding cannot be used with a mode that requires dense embeddings")
    skip_embeddings = bool(args.skip_embedding or mode_is_sparse_only(args.retrieval_mode, settings=settings))

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"Error: Dataset not found: {dataset_path}")
        sys.exit(1)

    print(f"[LongMemEval] Loading dataset: {dataset_path}")
    with open(dataset_path, "r", encoding="utf-8") as f:
        questions = json.load(f)
    if args.limit:
        questions = questions[: args.limit]

    dataset_hash = compute_checksum(dataset_path)
    print(f"[LongMemEval] {len(questions)} questions loaded")
    print(f"[LongMemEval] Dataset checksum: {dataset_hash}")
    print(f"[LongMemEval] Retrieval mode: {args.retrieval_mode}")

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    settings.DB_PATH = str(cache_dir / "active.sqlite")
    settings.VECTOR_INDEX_PATH = str(cache_dir / "active.faiss")
    settings.CACHE_PATH = str(cache_dir / "active_embedding_cache.pkl")
    settings.QUERY_HISTORY_PERSIST_PATH = str(cache_dir / "query_history.json")
    settings.FEEDBACK_PERSIST_PATH = str(cache_dir / "feedback_data.json")
    settings.RELEVANCE_PERSIST_PATH = str(cache_dir / "relevance_data.json")

    configure_retrieval_mode(args.retrieval_mode)
    settings.CONTEXT_TOKEN_BUDGET = 10000
    questions_data = load_questions_file()

    # Defer dense graph build until per-question caches load.
    previous_defer = os.environ.get("MEMORIA_DEFER_GRAPH_BUILD")
    os.environ["MEMORIA_DEFER_GRAPH_BUILD"] = "1"
    try:
        memory = MemoryInterface()
    finally:
        if previous_defer is None:
            os.environ.pop("MEMORIA_DEFER_GRAPH_BUILD", None)
        else:
            os.environ["MEMORIA_DEFER_GRAPH_BUILD"] = previous_defer

    loader = BatchLoader(memory)
    controller = memory.controller
    print("Embedder model:", controller.system.embedder.model)

    records = []
    retrieval_hits = 0
    total_memories = 0
    abstention_count = 0
    retrieval_evaluable_count = 0
    start_time = time.perf_counter()

    for q_idx, question in enumerate(questions):
        q_id = question.get("question_id", f"q_{q_idx}")
        question_text = question.get("question", "")
        answer_ids = list(question.get("answer_session_ids", []))

        question_type = (
            question.get("question_type")
            or (get_question_metadata(question, questions_data) or {}).get("question_type")
            or "unknown"
        )

        if is_abstention(question, questions_data):
            abstention_count += 1
            print(f"\n[Question {q_idx + 1}/{len(questions)}] SKIP (abstention)")
            records.append({
                "query": question_text,
                "expected": get_expected_text(question, questions_data),
                "expected_ids": answer_ids,
                "expected_rank": None,
                "retrieved": False,
                "candidates": [],
                "runtime_ms": 0.0,
                "diagnostics": {},
                "metrics": None,
                "abstention": True,
                "category": question_type,
            })
            continue

        retrieval_evaluable_count += 1
        print(f"\n[Question {q_idx + 1}/{len(questions)}] {question_text[:60]}...")

        haystack_session_ids = question.get("haystack_session_ids", [])
        texts, metadatas = build_texts_and_metadata(
            question,
            haystack_session_ids=haystack_session_ids,
            questions_data=questions_data,
            q_idx=q_idx,
        )
        haystack_mem_count = len(texts)
        total_memories += haystack_mem_count
        print(f"    Haystack: {haystack_mem_count} memories", end="", flush=True)

        db_cache_path = cache_dir / f"db_{q_id}.sqlite"
        faiss_cache_path = cache_dir / f"faiss_{q_id}.index"
        bm25_cache_path = cache_dir / f"bm25_{q_id}.pkl"
        graph_cache_npz = cache_dir / f"graph_{q_id}.npz"

        cache_valid = validate_cache_manifest(cache_dir, q_id, dataset_hash)

        if not hasattr(controller.system, "bm25_ranker") or controller.system.bm25_ranker is None:
            from ranking.bm25_ranker import BM25
            controller.system.bm25_ranker = BM25()
            print("\n    BM25 ranker created", end="", flush=True)

        db_cache_exists = (
            db_cache_path.exists() and not args.rebuild_cache and cache_valid
        )
        faiss_cache_exists = (
            faiss_cache_path.exists() and not args.rebuild_cache and cache_valid
        )

        skip_embedding_build = False
        skip_db_insert = False

        # ---- Load DB cache ----
        if db_cache_exists:
            print(f"\n    Loading cached DB for {q_id}...", end="", flush=True)
            try:
                from benchmark.scope import restore_database_snapshot
                restore_database_snapshot(controller, db_cache_path, settings)
                rebuild_indices_from_db(controller.system, include_bm25=False)
                skip_db_insert = True
                print(" loaded", end="", flush=True)
            except Exception as e:
                print(f" failed ({e}), rebuilding", end="", flush=True)
                skip_db_insert = False
                controller.system.vector_store.reset()
                controller.system.embedding_cache.clear()
                skip_embedding_build = False
                faiss_cache_exists = False
                clear_db_fast(controller)

        # ---- BM25 Cache ----
        if skip_db_insert and bm25_cache_path.exists() and not args.rebuild_cache and cache_valid:
            if load_bm25_cache(controller.system.bm25_ranker, bm25_cache_path):
                print("\n    BM25 cache loaded", end="", flush=True)
            else:
                rebuild_bm25_from_db(controller.system)
                save_bm25_cache(controller.system.bm25_ranker, bm25_cache_path)
                print("\n    BM25 cache rebuilt (load failed)", end="", flush=True)
        elif skip_db_insert and not bm25_cache_path.exists():
            rebuild_bm25_from_db(controller.system)
            save_bm25_cache(controller.system.bm25_ranker, bm25_cache_path)
            print("\n    BM25 cache built (first time)", end="", flush=True)

        # ---- Load FAISS ----
        if faiss_cache_exists and not skip_embeddings:
            print(f"\n    Loading cached FAISS for {q_id}...", end="", flush=True)
            try:
                controller.system.vector_store.load_from_file(str(faiss_cache_path))
                skip_embedding_build = True
                print(" loaded", end="", flush=True)
            except Exception as e:
                print(f" failed ({e}), rebuilding", end="", flush=True)
                skip_embedding_build = False
                faiss_cache_exists = False

        # ---- Build FAISS if DB exists but FAISS doesn't ----
        faiss_built = False
        if not skip_embeddings and not faiss_cache_exists and skip_db_insert:
            print(f"\n    Building FAISS for {q_id}...", end="", flush=True)
            try:
                rows = controller.system.db.fetch_all()
                mem_ids = [row["id"] for row in rows]
                if len(mem_ids) == len(texts):
                    build_faiss_from_texts(controller, texts, mem_ids)
                    controller.system.vector_store.save_to_file(str(faiss_cache_path))
                    write_cache_manifest(cache_dir, q_id, dataset_hash, len(mem_ids), len(texts))
                    faiss_built = True
                    skip_embedding_build = True
                    print(" built and saved", end="", flush=True)
                else:
                    print(
                        f" ID count mismatch: {len(mem_ids)} vs {len(texts)}, "
                        f"rebuilding DB+FAISS",
                        end="", flush=True,
                    )
                    skip_db_insert = False
                    clear_db_fast(controller)
            except Exception as e:
                print(f" failed ({e}), will rebuild DB+FAISS", end="", flush=True)
                skip_db_insert = False
                clear_db_fast(controller)

        # Cache misses must never append to the previous cached question's DB.
        # clear_scope_state also resets BM25, inverted, FTS5, temporal, graph,
        # TF-IDF, FAISS and embedding-cache state for the new scope.
        if not skip_db_insert:
            clear_db_fast(controller)

        # ---- Store ----
        store_time = 0.0
        count = 0

        if not skip_db_insert:
            store_start = time.perf_counter()
            count = loader.insert_batch(
                texts,
                metadatas=metadatas,
                batch_size=args.batch_size,
                skip_embedding=skip_embeddings,
                parallel_extract=(not args.no_parallel),
                max_workers=args.workers,
                skip_embedding_build=skip_embedding_build,
            )
            store_time = time.perf_counter() - store_start

            if not args.rebuild_cache and controller.system.bm25_ranker:
                rebuild_bm25_from_db(controller.system)
                save_bm25_cache(controller.system.bm25_ranker, bm25_cache_path)
                print("\n    BM25 cache built from insert", end="", flush=True)

            if not args.rebuild_cache:
                print(f"\n    Saving DB cache for {q_id}...", end="", flush=True)
                try:
                    from benchmark.scope import snapshot_database
                    snapshot_database(controller, db_cache_path)
                    if skip_embeddings:
                        write_cache_manifest(cache_dir, q_id, dataset_hash, count, 0)
                    print(" saved", end="", flush=True)
                except Exception as e:
                    print(f" failed ({e})", end="", flush=True)

                if not skip_embeddings and not skip_embedding_build:
                    print(f"\n    Saving FAISS cache for {q_id}...", end="", flush=True)
                    try:
                        controller.system.vector_store.save_to_file(str(faiss_cache_path))
                        write_cache_manifest(cache_dir, q_id, dataset_hash, count, len(texts))
                        print(" saved", end="", flush=True)
                    except Exception as e:
                        print(f" failed ({e})", end="", flush=True)
        else:
            count = haystack_mem_count
            if not faiss_cache_exists and not faiss_built and not skip_embeddings:
                print(
                    "\n    FAISS missing and could not build; consider --rebuild-cache"
                )

        # The graph table is part of the per-question SQLite snapshot. Rebuild
        # only the in-memory NumPy projection from that active table; never load
        # an unbound JSON graph cache (question IDs can survive dataset edits).
        selected_workers = list(getattr(settings, "WORKERS_TO_USE", []))
        dual_pass_base = getattr(settings, "DUAL_PASS_BASE", "hydra")
        if args.rebuild_graph and needs_graph_refresh(selected_workers, dual_pass_base):
            rebuild_graph_from_db(controller.system)
        else:
            refresh_graph(controller.system, selected_workers, dual_pass_base)

        # ---- Query ----
        query_start = time.perf_counter()
        response = controller.recall(question_text)
        query_time = time.perf_counter() - query_start

        raw_candidates = response.get("results", [])

        if raw_candidates:
            first_meta = raw_candidates[0].get("metadata", {})
            print(f"\n    [DEBUG] First candidate metadata: {first_meta}")
            print(f"    [DEBUG] Expected session IDs: {answer_ids}")
        else:
            print("\n    [DEBUG] No candidates returned!")

        found, rank = check_retrieval(response, answer_ids)
        if found:
            retrieval_hits += 1

        gold_turn_ids = set()
        for metadata in metadatas:
            if metadata.get("is_gold_turn", False):
                turn_id = metadata.get("turn_id")
                if turn_id:
                    gold_turn_ids.add(turn_id)

        metrics = evaluate_retrieval(raw_candidates, answer_ids, gold_turn_ids, K_VALUES)

        records.append({
            "query": question_text,
            "question_id": question.get("question_id"),
            "question_type": question_type,
            "category": question_type,
            "expected": get_expected_text(question, questions_data),
            "expected_ids": answer_ids,
            "expected_rank": rank,
            "retrieved": found,
            "candidates": raw_candidates,
            "runtime_ms": query_time * 1000,
            "diagnostics": response.get("diagnostics", {}),
            "metrics": metrics,
            "abstention": False,
        })

        print(
            f", inserted {count} in {store_time:.2f}s, "
            f"queried in {query_time:.2f}s",
            end="", flush=True,
        )

        if not skip_db_insert:
            clear_db_fast(controller)
        else:
            controller.system.vector_store.reset()
            controller.system.embedding_cache.clear()
            debug("[LongMemEval] DB cache used, skipping clear.")

        print(", cleared")

    # ------------------------------------------------------------------
    # Final output
    # ------------------------------------------------------------------

    elapsed = time.perf_counter() - start_time
    commit = get_git_commit()
    settings_snapshot = {
        key: str(value)
        for key, value in vars(settings).items()
        if not key.startswith("_") and not callable(value)
    }

    output = {
        "benchmark": "LongMemEval-S",
        "question_count": len(questions),
        "retrieval_evaluable": retrieval_evaluable_count,
        "abstentions_excluded": abstention_count,
        "records": records,
        "dataset_checksum": dataset_hash,
        "embedder": settings.EMBEDDING_MODEL,
        "embedding_dimension": settings.VECTOR_DIM,
        "commit": commit,
        "retrieval_mode": args.retrieval_mode,
        "settings": settings_snapshot,
        "command": " ".join(sys.argv),
        "elapsed_seconds": elapsed,
    }

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("benchmark_output/results")
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"longmemeval_{timestamp}.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    manifest_path = output_path.with_suffix(".manifest.json")
    manifest = {
        "benchmark": "LongMemEval-S",
        "dataset": {
            "path": str(dataset_path),
            "sha256": dataset_hash,
        },
        "run": {
            "started": None,
            "finished": utc_now(),
            "command": " ".join(sys.argv),
            "arguments": vars(args),
            "git_commit": commit,
        },
        "system": {
            "embedder": settings.EMBEDDING_MODEL,
            "embedding_dimension": settings.VECTOR_DIM,
            "chat_model": settings.CHAT_MODEL,
            "vector_store": type(controller.system.vector_store).__name__,
            "database": "sqlite",
        },
        "retrieval": {
            "mode": args.retrieval_mode,
            "sources": list(getattr(settings, "WORKERS_TO_USE", [])),
            "candidate_limit": getattr(settings, "TOP_K", None),
        },
        "ranking": {
            "enabled": getattr(settings, "RANKING_ENABLED", False),
            "mmr": getattr(settings, "MMR_ENABLED", False),
        },
        "cache": {
            "enabled": True,
            "rebuild": args.rebuild_cache,
            "rebuild_graph": args.rebuild_graph,
            "directory": str(cache_dir),
            "manifest": "per-question",
            "signature": get_cache_signature(),
        },
        "evaluation": {
            "k_values": list(K_VALUES),
            "abstentions_excluded": abstention_count,
            "retrieval_evaluable": retrieval_evaluable_count,
            "metrics": [
                "session.recall_any",
                "session.recall_all",
                "session.ndcg",
                "turn.recall_any",
                "turn.recall_all",
                "turn.ndcg",
            ],
        },
        "settings_snapshot": settings_snapshot,
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\n" + "=" * 60)
    print("[LongMemEval] Benchmark Complete")
    print("=" * 60)
    print(f"Total questions: {len(questions)}")
    print(f"Abstentions excluded: {abstention_count}")
    print(f"Retrieval evaluable: {retrieval_evaluable_count}")
    print(f"Total memories: {total_memories}")

    if retrieval_evaluable_count:
        legacy_rate = retrieval_hits / retrieval_evaluable_count * 100
        print(
            f"Retrieval hits (legacy any): "
            f"{retrieval_hits}/{retrieval_evaluable_count} ({legacy_rate:.2f}%)"
        )

    print(f"Total time: {elapsed:.2f}s")
    if len(questions) > 0:
        print(f"Avg time per question: {elapsed / len(questions):.2f}s")
    print("=" * 60)
    print(f"\nResults saved to: {output_path}")
    print(f"Manifest saved to: {manifest_path}")

    if args.optimize:
        print("\n[Optimizer] Running adaptive weight adjustment...")
        result = adaptive_weighter_pipeline(
            benchmark_file=str(output_path),
            dry_run=args.dry_run_weights,
            step_size=args.step_size,
        )
        if result:
            print("[Optimizer] Weight adjustment complete.")
        else:
            print("[Optimizer] No adjustment made (no deltas or error).")


if __name__ == "__main__":
    main()
