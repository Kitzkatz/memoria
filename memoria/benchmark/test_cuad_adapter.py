import json

import pytest

from benchmark.cuad_adapter import (
    build_dataset, chunk_context, evaluate_ranked, ingest_chunks,
    validate_question_corpus_coverage,
)


def _fixture():
    return {
        "data": [
            {
                "title": "contract-a",
                "paragraphs": [
                    {
                        "context": "The initial term is thirty days.",
                        "qas": [
                            {
                                "id": "q-a1",
                                "question": "What is the initial term?",
                                "is_impossible": False,
                                "answers": [
                                    {"text": "thirty days", "answer_start": 20}
                                ],
                            },
                            {
                                "id": "q-a2",
                                "question": "Does it contain a renewal fee?",
                                "is_impossible": True,
                                "answers": [],
                            },
                        ],
                    },
                    {
                        "context": "Either party may terminate on notice.",
                        "qas": [
                            {
                                "id": "q-a3",
                                "question": "How may a party terminate?",
                                "is_impossible": False,
                                "answers": [
                                    {"text": "terminate on notice", "answer_start": 17}
                                ],
                            }
                        ],
                    },
                ],
            },
            {
                "title": "contract-b",
                "paragraphs": [
                    {
                        "context": "Payment is due within ten days.",
                        "qas": [
                            {
                                "id": "q-b1",
                                "question": "When is payment due?",
                                "is_impossible": False,
                                "answers": [
                                    {"text": "within ten days", "answer_start": 15}
                                ],
                            }
                        ],
                    }
                ],
            },
        ]
    }


def test_build_dataset_preserves_contract_paragraph_question_relationships(tmp_path):
    path = tmp_path / "cuad.json"
    path.write_text(json.dumps(_fixture()), encoding="utf-8")

    dataset = build_dataset(path)

    assert len(dataset["contracts"]) == 2
    assert len(dataset["paragraphs"]) == 3
    assert len(dataset["chunks"]) == 3
    assert dataset["counts"]["chunks"] == 3
    assert len(dataset["questions"]) == 4
    assert dataset["counts"]["answerable_questions"] == 3
    assert dataset["counts"]["impossible_questions"] == 1
    assert dataset["counts"]["answer_spans_checked"] == 3
    assert dataset["counts"]["answer_spans_valid"] == 3

    question = next(q for q in dataset["questions"] if q["question_id"] == "q-a1")
    assert question["contract_title"] == "contract-a"
    assert question["paragraph_index"] == 0
    assert question["answers"][0]["answer_start"] == 20
    assert question["answers"][0]["answer_end"] == 31
    assert question["answers"][0]["valid"] is True
    assert question["gold_chunk_ids"] == dataset["paragraphs"][0]["chunk_ids"]

    impossible = next(q for q in dataset["questions"] if q["question_id"] == "q-a2")
    assert impossible["is_impossible"] is True
    assert impossible["answers"] == []


def test_build_dataset_rejects_bad_answer_offsets_by_default(tmp_path):
    payload = _fixture()
    payload["data"][0]["paragraphs"][0]["qas"][0]["answers"][0]["answer_start"] = 0
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="answer span mismatch"):
        build_dataset(path)


def test_build_dataset_can_report_but_retain_bad_offsets(tmp_path):
    payload = _fixture()
    payload["data"][0]["paragraphs"][0]["qas"][0]["answers"][0]["answer_start"] = 0
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    dataset = build_dataset(path, strict_spans=False)
    assert dataset["counts"]["answer_spans_invalid"] == 1
    assert dataset["questions"][0]["answers"][0]["valid"] is False


def test_evaluate_ranked_scores_paragraph_and_chunk_ranks():
    results = [
        {"metadata": {"paragraph_id": "p-a0", "contract_id": "a", "chunk_id": "c-a0"}},
        {"metadata": {"paragraph_id": "p-a1", "contract_id": "a", "chunk_id": "c-a1"}},
        {"metadata": {"paragraph_id": "p-b0", "contract_id": "b", "chunk_id": "c-b0"}},
    ]
    metrics = evaluate_ranked(results, "p-a1", ["c-a1"], [["c-a1"]])

    assert metrics["paragraph"]["rank"] == 2
    assert metrics["paragraph"]["hit_at_k"]["1"] is False
    assert metrics["paragraph"]["hit_at_k"]["3"] is True
    assert "contract" not in metrics  # contract is fixed by per-contract isolation
    assert metrics["chunk"]["first_relevant_rank"] == 2
    assert metrics["answer_span_complete_at_k"]["1"] is False
    assert metrics["answer_span_complete_at_k"]["3"] is True


def test_chunk_context_preserves_complete_source_coverage_and_offsets():
    source = "0123456789 " * 30
    chunks = chunk_context(source, chunk_chars=100, overlap=20)
    assert chunks[0]["char_start"] == 0
    assert chunks[-1]["char_end"] == len(source)
    assert all(source[c["char_start"]:c["char_end"]] == c["text"] for c in chunks)
    for left, right in zip(chunks, chunks[1:]):
        assert right["char_start"] < left["char_end"]


def test_build_dataset_rejects_duplicate_question_ids(tmp_path):
    payload = _fixture()
    payload["data"][1]["paragraphs"][0]["qas"][0]["id"] = "q-a1"
    path = tmp_path / "duplicate.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate CUAD question id"):
        build_dataset(path)


class _FakeBM25:
    def __init__(self):
        self.calls = []

    def build(self, corpus_tokens, doc_ids=None):
        self.calls.append((corpus_tokens, doc_ids))


class _FakeIndex:
    def __init__(self):
        self.calls = 0

    def build(self):
        self.calls += 1


class _FakeDB:
    def fetch_all(self):
        return [
            {"id": 1, "tokens": ["contract", "one"]},
            {"id": 2, "tokens": ["contract", "two"]},
        ]


class _FakeVectorStore:
    def __init__(self):
        self.save_calls = 0

    def save(self):
        self.save_calls += 1


class _FakeSystem:
    def __init__(self):
        self.bm25_ranker = _FakeBM25()
        self.inverted_index = _FakeIndex()
        self.vector_store = _FakeVectorStore()
        self.db = _FakeDB()


class _FakeController:
    def __init__(self):
        self.system = _FakeSystem()
        self.auto_store = True
        self.calls = []

    def remember_many(self, texts, metadatas=None, skip_embedding_build=False):
        self.calls.append((texts, metadatas, skip_embedding_build))
        return list(range(1, len(texts) + 1))


def test_ingest_chunks_batches_and_rebuilds_lexical_indexes_once():
    controller = _FakeController()
    original_bm25 = controller.system.bm25_ranker
    original_inverted = controller.system.inverted_index

    stored = ingest_chunks(
        controller,
        ["a", "b", "c", "d", "e"],
        [{"i": i} for i in range(5)],
        batch_size=2,
        skip_embedding_build=True,
    )

    assert stored == 5
    assert [len(call[0]) for call in controller.calls] == [2, 2, 1]
    assert all(call[2] is True for call in controller.calls)
    assert controller.auto_store is True
    assert controller.system.bm25_ranker is original_bm25
    assert controller.system.inverted_index is original_inverted
    assert len(original_bm25.calls) == 1
    assert original_bm25.calls[0][1] == [1, 2]
    assert original_inverted.calls == 1


def test_separate_evaluation_file_must_match_indexed_corpus_context(tmp_path):
    corpus_path = tmp_path / "corpus.json"
    questions_path = tmp_path / "questions.json"
    corpus_payload = _fixture()
    eval_payload = _fixture()
    # The evaluation file can contain a subset/different set of QAs while
    # retaining the exact same contract text and offsets.
    eval_payload["data"] = [eval_payload["data"][0]]
    eval_payload["data"][0]["paragraphs"][0]["qas"] = [
        eval_payload["data"][0]["paragraphs"][0]["qas"][0]
    ]
    corpus_path.write_text(json.dumps(corpus_payload), encoding="utf-8")
    questions_path.write_text(json.dumps(eval_payload), encoding="utf-8")

    corpus = build_dataset(corpus_path)
    evaluation = build_dataset(questions_path)
    validate_question_corpus_coverage(corpus, evaluation)

    # A changed context must not silently produce gold IDs that are absent
    # from the actual indexed corpus.
    eval_payload["data"][0]["paragraphs"][0]["context"] += " Changed."
    questions_path.write_text(json.dumps(eval_payload), encoding="utf-8")
    changed_evaluation = build_dataset(questions_path)
    with pytest.raises(ValueError, match="paragraphs absent"):
        validate_question_corpus_coverage(corpus, changed_evaluation)


def test_main_smoke_writes_results_and_manifest_with_isolated_paths(tmp_path, monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    from benchmark import cuad_adapter

    payload = _fixture()
    dataset_path = tmp_path / "cuad.json"
    dataset_path.write_text(json.dumps(payload), encoding="utf-8")
    output_path = tmp_path / "results" / "cuad.json"

    class FakeBM25:
        def __init__(self):
            self.build_calls = 0
            self.corpus = []
            self.doc_ids = []
            self.idf = {}
            self.avg_doc_length = 0
            self.k1 = 1.5
            self.b = 0.75

        def build(self, corpus_tokens, doc_ids=None):
            self.build_calls += 1
            self.corpus = list(corpus_tokens)
            self.doc_ids = list(doc_ids or [])

    class FakeIndex:
        def build(self):
            self.build_calls = getattr(self, "build_calls", 0) + 1

    class FakeController:
        def __init__(self):
            self.auto_store = True
            self.stored_metadata = []
            self.remember_calls = 0
            self.system = SimpleNamespace(
                bm25_ranker=FakeBM25(),
                inverted_index=FakeIndex(),
                db=SimpleNamespace(fetch_all=lambda: [
                    {"id": index + 1, "tokens": ["contract"]}
                    for index, _ in enumerate(self.stored_metadata)
                ]),
            )

        def remember_many(self, texts, metadatas=None, skip_embedding_build=False):
            self.remember_calls += 1
            self.stored_metadata.extend(metadatas or [])
            return list(range(len(self.stored_metadata) - len(texts) + 1, len(self.stored_metadata) + 1))

        def recall(self, query):
            return {
                "results": [
                    {"metadata": metadata, "text": "retrieved chunk", "score": 1.0}
                    for metadata in self.stored_metadata
                ],
                "diagnostics": {},
            }

    fake_controller = FakeController()

    class FakeMemoryInterface:
        def __init__(self):
            self.controller = fake_controller

    fake_settings = SimpleNamespace(
        DB_PATH="user-memory.sqlite",
        VECTOR_INDEX_PATH="user-memory.index",
        CACHE_PATH="user-cache.pkl",
        TOP_K=5000,
        WORKERS_TO_USE=["fusion"],
        RANKING_ENABLED=False,
        RRF_K=10,
        EMBEDDING_MODEL="test-embedder",
        VECTOR_DIM=384,
        CHAT_MODEL="test-chat",
    )
    cache_config = ModuleType("cache.config")
    cache_config.settings = fake_settings
    memory_interface = ModuleType("shared.memory_interface")
    memory_interface.MemoryInterface = FakeMemoryInterface
    monkeypatch.setitem(sys.modules, "cache.config", cache_config)
    monkeypatch.setitem(sys.modules, "shared.memory_interface", memory_interface)

    exit_code = cuad_adapter.main([
        "--corpus", str(dataset_path),
        "--questions", str(dataset_path),
        "--limit", "1",
        "--retrieval-mode", "bm25",
        "--skip-embedding",
        "--cache-dir", str(tmp_path / "cuad-cache"),
        "--output", str(output_path),
    ])

    assert exit_code == 0
    assert output_path.exists()
    manifest_path = output_path.with_suffix(".manifest.json")
    assert manifest_path.exists()
    result = json.loads(output_path.read_text(encoding="utf-8"))
    assert result["question_count"] == 1
    assert result["answerable_questions"] == 1
    # Only the contract referenced by the selected question is indexed.
    assert result["stored_memories"] == 2
    assert result["aggregate_metrics"]["chunk"]["hit_at_k"]["1"] == 1.0
    assert "atticus_official_compatible_metrics" in result
    assert result["atticus_official_compatible_metrics"]["question_count"] == 1
    nbest_path = output_path.parent / "cuad_atticus" / "nbest_predictions_.json"
    assert nbest_path.exists()
    nbest = json.loads(nbest_path.read_text(encoding="utf-8"))
    assert list(nbest) == ["q-a1"]
    assert fake_settings.DB_PATH == "user-memory.sqlite"
    first_ingest_calls = fake_controller.remember_calls
    assert first_ingest_calls > 0

    # Re-running against the same corpus/cache should not ingest the corpus again.
    second_output = tmp_path / "results" / "cuad-second.json"
    exit_code = cuad_adapter.main([
        "--corpus", str(dataset_path),
        "--questions", str(dataset_path),
        "--limit", "1",
        "--retrieval-mode", "bm25",
        "--skip-embedding",
        "--cache-dir", str(tmp_path / "cuad-cache"),
        "--output", str(second_output),
    ])
    assert exit_code == 0
    assert fake_controller.remember_calls == first_ingest_calls


def test_ingest_chunks_persists_vector_index_once_after_all_batches():
    controller = _FakeController()
    vector_store = controller.system.vector_store

    stored = ingest_chunks(
        controller,
        ["a", "b", "c", "d", "e"],
        [{"i": i} for i in range(5)],
        batch_size=2,
        skip_embedding_build=False,
    )

    assert stored == 5
    assert vector_store.save_calls == 1


def test_ingest_chunks_reports_progress_and_resumes_from_checkpoint():
    controller = _FakeController()
    checkpoints = []
    stored = ingest_chunks(
        controller,
        ["a", "b", "c", "d", "e"],
        [{"i": i} for i in range(5)],
        batch_size=2,
        skip_embedding_build=True,
        start_at=2,
        progress_callback=lambda count, total, elapsed, rate: checkpoints.append(
            (count, total, elapsed, rate)
        ),
    )
    assert stored == 3
    assert [len(call[0]) for call in controller.calls] == [2, 1]
    assert checkpoints
    assert checkpoints[-1][0:2] == (5, 5)
    assert checkpoints[-1][2] >= 0
    assert checkpoints[-1][3] >= 0


def test_cache_manifest_is_atomic_and_identity_bound(tmp_path):
    from benchmark.cuad_adapter import _cache_identity, _read_manifest, _write_cache_manifest

    class Settings:
        EMBEDDING_MODEL = "test-embedder"
        VECTOR_DIM = 384

    identity = _cache_identity(
        900, 150, 36095, Settings, contract_id="a", contract_sha256="abc123",
    )
    path = tmp_path / "manifest.json"
    manifest = _write_cache_manifest(
        path, identity, complete=False, stored_memories=100, total_memories=36095
    )
    assert manifest["contract_sha256"] == "abc123"
    assert manifest["contract_id"] == "a"
    assert manifest["stored_memories"] == 100
    assert _read_manifest(path) == manifest
    assert not path.with_name(path.name + ".tmp").exists()


def test_swapping_to_a_fresh_contract_database_creates_the_schema(tmp_path):
    """A cold cache starts from an empty SQLite file; ingestion needs its tables."""
    from types import SimpleNamespace

    from benchmark.cuad_adapter import _activate_contract_database
    from cache.config import settings
    from db.facade import MemoryDB

    original = settings.DB_PATH
    settings.DB_PATH = str(tmp_path / "active.sqlite")
    try:
        db = MemoryDB()
        controller = SimpleNamespace(system=SimpleNamespace(db=db, inverted_index=None))
        _activate_contract_database(
            controller, tmp_path / "active.sqlite", None, settings, rebuild_inverted=False,
        )
        assert db.count() == 0  # raised "no such table: memories" before the fix
    finally:
        db._conn.close()
        settings.DB_PATH = original


def test_inverted_index_cache_round_trips_and_rejects_mismatches(tmp_path):
    from benchmark.cuad_adapter import load_inverted_cache, save_inverted_cache
    from retrieval.inverted_index import InvertedIndex

    rows = [{"id": i, "normalized_text": f"alpha beta gamma{i} beta"} for i in range(1, 6)]

    class DB:
        def fetch_all(self):
            return rows

    built = InvertedIndex(DB())
    built.build()
    path = tmp_path / "inverted.pkl"
    save_inverted_cache(built, path, 5)

    restored = InvertedIndex(DB())
    assert load_inverted_cache(restored, path, 5)
    assert restored.search("beta") == built.search("beta")
    assert restored.proximity_search(["alpha", "beta"], 1) == built.proximity_search(["alpha", "beta"], 1)

    assert not load_inverted_cache(InvertedIndex(DB()), path, 6)  # doc count changed
    assert not load_inverted_cache(InvertedIndex(DB()), tmp_path / "missing.pkl", 5)
