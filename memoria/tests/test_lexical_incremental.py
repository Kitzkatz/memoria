import random
from types import SimpleNamespace

from _helpers import require
from blackboard.workers import BM25Worker, _shard_filter
from ranking.bm25_ranker import BM25
from retrieval.inverted_index import InvertedIndex

VOCAB = [f"w{i}" for i in range(40)]


def make_docs(n, seed=1):
    rng = random.Random(seed)
    return [
        {"id": i, "tokens": [rng.choice(VOCAB) for _ in range(rng.randint(2, 30))]}
        for i in range(1, n + 1)
    ]


def build(docs):
    ranker = BM25()
    ranker.build_from_memories([dict(d, tokens=list(d["tokens"])) for d in docs])
    return ranker


def queries(n=25, seed=2):
    rng = random.Random(seed)
    return [[rng.choice(VOCAB + ["absent_term"]) for _ in range(rng.randint(1, 6))] for _ in range(n)]


def same_scores(a, b, ids):
    for q in queries():
        for i in ids:
            if a.score(q, i) != b.score(q, i):
                return False
    return True


# ---------------------------------------------------------------- BM25

def test_bm25_score_ids_is_bit_identical_to_per_document_score():
    docs = make_docs(150)
    ranker = build(docs)
    ids = [d["id"] for d in docs] + [9999]   # include an unknown id
    for q in queries():
        batch = ranker.score_ids(q, ids)
        for i in ids:
            require(batch[i] == ranker.score(q, i), f"score_ids != score for {i} / {q}")
    require(ranker.score_ids(["w1"], []) == {}, "no ids")
    require(all(v == 0.0 for v in ranker.score_ids(["absent_term"], [1, 2]).values()), "unknown terms score 0")
    require(BM25().score_ids(["w1"], [1]) == {1: 0.0}, "unbuilt ranker scores 0")


def test_bm25_remove_memory_equals_a_fresh_build():
    docs = make_docs(60)
    ranker = build(docs)

    removed = [3, 17, 60, 1]
    for doc_id in removed:
        require(ranker.remove_memory(doc_id) is True, f"removed {doc_id}")
    remaining = [d for d in docs if d["id"] not in removed]
    fresh = build(remaining)

    require(ranker.doc_ids == fresh.doc_ids and ranker.corpus == fresh.corpus, "same corpus in the same order")
    require(dict(ranker.doc_freq) == dict(fresh.doc_freq), "document frequencies match")
    require(ranker.doc_id_to_index == fresh.doc_id_to_index, "id -> position map matches")
    require(ranker.avg_doc_length == fresh.avg_doc_length, "average length is exactly equal")
    require(same_scores(ranker, fresh, [d["id"] for d in remaining]), "scores are bit-identical to a rebuild")
    require(ranker.score(["w1"], 3) == 0.0, "removed docs no longer score")


def test_bm25_remove_unknown_and_everything():
    docs = make_docs(5)
    ranker = build(docs)
    require(ranker.remove_memory(12345) is False, "unknown id")
    for d in docs:
        require(ranker.remove_memory(d["id"]), "remove")
    require(ranker.avg_doc_length == 0.0 and not ranker.corpus, "empty corpus is consistent")
    require(ranker.add_memory({"id": 99, "tokens": ["w1", "w2"]}) is True, "can add after emptying")
    require(ranker.score(["w1"], 99) > 0, "and score")


def test_bm25_remove_then_add_matches_replacement():
    docs = make_docs(30)
    ranker = build(docs)
    ranker.remove_memory(10)
    ranker.add_memory({"id": 10, "tokens": ["w1", "w1", "w2"]})

    changed = [dict(d, tokens=["w1", "w1", "w2"]) if d["id"] == 10 else d for d in docs]
    fresh = build(changed)
    require(dict(ranker.doc_freq) == dict(fresh.doc_freq), "document frequencies")
    require(same_scores(ranker, fresh, [d["id"] for d in docs]), "scores equal a fresh build of the edited corpus")


# ------------------------------------------------------------- inverted

class RowsDB:
    def __init__(self, rows):
        self.rows = {r["id"]: r for r in rows}

    def fetch_all(self):
        return [self.rows[i] for i in sorted(self.rows)]

    def fetch(self, mem_id):
        return self.rows.get(mem_id)

    def fetch_many(self, ids):
        return {i: self.rows[i] for i in ids if i in self.rows}


def rows_from(docs):
    return [{"id": d["id"], "normalized_text": " ".join(d["tokens"])} for d in docs]


def state(index):
    return (
        {t: list(p) for t, p in index.index.items()},
        {t: {d: list(pos) for d, pos in docs.items()} for t, docs in index.positional_index.items()},
        dict(index.document_frequency),
        {t: list(s) for t, s in index.skip_lists.items()},
        set(index._indexed_ids),
    )


def test_inverted_remove_memory_equals_a_rebuild():
    rows = rows_from(make_docs(120, seed=5))
    db = RowsDB(rows)
    index = InvertedIndex(db)
    index.build()

    for mem_id in (7, 33, 120, 1, 64):
        require(index.remove_memory(mem_id) is True, f"removed {mem_id}")
        del db.rows[mem_id]

    fresh = InvertedIndex(RowsDB(list(db.rows.values())))
    fresh.build()
    require(state(index) == state(fresh), "postings, positions, df, skip lists and ids all match a rebuild")
    require(7 not in index.search("w1") and 7 not in index.positional_index.get("w1", {}), "gone from every structure")


def test_inverted_remove_unknown_id_and_term_cleanup():
    db = RowsDB([{"id": 1, "normalized_text": "unique solo"}, {"id": 2, "normalized_text": "shared words"},
                 {"id": 3, "normalized_text": "shared again"}])
    index = InvertedIndex(db)
    index.build()
    require(index.remove_memory(99) is False, "unknown id")
    require(index.remove_memory(1) is True, "remove")
    require(not index.has_term("unique") and "unique" not in index.document_frequency, "orphaned terms disappear")
    require(index.document_frequency["shared"] == 2, "shared terms keep their other documents")


def test_inverted_remove_then_add_replaces_a_document():
    rows = rows_from(make_docs(40, seed=8))
    db = RowsDB(rows)
    index = InvertedIndex(db)
    index.build()

    db.rows[9] = {"id": 9, "normalized_text": "brand new words w1 w1"}
    index.remove_memory(9)
    index.add_memory(db.rows[9])

    fresh = InvertedIndex(RowsDB(list(db.rows.values())))
    fresh.build()
    require(state(index) == state(fresh), "replace == rebuild")


# --------------------------------------------------------------- sharding

class FakeInverted:
    def __init__(self, docs):
        self.postings = {}
        for d in docs:
            for t in set(d["tokens"]):
                self.postings.setdefault(t, []).append(d["id"])

    def search(self, term):
        return self.postings.get(term, [])


def test_sharding_before_scoring_returns_exactly_what_sharding_after_scoring_did():
    docs = make_docs(300, seed=11)
    ranker = build(docs)
    worker = BM25Worker(ranker, FakeInverted(docs))
    query = ["w1", "w2", "w3", "w2"]

    full = worker.process({"tokens": query, "limit": 1000, "shard_id": 0, "num_shards": 1})
    all_scored = full["candidates"]
    require(len(all_scored) > 100, "enough candidates to make the test meaningful")

    seen = []
    for shard in range(3):
        out = worker.process({"tokens": query, "limit": 40, "shard_id": shard, "num_shards": 3})
        expected = _shard_filter(all_scored, lambda c: c[0], shard, 3)
        expected.sort(key=lambda c: (-c[1], c[0]))
        require(out["candidates"] == expected[:40], f"shard {shard}: same ids, same scores, same order")
        require(out["diagnostics"]["candidate_count"] == len(all_scored), "candidate_count still reports the pre-shard total")
        seen.extend(c[0] for c in _shard_filter(all_scored, lambda c: c[0], shard, 3))

    require(sorted(seen) == sorted(c[0] for c in all_scored), "the shards partition the candidates")


def test_bm25_worker_error_shapes_are_unchanged():
    docs = make_docs(5)
    worker = BM25Worker(build(docs), FakeInverted(docs))
    require(worker.process({"tokens": [], "limit": 5})["error"] == "No tokens provided", "no tokens")
    require(worker.process({"tokens": ["absent_term"], "limit": 5})["error"] == "No candidates found", "no candidates")
    require(worker.process({"tokens": ["w1"], "limit": 0})["count"] == 0, "limit 0")
