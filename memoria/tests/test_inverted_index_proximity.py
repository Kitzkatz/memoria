from retrieval.inverted_index import InvertedIndex


class _DB:
    def fetch_all(self):
        return [
            {"id": 1, "normalized_text": "change of control requires written consent"},
            {"id": 2, "normalized_text": "control over business change after a merger"},
            {"id": 3, "normalized_text": "written consent is required for assignment"},
            {"id": 4, "normalized_text": "change control"},
        ]


def test_proximity_search_exact_phrase_has_zero_slop():
    index = InvertedIndex(_DB())
    index.build()
    assert index.proximity_search(["written", "consent"], 0) == {1: 0, 3: 0}


def test_proximity_search_respects_order_and_slop():
    index = InvertedIndex(_DB())
    index.build()
    # "control ... change" is ordered and has two intervening tokens.
    assert index.proximity_search(["control", "change"], 2) == {2: 2}
    assert index.proximity_search(["control", "change"], 1) == {}
    # Reverse order must not match the same document.
    assert index.proximity_search(["change", "control"], 2) == {1: 1, 4: 0}


def test_proximity_search_rejects_missing_terms_and_empty_index():
    index = InvertedIndex(_DB())
    assert index.proximity_search(["change", "control"], 5) == {}
    index.build()
    assert index.proximity_search(["change", "nonexistent"], 5) == {}


def test_bm25_worker_applies_profile_boost_only_when_clause_matches():
    from blackboard.workers import BM25Worker

    class _Ranker:
        def score_ids(self, tokens, doc_ids):
            return {doc_id: 1.0 for doc_id in doc_ids}

    index = InvertedIndex(_DB())
    index.build()
    worker = BM25Worker(_Ranker(), index)
    result = worker.process({
        "tokens": ["written"],
        "weighted_phrases": [{
            "tokens": ["written", "consent"],
            "proximity": 0,
            "boost": 5,
        }],
        "limit": 20,
        "num_shards": 1,
    })
    scores = dict(result["candidates"])
    assert scores[1] == 6.0
    assert scores[3] == 6.0
