import math
from collections import Counter
from typing import List, Dict, Any, Optional


class BM25:
    """
    BM25 ranker with an explicit mapping between corpus positions and
    real memory/document IDs.

    BM25 internally stores documents by positional index because that is
    how the scoring arrays are organized. External callers should use
    memory IDs through score_ids().
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b

        # BM25 corpus is positional internally.
        self.corpus: List[List[str]] = []
        self.doc_lengths: List[int] = []
        self.avg_doc_length: float = 0.0
        self.idf: Dict[str, float] = {}
        self.doc_freq: Counter = Counter()

        # Explicit identity mapping:
        #
        # corpus position -> real memory/document ID
        # real memory/document ID -> corpus position
        #
        # This prevents BM25's positional indexes from being mistaken
        # for database memory IDs.
        self.doc_ids: List[Any] = []
        self.doc_id_to_index: Dict[Any, int] = {}

        self._built = False

    def build(
        self,
        corpus_tokens: List[List[str]],
        doc_ids: Optional[List[Any]] = None,
    ):
        """
        Build the BM25 index from tokenized documents.

        Args:
            corpus_tokens:
                Tokenized documents in corpus order.

            doc_ids:
                Optional real memory/document IDs corresponding to each
                corpus document.

                If omitted, corpus positions (0..N-1) are used as IDs
                for backward compatibility.
        """
        # Always reset the previous index completely before rebuilding.
        self.corpus = []
        self.doc_lengths = []
        self.avg_doc_length = 0.0
        self.idf = {}
        self.doc_freq = Counter()
        self.doc_ids = []
        self.doc_id_to_index = {}
        self._built = False

        if not corpus_tokens:
            self._built = True
            return

        if doc_ids is None:
            doc_ids = list(range(len(corpus_tokens)))

        if len(doc_ids) != len(corpus_tokens):
            raise ValueError(
                "BM25 build requires doc_ids to have the same length "
                "as corpus_tokens "
                f"(got {len(doc_ids)} IDs for {len(corpus_tokens)} documents)"
            )

        if len(set(doc_ids)) != len(doc_ids):
            raise ValueError("BM25 build requires unique document IDs")

        self.corpus = corpus_tokens
        self.doc_ids = list(doc_ids)
        self.doc_id_to_index = {
            doc_id: index
            for index, doc_id in enumerate(self.doc_ids)
        }

        self.doc_lengths = [len(doc) for doc in corpus_tokens]

        self.avg_doc_length = (
            sum(self.doc_lengths) / len(self.doc_lengths)
            if self.doc_lengths
            else 0.0
        )

        # Term frequency in corpus.
        self.doc_freq = Counter()

        for doc in corpus_tokens:
            for term in set(doc):
                self.doc_freq[term] += 1

        # Compute IDF.
        N = len(corpus_tokens)

        for term, df in self.doc_freq.items():
            self.idf[term] = math.log(
                (N - df + 0.5) / (df + 0.5) + 1.0
            )

        self._built = True

    def load_state(self, payload: Dict[str, Any]) -> None:
        corpus = [list(tokens or ()) for tokens in payload.get("corpus_tokens", [])]
        doc_ids = list(payload.get("doc_ids", []))
        if len(corpus) != len(doc_ids):
            raise ValueError("BM25 cache corpus/doc_ids length mismatch")
        if len(set(doc_ids)) != len(doc_ids):
            raise ValueError("BM25 cache contains duplicate document IDs")
        self.corpus = corpus
        self.doc_ids = doc_ids
        self.doc_id_to_index = {doc_id: index for index, doc_id in enumerate(doc_ids)}
        self.doc_lengths = [len(doc) for doc in corpus]
        self.avg_doc_length = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0
        self.idf = dict(payload.get("idf", {}))
        self.doc_freq = Counter()
        if "k1" in payload: self.k1 = float(payload["k1"])
        if "b" in payload: self.b = float(payload["b"])
        self._built = True

    def build_from_memories(self, memories: List[Dict[str, Any]]) -> int:
        """
        Build the index from stored memory rows, keyed by their real IDs.

        Rows without tokens are skipped. Returns the number of indexed rows.
        """
        memories = [
            memory
            for memory in memories
            if memory.get("tokens")
        ]

        self.build(
            [memory["tokens"] for memory in memories],
            doc_ids=[memory["id"] for memory in memories],
        )

        return len(memories)

    def _ensure_doc_freq(self) -> None:
        """Repair derived state missing from older BM25 cache files, once."""
        count = len(self.corpus)
        if len(self.doc_lengths) != count:
            self.doc_lengths = [len(document) for document in self.corpus]
        if len(self.doc_id_to_index) != count and len(self.doc_ids) == count:
            self.doc_id_to_index = {
                doc_id: index for index, doc_id in enumerate(self.doc_ids)
            }
        if count and not self.doc_freq:
            frequencies = Counter()
            for document in self.corpus:
                frequencies.update(set(document))
            self.doc_freq = frequencies
        if count and len(self.doc_ids) == count:
            self._built = True

    def _current_idf(self, term: str) -> Optional[float]:
        """Calculate IDF from current counts without rebuilding every term."""
        self._ensure_doc_freq()
        df = self.doc_freq.get(term, 0)
        count = len(self.corpus)
        if count == 0 or df == 0:
            return None
        return math.log((count - df + 0.5) / (df + 0.5) + 1.0)

    def add_memory(self, memory: Dict[str, Any]) -> bool:
        """Add one newly stored memory without rebuilding the whole corpus.

        Returns False when the row has no usable ID/tokens. Re-adding an
        existing ID replaces that document and rebuilds the current corpus,
        preventing duplicate IDs from corrupting the ID-to-position map.
        """
        if not isinstance(memory, dict):
            return False

        doc_id = memory.get("id")
        tokens = memory.get("tokens") or []
        if doc_id is None or not tokens:
            return False

        tokens = [str(token) for token in tokens if token]
        if not tokens:
            return False

        self._ensure_doc_freq()
        if len(self.doc_id_to_index) != len(self.corpus):
            self.doc_id_to_index = {
                existing_id: index
                for index, existing_id in enumerate(self.doc_ids)
            }
        self._built = True
        existing_index = self.doc_id_to_index.get(doc_id)
        if existing_index is not None:
            corpus = [list(doc) for doc in self.corpus]
            ids = list(self.doc_ids)
            corpus[existing_index] = tokens
            self.build(corpus, doc_ids=ids)
            return True

        if not self._built:
            self.build([tokens], doc_ids=[doc_id])
            return True

        previous_count = len(self.corpus)
        previous_total_length = self.avg_doc_length * previous_count
        self.doc_id_to_index[doc_id] = previous_count
        self.doc_ids.append(doc_id)
        self.corpus.append(tokens)
        self.doc_lengths.append(len(tokens))
        for term in set(tokens):
            self.doc_freq[term] += 1

        count = previous_count + 1
        self.avg_doc_length = (previous_total_length + len(tokens)) / count
        # Do not recalculate the entire vocabulary on every insert. IDF is
        # derived from doc_freq and the current corpus size at score time.
        self._built = True
        return True

    def remove_memory(self, doc_id: Any) -> bool:
        """Remove one document without rebuilding the corpus.

        Returns False when the ID is not in the corpus. Document
        frequencies are decremented for exactly the terms the document
        contained and the average length is recomputed exactly, so scores
        afterwards are bit-identical to a fresh build of the remaining
        documents (in the same order).
        """
        self._ensure_doc_freq()

        index = self.doc_id_to_index.get(doc_id)
        if index is None:
            return False

        for term in set(self.corpus[index]):
            remaining = self.doc_freq.get(term, 0) - 1
            if remaining > 0:
                self.doc_freq[term] = remaining
            else:
                self.doc_freq.pop(term, None)

        del self.corpus[index]
        del self.doc_ids[index]
        del self.doc_lengths[index]
        del self.doc_id_to_index[doc_id]

        for position in range(index, len(self.doc_ids)):
            self.doc_id_to_index[self.doc_ids[position]] = position

        count = len(self.doc_lengths)
        self.avg_doc_length = (sum(self.doc_lengths) / count) if count else 0.0
        self._built = True
        return True

    def score(self, query_tokens: List[str], doc_id: Any) -> float:
        """
        Compute BM25 score for a real memory/document ID.

        doc_id is resolved through the explicit ID -> corpus-position
        mapping. It is NOT assumed to be a corpus index.
        """
        self._ensure_doc_freq()
        if not self._built or not query_tokens:
            return 0.0

        corpus_index = self.doc_id_to_index.get(doc_id)

        if corpus_index is None:
            return 0.0

        doc = self.corpus[corpus_index]
        doc_len = self.doc_lengths[corpus_index]

        score = 0.0
        term_freq = Counter(doc)

        for term in query_tokens:
            idf = self._current_idf(term)

            if idf is None:
                continue

            tf = term_freq.get(term, 0)

            if tf == 0:
                continue

            numerator = tf * (self.k1 + 1.0)

            if self.avg_doc_length > 0.0:
                length_norm = (
                    1.0 - self.b
                    + self.b * (doc_len / self.avg_doc_length)
                )
            else:
                length_norm = 1.0

            denominator = tf + self.k1 * length_norm

            score += idf * (numerator / denominator)

        return score

    def get_scores(self, query_tokens: List[str]) -> List[float]:
        """
        Return BM25 scores for all documents in corpus order.

        This preserves the legacy positional return format.

        For retrieval/candidate scoring using real memory IDs, prefer
        score_ids().
        """
        if not self._built or not query_tokens:
            return [0.0] * len(self.corpus)

        return [
            self._score_index(query_tokens, index)
            for index in range(len(self.corpus))
        ]

    def score_ids(
        self,
        query_tokens: List[str],
        doc_ids: List[Any],
    ) -> Dict[Any, float]:
        """
        Compute BM25 scores for specific real memory/document IDs only.

        This avoids scoring the entire corpus and preserves the distinction
        between database IDs and BM25's internal corpus positions.
        """
        if not doc_ids:
            return {}

        if not self._built or not query_tokens:
            return {
                doc_id: 0.0
                for doc_id in doc_ids
            }

        # Everything that does not depend on the document is computed once
        # per call instead of once per (document, term). The per-term
        # arithmetic below is operation-for-operation the same as
        # _score_index(), so scores are bit-identical.
        self._ensure_doc_freq()

        idf_by_term = {}
        plan = []
        for term in query_tokens:
            if term not in idf_by_term:
                idf_by_term[term] = self._current_idf(term)
            idf = idf_by_term[term]
            if idf is not None:
                plan.append((term, idf))

        results = {}

        if not plan:
            for doc_id in doc_ids:
                results[doc_id] = 0.0
            return results

        corpus = self.corpus
        doc_lengths = self.doc_lengths
        index_of = self.doc_id_to_index
        corpus_size = len(corpus)
        k1 = self.k1
        b = self.b
        avg_len = self.avg_doc_length
        k1_plus_1 = k1 + 1.0

        for doc_id in doc_ids:
            corpus_index = index_of.get(doc_id)

            if corpus_index is None:
                results[doc_id] = 0.0
                continue

            if corpus_index < 0 or corpus_index >= corpus_size:
                results[doc_id] = 0.0
                continue

            term_freq = Counter(corpus[corpus_index])

            if avg_len > 0.0:
                length_norm = (
                    1.0 - b
                    + b * (doc_lengths[corpus_index] / avg_len)
                )
            else:
                length_norm = 1.0

            score = 0.0

            for term, idf in plan:
                tf = term_freq.get(term, 0)

                if tf == 0:
                    continue

                numerator = tf * k1_plus_1
                denominator = tf + k1 * length_norm
                score += idf * (numerator / denominator)

            results[doc_id] = score

        return results

    def _score_index(
        self,
        query_tokens: List[str],
        corpus_index: int,
    ) -> float:
        """
        Score a document by its internal corpus position.

        This is deliberately private. External callers should use score()
        or score_ids() with real document IDs.
        """
        self._ensure_doc_freq()
        if (
            not self._built
            or not query_tokens
            or corpus_index < 0
            or corpus_index >= len(self.corpus)
        ):
            return 0.0

        doc = self.corpus[corpus_index]
        doc_len = self.doc_lengths[corpus_index]

        score = 0.0
        term_freq = Counter(doc)

        for term in query_tokens:
            idf = self._current_idf(term)

            if idf is None:
                continue

            tf = term_freq.get(term, 0)

            if tf == 0:
                continue

            numerator = tf * (self.k1 + 1.0)

            if self.avg_doc_length > 0.0:
                length_norm = (
                    1.0 - self.b
                    + self.b * (doc_len / self.avg_doc_length)
                )
            else:
                length_norm = 1.0

            denominator = tf + self.k1 * length_norm

            score += idf * (numerator / denominator)

        return score
