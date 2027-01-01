import math
from collections import Counter
from typing import List, Dict, Optional, Set, Iterable


class TFIDF:
    def __init__(self):
        self.idf: Dict[str, float] = {}
        self.corpus_size = 0
        self._document_frequency = Counter()
        self._indexed_ids: Set[int] = set()
        self._document_tokens: Dict[int, List[str]] = {}
        self._built = False

    def _refresh_idf(self):
        self.idf = {term: math.log((self.corpus_size + 1) / (df + 1)) + 1 for term, df in self._document_frequency.items()}

    def build(self, corpus_tokens: List[List[str]], doc_ids=None):
        self.idf.clear()
        self._document_frequency.clear()
        self._indexed_ids.clear()
        self._document_tokens.clear()
        self.corpus_size = 0
        if doc_ids is None: doc_ids = range(len(corpus_tokens))
        if len(corpus_tokens) != len(doc_ids):
            raise ValueError("corpus_tokens and doc_ids must have equal lengths")
        self.add_documents(doc_ids, corpus_tokens)
        self._refresh_idf()
        self._built = True

    def add_documents(self, doc_ids: Iterable[int], corpus_tokens: Iterable[List[str]]):
        doc_ids = list(doc_ids)
        corpus_tokens = list(corpus_tokens)
        if len(doc_ids) != len(corpus_tokens):
            raise ValueError("doc_ids and corpus_tokens must have equal lengths")
        for doc_id, tokens in zip(doc_ids, corpus_tokens):
            self.add_memory({"id": doc_id, "tokens": tokens})
        self._refresh_idf()
        self._built = True

    def add_memory(self, memory: Dict[str, object]) -> bool:
        """Insert or replace one document while maintaining exact document frequencies."""
        if not isinstance(memory, dict) or memory.get("id") is None:
            return False
        doc_id = int(memory["id"])
        tokens = memory.get("tokens") or []
        if isinstance(tokens, str):
            import json
            try:
                tokens = json.loads(tokens)
            except (TypeError, ValueError):
                tokens = tokens.split()
        tokens = [str(token) for token in tokens if token]
        if doc_id in self._indexed_ids:
            self.remove_document(doc_id)
        self._indexed_ids.add(doc_id)
        self._document_tokens[doc_id] = tokens
        self.corpus_size += 1
        self._document_frequency.update(set(tokens))
        self._built = True
        return True

    def remove_document(
        self, doc_id: int, terms: Optional[Iterable[str]] = None, *, refresh: bool = True
    ) -> bool:
        doc_id = int(doc_id)
        if doc_id not in self._indexed_ids:
            return False
        if terms is None:
            terms = self._document_tokens.get(doc_id, ())
        self._indexed_ids.remove(doc_id)
        self._document_tokens.pop(doc_id, None)
        self.corpus_size = max(0, self.corpus_size - 1)
        for term in set(terms or ()):
            if term in self._document_frequency:
                self._document_frequency[term] -= 1
                if self._document_frequency[term] <= 0:
                    del self._document_frequency[term]
        if refresh:
            self._refresh_idf()
        return True

    def remove_documents(self, doc_ids: Iterable[int], terms_by_id=None):
        terms_by_id = terms_by_id or {}
        changed = False
        for doc_id in doc_ids:
            changed = self.remove_document(
                doc_id, terms_by_id.get(int(doc_id)), refresh=False
            ) or changed
        if changed:
            self._refresh_idf()

    def tf(self, term: str, doc_tokens: List[str]) -> float:
        """Term frequency in a document."""
        if not doc_tokens:
            return 0.0
        return doc_tokens.count(term) / len(doc_tokens)

    def score(self, term: str, doc_tokens: List[str]) -> float:
        """TF/IDF score for a single term in a document."""
        if not self._built or term not in self._document_frequency:
            return 0.0
        df = self._document_frequency[term]
        idf = math.log((self.corpus_size + 1) / (df + 1)) + 1
        return self.tf(term, doc_tokens) * idf

    def document_score(self, query_tokens: List[str], doc_tokens: List[str]) -> float:
        """TF/IDF score for a document against a query."""
        if not self._built or not query_tokens or not doc_tokens:
            return 0.0

        # Pre-compute query terms set once
        query_terms = set(query_tokens)
        if not query_terms:
            return 0.0

        score = 0.0
        for term in query_terms:
            score += self.score(term, doc_tokens)

        return score / len(query_terms)

    def batch_document_scores(
        self,
        query_tokens: List[str],
        doc_tokens_list: List[List[str]]
    ) -> List[float]:
        """Compute TF/IDF scores for multiple documents at once."""
        if not self._built or not query_tokens or not doc_tokens_list:
            return [0.0] * len(doc_tokens_list)

        query_terms = set(query_tokens)
        if not query_terms:
            return [0.0] * len(doc_tokens_list)

        results = []
        for doc_tokens in doc_tokens_list:
            score = 0.0
            for term in query_terms:
                score += self.score(term, doc_tokens)
            results.append(score / len(query_terms))

        return results

    def get_idf(self, term: str) -> float:
        """Get IDF for a single term."""
        df = self._document_frequency.get(term)
        if not self._built or df is None: return 0.0
        return math.log((self.corpus_size + 1) / (df + 1)) + 1

    @property
    def built(self) -> bool:
        return self._built

    @property
    def num_terms(self) -> int:
        return len(self._document_frequency)
