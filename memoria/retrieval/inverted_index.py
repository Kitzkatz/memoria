import json
import bisect
from collections import defaultdict
from typing import List, Dict, Set, Optional, Union
import time

from core.logger import debug
from retrieval.tokenizer import tokenize


class InvertedIndex:
    def __init__(self, db, tokenizer=None):
        self.db = db
        self.tokenizer = tokenizer or tokenize
        self.index: Dict[str, List[int]] = {}
        self.positional_index: Dict[str, Dict[int, List[int]]] = {}
        self.document_frequency: Dict[str, int] = {}
        self.skip_lists: Dict[str, List[tuple]] = {}
        self._built = False
        self._indexed_ids = set()

    def build(self, memory_ids: Optional[List[int]] = None):
        """
        Build the inverted index from the database.
        Uses fetch_many to avoid double DB hits.

        Note: This builds the entire index in memory. For very large
        corpora (>100k documents), consider sharding the index.
        """
        start = time.perf_counter()

        # Clear existing index
        self.index.clear()
        self.positional_index.clear()
        self.document_frequency.clear()
        self.skip_lists.clear()
        self._indexed_ids.clear()

        if memory_ids is None:
            rows = self.db.fetch_all()
        else:
            rows_dict = self.db.fetch_many(memory_ids)
            rows = [rows_dict[mid] for mid in memory_ids if mid in rows_dict]

        if not rows:
            debug("[InvertedIndex] No rows to index")
            self._built = True
            return

        debug(f"[InvertedIndex] Building index on {len(rows)} documents...")

        for row in rows:
            mem_id = row["id"]
            self._indexed_ids.add(int(mem_id))
            text = row.get("normalized_text", row.get("text", ""))
            tokens = self.tokenizer(text)

            seen_terms = set()
            for position, token in enumerate(tokens):
                if not token:
                    continue

                # One posting per document/term; all occurrences remain in
                # the positional index for phrase and frequency queries.
                if token not in self.index:
                    self.index[token] = []
                if token not in seen_terms:
                    self.index[token].append(mem_id)
                    seen_terms.add(token)

                if token not in self.positional_index:
                    self.positional_index[token] = {}
                if mem_id not in self.positional_index[token]:
                    self.positional_index[token][mem_id] = []
                self.positional_index[token][mem_id].append(position)

        # Ensure every posting is ordered and contains one entry per document.
        for term, posting in self.index.items():
            posting.sort()

        # Compute document frequencies from unique-document postings.
        self.document_frequency = {
            term: len(docs) for term, docs in self.index.items()
        }

        self._built = True
        elapsed = (time.perf_counter() - start) * 1000
        debug(f"[InvertedIndex] Built index: {len(self.index)} terms, {elapsed:.2f}ms")

        # Build skip pointers automatically
        self.build_skips()

    def add_memory(self, memory) -> bool:
        """Index one newly inserted database row immediately.

        `memory` may be a row dictionary or a memory ID. Existing IDs are
        ignored because this operation is intended for a fresh insert; a
        full `build()` remains the update/reconciliation path.
        """
        if isinstance(memory, dict):
            row = memory
        else:
            row = self.db.fetch(memory)

        if not row or row.get("id") is None:
            return False

        mem_id = int(row["id"])
        if mem_id in self._indexed_ids:
            return False

        text = row.get("normalized_text") or row.get("text") or ""
        tokens = self.tokenizer(text)
        seen_terms = set()

        for position, token in enumerate(tokens):
            if not token:
                continue

            if token not in self.index:
                self.index[token] = []
            if token not in seen_terms:
                bisect.insort(self.index[token], mem_id)
                seen_terms.add(token)

            positions = self.positional_index.setdefault(token, {})
            positions.setdefault(mem_id, []).append(position)
            self.document_frequency[token] = len(self.index[token])

        self._indexed_ids.add(mem_id)
        self._built = True

        # Refresh skip pointers only for terms changed by this insertion.
        # Rebuilding every skip list on each store would turn repeated single
        # inserts into corpus-wide work.
        skip_interval = 4
        for token in seen_terms:
            posting = self.index[token]
            if len(posting) < skip_interval * 2:
                self.skip_lists.pop(token, None)
            else:
                self.skip_lists[token] = [
                    (posting[index], index)
                    for index in range(0, len(posting), skip_interval)
                ]
        return bool(tokens)

    def remove_memory(self, memory_id) -> bool:
        """Drop one document from the index without a full rebuild.

        Returns False when the ID was not indexed. The resulting index is
        identical to what build() would produce for the remaining rows
        (postings stay sorted, document frequencies and skip pointers are
        refreshed for exactly the terms that changed). The document's
        terms are found by scanning the positional index, O(vocabulary),
        which is far cheaper than re-tokenising every document.
        """
        mem_id = int(memory_id)

        if mem_id not in self._indexed_ids:
            return False

        skip_interval = 4
        touched = [
            term
            for term, docs in self.positional_index.items()
            if mem_id in docs
        ]

        for term in touched:
            docs = self.positional_index[term]
            del docs[mem_id]

            posting = self.index.get(term, [])
            position = bisect.bisect_left(posting, mem_id)
            if position < len(posting) and posting[position] == mem_id:
                del posting[position]

            if not posting:
                self.index.pop(term, None)
                self.positional_index.pop(term, None)
                self.document_frequency.pop(term, None)
                self.skip_lists.pop(term, None)
                continue

            self.document_frequency[term] = len(posting)

            if len(posting) < skip_interval * 2:
                self.skip_lists.pop(term, None)
            else:
                self.skip_lists[term] = [
                    (posting[index], index)
                    for index in range(0, len(posting), skip_interval)
                ]

        self._indexed_ids.discard(mem_id)
        return True

    def search(self, term: str) -> List[int]:
        """Return document IDs containing the term."""
        if not self._built or not term:
            return []
        return self.index.get(term, [])

    def has_term(self, term: str) -> bool:
        """Check if a term exists in the index."""
        return term in self.index

    def term_frequency(self, term: str, doc_id: int) -> int:
        """Get term frequency in a specific document."""
        if not self._built or term not in self.positional_index:
            return 0
        return len(self.positional_index[term].get(doc_id, []))

    def document_freq(self, term: str) -> int:
        """Get document frequency for a term."""
        return self.document_frequency.get(term, 0)

    def phrase_search(self, phrase_tokens: List[str]) -> List[int]:
        """Find documents containing a phrase (consecutive tokens in order)."""
        if not phrase_tokens or not self._built:
            return []

        # Get candidate documents from first token
        first_token = phrase_tokens[0]
        if first_token not in self.positional_index:
            return []

        candidates = set(self.positional_index[first_token].keys())

        # For each subsequent token, check positions
        for i, token in enumerate(phrase_tokens[1:], start=1):
            if token not in self.positional_index:
                return []

            # Filter candidates by position
            new_candidates = set()
            for mem_id in candidates:
                pos_lists = []
                for j, t in enumerate(phrase_tokens):
                    pos_lists.append(self.positional_index.get(t, {}).get(mem_id, []))
                if all(pos_lists) and self._has_consecutive(pos_lists):
                    new_candidates.add(mem_id)

            candidates = new_candidates
            if not candidates:
                return []

        return list(candidates)

    def proximity_search(self, phrase_tokens: List[str], max_slop: int = 0) -> Dict[int, int]:
        """Return matching document IDs mapped to their minimum ordered slop.

        Slop is the number of intervening tokens across the complete phrase.
        A value of zero is an exact consecutive phrase. Token order is always
        preserved; this is not an unordered AND query.
        """
        if not phrase_tokens or not self._built:
            return {}
        try:
            max_slop = max(0, int(max_slop))
        except (TypeError, ValueError):
            max_slop = 0

        postings = [self.positional_index.get(token, {}) for token in phrase_tokens]
        if any(not posting for posting in postings):
            return {}

        candidates = set(postings[0])
        for posting in postings[1:]:
            candidates.intersection_update(posting)
            if not candidates:
                return {}

        matches: Dict[int, int] = {}
        for doc_id in candidates:
            positions = [posting[doc_id] for posting in postings]
            best = max_slop + 1
            for first in positions[0]:
                previous = first
                total_slop = 0
                valid = True
                for later_positions in positions[1:]:
                    offset = bisect.bisect_right(later_positions, previous)
                    if offset >= len(later_positions):
                        valid = False
                        break
                    current = later_positions[offset]
                    total_slop += current - previous - 1
                    if total_slop > max_slop:
                        valid = False
                        break
                    previous = current
                if valid and total_slop < best:
                    best = total_slop
                    if best == 0:
                        break
            if best <= max_slop:
                matches[doc_id] = best
        return matches

    def _has_consecutive(self, pos_lists: List[List[int]]) -> bool:
        """Check if there are consecutive positions across lists."""
        if not pos_lists:
            return False

        # For each position in the first list
        for pos in pos_lists[0]:
            valid = True
            for i in range(1, len(pos_lists)):
                if pos + i not in pos_lists[i]:
                    valid = False
                    break
            if valid:
                return True
        return False

    def and_query(self, terms: List[str]) -> List[int]:
        """Boolean AND query across multiple terms."""
        if not terms or not self._built:
            return []

        result = set(self.search(terms[0]))
        for term in terms[1:]:
            result &= set(self.search(term))
            if not result:
                return []

        return list(result)

    def or_query(self, terms: List[str]) -> List[int]:
        """Boolean OR query across multiple terms."""
        if not terms or not self._built:
            return []

        result = set()
        for term in terms:
            result.update(self.search(term))
        return list(result)

    # ---------------------------------
    # Skip Pointers
    # ---------------------------------

    def build_skips(self, skip_interval: int = 4):
        """Build skip pointers for all posting lists."""
        if not self._built or not self.index:
            return

        self.skip_lists.clear()
        for term, posting in self.index.items():
            if len(posting) < skip_interval * 2:
                continue  # Not worth building skips for small lists

            skips = []
            for i in range(0, len(posting), skip_interval):
                skips.append((posting[i], i))
            self.skip_lists[term] = skips

        debug(f"[InvertedIndex] Built skip pointers for {len(self.skip_lists)} terms")

    def and_query_skip(self, terms: List[str]) -> List[int]:
        """
        Boolean AND query using skip pointers for faster intersection.
        """
        if not terms or not self._built:
            return []

        # Postings must stay sorted for bisect_left below.
        posting_lists = [sorted(set(self.index.get(term, []))) for term in terms]

        # Boolean AND: a term with no postings means no document can match.
        if not posting_lists or any(not pl for pl in posting_lists):
            return []

        # Sort by length for efficiency
        posting_lists.sort(key=len)

        # Use skip pointers if available
        if not self.skip_lists:
            self.build_skips()

        result = []
        base_list = posting_lists[0]
        other_lists = posting_lists[1:]

        for doc_id in base_list:
            found = True
            for other in other_lists:
                idx = bisect.bisect_left(other, doc_id)
                if idx == len(other) or other[idx] != doc_id:
                    found = False
                    break
            if found:
                result.append(doc_id)

        return result

    # ---------------------------------
    # Persistence
    # ---------------------------------

    def save(self, filepath: str):
        """Save the index to disk."""
        data = {
            'index': self.index,
            'positional_index': self.positional_index,
            'document_frequency': self.document_frequency,
            'skip_lists': self.skip_lists,
        }
        with open(filepath, 'w', encoding="utf-8") as f:
            json.dump(data, f)
        debug(f"[InvertedIndex] Saved to {filepath}")

    def load(self, filepath: str):
        """Load the index from disk."""
        with open(filepath, 'r', encoding="utf-8") as f:
            data = json.load(f)
        self.index = {term: [int(mem_id) for mem_id in postings] for term, postings in data['index'].items()}
        self.positional_index = {
            term: {int(mem_id): [int(pos) for pos in positions] for mem_id, positions in docs.items()}
            for term, docs in data['positional_index'].items()
        }
        self.document_frequency = {term: int(freq) for term, freq in data['document_frequency'].items()}
        self.skip_lists = {
            term: [tuple(int(value) for value in pointer) for pointer in pointers]
            for term, pointers in data.get('skip_lists', {}).items()
        }
        self._indexed_ids = {mem_id for docs in self.positional_index.values() for mem_id in docs}
        self._built = True
        debug(f"[InvertedIndex] Loaded from {filepath}")

    # ---------------------------------
    # Stats
    # ---------------------------------

    def stats(self) -> Dict[str, int]:
        """Return statistics about the index."""
        return {
            "terms": len(self.index),
            "documents": len(self._indexed_ids),
            "postings": sum(len(v) for v in self.index.values()),
            "skip_lists": len(self.skip_lists),
            "built": int(self._built),
        }

    @property
    def built(self) -> bool:
        return self._built
