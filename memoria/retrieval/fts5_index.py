"""
SQLite FTS5 lexical index (disk-resident BM25).

This is the storage/query layer behind the ``fts5_fusion`` and ``fts5_hydra``
worker plugins. It does NOT replace the in-memory BM25 / InvertedIndex pair;
those stay untouched and keep serving the legacy ``bm25`` / ``fusion`` /
``hydra`` workers.

Why FTS5 instead of a Python inverted index
-------------------------------------------
* Zero Python-heap index. Postings live in the same SQLite file as the
  memories, so RAM stays flat no matter how large the corpus gets.
* Nothing to rebuild when the active database is swapped (CUAD contracts,
  LongMemEval questions): the index travels inside the ``.sqlite`` file.
* Ranking is SQLite's native C ``bm25()``; there is no per-candidate Python
  scoring loop.

Tokens
------
The index is built from the ``memories.tokens`` column (the project's own
tokenizer output, stored as JSON) via SQLite's ``json_each``. Memories and
queries are therefore split exactly the way the legacy BM25 splits them,
including the CJK bigram scheme. The FTS5 tokenizer is configured so it
never re-splits those tokens (``_`` is kept as a token character, accents
are not folded).

Tombstone NULL semantics
------------------------
The base ``memories`` table may store ``tombstone`` as ``NULL`` rather than
``0`` (the column default is not guaranteed on every schema variant). In
SQLite, ``NULL = 0`` evaluates to ``NULL`` (falsey), so any filter written
as ``WHERE tombstone = 0`` silently matches nothing. Every tombstone check
in this module therefore uses ``COALESCE(tombstone, 0)``. If you add new
queries against ``memories`` elsewhere, do the same.

Sync
----
When ``memories`` is a real table, three triggers keep the index current for
every ingestion path (insert, insert_many, update of tokens/tombstone,
delete). They are only created when an FTS5 worker is actually enabled, so
users who never enable the plugins pay nothing at ingest time.

When ``memories`` is a *view* — which is the case whenever ``sqlite-zstd``
compression wraps the base table — SQLite refuses to attach triggers to it.
In that mode ``ensure_fts5`` skips trigger creation, and the index is
maintained by explicit ``backfill_fts5`` calls at ingestion boundaries. Bulk
ingest paths should call ``backfill_fts5`` once per shard rather than per row.

BM25 differences from the legacy ranker (expected, documented)
--------------------------------------------------------------
FTS5 uses k1=1.2, b=0.75 and its own IDF, which clamps terms present in at
least half of all documents to ~0. ``NEAR`` phrase clauses are unordered.
Absolute scores therefore differ from ``BM25``; ranks are comparable.
"""

from __future__ import annotations

import threading
import json
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from cache.config import settings
from core.logger import debug

FTS_TABLE = "memories_fts"
_VOCAB_TABLE = "temp.memories_fts_vocab"
_TOKENIZER = "unicode61 remove_diacritics 0 tokenchars '_'"

_TRIGGERS = (
    (
        "memories_fts_ai",
        f"""
        CREATE TRIGGER IF NOT EXISTS memories_fts_ai
        AFTER INSERT ON memories
        WHEN COALESCE(new.tombstone, 0) = 0
        BEGIN
            INSERT INTO {FTS_TABLE}(rowid, tok)
            VALUES (
                new.id,
                (SELECT group_concat(value, ' ') FROM json_each(new.tokens))
            );
        END
        """,
    ),
    (
        "memories_fts_ad",
        f"""
        CREATE TRIGGER IF NOT EXISTS memories_fts_ad
        AFTER DELETE ON memories
        BEGIN
            DELETE FROM {FTS_TABLE} WHERE rowid = old.id;
        END
        """,
    ),
    (
        "memories_fts_au",
        f"""
        CREATE TRIGGER IF NOT EXISTS memories_fts_au
        AFTER UPDATE OF tokens, tombstone ON memories
        BEGIN
            DELETE FROM {FTS_TABLE} WHERE rowid = old.id;
            INSERT INTO {FTS_TABLE}(rowid, tok)
            SELECT
                new.id,
                (SELECT group_concat(value, ' ') FROM json_each(new.tokens))
            WHERE COALESCE(new.tombstone, 0) = 0;
        END
        """,
    ),
)

_BACKFILL_SQL = f"""
    INSERT INTO {FTS_TABLE}(rowid, tok)
    SELECT id, (SELECT group_concat(value, ' ') FROM json_each(memories.tokens))
    FROM memories
    WHERE COALESCE(tombstone, 0) = 0
"""


def is_fts5_internal_table(name: str) -> bool:
    """True for the FTS5 table and its shadow tables.

    Generic "wipe every table" helpers must skip these: deleting rows from a
    shadow table (``memories_fts_data`` / ``_idx`` / ``_docsize`` / ``_config``)
    corrupts the index. Clearing ``memories`` already empties the index through
    the delete trigger, and ``ensure_fts5`` repairs any drift.
    """
    return name == FTS_TABLE or name.startswith(FTS_TABLE + "_")


def _setting(name: str, default: Any) -> Any:
    try:
        return getattr(settings, name, default)
    except Exception:
        return default


def _quote(token: str) -> str:
    return '"' + str(token).replace('"', '""') + '"'


def _table_exists(conn, name: str, schema: str = "main") -> bool:
    row = conn.execute(
        f"SELECT 1 FROM {schema}.sqlite_master WHERE type='table' AND name=?",
        (name,),
    ).fetchone()
    return row is not None


def _is_view(conn, name: str, schema: str = "main") -> bool:
    """True when ``name`` exists as a view in ``schema``.

    sqlite-zstd compression wraps the base table in a view to expose
    decompressed rows, so ``memories`` is a view in compression mode. SQLite
    forbids triggers on views, which is the reason this check exists.
    """
    row = conn.execute(
        f"SELECT 1 FROM {schema}.sqlite_master WHERE type='view' AND name=?",
        (name,),
    ).fetchone()
    return row is not None


def _live_count(conn) -> int:
    return int(
        conn.execute(
            "SELECT COUNT(*) FROM memories WHERE COALESCE(tombstone, 0) = 0"
        ).fetchone()[0]
    )


def _fts_count(conn) -> int:
    return int(conn.execute(f"SELECT COUNT(*) FROM {FTS_TABLE}").fetchone()[0])


def ensure_fts5(
    conn,
    lock=None,
    backfill: Optional[bool] = None,
) -> Dict[str, Any]:
    """Create/repair the FTS5 index on ``conn``.

    ``backfill=False`` creates the FTS table and trigger infrastructure without
    scanning the existing memories table. Bulk-ingest adapters can then index
    committed batches incrementally.

    When ``backfill`` is omitted, ``DEFER_FTS5_BUILD`` controls the behavior.
    The default remains the historical eager repair/rebuild behavior.
    """
    lock = lock or threading.RLock()
    if backfill is None:
        backfill = not bool(_setting("DEFER_FTS5_BUILD", False))

    created = rebuilt = False
    triggered = False

    with lock:
        if not _table_exists(conn, FTS_TABLE):
            conn.execute(
                f'CREATE VIRTUAL TABLE {FTS_TABLE} USING fts5(tok, tokenize="{_TOKENIZER}")'
            )
            created = True

        is_view = _is_view(conn, "memories")
        if is_view:
            # sqlite-zstd active: triggers on the view are impossible.
            debug("[FTS5] memories is a view (compression active); skipping triggers")
        else:
            for _name, ddl in _TRIGGERS:
                conn.execute(ddl)
            triggered = True

        live = _live_count(conn)
        indexed = _fts_count(conn)

        if backfill and (created or indexed != live):
            # Preserve established repair semantics for ordinary callers.
            # Deferred bulk ingestion deliberately avoids this unbounded SQL.
            conn.execute(f"DELETE FROM {FTS_TABLE}")
            conn.execute(_BACKFILL_SQL)
            conn.execute(f"INSERT INTO {FTS_TABLE}({FTS_TABLE}) VALUES('optimize')")
            rebuilt = not created
            indexed = live

        conn.commit()

    if created or rebuilt:
        debug(
            f"[FTS5] index {'created' if created else 'rebuilt'}: {indexed} memories"
            f" (triggers={'on' if triggered else 'off'}, backfill={'on' if backfill else 'deferred'})"
        )

    return {
        "created": created,
        "rebuilt": rebuilt,
        "indexed": indexed,
        "live": live,
        "triggered": triggered,
        "deferred": not backfill,
        "view": is_view,
    }


def backfill_fts5(conn, lock=None, batch_size: int = 5000) -> int:
    """Append committed memories to the FTS index in bounded transactions.

    In compressed-view mode triggers cannot maintain the index, so bulk ingestion calls
    this after each durable SQLite ingestion checkpoint. The maximum indexed
    rowid is a safe resume cursor for that serialized append-only ingestion
    path: each call drains all visible IDs above the cursor before the next
    ingestion batch is committed. Each batch commits independently, so an
    interrupted call resumes from the last successfully indexed batch.

    Returns the number of rows indexed in this call.
    """
    lock = lock or threading.RLock()
    try:
        batch_size = int(batch_size)
    except (TypeError, ValueError) as exc:
        raise ValueError("batch_size must be a positive integer") from exc
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    with lock:
        if not _table_exists(conn, FTS_TABLE):
            raise RuntimeError("FTS5 table is missing; call ensure_fts5() first")

        last = int(
            conn.execute(
                f"SELECT COALESCE(MAX(rowid), 0) FROM {FTS_TABLE}"
            ).fetchone()[0]
        )

        total = 0
        while True:
            # Keep token expansion and FTS insertion inside SQLite. The previous
            # SELECT + fetchall + executemany path copied every token string
            # through Python and used REPLACE semantics (delete + insert) for
            # rows that are new by construction. The bounded subquery selects
            # at most batch_size source rows; its LIMIT prevents an unbounded
            # materialization while the outer INSERT writes directly to FTS5.
            conn.execute(
                f"""
                INSERT INTO {FTS_TABLE}(rowid, tok)
                SELECT batch.id,
                       COALESCE((
                           SELECT group_concat(value, ' ')
                           FROM json_each(batch.tokens)
                       ), '')
                FROM (
                    SELECT id, tokens
                    FROM memories
                    WHERE COALESCE(tombstone, 0) = 0 AND id > ?
                    ORDER BY id
                    LIMIT ?
                ) AS batch
                ORDER BY batch.id
                """,
                (last, batch_size),
            )
            inserted = int(conn.execute("SELECT changes()").fetchone()[0])
            if inserted <= 0:
                # Even an INSERT that adds nothing opens a transaction. Left open, it makes
                # the next ingestion batch fail (triggers keep the index current, so this
                # is the normal path without compression).
                conn.commit()
                break

            # FTS5 rowids are the durable resume cursor. This is an indexed
            # MAX(rowid) lookup; it also avoids transporting token payloads to
            # Python merely to discover the last ID in the bounded batch.
            last = int(
                conn.execute(
                    f"SELECT MAX(rowid) FROM {FTS_TABLE}"
                ).fetchone()[0]
            )
            total += inserted
            conn.commit()

        if total:
            debug(f"[FTS5] backfilled {total} rows")
        return total


def drop_fts5(conn, lock=None) -> None:
    """Remove the FTS5 index and its triggers (undo of ``ensure_fts5``).

    Use this if you stop using the fts5_* workers and no longer want inserts to
    maintain the index.
    """
    lock = lock or threading.RLock()
    with lock:
        for name, _ddl in _TRIGGERS:
            conn.execute(f"DROP TRIGGER IF EXISTS {name}")
        conn.execute("DROP TABLE IF EXISTS temp.memories_fts_vocab")
        conn.execute(f"DROP TABLE IF EXISTS {FTS_TABLE}")
        conn.commit()


def ensure_for_system(system) -> Optional[Dict[str, Any]]:
    """Adapter hook: make sure the active DB has a current FTS5 index.

    A no-op unless an ``fts5_*`` worker plugin is loaded, so adapters can call
    it unconditionally after swapping/loading a database.
    """
    plugins = getattr(system, "worker_plugins", None) or {}
    if not any(name.startswith("fts5_") for name in plugins):
        return None
    db = getattr(system, "db", None)
    if db is None:
        return None
    return ensure_fts5(db.conn, db.lock)


class Fts5Index:
    """Query side. Holds no corpus data, only a few scalars per connection."""

    def __init__(self, db):
        self.db = db
        self._conn_ref = None
        self._vocab_ready = False
        self._doc_count_key: Optional[Tuple[int, int]] = None
        self._doc_count = 0

    # ------------------------------------------------------------------

    def _connection(self):
        conn = self.db.conn
        if conn is not self._conn_ref:
            # New connection object (database swapped): verify/repair once.
            ensure_fts5(conn, self.db.lock)
            self._conn_ref = conn
            self._vocab_ready = False
            self._doc_count_key = None
        return conn

    def _ensure_vocab(self, conn) -> None:
        if self._vocab_ready:
            return
        if not _table_exists(conn, "memories_fts_vocab", "temp"):
            conn.execute(
                "CREATE VIRTUAL TABLE temp.memories_fts_vocab "
                f"USING fts5vocab(main, {FTS_TABLE}, 'row')"
            )
        self._vocab_ready = True

    def _total_docs(self, conn) -> int:
        key = (id(conn), conn.total_changes)
        if key != self._doc_count_key:
            self._doc_count = _fts_count(conn)
            self._doc_count_key = key
        return self._doc_count

    # ------------------------------------------------------------------

    def _prune_common(self, conn, terms: List[str]) -> List[str]:
        """Optionally drop very common terms (document frequency >= ratio * N).

        Their postings are the longest in the index, so skipping them cuts
        query time several-fold on natural-language questions. FTS5 already
        weights terms in >= half the documents at ~0, but those near-zero
        contributions still break ties, and the legacy BM25 does weight them,
        so pruning moves the ordering away from the legacy ranker. Off by
        default; enable with FTS5_PRUNE_COMMON_TERMS and A/B it. If every
        term is that common, all are kept.
        """
        if len(terms) < 2 or not _setting("FTS5_PRUNE_COMMON_TERMS", False):
            return terms
        total = self._total_docs(conn)
        if total < 8:
            return terms
        self._ensure_vocab(conn)
        marks = ",".join("?" for _ in terms)
        df = {
            row[0]: row[1]
            for row in conn.execute(
                f"SELECT term, doc FROM {_VOCAB_TABLE} WHERE term IN ({marks})",
                [t.lower() for t in terms],
            )
        }
        try:
            ratio = float(_setting("FTS5_PRUNE_DF_RATIO", 0.5))
        except (TypeError, ValueError):
            ratio = 0.5
        kept = [t for t in terms if df.get(t.lower(), 0) < total * ratio]
        return kept or terms

    # ------------------------------------------------------------------

    @staticmethod
    def _ordered_phrase_slop(document_tokens: Sequence[str], phrase_tokens: Sequence[str]) -> Optional[int]:
        if not document_tokens or not phrase_tokens: return None
        normalized = [str(token).casefold() for token in document_tokens]
        positions = {}
        for index, token in enumerate(normalized): positions.setdefault(token, []).append(index)
        phrase_positions = [positions.get(str(token).casefold(), []) for token in phrase_tokens]
        if any(not values for values in phrase_positions): return None
        import bisect
        best = None
        for first in phrase_positions[0]:
            previous, total, valid = first, 0, True
            for later in phrase_positions[1:]:
                offset = bisect.bisect_right(later, previous)
                if offset >= len(later): valid = False; break
                current = later[offset]; total += current - previous - 1; previous = current
            if valid and (best is None or total < best):
                best = total
                if best == 0: break
        return best

    def search(self, tokens: Sequence[str], limit: int,
               weighted_phrases: Optional[Iterable[Dict[str, Any]]] = None
               ) -> Tuple[List[Tuple[int, float]], Dict[str, Any]]:
        limit = max(0, int(limit))
        if limit == 0: return [], {"terms": 0, "pruned_terms": 0, "phrase_clauses": 0}
        max_terms = max(1, int(_setting("FTS5_MAX_QUERY_TERMS", 64)))
        terms, seen = [], set()
        for token in tokens or ():
            token = str(token).strip()
            if token and token not in seen: seen.add(token); terms.append(token)
            if len(terms) >= max_terms: break
        info = {"terms": len(terms), "pruned_terms": 0, "phrase_clauses": 0}
        clauses = []
        for clause in weighted_phrases or ():
            phrase = [str(t).strip() for t in (clause.get("tokens") or []) if str(t).strip()]
            if len(phrase) < 2: continue
            try: slop = max(0, int(clause.get("proximity", 0))); boost = max(0.0, float(clause.get("boost", 1.0)))
            except (TypeError, ValueError): slop, boost = 0, 1.0
            expr = "NEAR(" + " ".join(_quote(t) for t in phrase) + f", {slop})"
            clauses.append((expr, phrase, boost, slop))
        if not terms and not clauses: return [], info
        with self.db.lock:
            conn = self._connection()
            active = self._prune_common(conn, terms) if terms else []
            info["pruned_terms"] = len(terms) - len(active)
            scores = {}
            if active:
                match = " OR ".join(_quote(t) for t in active)
                rows = conn.execute(f"SELECT rowid, rank FROM {FTS_TABLE} WHERE {FTS_TABLE} MATCH ? ORDER BY rank LIMIT ?", (match, limit)).fetchall()
                scores.update({int(row[0]): -float(row[1]) for row in rows})
            phrase_hits = []
            for expr, phrase, boost, slop in clauses:
                rows = conn.execute(f"SELECT rowid, rank FROM {FTS_TABLE} WHERE {FTS_TABLE} MATCH ? ORDER BY rank LIMIT ?", (expr, limit)).fetchall()
                phrase_hits.extend((int(row[0]), -float(row[1]), phrase, boost, slop) for row in rows)
            phrase_ids = sorted({hit[0] for hit in phrase_hits}); documents = {}
            for offset in range(0, len(phrase_ids), 500):
                batch = phrase_ids[offset:offset+500]; marks = ",".join("?" for _ in batch)
                for row in conn.execute(f"SELECT id,tokens FROM memories WHERE id IN ({marks})", batch).fetchall():
                    raw = row[1]
                    if isinstance(raw, str):
                        try: raw = json.loads(raw)
                        except (TypeError, ValueError): raw = raw.split()
                    documents[int(row[0])] = list(raw or [])
            for memory_id, phrase_score, phrase, boost, slop in phrase_hits:
                actual = self._ordered_phrase_slop(documents.get(memory_id, ()), phrase)
                if actual is None or actual > slop: continue
                if memory_id not in scores: scores[memory_id] = phrase_score
                if boost > 0: scores[memory_id] += boost / (1.0 + actual)
            if phrase_hits: info["phrase_clauses"] = len(clauses)

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ranked[: int(limit)], info


