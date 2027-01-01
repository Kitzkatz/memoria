"""Experimental BP128 lexical index backend.

A 128-value, fixed-bit-width posting codec. The artifact format is
architecture-neutral. ``_encode_postings`` / ``_decode_postings`` / ``search_reference``
are the portable pure-Python **reference**; an optional native library
(``native_codec``, runtime-dispatched SIMD) replaces the hot paths -- whole-list
decode, encode, document-length lookup -- and is required to produce byte-identical
artifacts and bit-identical scores. Without it everything still works.

The backend consumes standardized rows: ``{"id": int, "tokens": iterable[str]}``.
It builds an immutable index directory containing manifest.json, lexicon.json,
documents.bin, and postings.bin.

This is an experimental reference backend, not yet wired into Memoria's
production retrieval orchestration.
"""
from __future__ import annotations

import json
import math
import mmap
import os
import hashlib
import shutil
import sqlite3
import struct
import tempfile
from itertools import islice
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

from . import native_codec

FORMAT_VERSION = 1
BLOCK_SIZE = 128
DOC_RECORD = struct.Struct("<QI")  # uint64 document ID, uint32 token length
BLOCK_HEADER = struct.Struct("<BBH")  # doc delta width, tf width, reserved
MAX_U32 = (1 << 32) - 1
MAX_U64 = (1 << 64) - 1
MAX_SQLITE_ID = (1 << 63) - 1


class BP128Error(ValueError):
    """Invalid BP128 input or artifact."""


def _bit_width(values: Sequence[int]) -> int:
    maximum = max(values, default=0)
    if maximum < 0 or maximum > MAX_U32:
        raise BP128Error(f"BP128 values must be uint32, got {maximum}")
    return max(1, maximum.bit_length())


def pack_block(values: Sequence[int]) -> bytes:
    """Pack exactly 128 uint32 values into a width-prefixed BP128 block."""
    if len(values) != BLOCK_SIZE:
        raise BP128Error(f"BP128 block requires {BLOCK_SIZE} values")
    width = _bit_width(values)
    words = [0] * (4 * width)
    mask = (1 << width) - 1
    for i, raw in enumerate(values):
        value = int(raw)
        if value < 0 or value > MAX_U32 or value > mask:
            raise BP128Error(f"value {value} does not fit width {width}")
        bit = i * width
        word = bit >> 5
        shift = bit & 31
        words[word] |= (value << shift) & MAX_U32
        spill = shift + width - 32
        if spill > 0:
            words[word + 1] |= value >> (width - spill)
    return bytes((width,)) + struct.pack("<" + "I" * len(words), *words)


def unpack_block(data: bytes | memoryview, offset: int = 0) -> tuple[list[int], int]:
    """Decode one width-prefixed block; return values and next byte offset."""
    if offset < 0 or offset >= len(data):
        raise BP128Error("missing BP128 block width")
    width = data[offset]
    if not 1 <= width <= 32:
        raise BP128Error(f"invalid BP128 width {width}")
    byte_count = 4 * width * 4
    start = offset + 1
    end = start + byte_count
    if end > len(data):
        raise BP128Error("truncated BP128 block")
    words = struct.unpack_from("<" + "I" * (4 * width), data, start)
    mask = (1 << width) - 1
    values = []
    for i in range(BLOCK_SIZE):
        bit = i * width
        word = bit >> 5
        shift = bit & 31
        value = words[word] >> shift
        spill = shift + width - 32
        if spill > 0:
            value |= words[word + 1] << (width - spill)
        values.append(value & mask)
    return values, end


def _write_varint(stream, value: int) -> None:
    if value < 0 or value > MAX_U64:
        raise BP128Error(f"varint outside uint64 range: {value}")
    while value >= 0x80:
        stream.write(bytes(((value & 0x7F) | 0x80,)))
        value >>= 7
    stream.write(bytes((value,)))


def _read_varint(data: memoryview, offset: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while True:
        if offset >= len(data) or shift >= 70:
            raise BP128Error("truncated or oversized varint")
        byte = data[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            if value > MAX_U64:
                raise BP128Error("varint exceeds uint64")
            return value, offset
        shift += 7


def _encode_postings(postings: Sequence[tuple[int, int]]) -> bytes:
    """Encode sorted (doc_id, tf) pairs using BP128 blocks plus varint tails."""
    out = bytearray()
    previous = 0
    full = len(postings) // BLOCK_SIZE
    for block_no in range(full):
        block = postings[block_no * BLOCK_SIZE:(block_no + 1) * BLOCK_SIZE]
        deltas = []
        tfs = []
        for doc_id, tf in block:
            delta = int(doc_id) - previous
            if delta < 0 or delta > MAX_U32:
                raise BP128Error("document IDs must be ascending with uint32 deltas")
            if not 1 <= int(tf) <= MAX_U32:
                raise BP128Error("term frequency must be a positive uint32")
            deltas.append(delta)
            tfs.append(int(tf))
            previous = int(doc_id)
        doc_width = _bit_width(deltas)
        tf_width = _bit_width(tfs)
        out.extend(BLOCK_HEADER.pack(doc_width, tf_width, 0))
        out.extend(_pack_values_at_width(deltas, doc_width))
        out.extend(_pack_values_at_width(tfs, tf_width))
    for doc_id, tf in postings[full * BLOCK_SIZE:]:
        delta = int(doc_id) - previous
        if delta < 0:
            raise BP128Error("document IDs must be ascending")
        if not 1 <= int(tf) <= MAX_U32:
            raise BP128Error("term frequency must be a positive uint32")
        _write_varint_to_bytearray(out, delta)
        _write_varint_to_bytearray(out, int(tf))
        previous = int(doc_id)
    return bytes(out)


def _pack_values_at_width(values: Sequence[int], width: int) -> bytes:
    if len(values) != BLOCK_SIZE:
        raise BP128Error("internal block length error")
    words = [0] * (4 * width)
    mask = (1 << width) - 1
    for i, raw in enumerate(values):
        value = int(raw)
        if value < 0 or value > mask:
            raise BP128Error("value does not fit selected bit width")
        bit = i * width
        word = bit >> 5
        shift = bit & 31
        words[word] |= (value << shift) & MAX_U32
        spill = shift + width - 32
        if spill > 0:
            words[word + 1] |= value >> (width - spill)
    return struct.pack("<" + "I" * len(words), *words)


def _write_varint_to_bytearray(out: bytearray, value: int) -> None:
    if value < 0 or value > MAX_U64:
        raise BP128Error("tail value outside uint64 range")
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)


#: dense score accumulation (no sort) is used when the document table is small enough to allocate per query
#: (8 bytes/doc) and the query touches a meaningful share of it; otherwise ids are de-duplicated by sorting.
_DENSE_MAX_DOCS = 8_000_000
_DENSE_ALWAYS_BELOW = 262_144
_DOC_RECORD = None


def _doc_record_dtype():
    import numpy as np
    return np.dtype([("id", "<u8"), ("length", "<u4")])


_ENCODE_CHUNK = 1 << 18          # postings per native call (a multiple of 128): bounds memory per term


def _write_postings_stream_native(stream, rows: Iterable[tuple[int, int]], df: int) -> int:
    """Same bytes as the reference writer, produced by the native encoder in bounded chunks."""
    import numpy as np
    start = stream.tell()
    iterator = iter(rows)
    remaining = int(df)
    previous = 0

    def arrays(chunk):
        try:
            docs = np.fromiter((int(d) for d, _ in chunk), dtype=np.uint64, count=len(chunk))
            tfs = np.fromiter((int(t) for _, t in chunk), dtype=np.uint32, count=len(chunk))
        except OverflowError:
            for doc_id, tf in chunk:                     # report the same error the reference would
                if int(doc_id) < 0:
                    raise BP128Error("document IDs must be ascending with uint32 deltas")
                if not 1 <= int(tf) <= MAX_U32:
                    raise BP128Error("term frequency must be a positive uint32")
            raise
        return docs, tfs

    try:
        while remaining >= BLOCK_SIZE:
            take = min(_ENCODE_CHUNK, (remaining // BLOCK_SIZE) * BLOCK_SIZE)
            chunk = list(islice(iterator, take))
            if len(chunk) != take:
                raise BP128Error("posting source ended before declared document frequency")
            docs, tfs = arrays(chunk)
            blob, previous = native_codec.encode_postings(docs, tfs, prev=previous, final=False)
            stream.write(blob)
            remaining -= take
        tail = list(islice(iterator, remaining))
        if len(tail) != remaining:
            raise BP128Error("posting source ended before declared document frequency")
        if tail:
            docs, tfs = arrays(tail)
            blob, previous = native_codec.encode_postings(docs, tfs, prev=previous, final=True)
            stream.write(blob)
    except native_codec.NativeCodecError as exc:
        raise BP128Error(str(exc)) from exc
    if next(iterator, None) is not None:
        raise BP128Error("posting source contains more rows than declared document frequency")
    return stream.tell() - start


def _write_postings_stream(stream, rows: Iterable[tuple[int, int]], df: int) -> int:
    """Stream one term's sorted postings to disk without materializing its list."""
    if native_codec.available():
        return _write_postings_stream_native(stream, rows, df)
    start = stream.tell()
    iterator = iter(rows)
    previous = 0
    remaining = int(df)
    while remaining >= BLOCK_SIZE:
        block = list(islice(iterator, BLOCK_SIZE))
        if len(block) != BLOCK_SIZE:
            raise BP128Error("posting source ended before declared document frequency")
        deltas = []
        tfs = []
        for doc_id, tf in block:
            doc_id, tf = int(doc_id), int(tf)
            delta = doc_id - previous
            if delta < 0 or delta > MAX_U32:
                raise BP128Error("document IDs must be ascending with uint32 deltas")
            if not 1 <= tf <= MAX_U32:
                raise BP128Error("term frequency must be a positive uint32")
            deltas.append(delta)
            tfs.append(tf)
            previous = doc_id
        doc_width = _bit_width(deltas)
        tf_width = _bit_width(tfs)
        stream.write(BLOCK_HEADER.pack(doc_width, tf_width, 0))
        stream.write(_pack_values_at_width(deltas, doc_width))
        stream.write(_pack_values_at_width(tfs, tf_width))
        remaining -= BLOCK_SIZE
    for doc_id, tf in islice(iterator, remaining):
        doc_id, tf = int(doc_id), int(tf)
        delta = doc_id - previous
        if delta < 0:
            raise BP128Error("document IDs must be ascending")
        if not 1 <= tf <= MAX_U32:
            raise BP128Error("term frequency must be a positive uint32")
        _write_varint(stream, delta)
        _write_varint(stream, tf)
        previous = doc_id
    if next(iterator, None) is not None:
        raise BP128Error("posting source contains more rows than declared document frequency")
    return stream.tell() - start


def _decode_postings(data: memoryview, offset: int, length: int, df: int) -> list[tuple[int, int]]:
    end = offset + length
    if offset < 0 or length < 0 or end > len(data):
        raise BP128Error("posting range outside postings artifact")
    cursor = offset
    previous = 0
    result: list[tuple[int, int]] = []
    full = df // BLOCK_SIZE
    for _ in range(full):
        if cursor + BLOCK_HEADER.size > end:
            raise BP128Error("truncated BP128 block header")
        doc_width, tf_width, reserved = BLOCK_HEADER.unpack_from(data, cursor)
        cursor += BLOCK_HEADER.size
        if reserved != 0 or not 1 <= doc_width <= 32 or not 1 <= tf_width <= 32:
            raise BP128Error("invalid BP128 block header")
        doc_bytes = 4 * doc_width * 4
        tf_bytes = 4 * tf_width * 4
        if cursor + doc_bytes + tf_bytes > end:
            raise BP128Error("truncated BP128 posting block")
        doc_values = _unpack_values_at_width(data, cursor, doc_width)
        cursor += doc_bytes
        tf_values = _unpack_values_at_width(data, cursor, tf_width)
        cursor += tf_bytes
        for delta, tf in zip(doc_values, tf_values):
            previous += delta
            if previous > MAX_U64 or tf == 0:
                raise BP128Error("invalid decoded posting")
            result.append((previous, tf))
    tail_count = df - full * BLOCK_SIZE
    for _ in range(tail_count):
        delta, cursor = _read_varint(data, cursor)
        tf, cursor = _read_varint(data, cursor)
        previous += delta
        if previous > MAX_U64 or not 1 <= tf <= MAX_U32:
            raise BP128Error("invalid decoded tail posting")
        result.append((previous, tf))
    if cursor != end:
        raise BP128Error("posting payload has trailing or unconsumed bytes")
    return result


def decode_postings_arrays(data, offset: int, length: int, df: int):
    """Decode one posting list to ``(doc_ids uint64[], tfs uint32[])`` numpy arrays.

    Uses the native decoder when available, otherwise the Python reference; both reject the same malformed input
    with :class:`BP128Error`.
    """
    import numpy as np
    if native_codec.available():
        try:
            return native_codec.decode_postings(data, offset, length, df)
        except native_codec.NativeCodecError as exc:
            raise BP128Error(str(exc)) from exc
    pairs = _decode_postings(memoryview(data), offset, length, df)
    return (np.fromiter((d for d, _ in pairs), dtype=np.uint64, count=len(pairs)),
            np.fromiter((t for _, t in pairs), dtype=np.uint32, count=len(pairs)))


def _unpack_values_at_width(data: memoryview, offset: int, width: int) -> list[int]:
    # Native decoder is optional; unsupported platforms/toolchains retain the
    # byte-for-byte Python reference implementation below.
    try:
        from .native_codec import unpack_words
        native = unpack_words(data, offset, width)
        if native is not None:
            return native[0]
    except Exception:
        pass
    count_words = 4 * width
    words = struct.unpack_from("<" + "I" * count_words, data, offset)
    mask = (1 << width) - 1
    values = []
    for i in range(BLOCK_SIZE):
        bit = i * width
        word = bit >> 5
        shift = bit & 31
        value = words[word] >> shift
        spill = shift + width - 32
        if spill > 0:
            value |= words[word + 1] << (width - spill)
        values.append(value & mask)
    return values


def _token_counts(tokens: Iterable[str]) -> Counter:
    return Counter(str(token) for token in tokens if token)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _map_or_empty(handle):
    if os.fstat(handle.fileno()).st_size == 0:
        return b""
    return mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)


class BP128Backend:
    """Immutable, portable lexical index with BM25 retrieval."""

    backend_name = "bp128"
    codec_name = "bp128-bitpack-v1"

    def __init__(self, directory: str | os.PathLike, *, k1: float = 1.5, b: float = 0.75):
        self.directory = Path(directory)
        self.k1 = float(k1)
        self.b = float(b)
        self._lexicon: dict[str, dict] = {}
        self._postings = None
        self._documents = None
        self._postings_file = None
        self._documents_file = None
        self._doc_count = 0
        self._avgdl = 0.0
        self._doc_records = 0

    @classmethod
    def build(
        cls,
        rows: Iterable[Mapping],
        directory: str | os.PathLike,
        *,
        inline_df: int = 4,
        k1: float = 1.5,
        b: float = 0.75,
        batch_size: int = 5000,
    ) -> "BP128Backend":
        """Build an index from standardized rows using a disk-backed SQLite spool.

        The target directory must not already exist. Source rows are not mutated.
        """
        if inline_df < 0 or batch_size < 1:
            raise ValueError("inline_df must be >= 0 and batch_size must be >= 1")
        target = Path(directory).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(f"refusing to overwrite existing index: {target}")
        temp_dir = Path(tempfile.mkdtemp(prefix=f".{target.name}.building-", dir=target.parent))
        spool_path = temp_dir / "build.sqlite3"
        conn = sqlite3.connect(spool_path)
        try:
            conn.execute("PRAGMA journal_mode=OFF")
            conn.execute("PRAGMA synchronous=OFF")
            conn.execute("PRAGMA temp_store=FILE")
            conn.execute("CREATE TABLE docs(doc_id INTEGER PRIMARY KEY, doc_len INTEGER NOT NULL)")
            conn.execute(
                "CREATE TABLE postings(term TEXT NOT NULL, doc_id INTEGER NOT NULL, tf INTEGER NOT NULL, "
                "PRIMARY KEY(term, doc_id)) WITHOUT ROWID"
            )
            batch = []
            doc_count = 0
            total_length = 0
            for row in rows:
                if "id" not in row or row["id"] is None:
                    raise BP128Error("each input row requires an integer id")
                doc_id = int(row["id"])
                if not 0 <= doc_id <= MAX_SQLITE_ID:
                    raise BP128Error(f"document ID outside SQLite signed-int64 range: {doc_id}")
                counts = _token_counts(row.get("tokens") or ())
                doc_len = sum(counts.values())
                if doc_len > MAX_U32:
                    raise BP128Error("document length exceeds uint32 artifact field")
                conn.execute("INSERT INTO docs(doc_id, doc_len) VALUES (?, ?)", (doc_id, doc_len))
                for term, tf in counts.items():
                    if tf > MAX_U32:
                        raise BP128Error("term frequency exceeds uint32")
                    batch.append((term, doc_id, tf))
                if len(batch) >= batch_size:
                    conn.executemany("INSERT INTO postings(term, doc_id, tf) VALUES (?, ?, ?)", batch)
                    batch.clear()
                doc_count += 1
                total_length += doc_len
            if batch:
                conn.executemany("INSERT INTO postings(term, doc_id, tf) VALUES (?, ?, ?)", batch)
            conn.commit()

            lexicon = {}
            postings_path = temp_dir / "postings.bin"
            with postings_path.open("wb") as post_file:
                cursor = conn.execute("SELECT term, COUNT(*) FROM postings GROUP BY term ORDER BY term")
                for term, df in cursor:
                    rows_for_term = conn.execute(
                        "SELECT doc_id, tf FROM postings WHERE term=? ORDER BY doc_id", (term,)
                    )
                    if df <= inline_df:
                        posting_pairs = [(int(doc), int(tf)) for doc, tf in rows_for_term]
                        lexicon[term] = {"df": int(df), "inline": posting_pairs}
                    else:
                        offset = post_file.tell()
                        length = _write_postings_stream(
                            post_file, ((int(doc), int(tf)) for doc, tf in rows_for_term), int(df)
                        )
                        lexicon[term] = {
                            "df": int(df), "offset": offset, "length": length, "inline": None
                        }
            with (temp_dir / "lexicon.json").open("w", encoding="utf-8") as f:
                json.dump(lexicon, f, ensure_ascii=False, separators=(",", ":"))
            docs_path = temp_dir / "documents.bin"
            with docs_path.open("wb") as docs_file:
                for doc_id, doc_len in conn.execute("SELECT doc_id, doc_len FROM docs ORDER BY doc_id"):
                    docs_file.write(DOC_RECORD.pack(int(doc_id), int(doc_len)))
            manifest = {
                "format_version": FORMAT_VERSION,
                "backend": cls.backend_name,
                "codec": cls.codec_name,
                "block_size": BLOCK_SIZE,
                "document_count": doc_count,
                "average_document_length": (total_length / doc_count) if doc_count else 0.0,
                "vocabulary_size": len(lexicon),
                "inline_df_threshold": inline_df,
                "document_record": "uint64_doc_id,uint32_document_length",
                "postings_encoding": "delta_doc_ids_and_tf;bp128_blocks_plus_varint_tail",
                "endianness": "little",
                "required_capabilities": ["scalar"],
                "optional_capabilities": [],
                "implementation": "scalar-reference",
                "checksums": {},
            }
            for filename in ("lexicon.json", "documents.bin", "postings.bin"):
                digest = _sha256_file(temp_dir / filename)
                manifest["checksums"][filename] = digest
            with (temp_dir / "manifest.json").open("w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2, sort_keys=True)
            conn.close()
            conn = None
            (temp_dir / "build.sqlite3").unlink(missing_ok=True)
            os.replace(temp_dir, target)
        except Exception:
            if conn is not None:
                conn.close()
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise
        return cls(target, k1=k1, b=b).open()

    def open(self) -> "BP128Backend":
        manifest_path = self.directory / "manifest.json"
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("format_version") != FORMAT_VERSION:
            raise BP128Error(f"unsupported format version: {manifest.get('format_version')}")
        if manifest.get("backend") != self.backend_name or manifest.get("codec") != self.codec_name:
            raise BP128Error("artifact backend/codec identity mismatch")
        for filename, expected in manifest.get("checksums", {}).items():
            digest = _sha256_file(self.directory / filename)
            if digest != expected:
                raise BP128Error(f"checksum mismatch: {filename}")
        with (self.directory / "lexicon.json").open("r", encoding="utf-8") as f:
            self._lexicon = json.load(f)
        self.close()
        self._postings_file = (self.directory / "postings.bin").open("rb")
        self._documents_file = (self.directory / "documents.bin").open("rb")
        self._postings = _map_or_empty(self._postings_file)
        self._documents = _map_or_empty(self._documents_file)
        self._doc_count = int(manifest["document_count"])
        self._avgdl = float(manifest["average_document_length"])
        self._doc_records = len(self._documents) // DOC_RECORD.size
        if len(self._documents) % DOC_RECORD.size or self._doc_records != self._doc_count:
            self.close()
            raise BP128Error("documents artifact length does not match manifest")
        return self

    def close(self) -> None:
        for mapped in (self._postings, self._documents):
            if isinstance(mapped, mmap.mmap):
                mapped.close()
        self._postings = None
        self._documents = None
        for handle in (self._postings_file, self._documents_file):
            if handle is not None:
                handle.close()
        self._postings_file = None
        self._documents_file = None
        self._postings_file = None
        self._documents_file = None

    def document_length(self, doc_id: int) -> int | None:
        """Binary-search the sorted, fixed-width document table."""
        if self._documents is None:
            raise RuntimeError("backend is not open")
        doc_id = int(doc_id)
        lo, hi = 0, self._doc_records
        while lo < hi:
            mid = (lo + hi) // 2
            found, length = DOC_RECORD.unpack_from(self._documents, mid * DOC_RECORD.size)
            if found < doc_id:
                lo = mid + 1
            else:
                hi = mid
        if lo >= self._doc_records:
            return None
        found, length = DOC_RECORD.unpack_from(self._documents, lo * DOC_RECORD.size)
        return int(length) if found == doc_id else None

    def postings(self, term: str) -> list[tuple[int, int]]:
        if self._postings is None:
            raise RuntimeError("backend is not open")
        entry = self._lexicon.get(str(term))
        if not entry:
            return []
        if entry.get("inline") is not None:
            return [(int(doc), int(tf)) for doc, tf in entry["inline"]]
        if native_codec.available():
            docs, tfs = decode_postings_arrays(self._postings, int(entry["offset"]), int(entry["length"]), int(entry["df"]))
            return list(zip(docs.tolist(), tfs.tolist()))
        return _decode_postings(
            memoryview(self._postings), int(entry["offset"]), int(entry["length"]), int(entry["df"])
        )

    def search(
        self,
        tokens: Sequence[str],
        limit: int = 10,
        weighted_phrases=None,
    ) -> tuple[list[tuple[int, float]], dict]:
        """Return ``(doc_id, score)`` candidates using the FTS5 query contract.

        Uses the vectorised native path when the native codec is available (scores and order are
        bit-identical to :meth:`search_reference`); set ``MEMORIA_BP128_SCORING=reference`` to force the
        reference path. Phrase clauses are intentionally rejected until positional postings are
        implemented; silently dropping them would change query semantics.
        """
        if os.environ.get("MEMORIA_BP128_SCORING", "auto").lower() != "reference" and native_codec.available():
            return self._search_fast(tokens, limit, weighted_phrases)
        return self.search_reference(tokens, limit, weighted_phrases)

    def _search_fast(self, tokens, limit, weighted_phrases):
        import numpy as np
        if self._postings is None or self._documents is None:
            raise RuntimeError("backend is not open")
        if list(weighted_phrases or ()):
            raise NotImplementedError("BP128 positional/weighted phrase search is not implemented")
        limit = max(0, int(limit))
        if limit == 0 or not tokens or self._doc_count == 0:
            return [], {"terms": 0, "pruned_terms": 0, "phrase_clauses": 0, "backend": self.backend_name}
        terms = list(dict.fromkeys(str(t) for t in tokens if t))
        avgdl = max(self._avgdl, 1e-12)
        diagnostics = {"terms": len(terms), "pruned_terms": 0, "phrase_clauses": 0,
                       "backend": self.backend_name, "codec": self.codec_name}
        matched = [(t, self._lexicon[t]) for t in terms if self._lexicon.get(t)]
        if not matched:
            return [], diagnostics
        n_docs = self._doc_records
        expected = sum(int(e["df"]) for _, e in matched)
        dense = n_docs <= _DENSE_MAX_DOCS and (n_docs <= _DENSE_ALWAYS_BELOW or expected * 4 >= n_docs)

        def term_arrays(entry):
            df = int(entry["df"])
            if entry.get("inline") is not None:
                return (np.array([int(d) for d, _ in entry["inline"]], dtype=np.uint64),
                        np.array([int(t) for _, t in entry["inline"]], dtype=np.uint32))
            return decode_postings_arrays(self._postings, int(entry["offset"]), int(entry["length"]), df)

        try:
            if dense:
                # one native pass per term adds its contributions straight into the score array (term order = reference order)
                scores_all = np.zeros(n_docs, dtype=np.float64)
                touched = np.zeros(n_docs, dtype=np.uint8)
                for term, entry in matched:
                    df = int(entry["df"])
                    idf = math.log1p((self._doc_count - df + 0.5) / (df + 0.5))
                    docs, tfs = term_arrays(entry)
                    if docs.size:
                        native_codec.accumulate_scores(self._documents, n_docs, docs, tfs, idf, self.k1, self.b, avgdl,
                                                       scores_all, touched)
                candidate_rows = np.flatnonzero(touched)
                scores = scores_all[candidate_rows]
            else:
                ids_parts, contrib_parts = [], []
                for term, entry in matched:
                    df = int(entry["df"])
                    idf = math.log1p((self._doc_count - df + 0.5) / (df + 0.5))
                    docs, tfs = term_arrays(entry)
                    if docs.size == 0:
                        continue
                    rows, lengths = native_codec.lookup_rows(self._documents, n_docs, docs)
                    # identical operation order to search_reference so the doubles are bit-identical
                    tf_f = tfs.astype(np.float64)
                    norm = self.k1 * (1.0 - self.b + (self.b * lengths.astype(np.float64)) / avgdl)
                    ids_parts.append(rows)
                    contrib_parts.append(idf * (tf_f * (self.k1 + 1.0)) / (tf_f + norm))
                if not ids_parts:
                    return [], diagnostics
                all_rows = np.concatenate(ids_parts)
                candidate_rows, inverse = np.unique(all_rows, return_inverse=True)
                scores = np.bincount(inverse, weights=np.concatenate(contrib_parts), minlength=candidate_rows.size)
        except KeyError as missing:
            raise BP128Error(f"posting references unknown document {missing.args[0]}") from None
        if candidate_rows.size == 0:
            return [], diagnostics
        count = scores.size
        if count > limit:                                   # keep every candidate tied at the cut-off, then order exactly
            cutoff = np.partition(scores, count - limit)[count - limit]
            keep = np.nonzero(scores >= cutoff)[0]
        else:
            keep = np.arange(count)
        order = np.lexsort((candidate_rows[keep], -scores[keep]))[:limit]            # score desc, then doc id asc (= row asc)
        chosen = keep[order]
        doc_ids = np.frombuffer(self._documents, dtype=_doc_record_dtype(), count=n_docs)["id"][candidate_rows[chosen]]
        return [(int(d), float(scores[i])) for d, i in zip(doc_ids, chosen)], diagnostics

    def search_reference(
        self,
        tokens: Sequence[str],
        limit: int = 10,
        weighted_phrases=None,
    ) -> tuple[list[tuple[int, float]], dict]:
        """Pure-Python scoring path: the correctness reference for :meth:`search`."""
        if self._postings is None or self._documents is None:
            raise RuntimeError("backend is not open")
        phrase_clauses = list(weighted_phrases or ())
        if phrase_clauses:
            raise NotImplementedError("BP128 positional/weighted phrase search is not implemented")
        limit = max(0, int(limit))
        if limit == 0 or not tokens or self._doc_count == 0:
            return [], {"terms": 0, "pruned_terms": 0, "phrase_clauses": 0, "backend": self.backend_name}
        terms = list(dict.fromkeys(str(t) for t in tokens if t))
        scores: dict[int, float] = {}
        for term in terms:
            entry = self._lexicon.get(term)
            if not entry:
                continue
            df = int(entry["df"])
            idf = math.log1p((self._doc_count - df + 0.5) / (df + 0.5))
            for doc_id, tf in self.postings(term):
                doc_len = self.document_length(doc_id)
                if doc_len is None:
                    raise BP128Error(f"posting references unknown document {doc_id}")
                norm = self.k1 * (1.0 - self.b + self.b * doc_len / max(self._avgdl, 1e-12))
                contribution = idf * (tf * (self.k1 + 1.0)) / (tf + norm)
                scores[doc_id] = scores.get(doc_id, 0.0) + contribution
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]
        return ranked, {
            "terms": len(terms),
            "pruned_terms": 0,
            "phrase_clauses": 0,
            "backend": self.backend_name,
            "codec": self.codec_name,
        }

    @property
    def stats(self) -> dict:
        return {
            "documents": self._doc_count,
            "terms": len(self._lexicon),
            "average_document_length": self._avgdl,
            "block_size": BLOCK_SIZE,
            "codec": self.codec_name,
        }
