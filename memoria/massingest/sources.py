"""Streaming, deterministic source readers.

Every reader yields ``(source_id, text)`` tuples in a stable order, which is
what makes source-position checkpoints valid: record *N* is the same record on
every run.

Supported inputs
    * TSV            ``pid<TAB>text``
    * JSONL          one JSON object per line
    * JSON array    a single file holding ``[{...}, {...}]`` (streamed, never
                    fully loaded) or ``{"<list_key>": [...]}``
    * any of the above plain, ``.gz``, ``.bz2`` or ``.xz``
    * directories    an ordered *shard set* read in natural filename order.
                    Declaring ``expected_shards`` / ``expected_records`` /
                    ``shard_id_prefixes`` on the ``SourceSpec`` turns on strict
                    validation: a missing shard, a malformed line, a record in
                    the wrong shard or a wrong total fails loudly instead of
                    producing a silently incomplete corpus

Resume
    ``iter_source(spec, skip=N)`` skips the first N *valid* records.  For strict
    shard sets whole shards are skipped without parsing JSON when their record
    count is known (``ShardCountIndex``), and partially-consumed shards are
    skipped by counting lines instead of decoding them.
"""
from __future__ import annotations

import bz2
import csv
import gzip
import json
import lzma
import os
import re
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

Record = Tuple[str, str]

FORMATS = ("auto", "tsv", "jsonl", "json", "csv", "text")

ID_FIELD_CANDIDATES = ("pid", "id", "_id", "doc_id", "docid", "passage_id", "uid", "key")
TEXT_FIELD_CANDIDATES = ("passage", "text", "contents", "content", "body", "document", "abstract")

_COMPRESSED = {
    ".gz": gzip.open, ".gzip": gzip.open,
    ".bz2": bz2.open,
    ".xz": lzma.open, ".lzma": lzma.open,
}
_DATA_SUFFIXES = (".jsonl", ".json", ".tsv", ".txt", ".ndjson", ".csv")


class SourceError(ValueError):
    """The source is malformed or incomplete (never silently skipped in strict mode)."""


# ----------------------------------------------------------------------
# opening
# ----------------------------------------------------------------------

def _compression_suffix(path) -> Optional[str]:
    suffix = Path(str(path)).suffix.lower()
    return suffix if suffix in _COMPRESSED else None


def open_text(path):
    """Open a possibly-compressed text file with strict UTF-8 decoding.

    A leading byte-order mark (added by some Windows tools) is consumed, so it
    can never become part of the first record id.
    """
    suffix = _compression_suffix(path)
    if suffix:
        return _COMPRESSED[suffix](path, "rt", encoding="utf-8-sig", errors="strict")
    return open(path, "r", encoding="utf-8-sig", errors="strict")


def _inner_name(path) -> str:
    """Lower-cased filename with any compression suffix removed."""
    name = Path(str(path)).name.lower()
    suffix = _compression_suffix(name)
    return name[: -len(suffix)] if suffix else name


def sniff_format(path) -> str:
    """Pick a reader from the file name, falling back to the first record."""
    name = _inner_name(path)
    if name.endswith((".jsonl", ".ndjson")):
        return "jsonl"
    if name.endswith(".json"):
        return "json"
    if name.endswith(".csv"):
        return "csv"
    if name.endswith(".tsv"):
        return "tsv"
    plain = name.endswith(".txt")
    try:
        with open_text(path) as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                if plain:
                    return "tsv" if "\t" in line else "text"      # id<TAB>text, or one document per line
                if line[0] == "[":
                    return "json"
                if line[0] == "{":
                    return "jsonl"
                return "tsv"
    except (OSError, EOFError, UnicodeDecodeError):
        raise
    return "tsv"


# ----------------------------------------------------------------------
# field selection
# ----------------------------------------------------------------------

def infer_fields(obj: dict, id_field: Optional[str] = None, text_field: Optional[str] = None) -> Tuple[str, str]:
    """Choose id/text fields from one sample object (explicit choices win)."""
    ident = id_field
    if not ident:
        ident = next((f for f in ID_FIELD_CANDIDATES if f in obj), None)
    text = text_field
    if not text:
        text = next((f for f in TEXT_FIELD_CANDIDATES if f in obj), None)
    if not ident or not text:
        raise SourceError(
            "Could not infer id/text fields from record keys "
            f"{sorted(obj)[:12]}; pass id_field and text_field explicitly."
        )
    return ident, text


def _extract(obj, id_field: str, text_field: str) -> Optional[Record]:
    """Pull (id, text) out of one object; None when unusable."""
    if not isinstance(obj, dict):
        return None
    ident = obj.get(id_field)
    if ident is None or isinstance(ident, (dict, list, bool)):
        return None
    parts = []
    for name in [p.strip() for p in str(text_field).split("+") if p.strip()]:
        value = obj.get(name)
        if isinstance(value, (dict, list)) or value is None:
            continue
        value = value if isinstance(value, str) else str(value)
        if value:
            parts.append(value)
    if not parts:
        return None
    return str(ident), "\n".join(parts)


# ----------------------------------------------------------------------
# readers
# ----------------------------------------------------------------------

def iter_tsv(path, *, strict: bool = False) -> Iterator[Record]:
    """``pid<TAB>text`` lines. Blank lines are ignored; malformed ones skipped
    (or rejected when ``strict``)."""
    with open_text(path) as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2 or not parts[0]:
                if strict:
                    raise SourceError(f"Malformed TSV row at {path}:{line_number}")
                continue
            yield parts[0], parts[1]


def iter_text(path, *, strict: bool = False) -> Iterator[Record]:
    """Plain text: one record per non-blank line.

    Records carry no id of their own, so each gets the deterministic id
    ``<file name without extensions>:<physical line number>``; the same file always yields
    the same ids, which is what makes resume, fingerprinting and duplicate detection work.
    """
    stem = _inner_name(path)
    stem = Path(stem).name.split(".", 1)[0] or "text"
    with open_text(path) as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if text:
                yield f"{stem}:{line_number}", text


def iter_csv(
    path,
    *,
    id_field: Optional[str] = None,
    text_field: Optional[str] = None,
    strict: bool = False,
) -> Iterator[Record]:
    """CSV with a header row. Fields are inferred like JSONL (``id``/``text`` and common aliases;
    a two-column file is ``id,text``); ``text_field`` may be ``a+b`` to join columns.
    Quoted multi-line fields are supported. Unusable rows are skipped (rejected when ``strict``)."""
    csv.field_size_limit(2 ** 31 - 1)
    with open_text(path) as handle:
        reader = csv.reader(handle)
        header = None
        fields: Optional[Tuple[str, str]] = None
        for row in reader:
            if header is None:
                if not row or not any(cell.strip() for cell in row):
                    continue
                header = [cell.strip().lstrip("\ufeff") for cell in row]
                try:
                    fields = infer_fields({name: None for name in header}, id_field, text_field)
                except SourceError:
                    if len(header) == 2 and not id_field and not text_field:
                        fields = (header[0], header[1])
                    else:
                        raise SourceError(
                            f"Could not infer id/text columns from CSV header {header[:12]}; "
                            "pass --id-field and --text-field."
                        )
                continue
            if not row or not any(cell.strip() for cell in row):
                continue
            record = _extract(dict(zip(header, row)), *fields)
            if record is None:
                if strict:
                    raise SourceError(f"Unusable CSV row {reader.line_num} in {path}")
                continue
            yield record


def iter_jsonl(
    path,
    *,
    id_field: Optional[str] = None,
    text_field: Optional[str] = None,
    strict: bool = False,
    id_prefixes: Optional[Sequence[str]] = None,
) -> Iterator[Record]:
    """JSON-per-line. ``strict`` rejects any bad line; with ``id_prefixes``
    every id must be one of those prefixes followed by digits (used to prove
    a record sits in the shard it belongs to)."""
    prefixes = tuple(id_prefixes) if id_prefixes else None
    fields: Optional[Tuple[str, str]] = (id_field, text_field) if id_field and text_field else None

    with open_text(path) as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                if strict:
                    raise SourceError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
                continue
            if not isinstance(obj, dict):
                if strict:
                    raise SourceError(f"Expected JSON object in {path}:{line_number}")
                continue
            if fields is None:
                try:
                    fields = infer_fields(obj, id_field, text_field)
                except SourceError:
                    if strict:
                        raise
                    continue
            if strict:
                ident = obj.get(fields[0])
                text = obj.get(fields[1])
                if ident is None or text is None:
                    raise SourceError(f"Missing {fields[0]}/{fields[1]} in {path}:{line_number}")
                if not isinstance(ident, str) or not isinstance(text, str):
                    raise SourceError(f"Invalid {fields[0]}/{fields[1]} types in {path}:{line_number}")
            item = _extract(obj, *fields)
            if item is None:
                continue
            if prefixes is not None:
                pid = item[0]
                if not any(pid.startswith(p) and pid[len(p):].isdigit() for p in prefixes):
                    raise SourceError(
                        f"Record ID {pid!r} does not match the expected shard id prefix "
                        f"{prefixes!r} at {path}:{line_number}"
                    )
            yield item


def _iter_json_array_objects(handle, chunk_size: int = 1 << 20) -> Iterator[object]:
    """Stream the elements of a top-level JSON array without loading the file."""
    decoder = json.JSONDecoder()
    buffer = ""
    pos = 0
    eof = False

    def fill() -> bool:
        nonlocal buffer, pos, eof
        if eof:
            return False
        chunk = handle.read(chunk_size)
        if not chunk:
            eof = True
            return False
        buffer = buffer[pos:] + chunk
        pos = 0
        return True

    # find the opening bracket
    while True:
        while pos < len(buffer) and buffer[pos].isspace():
            pos += 1
        if pos < len(buffer):
            break
        if not fill():
            raise SourceError("Empty JSON file")
    if buffer[pos] != "[":
        raise SourceError("Expected a top-level JSON array")
    pos += 1

    while True:
        # skip whitespace and commas
        while True:
            while pos < len(buffer) and (buffer[pos].isspace() or buffer[pos] == ","):
                pos += 1
            if pos < len(buffer):
                break
            if not fill():
                raise SourceError("Unterminated JSON array")
        if buffer[pos] == "]":
            return
        while True:
            try:
                obj, end = decoder.raw_decode(buffer, pos)
                # A number/literal at the very end of the buffer may be cut short.
                if end == len(buffer) and not eof and isinstance(obj, (int, float)):
                    raise json.JSONDecodeError("possibly truncated scalar", buffer, pos)
                pos = end
                yield obj
                break
            except json.JSONDecodeError:
                if not fill():
                    raise SourceError("Truncated or invalid JSON array element")


def iter_json_array(
    path,
    *,
    id_field: Optional[str] = None,
    text_field: Optional[str] = None,
    strict: bool = False,
    list_key: Optional[str] = None,
) -> Iterator[Record]:
    """Records from a single ``[...]`` JSON file (or ``{list_key: [...]}``)."""
    with open_text(path) as handle:
        if list_key:
            # Wrapped array: this path loads the file (wrappers are small in practice).
            data = json.load(handle)
            if not isinstance(data, dict) or not isinstance(data.get(list_key), list):
                raise SourceError(f"{path} has no list under key {list_key!r}")
            objects: Iterable[object] = data[list_key]
        else:
            objects = _iter_json_array_objects(handle)

        fields: Optional[Tuple[str, str]] = (id_field, text_field) if id_field and text_field else None
        for index, obj in enumerate(objects):
            if fields is None:
                if not isinstance(obj, dict):
                    if strict:
                        raise SourceError(f"Expected JSON object at element {index} of {path}")
                    continue
                try:
                    fields = infer_fields(obj, id_field, text_field)
                except SourceError:
                    if strict:
                        raise
                    continue
            item = _extract(obj, *fields)
            if item is None:
                if strict:
                    raise SourceError(f"Unusable record at element {index} of {path}")
                continue
            yield item


# ----------------------------------------------------------------------
# shard sets
# ----------------------------------------------------------------------

_NUM_RE = re.compile(r"(\d+)")


def natural_key(name: str):
    return [int(p) if p.isdigit() else p.lower() for p in _NUM_RE.split(name)]


def _is_data_file(path: Path) -> bool:
    """A data file: a known data suffix, or a bare compressed file (``part_00.gz``).

    Archives (``.tar.gz`` and friends) are never treated as data.
    """
    inner = _inner_name(path)
    if inner.endswith(_DATA_SUFFIXES):
        return True
    return _compression_suffix(path) is not None and not inner.endswith(".tar")


def resolve_generic_shards(directory, pattern: Optional[str] = None) -> List[Path]:
    """Data files in a directory, natural-sorted (so shard_2 < shard_10)."""
    directory = Path(directory).resolve()
    if pattern:
        files = [p for p in directory.glob(pattern) if p.is_file()]
    else:
        files = [p for p in directory.iterdir() if p.is_file() and _is_data_file(p)]
    files.sort(key=lambda p: natural_key(p.name))
    if not files:
        raise FileNotFoundError(f"No data files found in {directory}")
    return files


# ----------------------------------------------------------------------
# shard record-count index (fast resume)
# ----------------------------------------------------------------------

class ShardCountIndex:
    """Sidecar JSON remembering how many records each shard holds.

    Entries are keyed by ``name`` and only trusted when ``size`` and ``mtime_ns``
    still match, so a replaced file is simply re-counted.
    """

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self._data: Dict[str, dict] = {}
        if self.path and self.path.is_file():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and loaded.get("version") == 1:
                    self._data = dict(loaded.get("shards", {}))
            except (OSError, ValueError):
                self._data = {}

    @staticmethod
    def _stamp(path: Path) -> Tuple[int, int]:
        st = path.stat()
        return st.st_size, st.st_mtime_ns

    def get(self, path: Path) -> Optional[int]:
        entry = self._data.get(path.name)
        if not entry:
            return None
        try:
            size, mtime = self._stamp(path)
        except OSError:
            return None
        if entry.get("size") == size and entry.get("mtime_ns") == mtime and isinstance(entry.get("count"), int):
            return entry["count"]
        return None

    def put(self, path: Path, count: int) -> None:
        size, mtime = self._stamp(path)
        self._data[path.name] = {"size": size, "mtime_ns": mtime, "count": int(count)}
        self.save()

    def save(self) -> None:
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(json.dumps({"version": 1, "shards": self._data}, sort_keys=True), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            pass  # the index is a pure optimisation


def count_shard_records(path, spec: "SourceSpec") -> int:
    """Records in one shard: a cheap line count where a record is a line, a real parse for CSV."""
    fmt = spec.format if spec.format != "auto" else sniff_format(path)
    if fmt == "csv":
        return sum(1 for _ in iter_csv(path, id_field=spec.id_field, text_field=spec.text_field, strict=spec.strict))
    return count_nonblank_lines(path)


def count_nonblank_lines(path) -> int:
    """Count non-blank lines (== records for strict JSONL/TSV) without decoding JSON."""
    total = 0
    with open_text(path) as handle:
        for line in handle:
            if line.strip():
                total += 1
    return total


# ----------------------------------------------------------------------
# the public entry point
# ----------------------------------------------------------------------

@dataclass
class SourceSpec:
    """Everything needed to read a corpus deterministically."""

    path: str
    format: str = "auto"                 # auto | tsv | jsonl | json
    id_field: Optional[str] = None
    text_field: Optional[str] = None
    strict: bool = False
    list_key: Optional[str] = None
    shard_pattern: Optional[str] = None
    count_index_path: Optional[str] = None
    # Declared expectations about a shard set. Any of them implies ``strict``.
    expected_shards: Optional[int] = None      # exact number of shard files
    expected_records: Optional[int] = None     # exact total record count
    shard_id_prefixes: Optional[Sequence[str]] = None
    #   templates formatted with ``shard=<index>``, e.g. ["docs_{shard:02d}_"]:
    #   every id in shard N must be <prefix><digits>
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        self.path = str(self.path)
        if self.format not in FORMATS:
            raise ValueError(f"Unknown source format {self.format!r}; expected one of {FORMATS}")
        if self.expected_shards is not None or self.expected_records is not None or self.shard_id_prefixes:
            self.strict = True

    def prefixes_for_shard(self, number: int) -> Optional[Tuple[str, ...]]:
        if not self.shard_id_prefixes:
            return None
        return tuple(sorted({template.format(shard=number) for template in self.shard_id_prefixes}))

    @property
    def is_directory(self) -> bool:
        return Path(self.path).is_dir()

    def shard_files(self) -> List[Path]:
        if not self.is_directory:
            return [Path(self.path)]
        files = resolve_generic_shards(self.path, self.shard_pattern)
        if self.expected_shards is not None and len(files) != int(self.expected_shards):
            raise SourceError(
                f"Shard set at {self.path} has {len(files)} shard file(s); "
                f"expected {int(self.expected_shards)}."
            )
        return files


def _reader_for(path: Path, spec: SourceSpec, *, shard: Optional[int] = None) -> Iterator[Record]:
    fmt = spec.format
    if fmt == "auto":
        fmt = sniff_format(path)
    prefixes = spec.prefixes_for_shard(shard) if shard is not None else None
    if fmt == "tsv":
        return iter_tsv(path, strict=spec.strict)
    if fmt == "text":
        return iter_text(path, strict=spec.strict)
    if fmt == "csv":
        return iter_csv(path, id_field=spec.id_field, text_field=spec.text_field, strict=spec.strict)
    if fmt == "jsonl":
        return iter_jsonl(path, id_field=spec.id_field, text_field=spec.text_field,
                          strict=spec.strict, id_prefixes=prefixes)
    if fmt == "json":
        return iter_json_array(path, id_field=spec.id_field, text_field=spec.text_field,
                               strict=spec.strict, list_key=spec.list_key)
    raise ValueError(f"Unsupported format {fmt!r}")


def iter_shard_records(spec: SourceSpec, index: int) -> Iterator[Record]:
    """Records of one source file: ``index`` selects a shard of a directory (0 for a single file)."""
    if not spec.is_directory:
        return _reader_for(Path(spec.path), spec)
    return _reader_for(spec.shard_files()[index], spec, shard=index)


def _skip(iterator: Iterator[Record], count: int) -> None:
    """Consume ``count`` records at C speed, failing loudly if the source is short."""
    consumed = sum(1 for _ in islice(iterator, count))
    if consumed < count:
        raise SourceError(
            "Checkpoint exceeds the number of records in the source.\n"
            f"  Checkpoint records: {count:,}\n  Source records:     {consumed:,}"
        )


def iter_source(spec: SourceSpec, *, skip: int = 0) -> Iterator[Record]:
    """Yield ``(source_id, text)`` in deterministic order, after skipping ``skip`` records."""
    if skip < 0:
        raise ValueError("skip must be >= 0")
    path = Path(spec.path)
    if not path.exists():
        raise FileNotFoundError(f"Source not found: {path}")

    if not spec.is_directory:
        records = _reader_for(path, spec)
        if skip:
            _skip(records, skip)
        yield from records
        return

    files = spec.shard_files()
    strict_shards = spec.strict
    index = ShardCountIndex(spec.count_index_path) if spec.count_index_path else ShardCountIndex()
    remaining = skip

    for number, shard in enumerate(files):
        if remaining > 0 and strict_shards:
            known = index.get(shard)
            if known is None and remaining > 0:
                # Counting lines is far cheaper than decoding JSON for every record.
                known = count_shard_records(shard, spec)
                index.put(shard, known)
            if remaining >= known:
                remaining -= known
                continue
            records = _reader_for(shard, spec, shard=number)
            _skip(records, remaining)
            remaining = 0
            yield from records
            continue

        records = _reader_for(shard, spec, shard=number)
        if remaining > 0:
            # Non-strict shards can drop bad lines, so line counts are not record counts.
            counted = 0
            for _ in records:
                counted += 1
                if counted == remaining:
                    break
            if counted < remaining:
                remaining -= counted
                continue
            remaining = 0
        yield from records

    if remaining > 0:
        raise SourceError(
            "Checkpoint exceeds the number of records in the source.\n"
            f"  Checkpoint records: {skip:,}\n  Source records:     {skip - remaining:,}"
        )


def count_records(spec: SourceSpec, *, limit: Optional[int] = None) -> int:
    """Count valid records (stops early at ``limit``). Fast path for strict shard sets."""
    path = Path(spec.path)
    if spec.is_directory and spec.strict:
        index = ShardCountIndex(spec.count_index_path) if spec.count_index_path else ShardCountIndex()
        total = 0
        for shard in spec.shard_files():
            known = index.get(shard)
            if known is None:
                known = count_shard_records(shard, spec)
                index.put(shard, known)
            total += known
            if limit is not None and total >= limit:
                return limit
        if spec.expected_records is not None and total != int(spec.expected_records):
            raise SourceError(
                f"Source holds {total:,} records; expected {int(spec.expected_records):,}."
            )
        return total
    total = 0
    for _ in iter_source(spec):
        total += 1
        if limit is not None and total >= limit:
            break
    return total


def preview(spec: SourceSpec, n: int = 5, max_chars: int = 200) -> List[dict]:
    """First ``n`` records, truncated, for UIs (never reads the whole source)."""
    rows = []
    for ident, text in islice(iter_source(spec), n):
        rows.append({"id": ident, "text": text[:max_chars], "chars": len(text)})
    return rows


__all__ = [
    "FORMATS", "Record", "SourceError", "SourceSpec", "ShardCountIndex",
    "iter_source", "iter_tsv", "iter_jsonl", "iter_json_array",
    "open_text", "sniff_format", "infer_fields", "natural_key",
    "resolve_generic_shards",
    "count_records", "count_nonblank_lines", "count_shard_records", "iter_shard_records", "iter_csv", "iter_text", "preview",
]
