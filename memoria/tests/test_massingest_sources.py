"""Source readers: formats, streaming, shard sets, resume-skip."""
import bz2
import gzip
import json
import lzma

import pytest

from massingest import sources as S


def jl(path, rows, opener=open):
    with opener(path, "wt", encoding="utf-8") as h:
        for r in rows:
            h.write(json.dumps(r) + "\n")


# ------------------------------------------------------------------ TSV / compression

def test_tsv_reader_skips_blank_and_malformed(tmp_path):
    p = tmp_path / "a.tsv"
    p.write_text("a\tone\n\nbad-line\n\ttext-without-id\nb\ttwo\twith tab\n")
    assert list(S.iter_tsv(p)) == [("a", "one"), ("b", "two\twith tab")]


def test_tsv_strict_rejects_malformed(tmp_path):
    p = tmp_path / "a.tsv"
    p.write_text("a\tone\nnope\n")
    with pytest.raises(S.SourceError, match="Malformed TSV row"):
        list(S.iter_tsv(p, strict=True))


@pytest.mark.parametrize("suffix,opener", [(".gz", gzip.open), (".bz2", bz2.open), (".xz", lzma.open)])
def test_compressed_formats_round_trip(tmp_path, suffix, opener):
    p = tmp_path / f"c.jsonl{suffix}"
    jl(p, [{"id": "1", "text": "alpha"}, {"id": "2", "text": "beta"}], opener)
    assert list(S.iter_source(S.SourceSpec(str(p)))) == [("1", "alpha"), ("2", "beta")]


def test_invalid_utf8_is_an_error_not_silent_corruption(tmp_path):
    p = tmp_path / "bad.tsv"
    p.write_bytes(b"a\t\xff\xfe\n")
    with pytest.raises(UnicodeDecodeError):
        list(S.iter_tsv(p))


# ------------------------------------------------------------------ sniffing / fields

def test_sniff_by_name_and_content(tmp_path):
    assert S.sniff_format("x.jsonl.gz") == "jsonl"
    assert S.sniff_format("x.ndjson") == "jsonl"
    assert S.sniff_format("x.json") == "json"
    assert S.sniff_format("x.tsv.bz2") == "tsv"
    no_ext_json = tmp_path / "blob"
    no_ext_json.write_text('  [{"a":1}]')
    no_ext_jsonl = tmp_path / "blob2"
    no_ext_jsonl.write_text('{"a":1}\n')
    no_ext_tsv = tmp_path / "blob3"
    no_ext_tsv.write_text("a\tb\n")
    assert S.sniff_format(no_ext_json) == "json"
    assert S.sniff_format(no_ext_jsonl) == "jsonl"
    assert S.sniff_format(no_ext_tsv) == "tsv"


def test_infer_fields_prefers_known_names_and_honors_overrides():
    assert S.infer_fields({"pid": "1", "passage": "t", "id": "x"}) == ("pid", "passage")
    assert S.infer_fields({"doc_id": "1", "contents": "t"}) == ("doc_id", "contents")
    assert S.infer_fields({"k": 1, "v": 2}, id_field="k", text_field="v") == ("k", "v")
    with pytest.raises(S.SourceError, match="Could not infer"):
        S.infer_fields({"weird": 1})


def test_multi_field_text_is_joined(tmp_path):
    p = tmp_path / "t.jsonl"
    jl(p, [{"id": "1", "title": "T", "text": "body"}])
    spec = S.SourceSpec(str(p), id_field="id", text_field="title+text")
    assert list(S.iter_source(spec)) == [("1", "T\nbody")]


def test_non_string_ids_are_stringified_and_bad_ones_dropped(tmp_path):
    p = tmp_path / "t.jsonl"
    jl(p, [{"id": 7, "text": "a"}, {"id": None, "text": "b"}, {"id": [1], "text": "c"}, {"id": 8, "text": ""}])
    assert list(S.iter_source(S.SourceSpec(str(p)))) == [("7", "a")]


# ------------------------------------------------------------------ JSONL strictness

def test_jsonl_lenient_skips_garbage_strict_raises(tmp_path):
    p = tmp_path / "t.jsonl"
    p.write_text('{"id":"1","text":"a"}\nnot json\n[1,2]\n{"id":"2","text":"b"}\n')
    assert list(S.iter_jsonl(p)) == [("1", "a"), ("2", "b")]
    with pytest.raises(S.SourceError, match="Invalid JSON"):
        list(S.iter_jsonl(p, strict=True))


def test_jsonl_strict_requires_string_types(tmp_path):
    p = tmp_path / "t.jsonl"
    p.write_text('{"id":1,"text":"a"}\n')
    with pytest.raises(S.SourceError, match="Invalid id/text types"):
        list(S.iter_jsonl(p, id_field="id", text_field="text", strict=True))


def test_id_prefix_is_enforced(tmp_path):
    p = tmp_path / "s.jsonl"
    jl(p, [{"id": "docs_03_0001", "text": "x"}])
    assert list(S.iter_jsonl(p, id_field="id", text_field="text", strict=True, id_prefixes=["docs_03_"]))
    with pytest.raises(S.SourceError, match="does not match the expected shard id prefix"):
        list(S.iter_jsonl(p, id_field="id", text_field="text", strict=True, id_prefixes=["docs_04_"]))


# ------------------------------------------------------------------ shard sets

SHARDS = 12
PER_SHARD = 3
STRICT = dict(shard_id_prefixes=["docs_{shard:02d}_"], expected_shards=SHARDS, expected_records=SHARDS * PER_SHARD)


def make_shards(root, per_shard=PER_SHARD, shards=SHARDS):
    root.mkdir(parents=True, exist_ok=True)
    for n in range(shards):
        jl(root / f"part_{n:02d}.gz", [{"id": f"docs_{n:02d}_{i}", "text": f"s{n}p{i}"} for i in range(per_shard)], gzip.open)
    return root


def test_declared_expectations_imply_strict(tmp_path):
    assert S.SourceSpec(str(tmp_path), expected_records=5).strict
    assert S.SourceSpec(str(tmp_path), expected_shards=2).strict
    assert S.SourceSpec(str(tmp_path), shard_id_prefixes=["a_{shard}_"]).strict
    assert not S.SourceSpec(str(tmp_path)).strict


def test_missing_shard_is_refused_when_the_count_is_declared(tmp_path):
    make_shards(tmp_path, shards=SHARDS - 1)
    with pytest.raises(S.SourceError, match="expected 12"):
        S.SourceSpec(str(tmp_path), **STRICT).shard_files()


def test_shard_set_is_read_in_shard_order_and_validated(tmp_path):
    make_shards(tmp_path)
    rows = list(S.iter_source(S.SourceSpec(str(tmp_path), **STRICT)))
    assert len(rows) == 36 and rows[0] == ("docs_00_0", "s0p0") and rows[-1] == ("docs_11_2", "s11p2")


def test_wrong_shard_membership_is_rejected(tmp_path):
    make_shards(tmp_path)
    jl(tmp_path / "part_05.gz", [{"id": "docs_06_0", "text": "x"}], gzip.open)
    with pytest.raises(S.SourceError, match="does not match the expected shard id prefix"):
        list(S.iter_source(S.SourceSpec(str(tmp_path), shard_id_prefixes=STRICT["shard_id_prefixes"])))


def test_wrong_total_is_refused_by_count_records(tmp_path):
    make_shards(tmp_path)
    jl(tmp_path / "part_00.gz", [{"id": "docs_00_0", "text": "x"}], gzip.open)       # one shard is short
    with pytest.raises(S.SourceError, match="expected 36"):
        S.count_records(S.SourceSpec(str(tmp_path), **STRICT))


def test_generic_directory_uses_natural_order(tmp_path):
    for n in (1, 2, 10):
        jl(tmp_path / f"part_{n}.jsonl", [{"id": f"p{n}", "text": f"t{n}"}])
    (tmp_path / "README.md").write_text("ignored")
    assert [i for i, _ in S.iter_source(S.SourceSpec(str(tmp_path)))] == ["p1", "p2", "p10"]


def test_empty_directory_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="No data files"):
        list(S.iter_source(S.SourceSpec(str(tmp_path))))


def test_missing_source_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(S.iter_source(S.SourceSpec(str(tmp_path / "nope.tsv"))))


def test_unknown_format_rejected():
    with pytest.raises(ValueError, match="Unknown source format"):
        S.SourceSpec("x", format="parquet")


# ------------------------------------------------------------------ resume skip

@pytest.mark.parametrize("skip", [0, 1, 2, 3, 4, 20, 35, 36])
def test_strict_shard_skip_equals_slicing_for_every_boundary(tmp_path, skip):
    data = make_shards(tmp_path / "data")
    spec = S.SourceSpec(str(data), count_index_path=str(tmp_path / "counts.json"), **STRICT)
    full = list(S.iter_source(S.SourceSpec(str(data))))
    assert list(S.iter_source(spec, skip=skip)) == full[skip:]


def test_skip_beyond_source_raises(tmp_path):
    make_shards(tmp_path)
    with pytest.raises(S.SourceError, match="exceeds the number of records"):
        list(S.iter_source(S.SourceSpec(str(tmp_path), strict=True), skip=37))


def test_single_file_skip_and_overflow(tmp_path):
    p = tmp_path / "a.tsv"
    p.write_text("".join(f"{i}\tt{i}\n" for i in range(5)))
    assert list(S.iter_source(S.SourceSpec(str(p)), skip=3)) == [("3", "t3"), ("4", "t4")]
    with pytest.raises(S.SourceError, match="exceeds"):
        list(S.iter_source(S.SourceSpec(str(p)), skip=6))


def test_nonstrict_generic_shards_skip_counts_valid_records_not_lines(tmp_path):
    (tmp_path / "a.jsonl").write_text('{"id":"1","text":"a"}\ngarbage\n{"id":"2","text":"b"}\n')
    (tmp_path / "b.jsonl").write_text('{"id":"3","text":"c"}\n')
    spec = S.SourceSpec(str(tmp_path))
    assert [i for i, _ in S.iter_source(spec, skip=2)] == ["3"]
    assert [i for i, _ in S.iter_source(spec, skip=1)] == ["2", "3"]


def test_shard_count_index_is_used_and_invalidated_on_change(tmp_path):
    data = make_shards(tmp_path / "data")
    idx_path = tmp_path / "counts.json"
    spec = S.SourceSpec(str(data), count_index_path=str(idx_path), strict=True)
    list(S.iter_source(spec, skip=20))
    saved = json.loads(idx_path.read_text())["shards"]
    assert saved["part_00.gz"]["count"] == 3

    shard = data / "part_00.gz"
    jl(shard, [{"id": f"docs_00_{i}", "text": "x"} for i in range(5)], gzip.open)
    idx = S.ShardCountIndex(idx_path)
    assert idx.get(shard) is None                       # size/mtime changed -> not trusted
    assert len(list(S.iter_source(spec, skip=5))) == 11 * 3


def test_count_index_survives_corrupt_sidecar(tmp_path):
    p = tmp_path / "c.json"
    p.write_text("{garbage")
    assert S.ShardCountIndex(p).get(tmp_path) is None


def test_count_records_and_preview(tmp_path):
    make_shards(tmp_path)
    spec = S.SourceSpec(str(tmp_path), strict=True)
    assert S.count_records(spec) == 36
    assert S.count_records(spec, limit=7) == 7
    rows = S.preview(spec, n=2, max_chars=3)
    assert len(rows) == 2 and rows[0]["text"] == "s0p" and rows[0]["chars"] == 4


# ------------------------------------------------------------------ corpus-file robustness

PASSAGES = {
    "0": "The presence of communication amid scientific minds was equally important.",
    "7": 'Tabs\tand "quotes" and unicode: café – naïve – 日本語',
    "42": "Trailing spaces stay in the text   ",
    "8841822": "A passage with a large integer id.",
}


def write_collection(path, newline="\n", gz=False):
    body = newline.join(f"{pid}\t{text.replace(chr(9), ' ')}" for pid, text in PASSAGES.items()) + newline
    path.write_bytes(gzip.compress(body.encode("utf-8")) if gz else body.encode("utf-8"))
    return path


def read(path):
    return list(S.iter_source(S.SourceSpec(str(path))))


def test_integer_ids_stay_strings_and_text_is_preserved(tmp_path):
    rows = read(write_collection(tmp_path / "collection.tsv"))
    assert [pid for pid, _ in rows] == list(PASSAGES) and all(isinstance(pid, str) for pid, _ in rows)
    assert dict(rows)["42"] == "Trailing spaces stay in the text   "
    assert dict(rows)["7"].startswith('Tabs and "quotes" and unicode: café – naïve – 日本語')


def test_crlf_downloads_do_not_leak_carriage_returns(tmp_path):
    rows = read(write_collection(tmp_path / "collection.tsv", newline="\r\n"))
    assert [pid for pid, _ in rows] == list(PASSAGES) and not any("\r" in t or "\r" in i for i, t in rows)


def test_gzipped_collection_reads_the_same(tmp_path):
    assert read(write_collection(tmp_path / "c.tsv")) == read(write_collection(tmp_path / "c.tsv.gz", gz=True))


def test_a_utf8_bom_does_not_corrupt_the_first_id(tmp_path):
    bom = "\ufeff".encode("utf-8")
    f = tmp_path / "collection.tsv"
    f.write_bytes(bom + b"0\tfirst passage\n1\tsecond\n")
    assert read(f)[0] == ("0", "first passage")
    g = tmp_path / "c2.tsv.gz"
    g.write_bytes(gzip.compress(bom + b"0\tgz passage\n"))
    assert read(g) == [("0", "gz passage")]
    j = tmp_path / "c3.jsonl"
    j.write_bytes(bom + b'{"id": "9", "text": "json passage"}\n')
    assert read(j) == [("9", "json passage")]


# ------------------------------------------------------------------ CSV and plain text

def test_csv_header_inference_and_multiline_fields(tmp_path):
    p = tmp_path / "docs.csv"
    p.write_text('id,title,text\n1,T1,"line one\nline two, with comma"\n2,T2,plain\n\n3,T3,\n', encoding="utf-8")
    assert list(S.iter_csv(p)) == [("1", "line one\nline two, with comma"), ("2", "plain")]   # empty text is unusable
    assert list(S.iter_source(S.SourceSpec(str(p)))) == list(S.iter_csv(p))                  # .csv is auto-detected


def test_csv_explicit_columns_joined_text_and_two_column_fallback(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("key,headline,body\nk1,Hello,World\n", encoding="utf-8")
    assert list(S.iter_csv(p, id_field="key", text_field="headline+body")) == [("k1", "Hello\nWorld")]
    q = tmp_path / "b.csv"
    q.write_text("code,words\nc1,some words\n", encoding="utf-8")
    assert list(S.iter_csv(q)) == [("c1", "some words")]                                     # exactly two columns: id,text
    r = tmp_path / "c.csv"
    r.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    with pytest.raises(S.SourceError, match="Could not infer id/text columns"):
        list(S.iter_csv(r))


def test_csv_strict_rejects_unusable_rows_and_handles_bom_and_gzip(tmp_path):
    p = tmp_path / "s.csv.gz"
    p.write_bytes(gzip.compress("\ufeffid,text\n1,ok\n2,\n".encode("utf-8")))
    assert list(S.iter_csv(p)) == [("1", "ok")]
    with pytest.raises(S.SourceError, match="Unusable CSV row"):
        list(S.iter_csv(p, strict=True))


def test_plain_text_gets_deterministic_line_ids(tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text("first note\n\n  second note  \nthird\n", encoding="utf-8")
    assert list(S.iter_source(S.SourceSpec(str(p)))) == [("notes:1", "first note"), ("notes:3", "second note"), ("notes:4", "third")]
    assert list(S.iter_source(S.SourceSpec(str(p)))) == list(S.iter_source(S.SourceSpec(str(p))))


def test_txt_with_tabs_is_still_tsv_and_format_can_be_forced(tmp_path):
    p = tmp_path / "pairs.txt"
    p.write_text("a\tone\nb\ttwo\n", encoding="utf-8")
    assert list(S.iter_source(S.SourceSpec(str(p)))) == [("a", "one"), ("b", "two")]
    assert list(S.iter_source(S.SourceSpec(str(p), format="text")))[0] == ("pairs:1", "a\tone")


def test_text_shard_directory_ids_do_not_collide_across_files(tmp_path):
    (tmp_path / "x.txt").write_text("same\nsame\n", encoding="utf-8")
    (tmp_path / "y.txt").write_text("same\n", encoding="utf-8")
    ids = [i for i, _ in S.iter_source(S.SourceSpec(str(tmp_path)))]
    assert ids == ["x:1", "x:2", "y:1"] and len(set(ids)) == 3


def test_csv_shard_skip_counts_records_not_lines(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for n in range(3):
        (data / f"p{n}.csv").write_text(f'id,text\n{n}a,"two\nlines"\n{n}b,x\n', encoding="utf-8")
    spec = S.SourceSpec(str(data), strict=True, count_index_path=str(tmp_path / "counts.json"))
    full = list(S.iter_source(S.SourceSpec(str(data))))
    assert len(full) == 6
    for skip in range(0, 7):
        assert list(S.iter_source(spec, skip=skip)) == full[skip:]
    assert S.count_records(spec) == 6


# ------------------------------------------------------------------ codebook training sources

def test_codebook_sources_have_exact_counts_and_ordered_texts(tmp_path):
    from massingest.backends import codebook_sources
    data = tmp_path / "data"
    data.mkdir()
    jl(data / "a.jsonl", [{"id": f"a{i}", "text": f"alpha {i}"} for i in range(5)])
    (data / "b.csv").write_text('id,text\nb0,"beta\nzero"\nb1,beta one\n', encoding="utf-8")
    (data / "c.txt").write_text("gamma one\n\ngamma two\n", encoding="utf-8")
    sources = codebook_sources(S.SourceSpec(str(data)))
    assert [s.label for s in sources] == ["a.jsonl", "b.csv", "c.txt"] and [s.count for s in sources] == [5, 2, 2]
    assert list(sources[0].iter_texts()) == [f"alpha {i}" for i in range(5)]
    assert list(sources[1].iter_texts()) == ["beta\nzero", "beta one"]
    assert list(sources[2].iter_texts()) == ["gamma one", "gamma two"]
    assert list(sources[2].iter_texts()) == list(sources[2].iter_texts())             # restartable
    total = sum(s.count for s in sources)
    assert total == S.count_records(S.SourceSpec(str(data), strict=True)) == 9


def test_codebook_sources_for_a_single_file(tmp_path):
    from massingest.backends import codebook_sources
    p = tmp_path / "one.jsonl"
    jl(p, [{"id": "x", "text": "t1"}, {"id": "y", "text": "t2"}])
    (only,) = codebook_sources(S.SourceSpec(str(p)))
    assert only.count == 2 and list(only.iter_texts()) == ["t1", "t2"]
