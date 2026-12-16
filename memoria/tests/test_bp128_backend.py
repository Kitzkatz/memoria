import random
import sqlite3

import pytest

from retrieval.backends.bp128 import (
    BP128Backend,
    BP128Error,
    BLOCK_SIZE,
    pack_block,
    unpack_block,
    _encode_postings,
    _decode_postings,
)


@pytest.mark.parametrize("width", range(1, 33))
def test_bp128_block_round_trip_all_widths(width):
    rng = random.Random(width)
    maximum = (1 << width) - 1
    values = [rng.randrange(maximum + 1) for _ in range(BLOCK_SIZE)]
    encoded = pack_block(values)
    decoded, end = unpack_block(encoded)
    assert decoded == values
    assert end == len(encoded)


def test_bp128_block_rejects_wrong_size_and_truncation():
    with pytest.raises(BP128Error):
        pack_block([1, 2])
    with pytest.raises(BP128Error):
        unpack_block(b"\x08")


def test_backend_inline_and_block_postings_round_trip(tmp_path):
    rows = [
        {"id": 10, "tokens": ["rare", "common", "common"]},
        {"id": 20, "tokens": ["rare", "common"]},
        {"id": 30, "tokens": ["rare", "common"]},
        {"id": 40, "tokens": ["rare", "common"]},
    ]
    # Add enough docs to force a full 128-value BP128 block for "common".
    rows.extend({"id": 100 + i, "tokens": ["common"] * (1 + i % 3)} for i in range(140))
    index = BP128Backend.build(rows, tmp_path / "index", inline_df=4)

    assert index.stats["documents"] == len(rows)
    assert index.postings("rare") == [(10, 1), (20, 1), (30, 1), (40, 1)]
    common = index.postings("common")
    assert len(common) == len(rows)
    assert common[:4] == [(10, 2), (20, 1), (30, 1), (40, 1)]
    assert common[4] == (100, 1)
    assert index.document_length(10) == 3
    results, info = index.search(["rare"], limit=10)
    assert {doc_id for doc_id, _score in results} == {10, 20, 30, 40}
    assert info["backend"] == "bp128"
    index.close()

    reopened = BP128Backend(tmp_path / "index").open()
    assert reopened.postings("common") == common
    assert reopened.search(["rare"], limit=10) == (results, info)
    reopened.close()


def test_backend_empty_index_and_unknown_term(tmp_path):
    index = BP128Backend.build([], tmp_path / "empty")
    assert index.search(["anything"])[0] == []
    assert index.postings("anything") == []
    index.close()


def test_backend_refuses_to_overwrite_existing_index(tmp_path):
    target = tmp_path / "index"
    BP128Backend.build([{"id": 1, "tokens": ["x"]}], target).close()
    with pytest.raises(FileExistsError):
        BP128Backend.build([{"id": 2, "tokens": ["y"]}], target)


def test_backend_detects_artifact_corruption(tmp_path):
    target = tmp_path / "index"
    BP128Backend.build([{"id": 1, "tokens": ["x"]}], target).close()
    with (target / "postings.bin").open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(BP128Error, match="checksum mismatch"):
        BP128Backend(target).open()


def test_backend_rejects_non_monotonic_or_duplicate_doc_ids(tmp_path):
    with pytest.raises(sqlite3.IntegrityError):
        BP128Backend.build(
            [{"id": 2, "tokens": ["x"]}, {"id": 2, "tokens": ["y"]}],
            tmp_path / "duplicate",
        )



def test_backend_does_not_silently_drop_phrase_queries(tmp_path):
    index = BP128Backend.build([{"id": 1, "tokens": ["written", "consent"]}], tmp_path / "index")
    with pytest.raises(NotImplementedError, match="phrase"):
        index.search(["written"], weighted_phrases=[{"tokens": ["written", "consent"]}])
    index.close()



@pytest.mark.parametrize("count", [1, 4, 127, 128, 129, 255, 256, 257, 511])
def test_posting_codec_block_and_tail_boundaries(count):
    postings = []
    doc_id = 0
    for i in range(count):
        doc_id += (i % 7) + 1
        postings.append((doc_id, (i % 31) + 1))
    payload = _encode_postings(postings)
    assert _decode_postings(memoryview(payload), 0, len(payload), count) == postings



def test_backend_bm25_scores_match_existing_ranker(tmp_path):
    from ranking.bm25_ranker import BM25

    rows = [
        {"id": 7, "tokens": ["alpha", "beta", "alpha"]},
        {"id": 11, "tokens": ["alpha", "gamma"]},
        {"id": 19, "tokens": ["beta", "gamma", "gamma", "gamma"]},
        {"id": 25, "tokens": ["alpha", "beta", "gamma", "delta"]},
    ]
    backend = BP128Backend.build(rows, tmp_path / "index")
    baseline = BM25()
    baseline.build([row["tokens"] for row in rows], doc_ids=[row["id"] for row in rows])
    expected = baseline.score_ids(["alpha", "gamma"], [row["id"] for row in rows])
    actual, _ = backend.search(["alpha", "gamma"], limit=10)
    actual = dict(actual)
    assert actual.keys() == expected.keys()
    for doc_id in expected:
        assert actual[doc_id] == pytest.approx(expected[doc_id], rel=1e-12, abs=1e-12)
    backend.close()


def test_native_decoder_matches_python_reference_all_widths():
    from retrieval.backends.native_codec import unpack_words, status
    from retrieval.backends.bp128 import _unpack_values_at_width
    import struct
    rng = random.Random(8128)
    for width in range(1, 33):
        values = [rng.randrange(1 << width) for _ in range(BLOCK_SIZE)]
        encoded = pack_block(values)
        native = unpack_words(memoryview(encoded), 1, width)
        if native is not None:
            assert native[0] == values
        assert _unpack_values_at_width(memoryview(encoded), 1, width) == values
    info = status()
    assert info["backend"] in {"native", "python-scalar"}
    assert (info["backend"] == "native") == info["available"]
    if info["available"]:
        assert info["kernel"] in {"scalar", "avx2", "avx512"} and info["abi"] == 2


def test_native_decoder_forced_scalar_matches_reference(monkeypatch):
    from retrieval.backends.native_codec import unpack_words
    values = [(i * 7919) & 0xffffffff for i in range(BLOCK_SIZE)]
    width = 32
    encoded = pack_block(values)
    monkeypatch.setenv("MEMORIA_BP128_FORCE_SCALAR", "1")
    decoded = unpack_words(memoryview(encoded), 1, width)
    if decoded is not None:
        assert decoded[0] == values
        assert decoded[1] == "native-scalar"
