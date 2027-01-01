"""Native BP128 codec vs the Python reference: every kernel, every width, malformed input, byte-identical output."""
import ctypes
import random

import numpy as np
import pytest

from core import cpu
from retrieval.backends import bp128 as B
from retrieval.backends import native_codec as N

pytestmark = pytest.mark.skipif(not N.available(), reason=f"native codec unavailable: {N.status()['error']}")

KERNELS = ["scalar", "avx2", "avx512"]


@pytest.fixture(autouse=True)
def restore_kernel():
    original = N.active_kernel()
    yield
    N.set_kernel("auto")


def usable_kernels():
    out = []
    for name in KERNELS:
        try:
            N.set_kernel(name)
            out.append(name)
        except RuntimeError:
            pass
    N.set_kernel("auto")
    return out


def random_postings(rng, n, max_gap=50, max_tf=20):
    docs, doc = [], rng.randint(0, 5)
    for _ in range(n):
        doc += rng.randint(0, max_gap)
        docs.append((doc, rng.randint(1, max_tf)))
    return docs


# ------------------------------------------------------------------ availability / selection

def test_a_scalar_kernel_is_always_available():
    assert "scalar" in usable_kernels()
    assert N.set_kernel("scalar") == "scalar"


def test_unsupported_kernel_is_an_error_not_a_silent_fallback(monkeypatch):
    lib = N._load()
    original = lib.bp128_cpu_features()
    cpu_mask = cpu.encode_mask(cpu.apply_overrides(cpu.decode_mask(original), "none"))
    lib.bp128_set_allowed_features(cpu_mask)
    try:
        with pytest.raises(RuntimeError, match="not available"):
            N.set_kernel("avx2")
        assert N.set_kernel("auto") == "scalar"                      # with every optional feature masked, auto is scalar
    finally:
        lib.bp128_set_allowed_features(cpu.encode_mask(cpu.apply_overrides(cpu.decode_mask(original))))


def test_unknown_kernel_name_is_rejected():
    with pytest.raises(ValueError):
        N.set_kernel("neon")


# ------------------------------------------------------------------ decode == reference, per kernel

@pytest.mark.parametrize("n", [0, 1, 4, 127, 128, 129, 255, 256, 257, 1000, 4097])
@pytest.mark.parametrize("gap,tf", [(1, 1), (7, 3), (3000, 60), (2_000_000, 100_000)])
def test_every_kernel_decodes_exactly_what_the_reference_decodes(n, gap, tf):
    rng = random.Random(f"{n}-{gap}-{tf}")
    postings = random_postings(rng, n, gap, tf)
    blob = B._encode_postings(postings)
    for kernel in usable_kernels():
        N.set_kernel(kernel)
        # a buffer with plenty of trailing bytes (SIMD allowed) and one with none (exact path only)
        for padding in (0, 100):
            buf = bytes(blob) + b"\xAA" * padding
            docs, tfs = N.decode_postings(buf, 0, len(blob), n)
            assert list(zip(docs.tolist(), tfs.tolist())) == postings, (kernel, padding)
            # and in the middle of a larger buffer at an unaligned offset
            wrapped = b"xyz" + bytes(blob) + b"\x01" * padding
            docs2, tfs2 = N.decode_postings(wrapped, 3, len(blob), n)
            assert np.array_equal(docs, docs2) and np.array_equal(tfs, tfs2)


def test_all_bit_widths_round_trip_through_every_kernel():
    for width in range(1, 33):
        top = (1 << width) - 1
        # a delta of exactly `top` forces that width; tf kept small so only the delta width varies
        for kernel in usable_kernels():
            N.set_kernel(kernel)
            postings = [(0, 1)] * 0
            doc = 0
            for i in range(130):
                doc += top if i % 17 == 3 else (i % 5)
                postings.append((doc, 1 + i % 9))
            blob = B._encode_postings(postings)
            docs, tfs = N.decode_postings(blob + bytes(64), 0, len(blob), len(postings))
            assert list(zip(docs.tolist(), tfs.tolist())) == postings, (width, kernel)


# ------------------------------------------------------------------ encode == reference, byte for byte

@pytest.mark.parametrize("n", [0, 1, 5, 127, 128, 129, 300, 1024, 5000])
def test_native_encoder_output_is_byte_identical_to_the_reference(n):
    rng = random.Random(n)
    postings = random_postings(rng, n, 400, 30)
    docs = np.array([d for d, _ in postings], dtype=np.uint64)
    tfs = np.array([t for _, t in postings], dtype=np.uint32)
    blob, last = N.encode_postings(docs, tfs)
    assert blob == B._encode_postings(postings)
    assert last == (postings[-1][0] if postings else 0)


def test_chunked_encoding_equals_one_shot_encoding():
    rng = random.Random(99)
    postings = random_postings(rng, 128 * 5 + 17, 90, 12)
    docs = np.array([d for d, _ in postings], dtype=np.uint64)
    tfs = np.array([t for _, t in postings], dtype=np.uint32)
    whole, _ = N.encode_postings(docs, tfs)
    out, prev = b"", 0
    for start in range(0, 128 * 5, 256):
        end = min(start + 256, 128 * 5)
        chunk, prev = N.encode_postings(docs[start:end], tfs[start:end], prev=prev, final=False)
        out += chunk
    tail, _ = N.encode_postings(docs[128 * 5:], tfs[128 * 5:], prev=prev, final=True)
    assert out + tail == whole == B._encode_postings(postings)
    with pytest.raises(N.NativeCodecError):                       # a non-final chunk must be a multiple of 128
        N.encode_postings(docs[:100], tfs[:100], final=False)


def test_encoder_rejects_what_the_reference_rejects():
    ok_docs = np.arange(1, 300, dtype=np.uint64)
    tfs = np.ones(299, dtype=np.uint32)
    for bad_docs, bad_tfs, text in (
        (np.concatenate([ok_docs[:200], ok_docs[190:195], ok_docs[:94]]), tfs, "ascending"),       # goes backwards in a block
        (ok_docs, np.concatenate([tfs[:10], [0], tfs[11:]]), "term frequency"),                   # tf == 0
        (np.concatenate([[0], [1 << 33], ok_docs[:297]]), tfs, "ascending"),                      # delta > uint32 inside a block
    ):
        with pytest.raises(N.NativeCodecError, match=text):
            N.encode_postings(bad_docs, bad_tfs)
    with pytest.raises(N.NativeCodecError, match="ascending"):                                    # tail ordering
        N.encode_postings(np.array([5, 3], dtype=np.uint64), np.array([1, 1], dtype=np.uint32))


def test_duplicate_doc_ids_are_encodable_like_the_reference():
    postings = [(5, 1), (5, 2), (9, 1)]
    docs = np.array([d for d, _ in postings], dtype=np.uint64)
    tfs = np.array([t for _, t in postings], dtype=np.uint32)
    assert N.encode_postings(docs, tfs)[0] == B._encode_postings(postings)


# ------------------------------------------------------------------ malformed input: differential fuzz

def reference_outcome(blob, df):
    try:
        return ("ok", B._decode_postings(memoryview(blob), 0, len(blob), df))
    except B.BP128Error:
        return ("error", None)


def test_native_and_reference_agree_on_corrupted_input():
    rng = random.Random(20261213)
    disagreements = []
    for trial in range(1500):
        n = rng.choice([0, 3, 127, 128, 129, 260, 400])
        postings = random_postings(rng, n, rng.choice([2, 90, 5000]), rng.choice([2, 40]))
        blob = bytearray(B._encode_postings(postings))
        mode = trial % 5
        df = n
        if blob:
            if mode == 0:
                blob[rng.randrange(len(blob))] ^= 1 << rng.randrange(8)
            elif mode == 1:
                del blob[rng.randrange(len(blob)):]
            elif mode == 2:
                for _ in range(3):
                    blob[rng.randrange(len(blob))] = rng.randrange(256)
            elif mode == 3:
                blob.append(rng.randrange(256))
            else:
                df = n + rng.choice([-1, 1, 128])
        df = max(0, df)
        want = reference_outcome(bytes(blob), df)
        for kernel in usable_kernels():
            N.set_kernel(kernel)
            try:
                docs, tfs = N.decode_postings(bytes(blob) + bytes(70), 0, len(blob), df)
                got = ("ok", list(zip(docs.tolist(), tfs.tolist())))
            except N.NativeCodecError:
                got = ("error", None)
            if got != want:
                disagreements.append((trial, mode, kernel, got[0], want[0]))
    assert not disagreements, disagreements[:5]


def test_ranges_outside_the_buffer_are_rejected():
    blob = B._encode_postings([(1, 1), (2, 1)])
    for offset, length in ((-1, 2), (0, len(blob) + 1), (len(blob), 1)):
        with pytest.raises(N.NativeCodecError):
            N.decode_postings(blob, offset, length, 2)


# ------------------------------------------------------------------ document length lookup

def make_table(ids_lens):
    import struct
    return b"".join(struct.pack("<QI", i, l) for i, l in ids_lens)


def test_lookup_matches_a_dictionary_and_reports_the_first_missing_id():
    rng = random.Random(5)
    ids = sorted(rng.sample(range(1, 100000), 3000))
    table = make_table((i, rng.randrange(1, 500)) for i in ids)
    want = {i: struct_len for i, struct_len in zip(ids, np.frombuffer(table, dtype=np.dtype([("i", "<u8"), ("l", "<u4")]))["l"])}
    query = np.array(sorted(rng.sample(ids, 400)), dtype=np.uint64)
    got = N.lookup_doc_lengths(table, len(ids), query)
    assert [int(want[int(q)]) for q in query] == got.tolist()
    missing = sorted(set(query.tolist()) | {ids[-1] + 7})
    with pytest.raises(KeyError) as err:
        N.lookup_doc_lengths(table, len(ids), np.array(missing, dtype=np.uint64))
    assert err.value.args[0] == ids[-1] + 7
    assert N.lookup_doc_lengths(b"", 0, np.array([], dtype=np.uint64)).size == 0


def test_lookup_rows_returns_row_indexes_that_match_the_table():
    rng = random.Random(6)
    ids = sorted(rng.sample(range(1, 50000), 1200))
    lens = [rng.randrange(1, 900) for _ in ids]
    table = make_table(zip(ids, lens))
    query = sorted(rng.sample(ids, 300))
    rows, lengths = N.lookup_rows(table, len(ids), np.array(query, dtype=np.uint64))
    assert [ids[r] for r in rows] == query
    assert [lens[r] for r in rows] == lengths.tolist()
    with pytest.raises(KeyError):
        N.lookup_rows(table, len(ids), np.array([ids[0], ids[-1] + 1], dtype=np.uint64))


# ------------------------------------------------------------------ legacy API and CPU overrides

def test_legacy_unpack_words_still_works_for_every_width():
    rng = random.Random(1)
    for width in range(1, 33):
        values = [rng.randrange(1 << width) for _ in range(128)]
        block = B.pack_block(values)
        words, kernel = N.unpack_words(block, 1, width)
        assert words == values and kernel in ("avx2", "native-scalar")


def test_cpu_feature_overrides_never_add_capability():
    detected = cpu.decode_mask(N._load().bp128_cpu_features())
    assert cpu.apply_overrides(detected, "none") == frozenset()
    assert cpu.apply_overrides(detected, "avx2,avx512f") == detected & {"avx2", "avx512f"}
    assert cpu.apply_overrides(detected, "-avx512vbmi") == detected - {"avx512vbmi"}
    with pytest.raises(cpu.CpuFeatureError, match="unknown"):
        cpu.apply_overrides(detected, "avx3")
    with pytest.raises(cpu.CpuFeatureError, match="mix"):
        cpu.apply_overrides(detected, "avx2,-bmi2")


# ------------------------------------------------------------------ prefix-sum boundaries (32-bit SIMD scan is valid to width 25)

@pytest.mark.parametrize("delta", [(1 << 24) - 1, (1 << 25) - 1, 1 << 25, (1 << 26) - 1, (1 << 31), 0xFFFFFFFF])
def test_maximal_deltas_decode_exactly_around_the_32_bit_scan_limit(delta):
    # 128 maximal deltas in a block sum to 2**32 - 128 at width 25: the largest the u32 scan must handle
    postings, doc = [], 0
    for i in range(128 * 3 + 5):
        doc += delta if i % 2 == 0 or delta < (1 << 26) else 1
        postings.append((doc, 1 + i % 7))
    blob = B._encode_postings(postings)
    for kernel in usable_kernels():
        N.set_kernel(kernel)
        docs, tfs = N.decode_postings(blob + bytes(64), 0, len(blob), len(postings))
        assert list(zip(docs.tolist(), tfs.tolist())) == postings, (delta, kernel)


def test_all_deltas_at_width_25_in_every_block_position():
    top = (1 << 25) - 1
    postings, doc = [], 0
    for i in range(128 * 4):
        doc += top
        postings.append((doc, 1))
    blob = B._encode_postings(postings)
    for kernel in usable_kernels():
        N.set_kernel(kernel)
        docs, _ = N.decode_postings(blob + bytes(64), 0, len(blob), len(postings))
        assert docs.tolist() == [d for d, _ in postings], kernel


def test_uint64_overflow_in_the_tail_is_rejected_like_the_reference():
    # a full block followed by a tail posting whose delta would wrap the uint64 doc id
    head = [(1000 + i, 1) for i in range(128)]
    blob = bytearray(B._encode_postings(head))
    blob += bytes([0xFF] * 9 + [0x01])         # varint delta = 2**64 - 1
    blob += bytes([0x01])                      # tf = 1
    want = reference_outcome(bytes(blob), 129)
    assert want[0] == "error"
    for kernel in usable_kernels():
        N.set_kernel(kernel)
        with pytest.raises(N.NativeCodecError):
            N.decode_postings(bytes(blob) + bytes(64), 0, len(blob), 129)


def test_zero_term_frequency_is_rejected_in_every_lane_position():
    postings = [(i + 1, 1) for i in range(128)]
    blob = bytearray(B._encode_postings(postings))
    tf_block = 4 + 16 * blob[0] + 0            # offset of the tf block (after header + delta block)
    width = blob[1]
    for lane in (0, 1, 7, 8, 15, 16, 63, 64, 127):
        corrupted = bytearray(blob)
        # clear the bits of tf[lane] -> becomes 0 (lowest tf width is 1 bit, all-ones; zero it)
        bit = lane * width
        for b in range(width):
            corrupted[tf_block + ((bit + b) >> 3)] &= ~(1 << ((bit + b) & 7)) & 0xFF
        assert reference_outcome(bytes(corrupted), 128)[0] == "error"
        for kernel in usable_kernels():
            N.set_kernel(kernel)
            with pytest.raises(N.NativeCodecError, match="invalid decoded posting"):
                N.decode_postings(bytes(corrupted) + bytes(64), 0, len(corrupted), 128)


# ------------------------------------------------------------------ auto policy

def test_auto_prefers_avx2_and_avx512_is_opt_in():
    N.set_kernel("auto")
    N.set_auto_prefer_avx512(False)
    assert N.active_kernel() in ("avx2", "scalar")                     # never avx512 unless asked
    if "avx512" in usable_kernels():
        assert N.set_kernel("avx512") == "avx512"                       # explicit request works
        N.set_kernel("auto")
        N.set_auto_prefer_avx512(True)
        assert N.active_kernel() == "avx512"                            # or the prefer flag
        N.set_auto_prefer_avx512(False)
        assert N.active_kernel() in ("avx2", "scalar")
