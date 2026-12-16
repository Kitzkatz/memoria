"""The native fast paths must be indistinguishable from the pure-Python reference: same bytes, same scores, same order."""
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from retrieval.backends import bp128 as B
from retrieval.backends import native_codec as N

pytestmark = pytest.mark.skipif(not N.available(), reason="native codec unavailable")
REPO = Path(__file__).resolve().parent.parent


def make_rows(n_docs, vocab, seed, length=14):
    rng = random.Random(seed)
    words = [f"w{i}" for i in range(vocab)]
    weights = [1.0 / (i + 1) ** 1.1 for i in range(vocab)]
    return [{"id": 3 * i + 7, "tokens": rng.choices(words, weights, k=max(1, int(rng.gauss(length, 4))))} for i in range(n_docs)], words, weights


def build(rows, path, native, **kw):
    original = N.available
    if not native:
        N.available = lambda: False
    try:
        return B.BP128Backend.build(rows, path, **kw)
    finally:
        N.available = original


def artifact_bytes(directory):
    return {p.name: p.read_bytes() for p in sorted(Path(directory).iterdir()) if p.name != "manifest.json"}


@pytest.mark.parametrize("docs,vocab", [(40, 10), (700, 60), (3000, 400)])
def test_native_and_reference_builders_write_identical_artifacts(tmp_path, docs, vocab):
    rows, _, _ = make_rows(docs, vocab, seed=docs)
    a = build(rows, tmp_path / "native", True)
    b = build(rows, tmp_path / "reference", False)
    a.close(); b.close()
    assert artifact_bytes(tmp_path / "native") == artifact_bytes(tmp_path / "reference")
    ma = json.loads((tmp_path / "native" / "manifest.json").read_text())
    mb = json.loads((tmp_path / "reference" / "manifest.json").read_text())
    assert ma["checksums"] == mb["checksums"]
    assert {k: v for k, v in ma.items()} == {k: v for k, v in mb.items()}      # build mode leaves no trace in the manifest


def test_multi_chunk_terms_build_identically(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "_ENCODE_CHUNK", 256)                               # force several native calls per term
    rows, _, _ = make_rows(1500, 8, seed=3)                                    # very common terms: df ~ 1000+
    a = build(rows, tmp_path / "native", True)
    b = build(rows, tmp_path / "reference", False)
    a.close(); b.close()
    assert artifact_bytes(tmp_path / "native") == artifact_bytes(tmp_path / "reference")


@pytest.fixture(params=["dense", "sorted"])
def accumulation(request, monkeypatch):
    """Exercise both score-accumulation strategies of the fast path against the same reference."""
    if request.param == "sorted":
        monkeypatch.setattr(B, "_DENSE_MAX_DOCS", 0)
        monkeypatch.setattr(B, "_DENSE_ALWAYS_BELOW", 0)
    else:
        monkeypatch.setattr(B, "_DENSE_ALWAYS_BELOW", 10 ** 9)
    return request.param


@pytest.mark.parametrize("seed", range(6))
def test_fast_search_is_bit_identical_to_the_reference(tmp_path, seed, accumulation):
    rows, words, weights = make_rows(2500, 300, seed=seed)
    backend = build(rows, tmp_path / "idx", True)
    rng = random.Random(seed + 100)
    for _ in range(150):
        k = rng.choice([1, 2, 3, 5, 8])
        query = rng.choices(words, weights, k=k) + (["not-in-vocabulary"] if rng.random() < 0.2 else [])
        limit = rng.choice([1, 3, 10, 50, 5000])
        fast, fast_diag = backend.search(query, limit=limit)
        ref, ref_diag = backend.search_reference(query, limit=limit)
        assert fast == ref, (accumulation, query, limit)          # exact: ids, order, and every score bit
        assert fast_diag == ref_diag
    backend.close()


def test_the_dense_and_sorted_paths_agree_with_each_other_on_a_sparse_id_space(tmp_path, monkeypatch):
    """Non-contiguous, widely spaced doc ids: rows are not ids, and untouched rows must never leak in."""
    rng = random.Random(8)
    ids = sorted(rng.sample(range(1, 10 ** 9), 4000))
    rows = [{"id": i, "tokens": rng.choices([f"t{j}" for j in range(40)], k=rng.randint(1, 12))} for i in ids]
    backend = build(rows, tmp_path / "idx", True)
    for strategy in ("dense", "sorted"):
        monkeypatch.setattr(B, "_DENSE_ALWAYS_BELOW", 10 ** 9 if strategy == "dense" else 0)
        monkeypatch.setattr(B, "_DENSE_MAX_DOCS", 8_000_000 if strategy == "dense" else 0)
        for q in (["t0"], ["t1", "t2"], ["t3", "t3", "t39"], ["t7", "nope"]):
            assert backend.search(q, limit=25) == backend.search_reference(q, limit=25), (strategy, q)
    backend.close()


def test_fast_search_orders_exact_score_ties_by_document_id(tmp_path):
    rows = [{"id": i, "tokens": ["same", "same"]} for i in range(1, 41)]        # all 40 docs score identically
    backend = build(rows, tmp_path / "idx", True)
    fast, _ = backend.search(["same"], limit=7)
    ref, _ = backend.search_reference(["same"], limit=7)
    assert fast == ref and [d for d, _ in fast] == list(range(1, 8))
    backend.close()


def test_edge_cases_match(tmp_path):
    rows, words, _ = make_rows(300, 30, seed=1)
    backend = build(rows, tmp_path / "idx", True)
    for tokens, limit in (([], 5), (["zzz"], 5), (["w0"], 0), (["w0", "w0", "w1"], 4), ([""], 3)):
        assert backend.search(tokens, limit=limit) == backend.search_reference(tokens, limit=limit)
    with pytest.raises(NotImplementedError):
        backend.search(["w0"], weighted_phrases=[{"phrase": "a b"}])
    backend.close()


def test_empty_index_and_closed_backend(tmp_path):
    backend = build([], tmp_path / "empty", True)
    assert backend.search(["x"], limit=5)[0] == []
    backend.close()
    with pytest.raises(RuntimeError, match="not open"):
        backend.search(["x"])


def test_unknown_document_reference_is_reported_like_the_reference(tmp_path):
    rows, _, _ = make_rows(400, 20, seed=2)
    backend = build(rows, tmp_path / "idx", True)
    # corrupt the document table by dropping a document the postings still reference, then reopen without checksums
    docs = (tmp_path / "idx" / "documents.bin")
    data = docs.read_bytes()
    docs.write_bytes(data[:12 * 5] + data[12 * 6:])
    manifest = json.loads((tmp_path / "idx" / "manifest.json").read_text())
    manifest["document_count"] -= 1
    manifest["checksums"] = {}
    (tmp_path / "idx" / "manifest.json").write_text(json.dumps(manifest))
    backend.close()
    reopened = B.BP128Backend(tmp_path / "idx").open()
    with pytest.raises(B.BP128Error, match="unknown document"):
        reopened.search(["w0", "w1", "w2"], limit=10)
    with pytest.raises(B.BP128Error, match="unknown document"):
        reopened.search_reference(["w0", "w1", "w2"], limit=10)
    reopened.close()


def test_scoring_path_can_be_forced_to_the_reference(tmp_path, monkeypatch):
    rows, words, _ = make_rows(200, 20, seed=5)
    backend = build(rows, tmp_path / "idx", True)
    monkeypatch.setenv("MEMORIA_BP128_SCORING", "reference")
    monkeypatch.setattr(backend, "_search_fast", lambda *a, **k: pytest.fail("fast path used"))
    assert backend.search(["w0", "w1"], limit=5) == backend.search_reference(["w0", "w1"], limit=5)
    backend.close()


def run_clean_process(code, **env):
    full = dict(os.environ, PYTHONPATH=str(REPO), **env)
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=full, cwd=REPO)


def test_native_built_artifact_is_readable_without_native_code(tmp_path):
    """The artifact format is architecture-neutral: build with SIMD, read with nothing but Python."""
    rows, words, weights = make_rows(1200, 120, seed=11)
    backend = build(rows, tmp_path / "idx", True)
    queries = [random.Random(i).choices(words, weights, k=3) for i in range(40)]
    expected = [backend.search(q, limit=10)[0] for q in queries]
    backend.close()
    code = (
        "import json, sys\n"
        "from retrieval.backends import bp128, native_codec\n"
        "assert not native_codec.available(), native_codec.status()\n"
        f"b = bp128.BP128Backend(r'{tmp_path / 'idx'}').open()\n"
        f"qs = json.loads(sys.argv[1])\n"
        "print(json.dumps([b.search(q, limit=10)[0] for q in qs]))\n"
    )
    result = subprocess.run([sys.executable, "-c", code, json.dumps(queries)], capture_output=True, text=True,
                            env=dict(os.environ, PYTHONPATH=str(REPO), MEMORIA_BP128_NATIVE="off"), cwd=REPO)
    assert result.returncode == 0, result.stderr
    assert [[tuple(x) for x in r] for r in json.loads(result.stdout)] == expected


def test_forcing_an_unsupported_kernel_degrades_to_the_reference_not_a_crash(tmp_path):
    result = run_clean_process(
        "from retrieval.backends import native_codec as n, bp128\n"
        "print(n.available(), n.status()['error'])\n"
        "blob = bp128._encode_postings([(1,1),(5,2)])\n"
        "print(bp128._decode_postings(memoryview(blob), 0, len(blob), 2))\n",
        MEMORIA_CPU_FEATURES="none", MEMORIA_BP128_KERNEL="avx512")
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    assert lines[0].startswith("False") and "not available" in lines[0]
    assert lines[1] == "[(1, 1), (5, 2)]"


def test_a_cpu_feature_typo_is_reported_and_the_reference_still_works():
    result = run_clean_process(
        "from retrieval.backends import native_codec as n\nprint(n.available(), n.status()['error'])",
        MEMORIA_CPU_FEATURES="avx3")
    assert result.returncode == 0 and result.stdout.startswith("False") and "unknown feature" in result.stdout
