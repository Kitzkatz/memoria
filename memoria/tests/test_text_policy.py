from types import SimpleNamespace

from _helpers import override, require
from ingestion import text_policy as tp

LONG = " ".join(f"w{i}" for i in range(1, 101))  # 100 words


def cfg(**kw):
    return SimpleNamespace(**kw)


# ---------------------------------------------------------------- stages

def test_stage_parsing_accepts_lists_strings_and_aliases():
    require(tp.truncation_stages(cfg(TEXT_TRUNCATION_STAGES=[])) == frozenset(), "empty = none")
    require(tp.truncation_stages(cfg(TEXT_TRUNCATION_STAGES=["pre"])) == {"pre"}, "pre")
    require(tp.truncation_stages(cfg(TEXT_TRUNCATION_STAGES=["post"])) == {"post"}, "post")
    require(tp.truncation_stages(cfg(TEXT_TRUNCATION_STAGES=["pre", "post"])) == {"pre", "post"}, "both")
    require(tp.truncation_stages(cfg(TEXT_TRUNCATION_STAGES=["both"])) == {"pre", "post"}, "alias both")
    require(tp.truncation_stages(cfg(TEXT_TRUNCATION_STAGES="pre+post")) == {"pre", "post"}, "string form")
    require(tp.truncation_stages(cfg(TEXT_TRUNCATION_STAGES=["PRE", "bogus"])) == {"pre"}, "case + junk ignored")


def test_default_policy_is_a_no_op():
    require(tp.policy_is_default(cfg()), "no settings = default policy")
    require(tp.embedding_inputs(LONG, cfg()) == [LONG], "embeds the text unchanged, once")
    require(tp.served_text(LONG, cfg()) == (LONG, False), "serves the text unchanged")
    with override(TEXT_TRUNCATION_STAGES=[], CHUNKING_ENABLED=False):
        require(tp.embedding_inputs(LONG) == [LONG], "real settings default to a no-op as well")


# ------------------------------------------------------------ truncation

def test_truncate_words_preserves_original_spacing():
    out, cut = tp.truncate_text("a  b\nc d e", 3)
    require((out, cut) == ("a  b\nc", True), f"got {out!r}")
    require(tp.truncate_text("a b", 5) == ("a b", False), "short text untouched")
    require(tp.truncate_text("", 3) == ("", False), "empty")
    require(tp.truncate_text("a b c", 0) == ("a b c", False), "0 disables")


def test_truncate_chars_and_ellipsis():
    out, cut = tp.truncate_text("hello world again", 11, unit="chars", ellipsis="...")
    require((out, cut) == ("hello world...", True), f"got {out!r}")
    require(tp.truncate_text("hello", 11, unit="chars") == ("hello", False), "under the limit")


def test_mode_none_embeds_and_serves_everything():
    c = cfg(TEXT_TRUNCATION_STAGES=[])
    require(tp.pre_truncate(LONG, c) == LONG, "pre off")
    require(tp.served_text(LONG, c)[1] is False, "post off")


def test_mode_pre_truncates_embedding_only():
    c = cfg(TEXT_TRUNCATION_STAGES=["pre"], PRE_TRUNCATION_MAX=10, POST_TRUNCATION_MAX=5)
    embedded = tp.embedding_inputs(LONG, c)
    require(len(embedded) == 1 and tp.count_units(embedded[0]) == 10, "embedding input is 10 words")
    require(embedded[0] == " ".join(f"w{i}" for i in range(1, 11)), "it is the head of the text")
    require(tp.served_text(LONG, c) == (LONG, False), "'pre' alone never changes what is served")


def test_mode_post_embeds_whole_and_serves_truncated():
    c = cfg(TEXT_TRUNCATION_STAGES=["post"], PRE_TRUNCATION_MAX=10, POST_TRUNCATION_MAX=20,
            POST_TRUNCATION_ELLIPSIS="...")
    require(tp.embedding_inputs(LONG, c) == [LONG], "'post' alone embeds the whole text")
    served, cut = tp.served_text(LONG, c)
    require(cut is True, "flagged as truncated")
    require(tp.count_units(served.replace("...", "")) == 20, f"served 20 words, got {served!r}")
    require(served.endswith("..."), "ellipsis appended")


def test_mode_pre_and_post_serves_truncation_of_the_truncated_text():
    # pre keeps 30 words, post keeps 50: post cannot resurrect what pre cut
    c = cfg(TEXT_TRUNCATION_STAGES=["pre", "post"], PRE_TRUNCATION_MAX=30, POST_TRUNCATION_MAX=50,
            POST_TRUNCATION_ELLIPSIS="")
    require(tp.count_units(tp.embedding_inputs(LONG, c)[0]) == 30, "embedded text is pre-truncated")
    served, cut = tp.served_text(LONG, c)
    require(tp.count_units(served) == 30, f"served text is capped by the pre stage, got {tp.count_units(served)}")
    require(cut is True, "still flagged: the original was shortened")

    # post tighter than pre: truncation of the truncated text
    c2 = cfg(TEXT_TRUNCATION_STAGES=["pre", "post"], PRE_TRUNCATION_MAX=30, POST_TRUNCATION_MAX=12,
             POST_TRUNCATION_ELLIPSIS="")
    served2, _ = tp.served_text(LONG, c2)
    require(served2 == " ".join(f"w{i}" for i in range(1, 13)), "head of the pre-truncated text")


def test_short_text_is_never_flagged_truncated():
    c = cfg(TEXT_TRUNCATION_STAGES=["pre", "post"], PRE_TRUNCATION_MAX=500, POST_TRUNCATION_MAX=500)
    require(tp.served_text("short text", c) == ("short text", False), "nothing to cut")


# -------------------------------------------------------------- chunking

def test_chunking_disabled_returns_single_input():
    require(tp.embedding_inputs(LONG, cfg(CHUNKING_ENABLED=False, CHUNK_SIZE=10)) == [LONG], "off")


def test_chunk_text_respects_size_and_covers_all_words():
    text = " ".join(f"w{i}" for i in range(1, 121))
    chunks = tp.chunk_text(text, size=40, overlap=0)
    require(len(chunks) == 3, f"120 words / 40 = 3 chunks, got {len(chunks)}")
    require(all(tp.count_units(c) <= 40 for c in chunks), "no chunk exceeds the size")
    require(" ".join(chunks).split() == text.split(), "without overlap the chunks tile the text")


def test_chunk_text_overlap_repeats_context_and_makes_progress():
    sentences = ". ".join(" ".join(f"s{i}w{j}" for j in range(8)) for i in range(12)) + "."
    chunks = tp.chunk_text(sentences, size=30, overlap=10)
    require(len(chunks) > 3, "multiple chunks")
    seen = " ".join(chunks).split()
    require(set(sentences.replace(".", "").split()) <= set(w.strip(".") for w in seen), "nothing is lost")
    shared = set(chunks[0].split()) & set(chunks[1].split())
    require(shared, "adjacent chunks overlap")
    require(len(chunks) < 20, "overlap must not cause runaway chunking")


def test_chunk_text_splits_one_giant_sentence():
    giant = " ".join(f"w{i}" for i in range(1, 101))  # no sentence punctuation
    chunks = tp.chunk_text(giant, size=25, overlap=0)
    require(len(chunks) == 4 and all(tp.count_units(c) <= 25 for c in chunks), "hard-split to size")


def test_chunk_text_merges_tiny_tail_and_caps_count():
    text = " ".join(f"w{i}" for i in range(1, 52))  # 51 words
    chunks = tp.chunk_text(text, size=25, overlap=0, min_units=5)
    require(len(chunks) == 2 and tp.count_units(chunks[-1]) == 26, "1-word tail merged into the previous chunk")
    capped = tp.chunk_text(" ".join(f"w{i}" for i in range(400)), size=10, overlap=0, max_chunks=5)
    require(len(capped) == 5, "max_chunks respected")


def test_chunk_text_short_text_is_single_unchanged_chunk():
    require(tp.chunk_text("tiny text", size=50, overlap=10) == ["tiny text"], "unchanged")


def test_truncation_then_chunking_compose():
    c = cfg(TEXT_TRUNCATION_STAGES=["pre"], PRE_TRUNCATION_MAX=60, CHUNKING_ENABLED=True,
            CHUNK_SIZE=20, CHUNK_OVERLAP=0, CHUNK_MIN_UNITS=0, CHUNK_MAX_PER_MEMORY=64)
    chunks = tp.embedding_inputs(LONG, c)
    require(sum(tp.count_units(x) for x in chunks) == 60, "chunks come from the pre-truncated text")

    none = cfg(TEXT_TRUNCATION_STAGES=[], CHUNKING_ENABLED=True, CHUNK_SIZE=20, CHUNK_OVERLAP=0,
               CHUNK_MIN_UNITS=0, CHUNK_MAX_PER_MEMORY=64)
    require(sum(tp.count_units(x) for x in tp.embedding_inputs(LONG, none)) == 100, "no truncation: all 100 words")


# ------------------------------------------------------------- embedding

class CountingEmbedder:
    skip = False

    def __init__(self):
        self.calls = []

    def embed(self, text):
        self.calls.append(("embed", text))
        return [float(len(text.split())), 1.0]

    def embed_many(self, texts):
        self.calls.append(("embed_many", list(texts)))
        return [[float(len(t.split())), 1.0] for t in texts]


def test_embed_memory_default_policy_makes_the_same_single_call():
    emb = CountingEmbedder()
    result = tp.embed_memory(emb, "hello world", cfg())
    require(emb.calls == [("embed", "hello world")], f"exactly one plain embed(), got {emb.calls}")
    require(result.vector == [2.0, 1.0] and not result.chunked, "plain result")


def test_embed_memory_chunks_and_pools():
    emb = CountingEmbedder()
    c = cfg(CHUNKING_ENABLED=True, CHUNK_SIZE=10, CHUNK_OVERLAP=0, CHUNK_MIN_UNITS=0, CHUNK_MAX_PER_MEMORY=64)
    result = tp.embed_memory(emb, " ".join(f"w{i}" for i in range(30)), c)
    require(result.chunked and len(result.chunks) == 3, "three chunk vectors")
    require(len(result.vector) == 2, "representative vector keeps the dimension")
    # pooled vector keeps the mean norm of the chunks
    norm = lambda v: sum(x * x for x in v) ** 0.5
    mean_norm = sum(norm(v) for v in result.chunks) / 3
    require(abs(norm(result.vector) - mean_norm) < 1e-9, "pooled vector is re-scaled to the mean chunk norm")


def test_embed_memory_returns_none_when_embedder_is_disabled():
    class Skip:
        skip = True
        def embed(self, text):
            return []
    require(tp.embed_memory(Skip(), "text", cfg()) is None, "no vector -> None")


def test_embed_memories_batches_and_stays_aligned():
    emb = CountingEmbedder()
    c = cfg(CHUNKING_ENABLED=True, CHUNK_SIZE=10, CHUNK_OVERLAP=0, CHUNK_MIN_UNITS=0, CHUNK_MAX_PER_MEMORY=64)
    texts = ["short one", " ".join(f"w{i}" for i in range(25)), "another short"]
    results = tp.embed_memories(emb, texts, c)

    require(len(emb.calls) == 1 and emb.calls[0][0] == "embed_many", "one batched call for everything")
    require([r.chunked for r in results] == [False, True, False], "chunking only where needed")
    require(results[0].vector == [2.0, 1.0] and results[2].vector == [2.0, 1.0], "alignment preserved")
    require(len(results[1].chunks) == 3, "25 words -> 3 chunks of <= 10")


def test_reembed_rows_matches_store_policy():
    emb = CountingEmbedder()
    c = cfg(CHUNKING_ENABLED=True, CHUNK_SIZE=10, CHUNK_OVERLAP=0, CHUNK_MIN_UNITS=0, CHUNK_MAX_PER_MEMORY=64)
    rows = [
        {"id": 1, "normalized_text": "tiny"},
        {"id": 2, "normalized_text": " ".join(f"w{i}" for i in range(25))},
        {"id": 3, "normalized_text": ""},
    ]
    ids, vectors, chunk_vectors, cache_ids, cache_vectors = tp.reembed_rows(emb, rows, c)

    require(ids == [1, 2], "rows without text are skipped")
    require(list(chunk_vectors) == [2] and len(chunk_vectors[2]) == 3, "only the long row is chunked")
    from retrieval.chunk_ids import chunk_vector_id
    require(cache_ids == [1, 2] + [chunk_vector_id(2, k) for k in range(3)], "cache keeps composite chunk IDs")
    require(len(cache_vectors) == len(cache_ids), "ids and vectors stay aligned")


# ------------------------------------------------------- served response

def _candidate(mem_id, text):
    from datetime import datetime
    memory = SimpleNamespace(
        id=mem_id, text=text, normalized_text=text.lower(), memory_type="general",
        importance=0.5, created_at=datetime(2024, 1, 1), last_accessed=datetime(2024, 1, 1),
        token_count=len(text.split()), tokens=text.lower().split(), metadata={}, entities=[],
        relationships=[],
    )
    return SimpleNamespace(memory=memory, distance=0.1, normalized_score=0.5, final_score=0.5,
                           graph_hit=False, diagnostics={}, mmr_score=0.0, diversity_score=0.0)


def test_response_builder_truncates_only_what_is_served():
    from system._response_builder import build_response

    candidate = _candidate(7, LONG)

    with override(TEXT_TRUNCATION_STAGES=[]):
        plain = build_response([candidate], limit=10)[0]
    require(plain["text"] == LONG and "text_truncated" not in plain, "default output is unchanged")

    with override(TEXT_TRUNCATION_STAGES=["post"], POST_TRUNCATION_MAX=10, POST_TRUNCATION_ELLIPSIS="..."):
        served = build_response([candidate], limit=10)[0]
    require(served["text"].endswith("..."), "served text is shortened")
    require(served["text_truncated"] is True, "and flagged")
    require(candidate.memory.text == LONG, "the stored memory object is never modified")
    require(len(served["normalized_text"].split()) <= 11, "normalized text is shortened too")
