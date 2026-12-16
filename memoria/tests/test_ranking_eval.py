"""Benchmark-independent ranking evaluation: loaders, metrics, run files, consistency checks."""
import gzip
import pytest

from _massingest_helpers import FakeDB
from benchmark import ranking_eval as E


# ------------------------------------------------------------------ metrics

def test_recall_and_map_ignore_zero_relevance_judgments():
    qrels = {"nonrel": 0, "rel-1": 1, "rel-2": 2}
    ranked = ["nonrel", "rel-1", "rel-2"]
    assert E.recall_at_k(ranked, qrels, 2) == 0.5
    assert abs(E.average_precision(ranked, qrels) - (7.0 / 12.0)) < 1e-12


def test_map_does_not_count_duplicate_retrieved_documents_twice():
    qrels = {"rel-1": 1, "rel-2": 1}
    assert abs(E.average_precision(["rel-1", "rel-1", "rel-2"], qrels) - (5.0 / 6.0)) < 1e-12


def test_mrr_at_k_uses_positive_judgments_and_respects_cutoff():
    qrels = {"nonrel": 0, "relevant": 1}
    ranked = ["nonrel", "unjudged", "relevant"]
    assert E.reciprocal_rank_at_k(ranked, qrels, 2) == 0.0
    assert abs(E.reciprocal_rank_at_k(ranked, qrels, 10) - (1.0 / 3.0)) < 1e-12


def test_metrics_work_on_string_integer_ids():
    qrels = {"7": 3, "42": 1, "0": 0}
    ranked = ["0", "7", "999", "42"]
    assert E.reciprocal_rank_at_k(ranked, qrels, 10, relevance_threshold=1) == 0.5
    assert E.reciprocal_rank_at_k(ranked, qrels, 10, relevance_threshold=2) == 0.5
    assert E.recall_at_k(ranked, qrels, 4, relevance_threshold=1) == 1.0
    assert 0 < E.ndcg_at_k(ranked, qrels, 10) <= 1


def test_ndcg_is_one_for_the_ideal_ranking_and_zero_without_judgments():
    qrels = {"a": 3, "b": 2, "c": 1}
    assert E.ndcg_at_k(["a", "b", "c"], qrels, 3) == pytest.approx(1.0)
    assert E.ndcg_at_k(["c", "b", "a"], qrels, 3) < 1.0
    assert E.ndcg_at_k(["a"], {}, 3) == 0.0


# ------------------------------------------------------------------ topics and qrels

def test_queries_and_qrels_parse(tmp_path):
    q, r = tmp_path / "queries.tsv", tmp_path / "qrels.tsv"
    q.write_text("300674\thow many years did william shakespeare live\n371204\twhat is a kudo\n")
    r.write_text("300674\t0\t7\t1\n371204\t0\t42\t1\n")
    assert E.load_queries_tsv(q) == [("300674", "how many years did william shakespeare live"), ("371204", "what is a kudo")]
    assert E.load_qrels_tsv(r) == {"300674": {"7": 1}, "371204": {"42": 1}}


def test_tab_and_space_separated_qrels_agree(tmp_path):
    tabbed, spaced = tmp_path / "t.tsv", tmp_path / "s.txt"
    tabbed.write_text("1\t0\t7\t2\n")
    spaced.write_text("1 0 7 2\n")
    assert E.load_qrels_tsv(tabbed) == E.load_qrels_tsv(spaced) == {"1": {"7": 2}}


def test_three_column_qrels_are_accepted(tmp_path):
    f = tmp_path / "q.txt"
    f.write_text("1 7 2\n")
    assert E.load_qrels_tsv(f) == {"1": {"7": 2}}


def test_qrels_edge_cases(tmp_path):
    f = tmp_path / "q.txt"
    f.write_text("# comment\n\n1 0 7 1\n1 0 7 3\n1 0 9 0\n")
    assert E.load_qrels_tsv(f) == {"1": {"7": 3, "9": 0}}                    # max grade wins for duplicates
    for body, msg in (("1 1 7 1\n", "iteration"), ("1 0 7 x\n", "Non-integer"), ("1 0 7 -1\n", "Negative"),
                      ("1 0\n", "Malformed"), ("", "No qrels")):
        f.write_text(body)
        with pytest.raises(ValueError, match=msg):
            E.load_qrels_tsv(f)


def test_a_utf8_bom_does_not_corrupt_the_first_id(tmp_path):
    bom = "\ufeff".encode("utf-8")
    q, r = tmp_path / "q.tsv", tmp_path / "r.txt"
    q.write_bytes(bom + b"1\tfirst query\n2\tsecond\n")
    r.write_bytes(bom + b"1 0 7 1\n")
    assert E.load_queries_tsv(q)[0] == ("1", "first query")
    assert E.load_qrels_tsv(r) == {"1": {"7": 1}}


def test_invalid_utf8_is_rejected(tmp_path):
    f = tmp_path / "q.tsv"
    f.write_bytes(b"1\t\xff\xfe\n")
    with pytest.raises(UnicodeDecodeError):
        E.load_queries_tsv(f)


def test_duplicate_and_malformed_queries_are_rejected(tmp_path):
    f = tmp_path / "q.tsv"
    f.write_text("1\ta\n1\tb\n")
    with pytest.raises(ValueError, match="Duplicate query ID"):
        E.load_queries_tsv(f)
    f.write_text("1\n")
    with pytest.raises(ValueError, match="Malformed query"):
        E.load_queries_tsv(f)
    f.write_text("")
    with pytest.raises(ValueError, match="No queries"):
        E.load_queries_tsv(f)


def test_topics_and_qrels_must_describe_the_same_queries():
    queries = [("1", "a"), ("2", "b")]
    E.validate_eval_inputs(queries, {"1": {"x": 1}})
    with pytest.raises(RuntimeError, match="no overlapping"):
        E.validate_eval_inputs(queries, {"9": {"x": 1}})
    with pytest.raises(RuntimeError, match="absent from topics"):
        E.validate_eval_inputs(queries, {"1": {"x": 1}, "9": {"x": 1}})


def test_qrels_judged_ids_must_exist_in_the_ledger():
    db = FakeDB()
    with db.lock:
        for pid in ("0", "7", "42"):
            db.conn.execute("INSERT INTO ingestion_documents VALUES ('ds', ?, 1)", (pid,))
        db.conn.commit()
    assert E.validate_qrels_against_source_ledger(db, "ds", {"q": {"0": 1, "7": 2}}) == 2
    with pytest.raises(RuntimeError, match="Qrels/corpus ID mismatch"):
        E.validate_qrels_against_source_ledger(db, "ds", {"q": {"0": 1, "999": 1}})


# ------------------------------------------------------------------ ranked-run files

def test_run_lines_are_ordered_truncated_and_strictly_descending():
    lines = E.run_lines({"q1": ["d1", "d2", "d3"], "q2": ["d9"]}, run_name="r", depth=2)
    assert lines == ["q1 Q0 d1 1 1 r", "q1 Q0 d2 2 0.5 r", "q2 Q0 d9 1 1 r"]
    scores = [float(line.split()[4]) for line in E.run_lines({"q": [f"d{i}" for i in range(50)]})]
    assert scores == sorted(scores, reverse=True) and len(set(scores)) == 50


def test_write_run_file_is_atomic_and_counts_rows(tmp_path):
    out = tmp_path / "nested" / "run.txt"
    assert E.write_run_file(out, {"q1": ["a", "b"]}, run_name="x") == 2
    assert out.read_text().splitlines() == ["q1 Q0 a 1 1 x", "q1 Q0 b 2 0.5 x"]
    assert not list(out.parent.glob("*.tmp"))
    with pytest.raises(ValueError):
        E.run_lines({"q": ["a"]}, depth=0)
