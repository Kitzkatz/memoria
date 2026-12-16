import json
import pathlib
import sys

from _helpers import require

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import verify_cuad_results as v  # noqa: E402


def _result(ids, count=None):
    return {"question_count": len(ids) if count is None else count,
            "records": [{"question_id": i} for i in ids]}


def test_complete_unique_result_is_consistent():
    r = v.check(_result(["a", "b", "c"]), ["a", "b", "c"])
    require(r["problems"] == [] and r["unique_question_ids"] == 3, r)


def test_missing_duplicate_unexpected_and_count_mismatch_are_all_reported():
    r = v.check(_result(["a", "a", "z"], count=5), ["a", "b", "c"])
    require(r["duplicate_question_ids"] == ["a"], r)
    require(r["missing"] == ["b", "c"] and r["unexpected"] == ["z"], r)
    require(any("question_count" in p for p in r["problems"]), r)


def test_record_without_id_is_reported():
    r = v.check({"records": [{"question_id": "a"}, {}]}, None)
    require(r["records_without_question_id"] == 1 and r["problems"], r)


def test_verifier_is_read_only_and_exit_codes(tmp_path):
    res = tmp_path / "r.json"
    ds = tmp_path / "d.json"
    ds.write_text(json.dumps({"data": [{"paragraphs": [{"qas": [{"id": "a"}, {"id": "b"}]}]}]}), encoding="utf-8")
    res.write_text(json.dumps(_result(["a", "b"])), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    require(v.main([str(res), "--questions", str(ds)]) == 0, "consistent -> 0")
    res.write_text(json.dumps(_result(["a"])), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    require(v.main([str(res), "--questions", str(ds)]) == 1, "missing question -> 1")
    require({p.name: p.read_bytes() for p in tmp_path.iterdir()} == before, "files untouched")
    require(v.main([str(tmp_path / "absent.json")]) == 2, "unreadable -> 2")
