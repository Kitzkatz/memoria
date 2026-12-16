"""massingest CLI (inspect / dry-run / parsing) and the JSONL event sink."""
import gzip
import json

import pytest

from massingest import cli
from massingest import profiles as P
from massingest.events import JsonlEventSink, fanout, read_events


def jl(path, rows, opener=open):
    with opener(path, "wt", encoding="utf-8") as h:
        for r in rows:
            h.write(json.dumps(r) + "\n")


# ---------------------------------------------------------------- events

def test_sink_writes_one_json_line_per_event_and_reads_back(tmp_path):
    path = tmp_path / "sub" / "events.jsonl"
    with JsonlEventSink(path) as sink:
        sink({"type": "start", "n": 1})
        sink({"type": "progress", "committed": 5, "weird": object()})
    events = read_events(path)
    assert [e["type"] for e in events] == ["start", "progress"]
    assert events[1]["committed"] == 5


def test_read_events_filters_pages_and_tolerates_torn_tail(tmp_path):
    path = tmp_path / "e.jsonl"
    path.write_text('{"type":"a"}\n{"type":"b"}\n{"type":"a"}\n{"type":"b","half')
    assert [e["type"] for e in read_events(path)] == ["a", "b", "a"]
    assert len(read_events(path, types=["a"])) == 2
    assert len(read_events(path, since=1)) == 2
    assert len(read_events(path, limit=1)) == 1
    assert read_events(tmp_path / "missing.jsonl") == []


def test_fanout_isolates_failing_sinks():
    seen = []

    def bad(_):
        raise RuntimeError("boom")

    fanout(bad, None, seen.append)({"type": "x"})
    assert seen == [{"type": "x"}]


# ---------------------------------------------------------------- parser

def test_parser_defaults_and_flags():
    p = cli.build_parser()
    a = p.parse_args(["ingest", "--source", "x.tsv"])
    assert a.batch_size is None and a.embed_batch_size is None      # resolved from this machine at run time
    assert a.format == "auto" and not a.fts5 and not a.dry_run and a.store == "isolated"
    assert a.on_duplicate == "error" and not a.dedupe_text and not a.consolidate and not a.no_autoconfig and not a.no_shards
    a = p.parse_args(["ingest", "--source", "x", "--config-profile", "p", "--config-profile", "q",
                      "--no-embed-length-sort", "--events-jsonl", "e.jsonl", "--limit-docs", "10"])
    assert a.config_profile == ["p", "q"] and a.no_embed_length_sort and a.limit_docs == 10


def test_parser_requires_a_command_and_source():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([])
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["ingest"])


@pytest.mark.parametrize("name,expected", [
    ("corpus.jsonl.gz", "corpus"), ("data.tsv", "data"), ("longmemeval_s.json", "longmemeval_s"), ("plain", "plain")])
def test_default_dataset_name(tmp_path, name, expected):
    assert cli.default_dataset_name(str(tmp_path / name)) == expected


def test_default_dataset_name_for_a_directory_is_its_name(tmp_path):
    shards = tmp_path / "my-shards"
    shards.mkdir()
    assert cli.default_dataset_name(str(shards)) == "my-shards"


# ---------------------------------------------------------------- inspect

def test_inspect_file_text_and_json(tmp_path, capsys):
    p = tmp_path / "c.jsonl.gz"
    jl(p, [{"id": str(i), "text": f"hello {i}"} for i in range(5)], gzip.open)
    assert cli.main(["inspect", "--source", str(p), "--count"]) == 0
    out = capsys.readouterr().out
    assert "format=jsonl" in out and "Records: 5" in out and "'hello 0'" in out

    assert cli.main(["inspect", "--source", str(p), "--json", "--preview", "2"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["format"] == "jsonl" and len(data["preview"]) == 2 and data["kind"] == "file"


def test_inspect_single_json_file_dataset(tmp_path, capsys):
    p = tmp_path / "longmemeval.json"
    p.write_text(json.dumps([{"id": "q1", "text": "alpha"}, {"id": "q2", "text": "beta"}]))
    assert cli.main(["inspect", "--source", str(p), "--json", "--count"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["format"] == "json" and data["records"] == 2


def test_inspect_directory_of_shards(tmp_path, capsys):
    for n in (1, 2):
        jl(tmp_path / f"s{n}.jsonl", [{"id": f"{n}-{i}", "text": "t"} for i in range(3)])
    assert cli.main(["inspect", "--source", str(tmp_path), "--json", "--count"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["kind"] == "directory" and data["files"] == 2 and data["records"] == 6


def test_inspect_missing_source_is_a_clean_error(tmp_path, capsys):
    assert cli.main(["inspect", "--source", str(tmp_path / "nope.tsv")]) == 2
    assert "cannot read source" in capsys.readouterr().err


def test_inspect_unknown_fields_is_a_clean_error(tmp_path, capsys):
    p = tmp_path / "x.jsonl"
    jl(p, [{"weird": 1}])
    assert cli.main(["inspect", "--source", str(p), "--preview", "1"]) == 3
    assert "no usable records" in capsys.readouterr().err


# ---------------------------------------------------------------- ingest (dry run only: no heavy deps)

def test_ingest_dry_run_fingerprints_and_stores_nothing(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv(P.ENV_VAR, raising=False)
    src = tmp_path / "c.tsv"
    src.write_text("a\tb\n")
    cache = tmp_path / "cache"
    assert cli.main(["ingest", "--source", str(src), "--dataset", "d", "--cache-dir", str(cache), "--dry-run"]) == 0
    assert "dry run OK" in capsys.readouterr().out
    assert not cache.exists()                     # a dry run creates nothing on disk


def test_ingest_exports_the_bulk_profile_for_a_large_source(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv(P.ENV_VAR, raising=False)
    big = tmp_path / "big.jsonl"
    with big.open("wb") as handle:
        handle.truncate(1 << 30)                                   # sparse: no disk used
    decision = P.resolve_default_profiles(["--source", str(big)], {}, user_profiles=[])
    assert decision.applied and decision.profiles == ["bulk_ingest"]


def test_ingest_rejects_an_unknown_explicit_profile(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv(P.ENV_VAR, raising=False)
    src = tmp_path / "c.tsv"
    src.write_text("a\tb\n")
    assert cli.main(["ingest", "--source", str(src), "--config-profile", "ghost", "--dry-run"]) == 2
    assert "Unknown settings profile" in capsys.readouterr().err
