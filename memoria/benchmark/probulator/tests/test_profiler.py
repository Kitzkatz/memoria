import csv
import gzip
import json
import sqlite3
import pytest
from pathlib import Path

from benchmark.probulator import DatasetProbulator, ProfileOptions, profile_dataset
from benchmark.probulator.report import render_markdown, write_reports


def test_profiles_mixed_dataset_and_redacts_sensitive_fields(tmp_path):
    (tmp_path / "records.jsonl").write_text(
        json.dumps({"patient_id": "P-123", "event": "admission", "age": 42}) + "\n" +
        json.dumps({"patient_id": "P-456", "event": "discharge", "age": None}) + "\n",
        encoding="utf-8",
    )
    with (tmp_path / "contracts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["contract_id", "clause", "answer"])
        writer.writeheader()
        writer.writerow({"contract_id": "C1", "clause": "Termination", "answer": "Yes"})
    (tmp_path / "notes.md").write_text("# Dataset\nA short note.", encoding="utf-8")

    profile = profile_dataset(tmp_path)
    assert profile["summary"]["files_discovered"] == 3
    assert profile["dataset_assessment"]["likely_ingestion_style"] == "hybrid"
    jsonl = next(f for f in profile["files"] if f["path"] == "records.jsonl")
    patient_field = next(f for f in jsonl["fields"] if f["path"] == "patient_id")
    assert patient_field["examples"] == ["[redacted]"]
    assert patient_field["observed"] == 2
    assert profile["domain_hints"]  # legal and/or clinical heuristic is deliberately advisory


def test_csv_sampling_and_limits(tmp_path):
    p = tmp_path / "large.csv"
    p.write_text("id,value\n" + "\n".join(f"{i},v{i}" for i in range(20)), encoding="utf-8")
    profile = DatasetProbulator(p, ProfileOptions(sample_rows=5)).scan()
    f = profile["files"][0]
    assert f["records_sampled"] == 5
    assert f["records_total"] == 20
    assert f["truncated"] is True


def test_sqlite_schema_is_read_only_and_profiles_rows(tmp_path):
    db = tmp_path / "sample.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE events (event_id INTEGER PRIMARY KEY, subject_id TEXT, charttime TEXT)")
    conn.execute("INSERT INTO events VALUES (1, 'S1', '2024-01-01 10:00:00')")
    conn.commit(); conn.close()
    profile = profile_dataset(db)
    f = profile["files"][0]
    assert f["format"] == "sqlite"
    assert f["structure"]["tables"][0]["row_count"] == 1
    assert profile["domain_hints"][0]["domain"] == "clinical_or_event_data"
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1
    conn.close()


def test_report_writer_emits_reusable_json_and_markdown(tmp_path):
    (tmp_path / "data.json").write_text(json.dumps([{"id": 1, "text": "hello"}]), encoding="utf-8")
    profile = profile_dataset(tmp_path)
    md = render_markdown(profile)
    assert "Memoria record blueprint" in md
    json_path, md_path = write_reports(profile, tmp_path / "out")
    assert json.loads(json_path.read_text())["probulator_version"] == "1.6.0"
    assert md_path.exists()


def test_file_limit_and_excludes(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "hidden.json").write_text("{}")
    (tmp_path / "a.json").write_text("{}")
    (tmp_path / "b.json").write_text("{}")
    profile = DatasetProbulator(tmp_path, ProfileOptions(max_files=1)).scan()
    assert profile["summary"]["files_discovered"] == 1
    assert profile["summary"]["file_limit_reached"] is True


def test_csv_multiline_cells_and_json_wrapper_detection(tmp_path):
    csv_path = tmp_path / "quoted.csv"
    csv_path.write_text('id,description\n1,"line one\nline two"\n', encoding="utf-8")
    json_path = tmp_path / "wrapped.json"
    json_path.write_text(json.dumps({"dataset": "example", "data": [{"record_id": 1, "nested": {"score": 0.7}}]}), encoding="utf-8")
    profile = profile_dataset(tmp_path)
    csv_result = next(f for f in profile["files"] if f["path"] == "quoted.csv")
    assert csv_result["records_sampled"] == 1
    assert csv_result["fields"]
    json_result = next(f for f in profile["files"] if f["path"] == "wrapped.json")
    assert json_result["structure"]["record_collection_key"] == "data"
    assert any(field["path"] == "nested.score" for field in json_result["fields"])


def test_gzipped_mimic_style_csv_is_profiled_without_extraction(tmp_path):
    path = tmp_path / "chartevents.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        handle.write("subject_id,hadm_id,stay_id,charttime,itemid,value\n")
        handle.write("1001,20001,30001,2024-01-01 10:00:00,220045,80\n")
    profile = profile_dataset(path)
    file_result = profile["files"][0]
    assert file_result["format"] == "csv"
    assert file_result["records_sampled"] == 1
    assert profile["domain_hints"][0]["domain"] == "clinical_or_event_data"


def test_cuad_style_annotation_offsets_and_abstentions(tmp_path):
    payload = {"data": [{"title": "C1", "paragraphs": [{"context": "The term is thirty days.", "qas": [
        {"id": "q1", "question": "Term?", "is_impossible": False, "answers": [{"text": "thirty days", "answer_start": 12}]},
        {"id": "q2", "question": "Notice?", "is_impossible": True, "answers": []},
        {"id": "q3", "question": "Bad offset?", "is_impossible": False, "answers": [{"text": "thirty", "answer_start": 0}]},
    ]}]}]}
    path = tmp_path / "cuad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    result = DatasetProbulator(path).scan()["files"][0]["structure"]["annotation_validation"]
    assert result["counts"]["questions"] == 3
    assert result["counts"]["impossible_questions"] == 1
    assert result["offset_validation"]["valid"] == 1
    assert result["offset_validation"]["text_mismatch"] == 1
    fields = {item["path"]: item for item in DatasetProbulator(path).scan()["files"][0]["fields"]}
    assert "document_identity_candidate" in fields["title"]["role_hints"]
    assert "identifier_candidate" not in fields["title"]["role_hints"]
    assert "question_text_candidate" in fields["paragraphs[].qas[].question"]["role_hints"]
    assert "nested_annotation_collection" in fields["paragraphs[].qas[].answers"]["role_hints"]
    assert "answer_annotation" in fields["paragraphs[].qas[].answers[]"]["role_hints"]
    assert "answer_span_text" in fields["paragraphs[].qas[].answers[].text"]["role_hints"]
    offset_roles = fields["paragraphs[].qas[].answers[].answer_start"]["role_hints"]
    assert "numeric_offset_metadata" in offset_roles
    assert "text_content_candidate" not in offset_roles
    assert "numeric_candidate" not in offset_roles


def test_zip_archive_inventory_and_nested_json_validation(tmp_path):
    import zipfile
    archive_path = tmp_path / "dataset.zip"
    payload = {"context": "hello world", "qas": [{"id": "q", "question": "where", "is_impossible": False, "answers": [{"text": "hello", "answer_start": 0}]}]}
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("nested/data.json", json.dumps(payload))
        archive.writestr("notes/readme.txt", "dataset")
    result = DatasetProbulator(archive_path).scan()["files"][0]
    assert result["format"] == "archive"
    assert result["structure"]["member_count"] == 2
    nested = result["structure"]["nested_structured_profiles"][0]
    assert nested["annotation_validation"]["offset_validation"]["valid"] == 1


def test_archive_member_matches_extracted_copy_by_sha256(tmp_path):
    import zipfile
    payload = json.dumps({"records": [{"id": 1, "text": "same payload"}]}).encode("utf-8")
    (tmp_path / "extracted.json").write_bytes(payload)
    (tmp_path / "other.json").write_text(json.dumps({"records": [{"id": 1, "text": "same payload"}, {"id": 2, "text": "other"}]}), encoding="utf-8")
    with zipfile.ZipFile(tmp_path / "dataset.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("nested/original.json", payload)
    profile = DatasetProbulator(tmp_path).scan()
    reconciliation = profile["reconciliation"]
    assert len(reconciliation["archive_extracted_duplicate_groups"]) == 1
    group = reconciliation["archive_extracted_duplicate_groups"][0]
    assert {source["kind"] for source in group["sources"]} == {"file", "archive_member"}
    assert any("dataset.zip!/nested/original.json" == source["path"] for source in group["sources"])
    assert reconciliation["physical_file_count"] == 3
    assert reconciliation["logical_file_count"] == 2
    assert reconciliation["logical_payload_subject_count"] == 2
    logical_duplicate = reconciliation["logical_duplicate_paths"][0]
    assert {source["kind"] for source in logical_duplicate["provenance"]} == {"file", "archive_member"}
    relationship = next(item for item in reconciliation["identity_set_comparisons"]
                        if "other.json" in item["files"] and "extracted.json" in item["files"])
    assert {source["kind"] for source in relationship["left_provenance"] + relationship["right_provenance"]} == {"file", "archive_member"}


def test_three_archive_extracted_pairs_reduce_twelve_inventory_entries_to_nine(tmp_path):
    import zipfile
    payloads = {
        "CUADv1.json": json.dumps({"data": [{"title": "C1", "paragraphs": [{"context": "x", "qas": [{"id": "q1", "question": "Q?", "is_impossible": True, "answers": []}]}]}]}).encode(),
        "test.json": json.dumps({"data": [{"title": "C2", "paragraphs": [{"context": "y", "qas": [{"id": "q2", "question": "Q?", "is_impossible": True, "answers": []}]}]}]}).encode(),
        "train_separate_questions.json": json.dumps({"data": [{"title": "C3", "paragraphs": [{"context": "z", "qas": [{"id": "q3", "question": "Q?", "is_impossible": True, "answers": []}]}]}]}).encode(),
    }
    for name, payload in payloads.items():
        target = tmp_path / "data" / name
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(payload)
    with zipfile.ZipFile(tmp_path / "data.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in payloads.items():
            archive.writestr(name, payload)
    for index in range(8):
        (tmp_path / f"independent_{index}.txt").write_text(f"independent source {index}")

    reconciliation = DatasetProbulator(tmp_path).scan()["reconciliation"]
    assert reconciliation["physical_file_count"] == 12
    assert len(reconciliation["archive_extracted_duplicate_groups"]) == 3
    assert reconciliation["logical_file_count"] == 9
    assert reconciliation["exact_duplicate_file_copies_collapsed"] == 3
    assert reconciliation["logical_payload_subject_count"] == 11
    assert len(reconciliation["logical_duplicate_paths"]) == 3
    for relationship in reconciliation["identity_set_comparisons"]:
        assert "left_provenance" in relationship and "right_provenance" in relationship


def test_same_size_different_content_is_not_called_duplicate(tmp_path):
    (tmp_path / "a.json").write_text('{"x":1}', encoding="utf-8")
    (tmp_path / "b.json").write_text('{"y":1}', encoding="utf-8")
    profile = DatasetProbulator(tmp_path).scan()
    assert profile["reconciliation"]["exact_duplicate_groups"] == []


def test_annotation_counts_are_full_tree_and_answerability_mismatches_are_reported():
    from benchmark.probulator.validation import validate_annotations
    payload = {"paragraphs": [{"context": "abc", "qas": [
        {"id": "q1", "is_impossible": True, "answers": [{"text": "a", "answer_start": 0}]},
        {"id": "q2", "is_impossible": False, "answers": []},
    ]}]}
    result = validate_annotations(payload)
    assert result["counts"]["questions"] == 2
    assert result["counts"]["answer_objects"] == 1
    assert result["answerability_consistency"]["impossible_with_nonempty_answers"] == 1
    assert result["answerability_consistency"]["answerable_with_empty_answers"] == 1
    assert "Recursive traversal" in result["count_semantics"]


def test_cross_file_identity_overlap_is_hashed_and_reported(tmp_path):
    import hashlib
    (tmp_path / "full.json").write_text(json.dumps({"data": [
        {"title": "contract-a", "record_id": "r1"},
        {"title": "contract-b", "record_id": "r2"},
        {"title": "contract-c", "record_id": "r3"},
    ]}), encoding="utf-8")
    (tmp_path / "test.json").write_text(json.dumps({"data": [
        {"title": "contract-c", "record_id": "r3"},
    ]}), encoding="utf-8")
    profile = DatasetProbulator(tmp_path).scan()
    overlaps = profile["reconciliation"]["record_identity_overlaps"]
    title_overlap = next(item for item in overlaps if item["identity_field"].endswith(".title"))
    assert title_overlap["relationship"] in {"right_contains_left", "left_contains_right"}
    assert title_overlap["overlap_distinct"] == 1
    assert title_overlap["confidence"] == "strong_identity_overlap"
    full = next(item for item in profile["files"] if item["path"] == "full.json")
    title_sig = next(v for k, v in full["structure"]["identity_signatures"]["fields"].items() if k.endswith(".title"))
    assert "contract-a" not in json.dumps(title_sig)
    assert title_sig["distinct_values"] == 3
    assert title_sig.get("value_hashes_omitted") is True
    assert "value_hashes" not in title_sig
    verbose = DatasetProbulator(tmp_path, ProfileOptions(include_hashes=True)).scan()
    verbose_sig = next(v for k, v in next(f for f in verbose["files"] if f["path"] == "full.json")["structure"]["identity_signatures"]["fields"].items() if k.endswith(".title"))
    assert len(verbose_sig["value_hashes"][0]) == 64
    markdown = render_markdown(profile)
    assert "Cross-file reconciliation" in markdown
    assert "Record identity overlaps" in markdown
    assert "Identity-set accounting" in markdown


def test_identity_overlap_does_not_call_nonoverlapping_files_related(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps([{"id": "A"}]), encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps([{"id": "B"}]), encoding="utf-8")
    profile = DatasetProbulator(tmp_path).scan()
    assert profile["reconciliation"]["record_identity_overlaps"] == []


def test_csv_identity_overlap_is_explicitly_sample_scoped(tmp_path):
    (tmp_path / "a.csv").write_text("record_id,value\nR1,a\nR2,b\n", encoding="utf-8")
    (tmp_path / "b.csv").write_text("record_id,value\nR2,c\nR3,d\n", encoding="utf-8")
    profile = DatasetProbulator(tmp_path, ProfileOptions(sample_rows=1)).scan()
    # First sampled rows do not overlap, so the profiler must not infer a relation
    # from unseen rows or from matching schemas alone.
    assert profile["reconciliation"]["record_identity_overlaps"] == []


def test_csv_identity_overlap_is_labelled_sampled(tmp_path):
    (tmp_path / "a.csv").write_text("record_id,value\nR1,a\nR2,b\nR3,c\n", encoding="utf-8")
    (tmp_path / "b.csv").write_text("record_id,value\nR2,x\nR4,y\nR5,z\n", encoding="utf-8")
    profile = DatasetProbulator(tmp_path, ProfileOptions(sample_rows=2)).scan()
    overlaps = profile["reconciliation"]["record_identity_overlaps"]
    assert overlaps
    assert overlaps[0]["confidence"] == "sampled_identity_overlap"


def test_reconciliation_reports_complete_disjoint_sets_without_claiming_partition(tmp_path):
    (tmp_path / "part_a.json").write_text(json.dumps([{"id": "A", "value": 1}, {"id": "B", "value": 2}]))
    (tmp_path / "part_b.json").write_text(json.dumps([{"id": "C", "value": 3}, {"id": "D", "value": 4}]))
    profile = DatasetProbulator(tmp_path).scan()
    reconciliation = profile["reconciliation"]
    comparisons = reconciliation["identity_set_comparisons"]
    disjoint = next(item for item in comparisons if item["relationship"] == "disjoint_identity_sets")
    assert disjoint["comparison_complete"] is True
    assert disjoint["left_only_distinct"] == 2
    assert disjoint["right_only_distinct"] == 2
    assert reconciliation["partition_candidates"]
    assert reconciliation["partition_candidates"][0]["confidence"] == "partition_candidate_not_proven"


def test_reconciliation_detects_wrapper_path_differences(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"data": [{"record_id": "R1"}, {"record_id": "R2"}]}))
    (tmp_path / "b.json").write_text(json.dumps({"records": [{"record_id": "R2"}, {"record_id": "R3"}]}))
    profile = DatasetProbulator(tmp_path).scan()
    overlap = next(item for item in profile["reconciliation"]["record_identity_overlaps"] if item["overlap_distinct"] == 1)
    assert overlap["path_match"] == "same_terminal_key"
    assert overlap["compared_field"].endswith("record_id")


def test_reconciliation_reports_cross_format_type_coercion_as_weak_candidate(tmp_path):
    (tmp_path / "numeric.json").write_text(json.dumps([{"id": 7}, {"id": 8}]))
    (tmp_path / "text.csv").write_text("id\n7\n9\n")
    profile = DatasetProbulator(tmp_path).scan()
    candidates = [item for item in profile["reconciliation"]["identity_set_comparisons"]
                  if item["comparison_kind"] == "text_normalized_candidate"]
    assert candidates
    assert candidates[0]["overlap_distinct"] == 1
    assert candidates[0]["confidence"] == "sampled_identity_overlap"


def test_composite_identity_and_reference_candidates_are_reported(tmp_path):
    (tmp_path / "subjects.json").write_text(json.dumps([{"id": "S1"}, {"id": "S2"}]))
    (tmp_path / "events.json").write_text(json.dumps([
        {"subject_id": "S1", "event_id": "E1"},
        {"subject_id": "S2", "event_id": "E2"},
    ]))
    (tmp_path / "events_copy.json").write_text(json.dumps([
        {"subject_id": "S1", "event_id": "E1"},
        {"subject_id": "S2", "event_id": "E2"},
        {"subject_id": "S3", "event_id": "E3"},
    ]))
    profile = DatasetProbulator(tmp_path).scan()
    reconciliation = profile["reconciliation"]
    assert reconciliation["reference_candidates"]
    assert any(item["reference_field"].endswith("subject_id")
               and item["target_field"].endswith("id")
               for item in reconciliation["reference_candidates"])
    assert reconciliation["composite_identity_comparisons"]


def test_annotation_validation_reports_missing_and_malformed_flags_without_leaking_ids():
    from benchmark.probulator.validation import validate_annotations
    payload = {"qas": [
        {"id": "secret-q1", "question": "A?", "answers": []},
        {"id": "secret-q2", "question": "B?", "is_impossible": "false", "answers": []},
        {"id": "secret-q3", "question": "C?", "is_impossible": False, "answers": "bad"},
    ]}
    result = validate_annotations(payload)
    consistency = result["answerability_consistency"]
    assert consistency["missing_answerability_flag"] == 1
    assert consistency["malformed_answerability_flag"] == 1
    assert consistency["question_missing_or_malformed_answer_list"] == 1
    assert result["counts"]["questions"] == 3
    assert "secret-q" not in json.dumps(result)


def test_sqlite_profiles_declared_foreign_keys_and_composite_primary_keys(tmp_path):
    db = tmp_path / "linked.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("CREATE TABLE subjects (subject_id TEXT PRIMARY KEY)")
    conn.execute("CREATE TABLE events (subject_id TEXT, event_no INTEGER, FOREIGN KEY(subject_id) REFERENCES subjects(subject_id), PRIMARY KEY(subject_id, event_no))")
    conn.execute("INSERT INTO subjects VALUES ('S1')")
    conn.execute("INSERT INTO events VALUES ('S1', 1)")
    conn.commit()
    conn.close()
    profile = DatasetProbulator(db).scan()["files"][0]
    assert profile["structure"]["foreign_keys"]
    event_table = next(item for item in profile["structure"]["tables"] if item["name"] == "events")
    assert set(event_table["primary_key_columns"]) == {"subject_id", "event_no"}


def test_nested_archive_json_identity_is_compared_to_standalone_file(tmp_path):
    import zipfile
    archive_path = tmp_path / "bundle.zip"
    nested = {"records": [{"record_id": "R-100", "value": "inside"}]}
    standalone = {"records": [{"record_id": "R-100", "value": "outside"}]}
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("nested/source.json", json.dumps(nested))
    (tmp_path / "export.json").write_text(json.dumps(standalone), encoding="utf-8")
    profile = DatasetProbulator(tmp_path).scan()
    files = profile["reconciliation"]["record_identity_overlaps"]
    assert any("bundle.zip!/nested/source.json" in item["files"] for item in files)


def test_annotation_duplicate_id_check_preserves_scalar_type_distinctions():
    from benchmark.probulator.validation import validate_annotations
    payload = {"qas": [
        {"id": 1, "question": "Numeric", "is_impossible": True, "answers": []},
        {"id": "1", "question": "Text", "is_impossible": True, "answers": []},
    ]}
    result = validate_annotations(payload)
    assert result["counts"]["duplicate_question_ids"] == 0
    assert result["counts"]["unique_question_ids"] == 2


def test_identity_and_annotation_walkers_bound_cycles_and_depth():
    from benchmark.probulator.reconciliation import identity_signatures
    from benchmark.probulator.validation import validate_annotations
    payload = {"id": "root", "answers": []}
    payload["self"] = payload
    signatures = identity_signatures(payload)
    assert signatures["traversal_truncated"] is True
    assert signatures["signature_limits"]["cycle_references"] == 1
    validation = validate_annotations(payload)
    assert validation["traversal"]["cycle_references"] == 1
    assert any(item["kind"] == "cyclic_reference" for item in validation["findings"])
    shallow = identity_signatures({"a": {"b": {"id": "x"}}}, max_depth=1)
    assert shallow["traversal_truncated"] is True


def test_reconciliation_pair_budget_is_reported():
    from benchmark.probulator.reconciliation import reconcile_files
    files = [
        {"path": f"{name}.json", "format": "json", "fields": [{"path": "id"}],
         "structure": {"identity_signatures": {"scope": "full_file", "fields": {}}}}
        for name in ("a", "b", "c")
    ]
    result = reconcile_files(files, max_file_pairs=1)
    limits = result["comparison_limits"]
    assert limits["schema_pairs_total"] == 3
    assert limits["schema_pairs_compared"] == 1
    assert limits["schema_comparison_truncated"] is True


def test_field_profile_reports_record_missingness_roles_and_safe_numeric_ranges(tmp_path):
    path = tmp_path / "records.json"
    path.write_text(json.dumps([
        {"record_id": "R1", "subject_id": 9001, "score": 1.5, "optional": None, "body_text": "short"},
        {"record_id": "R2", "subject_id": 9002, "score": 2.5, "body_text": "a longer note"},
    ]), encoding="utf-8")
    result = DatasetProbulator(path).scan()["files"][0]
    fields = {item["path"]: item for item in result["fields"]}
    assert fields["optional"]["missing_rate"] == 0.5
    assert fields["optional"]["null_rate"] == 1.0
    assert fields["score"]["numeric_summary"] == {"count": 2, "min": 1.5, "max": 2.5, "mean": 2.0}
    assert fields["record_id"]["examples"] == ["[redacted]"]
    assert fields["subject_id"]["numeric_summary"] is None
    assert "identifier_candidate" in fields["record_id"]["role_hints"]
    assert "text_content_candidate" in fields["body_text"]["role_hints"]
    blueprint = DatasetProbulator(path).scan()["memoria_record_blueprint"]
    assert any(item["field"] == "record_id" for item in blueprint["observed_field_candidates"]["identifier_candidates"])


def test_field_profile_tracks_timezone_aware_and_naive_temporal_ranges_safely(tmp_path):
    path = tmp_path / "events.json"
    path.write_text(json.dumps([
        {"event_time": "2024-01-01T12:00:00+02:00", "birth_date": "1980-04-03"},
        {"event_time": "2024-01-02T10:00:00Z", "birth_date": "1981-05-04"},
    ]), encoding="utf-8")
    result = DatasetProbulator(path).scan()["files"][0]
    fields = {item["path"]: item for item in result["fields"]}
    temporal = fields["event_time"]["temporal_summary"]
    assert temporal["timezone_aware_count"] == 2
    assert temporal["earliest_utc"] == "2024-01-01T10:00:00+00:00"
    assert fields["birth_date"]["temporal_summary"]["timezone_naive_count"] == 2
    assert "earliest_naive" not in fields["birth_date"]["temporal_summary"]


def test_cli_exposes_pairwise_reconciliation_budget():
    from benchmark.probulator.cli import build_parser
    args = build_parser().parse_args(["/tmp/data", "--max-reconciliation-pairs", "123"])
    assert args.max_reconciliation_pairs == 123
    with pytest.raises(ValueError):
        ProfileOptions(max_reconciliation_pairs=0)


def test_include_values_never_overrides_sensitive_key_or_pii_redaction(tmp_path):
    path = tmp_path / "sensitive.json"
    path.write_text(json.dumps([{
        "record_id": "SECRET-123", "email": "person@example.com",
        "phone": "+1 (555) 123-4567", "description": "contact person@example.com",
        "nested": {"patient_id": "PATIENT-9"},
    }]), encoding="utf-8")
    result = DatasetProbulator(path, ProfileOptions(include_values=True)).scan()["files"][0]
    fields = {item["path"]: item for item in result["fields"]}
    assert fields["record_id"]["examples"] == ["[redacted]"]
    assert fields["email"]["examples"] == ["[redacted]"]
    assert fields["phone"]["examples"] == ["[redacted]"]
    assert fields["description"]["examples"] == ["[redacted]"]
    assert fields["nested"]["examples"] == ["<object; 1 items>"]
    assert "SECRET-123" not in json.dumps(result)
    assert "PATIENT-9" not in json.dumps(result)


def test_identical_standalone_payloads_are_grouped_for_logical_comparison(tmp_path):
    payload = json.dumps([{"id": "A", "text": "same"}])
    (tmp_path / "a.json").write_text(payload)
    (tmp_path / "b.json").write_text(payload)
    (tmp_path / "c.json").write_text(json.dumps([{"id": "B", "text": "other"}]))
    profile = DatasetProbulator(tmp_path).scan()
    reconciliation = profile["reconciliation"]
    assert reconciliation["physical_file_count"] == 3
    assert reconciliation["logical_file_count"] == 2
    assert reconciliation["exact_duplicate_file_copies_collapsed"] == 1
    assert len(reconciliation["logical_duplicate_paths"]) == 1
    assert all("a.json" not in pair["files"] or "b.json" not in pair["files"]
               for pair in reconciliation["identity_set_comparisons"])

def test_answerability_consistency_emits_explicit_zero_counts():
    from benchmark.probulator.validation import validate_annotations
    result = validate_annotations({"qas": [
        {"id": "q1", "question": "A?", "is_impossible": True, "answers": []},
        {"id": "q2", "question": "B?", "is_impossible": False, "answers": [{"text": "x", "answer_start": 0}]},
    ]})
    consistency = result["answerability_consistency"]
    assert consistency["status"] == "consistent"
    assert consistency["impossible_with_nonempty_answers"] == 0
    assert consistency["answerable_with_empty_answers"] == 0
    assert consistency["missing_answerability_flag"] == 0
    assert consistency["malformed_answerability_flag"] == 0
    assert consistency["question_missing_or_malformed_answer_list"] == 0
    assert consistency["questions_evaluated"] == 2
    report = render_markdown({
        "summary": {"files_discovered": 0, "files_ok": 0, "files_partial": 0,
                    "files_skipped": 0, "files_error": 0, "total_bytes_scanned": 0,
                    "elapsed_seconds": 0},
        "dataset_assessment": {"likely_ingestion_style": "unknown", "format_mix": {}},
        "ingestion_recommendations": [], "memoria_record_blueprint": {
            "text": "", "metadata": {}, "adapter_decisions_to_make": []},
        "files": [{"path": "annotations.json", "format": "json", "status": "ok",
                   "bytes": 0, "records_sampled": 0, "truncated": False, "fields": [],
                   "structure": {"annotation_validation": result}}],
        "limitations": [], "source": {"path": "."}, "generated_at": "now",
        "probulator_version": "1.6.0", "reconciliation": {},
    })
    assert "Answerability consistency" in report
