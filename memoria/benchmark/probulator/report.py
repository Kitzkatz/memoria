"""Human-readable report rendering for dataset profiles."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def render_markdown(profile: dict[str, Any]) -> str:
    summary = profile["summary"]
    assessment = profile["dataset_assessment"]
    lines = [
        "# Memoria Dataset Probulator Report", "",
        f"- **Source:** `{profile['source']['path']}`",
        f"- **Generated:** {profile['generated_at']}",
        f"- **Probulator:** {profile['probulator_version']}",
        "", "## Executive summary", "",
        f"- Files discovered: **{summary['files_discovered']}**",
        f"- Parsed successfully: **{summary['files_ok']}**",
        f"- Partial: **{summary['files_partial']}** · skipped: **{summary['files_skipped']}** · errors: **{summary['files_error']}**",
        f"- Bytes scanned: **{summary['total_bytes_scanned']:,}**",
        f"- Dataset shape: **{assessment['likely_ingestion_style']}**",
        f"- Format mix: `{json.dumps(assessment['format_mix'], sort_keys=True)}`",
        f"- Scan time: **{summary['elapsed_seconds']}s**", "",
        "## Recommended ingestion approach", "",
    ]
    for item in profile["ingestion_recommendations"]:
        lines += [f"### {item['priority'].title()}: {item['recommendation']}", "", item["reason"], "",
                  "Preserve: " + ", ".join(f"`{x}`" for x in item["preserve"]), ""]
    if profile.get("domain_hints"):
        lines += ["## Domain-specific signals (heuristic)", ""]
        for hint in profile["domain_hints"]:
            lines += [f"### {hint['domain']} · {hint['confidence']} confidence", ""]
            lines.extend(f"- {x}" for x in hint["adapter_guidance"])
            lines.append("")
    lines += ["## Memoria record blueprint", "",
              "**Text projection:** " + profile["memoria_record_blueprint"]["text"], "",
              "**Suggested metadata:**", ""]
    for key, value in profile["memoria_record_blueprint"]["metadata"].items():
        lines.append(f"- `{key}`: {value}")
    candidates = profile["memoria_record_blueprint"].get("observed_field_candidates", {})
    if candidates:
        lines += ["", "**Observed field-role candidates (heuristic):**", ""]
        for role, entries in candidates.items():
            lines.append(f"- **{role.replace('_', ' ').title()} ({len(entries)}):** " +
                         ("; ".join(f"`{entry['file']}:{entry['field']}`" for entry in entries[:30]) or "none observed"))
    lines += ["", "**Adapter decisions:**", ""]
    lines.extend(f"{i}. {x}" for i, x in enumerate(profile["memoria_record_blueprint"]["adapter_decisions_to_make"], 1))
    lines += ["", "## File inventory and schemas", ""]
    for f in profile["files"]:
        lines += [f"### `{f['path']}`", "",
                  f"- Format/status: **{f['format']} / {f['status']}** · size: {f['bytes']:,} bytes · sampled records: {f['records_sampled']}" + (f" / {f['records_total']}" if f.get("records_total") is not None else ""),
                  f"- Truncated: **{'yes' if f['truncated'] else 'no'}**"]
        if f.get("error"): lines.append(f"- Error: `{f['error']}`")
        if f.get("warnings"):
            lines.append("- Warnings: " + "; ".join(f["warnings"]))
        if f.get("structure", {}).get("annotation_validation"):
            av = f["structure"]["annotation_validation"]
            lines += ["", "**Annotation and offset validation:**", "",
                      f"- Counts: `{json.dumps(av.get('counts', {}), sort_keys=True)}`",
                      f"- Answerability consistency: `{json.dumps(av.get('answerability_consistency', {}), sort_keys=True)}`",
                      f"- Offset validation: `{json.dumps(av.get('offset_validation', {}), sort_keys=True)}`",
                      f"- Length distributions: `{json.dumps(av.get('distributions', {}), sort_keys=True)}`",
                      f"- Answerability consistency: `{json.dumps(av.get('answerability_consistency', {}), sort_keys=True)}`",
                      f"- Count semantics: `{av.get('count_semantics', 'not specified')}`"]
            for finding in av.get("findings", [])[:30]:
                lines.append(f"- Finding `{finding['kind']}` at `{finding['path']}`: {finding['detail']}")
        if f.get("structure", {}).get("nested_structured_profiles"):
            lines += ["", "**Structured files inspected inside archive:**", ""]
            for nested in f["structure"]["nested_structured_profiles"]:
                lines.append(f"- `{nested['name']}` ({nested.get('format', nested.get('status', 'unknown'))})")
                nav = nested.get("annotation_validation")
                if nav:
                    lines.append(f"  - Annotation counts: `{json.dumps(nav.get('counts', {}), sort_keys=True)}`")
                    lines.append(f"  - Answerability consistency: `{json.dumps(nav.get('answerability_consistency', {}), sort_keys=True)}`")
                    lines.append(f"  - Offset checks: `{json.dumps(nav.get('offset_validation', {}), sort_keys=True)}`")
        if f.get("structure"):
            lines += ["", "**Structure:**", "", "```json", json.dumps(f["structure"], ensure_ascii=False, indent=2, default=str)[:12000], "```"]
        if f.get("fields"):
            lines += ["", "| Field path | Types observed | Null rate | Missing-record rate | Role hints | Numeric range | String lengths | Temporal summary | Examples |", "|---|---|---:|---:|---|---|---|---|---|"]
            for field in f["fields"][:250]:
                types = ", ".join(f"{k} ({v})" for k, v in field["types"].items())
                examples = json.dumps(field["examples"], ensure_ascii=False, default=str).replace("|", "\\|")
                numeric = json.dumps(field.get("numeric_summary"), ensure_ascii=False, default=str)
                lengths = json.dumps(field.get("string_length_summary"), ensure_ascii=False, default=str)
                temporal = json.dumps(field.get("temporal_summary"), ensure_ascii=False, default=str)
                lines.append(f"| `{field['path']}` | {types} | {field.get('null_rate', 0):.1%} | {field.get('missing_rate', 0):.1%} | {', '.join(field.get('role_hints', []))} | `{numeric}` | `{lengths}` | `{temporal}` | `{examples}` |")
        lines.append("")
    reconciliation = profile.get("reconciliation") or {}
    if reconciliation:
        exact = reconciliation.get("exact_duplicate_groups", [])
        archive_exact = reconciliation.get("archive_extracted_duplicate_groups", [])
        overlaps = reconciliation.get("record_identity_overlaps", [])
        candidates = reconciliation.get("related_file_candidates", [])
        lines += ["## Cross-file reconciliation", "",
                  f"- Exact byte-identical groups: **{len(exact)}**",
                  f"- Archive-member ↔ standalone-file matches: **{len(archive_exact)}**",
                  f"- Record-identity overlap candidates: **{reconciliation.get('record_identity_overlap_count', len(overlaps))}**",
                  f"- Schema-only relationship candidates: **{reconciliation.get('related_file_candidate_count', len(candidates))}**",
                  f"- Physical inventory entries → logical inventory groups: **{reconciliation.get('physical_file_count', 'unknown')} → {reconciliation.get('logical_file_count', 'unknown')}**",
                  f"- Unique payload subjects used for schema/identity comparison: **{reconciliation.get('logical_payload_subject_count', 'unknown')}**",
                  f"- Exact duplicate payload representations collapsed: **{reconciliation.get('exact_duplicate_file_copies_collapsed', 0)}**",
                  f"- Hash detail: **{reconciliation.get('hash_detail', 'summary')}**", "",
                  "Exact duplicate groups use SHA-256 over full raw file bytes or uncompressed archive-member bytes. Ordinary reports show short fingerprints and counts; full digest lists require `--hash-list`. Identity overlap uses hashed scalar values under identity-like fields; it is evidence of shared records, not proof that either file is disposable.", ""]
        for index, group in enumerate(exact[:100], 1):
            lines += [f"### Exact duplicate group {index}", "",
                      f"- SHA-256 fingerprint: `{group.get('sha256', group.get('sha256_prefix', 'omitted'))}` · bytes: **{group.get('bytes')}**",
                      f"- Archive/extracted pair: **{'yes' if group.get('contains_archive_and_extracted_copy') else 'no'}**"]
            lines.extend(f"- `{source['path']}` ({source['kind']})" for source in group.get("sources", []))
            lines.append("")
        collapsed = reconciliation.get("logical_duplicate_paths", [])
        if collapsed:
            lines += ["### Logical payload grouping", "",
                      "Byte-identical archive-member and standalone payloads with the same normalized parser format are compared once; every source path and source kind remains attached as provenance.", ""]
            for item in collapsed[:50]:
                lines.append(f"- `{item['logical_source']}` also appears as `{item['duplicate_source']}`")
            if reconciliation.get("logical_duplicate_paths_truncated"):
                lines.append("- Additional duplicate paths omitted from this section; see the JSON report.")
            lines.append("")
        if overlaps:
            lines += ["### Record identity overlaps", "",
                      "| Files | Identity field | Compared field | Shared | Left only | Right only | Left overlap | Right overlap | Relationship | Confidence |",
                      "|---|---|---|---:|---:|---:|---:|---:|---|---|"]
            for item in overlaps[:250]:
                files_label = " ↔ ".join(f"`{name}`" for name in item["files"])
                compared_field = item.get("compared_field", item["identity_field"])
                lines.append(f"| {files_label} | `{item['identity_field']}` | `{compared_field}` | {item['overlap_distinct']} | {item.get('left_only_distinct', 0)} | {item.get('right_only_distinct', 0)} | {item['left_overlap_rate']:.1%} | {item['right_overlap_rate']:.1%} | {item['relationship']} | {item['confidence']} |")
            lines.append("")
        if candidates:
            lines += ["### Schema-only relationship candidates", "",
                      "These files share sampled field paths but have no identity overlap evidence in the fields compared. Treat this as a weak lead, not a partition or duplicate claim.", ""]
            for item in candidates[:100]:
                lines.append(f"- `{item['files'][0]}` ↔ `{item['files'][1]}` ({item['relationship']}; {item['confidence']})")
            lines.append("")
        comparisons = reconciliation.get("identity_set_comparisons", [])
        disjoint = [item for item in comparisons if item.get("relationship") == "disjoint_identity_sets"]
        incomplete = [item for item in comparisons if item.get("relationship") == "no_overlap_in_compared_scope"]
        composite = reconciliation.get("composite_identity_comparisons", [])
        references = reconciliation.get("reference_candidates", [])
        partitions = reconciliation.get("partition_candidates", [])
        lines += ["### Identity-set accounting", "",
                  f"- Complete disjoint identity comparisons: **{reconciliation.get('disjoint_identity_comparison_count', len(disjoint))}**",
                  f"- Sampled/truncated comparisons with no observed overlap: **{reconciliation.get('incomplete_no_overlap_comparison_count', len(incomplete))}**",
                  f"- Composite identity comparisons: **{reconciliation.get('composite_identity_comparison_count', len(composite))}**",
                  f"- Foreign-key-like reference candidates: **{reconciliation.get('reference_candidate_count', len(references))}**",
                  f"- Possible partition candidates (not proven): **{reconciliation.get('partition_candidate_count', len(partitions))}**", ""]
        normalized_candidates = [item for item in comparisons if item.get("comparison_kind") == "text_normalized_candidate"]
        if normalized_candidates:
            lines += ["#### Cross-format type-normalization candidates", "",
                      "These values match after Unicode NFC and surrounding-whitespace normalization, but not as type-preserving values. They are weak candidates, not safe coercions.", "",
                      "| Files | Left field | Right field | Shared normalized values |",
                      "|---|---|---|---:|"]
            for item in normalized_candidates[:100]:
                files_label = " ↔ ".join(f"`{name}`" for name in item["files"])
                lines.append(f"| {files_label} | `{item['identity_field']}` | `{item['compared_field']}` | {item['overlap_distinct']} |")
            lines.append("")
        if incomplete:
            lines += ["#### No overlap observed in incomplete comparisons", "",
                      "These comparisons cover only a sample or a truncated signature. No observed overlap cannot establish that the complete datasets are disjoint.", ""]
            for item in incomplete[:100]:
                files_label = " ↔ ".join(f"`{name}`" for name in item["files"])
                lines.append(f"- {files_label} · `{item['identity_field']}` ({item['left_distinct']} / {item['right_distinct']} sampled distinct values)")
            lines.append("")
        if disjoint:
            lines += ["#### Disjoint identity sets", "",
                      "These are complete-set comparisons only. Disjointness is not proof of a train/test split, partition, or common dataset.", "",
                      "| Files | Field | Left distinct | Right distinct | Schema/identity interpretation |",
                      "|---|---|---:|---:|---|"]
            for item in disjoint[:100]:
                files_label = " ↔ ".join(f"`{name}`" for name in item["files"])
                lines.append(f"| {files_label} | `{item['identity_field']}` | {item['left_distinct']} | {item['right_distinct']} | {item['relationship']} |")
            lines.append("")
        if composite:
            lines += ["#### Composite identity candidates", "",
                      "| Files | Candidate fields | Shared composites | Left only | Right only |",
                      "|---|---|---:|---:|---:|"]
            for item in composite[:100]:
                files_label = " ↔ ".join(f"`{name}`" for name in item["files"])
                lines.append(f"| {files_label} | `{', '.join(item['identity_fields'])}` | {item['overlap_distinct']} | {item['left_only_distinct']} | {item['right_only_distinct']} |")
            lines.append("")
        if references:
            lines += ["#### Foreign-key-like reference candidates", "",
                      "These are inferred from field names and observed value overlap, not declared constraints. Unmatched values are not asserted to be orphans unless the source schema and complete coverage confirm the relationship.", "",
                      "| Files | Reference field | Target field | Matched | Reference values | Coverage |",
                      "|---|---|---|---:|---:|---:|"]
            for item in references[:100]:
                files_label = " ↔ ".join(f"`{name}`" for name in item["files"])
                lines.append(f"| {files_label} | `{item['reference_field']}` | `{item['target_field']}` | {item['matched_distinct']} | {item['reference_distinct']} | {item['reference_coverage']:.1%} |")
            lines.append("")
        if partitions:
            lines += ["#### Possible dataset partitions", "",
                      "These candidates combine highly similar schemas with complete, disjoint identity sets. They still require source documentation or expected-total reconciliation.", ""]
            for item in partitions[:100]:
                lines.append(f"- `{item['files'][0]}` ↔ `{item['files'][1]}` on `{item['identity_field']}` (schema Jaccard {item['schema_jaccard']:.3f}; **not proven**) ")
            lines.append("")
        if reconciliation.get("comparison_limits"):
            lines += ["### Comparison limits", "", "```json",
                      json.dumps(reconciliation["comparison_limits"], sort_keys=True, indent=2), "```", ""]
        lines += ["### Reconciliation notes", ""]
        lines.extend(f"- {note}" for note in reconciliation.get("notes", []))
        lines.append("")
    lines += ["## Methodology and limitations", ""]
    lines.extend(f"- {x}" for x in profile["limitations"])
    lines += ["", "> Privacy: examples are redacted/shortened by default. Use `--include-values` only when the output location is appropriate for the source data.", ""]
    return "\n".join(lines)


def write_reports(profile: dict[str, Any], output_dir: str | Path, stem: str = "dataset_profile") -> tuple[Path, Path]:
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"{stem}.json"
    md_path = out / f"{stem}.md"
    json_path.write_text(json.dumps(profile, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(profile), encoding="utf-8")
    return json_path, md_path
