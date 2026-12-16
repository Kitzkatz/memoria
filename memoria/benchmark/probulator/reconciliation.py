"""Evidence-driven, read-only reconciliation for arbitrary dataset layouts.

The module deliberately separates byte identity, schema similarity, record
identity overlap, composite identity, and possible foreign-key relationships.
None of these signals authorizes deletion, merging, or a definitive dataset
partition claim. Raw identity values are never emitted in reports.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable
import hashlib
import json
import math
import unicodedata


_ID_KEYS = {"id", "uuid", "guid", "title"}
_REFERENCE_SUFFIXES = ("_id", "_uuid", "_guid", "_key", "_ref")
_PRIMARY_LEAVES = {"id", "uuid", "guid"}


def _is_identity_key(key: Any) -> bool:
    name = str(key).casefold()
    return name in _ID_KEYS or name.endswith(_REFERENCE_SUFFIXES)


def _leaf(path: str) -> str:
    return path.rsplit(".", 1)[-1].replace("[]", "").casefold()


def _typed_token(value: Any) -> str:
    return f"{type(value).__name__}:{value}"


def _identity_scalar(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return False
    return not isinstance(value, float) or math.isfinite(value)


def _hash_token(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()


def sha256_file(path: str | Path, *, max_bytes: int) -> str | None:
    """Return a full-file SHA-256, or None when the file exceeds the byte budget."""
    p = Path(path)
    try:
        if p.stat().st_size > max_bytes:
            return None
        digest = hashlib.sha256()
        with p.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def identity_signatures(
    data: Any, *, max_values: int = 100000, max_fields: int = 10000,
    max_composite_keys: int = 1000, max_depth: int = 64,
    max_nodes: int = 1000000, scope: str = "full_file"
) -> dict[str, Any]:
    """Create bounded identity signatures without retaining source values.

    Typed hashes are the conservative comparison. Text-normalized hashes are a
    weaker cross-format lead (for example JSON integer 7 vs CSV string "7").
    Composite signatures preserve combinations such as subject_id + hadm_id.
    """
    if min(max_values, max_fields, max_composite_keys, max_depth, max_nodes) < 1:
        raise ValueError("identity signature limits must be >= 1")

    fields: dict[str, dict[str, Any]] = {}
    composites: dict[str, dict[str, Any]] = {}
    omitted_field_paths = 0
    omitted_composite_patterns = 0
    visited_nodes = 0
    cycle_references = 0
    depth_limit_hits = 0
    traversal_budget_exhausted = False
    active_containers: set[int] = set()

    def add_field(path: str, value: Any) -> None:
        nonlocal omitted_field_paths
        if not _identity_scalar(value):
            return
        raw = str(value).strip()
        if not raw:
            return
        if path not in fields and len(fields) >= max_fields:
            omitted_field_paths += 1
            return
        stat = fields.setdefault(path, {
            "occurrences": 0, "value_hashes": set(),
            "normalized_value_hashes": set(), "truncated": False,
        })
        stat["occurrences"] += 1
        if len(stat["value_hashes"]) < max_values:
            stat["value_hashes"].add(_hash_token(_typed_token(value)))
            normalized = unicodedata.normalize("NFC", raw)
            stat["normalized_value_hashes"].add(_hash_token(normalized))
        else:
            stat["truncated"] = True

    def walk(node: Any, path: str = "$", depth: int = 0) -> None:
        nonlocal omitted_composite_patterns, visited_nodes, cycle_references
        nonlocal depth_limit_hits, traversal_budget_exhausted
        if depth > max_depth:
            depth_limit_hits += 1
            return
        if visited_nodes >= max_nodes:
            traversal_budget_exhausted = True
            return
        visited_nodes += 1
        if isinstance(node, (dict, list)):
            node_id = id(node)
            if node_id in active_containers:
                cycle_references += 1
                return
            active_containers.add(node_id)
        else:
            node_id = None
        if isinstance(node, dict):
            identity_values = []
            for key, value in node.items():
                child_path = f"{path}.{key}"
                if _is_identity_key(key) and _identity_scalar(value):
                    add_field(child_path, value)
                    raw = str(value).strip()
                    if raw:
                        identity_values.append((str(key).casefold(), _typed_token(value)))
                walk(value, child_path, depth + 1)
            # A composite signature is generated only when one object actually
            # contains multiple identity-like scalar fields.
            if len(identity_values) >= 2:
                names = sorted({name for name, _ in identity_values})
                if len(names) == len(identity_values):
                    key = "+".join(names)
                    if key not in composites and len(composites) >= max_composite_keys:
                        omitted_composite_patterns += 1
                    else:
                        stat = composites.setdefault(key, {"fields": names, "hashes": set(), "records": 0, "truncated": False})
                        stat["records"] += 1
                        if len(stat["hashes"]) < max_values:
                            payload = json.dumps(sorted(identity_values), ensure_ascii=False, separators=(",", ":"))
                            stat["hashes"].add(_hash_token(payload))
                        else:
                            stat["truncated"] = True
        elif isinstance(node, list):
            for value in node:
                walk(value, path + "[]", depth + 1)
        if node_id is not None:
            active_containers.discard(node_id)

    walk(data)
    return {
        "algorithm": "SHA-256 of typed scalar values; raw identifiers are not stored",
        "scope": scope,
        "fields": {
            path: {
                "occurrences": stat["occurrences"],
                "distinct_values": len(stat["value_hashes"]),
                "value_hashes": sorted(stat["value_hashes"]),
                "normalized_value_hashes": sorted(stat["normalized_value_hashes"]),
                "truncated": stat["truncated"],
            }
            for path, stat in sorted(fields.items())
        },
        "signature_limits": {
            "max_values_per_field": max_values, "max_identity_fields": max_fields,
            "max_composite_key_patterns": max_composite_keys,
            "max_depth": max_depth, "max_nodes": max_nodes,
            "visited_nodes": visited_nodes, "cycle_references": cycle_references,
            "depth_limit_hits": depth_limit_hits,
            "omitted_field_path_occurrences": omitted_field_paths,
            "omitted_composite_pattern_occurrences": omitted_composite_patterns,
            "traversal_budget_exhausted": traversal_budget_exhausted,
        },
        "traversal_truncated": bool(cycle_references or depth_limit_hits or traversal_budget_exhausted),
        "composite_signatures": {
            key: {
                "fields": stat["fields"], "records": stat["records"],
                "distinct_values": len(stat["hashes"]),
                "value_hashes": sorted(stat["hashes"]), "truncated": stat["truncated"],
            }
            for key, stat in sorted(composites.items())
        },
    }


def compact_hash_output(value: Any) -> None:
    """Replace verbose digest lists with counts and short fingerprints in-place.

    Reconciliation runs first with full digests. This presentation pass keeps
    exact-match conclusions and distinct-value counts while removing thousands
    of 64-character values from ordinary JSON/Markdown reports.
    """
    if isinstance(value, dict):
        if "reconciliation" in value and isinstance(value["reconciliation"], dict):
            value["reconciliation"]["hash_detail"] = "summary"
            value["reconciliation"]["hash_display"] = "12-character SHA-256 fingerprints; full digest lists omitted"
        for key in list(value):
            item = value[key]
            if key in {"value_hashes", "normalized_value_hashes", "hashes"} and isinstance(item, list):
                value[key + "_omitted"] = True
                value.pop(key, None)
                continue
            if key in {"sha256", "content_sha256"} and isinstance(item, str) and len(item) == 64:
                value[key + "_prefix"] = item[:12]
                value.pop(key, None)
                continue
            compact_hash_output(item)
    elif isinstance(value, list):
        for item in value:
            compact_hash_output(item)


def _schema_profiles(files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    structured = []
    accepted = {"json", "jsonl", "ndjson", "csv", "tsv", "parquet", "sqlite", "xlsx", "xlsm"}
    for item in files:
        if item.get("format") not in accepted:
            continue
        structure = item.get("structure") or {}
        path_set = {f.get("path", "") for f in (item.get("fields") or []) if f.get("path")}
        for table in structure.get("tables", []) or []:
            table_name = table.get("name", "table")
            path_set.update(f"{table_name}.{column.get('name')}" for column in table.get("columns", []) if column.get("name"))
        for sheet in structure.get("sheets", []) or []:
            sheet_name = sheet.get("name", "sheet")
            path_set.update(f"{sheet_name}.{header}" for header in sheet.get("headers", []) if header)
        path_set.update(structure.get("columns", []) or [])
        paths = sorted(path_set)
        if paths:
            structured.append({
                "path": item.get("path", "[unknown]"), "format": item.get("format"),
                "records_total": item.get("records_total"), "schema_paths": paths,
                "schema_set": set(paths),
                "record_collection_key": (item.get("structure") or {}).get("record_collection_key"),
                "provenance": _source_provenance(item),
            })
    return structured


def _compare_sets(left: dict[str, Any], right: dict[str, Any], *, left_path: str,
                  right_path: str, identity_field: str, compared_field: str,
                  path_match: str, left_scope: str, right_scope: str,
                  left_truncated: bool, right_truncated: bool,
                  left_hashes: set[str], right_hashes: set[str],
                  comparison_kind: str = "typed") -> dict[str, Any]:
    common = left_hashes & right_hashes
    left_only = left_hashes - right_hashes
    right_only = right_hashes - left_hashes
    union = left_hashes | right_hashes
    complete = left_scope == right_scope == "full_file" and not left_truncated and not right_truncated
    if common:
        relationship = ("same_identity_set" if not left_only and not right_only else
                        "left_contains_right" if not right_only else
                        "right_contains_left" if not left_only else "partial_identity_overlap")
    else:
        relationship = "disjoint_identity_sets" if complete else "no_overlap_in_compared_scope"
    return {
        "files": [left_path, right_path], "identity_field": identity_field,
        "compared_field": compared_field, "path_match": path_match,
        "comparison_kind": comparison_kind,
        "left_distinct": len(left_hashes), "right_distinct": len(right_hashes),
        "overlap_distinct": len(common), "left_only_distinct": len(left_only),
        "right_only_distinct": len(right_only),
        "left_overlap_rate": round(len(common) / len(left_hashes), 6) if left_hashes else 0.0,
        "right_overlap_rate": round(len(common) / len(right_hashes), 6) if right_hashes else 0.0,
        "jaccard_similarity": round(len(common) / len(union), 6) if union else 0.0,
        "left_scope": left_scope, "right_scope": right_scope,
        "left_values_truncated": left_truncated, "right_values_truncated": right_truncated,
        "comparison_complete": complete,
        "relationship": relationship,
        "confidence": ("strong_identity_overlap" if complete and common else
                      "sampled_identity_overlap" if common else
                      "complete_disjoint_set_comparison" if complete else "sampled_or_truncated_comparison"),
        "interpretation": (
            "Identity overlap is evidence of shared entities, not proof that records are interchangeable."
            if common else
            "No matching values were observed. Disjoint sets can indicate partitions, unrelated entities, different namespaces, or incomplete sampling; this alone does not establish a partition."
        ),
    }


def _bounded_pairs(items: list[dict[str, Any]], limit: int):
    """Yield deterministic item pairs up to a hard comparison budget."""
    count = 0
    for index, left in enumerate(items):
        for right_index in range(index + 1, len(items)):
            if count >= limit:
                return
            count += 1
            yield left, items[right_index]


def _canonical_format(value: Any) -> str:
    """Normalize detected formats and archive filename extensions for grouping."""
    name = str(value or "unknown").casefold().lstrip(".")
    return {"ndjson": "jsonl", "jsonl.gz": "jsonl", "json.gz": "json",
            "csv.gz": "csv", "tsv.gz": "tsv"}.get(name, name)


def _source_provenance(item: dict[str, Any]) -> list[dict[str, Any]]:
    return list(item.get("provenance") or [{
        "path": item.get("path", "[unknown]"),
        "kind": item.get("source_kind", "file"),
        "sha256": item.get("content_sha256"),
        "bytes": item.get("bytes"),
        "format": item.get("format"),
    }])


def _attach_relationship_provenance(item: dict[str, Any], left: dict[str, Any],
                                    right: dict[str, Any]) -> None:
    item["left_provenance"] = _source_provenance(left)
    item["right_provenance"] = _source_provenance(right)


def reconcile_files(files: Iterable[dict[str, Any]], *, max_file_pairs: int = 50000) -> dict[str, Any]:
    """Reconcile bytes, schemas, identities, composite keys, and reference leads."""
    if max_file_pairs < 1:
        raise ValueError("max_file_pairs must be >= 1")
    files = list(files)
    payload_candidates: list[dict[str, Any]] = []

    # Standalone files remain physical inventory entries. Archive containers
    # are not themselves data payloads; their inspectable members are added
    # below as payload candidates with archive-member provenance.
    for item in files:
        path = item.get("path", "[unknown]")
        digest = item.get("content_sha256")
        fmt = _canonical_format(item.get("format"))
        if item.get("format") != "archive":
            payload_candidates.append({
                **item, "path": path, "format": fmt,
                "provenance": [{"path": path, "kind": "file", "sha256": digest,
                                "bytes": item.get("bytes"), "format": item.get("format")}],
            })
        structure = item.get("structure") or {}
        members_by_name = {member.get("name"): member for member in structure.get("members", [])}
        for nested in structure.get("nested_structured_profiles") or []:
            member = members_by_name.get(nested.get("name"), {})
            member_digest = member.get("content_sha256")
            member_path = f"{path}!/{nested.get('name', '[member]')}"
            if not nested.get("identity_signatures"):
                continue
            payload_candidates.append({
                "path": member_path,
                "format": _canonical_format(nested.get("format", member.get("supported_format"))),
                "bytes": member.get("bytes"), "content_sha256": member_digest,
                "records_total": nested.get("records_total"),
                "records_sampled": nested.get("records_sampled"),
                "fields": nested.get("fields") or [],
                "structure": {"identity_signatures": nested["identity_signatures"]},
                "provenance": [{"path": member_path, "kind": "archive_member",
                                "sha256": member_digest, "bytes": member.get("bytes"),
                                "format": nested.get("format", member.get("supported_format"))}],
            })

    # One comparison subject per exact payload + parser interpretation. The
    # archive member and extracted file share a logical subject, while both
    # source paths remain attached as provenance. Distinct formats are not
    # collapsed because the same bytes can have different parser semantics.
    logical_files: list[dict[str, Any]] = []
    seen_payloads: dict[tuple[str, str], dict[str, Any]] = {}
    logical_duplicate_paths: list[dict[str, Any]] = []
    for item in payload_candidates:
        digest = item.get("content_sha256")
        fmt = _canonical_format(item.get("format"))
        key = (digest, fmt) if digest else None
        if key is not None and key in seen_payloads:
            canonical = seen_payloads[key]
            canonical["provenance"].extend(item.get("provenance", []))
            # Prefer the standalone file as the display path, independent of
            # discovery ordering, while preserving the archive member source.
            if "!/" in canonical.get("path", "") and "!/" not in item.get("path", ""):
                canonical["path"] = item["path"]
                canonical["fields"] = item.get("fields") or canonical.get("fields", [])
                canonical["structure"] = item.get("structure") or canonical.get("structure", {})
            logical_duplicate_paths.append({
                "logical_source": canonical.get("path", "[unknown]"),
                "duplicate_source": item.get("path", "[unknown]"),
                "format": fmt, "sha256_prefix": (digest or "")[:12],
                "provenance": list(canonical["provenance"]),
            })
            continue
        logical_files.append(item)
        if key is not None:
            seen_payloads[key] = item

    # For the legacy file-inventory accounting, each archive/extracted pair
    # removes one duplicate representation from the discovered-file count.
    # The separate payload_subject_count reports the actual unique subjects
    # participating in schema/identity comparison (including unpaired members).
    comparison_files = logical_files
    sources: list[dict[str, Any]] = []
    for item in files:
        path = item.get("path", "[unknown]")
        digest = item.get("content_sha256")
        if digest:
            sources.append({"path": path, "kind": "file", "sha256": digest,
                            "bytes": item.get("bytes"), "format": item.get("format")})
        for member in ((item.get("structure") or {}).get("members") or []):
            member_digest = member.get("content_sha256")
            if member_digest:
                sources.append({"path": f"{path}!/{member.get('name', '[member]')}",
                                "kind": "archive_member", "sha256": member_digest,
                                "bytes": member.get("bytes"), "format": member.get("supported_format")})

    by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for source in sources:
        by_hash[source["sha256"]].append(source)
    duplicate_groups = []
    for digest, group in sorted(by_hash.items()):
        if len(group) < 2:
            continue
        kinds = {source["kind"] for source in group}
        duplicate_groups.append({
            "sha256": digest, "bytes": group[0].get("bytes"), "sources": group,
            "contains_archive_and_extracted_copy": "archive_member" in kinds and "file" in kinds,
            "interpretation": "Exact byte-identical payloads. This proves byte equality only; review provenance and intended role before excluding any copy.",
        })

    structured = _schema_profiles(logical_files)
    schema_relationships = []
    for left, right in _bounded_pairs(structured, max_file_pairs):
        a, b = left["schema_set"], right["schema_set"]
        union = a | b
        if not union:
            continue
        shared = a & b
        similarity = len(shared) / len(union)
        if similarity < 0.35:
            continue
        relationship = {
            "files": [left["path"], right["path"]],
            "relationship": "matching_schema" if a == b else "similar_schema",
            "shared_fields": len(shared), "left_fields": len(a), "right_fields": len(b),
            "left_only_fields": sorted(a - b)[:100], "right_only_fields": sorted(b - a)[:100],
            "schema_jaccard": round(similarity, 6),
            "records_total": [left["records_total"], right["records_total"]],
            "confidence": "schema_evidence_only",
            "interpretation": "Schema similarity is a discovery lead, not evidence of shared records, common provenance, or a train/test split.",
        }
        _attach_relationship_provenance(relationship, left, right)
        schema_relationships.append(relationship)
    schema_relationships.sort(key=lambda x: (-x["schema_jaccard"], x["files"]))

    identity_comparisons = []
    composite_comparisons = []
    reference_candidates = []
    for left, right in _bounded_pairs(comparison_files, max_file_pairs):
        left_sig = (left.get("structure") or {}).get("identity_signatures") or {}
        left_fields = left_sig.get("fields") or {}
        left_composites = left_sig.get("composite_signatures") or {}
        right_sig = (right.get("structure") or {}).get("identity_signatures") or {}
        right_fields = right_sig.get("fields") or {}
        right_composites = right_sig.get("composite_signatures") or {}
        if not left_fields or not right_fields:
            continue
        # Exact paths are paired first; terminal-key matching handles
        # wrapper differences without guessing that different key names alias.
        pairs: dict[tuple[str, str], str] = {}
        right_by_leaf: dict[str, list[str]] = defaultdict(list)
        for rp in right_fields:
            right_by_leaf[_leaf(rp)].append(rp)
        for lp in sorted(left_fields):
            exact = [lp] if lp in right_fields else []
            candidates = exact or right_by_leaf.get(_leaf(lp), [])
            for rp in candidates:
                pairs[(lp, rp)] = "exact_path" if lp == rp else "same_terminal_key"
        # Foreign-key candidates intentionally compare unlike leaves:
        # e.g. events.subject_id against subjects.id.
        left_references = [lp for lp in left_fields if _leaf(lp).endswith(_REFERENCE_SUFFIXES)]
        right_references = [rp for rp in right_fields if _leaf(rp).endswith(_REFERENCE_SUFFIXES)]
        right_primary = [rp for rp in right_fields if _leaf(rp) in _PRIMARY_LEAVES]
        left_primary = [lp for lp in left_fields if _leaf(lp) in _PRIMARY_LEAVES]
        for lp in left_references:
            for rp in right_primary:
                pairs.setdefault((lp, rp), "reference_to_primary_candidate")
        for lp in left_primary:
            for rp in right_references:
                pairs.setdefault((lp, rp), "reference_to_primary_candidate")
        for (lp, rp), path_match in sorted(pairs.items()):
            a, b = left_fields[lp], right_fields[rp]
            comparison = _compare_sets(
                a, b, left_path=left.get("path", "[unknown]"), right_path=right.get("path", "[unknown]"),
                identity_field=lp, compared_field=rp, path_match=path_match,
                left_scope=left_sig.get("scope", "unknown"), right_scope=right_sig.get("scope", "unknown"),
                left_truncated=bool(a.get("truncated") or left_sig.get("traversal_truncated")),
                right_truncated=bool(b.get("truncated") or right_sig.get("traversal_truncated")),
                left_hashes=set(a.get("value_hashes", [])), right_hashes=set(b.get("value_hashes", [])),
            )
            if comparison["left_distinct"] and comparison["right_distinct"]:
                _attach_relationship_provenance(comparison, left, right)
                identity_comparisons.append(comparison)

            # Weak cross-format equivalence: text-normalized values match,
            # but the type-preserving signatures do not.
            typed_common = set(a.get("value_hashes", [])) & set(b.get("value_hashes", []))
            if not typed_common:
                na = set(a.get("normalized_value_hashes", []))
                nb = set(b.get("normalized_value_hashes", []))
                normalized_common = na & nb
                if normalized_common:
                    normalized_comparison = _compare_sets(
                        a, b, left_path=left.get("path", "[unknown]"), right_path=right.get("path", "[unknown]"),
                        identity_field=lp, compared_field=rp, path_match=path_match,
                        left_scope=left_sig.get("scope", "unknown"), right_scope=right_sig.get("scope", "unknown"),
                        left_truncated=bool(a.get("truncated") or left_sig.get("traversal_truncated")),
                        right_truncated=bool(b.get("truncated") or right_sig.get("traversal_truncated")),
                        left_hashes=na, right_hashes=nb, comparison_kind="text_normalized_candidate",
                    )
                    _attach_relationship_provenance(normalized_comparison, left, right)
                    identity_comparisons.append(normalized_comparison)

            # Foreign-key-like references: a *_id field may point at an id
            # field in another file. This is explicitly a candidate only.
            source_leaf, target_leaf = _leaf(lp), _leaf(rp)
            is_reference_pair = (
                source_leaf.endswith(_REFERENCE_SUFFIXES) and target_leaf in _PRIMARY_LEAVES
            ) or (
                target_leaf.endswith(_REFERENCE_SUFFIXES) and source_leaf in _PRIMARY_LEAVES
            )
            if is_reference_pair:
                source_is_left = source_leaf.endswith(_REFERENCE_SUFFIXES)
                source_stat, target_stat = (a, b) if source_is_left else (b, a)
                source_hashes = set(source_stat.get("value_hashes", []))
                target_hashes = set(target_stat.get("value_hashes", []))
                matched = source_hashes & target_hashes
                if source_hashes and target_hashes:
                    reference_candidate = {
                        "files": [left.get("path", "[unknown]"), right.get("path", "[unknown]")],
                        "reference_field": lp if source_is_left else rp,
                        "target_field": rp if source_is_left else lp,
                        "matched_distinct": len(matched),
                        "reference_distinct": len(source_hashes),
                        "target_distinct": len(target_hashes),
                        "reference_coverage": round(len(matched) / len(source_hashes), 6),
                        "unmatched_reference_distinct": len(source_hashes - target_hashes),
                        "comparison_scope": [left_sig.get("scope", "unknown"), right_sig.get("scope", "unknown")],
                        "confidence": "candidate_requires_schema_confirmation",
                        "interpretation": "A *_id-like field shares values with an id-like field. Confirm key semantics, namespace, and full-table coverage before treating unmatched values as orphans.",
                    }
                    _attach_relationship_provenance(reference_candidate, left, right)
                    reference_candidates.append(reference_candidate)

        # Composite identity comparison is only performed for identical
        # key-name sets; no automatic field aliasing is attempted.
        for composite_key in sorted(set(left_composites) & set(right_composites)):
            a, b = left_composites[composite_key], right_composites[composite_key]
            ah, bh = set(a.get("value_hashes", [])), set(b.get("value_hashes", []))
            common = ah & bh
            composite_comparison = {
                "files": [left.get("path", "[unknown]"), right.get("path", "[unknown]")],
                "identity_fields": a.get("fields", []),
                "left_distinct": len(ah), "right_distinct": len(bh),
                "overlap_distinct": len(common), "left_only_distinct": len(ah - bh),
                "right_only_distinct": len(bh - ah),
                "relationship": ("overlap" if common else "no_overlap"),
                "left_truncated": bool(a.get("truncated")), "right_truncated": bool(b.get("truncated")),
                "confidence": "composite_identity_candidate",
                "interpretation": "Matching composite signatures suggest shared compound entities; verify the fields form a key in the source schema.",
            }
            _attach_relationship_provenance(composite_comparison, left, right)
            composite_comparisons.append(composite_comparison)
    identity_comparisons.sort(key=lambda x: (-x["overlap_distinct"], x["files"], x["identity_field"], x["comparison_kind"]))
    comparable_identity_fields = [x for x in identity_comparisons
                                  if x["comparison_kind"] == "typed"
                                  and x["path_match"] != "reference_to_primary_candidate"]
    overlaps = [x for x in comparable_identity_fields if x["overlap_distinct"] > 0]
    disjoint = [x for x in comparable_identity_fields
                if x["relationship"] == "disjoint_identity_sets"]
    incomplete_no_overlap = [x for x in comparable_identity_fields
                             if x["relationship"] == "no_overlap_in_compared_scope"]
    total_schema_pairs = len(structured) * (len(structured) - 1) // 2
    total_identity_pairs = len(comparison_files) * (len(comparison_files) - 1) // 2

    # A partition is only a candidate when schema similarity is high and a
    # complete same-field identity comparison is disjoint. It is never proof.
    schema_by_pair = {tuple(sorted(x["files"])): x for x in schema_relationships}
    identity_evidence_pairs = {
        tuple(sorted(item["files"])) for item in identity_comparisons
        if item["overlap_distinct"] > 0
    }
    schema_only_relationships = [
        item for item in schema_relationships
        if tuple(sorted(item["files"])) not in identity_evidence_pairs
    ]
    partition_candidates = []
    for item in disjoint:
        pair = tuple(sorted(item["files"]))
        schema = schema_by_pair.get(pair)
        if (schema and schema["schema_jaccard"] >= 0.8 and item["comparison_complete"]
                and item["path_match"] != "reference_to_primary_candidate"):
            partition_candidates.append({
                "files": item["files"], "identity_field": item["identity_field"],
                "schema_jaccard": schema["schema_jaccard"],
                "left_distinct": item["left_distinct"], "right_distinct": item["right_distinct"],
                "confidence": "partition_candidate_not_proven",
                "interpretation": "Files have highly similar schemas and disjoint complete identity sets. This is consistent with a partition, but source documentation and expected totals are required to establish one.",
                "left_provenance": item.get("left_provenance", []),
                "right_provenance": item.get("right_provenance", []),
            })

    return {
        "hash_algorithm": "SHA-256",
        "hash_semantics": "Full raw file bytes for standalone files; uncompressed member bytes for archive entries.",
        "hashes_unavailable": sum(1 for item in files if not item.get("content_sha256")),
        "physical_file_count": len(files),
        "logical_file_count": len(files) - len(logical_duplicate_paths),
        "logical_payload_subject_count": len(logical_files),
        "payload_source_entry_count": len(payload_candidates),
        "exact_duplicate_file_copies_collapsed": len(logical_duplicate_paths),
        "logical_duplicate_paths": logical_duplicate_paths[:1000],
        "logical_duplicate_paths_truncated": len(logical_duplicate_paths) > 1000,
        "exact_duplicate_groups": duplicate_groups,
        "archive_extracted_duplicate_groups": [g for g in duplicate_groups if g["contains_archive_and_extracted_copy"]],
        "schema_relationships": schema_relationships[:1000],
        "schema_relationship_count": len(schema_relationships),
        "schema_relationships_truncated": len(schema_relationships) > 1000,
        "related_file_candidates": schema_only_relationships[:500],
        "related_file_candidate_count": len(schema_only_relationships),
        "identity_set_comparisons": identity_comparisons[:5000],
        "identity_set_comparison_count": len(identity_comparisons),
        "identity_set_comparisons_truncated": len(identity_comparisons) > 5000,
        "record_identity_overlaps": overlaps[:1000],
        "record_identity_overlap_count": len(overlaps),
        "record_identity_overlaps_truncated": len(overlaps) > 1000,
        "disjoint_identity_comparison_count": len(disjoint),
        "incomplete_no_overlap_comparison_count": len(incomplete_no_overlap),
        "comparison_limits": {
            "max_file_pairs_per_analysis": max_file_pairs,
            "schema_pairs_total": total_schema_pairs,
            "schema_pairs_compared": min(total_schema_pairs, max_file_pairs),
            "identity_pairs_total": total_identity_pairs,
            "identity_pairs_compared": min(total_identity_pairs, max_file_pairs),
            "schema_comparison_truncated": total_schema_pairs > max_file_pairs,
            "identity_comparison_truncated": total_identity_pairs > max_file_pairs,
        },
        "composite_identity_comparisons": composite_comparisons[:1000],
        "composite_identity_comparison_count": len(composite_comparisons),
        "composite_identity_comparisons_truncated": len(composite_comparisons) > 1000,
        "reference_candidates": reference_candidates[:1000],
        "reference_candidate_count": len(reference_candidates),
        "reference_candidates_truncated": len(reference_candidates) > 1000,
        "partition_candidates": partition_candidates[:500],
        "partition_candidate_count": len(partition_candidates),
        "partition_candidates_truncated": len(partition_candidates) > 500,
        "notes": [
            "Only full-content hash matches are called exact duplicates.",
            "Same size, filename, schema, or record count alone is not proof of duplicate content.",
            "Archive members are compared after decompression by the archive container; standalone files are hashed as stored bytes.",
            "Typed identity comparisons preserve scalar types. Text-normalized matches are weaker candidates and are reported separately.",
            "Disjoint identity sets are evidence only; they do not independently prove a train/test split or partition.",
            "Composite signatures and foreign-key candidates require confirmation against source schema documentation.",
            "Archive-member and extracted-file byte matches share one logical comparison subject; all physical source paths remain attached as provenance.",
            "physical_file_count counts discovered filesystem entries; logical_file_count subtracts exact duplicate payload representations from that inventory count. logical_payload_subject_count counts the unique data-payload subjects actually compared, excluding archive containers.",
            "Matching copies and relationships are reported, never deleted, merged, or omitted from adapter planning.",
        ],
    }
