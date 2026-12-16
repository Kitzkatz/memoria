# Dataset Probulator

The probulator is a **read-only dataset reconnaissance tool**. Point it at a file or directory; it inventories formats, samples records with bounded memory, profiles field paths/types/missingness, and emits an adapter-oriented report. It does not ingest, rewrite, normalize, or delete source data.

## Run

From the `memoria/` project directory:

```bash
python -m benchmark.probulator /path/to/dataset \
  --output-dir ./probulator-output \
  --name cuad_profile
```

After installing Memoria, the console command is also available:

```bash
memoria-probulate /path/to/dataset -o ./probulator-output
```

Outputs:

- `dataset_profile.json`: complete machine-readable inventory, sampled schema, options, warnings, recommendations, and Memoria record blueprint.
- `dataset_profile.md`: readable report designed to be shared as the adapter implementation handoff.

The reconciliation section keeps several evidence classes separate:

- **Byte identity:** full-file SHA-256 and uncompressed archive-member SHA-256. A match proves byte equality only.
- **Schema relationships:** shared field paths and Jaccard similarity. Similar schemas are discovery leads, not proof of common provenance.
- **Identity-set accounting:** typed hashes for identity-like scalar fields (`id`, `*_id`, `uuid`, `guid`, `*_key`, `*_ref`, and `title`). Comparisons include exact paths and same terminal key names across different wrappers. Complete comparisons report overlap, left-only/right-only values, containment, and disjoint sets.
- **Cross-format leads:** NFC/whitespace-normalized text hashes can reveal candidates such as a JSON integer and CSV string with the same visible value. These are explicitly weaker than type-preserving matches and never trigger coercion in source data.
- **Composite identity:** bounded hashes for records containing multiple identity-like fields, useful for compound keys such as `subject_id + admission_id`. These are candidates until the source schema confirms the key.
- **Reference candidates:** a `*_id`-like field sharing values with another file's `id`/`uuid`/`guid` field is reported as a possible foreign-key relationship. Unmatched values are not called orphans without schema and coverage confirmation.
- **Partition candidates:** only suggested when complete identity sets are disjoint and schemas are highly similar. This is still not proof of a train/test split or complete partition.

Raw identity values are not written to reconciliation output. JSON/YAML/TOML identity summaries are full parsed-object traversals; JSONL/CSV/TSV, XLSX, Parquet, SQLite, and nested archive JSONL summaries are sample-scoped. Nested archive JSON identities are included when bounded inspection is enabled. Every comparison carries scope/truncation information so sampled evidence is not mistaken for a complete set. Pairwise comparisons, identity fields, composite patterns, traversal depth, and node visits are bounded; the report exposes when a budget is reached. No source is deleted, merged, normalized, or omitted from adapter planning.

Field profiles distinguish value-level null rate from record-level missingness. They also report sampled type mixtures, identifier/text/temporal/numeric role hints, bounded numeric ranges, string-length summaries, temporal ranges/timezone awareness, container sizes, and boolean counts. Missing-record rate is calculated against sampled records in that file/table/sheet; for nested paths it means the proportion of sampled parent records in which the path appeared at least once. Sensitive identifier-like fields are redacted in examples and excluded from numeric range summaries.

The terminal prints only a compact summary. `--quiet` reduces it further; `--json-only` omits Markdown.

## Directing the scan

```bash
# Only selected files
memoria-probulate /data/mimic --include '**/*.csv' --include '**/*.csv.gz'

# Bound the scan and sample
memoria-probulate /data/cuad --max-files 500 --max-file-mb 128 --sample-rows 1000

# Exclude noisy paths
memoria-probulate /data/corpus --exclude '**/derived/**' --exclude-dir exports

# Bound pairwise cross-file reconciliation on very large directory trees
memoria-probulate /data/corpus --max-files 10000 --max-reconciliation-pairs 20000

# Explicitly include example values in the report (use only in an appropriately protected output directory)
memoria-probulate /data/corpus --include-values
```

`--include-values` does not disable field-name, email, or phone-pattern redaction. Default mode is safer: examples are redacted/shortened and raw document bodies are not dumped.

## Format coverage

Standard-library parsing: JSON, JSONL/NDJSON, CSV, TSV, XML, HTML, TXT, Markdown, TOML, SQLite (including declared primary/foreign keys and sampled table identities). Common gzip-wrapped structured/text inputs are supported directly (`.json.gz`, `.jsonl.gz`, `.ndjson.gz`, `.csv.gz`, `.tsv.gz`, `.xml.gz`, `.txt.gz`), including compressed MIMIC table exports.

Optional deeper parsing when installed: YAML (`PyYAML`), PDF (`pdfplumber`), DOCX (`python-docx`), XLSX/XLSM (`openpyxl`), Parquet (`pyarrow`). If an optional dependency is missing, the file remains inventoried and the report explains how to enable deeper parsing.

ZIP and TAR-family archives are inventoried without extraction; bounded regular-file members are SHA-256 hashed and nested JSON/JSONL members receive bounded structural/annotation inspection. Image/OCR, DICOM, compressed formats outside the listed gzip extensions, and arbitrary binary formats remain unsupported rather than silently misread. Decompress or add a dedicated parser before profiling those formats. This is an explicit limitation, not an inference that the data is empty.

## How to use the report for an adapter

1. Confirm the canonical record unit: row, JSON object, document, section, database entity, or linked group.
2. Select text-bearing fields separately from metadata-only fields. Do not stringify an entire source object by default.
3. Define stable source IDs, duplicate policy, and source locators before bulk loading.
4. Preserve parent/child relationships, foreign keys, timestamps, code dictionaries, document hierarchy, offsets, and provenance where present.
5. Decide chunking from measured record sizes and Memoria's actual ingestion constraints; retain parent IDs and source offsets.
6. Build a small adapter fixture and validate expected record counts, null handling, malformed-row behavior, and round-trip provenance before full ingestion.

Domain hints for legal contracts and clinical/event-style tables are heuristic suggestions only. The source schema and dataset documentation remain authoritative. In particular, CUAD-like data should retain contract/clause/question/answer/span identity, while MIMIC-like data should retain subject/admission/stay linkage, event times, item/concept codes, units, and source table relationships. Never assume those fields exist solely because a dataset resembles either domain.

## API

```python
from benchmark.probulator import ProfileOptions, profile_dataset
from benchmark.probulator.report import write_reports

profile = profile_dataset(
    "/path/to/dataset",
    ProfileOptions(sample_rows=500, max_files=2000),
)
json_path, markdown_path = write_reports(profile, "./probulator-output", "my_dataset")
```

All counts are marked or inferably sample-based when limits apply. The profile is advisory and never performs ingestion. The adapter blueprint also lists observed identifier, text, temporal, numeric, sensitive, and mixed-type field candidates so an adapter author can start from an evidence-backed field map rather than a blank page; these role hints still require semantic confirmation.


### Compact hash output

By default, reports retain duplicate counts, distinct-identity counts, comparison outcomes, and 12-character SHA-256 fingerprints. Full file digests and per-identity digest arrays are omitted to keep JSON and Markdown reports readable. Use `--hash-list` (alias: `--verbose-hashes`) when you explicitly need the complete SHA-256 values and identity hash lists. Exact matching and reconciliation are still performed with full digests internally in either mode.

Exact byte-identical standalone files and archive-member/extracted-file pairs with the same normalized parser format are grouped as one logical payload for schema and identity comparisons. All physical source paths remain in duplicate provenance; files with different detected formats are kept separate because identical bytes can be interpreted differently by different parsers.


### Archive/extracted logical payload reconciliation (1.6)

Archive members and extracted standalone files are compared by the SHA-256 of the uncompressed member bytes and the standalone file bytes, plus a normalized parser format. Exact matches contribute one logical comparison subject. The report retains both source paths and source kinds as provenance on the logical subject and on every schema, identity, composite-identity, and reference relationship. Archive containers are not treated as data payloads; unpaired inspectable members remain independent comparison subjects.

The inventory-level `physical_file_count` counts discovered filesystem entries. `logical_file_count` subtracts exact duplicate payload representations (including archive/extracted pairs) from that inventory count for continuity with the physical-to-logical summary. `logical_payload_subject_count` is the actual number of unique payload subjects used for schema and identity comparisons; it excludes archive containers.

CUAD field-role hints distinguish document identity (`title`), context text, question text and identity, answerability flags, nested answer annotation collections, answer-span text, and answer-span offsets. These are heuristic semantic hints; they do not alter source values or annotation validation.
