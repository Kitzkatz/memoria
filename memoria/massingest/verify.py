"""Read-only status and integrity verification for an ingested dataset.

``inspect_dataset`` answers two questions without modifying anything (no journal
truncation, no reconcile, no index rewrite, no deletion):

* **What state is this ingestion in?**  ``not_started`` / ``partial`` (resumable) /
  ``complete`` (verified) / ``inconsistent`` (something does not add up).
* **What exactly is wrong, and what should the user do?**  Every finding carries a
  level (``info`` / ``warning`` / ``error``), a stable code and a message that names
  the next step.

A partially completed ingestion is never reported as complete: ``complete`` requires
the registry to say so *and* every independent count (checkpoint, source ledger,
shard manifests, and with ``deep`` the vector indexes) to agree, all shards sealed,
and no uncommitted journal data left.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

NOT_STARTED, PARTIAL, COMPLETE, INCONSISTENT = "not_started", "partial", "complete", "inconsistent"


@dataclass
class Finding:
    level: str          # info | warning | error
    code: str
    message: str


@dataclass
class Report:
    dataset: str
    state: str = NOT_STARTED
    findings: List[Finding] = field(default_factory=list)
    facts: Dict[str, Any] = field(default_factory=dict)

    def add(self, level: str, code: str, message: str) -> None:
        self.findings.append(Finding(level, code, message))

    @property
    def errors(self) -> List[Finding]:
        return [f for f in self.findings if f.level == "error"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict:
        return {
            "dataset": self.dataset, "state": self.state, "ok": self.ok, "facts": self.facts,
            "findings": [f.__dict__ for f in self.findings],
        }


def _counts(db, ledger_id: str):
    with db.lock:
        row = db.conn.execute(
            "SELECT committed_records, source_path, source_fingerprint FROM ingestion_checkpoints WHERE dataset_id = ?",
            (ledger_id,)).fetchone()
        ledger = db.conn.execute(
            "SELECT COUNT(*) FROM ingestion_documents WHERE dataset_id = ?", (ledger_id,)).fetchone()[0]
    return (None if row is None else dict(zip(("committed", "source_path", "fingerprint"), (row[0], row[1], row[2])))), int(ledger)


def inspect_dataset(
    db,
    backend,
    entry: Optional[Dict[str, Any]],
    *,
    dataset: str = "",
    ledger_id: Optional[str] = None,
    current_fingerprint: Optional[str] = None,
    deep: bool = False,
) -> Report:
    """Classify one ingestion and list every integrity finding.

    ``backend`` may be ``None`` when no shard data exists yet.  ``current_fingerprint`` is the
    fingerprint of the source as it is *now* (omit to skip the source check).
    """
    ledger_id = ledger_id or (entry or {}).get("ledger_id")
    report = Report(dataset=dataset or (entry or {}).get("dataset", ""))
    facts = report.facts
    checkpoint, ledger = (None, 0) if ledger_id is None else _counts(db, ledger_id)
    committed = int(checkpoint["committed"]) if checkpoint else 0
    facts.update(committed=committed, ledger=ledger, registry_status=(entry or {}).get("status"))

    if entry is None and checkpoint is None:
        report.state = NOT_STARTED
        report.add("info", "not_started", "No ingestion has been recorded for this dataset.")
        return report

    if checkpoint is None:
        report.add("error", "no_checkpoint",
                   "The dataset is registered but has no checkpoint; its database may have been replaced. "
                   "Re-run the ingestion to rebuild it (nothing is deleted automatically).")
    if entry is None:
        report.add("warning", "not_registered",
                   "A checkpoint exists but the dataset is not registered, so it is not searchable yet; "
                   "run the ingestion command again to finish and register it.")

    # --- independent counts must agree ---------------------------------
    if checkpoint is not None and committed != ledger:
        report.add("error", "ledger_mismatch",
                   f"Checkpoint says {committed:,} records but the source ledger holds {ledger:,}. "
                   "A commit was interrupted in an unexpected way; do not delete anything -- run "
                   "`memory ingest-verify --deep` and keep the output.")

    manifests: List[dict] = []
    open_shards: List[dict] = []
    if backend is not None:
        manifests = backend.catalog.list_shards()
        manifest_records = sum(int(m.get("record_count", 0)) for m in manifests)
        facts.update(shards=len(manifests), shard_records=manifest_records,
                     sealed=sum(1 for m in manifests if m.get("status") == "sealed"))
        open_shards = [m for m in manifests if m.get("status") != "sealed"]
        if checkpoint is not None and manifest_records != committed:
            level = "warning" if manifest_records > committed else "error"
            report.add(level, "shard_count_mismatch",
                       f"Shard manifests hold {manifest_records:,} records but {committed:,} are committed. "
                       + ("A batch was written to a shard before its database commit; resuming reuses or discards it safely."
                          if manifest_records > committed else
                          "Shard data is missing for committed records; resume will try to rebuild it from the journal."))

        # --- shard-level integrity ---------------------------------------
        next_start = 0
        unretired: List[str] = []
        for manifest in sorted(manifests, key=lambda m: m["shard_id"]):
            shard_id = manifest["shard_id"]
            check = backend.lifecycle.verify_shard(shard_id)
            if not check["valid"]:
                report.add("error", "shard_manifest_invalid", f"{shard_id}: " + "; ".join(check["errors"]))
            marker = backend._load_retirement(shard_id) if manifest.get("status") == "sealed" else None
            if manifest.get("status") == "sealed" and marker is None:
                unretired.append(shard_id)
                report.add("warning", "shard_unretired",
                           f"{shard_id} is sealed but its retirement was interrupted. Resuming the ingestion "
                           "verifies and completes it; nothing has been lost.")
                next_start += int(manifest.get("record_count", 0))
            if marker is not None:
                start, end = int(marker.get("start_offset", -1)), int(marker.get("end_offset", -1))
                if start != next_start:
                    report.add("error", "shard_gap", f"{shard_id} starts at record {start:,}, expected {next_start:,}: "
                                                      "a shard is missing or out of order.")
                next_start = end
                index_path = backend.catalog._shard_path(shard_id) / backend.manager.index_filename
                if not index_path.is_file():
                    absorbed = getattr(backend.manager, "is_shard_consolidated", None)
                    if not (callable(absorbed) and absorbed(shard_id, count=int(manifest.get("record_count", 0)),
                                                            ids_sha256=marker.get("ids_sha256"))):
                        report.add("error", "index_missing", f"{shard_id}: FAISS index file is missing and was not "
                                                             "absorbed by a verified consolidation.")
                elif deep:
                    try:
                        backend._verify_retired_shard(manifest, marker)
                    except Exception as exc:        # checksum / count / id-digest failures
                        report.add("error", "index_corrupt", f"{shard_id}: {exc}")
        # --- journal: uncommitted data is normal after an interruption -----
        for manifest in manifests:
            try:
                frames = backend.journal.scan(manifest["shard_id"], truncate_partial_tail=False)
            except RuntimeError as exc:
                report.add("warning", "journal_torn_tail",
                           f"{manifest['shard_id']}: {exc}. Normal after a crash; resuming repairs it.")
                continue
            pending = [f for f in frames if int(f.start_offset) + int(f.record_count) > committed]
            backend.journal.forget(manifest["shard_id"])
            if pending:
                total = sum(int(f.record_count) for f in pending)
                report.add("info", "uncommitted_batch",
                           f"{total:,} embedded record(s) are journaled but not committed; resuming reuses them.")
        if deep and checkpoint is not None:
            try:
                actual = int(backend.count())
                facts["vectors"] = actual
                if actual < committed:
                    journaled = 0
                    for manifest in manifests:
                        if (backend.catalog._shard_path(manifest["shard_id"]) / "retired.json").is_file():
                            continue
                        try:
                            journaled += sum(int(f.record_count) for f in
                                             backend.journal.scan(manifest["shard_id"], truncate_partial_tail=False))
                        except RuntimeError:
                            pass
                    if committed - actual <= journaled:
                        report.add("warning", "index_behind_journal",
                                   f"The active shard's index file holds {actual:,} of {committed:,} committed vectors; "
                                   "the rest are safe in the embedding journal. This is normal during or after an "
                                   "interrupted ingestion (the index file is refreshed on a schedule); resuming rebuilds it.")
                    else:
                        report.add("error", "vector_count_mismatch",
                                   f"The vector indexes hold {actual:,} vectors but {committed:,} records are committed "
                                   "and the journal cannot account for the difference.")
                elif actual != committed:
                    report.add("error", "vector_count_mismatch",
                               f"The vector indexes hold {actual:,} vectors but {committed:,} records are committed.")
            except Exception as exc:
                report.add("error", "index_unreadable", f"Could not read the vector indexes: {exc}")
            with db.lock:
                missing = db.conn.execute(
                    "SELECT COUNT(*) FROM ingestion_documents d LEFT JOIN memories m ON m.id = d.memory_id "
                    "WHERE d.dataset_id = ? AND m.id IS NULL", (ledger_id,)).fetchone()[0]
            if missing:
                report.add("error", "memories_missing", f"{missing:,} ledger entries point at memories that no longer exist.")

    # --- is the source still the one that was ingested? -------------------
    if checkpoint is not None and current_fingerprint is not None:
        facts["source_unchanged"] = current_fingerprint == checkpoint["fingerprint"]
        if current_fingerprint != checkpoint["fingerprint"]:
            level = "warning" if (entry or {}).get("status") == "complete" else "error"
            report.add(level, "source_changed",
                       "The source differs from the one that was ingested. "
                       + ("The dataset still reflects the original source." if level == "warning" else
                          "This ingestion can no longer be resumed; ingest under a new dataset name."))

    # --- state ----------------------------------------------------------------
    if report.errors:
        report.state = INCONSISTENT
        return report
    claims_complete = (entry or {}).get("status") == "complete"
    total = (entry or {}).get("total_records")
    if claims_complete:
        problems = []
        if total is not None and int(total) != committed:
            problems.append(f"registry records {int(total):,} total but {committed:,} are committed")
        if open_shards:
            problems.append(f"{len(open_shards)} shard(s) are still open")
        if any(f.code == "uncommitted_batch" for f in report.findings):
            problems.append("uncommitted journal data remains")
        if any(f.code == "shard_unretired" for f in report.findings):
            problems.append("a shard was never retired")
        if problems:
            report.add("error", "false_complete", "Marked complete but " + "; ".join(problems) + ".")
            report.state = INCONSISTENT
            return report
        report.state = COMPLETE
        report.add("info", "complete", f"Complete: {committed:,} records committed and verified.")
    else:
        report.state = PARTIAL
        report.add("info", "partial", f"Partial: {committed:,} records committed. Run the same ingestion command again to resume.")
    return report


__all__ = ["COMPLETE", "Finding", "INCONSISTENT", "NOT_STARTED", "PARTIAL", "Report", "inspect_dataset"]
