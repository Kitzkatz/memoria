"""
Dataset shard lifecycle management.

Coordinates catalog-level commit metadata, verification, sealing,
diagnostics, and safe rollback of empty allocations.

This module does not perform database or FAISS transactions.
A commit must be reported only after the caller has independently
confirmed durable storage.
"""

import hashlib
import json
import os
import shutil
import threading

from datetime import datetime, timezone
from typing import Dict, List, Optional

from retrieval.dataset_shards.catalog import DatasetShardCatalog


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DatasetShardLifecycle:
    """Manage lifecycle transitions for a dataset shard catalog."""

    def __init__(self, catalog: DatasetShardCatalog):
        if not isinstance(catalog, DatasetShardCatalog):
            raise TypeError("catalog must be a DatasetShardCatalog")

        self.catalog = catalog
        self.catalog.initialize()
        self._lock = threading.RLock()

    # ---------------------------------------------------------
    # Commit ledger
    # ---------------------------------------------------------

    @staticmethod
    def _commit_digest(commit_id: str, record_count: int) -> str:
        payload = f"{commit_id}\0{record_count}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def commit_shard(
        self,
        shard_id: str,
        commit_id: str,
        record_count: int,
    ) -> Dict:
        """
        Record an externally confirmed durable commit.

        record_count is the number of newly committed records in this
        commit, not the cumulative shard count.

        Replaying an identical commit_id is safe and does not increment
        the count again.
        """
        if not isinstance(commit_id, str) or not commit_id.strip():
            raise ValueError("commit_id must be a non-empty string")

        commit_id = commit_id.strip()

        if isinstance(record_count, bool) or not isinstance(record_count, int):
            raise TypeError("record_count must be an integer")

        if record_count <= 0:
            raise ValueError("record_count must be greater than zero")

        with self._lock:
            manifest = self.catalog.get_shard(shard_id)

            if manifest is None:
                raise KeyError(f"Unknown shard: {shard_id}")

            commits = manifest.setdefault("commits", {})
            digest = self._commit_digest(commit_id, record_count)

            # A commit may have sealed the shard before the process crashed.
            # Its replay must remain idempotent even though new commits are
            # forbidden on sealed shards.
            if commit_id in commits:
                existing = commits[commit_id]

                if existing.get("digest") != digest:
                    raise RuntimeError(
                        f"Conflicting replay for commit_id {commit_id!r}"
                    )

                return manifest

            if manifest.get("status") != "open":
                raise RuntimeError(f"Shard is not open: {shard_id}")

            previous_count = manifest.get("record_count", 0)

            if (
                isinstance(previous_count, bool)
                or not isinstance(previous_count, int)
                or previous_count < 0
            ):
                raise RuntimeError("Invalid existing record_count")

            commits[commit_id] = {
                "record_count": record_count,
                "digest": digest,
                "committed_at": _utc_now(),
            }

            manifest["record_count"] = previous_count + record_count

            if manifest["record_count"] >= manifest["target_size"]:
                manifest["status"] = "sealed"

            manifest["updated_at"] = _utc_now()

            self.catalog._atomic_write_json(
                self.catalog._manifest_path(shard_id),
                manifest,
            )

            return manifest

    # ---------------------------------------------------------
    # Verification
    # ---------------------------------------------------------

    def verify_shard(self, shard_id: str) -> Dict:
        """Verify internal manifest consistency without inspecting storage."""
        with self._lock:
            manifest = self.catalog.get_shard(shard_id)

            if manifest is None:
                return {
                    "valid": False,
                    "shard_id": shard_id,
                    "errors": ["Shard manifest does not exist"],
                }

            errors: List[str] = []

            if manifest.get("dataset_id") != self.catalog.dataset_id:
                errors.append("Dataset identity mismatch")

            if manifest.get("shard_id") != shard_id:
                errors.append("Shard identity mismatch")

            count = manifest.get("record_count")

            if (
                isinstance(count, bool)
                or not isinstance(count, int)
                or count < 0
            ):
                errors.append("Invalid record_count")
                count = 0

            target = manifest.get("target_size")

            if (
                isinstance(target, bool)
                or not isinstance(target, int)
                or target <= 0
            ):
                errors.append("Invalid target_size")

            status = manifest.get("status")

            if status not in {"open", "sealed"}:
                errors.append("Invalid shard status")

            commits = manifest.get("commits", {})

            if not isinstance(commits, dict):
                errors.append("Invalid commits ledger")
                commits = {}

            committed_count = 0

            for commit_id, commit in commits.items():
                if not isinstance(commit_id, str) or not isinstance(commit, dict):
                    errors.append("Malformed commit entry")
                    continue

                commit_count = commit.get("record_count")
                digest = commit.get("digest")

                if (
                    isinstance(commit_count, bool)
                    or not isinstance(commit_count, int)
                    or commit_count <= 0
                ):
                    errors.append(f"Invalid count for commit {commit_id!r}")
                    continue

                expected_digest = self._commit_digest(
                    commit_id,
                    commit_count,
                )

                if digest != expected_digest:
                    errors.append(f"Invalid digest for commit {commit_id!r}")

                committed_count += commit_count

            if committed_count != count:
                errors.append(
                    "Commit ledger total does not match record_count: "
                    f"{committed_count} != {count}"
                )

            if (
                status == "open"
                and isinstance(target, int)
                and count >= target
            ):
                errors.append("Full shard is incorrectly marked open")

            return {
                "valid": not errors,
                "shard_id": shard_id,
                "record_count": count,
                "commit_count": len(commits),
                "status": status,
                "errors": errors,
            }

    # ---------------------------------------------------------
    # Sealing
    # ---------------------------------------------------------

    def seal_shard(self, shard_id: str) -> Dict:
        """Seal an open shard without changing its committed record count."""
        with self._lock:
            result = self.verify_shard(shard_id)

            if not result["valid"]:
                raise RuntimeError(
                    f"Cannot seal invalid shard: {result['errors']}"
                )

            if result["status"] == "sealed":
                return self.catalog.get_shard(shard_id)

            return self.catalog.update_shard(
                shard_id,
                status="sealed",
            )

    # ---------------------------------------------------------
    # Recovery diagnostics
    # ---------------------------------------------------------

    def recover_shard(self, shard_id: str) -> Dict:
        """
        Diagnose incomplete or inconsistent shard state.

        Does not mutate metadata or external storage.
        """
        with self._lock:
            result = self.verify_shard(shard_id)

            if not result["valid"]:
                return {
                    **result,
                    "recovery_status": "requires_reconciliation",
                    "action_taken": False,
                }

            manifest = self.catalog.get_shard(shard_id)
            shard_path = self.catalog._shard_path(shard_id)

            missing = []

            if not shard_path.is_dir():
                missing.append("shard_directory")

            if not self.catalog._manifest_path(shard_id).is_file():
                missing.append("manifest")

            if missing:
                return {
                    **result,
                    "recovery_status": "incomplete",
                    "missing": missing,
                    "action_taken": False,
                }

            return {
                **result,
                "recovery_status": "consistent",
                "action_taken": False,
            }

    # ---------------------------------------------------------
    # Safe rollback
    # ---------------------------------------------------------

    def rollback_shard(self, shard_id: str) -> Dict:
        """
        Remove an empty shard allocation.

        Refuses to remove shards with committed records or commit history.
        """
        with self._lock:
            manifest = self.catalog.get_shard(shard_id)

            if manifest is None:
                raise KeyError(f"Unknown shard: {shard_id}")

            if manifest.get("record_count") != 0:
                raise RuntimeError(
                    "Cannot rollback a shard containing committed records"
                )

            if manifest.get("commits"):
                raise RuntimeError(
                    "Cannot rollback a shard with commit history"
                )

            if manifest.get("status") != "open":
                raise RuntimeError(
                    "Only open, empty shards can be rolled back"
                )

            shard_path = self.catalog._shard_path(shard_id)

            if not shard_path.is_dir():
                raise RuntimeError("Shard directory is missing")

            # Refuse to delete unexpected files or subdirectories.
            allowed = {"manifest.json"}
            actual = {entry.name for entry in shard_path.iterdir()}

            if not actual.issubset(allowed):
                raise RuntimeError(
                    "Shard contains unexpected files; refusing rollback"
                )

            shutil.rmtree(shard_path)

            return {
                "shard_id": shard_id,
                "rolled_back": True,
                "timestamp": _utc_now(),
            }
