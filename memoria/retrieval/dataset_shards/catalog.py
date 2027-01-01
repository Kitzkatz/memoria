"""
Physical dataset shard catalog.

Manages dataset directories, shard identities, allocation, discovery,
and per-shard metadata.

This module deliberately does not manage database records, embeddings,
FAISS indexes, or retrieval routing.
"""

import json
import os
import re
import tempfile
import threading

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Union


CATALOG_VERSION = 1
SHARD_ID_FORMAT = "shard_{:06d}"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_identifier(value: str, name: str) -> str:
    value = str(value).strip()

    if not value:
        raise ValueError(f"{name} cannot be empty")

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"Invalid {name}: {value!r}")

    return value


class DatasetShardCatalog:
    """
    Catalog for one physically partitioned dataset.

    Directory layout:

        root/
            dataset_id/
                catalog.json
                shard_000000/
                    manifest.json
                shard_000001/
                    manifest.json

    Shard size is a target capacity, not a hard storage limit.
    """

    def __init__(
        self,
        root: Union[str, os.PathLike],
        dataset_id: str,
        shard_size: int = 500_000,
    ):
        if isinstance(shard_size, bool) or not isinstance(shard_size, int):
            raise TypeError("shard_size must be an integer")

        if shard_size <= 0:
            raise ValueError("shard_size must be greater than zero")

        self.root = Path(root).expanduser().resolve()
        self.dataset_id = _validate_identifier(dataset_id, "dataset_id")
        self.shard_size = shard_size

        self.dataset_path = self.root / self.dataset_id
        self.catalog_path = self.dataset_path / "catalog.json"

        self._lock = threading.RLock()
        self._initialized = False

    # ---------------------------------------------------------
    # Atomic metadata I/O
    # ---------------------------------------------------------

    @staticmethod
    def _read_json(path: Path) -> Dict:
        try:
            with path.open("r", encoding="utf-8") as handle:
                value = json.load(handle)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Corrupt JSON metadata: {path}"
            ) from exc

        if not isinstance(value, dict):
            raise RuntimeError(
                f"Expected JSON object in metadata file: {path}"
            )

        return value

    @staticmethod
    def _atomic_write_json(path: Path, value: Dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)

        fd, temporary_path = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=str(path.parent),
        )

        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(
                    value,
                    handle,
                    indent=2,
                    sort_keys=True,
                )
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())

            os.replace(temporary_path, path)

            # Best-effort directory durability.
            try:
                directory_fd = os.open(
                    str(path.parent),
                    os.O_RDONLY,
                )
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except OSError:
                pass

        except Exception:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass
            raise

    # ---------------------------------------------------------
    # Initialization
    # ---------------------------------------------------------

    def initialize(self) -> Dict:
        with self._lock:
            self.dataset_path.mkdir(parents=True, exist_ok=True)

            if self.catalog_path.exists():
                catalog = self._read_json(self.catalog_path)

                if catalog.get("catalog_version") != CATALOG_VERSION:
                    raise RuntimeError(
                        "Unsupported catalog version: "
                        f"{catalog.get('catalog_version')!r}"
                    )

                if catalog.get("dataset_id") != self.dataset_id:
                    raise RuntimeError("Dataset identity mismatch")

                existing_size = catalog.get("shard_size")

                if existing_size != self.shard_size:
                    raise ValueError(
                        "Configured shard_size does not match catalog: "
                        f"{self.shard_size} != {existing_size}"
                    )

            else:
                catalog = {
                    "catalog_version": CATALOG_VERSION,
                    "dataset_id": self.dataset_id,
                    "shard_size": self.shard_size,
                    "created_at": _utc_now(),
                    "updated_at": _utc_now(),
                }

                self._atomic_write_json(self.catalog_path, catalog)

            self._initialized = True
            return catalog

    def _require_initialized(self) -> None:
        if not self._initialized:
            self.initialize()

    # ---------------------------------------------------------
    # Shard metadata
    # ---------------------------------------------------------

    def _shard_path(self, shard_id: str) -> Path:
        if not re.fullmatch(r"shard_[0-9]{6,}", str(shard_id)):
            raise ValueError(f"Invalid shard_id: {shard_id!r}")

        return self.dataset_path / shard_id

    def _manifest_path(self, shard_id: str) -> Path:
        return self._shard_path(shard_id) / "manifest.json"

    def get_shard(self, shard_id: str) -> Optional[Dict]:
        with self._lock:
            self._require_initialized()

            manifest_path = self._manifest_path(shard_id)

            if not manifest_path.exists():
                return None

            manifest = self._read_json(manifest_path)

            if manifest.get("dataset_id") != self.dataset_id:
                raise RuntimeError(
                    f"Dataset identity mismatch in {manifest_path}"
                )

            if manifest.get("shard_id") != shard_id:
                raise RuntimeError(
                    f"Shard identity mismatch in {manifest_path}"
                )

            return manifest

    def list_shards(self) -> List[Dict]:
        with self._lock:
            self._require_initialized()

            shards = []

            for path in self.dataset_path.glob("shard_*"):
                if not path.is_dir():
                    continue

                if not re.fullmatch(r"shard_[0-9]{6,}", path.name):
                    continue

                manifest_path = path / "manifest.json"

                if not manifest_path.exists():
                    continue

                manifest = self._read_json(manifest_path)

                if manifest.get("dataset_id") != self.dataset_id:
                    raise RuntimeError(
                        f"Dataset identity mismatch in {manifest_path}"
                    )

                if manifest.get("shard_id") != path.name:
                    raise RuntimeError(
                        f"Shard identity mismatch in {manifest_path}"
                    )

                shards.append(manifest)

            shards.sort(key=lambda item: item["ordinal"])
            return shards

    # ---------------------------------------------------------
    # Allocation
    # ---------------------------------------------------------

    @staticmethod
    def _clear_unpublished_shard(shard_path: Path) -> None:
        """Remove what a crash between ``mkdir`` and the manifest write leaves behind.

        Only an empty folder, or one holding nothing but temporary manifest files, is removed.
        Anything else may be data and is left for the operator.
        """
        leftovers = list(shard_path.iterdir()) if shard_path.is_dir() else None
        if leftovers is None or not all(
            item.is_file() and item.name.startswith(".manifest.json.") and item.name.endswith(".tmp")
            for item in leftovers
        ):
            raise FileExistsError(
                f"Shard directory already exists without a usable manifest and is not empty: {shard_path}. "
                "Move it aside after checking its contents."
            )
        for item in leftovers:
            item.unlink()
        shard_path.rmdir()

    def allocate_shard(self) -> Dict:
        with self._lock:
            self._require_initialized()

            shards = self.list_shards()

            ordinal = (
                max((item["ordinal"] for item in shards), default=-1) + 1
            )

            shard_id = SHARD_ID_FORMAT.format(ordinal)
            shard_path = self._shard_path(shard_id)

            if shard_path.exists():
                self._clear_unpublished_shard(shard_path)

            now = _utc_now()

            manifest = {
                "catalog_version": CATALOG_VERSION,
                "dataset_id": self.dataset_id,
                "shard_id": shard_id,
                "ordinal": ordinal,
                "target_size": self.shard_size,
                "record_count": 0,
                "status": "open",
                "created_at": now,
                "updated_at": now,
            }

            shard_path.mkdir(parents=True, exist_ok=False)

            try:
                self._atomic_write_json(
                    shard_path / "manifest.json",
                    manifest,
                )
            except Exception:
                try:
                    (shard_path / "manifest.json").unlink(
                        missing_ok=True
                    )
                    shard_path.rmdir()
                except OSError:
                    pass
                raise

            return manifest

    def get_active_shard(self) -> Optional[Dict]:
        with self._lock:
            shards = self.list_shards()

            for shard in reversed(shards):
                if (
                    shard.get("status") == "open"
                    and shard.get("record_count", 0) < self.shard_size
                ):
                    return shard

            return None

    # ---------------------------------------------------------
    # Metadata updates
    # ---------------------------------------------------------

    def update_shard(
        self,
        shard_id: str,
        record_count: Optional[int] = None,
        status: Optional[str] = None,
    ) -> Dict:
        with self._lock:
            self._require_initialized()

            manifest = self.get_shard(shard_id)

            if manifest is None:
                raise KeyError(f"Unknown shard: {shard_id}")

            if record_count is not None:
                if (
                    isinstance(record_count, bool)
                    or not isinstance(record_count, int)
                    or record_count < 0
                ):
                    raise ValueError(
                        "record_count must be a non-negative integer"
                    )

                manifest["record_count"] = record_count

            if status is not None:
                if status not in {"open", "sealed"}:
                    raise ValueError(
                        "status must be 'open' or 'sealed'"
                    )

                manifest["status"] = status

            if (
                manifest["status"] == "open"
                and manifest["record_count"] >= self.shard_size
            ):
                manifest["status"] = "sealed"

            manifest["updated_at"] = _utc_now()

            self._atomic_write_json(
                self._manifest_path(shard_id),
                manifest,
            )

            return manifest
