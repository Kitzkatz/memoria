"""
Streaming sampler for physical dataset shards.

Sampling is independent of FAISS, SQLite, catalog storage, and shard size.

Supported strategies:
    uniform       - Uniform reservoir sampling across all records.
    equal         - Approximately equal samples per shard.
    proportional  - Samples allocated in proportion to shard record counts.

Sources are mappings of shard IDs to either:
    - An iterable of record IDs.
    - A zero-argument callable returning an iterable of record IDs.

Equal and proportional strategies require source_counts.

Record IDs are expected to be globally unique positive integers.
"""

import hashlib
import random

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Tuple, Union


RecordSource = Union[
    Iterable[int],
    Callable[[], Iterable[int]],
]


@dataclass(frozen=True)
class DatasetSample:
    """Result of a dataset sampling operation."""

    records: List[Tuple[str, int]]
    requested_size: int
    actual_size: int
    strategy: str
    seed: int
    total_records_seen: int
    source_counts: Dict[str, int]
    sampled_counts: Dict[str, int]

    @property
    def ids(self) -> List[int]:
        return [record_id for _, record_id in self.records]

    @property
    def shard_ids(self) -> List[str]:
        return [shard_id for shard_id, _ in self.records]

    def to_dict(self) -> Dict:
        return {
            "records": [
                {
                    "shard_id": shard_id,
                    "record_id": record_id,
                }
                for shard_id, record_id in self.records
            ],
            "requested_size": self.requested_size,
            "actual_size": self.actual_size,
            "strategy": self.strategy,
            "seed": self.seed,
            "total_records_seen": self.total_records_seen,
            "source_counts": dict(self.source_counts),
            "sampled_counts": dict(self.sampled_counts),
        }


class DatasetSampler:
    """Deterministic streaming sampler for physical dataset shards."""

    STRATEGIES = {
        "uniform",
        "equal",
        "proportional",
    }

    def __init__(self, seed: int = 0):
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")

        self.seed = seed

    @staticmethod
    def _validate_sample_size(sample_size: int) -> None:
        if isinstance(sample_size, bool) or not isinstance(sample_size, int):
            raise TypeError("sample_size must be an integer")

        if sample_size < 0:
            raise ValueError("sample_size cannot be negative")

    @staticmethod
    def _validate_sources(
        sources: Mapping[str, RecordSource],
    ) -> List[str]:
        if not isinstance(sources, Mapping):
            raise TypeError("sources must be a mapping")

        if not sources:
            raise ValueError("at least one source is required")

        shard_ids = sorted(sources)

        for shard_id in shard_ids:
            if not isinstance(shard_id, str) or not shard_id:
                raise ValueError("shard IDs must be nonempty strings")

            source = sources[shard_id]

            if not callable(source) and not hasattr(source, "__iter__"):
                raise TypeError(
                    f"Source for {shard_id} must be iterable or callable"
                )

        return shard_ids

    @staticmethod
    def _validate_source_counts(
        source_counts: Mapping[str, int],
        shard_ids: List[str],
    ) -> Dict[str, int]:
        if not isinstance(source_counts, Mapping):
            raise TypeError("source_counts must be a mapping")

        if set(source_counts) != set(shard_ids):
            raise ValueError(
                "source_counts must contain exactly the supplied shard IDs"
            )

        validated = {}

        for shard_id in shard_ids:
            count = source_counts[shard_id]

            if isinstance(count, bool) or not isinstance(count, int):
                raise TypeError(
                    f"Record count for {shard_id} must be an integer"
                )

            if count < 0:
                raise ValueError(
                    f"Record count for {shard_id} cannot be negative"
                )

            validated[shard_id] = count

        return validated

    @staticmethod
    def _open_source(source: RecordSource) -> Iterable[int]:
        return source() if callable(source) else source

    @staticmethod
    def _validate_record_id(record_id, shard_id: str) -> int:
        if isinstance(record_id, bool) or not isinstance(record_id, int):
            raise TypeError(
                f"Invalid record ID in {shard_id}: expected integer"
            )

        if record_id <= 0:
            raise ValueError(
                f"Invalid record ID in {shard_id}: IDs must be positive"
            )

        return record_id

    def _shard_rng(self, shard_id: str) -> random.Random:
        material = f"{self.seed}\0{shard_id}".encode("utf-8")
        digest = hashlib.sha256(material).digest()
        shard_seed = int.from_bytes(digest[:8], "big")

        return random.Random(shard_seed)

    @staticmethod
    def _allocate_equal(
        sample_size: int,
        shard_ids: List[str],
        source_counts: Dict[str, int],
    ) -> Dict[str, int]:
        """Allocate evenly, redistributing unused capacity."""

        total = sum(source_counts.values())
        target = min(sample_size, total)

        allocations = {
            shard_id: 0
            for shard_id in shard_ids
        }

        remaining = target
        active = [
            shard_id
            for shard_id in shard_ids
            if source_counts[shard_id] > 0
        ]

        while remaining > 0 and active:
            base, extra = divmod(remaining, len(active))
            distributed = 0
            next_active = []

            for position, shard_id in enumerate(active):
                desired = base + (1 if position < extra else 0)
                available = (
                    source_counts[shard_id] - allocations[shard_id]
                )
                assigned = min(desired, available)

                allocations[shard_id] += assigned
                distributed += assigned

                if allocations[shard_id] < source_counts[shard_id]:
                    next_active.append(shard_id)

            if distributed == 0:
                break

            remaining -= distributed
            active = next_active

        return allocations

    @staticmethod
    def _allocate_proportional(
        sample_size: int,
        shard_ids: List[str],
        source_counts: Dict[str, int],
    ) -> Dict[str, int]:
        """Allocate using proportional quotas and largest remainders."""

        total = sum(source_counts.values())
        target = min(sample_size, total)

        if total == 0 or target == 0:
            return {shard_id: 0 for shard_id in shard_ids}

        quotas = {}
        remainders = {}

        allocated = 0

        for shard_id in shard_ids:
            numerator = target * source_counts[shard_id]
            quota, remainder = divmod(numerator, total)

            quotas[shard_id] = quota
            remainders[shard_id] = remainder
            allocated += quota

        remaining = target - allocated

        ranked = sorted(
            shard_ids,
            key=lambda shard_id: (
                -remainders[shard_id],
                shard_id,
            ),
        )

        for shard_id in ranked[:remaining]:
            quotas[shard_id] += 1

        return quotas

    def _reservoir(
        self,
        shard_id: str,
        source: RecordSource,
        capacity: int,
        rng: random.Random,
    ) -> Tuple[List[Tuple[str, int]], int]:
        """Perform reservoir sampling on one streaming source."""

        reservoir = []
        seen = 0

        for raw_id in self._open_source(source):
            record_id = self._validate_record_id(raw_id, shard_id)
            seen += 1

            if capacity == 0:
                continue

            item = (shard_id, record_id)

            if len(reservoir) < capacity:
                reservoir.append(item)
                continue

            position = rng.randrange(seen)

            if position < capacity:
                reservoir[position] = item

        return reservoir, seen

    def sample(
        self,
        sources: Mapping[str, RecordSource],
        sample_size: int,
        strategy: str = "uniform",
        source_counts: Optional[Mapping[str, int]] = None,
    ) -> DatasetSample:
        """
        Sample record IDs from streaming shard sources.

        Args:
            sources:
                Mapping of shard IDs to iterables or iterator factories.

            sample_size:
                Requested total number of records.

            strategy:
                uniform, equal, or proportional.

            source_counts:
                Required for equal and proportional strategies.
                Must match the actual number of records in each source.

        Returns:
            DatasetSample containing selected IDs and reproducibility
            metadata.
        """

        self._validate_sample_size(sample_size)

        if strategy not in self.STRATEGIES:
            raise ValueError(
                f"Unknown strategy {strategy!r}; "
                f"expected one of {sorted(self.STRATEGIES)}"
            )

        shard_ids = self._validate_sources(sources)

        if strategy == "uniform":
            rng = random.Random(self.seed)
            reservoir = []
            total_seen = 0
            observed_counts = {
                shard_id: 0
                for shard_id in shard_ids
            }

            for shard_id in shard_ids:
                for raw_id in self._open_source(sources[shard_id]):
                    record_id = self._validate_record_id(
                        raw_id,
                        shard_id,
                    )

                    total_seen += 1
                    observed_counts[shard_id] += 1

                    if sample_size == 0:
                        continue

                    item = (shard_id, record_id)

                    if len(reservoir) < sample_size:
                        reservoir.append(item)
                        continue

                    position = rng.randrange(total_seen)

                    if position < sample_size:
                        reservoir[position] = item

            return self._build_result(
                records=reservoir,
                requested_size=sample_size,
                strategy=strategy,
                total_seen=total_seen,
                source_counts=observed_counts,
            )

        if source_counts is None:
            raise ValueError(
                f"source_counts is required for {strategy} sampling"
            )

        counts = self._validate_source_counts(
            source_counts,
            shard_ids,
        )

        if strategy == "equal":
            allocations = self._allocate_equal(
                sample_size,
                shard_ids,
                counts,
            )
        else:
            allocations = self._allocate_proportional(
                sample_size,
                shard_ids,
                counts,
            )

        records = []
        observed_counts = {}

        for shard_id in shard_ids:
            selected, seen = self._reservoir(
                shard_id=shard_id,
                source=sources[shard_id],
                capacity=allocations[shard_id],
                rng=self._shard_rng(shard_id),
            )

            observed_counts[shard_id] = seen

            if seen != counts[shard_id]:
                raise RuntimeError(
                    f"Source count mismatch for {shard_id}: "
                    f"expected {counts[shard_id]}, observed {seen}"
                )

            records.extend(selected)

        return self._build_result(
            records=records,
            requested_size=sample_size,
            strategy=strategy,
            total_seen=sum(observed_counts.values()),
            source_counts=observed_counts,
        )

    def _build_result(
        self,
        records: List[Tuple[str, int]],
        requested_size: int,
        strategy: str,
        total_seen: int,
        source_counts: Dict[str, int],
    ) -> DatasetSample:
        sampled_counts = {
            shard_id: 0
            for shard_id in sorted(source_counts)
        }

        for shard_id, _ in records:
            sampled_counts[shard_id] += 1

        return DatasetSample(
            records=list(records),
            requested_size=requested_size,
            actual_size=len(records),
            strategy=strategy,
            seed=self.seed,
            total_records_seen=total_seen,
            source_counts=dict(source_counts),
            sampled_counts=sampled_counts,
        )
