"""Physical dataset sharding infrastructure."""

from retrieval.dataset_shards.catalog import DatasetShardCatalog
from retrieval.dataset_shards.lifecycle import DatasetShardLifecycle
from retrieval.dataset_shards.index_manager import DatasetShardIndexManager
from retrieval.dataset_shards.sampler import DatasetSampler, DatasetSample
from retrieval.dataset_shards.journal import DatasetShardJournal, JournalFrame
from retrieval.dataset_shards.backend import (
    CodebookSource,
    DatasetShardBackend,
    shard_dataset_id,
    shard_root,
)


__all__ = [
    "DatasetShardCatalog",
    "DatasetShardLifecycle",
    "DatasetShardIndexManager",
    "DatasetSampler",
    "DatasetSample",
    "DatasetShardJournal",
    "JournalFrame",
    "CodebookSource",
    "DatasetShardBackend",
    "shard_dataset_id",
    "shard_root",
]
