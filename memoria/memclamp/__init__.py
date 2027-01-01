"""memclamp: the memory clamp that keeps long ingestion / consolidation runs from exhausting RAM.

Extracted from the dataset-shard code (a ``MemAvailable`` reserve gate plus ``gc`` +
``malloc_trim`` after heavy steps) into a standalone, configurable, pluggable subsystem.

* **Defaults reproduce the original behaviour exactly** (strategy ``meminfo``, 4096 MiB
  reserve, ``raise`` when low, trim after release).
* Everything is configurable through ``MEMCLAMP_*`` settings (and the legacy
  ``DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB`` name).
* Strategies are pluggable: an adapter with its own merge-and-flush policy registers a
  strategy (``register_strategy``) or opts out with ``external`` / ``none`` and
  ``MEMCLAMP_ADAPTER_OVERRIDES = ["myadapter=external"]`` -- the clamp then never interferes.

Pure standard library; importing it never imports ``cache.config``.
"""
from .clamp import (ClampLowMemory, ClampUnreadable, MemoryClamp, get_clamp, release, reserve_mib,
                    reset_clamps, status)
from .policy import ClampPolicy, policy_from_settings
from .sources import cgroup_limits_mib, meminfo_mib, process_rss_mib
from .strategies import (Strategy, build_strategy, register_strategy, registered_strategies,
                         unregister_strategy)

__all__ = [
    "MemoryClamp", "ClampPolicy", "ClampLowMemory", "ClampUnreadable", "Strategy",
    "get_clamp", "release", "reserve_mib", "status", "reset_clamps", "policy_from_settings",
    "register_strategy", "unregister_strategy", "registered_strategies", "build_strategy",
    "meminfo_mib", "cgroup_limits_mib", "process_rss_mib",
]
