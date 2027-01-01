"""Clamp policy: the validated view of the ``MEMCLAMP_*`` settings."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional

BUILTIN_STRATEGIES = ("meminfo", "cgroup", "rss", "none", "external")
ON_LOW = ("raise", "wait")
LEGACY_RESERVE_MIB = 4096


@dataclass
class ClampPolicy:
    enabled: bool = True
    strategy: str = "meminfo"
    reserve_mib: int = 0                 # 0 -> legacy_reserve_mib
    legacy_reserve_mib: int = LEGACY_RESERVE_MIB
    on_low: str = "raise"
    wait_seconds: int = 900
    poll_seconds: int = 5
    trim_after_release: bool = True
    rss_cap_mib: int = 0
    batch_reserve_mib: int = 0           # per-batch gate for ingestion loops (0 = off)
    adapter_overrides: Dict[str, str] = field(default_factory=dict)

    def validate(self) -> "ClampPolicy":
        if self.on_low not in ON_LOW:
            raise ValueError(f"MEMCLAMP_ON_LOW must be one of {ON_LOW}, got {self.on_low!r}")
        for name in ("reserve_mib", "legacy_reserve_mib", "wait_seconds", "rss_cap_mib", "batch_reserve_mib"):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} cannot be negative")
        if int(self.poll_seconds) < 1:
            raise ValueError("MEMCLAMP_POLL_SECONDS must be at least 1")
        if not str(self.strategy).strip():
            raise ValueError("MEMCLAMP_STRATEGY cannot be empty")
        return self

    @property
    def effective_reserve_mib(self) -> int:
        """The reserve heavy steps must keep free; 0 when the clamp is disabled."""
        if not self.enabled or self.strategy in ("none", "external"):
            return 0
        return int(self.reserve_mib) if int(self.reserve_mib) > 0 else int(self.legacy_reserve_mib)

    def for_adapter(self, adapter: Optional[str]) -> "ClampPolicy":
        """This policy with the per-adapter strategy override (``adapter=strategy``) applied."""
        if adapter and adapter in self.adapter_overrides:
            return replace(self, strategy=self.adapter_overrides[adapter])
        return self

    def as_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["effective_reserve_mib"] = self.effective_reserve_mib
        return d


def parse_overrides(entries) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for entry in entries or []:
        name, sep, strategy = str(entry).partition("=")
        name, strategy = name.strip(), strategy.strip()
        if not sep or not name or not strategy:
            raise ValueError(f"MEMCLAMP_ADAPTER_OVERRIDES entries look like 'adapter=strategy', got {entry!r}")
        out[name] = strategy
    return out


def policy_from_settings(settings: Any) -> ClampPolicy:
    """Build the policy from a settings object (missing attributes fall back to the defaults)."""
    get = lambda name, default: getattr(settings, name, default)  # noqa: E731
    return ClampPolicy(
        enabled=bool(get("MEMCLAMP_ENABLED", True)),
        strategy=str(get("MEMCLAMP_STRATEGY", "meminfo")),
        reserve_mib=int(get("MEMCLAMP_RESERVE_MIB", 0) or 0),
        legacy_reserve_mib=int(get("DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB", LEGACY_RESERVE_MIB) or 0),
        on_low=str(get("MEMCLAMP_ON_LOW", "raise")),
        wait_seconds=int(get("MEMCLAMP_WAIT_SECONDS", 900)),
        poll_seconds=int(get("MEMCLAMP_POLL_SECONDS", 5)),
        trim_after_release=bool(get("MEMCLAMP_TRIM_AFTER_RELEASE", True)),
        rss_cap_mib=int(get("MEMCLAMP_RSS_CAP_MIB", 0) or 0),
        batch_reserve_mib=int(get("MEMCLAMP_BATCH_RESERVE_MIB", 0) or 0),
        adapter_overrides=parse_overrides(get("MEMCLAMP_ADAPTER_OVERRIDES", [])),
    ).validate()
