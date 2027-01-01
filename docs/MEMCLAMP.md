# MemClamp

MemClamp is a configurable memory-policy subsystem in `memclamp/`. It provides a common interface for checking available memory, enforcing reserves, optionally waiting for memory to become available, and running release hooks after heavy operations.

It is a policy/gating component, not a background memory daemon or general-purpose process scheduler.

## Main components

| Module | Responsibility |
|---|---|
| `policy.py` | Validated policy assembled from settings |
| `sources.py` | Linux `/proc` and cgroup memory readers |
| `strategies.py` | Built-in and registered strategies |
| `clamp.py` | `MemoryClamp`, checks, waits, release, and status |

## Built-in strategies

| Strategy | Meaning |
|---|---|
| `meminfo` | Uses system `MemAvailable` from `/proc/meminfo` |
| `cgroup` | Uses the minimum of host `MemAvailable` and cgroup limit minus usage when readable |
| `rss` | Uses configured process RSS cap minus current process RSS |
| `none` | Passive; no gating or release trimming |
| `external` | Passive; adapter owns its memory policy |

The current cgroup reader checks configured cgroup v2/v1 root paths. Environments with nested cgroups or nonstandard mount layouts should verify that these root files represent the process's effective memory limit before relying on this strategy.

## Low-memory behavior

With `MEMCLAMP_ON_LOW = "raise"`, a caller invoking `ensure()` receives `ClampLowMemory` when measured available memory is below the reserve. If the strategy cannot report memory and a positive reserve is required, `ClampUnreadable` is raised.

With `MEMCLAMP_ON_LOW = "wait"`, `measure()` waits in polling intervals up to the configured wait duration. If the reserve is still not met, `ensure()` raises. The caller can then free memory and resume as appropriate.

`checkpoint()` is a per-batch gate. It is a no-op unless `MEMCLAMP_BATCH_RESERVE_MIB` is positive and the clamp is active.

## Release behavior

`release()` calls the strategy's `on_release()` hook. If trimming is enabled, it also attempts `gc.collect()` and Linux `malloc_trim(0)` through libc. `malloc_trim` is best-effort; success does not guarantee that all process memory is returned to the operating system.

## Per-adapter overrides

```toml
MEMCLAMP_ADAPTER_OVERRIDES = [
  "dataset_shards=external",
  "myadapter=external"
]
```

This prevents MemClamp from applying its own reserve gate and release trimming for those adapter names.

## Custom strategy

A custom strategy subclasses `memclamp.Strategy` and returns available memory in MiB. Return `None` if unavailable and positive infinity if unconstrained.

```python
import memclamp

class MyBudget(memclamp.Strategy):
    name = "my_budget"

    def available_mib(self):
        return my_resource_manager.remaining_mib()

    def on_release(self):
        my_resource_manager.flush()

memclamp.register_strategy("my_budget", lambda policy=None: MyBudget())
```

Then select it through `MEMCLAMP_STRATEGY` or an adapter override.

## Inspect status

```bash
python -m hub clamp
python -m hub clamp --json
```

## Important limitations

- Built-in readers are Linux-oriented.
- `rss` is a process budget, not system-wide free memory.
- `meminfo` measures system availability, not a per-process allocation guarantee.
- `cgroup` should be validated against the deployment's cgroup mount/path layout.
- `cgroup` usage includes reclaimable page cache, so it errs on the low side after heavy file I/O.
- Memory checks are snapshots; other processes can allocate memory immediately afterward.
- A gate reduces risk but cannot guarantee that an operation will never encounter OOM.
