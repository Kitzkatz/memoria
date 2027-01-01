# Memoria Hub

The Hub (`hub/`) is the operational control center for adapters, mass ingestion, diagnostics, results, configuration, and system status.

**The Hub does not reimplement benchmark adapters.** It builds commands from the adapter registry and executes the adapter as a subprocess. The CLI adapter implementation remains the source of behavior.

## Start

```bash
python -m hub serve
# default: http://127.0.0.1:5100
```

Equivalent installed entry point:

```bash
memoria-hub serve
```

## CLI commands

```bash
python -m hub list -v
python -m hub detect /path/to/dataset
python -m hub run longmemeval --set dataset=/data/longmemeval.json --dry-run
python -m hub export longmemeval --set dataset=/data/longmemeval.json --shell bash
python -m hub config show --changed
python -m hub config profiles
python -m hub results list
python -m hub results show result.json
python -m hub results compare old.json new.json
python -m hub doctor
python -m hub clamp
```

Adapter names and accepted `--set` fields are defined in `hub/registry.py`; use `python -m hub list -v` for the current registry.

## GUI areas

- **Run:** choose an adapter, browse/select its dataset input, inspect command preview and preflight errors, export a script, and save presets.
- **Jobs:** monitor subprocess progress and logs, inspect throughput/RSS information where available, cancel a run, and rerun it.
- **Results:** inspect result summaries and compare metrics across result files.
- **Settings:** inspect effective settings and their source; per-run overrides are passed to the subprocess environment rather than silently rewriting `config.toml`.
- **Profiles:** inspect available profiles and their differences from defaults.
- **Resources:** inspect MemClamp status and performance estimates.
- **Distributed:** inspect coordinator/worker state and access worker/self-test launch helpers where enabled.
- **System:** inspect dependencies and machine resources.

Exact panels depend on the current UI implementation and active adapter instrumentation.

## Running an adapter

Dry-run first:

```bash
python -m hub run ADAPTER_ID --set FIELD=VALUE --dry-run
```

Then execute:

```bash
python -m hub run ADAPTER_ID --set FIELD=VALUE
```

Repeat `--set` for multiple fields. Use `--profile NAME` to select profiles, `--no-profile` to disable profiles, and `--override SETTING=VALUE` for per-run settings overrides.

Export a shell script:

```bash
python -m hub export ADAPTER_ID --set FIELD=VALUE --shell bash > run_adapter.sh
```

## Results comparison

```bash
python -m hub results compare baseline.json candidate.json
```

The comparison command returns a nonzero exit code when a metric regression is detected according to its comparison logic and tolerance. Review metric definitions before treating every numeric change as a regression.

## Security

The Hub is loopback-only by default. Non-loopback operation requires a token of at least 16 characters
(`--token` or `MEMORIA_HUB_TOKEN`), sent in `X-Hub-Token`; the page asks for it and it is never put in a URL.
It reads files only inside the Memoria folder unless you add others with `--root` or `MEMORIA_HUB_ROOTS`, for example
`python -m hub serve --root ~/datasets --root ~/projects`. Listing any root replaces the default, so add the Memoria
folder too if you want its bundled tests and datasets. The server includes Host-header allow-listing, `X-Hub-Request` on mutating requests, no permissive CORS, a strict Content Security Policy, file browsing constrained to configured roots (`--root` / `MEMORIA_HUB_ROOTS`), and command execution restricted to registered adapter specifications.

Do not expose the Hub directly to the public internet. Use a trusted network and authenticated reverse proxy/VPN if remote access is needed. Review the current server implementation before changing bind/security settings.

## Adding an adapter

Add an `AdapterSpec` to `hub/registry.py`, including accepted fields, dataset hints, command builder, and result patterns. Registry tests check that declared flags remain connected to the real CLI. Keep adapter logic in its own module; the Hub should remain an orchestration layer.
