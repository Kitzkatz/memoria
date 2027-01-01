# Tenants and workers (2.0.0)

## What a tenant is

A separate Memoria instance: its own folder, database, indexes, cache, dataset shards and GUI.
The embedding model, other settings and your worker computers are shared.
There is no shared server that serves all tenants.

## Hub

`python -m hub serve` → **Tenants**.

| Button | Effect |
|---|---|
| Create tenant | Makes the folder. The GUI port is chosen for you unless you give one. |
| require an API key | The tenant's GUI refuses requests without the key. The key is shown once. |
| Use | **Run** and **Shards** now act on this tenant (shown in the sidebar). |
| Use no tenant | Back to your default store. |
| Start GUI / Stop GUI / Open GUI | The tenant's own web interface. GUIs stop when the Hub stops. |
| Delete | Removes the tenant **and all of its data**. Asks for the name; refused while its GUI or a job runs. |
| Refresh | Reloads the status. |

To make data searchable in the tenant's GUI: Use → **Run** → Mass ingest → **Store = main** → Start.
Stop the tenant's GUI first: the Hub refuses a main-store ingest while it runs.

## Terminal

```bash
python -m hub tenant create acme --api-key
python -m hub tenant list
python -m hub tenant gui acme                       # Ctrl-C stops it
python -m hub tenant run acme -- python -m massingest ingest --source /data/acme --dataset docs --store main
python -m hub tenant run acme -- memory recall "question"
python -m hub tenant env acme                       # the variables it sets
python -m hub tenant delete acme --confirm acme
```

Give the same `--home` (before the action) if the Hub uses one. Anything run **without** `tenant run`
uses your default store, including the MCP server: start it as `... tenant run acme -- memoria-mcp`.

## Worker computers

Set up as before, in `config.toml` or the environment of the machine that ingests:

```toml
DIST_ENABLED = true
DIST_BIND_HOST = "0.0.0.0"
DIST_BIND_PORT = 5200
DIST_TOKEN = "a long random string"
DIST_MIN_WORKERS = 6      # optional: wait (up to 5 minutes) for this many before starting
```

On each other computer, with the same model:

```bash
python -m distributed worker --coordinator http://HOST:5200 --token THE_TOKEN
```

* Every record goes to **one** worker. Six computers split one index between them; they do not repeat it.
* One ingestion batch is a wave. It is rounded up to `workers × DIST_CHUNK_SIZE` (128), so each gets a chunk.
  Faster computers may take the next free chunk. A chunk is redone only if its worker fails or times out.
* The ingesting computer also embeds unless `DIST_FALLBACK_LOCAL = false`.
* Workers are used by **mass ingestion only**, not by the GUI's store or ingest buttons.
* Tenants share the port and token, so workers need no change. Ingest one tenant at a time, or give a
  tenant its own with `tenant create NAME --dist-port 5201` and start workers for that port.

## Limits

* Separation of data, not of computer accounts: anyone who can read your files can read every tenant.
* Without `--api-key`, any local user who can reach a tenant's port can use it. GUIs listen on 127.0.0.1 only.
* Worker traffic is plain HTTP. Use a trusted network, VPN or SSH tunnel.
