# Distributed embedding

The `distributed/` package distributes embedding computation across worker processes or machines. It is opt-in and sits behind the embedder interface.

## Design

```text
Memoria process / coordinator
  ingestion pipeline
       |
  DistributedEmbedder
       |
  task queue + leases  <------ worker polls / leases a task
       |                         |
       |                         v
       |                    local embedder
       |                         |
       <------ checked vectors --+
       |
  restore original input order
       |
  normal persistence / FAISS / checkpoints
```

The coordinator remains the owner of the Memoria process and persistence pipeline. Remote workers compute embeddings; they do not directly write to the coordinator's SQLite database or FAISS index.

## Properties

- Workers register with a coordinator and report embedding capability.
- An embedding probe rejects workers whose probe vectors do not match the coordinator's expected vectors.
- Work is divided into chunks and leased to workers.
- Leases can be extended by heartbeats, subject to a maximum hold.
- Failed or expired tasks can be retried up to the configured attempt limit.
- Returned vectors are checked for payload shape, checksum, row count, dimension, and finite values.
- Results are reassembled in input order.
- Local embedding can be used as a fallback when configured.
- The coordinator can enforce a minimum number of remote workers.

## Enable the coordinator

```toml
DIST_ENABLED = true
DIST_BIND_HOST = "127.0.0.1"
DIST_BIND_PORT = 5200
DIST_TOKEN = ""
DIST_CHUNK_SIZE = 128
DIST_LEASE_SECONDS = 120
DIST_MAX_ATTEMPTS = 3
DIST_FALLBACK_LOCAL = true
DIST_MIN_WORKERS = 0
```

For a coordinator reachable from another machine, bind to an appropriate interface and configure a long random token:

```toml
DIST_ENABLED = true
DIST_BIND_HOST = "0.0.0.0"
DIST_BIND_PORT = 5200
DIST_TOKEN = "replace-with-a-long-random-secret"
```

A non-loopback bind without a token is refused.

## Start a worker

On each worker machine, install the same Memoria package and ensure the embedding model/backend is compatible with the coordinator:

```bash
python -m distributed worker \
  --coordinator http://COORDINATOR_HOST:5200 \
  --token YOUR_SHARED_SECRET \
  --name worker-01
```

The worker CLI also supports `--embedder settings|hash` (`hash` is for deterministic testing), `--batch-size N`, `--poll-wait SECONDS`, and `--max-idle SECONDS`.

Inspect coordinator state:

```bash
python -m distributed status --url http://COORDINATOR_HOST:5200 --token YOUR_SHARED_SECRET
python -m distributed status --url http://COORDINATOR_HOST:5200 --token YOUR_SHARED_SECRET --json
```

## Self-test

```bash
python -m distributed selftest --workers 3
```

The self-test uses a deterministic hash embedder to verify task assignment, transport, and output ordering. It is a protocol/path test, not a real-model performance benchmark or a multi-host network test.

## Security model

The protocol uses a shared-secret token over HTTP. The token authenticates requests but does not encrypt traffic.

- Use a trusted LAN, VPN, or SSH tunnel.
- Do not expose the coordinator directly to the public internet.
- Use a strong random token for non-loopback operation.
- Requests carrying a browser `Origin` are refused, as are foreign `Host` names when no token is set.
- On a non-loopback coordinator every endpoint, including `/v1/ping`, needs the token.
- The logged worker command does not contain the token. Set it in `MEMORY_DIST_TOKEN` on each worker (`--token` still works).
- Treat worker hosts as trusted compute participants; they receive input text and return vectors.
- Do not send sensitive content to worker machines you do not control.

## Performance considerations

Actual speedup depends on model/backend parity, worker throughput, network latency/bandwidth, chunk and batch size, serialization overhead, coordinator scheduling, and local fallback.

The current protocol serializes vector payloads through JSON/base64. This favors portability and validation over minimum transport overhead.

Distributed embedding does not distribute SQLite writes, FAISS index ownership, corpus storage, or retrieval queries. The coordinator-side persistence path remains centralized.

## Integration points

Distributed attachment goes through `distributed.attach.maybe_attach`. The mass-ingestion CLI (`python -m massingest ingest`, once the memory system is built) calls this hook; it is a no-op unless `DIST_ENABLED` is true. Other workflows must explicitly integrate the hook; do not assume every benchmark adapter uses distributed embedding.

## Troubleshooting

- **Worker rejected:** check token, protocol compatibility, embedding model, vector dimension, and probe parity.
- **No work assigned:** inspect coordinator status, `DIST_MIN_WORKERS`, and worker registration.
- **Tasks repeatedly expire:** review lease duration, worker speed, and network interruptions.
- **No speedup:** measure embedding throughput separately from database and FAISS throughput; network/serialization or coordinator overhead may dominate.
