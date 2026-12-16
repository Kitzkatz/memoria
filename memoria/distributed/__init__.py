"""distributed: spread embedding over several computers.

Embedding is the bottleneck of mass ingestion (a CPU does ~100-130 passages/s), and it is
embarrassingly parallel.  This subsystem lets other machines on your network do part of it:

    ingestion process (coordinator)                     other computers
    ----------------------------------                  ------------------------------
    MassIngestor (bulk ingestion)                         python -m distributed worker \\
      -> DistributedEmbedder.embed_many_array(texts)         --coordinator http://host:5200
           splits into chunks -> work queue  <--- lease ---  embeds a chunk with ITS embedder
           reassembles vectors in order      <-- result ---  returns float32 vectors

* **Nothing else changes**: the pipeline still sees one embedder returning one matrix in source
  order, so checkpoints, the journal, SQLite, FAISS and the shard lifecycle behave exactly as before.
  Only the machine running the coordinator touches the database.
* **Pull-based**: workers dial out to the coordinator (works through NAT/firewalls; add or remove
  workers at any time). Chunks are leased with a deadline and retried if a worker dies.
* **Safe by construction**: a worker must reproduce the coordinator's probe vectors (same model,
  same numerics) before it is given work; results are checksummed and shape-checked; the local
  embedder can always cover for missing or failing workers.
* **Opt-in**: ``DIST_ENABLED`` (default false). Pure standard library + numpy.

Trust model: shared-secret bearer token over plain HTTP. Use it on a trusted LAN/VPN or through an
SSH tunnel; a non-loopback bind is refused without a token.
"""
from .attach import DistributedHandle, attach_distributed, maybe_attach
from .coordinator import Coordinator, CoordinatorServer, DistributedError, DistributedStalled
from .embedder import DistributedEmbedder
from .protocol import PROTOCOL_VERSION, ProtocolError, decode_vectors, encode_vectors
from .worker import RemoteWorker

__all__ = [
    "Coordinator", "CoordinatorServer", "DistributedEmbedder", "RemoteWorker",
    "DistributedError", "DistributedStalled", "ProtocolError", "PROTOCOL_VERSION",
    "encode_vectors", "decode_vectors", "attach_distributed", "maybe_attach", "DistributedHandle",
]
