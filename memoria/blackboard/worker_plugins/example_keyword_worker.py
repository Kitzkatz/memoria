"""Minimal example of a plug-in retrieval worker.

Copy this module, rename it, implement process(), then add its module name to
WORKERS_TO_USE.  The example is not enabled by default.
"""


class ExampleKeywordWorker:
    name = "example_keyword_worker"

    def build_tasks(self, context):
        """Build one task per shard using the stable query-context dictionary."""
        return [{
            "source": self.name,
            "payload": {
                "tokens": list(context.get("tokens") or []),
                "limit": context.get("top_k", 50),
                "shard_id": context.get("shard_id", 0),
                "num_shards": context.get("num_shards", 1),
            },
        }]

    def process(self, payload):
        """Return (memory_id, score) pairs; higher scores rank better."""
        return {
            "source": self.name,
            "candidates": [],
            "count": 0,
        }


WORKER = ExampleKeywordWorker()
