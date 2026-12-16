import sqlite3
import threading

from _helpers import require
from graph.numpy_graph import NumpyGraph


class _DB:
    def __init__(self):
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        # Same column types as db/schema.py (TEXT affinity for source/target).
        self.conn.execute(
            "CREATE TABLE graph (id INTEGER PRIMARY KEY AUTOINCREMENT, memory_id INTEGER NOT NULL,"
            " source TEXT NOT NULL, relation TEXT NOT NULL, target TEXT NOT NULL,"
            " weight REAL DEFAULT 1.0, created_at TEXT)"
        )


def test_build_from_sqlite_uses_integer_entity_ids():
    db = _DB()
    for mem_id, (s, t) in enumerate([(1, 2), (2, 3), (3, 4)], start=10):
        db.conn.execute(
            "INSERT INTO graph (memory_id,source,relation,target,weight,created_at) VALUES (?,?,?,?,?,?)",
            (mem_id, s, "rel", t, 1.0, "x"),
        )
    db.conn.commit()

    graph = NumpyGraph(db)

    require(graph.entities == [1, 2, 3, 4], f"entities should be ints: {graph.entities}")
    require(set(graph.neighbors(1, depth=2)) == {2, 3}, "neighbors resolve after build()")
    require(sorted(graph.get_memory_ids_for_entity(2)) == [10, 11], "memory ids resolve after build()")
    require(sorted(graph.multi_hop_search([1, 4], depth=1)) == [10, 11, 12], "multi-hop resolves after build()")
