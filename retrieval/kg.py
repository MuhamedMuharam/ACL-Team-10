"""Neo4j connection for the Milestone 2 graph.

Credentials: environment variables NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD (optional NEO4J_DATABASE) win;
otherwise milestone2/config.txt (URI, USERNAME, PASSWORD, optional DATABASE) is read.
"""
import os
import time

from neo4j import GraphDatabase

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(REPO, "milestone2", "config.txt")


def read_config(path=CONFIG):
    cfg = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.strip().split("=", 1)
                cfg[k.strip().upper()] = v.strip()
    for k in ["URI", "USERNAME", "PASSWORD", "DATABASE"]:
        if os.environ.get(f"NEO4J_{k}"):
            cfg[k] = os.environ[f"NEO4J_{k}"]
    missing = [k for k in ["URI", "USERNAME", "PASSWORD"] if not cfg.get(k)]
    if missing:
        raise RuntimeError(f"Neo4j credentials missing: {missing}. Set NEO4J_* env vars or fill {path}.")
    return cfg


class KG:
    def __init__(self, cfg=None):
        self.cfg = cfg or read_config()
        self.driver = GraphDatabase.driver(self.cfg["URI"], auth=(self.cfg["USERNAME"], self.cfg["PASSWORD"]))
        self.database = self.cfg.get("DATABASE") or None

    def run(self, cypher, params=None):
        """Run a read query; returns (rows as list of dicts, column names, milliseconds)."""
        t0 = time.perf_counter()
        with self.driver.session(database=self.database) as s:
            res = s.run(cypher, params or {})
            keys = list(res.keys())
            rows = [r.data() for r in res]
        return rows, keys, (time.perf_counter() - t0) * 1000

    def run_graph(self, cypher, params=None):
        """Run a query that returns paths/nodes/relationships; returns (nodes, edges) as plain dicts."""
        nodes, edges = {}, {}
        with self.driver.session(database=self.database) as s:
            res = s.run(cypher, params or {})
            g = res.graph()
            for n in g.nodes:
                nodes[n.element_id] = {"id": n.element_id, "label": next(iter(n.labels)), "props": dict(n)}
            for r in g.relationships:
                edges[r.element_id] = {"id": r.element_id, "type": r.type, "start": r.start_node.element_id,
                                       "end": r.end_node.element_id, "props": dict(r)}
        return list(nodes.values()), list(edges.values())

    def close(self):
        self.driver.close()
