"""Read-only Neo4j access + Cypher validation (used for templates AND the LLM-written fallback)."""
import re
from neo4j import GraphDatabase, READ_ACCESS
from . import config

WRITE_RE = re.compile(r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|FOREACH|LOAD\s+CSV|CALL\s+(?!db\.index\.fulltext\.queryNodes)|GRANT|DENY|REVOKE|START|STOP|TERMINATE)\b", re.I)

class CypherRejected(Exception): pass

class Graph:
    def __init__(self):
        self.driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))
        with self.driver.session(default_access_mode=READ_ACCESS) as s:
            self.labels = {r[0] for r in s.run("CALL db.labels()")}
            self.rel_types = {r[0] for r in s.run("CALL db.relationshipTypes()")}

    def close(self): self.driver.close()

    def validate(self, cypher: str, params: dict | None = None) -> str:
        """Static checks + server-side EXPLAIN. Returns cleaned cypher or raises CypherRejected."""
        c = cypher.strip().rstrip(";")
        c_nostr = re.sub(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"", "''", c)
        if WRITE_RE.search(c_nostr): raise CypherRejected("write/admin clause not allowed")
        if ";" in c_nostr: raise CypherRejected("multiple statements")
        if not re.search(r"\bRETURN\b", c_nostr, re.I): raise CypherRejected("no RETURN")
        if not re.search(r"\bLIMIT\b", c_nostr, re.I): raise CypherRejected("LIMIT required")
        for l in re.findall(r"\(\s*\w*\s*:\s*([A-Za-z_]\w*)", c_nostr):
            if l not in self.labels: raise CypherRejected(f"unknown label {l}")
        for grp in re.findall(r"\[\s*\w*\s*:\s*([A-Z_|:\s]+?)\s*(?:\*|\{|\])", c_nostr):
            for t in re.split(r"[|:\s]+", grp):
                if t and t not in self.rel_types: raise CypherRejected(f"unknown relationship type {t}")
        try:
            with self.driver.session(default_access_mode=READ_ACCESS) as s: s.run("EXPLAIN " + c, params or {}).consume()
        except Exception as e:
            raise CypherRejected(f"EXPLAIN failed: {getattr(e,'message',str(e))[:300]}")
        return c

    def run(self, cypher: str, params: dict | None = None, timeout: float = config.QUERY_TIMEOUT_S) -> list[dict]:
        c = self.validate(cypher, params or {"limit": 50, "ids": [], "ids2": [], "rels": []})
        with self.driver.session(default_access_mode=READ_ACCESS) as s:
            return [r.data() for r in s.run(c, params or {}, timeout=timeout)][: config.MAX_ROWS * 5]
