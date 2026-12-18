"""Create constraints + indexes (id uniqueness, name lookup, fulltext over names/synonyms)."""
import os, time
from neo4j import GraphDatabase
LABELS = "Anatomy BiologicalProcess CellularComponent Disease Drug Exposure Gene MolecularFunction Pathway Phenotype".split()
drv = GraphDatabase.driver(os.environ["NEO4J_URI"], auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))
for _ in range(60):
    try: drv.verify_connectivity(); break
    except Exception: time.sleep(2)
with drv.session() as s:
    for l in LABELS:
        s.run(f"CREATE CONSTRAINT {l.lower()}_id IF NOT EXISTS FOR (n:{l}) REQUIRE n.id IS UNIQUE").consume()
        s.run(f"CREATE INDEX {l.lower()}_name IF NOT EXISTS FOR (n:{l}) ON (n.name)").consume()
    s.run("CREATE FULLTEXT INDEX entity_names IF NOT EXISTS FOR (n:Drug|Gene|Disease|Phenotype|Pathway|Anatomy|BiologicalProcess|CellularComponent|MolecularFunction|Exposure) "
          "ON EACH [n.name, n.synonyms, n.trade_names, n.full_name]").consume()
    s.run("CALL db.awaitIndexes(600)").consume()
    for r in s.run("SHOW INDEXES YIELD name,state,type WHERE type<>'LOOKUP' RETURN name,state,type ORDER BY name"):
        print(r["name"], r["type"], r["state"])
    print(s.run("MATCH (n) RETURN count(n) AS n").single()["n"], "nodes;", s.run("MATCH ()-[r]->() RETURN count(r) AS n").single()["n"], "rels")
