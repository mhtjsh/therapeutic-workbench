"""Independent correctness check: template Cypher results == answers recomputed from raw parquet (no Neo4j)."""
import sys, random
sys.path.insert(0, "src")
import polars as pl
from trag.graph import Graph
from trag.templates import T, PK_RELS
D = "data/optimuskg"
g = Graph(); random.seed(7)
drug = pl.read_parquet(f"{D}/nodes/drug.parquet").select("id", pl.col("properties").struct.field("name").alias("name"))
gene = pl.read_parquet(f"{D}/nodes/gene.parquet").select("id", pl.col("properties").struct.field("name").alias("name"), pl.col("properties").struct.field("symbol").alias("sym"))
dis = pl.read_parquet(f"{D}/nodes/disease.parquet").select("id", pl.col("properties").struct.field("name").alias("name"))
phe = pl.read_parquet(f"{D}/nodes/phenotype.parquet").select("id", pl.col("properties").struct.field("name").alias("name"))
dg = pl.read_parquet(f"{D}/edges/drug_gene.parquet").select("from", "to", "relation")
dd = pl.read_parquet(f"{D}/edges/drug_disease.parquet").select("from", "to", "relation")
dp = pl.read_parquet(f"{D}/edges/drug_phenotype.parquet").select("from", "to", "relation")
dsg = pl.read_parquet(f"{D}/edges/disease_gene.parquet").select("from", "to", "properties").with_columns(pl.col("properties").struct.field("evidence_score").alias("s")).drop("properties")
pd_rels = sorted(set(dg["relation"].unique()) - set(PK_RELS))
ok = bad = 0
def check(tag, got, exp):
    global ok, bad
    if got == exp: ok += 1
    else:
        bad += 1; print("MISMATCH", tag, "only_cypher:", sorted(got - exp)[:5], "only_parquet:", sorted(exp - got)[:5])
BIG = 100000
named = drug.filter(pl.col("name").is_not_null())
with_t = set(dg["from"]); with_i = set(dd["from"]); with_a = set(dp.filter(pl.col("relation") == "ADVERSE_DRUG_REACTION")["from"])
for name, pool in (("targets", with_t), ("indications", with_i), ("adr", with_a)):
    ids = random.sample(sorted(pool & set(named["id"])), 25)
    for i in ids:
        nm = named.filter(pl.col("id") == i)["name"][0]
        if name == "targets":
            rows = g.run(T["drug_targets"].cypher, {"ids": [i], "rels": pd_rels, "limit": BIG})
            exp = set(dg.filter((pl.col("from") == i) & pl.col("relation").is_in(pd_rels)).join(gene, left_on="to", right_on="id")["sym"].drop_nulls())
            check(f"drug_targets {nm}", {r["gene"] for r in rows}, exp)
        elif name == "indications":
            rows = g.run(T["drug_indications"].cypher, {"ids": [i], "rels": ["INDICATION", "OFF_LABEL_USE"], "limit": BIG})
            exp = set(dd.filter((pl.col("from") == i) & pl.col("relation").is_in(["INDICATION", "OFF_LABEL_USE"])).join(dis, left_on="to", right_on="id")["name"].drop_nulls())
            check(f"drug_indications {nm}", {r["disease"] for r in rows}, exp)
        else:
            rows = g.run(T["drug_side_effects"].cypher, {"ids": [i], "limit": BIG})
            exp = set(dp.filter((pl.col("from") == i) & (pl.col("relation") == "ADVERSE_DRUG_REACTION")).join(phe, left_on="to", right_on="id")["name"].drop_nulls())
            check(f"drug_side_effects {nm}", {r["phenotype"] for r in rows}, exp)
# disease genes: top-20 by score must equal parquet top-20 (ties tolerated by score comparison)
for i in random.sample(sorted(set(dsg["from"]) & set(dis["id"])), 15):
    rows = g.run(T["disease_genes"].cypher, {"ids": [i], "limit": 20})
    exp = dsg.filter(pl.col("from") == i).join(gene, left_on="to", right_on="id").filter(pl.col("sym").is_not_null()).sort("s", descending=True).head(20)
    got_s = [round(r["score"], 6) for r in rows]; exp_s = [round(x, 6) for x in exp["s"].to_list()]
    check(f"disease_genes {i}", set(map(str, got_s)), set(map(str, exp_s)))
print(f"verified {ok+bad} checks: {ok} exact matches, {bad} mismatches")
