"""OptimusKG parquet -> int-indexed heterogeneous graph for TxGNN-style training.

Entities are *merged* the same way the RAG linker merges them: nodes with the same (type, normalised name) become one
"concept" (MONDO/EFO/DOID duplicates for diseases; ChEMBL/DrugBank/RxNorm duplicates for drugs). Concepts are the
unit of supervision and of ranking, so a drug indicated under one ID is not 'repurposed' under its twin ID.
"""
from __future__ import annotations
import glob, os, re, json
import numpy as np, polars as pl, torch

D = "data/optimuskg"
TYPES = ["anatomy", "biological_process", "cellular_component", "disease", "drug", "exposure", "gene",
         "molecular_function", "pathway", "phenotype"]

def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", (s or "").lower())).strip()

def build(seed=0, max_dg_per_disease=200, dg_min=0.3, max_ag_per_anatomy=2000):
    nodes, name_of = {}, {}
    for t in TYPES:
        df = pl.read_parquet(f"{D}/nodes/{t}.parquet", columns=["id", "properties"])
        nm = df["properties"].struct.field("symbol" if t == "gene" else "name") if t == "gene" else df["properties"].struct.field("name")
        nodes[t] = pl.DataFrame({"id": df["id"], "name": nm})
    # ---- concept merge
    concept_of, concepts = {}, []          # id -> concept idx ; concepts: (type, name, [ids])
    key2c = {}
    for t in TYPES:
        for id_, name in nodes[t].iter_rows():
            n = norm(name)
            k = (t, n) if (n and t in ("drug", "disease", "gene", "phenotype")) else (t, id_)
            if k not in key2c: key2c[k] = len(concepts); concepts.append([t, name or id_, [], False])
            concepts[key2c[k]][2].append(id_); concept_of[id_] = key2c[k]
            if name: concepts[key2c[k]][3] = True
    N = len(concepts)
    ctype = np.array([TYPES.index(c[0]) for c in concepts], dtype=np.int64)
    # ---- edges
    rels = {}       # (srcT, relation, dstT) -> (src[], dst[], weight[])
    def add(sT, rel, dT, s, d, w=None):
        k = (sT, rel, dT); a = rels.setdefault(k, ([], [], []))
        a[0].extend(s); a[1].extend(d); a[2].extend(w if w is not None else [1.0] * len(s))
    for f in sorted(glob.glob(f"{D}/edges/*.parquet")):
        b = os.path.basename(f)[:-8]
        s_t = next(t for t in sorted(TYPES, key=len, reverse=True) if b.startswith(t + "_")); d_t = b[len(s_t) + 1:]
        df = pl.read_parquet(f, columns=["from", "to", "relation", "properties"])
        if b == "disease_gene":
            df = df.with_columns(pl.col("properties").struct.field("evidence_score").alias("w")).filter(pl.col("w") >= dg_min)
            df = df.sort("w", descending=True).with_columns(pl.col("from").cum_count().over("from").alias("r")).filter(pl.col("r") < max_dg_per_disease)
        elif b == "anatomy_gene":
            df = df.filter(pl.col("relation") == "EXPRESSION_PRESENT").with_columns(pl.lit(1.0).alias("w"))
            df = df.with_columns(pl.col("from").cum_count().over("from").alias("r")).filter(pl.col("r") < max_ag_per_anatomy)
        else:
            df = df.with_columns(pl.lit(1.0).alias("w"))
        for rel, g in df.group_by("relation"):
            rel = rel[0]
            s = [concept_of[x] for x in g["from"]]; d = [concept_of[x] for x in g["to"]]
            add(s_t, rel, d_t, s, d, g["w"].to_list())
    named = np.array([c[3] for c in concepts])
    out = {"ctype": ctype, "named": named, "N": N, "concepts": concepts, "types": TYPES, "rels": {}}
    for k, (s, d, w) in rels.items():
        s = np.array(s); d = np.array(d); w = np.array(w, dtype=np.float32)
        key = np.unique(np.stack([s, d], 1), axis=0, return_index=True)[1]   # de-duplicate (merged concepts collapse parallel edges)
        out["rels"][k] = (s[key], d[key], w[key])
    return out

def drug_disease_labels(g):
    """positives (indication/off-label) and contraindications at concept level, restricted to named drug/disease concepts."""
    pos, neg = set(), set()
    for (sT, rel, dT), (s, d, _) in g["rels"].items():
        if sT == "drug" and dT == "disease":
            tgt = pos if rel in ("INDICATION", "OFF_LABEL_USE") else (neg if rel == "CONTRAINDICATION" else None)
            if tgt is not None: tgt.update(zip(s.tolist(), d.tolist()))
    return pos, neg

if __name__ == "__main__":
    g = build()
    pos, neg = drug_disease_labels(g)
    print("concepts", g["N"], "relations", len(g["rels"]), "edges", sum(len(v[0]) for v in g["rels"].values()))
    print("indication pairs", len(pos), "contraindication pairs", len(neg))
    for k, v in sorted(g["rels"].items(), key=lambda kv: -len(kv[1][0]))[:8]: print(k, len(v[0]))
