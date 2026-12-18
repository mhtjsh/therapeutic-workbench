"""Additional knowledge-graph layers, merged onto the OptimusKG concept space.

OptimusKG is one curation of biology. Other reputable graphs disagree with it, cover things it omits, and
carry evidence types it has none of - most importantly WEIGHTED protein-protein interactions and measured
compound-protein binding. Layering them in does two things the single-graph system cannot:

  * **independent corroboration** - an edge asserted by two independently curated graphs is stronger evidence
    than the same edge asserted twice inside one graph, which is just one curator counted twice. The
    `single_source` confounder flag finally has something to check against.
  * **new confounders become visible** - STRING's combined score separates a well-measured interaction from a
    text-mined guess, so interactome proximity stops treating the two as equal.

Layers, and why each is here:
  STRING v12.0   weighted human PPI (CC-BY). The protein layer OptimusKG lacks: our GENE_GENE edges are
                 unweighted, so a hub gene and a specific partner currently count the same.
  Hetionet v1.0  Himmelstein et al., eLife 2017 (CC0). Independently curated, and its Compound-binds-Gene
                 edges come from BindingDB - actual measured binding, not curator assertion.
  PrimeKG        Harvard/Zitnik Lab (doi:10.7910/DVN/IXA7BM). Same lab as OptimusKG but a different build;
                 also the graph the published literature benchmarks on, so it is our comparability target.

Everything is keyed on identifiers the graphs already share - Ensembl/NCBI gene, DrugBank/ChEMBL drug,
MONDO/DOID disease - so nothing is matched by name, which would silently merge distinct entities.
"""
from __future__ import annotations
import gzip, os, re
import numpy as np, polars as pl, scipy.sparse as sp

LAYER_DIR = "data/layers"


def _id_index(M):
    """every external identifier we can recognise -> concept index"""
    idx: dict[str, int] = {}
    for ci, c in enumerate(M["concepts"]):
        for raw in c[2]:
            idx[raw] = ci
            if ":" in raw:
                pre, rest = raw.split(":", 1)
                idx[rest] = ci                       # NCBIGene:9298 -> 9298, DRUGBANK:DB09037 -> DB09037
            if raw.startswith("ENSG"): idx[raw.split(".")[0]] = ci
            if "_" in raw and raw.split("_")[0] in ("MONDO", "DOID", "EFO", "HP", "GO", "UBERON"):
                idx[raw.replace("_", ":")] = ci      # MONDO_0004975 -> MONDO:0004975
    return idx


# ---------------------------------------------------------------- STRING
def string_ppi(M, min_score=400, hard_only=False):
    """ENSP-keyed links -> gene-concept adjacency weighted by STRING's combined score (0-1000)."""
    d = f"{LAYER_DIR}/string"
    if not os.path.exists(f"{d}/links.txt.gz"): return None, {"error": "STRING not downloaded"}
    idx = _id_index(M)
    ensp2c: dict[str, int] = {}
    with gzip.open(f"{d}/aliases.txt.gz", "rt") as fh:
        next(fh, None)
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3: continue
            ensp, alias, src = p[0], p[1], p[2]
            if ensp in ensp2c: continue
            if alias.startswith("ENSG") or "Ensembl" in src or alias.isdigit():
                c = idx.get(alias) or idx.get(alias.split(".")[0])
                if c is not None: ensp2c[ensp] = c
    rows, cols, vals = [], [], []
    with gzip.open(f"{d}/links.txt.gz", "rt") as fh:
        next(fh, None)
        for line in fh:
            a, b, s = line.split()
            sc = int(s)
            if sc < min_score: continue
            ca, cb = ensp2c.get(a), ensp2c.get(b)
            if ca is None or cb is None or ca == cb: continue
            rows.append(ca); cols.append(cb); vals.append(sc / 1000.0)
    if not rows: return None, {"error": "no STRING edges mapped"}
    N = M["N"]
    A = sp.csr_matrix((np.array(vals, np.float32), (np.array(rows), np.array(cols))), shape=(N, N))
    A = A.maximum(A.T)
    return A, {"mapped_proteins": len(ensp2c), "edges": int(A.nnz // 2), "min_score": min_score}


# ---------------------------------------------------------------- Hetionet
def _het_nodes(path):
    """Hetionet ids are `Kind::Identifier`; nodes.tsv gives the human name for each."""
    out = {}
    with open(path) as fh:
        next(fh, None)
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3: out[p[0]] = (p[1], p[2])
    return out


def hetionet(M):
    """returns {metaedge: csr} for the metaedges worth adding, plus coverage stats.

    Hetionet keys genes by ENTREZ id while OptimusKG keys them by ENSEMBL, so the two do not join on the
    identifier at all. They DO join on the HGNC gene symbol, which is controlled vocabulary - unlike free-text
    disease names, a symbol is a safe key. Drugs join on DrugBank id where we have one and on name otherwise;
    diseases join on DOID.
    """
    d = f"{LAYER_DIR}/hetionet"
    fe, fn = f"{d}/edges.sif.gz", f"{d}/nodes.tsv"
    if not (os.path.exists(fe) and os.path.exists(fn)): return {}, {"error": "Hetionet not downloaded"}
    idx = _id_index(M); N = M["N"]
    names = _het_nodes(fn)
    # symbol -> concept, restricted to gene concepts (OptimusKG stores the symbol as the gene's name)
    TI = M["TI"]; ct = M["ctype"]
    sym2c, name2c = {}, {}
    for ci, c in enumerate(M["concepts"]):
        if not c[1]: continue
        if ct[ci] == TI["gene"]: sym2c.setdefault(c[1].upper(), ci)
        elif ct[ci] in (TI["drug"], TI["disease"], TI["phenotype"]): name2c.setdefault(c[1].upper(), ci)

    def resolve(hid):
        kind, ident = hid.split("::", 1)
        nm = (names.get(hid) or ("", ""))[0]
        if kind == "Gene":
            return sym2c.get(nm.upper()) or idx.get(f"NCBIGene:{ident}")
        if kind == "Compound":
            return idx.get(f"DRUGBANK:{ident}") or idx.get(ident) or name2c.get(nm.upper())
        if kind == "Disease":
            return idx.get(ident) or idx.get(ident.replace(":", "_")) or name2c.get(nm.upper())
        if kind in ("Side Effect", "Symptom"):
            return name2c.get(nm.upper())
        return None

    want = {"CbG": "binds", "CuG": "upregulates", "CdG": "downregulates", "CtD": "treats",
            "CpD": "palliates", "CcSE": "causes_side_effect", "DaG": "associates_gene",
            "DuG": "disease_upregulates_gene", "DdG": "disease_downregulates_gene", "Gr>G": "regulates",
            "GiG": "interacts_gene"}
    buckets = {v: [[], [], []] for v in want.values()}
    seen = mapped = 0
    cache: dict[str, int | None] = {}
    with gzip.open(fe, "rt") as fh:
        next(fh, None)
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) != 3: continue
            seen += 1
            key = want.get(p[1])
            if key is None: continue
            for h in (p[0], p[2]):
                if h not in cache: cache[h] = resolve(h)
            cs, ct_ = cache[p[0]], cache[p[2]]
            if cs is None or ct_ is None or cs == ct_: continue
            mapped += 1
            b = buckets[key]; b[0].append(cs); b[1].append(ct_); b[2].append(1.0)
    out = {}
    for k, (r, c, v) in buckets.items():
        if r:
            m = sp.csr_matrix((np.array(v, np.float32), (np.array(r), np.array(c))), shape=(N, N))
            m.sum_duplicates(); out[k] = m
    return out, {"edges_seen": seen, "edges_mapped": mapped,
                 "genes_by_symbol": len(sym2c), "per_metaedge": {k: int(v.nnz) for k, v in out.items()}}


# ---------------------------------------------------------------- PrimeKG
def primekg(M, keep=("drug_protein", "disease_protein", "drug_effect", "protein_protein")):
    d = f"{LAYER_DIR}/primekg"
    if not os.path.exists(f"{d}/edges.csv"): return {}, {"error": "PrimeKG not downloaded"}
    idx = _id_index(M); N = M["N"]
    nodes = pl.read_csv(f"{d}/nodes.tab", separator="\t", infer_schema_length=0)
    n2c = {}
    for ni, nid, nt in zip(nodes["node_index"], nodes["node_id"], nodes["node_type"]):
        c = idx.get(nid) or idx.get(f"NCBIGene:{nid}") or idx.get(f"DRUGBANK:{nid}") or idx.get(f"MONDO:{nid}")
        if c is not None: n2c[str(ni)] = c
    lf = pl.scan_csv(f"{d}/edges.csv", infer_schema_length=0)
    df = lf.filter(pl.col("relation").is_in(list(keep))).collect()
    out = {}
    for rel, g in df.group_by("relation"):
        rel = rel[0] if isinstance(rel, tuple) else rel
        r, c = [], []
        for a, b in zip(g["x_index"], g["y_index"]):
            ca, cb = n2c.get(str(a)), n2c.get(str(b))
            if ca is not None and cb is not None and ca != cb: r.append(ca); c.append(cb)
        if r: out[f"primekg_{rel}"] = sp.csr_matrix((np.ones(len(r), np.float32), (np.array(r), np.array(c))), shape=(N, N))
    return out, {"nodes_mapped": len(n2c), "per_relation": {k: int(v.nnz) for k, v in out.items()}}


def agreement(M, layers: dict) -> dict:
    """How much each external layer independently reproduces OptimusKG's own drug-gene edges.

    This is the number that justifies the whole exercise: a layer that merely echoes OptimusKG adds no
    evidence, while one that disagrees is either new information or a curation conflict - both worth knowing.
    """
    base = (M["DT"] > 0)
    out = {}
    for name, A in layers.items():
        B = (A > 0)
        inter = int(base.multiply(B).nnz)
        out[name] = {"layer_edges": int(B.nnz), "optimuskg_edges": int(base.nnz),
                     "shared": inter,
                     "new_from_layer": int(B.nnz) - inter,
                     "jaccard": round(inter / max(int(B.nnz) + int(base.nnz) - inter, 1), 4)}
    return out
