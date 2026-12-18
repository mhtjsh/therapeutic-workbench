"""Sparse evidence operators over OptimusKG concepts (merged ontology/drug duplicates; same space as TxGNN).

Every factor in the graph becomes an operator so each evidence channel is a few sparse mat-vecs:
  DT   drug x gene   pharmacodynamic targets     DTk  drug x gene  pharmacokinetic (enzyme/transporter/carrier)
  DG   disease x gene association (evidence_score)  GG  gene x gene interactome (row-normalised)
  PG   pathway x gene   BG/MG/CG  GO process/function/component x gene   AG  anatomy x gene (expression present)
  DP   disease x phenotype   PIND/PADR/PCON  drug x phenotype (indication / adverse reaction / contraindication)
  IND  drug x disease indication(+off-label)   CON  drug x disease contraindication
  DDO  disease x disease ontology (parent->child)   XD/XG  exposure x disease / exposure x gene
"""
from __future__ import annotations
import os, pickle
import numpy as np, scipy.sparse as sp
from txgnn.graph_data import build, TYPES

PK = {"ENZYME", "TRANSPORTER", "CARRIER"}
CACHE = "cache/matrices.pkl"


def _m(N, s, d, w=None):
    w = np.ones(len(s), np.float32) if w is None else np.asarray(w, np.float32)
    m = sp.csr_matrix((w, (s, d)), shape=(N, N), dtype=np.float32); m.sum_duplicates(); return m


def build_matrices(force=False):
    if os.path.exists(CACHE) and not force:
        return pickle.load(open(CACHE, "rb"))
    g = build(); N = g["N"]; R = g["rels"]; ct = g["ctype"]; TI = {t: i for i, t in enumerate(TYPES)}
    def pick(sT, dT, rels=None, exclude=()):
        S, D, W = [], [], []
        for (a, r, b), (s, d, w) in R.items():
            if a == sT and b == dT and (rels is None or r in rels) and r not in exclude:
                S.append(s); D.append(d); W.append(w)
        if not S: return _m(N, [], [])
        return _m(N, np.concatenate(S), np.concatenate(D), np.concatenate(W))
    dg_rels = {r for (a, r, b) in R if a == "drug" and b == "gene"}
    M = {
        "N": N, "ctype": ct, "named": g["named"], "concepts": g["concepts"], "TI": TI,
        "DT": pick("drug", "gene", dg_rels - PK), "DTk": pick("drug", "gene", PK),
        "DG": pick("disease", "gene"), "PG": pick("pathway", "gene"),
        "BG": pick("biological_process", "gene"), "MG": pick("molecular_function", "gene"),
        "CG": pick("cellular_component", "gene"), "AG": pick("anatomy", "gene", {"EXPRESSION_PRESENT"}),
        "DP": pick("disease", "phenotype"),
        "PIND": pick("drug", "phenotype", {"INDICATION", "OFF_LABEL_USE"}),
        "PADR": pick("drug", "phenotype", {"ADVERSE_DRUG_REACTION"}),
        "PCON": pick("drug", "phenotype", {"CONTRAINDICATION"}),
        "IND": pick("drug", "disease", {"INDICATION", "OFF_LABEL_USE"}),
        "CON": pick("drug", "disease", {"CONTRAINDICATION"}),
        "DDO": pick("disease", "disease", {"PARENT"}),
        "XD": pick("exposure", "disease"), "XG": pick("exposure", "gene"),
    }
    # per-(drug,gene) relation sets: a class rule must distinguish an ANTAGONIST from an AGONIST on the
    # same receptor, and the DT matrix alone cannot (salbutamol and propranolol both "touch" ADRB2).
    dt_rel: dict[tuple[int, int], set] = {}
    for (a, r, b), (s_, d_, w_) in R.items():
        if a == "drug" and b == "gene":
            for x, y in zip(s_.tolist(), d_.tolist()):
                dt_rel.setdefault((int(x), int(y)), set()).add(r)
    M["DT_rel"] = dt_rel
    gg = pick("gene", "gene"); gg = ((gg + gg.T) > 0).astype(np.float32)
    deg = np.asarray(gg.sum(1)).ravel()
    M["GG"] = sp.diags(1.0 / np.maximum(deg, 1)) @ gg            # row-normalised interactome (one diffusion step)
    M["gene_ppi_degree"] = deg
    # gene "promiscuity": how many diseases / drugs touch a gene -> IDF down-weights hub genes (TP53, ALB, CYPs)
    M["gene_dis_deg"] = np.asarray((M["DG"] > 0).sum(0)).ravel()
    M["gene_drug_deg"] = np.asarray((M["DT"] > 0).sum(0)).ravel()
    M["idf"] = (1.0 / np.log(2.0 + M["gene_dis_deg"] + M["gene_drug_deg"])).astype(np.float32)
    # real regulatory status from the drug nodes (is_approved / max clinical phase / withdrawn / black box)
    import polars as pl
    dp = pl.read_parquet("data/optimuskg/nodes/drug.parquet", columns=["id", "properties"])
    pr = dp["properties"]
    app = np.zeros(N, bool); phase = np.zeros(N, np.float32); wdr = np.zeros(N, bool); bbw = np.zeros(N, bool)
    cof = {i: ci for ci, c in enumerate(g["concepts"]) for i in c[2]}
    for id_, ia, mx, hw, bb in zip(dp["id"], pr.struct.field("is_approved"), pr.struct.field("maximum_clinical_trial_phase"),
                                   pr.struct.field("has_been_withdrawn"), pr.struct.field("black_box_warning")):
        ci = cof.get(id_)
        if ci is None: continue
        if ia: app[ci] = True
        if mx is not None: phase[ci] = max(phase[ci], float(mx))
        if hw: wdr[ci] = True
        if bb: bbw[ci] = True
    M["drug_approved"] = app; M["drug_phase"] = phase; M["drug_withdrawn"] = wdr; M["drug_blackbox"] = bbw
    # physicochemistry + vintage, used by the search strategies (CNS penetration, off-patent, modality)
    mw = np.full(N, np.nan, np.float32); lp = np.full(N, np.nan, np.float32)
    tp = np.full(N, np.nan, np.float32); yr = np.zeros(N, np.int32)
    dtype = np.zeros(N, np.int8)   # 0 unknown, 1 small molecule, 2 biologic/antibody
    for id_, a_mw, a_lp, a_tp, a_yr, a_ty in zip(dp["id"], pr.struct.field("cd_mol_weight"), pr.struct.field("calculated_log_p"),
                                                 pr.struct.field("tpsa"), pr.struct.field("year_of_first_approval"), pr.struct.field("type")):
        ci = cof.get(id_)
        if ci is None: continue
        if a_mw is not None and np.isnan(mw[ci]): mw[ci] = a_mw
        if a_lp is not None and np.isnan(lp[ci]): lp[ci] = a_lp
        if a_tp is not None and np.isnan(tp[ci]): tp[ci] = a_tp
        if a_yr: yr[ci] = max(yr[ci], int(a_yr))
        if a_ty:
            t = str(a_ty).lower()
            dtype[ci] = 2 if any(k in t for k in ("antibody", "protein", "oligo", "enzyme", "cell", "gene")) else 1
    gt = pl.read_parquet("data/optimuskg/nodes/gene.parquet", columns=["id", "properties"])
    tract = np.zeros(N, bool)
    for id_, tc in zip(gt["id"], gt["properties"].struct.field("target_class")):
        ci = cof.get(id_)
        if ci is not None and tc is not None and len(tc): tract[ci] = True
    M["gene_tractable"] = tract
    # gene -> reviewed UniProt accession, so the structure tool can look up PDB / AlphaFold
    uni = {}
    for id_, aps in zip(gt["id"], gt["properties"].struct.field("associated_proteins")):
        ci = cof.get(id_)
        if ci is None or aps is None or len(aps) == 0 or ci in uni: continue
        sw = next((a["id"] for a in aps if a.get("source") == "uniprot_swissprot"), None)
        if sw: uni[ci] = sw
    M["gene_uniprot"] = uni
    smiles = {}
    for id_, sm in zip(dp["id"], pr.struct.field("canonical_smiles")):
        ci = cof.get(id_)
        if ci is not None and sm and ci not in smiles: smiles[ci] = sm
    M["drug_smiles"] = smiles
    M["drug_mw"] = mw; M["drug_logp"] = lp; M["drug_tpsa"] = tp; M["drug_year"] = yr; M["drug_type"] = dtype
    # OptimusKG's Disease type also holds GWAS traits ("orotic acid measurement"): therapeutic area EFO_0001444
    # = measurement. They are legitimate graph context but are NOT treatable indications, so they are masked
    # out of candidate lists.
    dsn = pl.read_parquet("data/optimuskg/nodes/disease.parquet", columns=["id", "properties"])
    meas = np.zeros(N, bool)
    for id_, ta in zip(dsn["id"], dsn["properties"].struct.field("therapeutic_areas")):
        ci = cof.get(id_)
        if ci is None: continue
        if ta is not None and len(ta) and set(ta) <= {"EFO_0001444"}: meas[ci] = True
    M["disease_measurement"] = meas
    # Full therapeutic-area map, kept so a tool can ask what KIND of disease this is. The physics layer uses
    # it to decide relevance: "too hydrophilic for passive CNS entry" is decisive for Alzheimer's and
    # meaningless for inflammatory bowel disease, and a flag raised where it does not apply is noise that
    # teaches a reader to ignore the flags that do.
    areas: dict[int, tuple] = {}
    for id_, ta in zip(dsn["id"], dsn["properties"].struct.field("therapeutic_areas")):
        ci = cof.get(id_)
        if ci is not None and ta is not None and len(ta): areas[ci] = tuple(ta)
    M["disease_area"] = areas
    M["drugs"] = np.where((ct == TI["drug"]) & g["named"])[0]
    M["diseases"] = np.where(ct == TI["disease"])[0]
    # drug "popularity" confounders: number of PD targets and number of known indications
    M["drug_ntarget"] = np.asarray((M["DT"] > 0).sum(1)).ravel()
    M["drug_nind"] = np.asarray((M["IND"] > 0).sum(1)).ravel()
    # disease profiles for similarity (gene: idf-weighted assoc; phenotype: binary), L2-normalised
    def l2(m):
        n = np.sqrt(np.asarray(m.multiply(m).sum(1)).ravel()); return sp.diags(1.0 / np.maximum(n, 1e-9)) @ m
    M["DGn"] = l2(M["DG"] @ sp.diags(M["idf"])).tocsr()
    M["DPn"] = l2(M["DP"]).tocsr()
    M["DTn"] = l2(M["DT"] @ sp.diags(M["idf"])).tocsr()
    M["PADRn"] = l2(M["PADR"]).tocsr()
    M["concept_of_id"] = {i: ci for ci, c in enumerate(g["concepts"]) for i in c[2]}
    for k in list(M):
        if sp.issparse(M[k]): M[k] = M[k].tocsr()
    # --- optional external layers (STRING weighted PPI, Hetionet independent assertions)
    try:
        from .layers import string_ppi, hetionet
        A, si = string_ppi(M)
        if A is not None:
            deg = np.asarray((A > 0).sum(1)).ravel()
            M["STRING"] = (sp.diags(1.0 / np.maximum(deg, 1)) @ A).tocsr()   # row-normalised, weighted
            M["string_info"] = si
        H, hi = hetionet(M)
        if H:
            M["HET"] = {k: v.tocsr() for k, v in H.items()}; M["hetionet_info"] = hi
    except Exception as e:
        M["layer_error"] = str(e)[:200]
    # --- drug CLASS layer (mechanism from our own edges + INN stems + NDF-RT via Hetionet)
    try:
        from .drug_classes import build_classes, to_matrix
        cls = build_classes(M)
        A, names, srcs = to_matrix(M, cls)
        M["CLASS"] = A.tocsr(); M["class_names"] = names; M["class_sources"] = srcs
    except Exception as e:
        M["class_error"] = str(e)[:200]
    os.makedirs("cache", exist_ok=True); pickle.dump(M, open(CACHE, "wb"), protocol=5)
    return M


if __name__ == "__main__":
    import time; t = time.time(); M = build_matrices(force=True)
    for k, v in M.items():
        if sp.issparse(v): print(f"{k:6s} nnz={v.nnz:>9,d}")
    print(f"drugs={len(M['drugs'])} diseases={len(M['diseases'])} built in {time.time()-t:.0f}s")
