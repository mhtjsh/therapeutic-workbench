"""Signed causal reasoning: does this drug push the disease's genes the way that HELPS?

This is the reasoning pathway the unsigned graph cannot give. A knowledge-graph path says "drug - target -
gene - disease". A SIGNED path says what the drug DOES along the way:

    montelukast --antagonises(-)--> CYSLTR1 --activates(+)--> inflammatory signalling --up in(+)--> asthma
    net sign of the drug on the disease gene = (-)(+)  = (-)  while the disease has it UP  => therapeutic

Ingredients, each independent of the drug-disease indications (so none can leak the label):
  action sign   curated drug->target action: inhibitor/antagonist -1, agonist/activator +1; unknown = unusable
  regulation    OmniPath (Turei 2016/2021; SIGNOR, SignaLink, Reactome, KEGG, PhosphoSitePlus ... curated causal
                interactions) directed, signed gene->gene edges: stimulation +1, inhibition -1
  disease sign  which way the disease moves each gene (CREEDS / Hetionet signatures, signatures.py)

Reasoning = multiply signs along the path, weight by edge confidence, and sum over paths. The sum is computed
as a signed diffusion (matrix powers) so it scores every drug at once, and `explain()` enumerates the actual
paths so each verdict can be read, step by step.

UNCERTAINTY is part of the output, not an afterthought:
  conflict     share of the evidence mass that points the OPPOSITE way to the net verdict. A drug whose paths
               disagree is ambiguous, and the verdict says so (the diffuse-ranking idea behind nucleus_uncertainty)
  coverage     how much of the disease's signed genes the drug's reachable network touches at all
  assumption   where the disease has no measured direction the engine falls back to "disease genes are
               over-active" (the usual drug-discovery assumption) and LABELS the verdict as assumed
"""
from __future__ import annotations
import os
import numpy as np, scipy.sparse as sp

OMNI = "data/layers/omnipath/interactions.tsv"
HOPS = 3
DECAY = 0.6            # each extra hop is worth 0.6x: long causal chains are weaker evidence


def edge_conf(n_sources: int, n_refs: int) -> float:
    """Confidence in a signed edge from how many databases and papers assert it. A heuristic, stated as one:
    1 source/no refs ~0.45, 3 sources ~0.75, saturating at 0.95. It is NOT a calibrated probability."""
    return float(min(0.95, 0.35 + 0.14 * n_sources + 0.02 * min(n_refs, 10)))


def load_signed(M):
    """OmniPath -> (SG signed confidence-weighted gene x gene csr, info). SG[a,b] = conf * sign of a acting on b."""
    if not os.path.exists(OMNI): return None, {"error": "OmniPath not downloaded"}
    sym2c = {}
    ct, TI = M["ctype"], M["TI"]
    for ci, c in enumerate(M["concepts"]):
        if c[1] and ct[ci] == TI["gene"]: sym2c.setdefault(c[1].upper(), ci)
    r, c_, v = [], [], []; n = mixed = unmapped = 0
    with open(OMNI) as fh:
        head = next(fh).rstrip("\n").split("\t"); ix = {h: i for i, h in enumerate(head)}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if f[ix["is_directed"]] != "True": continue
            st, inh = f[ix["is_stimulation"]] == "True", f[ix["is_inhibition"]] == "True"
            if st == inh:
                if st: mixed += 1          # asserted both ways: no usable sign, never guessed
                continue
            a, b = sym2c.get(f[ix["source_genesymbol"]].upper()), sym2c.get(f[ix["target_genesymbol"]].upper())
            if a is None or b is None or a == b: unmapped += 1; continue
            ns = len([x for x in f[ix["sources"]].split(";") if x]); nr = len([x for x in f[ix["references"]].split(";") if x])
            r.append(a); c_.append(b); v.append((1.0 if st else -1.0) * edge_conf(ns, nr)); n += 1
    N = M["N"]
    SG = sp.csr_matrix((np.array(v, np.float32), (r, c_)), shape=(N, N)); SG.sum_duplicates()
    return SG, {"signed_edges": int(SG.nnz), "mixed_sign_dropped": mixed, "unmapped": unmapped,
                "stimulating": int((SG.data > 0).sum()), "inhibiting": int((SG.data < 0).sum()),
                "genes_with_outgoing": int(np.unique(SG.nonzero()[0]).size)}


class Reasoner:
    def __init__(self, M, sigbank=None, SG=None):
        from .signatures import build, SignatureBank
        self.M = M
        self.SG, self.info = (SG, {}) if SG is not None else load_signed(M)
        if self.SG is None: raise RuntimeError(self.info.get("error", "no signed network"))
        self.sig = sigbank or SignatureBank(M)
        L, _ = build(M); self.SZ = L["SZ"].tocsr(); self.AD = L["AD"].tocsr()
        deg = np.asarray((self.SG != 0).sum(1)).ravel()
        self.norm = sp.diags(1.0 / np.sqrt(np.maximum(deg, 1)))       # hubs do not get to dominate every chain
        self.drugs = M["drugs"]; self.hops = HOPS; self.abs_demand = False

    # -------------------------------------------------------------- the disease's demand on each gene
    def demand(self, dis: int, mode="auto"):
        """Signed vector over genes: the change in activity that would HELP (-1 = the gene should go down).

        measured: the disease moves the gene UP/DOWN (signature)  -> want the opposite, weighted by agreement
        assumed:  no signature -> the disease's associated genes are taken as over-active, weighted by their
                  association score. Reported as `assumed` so the verdict can be read for what it is."""
        M = self.M
        row = self.SZ[dis]
        if mode in ("auto", "measured") and row.nnz >= 10:
            t = -np.asarray(row.todense()).ravel().astype(np.float32); return (np.abs(t) if self.abs_demand else t), "measured"
        if mode == "measured": return np.zeros(M["N"], np.float32), "none"
        g = np.asarray(M["DG"][dis].todense()).ravel().astype(np.float32)
        t = -g * M["idf"]; return (np.abs(t) if self.abs_demand else t), "assumed"

    def value(self, t):
        """value[h] = how much perturbing gene h UP would help = sum over signed paths of decayed influence."""
        v = np.zeros_like(t); cur = t.copy()
        for k in range(self.hops + 1):
            if k: cur = self.norm @ (self.SG @ cur)                 # SG[a,b]: a acts on b  ->  influence of a on t
            v += (DECAY ** k) * cur
        return v

    def score_drugs(self, dis: int, mode="auto"):
        t, how = self.demand(dis, mode)
        v = self.value(t)
        s = np.asarray(self.AD[self.drugs] @ v).ravel()
        n_t = np.asarray((self.AD[self.drugs] != 0).sum(1)).ravel()
        return s / np.sqrt(np.maximum(n_t, 1)), how

    # -------------------------------------------------------------- one pair, readable
    def explain(self, drug: int, dis: int, mode="auto", max_paths=12):
        M = self.M; name = lambda c: M["concepts"][int(c)][1]
        t, how = self.demand(dis, mode)
        ad = self.AD[drug]
        if ad.nnz == 0:
            return {"ok": False, "reason": "no target of this drug has a curated action direction (inhibitor/agonist ...), so a signed chain cannot start"}
        if not np.any(t):
            return {"ok": False, "reason": "no measured direction for this disease and no associated genes to assume one from"}
        paths = []
        SG = self.SG.tocsr()
        for h, a in zip(ad.indices, ad.data):
            stack = [([int(h)], float(a), 1.0)]           # (nodes, sign, confidence)
            while stack:
                nodes, sgn, conf = stack.pop()
                g = nodes[-1]
                if t[g] != 0:
                    eff = sgn * (-np.sign(t[g]))            # +: drug moves g the way the disease does (bad); recompute below
                    good = np.sign(sgn) == np.sign(t[g])     # drug pushes g in the HELPFUL direction
                    w = conf * abs(float(t[g])) * (DECAY ** (len(nodes) - 1))
                    paths.append({"nodes": [name(x) for x in nodes], "ids": nodes, "sign": int(np.sign(sgn)),
                                  "helps": bool(good), "weight": w, "conf": conf, "disease_gene": name(g),
                                  "demand": float(t[g])})
                if len(nodes) - 1 >= HOPS: continue
                row = SG[g]
                for j, wv in zip(row.indices, row.data):
                    if j in nodes: continue
                    stack.append((nodes + [int(j)], sgn * float(np.sign(wv)), conf * abs(float(wv))))
        if not paths:
            return {"ok": True, "verdict": "no chain", "how": how, "paths": [], "reason":
                    f"no signed path of up to {HOPS} steps links a signed target of this drug to a gene this disease moves"}
        good = sum(p["weight"] for p in paths if p["helps"]); bad = sum(p["weight"] for p in paths if not p["helps"])
        tot = good + bad; net = (good - bad) / tot
        conflict = min(good, bad) / tot
        verdict = "supports" if net > 0.25 else "opposes" if net < -0.25 else "unclear"
        paths.sort(key=lambda p: -p["weight"])
        for p in paths: p["weight"] = round(p["weight"], 4)
        return {"ok": True, "verdict": verdict, "net": round(float(net), 3), "conflict": round(float(conflict), 3),
                "n_paths": len(paths), "n_help": sum(p["helps"] for p in paths), "n_oppose": sum(not p["helps"] for p in paths),
                "evidence_mass": round(float(tot), 4), "how": how, "paths": paths[:max_paths],
                "assumption": None if how == "measured" else
                "This disease has no measured gene-direction signature, so its associated genes are ASSUMED to be over-active. "
                "A drug that inhibits them is then read as helpful. Treat the verdict as a hypothesis about mechanism.",
                "limits": "Signs come from curated databases and expression signatures; edge confidence is a stated heuristic "
                          "(sources and references counted), not a calibrated probability. Context (cell type, dose) is not modelled."}
