"""Signed expression layer: which way does a drug push each gene, and which way does the disease push it?

Every other channel in this package is UNSIGNED - "drug and disease touch the same genes". That cannot tell a
drug that treats a disease from one that causes it, because both touch the same biology. Direction is the one
fact that separates them, and it is what the "connectivity map" idea (Lamb 2006, Science) is built on:

    a drug is a candidate when it moves genes the OPPOSITE way to the disease.

Three signed quantities, kept apart because they are different kinds of claim:

  SD  drug x gene     >0 drug UP-regulates the gene, <0 DOWN-regulates it      (transcriptional effect)
  SZ  disease x gene  >0 gene is UP in the disease,  <0 DOWN in the disease    (disease signature)
  AD  drug x gene     >0 drug ACTIVATES the protein (agonist ...), <0 INHIBITS it (antagonist ...)
                      (pharmacological action, from the curated drug-target relation)

Sources (none of them reads a drug-disease indication, so none can leak the label):
  LINCS L1000 consensus signatures (Enrichr library)   drug perturbation, joined on drug NAME   [name-joined]
  CREEDS drug signatures (GEO, Wang 2016)              joined on DRUGBANK id
  CREEDS disease signatures (GEO, Wang 2016)           joined on DOID id
  Hetionet CuG/CdG (LINCS) and DuG/DdG (GEO/STARGEO)   already merged by layers.hetionet()

Each cell stores the AGREEMENT of its sources, not a boolean: a gene seen UP in 5 signatures and DOWN in 1 is
+0.67, seen 3 up / 3 down is 0 and carries no direction. That is the first place uncertainty enters: a gene
whose direction the literature disputes counts for less.
"""
from __future__ import annotations
import os, re
import numpy as np, scipy.sparse as sp

SIG_DIR = "data/layers/signatures"
LIB = {
    "lincs_drug": "LINCS_L1000_Chem_Pert_Consensus_Sigs",
    "creeds_drug_up": "Drug_Perturbations_from_GEO_up", "creeds_drug_dn": "Drug_Perturbations_from_GEO_down",
    "creeds_dis_up": "Disease_Perturbations_from_GEO_up", "creeds_dis_dn": "Disease_Perturbations_from_GEO_down",
}
URL = "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName="

# Pharmacological action -> sign of the effect on the TARGET PROTEIN's activity. Anything not listed (BINDER,
# TARGET, LIGAND, ENZYME, TRANSPORTER, CARRIER ...) says a drug touches a protein but not which way, and is 0:
# an unknown direction must not be read as "no effect".
ACTION_SIGN = {
    "INHIBITOR": -1, "ANTAGONIST": -1, "BLOCKER": -1, "INVERSE_AGONIST": -1, "NEGATIVE_MODULATOR": -1,
    "SUPPRESSOR": -1, "ANTISENSE_INHIBITOR": -1, "ALLOSTERIC_ANTAGONIST": -1, "CHANNEL_BLOCKER": -1,
    "GATING_INHIBITOR": -1, "DEGRADER": -1, "DISRUPTING_AGENT": -1, "PARTIAL_ANTAGONIST": -1,
    "AGONIST": 1, "ACTIVATOR": 1, "PARTIAL_AGONIST": 1, "POSITIVE_MODULATOR": 1, "POTENTIATOR": 1,
    "STIMULATOR": 1, "INDUCER": 1, "OPENER": 1, "ALLOSTERIC_AGONIST": 1, "RELEASING_AGENT": 1,
    "CHAPERONE": 1, "COFACTOR": 1,
}


def download():
    import urllib.request
    os.makedirs(SIG_DIR, exist_ok=True)
    for lib in LIB.values():
        p = f"{SIG_DIR}/{lib}.txt"
        if not os.path.exists(p) or os.path.getsize(p) < 1000:
            urllib.request.urlretrieve(URL + lib, p)


def _read(lib):
    p = f"{SIG_DIR}/{lib}.txt"
    if not os.path.exists(p): return []
    out = []
    for line in open(p, encoding="utf-8", errors="replace"):
        f = line.rstrip("\n").split("\t")
        genes = [g.strip().upper() for g in f[2:] if g.strip()]
        if f[0] and genes: out.append((f[0], genes))
    return out


def _bridges(M):
    """Disease keys (DOID:n, UMLS:C...) and DrugBank accessions -> concept, by identifier only.

    OptimusKG keys diseases by MONDO/EFO/Orphanet and drugs mostly by ChEMBL, while CREEDS uses DOID / UMLS CUI
    and DrugBank. Reuses the repoDB bridge (scripts/31): node xrefs first, then MONDO's SSSOM exact matches."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("repodb_build", "scripts/31_build_repodb.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    curie = mod.disease_curie_index(M)
    dis = {k: c for k, c in curie.items()}
    cui, _ = mod.umls_to_concept(M)
    for k, c in cui.items(): dis.setdefault("UMLS:" + k, c)
    # SSSOM: a MONDO term's exact matches (incl. DOID) all point at the same concept
    import csv
    grp = {}
    with open(mod.SSSOM, newline="") as fh:
        for row in csv.DictReader((ln for ln in fh if not ln.startswith("#")), delimiter="\t"):
            if row.get("predicate_id") not in ("skos:exactMatch", "owl:equivalentClass"): continue
            a = mod._curie(row.get("subject_id") or ""); b = mod._curie(row.get("object_id") or "")
            if a and b and a.startswith("MONDO:"): grp.setdefault(a, set()).add(b)
    for mondo, exts in grp.items():
        c = dis.get(mondo) or next((dis[e] for e in exts if e in dis and not e.startswith("UMLS:")), None)
        if c is None: continue
        for e in exts: dis.setdefault(e, c)
    return dis, mod.drugbank_index(M)


def _norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _votes(N, pairs):
    """(row, col, +-1) triples -> (up_count, down_count) csr matrices."""
    def mk(l):
        if not l: return sp.csr_matrix((N, N), dtype=np.float32)
        r, c = zip(*l)
        m = sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(N, N)); m.sum_duplicates(); return m
    return mk([(r, c) for r, c, v in pairs if v > 0]), mk([(r, c) for r, c, v in pairs if v < 0])


def _consensus(up, dn):
    """vote counts -> signed matrix in [-1, 1]; magnitude = |up - dn| / (up + dn) = agreement of the sources."""
    tot = (up + dn).tocsr(); net = (up - dn).tocoo()
    keep = net.data != 0
    r, c, d = net.row[keep], net.col[keep], net.data[keep]
    t = np.asarray(tot[r, c]).ravel()
    return sp.csr_matrix(((d / np.maximum(t, 1)).astype(np.float32), (r, c)), shape=net.shape), tot


def build(M, species=("human", "mouse", "rat")):
    """Return (signed layers dict, info dict). Never raises on a missing source - it reports it."""
    from .layers import _id_index
    N = M["N"]; ct = M["ctype"]; TI = M["TI"]
    idx = _id_index(M)
    DIS, DBI = _bridges(M)
    info = {"sources": {}, "missing": []}
    sym2c, name2drug = {}, {}
    for ci, c in enumerate(M["concepts"]):
        if not c[1]: continue
        if ct[ci] == TI["gene"]: sym2c.setdefault(c[1].upper(), ci)
        elif ct[ci] == TI["drug"]: name2drug.setdefault(_norm(c[1]), ci)

    drug_pairs, dis_pairs = [], []
    prov_d, prov_z = {}, {}

    def add(pairs, prov, src, c, genes, sign):
        for g in genes:
            gi = sym2c.get(g)
            if gi is not None: pairs.append((c, gi, sign))
        prov.setdefault(src, set()).add(c)

    u_l = m_l = 0
    for term, genes in _read(LIB["lincs_drug"]):
        mm = re.match(r"^(.*) (Up|Down)$", term)
        if not mm: continue
        u_l += 1
        c = name2drug.get(_norm(mm.group(1)))
        if c is None: continue
        m_l += 1; add(drug_pairs, prov_d, "lincs", c, genes, 1 if mm.group(2) == "Up" else -1)
    info["sources"]["lincs_drug"] = {"sets": u_l, "matched_sets": m_l, "join": "drug name (normalised exact)"}
    if not u_l: info["missing"].append("lincs_drug")

    def creeds(up_lib, dn_lib, pairs, prov, src, keyre, resolve, by_name=False):
        tot = hit = 0
        for lib, sign in ((up_lib, 1), (dn_lib, -1)):
            for term, genes in _read(lib):
                toks = term.split()
                sp_ = next((t for t in toks if t in ("human", "mouse", "rat")), None)
                if sp_ not in species: continue
                key = next((t for t in toks if keyre.match(t)), None)
                tot += 1
                c = resolve(key) if key else None
                if c is None and by_name:            # DrugBank id not on a concept: fall back to the drug's name
                    nm = " ".join(toks[:toks.index(key)]) if key in toks else ""
                    c = name2drug.get(_norm(nm))
                if c is None: continue
                hit += 1; add(pairs, prov, src, c, genes, sign)
        info["sources"][src] = {"sets": tot, "matched_sets": hit, "species": list(species)}
        if not tot: info["missing"].append(src)

    creeds(LIB["creeds_drug_up"], LIB["creeds_drug_dn"], drug_pairs, prov_d, "creeds_drug",
           re.compile(r"^DB\d{5}$"), lambda k: DBI.get(k) or idx.get(f"DRUGBANK:{k}"), by_name=True)
    creeds(LIB["creeds_dis_up"], LIB["creeds_dis_dn"], dis_pairs, prov_z, "creeds_disease",
           re.compile(r"^(DOID-\d+|C\d{7})$"),
           lambda k: DIS.get(k.replace("-", ":")) if k.startswith("DOID") else DIS.get("UMLS:" + k))

    HET = M.get("HET") or {}
    for key, sign, pairs, prov, src in (("upregulates", 1, drug_pairs, prov_d, "het_lincs"),
                                        ("downregulates", -1, drug_pairs, prov_d, "het_lincs"),
                                        ("disease_upregulates_gene", 1, dis_pairs, prov_z, "het_geo"),
                                        ("disease_downregulates_gene", -1, dis_pairs, prov_z, "het_geo")):
        A = HET.get(key)
        if A is None: info["missing"].append(src); continue
        r, c = A.nonzero()
        pairs.extend((a, b, sign) for a, b in zip(r.tolist(), c.tolist()))
        prov.setdefault(src, set()).update(r.tolist())
        info["sources"].setdefault(src, {})[key] = int(A.nnz)

    ud, dd = _votes(N, drug_pairs); uz, dz = _votes(N, dis_pairs)
    SD, td = _consensus(ud, dd); SZ, tz = _consensus(uz, dz)
    AD = _action_matrix(M)
    out = {"SD": SD, "SZ": SZ, "AD": AD, "nsig_drug": td, "nsig_dis": tz}
    dw = np.asarray((SD != 0).sum(1)).ravel() > 0
    zw = np.asarray((SZ != 0).sum(1)).ravel() > 0
    aw = np.asarray((AD != 0).sum(1)).ravel() > 0
    info.update({
        "drugs_in_pool": int(len(M["drugs"])), "drugs_in_pool_with_signature": int(dw[M["drugs"]].sum()),
        "drugs_in_pool_with_signed_action": int(aw[M["drugs"]].sum()),
        "diseases_with_signature": int(zw.sum()),
        "diseases_with_signature_non_measurement": int((zw & ~M["disease_measurement"]).sum()),
        "drug_gene_cells": int(SD.nnz), "disease_gene_cells": int(SZ.nnz), "action_cells": int(AD.nnz),
        "provenance_drug": {k: len(v) for k, v in prov_d.items()},
        "provenance_disease": {k: len(v) for k, v in prov_z.items()},
    })
    return out, info


def _action_matrix(M):
    N = M["N"]; r, c, v = [], [], []
    for (d, g), rels in M["DT_rel"].items():
        s = {ACTION_SIGN[x] for x in rels if ACTION_SIGN.get(x)}
        # conflicting assertions (an agonist AND an antagonist record) -> no direction, rather than a wrong one
        if len(s) != 1: continue
        r.append(d); c.append(g); v.append(float(next(iter(s))))
    if not r: return sp.csr_matrix((N, N), dtype=np.float32)
    return sp.csr_matrix((np.array(v, np.float32), (r, c)), shape=(N, N))


if __name__ == "__main__":
    import json, pickle
    download()
    M = pickle.load(open("cache/matrices.pkl", "rb"))
    L, info = build(M)
    print(json.dumps(info, indent=1, default=str))


# ====================================================================================================
# SignatureBank - the two evidence channels built from the signed layers
# ====================================================================================================
CACHE = "cache/signatures.pkl"
TOPK = 5                  # neighbours used to impute a signature for a disease that has none
OWN_HALF = 25.0           # signed genes at which a disease's own signature reaches support 0.5


def _rownorm(A):
    n = np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel())
    return (sp.diags(1.0 / np.maximum(n, 1e-9)) @ A).tocsr()


class SignatureBank:
    """Direction-aware evidence: does the drug move the disease's genes the OPPOSITE way?

    sig_reverse       = -cosine( drug expression signature , disease expression signature )
                        >0 the drug reverses the disease signature, <0 it mimics it (counter-evidence)
    target_direction  = -sum over the drug's signed targets of (action sign x disease direction of that gene)
                        >0 inhibits what is UP / activates what is DOWN in the disease
                        The first is a measured TRANSCRIPTIONAL effect; the second is a curated PHARMACOLOGICAL
                        action. They fail differently, so they are two channels, and agreement between them is
                        reported rather than averaged away.

    Only ~245 diseases carry a measured signature. The rest borrow from their TOPK most similar
    signature-bearing diseases (the same gene+phenotype similarity the transfer channels use), and the borrowed
    value is shrunk by how similar those neighbours really are. `support` in [0,1] is the one number that
    says how much of the channel is measurement and how much is analogy, and it multiplies the channel, so a
    disease with no signature and no resemblance to one contributes exactly 0 - an absent instrument, not a
    confident zero.
    """

    def __init__(self, M, force=False, verbose=False):
        self.M = M
        if os.path.exists(CACHE) and not force:
            d = __import__("pickle").load(open(CACHE, "rb"))
        else:
            d = self._build(M)
            os.makedirs("cache", exist_ok=True); __import__("pickle").dump(d, open(CACHE, "wb"), protocol=5)
        self.__dict__.update(d)
        self.pos = {int(c): i for i, c in enumerate(self.sig_dis)}
        self.dpos = {int(c): i for i, c in enumerate(M["diseases"])}

    @staticmethod
    def _build(M):
        L, info = build(M)
        idf = M["idf"]
        SZ = L["SZ"]; SD = L["SD"]; AD = L["AD"]
        sig_dis = np.where(np.asarray((SZ != 0).sum(1)).ravel() >= 10)[0]      # >=10 signed genes: a signature, not noise
        W = sp.diags(idf)
        SZs = SZ[sig_dis]
        SZn = _rownorm(SZs @ W)                                                # disease signatures, idf-weighted, unit
        drugs = M["drugs"]
        SDn = _rownorm(SD[drugs] @ W)
        R = -(SDn @ SZn.T).toarray().astype(np.float32)                         # drugs x sig_dis  (reversal cosine)
        # pharmacological action: signed sum over the drug's directional targets, scaled by sqrt(#such targets)
        ADd = AD[drugs]; nA = np.sqrt(np.maximum(np.asarray((ADd != 0).sum(1)).ravel(), 1)).astype(np.float32)
        T = -((ADd @ (SZs @ W).T).toarray() / nA[:, None]).astype(np.float32)   # drugs x sig_dis
        n_sig_genes = np.asarray((SZs != 0).sum(1)).ravel()
        has_sd = np.asarray((SD[drugs] != 0).sum(1)).ravel() > 0
        has_ad = np.asarray((ADd != 0).sum(1)).ravel() > 0
        # similarity of EVERY disease to each signature-bearing disease (same profile as ChannelBank.disease_sim)
        sg = (M["DGn"] @ M["DGn"][sig_dis].T).toarray(); sp_ = (M["DPn"] @ M["DPn"][sig_dis].T).toarray()
        S = (0.5 * sg + 0.5 * sp_).astype(np.float32)[M["diseases"]]            # diseases x sig_dis
        S[S < 0.05] = 0.0
        return {"sig_dis": sig_dis, "R": R, "T": T, "n_sig_genes": n_sig_genes, "SIM": S,
                "has_sd": has_sd, "has_ad": has_ad, "info": info,
                "dir_agree": None}

    # ------------------------------------------------------------------ disease-side weights
    def _weights(self, dis=None, exclude=None, rows=None):
        """(weights over the signature diseases, support) for one disease, or arrays for all (rows=None, dis=None)."""
        if dis is not None and int(dis) in self.pos:
            w = np.zeros(len(self.sig_dis), np.float32); j = self.pos[int(dis)]; w[j] = 1.0
            n = float(self.n_sig_genes[j])
            return w, n / (n + OWN_HALF), "own"
        s = self.SIM[self.dpos[int(dis)]].copy() if dis is not None else None
        if exclude is not None and len(exclude):
            for e in exclude:
                j = self.pos.get(int(e))
                if j is not None: s[j] = 0.0
        if dis is not None and int(dis) in self.pos: s[self.pos[int(dis)]] = 0.0
        k = np.argsort(-s)[:TOPK]; sk = s[k]
        if sk.sum() <= 0: return np.zeros(len(self.sig_dis), np.float32), 0.0, "none"
        w = np.zeros(len(self.sig_dis), np.float32); w[k] = sk / sk.sum()
        return w, float(sk.mean()), "imputed"

    def disease_channels(self, dis, exclude=None):
        """Over self.M['drugs']: (sig_reverse, target_direction, support, how)."""
        w, sup, how = self._weights(dis, exclude)
        if how == "none":
            z = np.zeros(len(self.M["drugs"]), np.float32); return z, z, 0.0, how
        return self.R @ w, self.T @ w, sup, how

    def drug_channels(self, drug_pos):
        """Over self.M['diseases']: (sig_reverse, target_direction, support vector) for the drug at DRUG position."""
        r = self.R[drug_pos]; t = self.T[drug_pos]
        S = self.SIM
        K = np.argpartition(-S, TOPK, axis=1)[:, :TOPK] if S.shape[1] > TOPK else np.tile(np.arange(S.shape[1]), (S.shape[0], 1))
        sk = np.take_along_axis(S, K, 1)
        tot = sk.sum(1); sup = sk.mean(1).astype(np.float32)
        wr = (sk * r[K]).sum(1) / np.maximum(tot, 1e-9); wt = (sk * t[K]).sum(1) / np.maximum(tot, 1e-9)
        # diseases that carry their own signature use it directly
        for c, j in self.pos.items():
            i = self.dpos.get(c)
            if i is None: continue
            wr[i] = r[j]; wt[i] = t[j]; n = float(self.n_sig_genes[j]); sup[i] = n / (n + OWN_HALF)
        wr[tot <= 0] = 0; wt[tot <= 0] = 0
        return wr.astype(np.float32), wt.astype(np.float32), sup
