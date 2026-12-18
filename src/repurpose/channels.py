"""Evidence channels + degree-preserving nulls.

Each channel answers a different question about one disease, over all drugs at once. They are deliberately
heterogeneous so that no single confounder (hub genes, promiscuous drugs, one over-curated source) can drive
the composite on its own:

  gene_direct   drug's targets ARE the disease genes (idf-weighted: hub genes count for less)
  ppi_proximity drug's targets SIT NEXT TO disease genes in the interactome  (Guney/Barabasi network proximity)
  pathway       drug's targets and disease genes share Reactome pathways
  go_bp/mf/cc   ... share GO biological process / molecular function / cellular component
  tissue        drug's targets are expressed in the anatomy where the disease genes are expressed
  pheno_treat   drug is INDICATED for the disease's own phenotypes (symptom-level evidence)
  pheno_adr     drug CAUSES the disease's phenotypes as adverse reactions   -> counter-evidence
  dis_transfer  drugs used in diseases similar to this one (multi-layer guilt-by-association, DREAMwalk-style)
  drug_transfer drugs similar (targets, ADR profile) to this disease's known treatments
  exposure      drug targets genes linked to environmental exposures of the disease
  txgnn         learned graph-foundation-model score (optional)

Raw channel values are confounded by node degree: promiscuous drugs score high everywhere. Every channel is
therefore converted to a z-score against a DEGREE-MATCHED null (drugs binned by #targets x #indications),
which is the cheap equivalent of the degree-preserving randomisation used in the network-medicine literature.
"""
from __future__ import annotations
import numpy as np, scipy.sparse as sp

AUG = ["prior_nind", "prior_ntarget", "raw_gene_direct", "raw_dis_transfer", "raw_pheno_treat", "n_pos_channels"]
CHANNELS = ["gene_direct", "ppi_proximity", "pathway", "go_bp", "go_mf", "go_cc", "tissue",
            "pheno_treat", "pheno_adr", "dis_transfer", "drug_transfer", "exposure", "txgnn",
            # ---- external KG layers: independent curations, so agreement here is real corroboration
            "string_prox",     # weighted STRING interactome proximity (OptimusKG's GENE_GENE is unweighted)
            "het_binds",       # Hetionet Compound-binds-Gene, derived from BindingDB measurements
            "kg_consensus",    # how many INDEPENDENT graphs assert the drug's target edges
            # ---- molecular structure: the only evidence here with no graph in it at all
            "chem_similarity", # ECFP4 Tanimoto to the drugs used in SIMILAR diseases (never this one)
            "domain_share"]    # UniProt Pfam/InterPro: does the drug hit a protein FAMILY of disease genes?
PENALTY = {"pheno_adr"}
# DIRECTION channels (src/repurpose/signatures.py). OPT-IN, not in CHANNELS: measured on 183 signature-bearing
# diseases they carry no signal beyond the unsigned overlap (scripts/49, README "Direction: a negative result"),
# so a default refit must not absorb them. ChannelBank(signatures=True) computes them into raw().
DIRECTION = ["sig_reverse", "target_direction"]
SUPPORTED = ("sig_reverse", "target_direction")


def _unit(v):
    n = np.linalg.norm(v); return v / n if n > 0 else v


def _share(A, gvec):
    """2-hop annotation sharing: genes -> annotation profile of the disease -> back to gene weights."""
    a = A @ gvec
    if a.sum() == 0: return np.zeros_like(gvec)
    return A.T @ _unit(a)


class DegreeNull:
    """z-scores against drugs of comparable degree. Bins over (log #targets, log #indications)."""

    def __init__(self, M, nbin=8, which="drug"):
        if which == "drug":
            d = M["drugs"]
            t = np.log1p(M["drug_ntarget"][d]); i = np.log1p(M["drug_nind"][d])
        else:
            d = M["diseases"]
            t = np.log1p(np.asarray((M["DG"][d] > 0).sum(1)).ravel())
            i = np.log1p(np.asarray((M["IND"][:, d] > 0).sum(0)).ravel())
        def binify(x):
            q = np.quantile(x, np.linspace(0, 1, nbin + 1)[1:-1])
            return np.digitize(x, np.unique(q))
        self.bin = binify(t) * (nbin + 1) + binify(i)
        self.groups = [np.where(self.bin == b)[0] for b in np.unique(self.bin)]

    def z(self, v):
        out = np.zeros_like(v, dtype=np.float32)
        for g in self.groups:
            x = v[g]
            if len(x) < 8: continue
            mu = x.mean(); sd = x.std()
            out[g] = (x - mu) / sd if sd > 1e-9 else 0.0
        return np.clip(out, -6, 12)


class ChannelBank:
    def __init__(self, M, tx=None, chem=True, proteins=True, signatures=False):
        self.M = M; self.tx = tx; self.null = DegreeNull(M)
        # Molecular structure. Optional and lazy: an old cache or a box without RDKit must still fit and
        # serve, with the channel zero-filled and `chem_unavailable` recording why - a silent zero and an
        # absent instrument must not look alike.
        self.chem = None; self.chem_unavailable = None
        if chem:
            try:
                from .chem import ChemBank
                self.chem = ChemBank(M, verbose=False)
            except Exception as e:
                self.chem_unavailable = f"{type(e).__name__}: {e}"[:200]
        # Protein domain architecture, same optional-and-lazy contract. A Pfam/InterPro family is a curated
        # multiple sequence alignment, so this is the MSA signal over the whole reviewed proteome without
        # running an MSA - and without the 41M pairwise alignments an exact version would cost.
        self.prot = None; self.prot_unavailable = None; self._domA = None
        if proteins:
            try:
                from .proteins import ProteinBank
                self.prot = ProteinBank(M, verbose=False)
                self._domA = self.prot.domain_matrix("interpro")
            except Exception as e:
                self.prot_unavailable = f"{type(e).__name__}: {e}"[:200]
        self.sig = None; self.sig_unavailable = None
        if signatures:
            try:
                from .signatures import SignatureBank
                self.sig = SignatureBank(M)
            except Exception as e:
                self.sig_unavailable = f"{type(e).__name__}: {e}"[:200]
        self.drugs = M["drugs"]; self._drug_pos = {int(c): i for i, c in enumerate(M["drugs"])}; self.dpos = {int(c): i for i, c in enumerate(M["diseases"])}
        gz = lambda v: ((np.log1p(v) - np.log1p(v).mean()) / max(np.log1p(v).std(), 1e-9)).astype(np.float32)
        self.prior_nind = gz(M["drug_nind"][M["drugs"]]); self.prior_ntarget = gz(M["drug_ntarget"][M["drugs"]])
        self.sq_t = np.sqrt(np.maximum(M["drug_ntarget"][self.drugs], 1)).astype(np.float32)
        self.diseases = M["diseases"]
        ngene = np.asarray((M["DG"][self.diseases] > 0).sum(1)).ravel()
        ndrug = np.asarray((M["IND"][:, self.diseases] > 0).sum(0)).ravel()
        self.sq_g = np.sqrt(np.maximum(ngene, 1)).astype(np.float32)
        self.prior_ndrug = gz(ndrug); self.prior_ngene = gz(ngene)
        self.null_d = DegreeNull(M, which="disease")

    # ---------------------------------------------------------------- per-disease evidence
    def raw(self, dis: int, hide_self=True, exclude=None) -> dict:
        M = self.M; D = self.drugs
        gvec = np.asarray(M["DG"][dis].todense()).ravel() * M["idf"]      # idf-weighted disease-gene profile
        pvec = np.asarray(M["DP"][dis].todense()).ravel()                 # phenotype profile
        DT = M["DT"]
        out = {}
        tgt = lambda w: np.asarray((DT @ w)).ravel()[D] / self.sq_t       # drug targets . gene-weight, promiscuity-corrected
        out["gene_direct"] = tgt(gvec)
        out["ppi_proximity"] = tgt(np.asarray(M["GG"] @ gvec).ravel() * M["idf"])
        out["pathway"] = tgt(_share(M["PG"], gvec) * M["idf"])
        out["go_bp"] = tgt(_share(M["BG"], gvec) * M["idf"])
        out["go_mf"] = tgt(_share(M["MG"], gvec) * M["idf"])
        out["go_cc"] = tgt(_share(M["CG"], gvec) * M["idf"])
        out["tissue"] = tgt(_share(M["AG"], gvec) * M["idf"])
        xg = np.asarray(M["XG"].T @ np.asarray(M["XD"][:, dis].todense()).ravel()).ravel()
        out["exposure"] = tgt(xg * M["idf"])
        out["pheno_treat"] = np.asarray((M["PIND"] @ pvec)).ravel()[D]
        out["pheno_adr"] = np.asarray((M["PADR"] @ pvec)).ravel()[D]
        # ---- transfer channels (must not see this disease's own labels)
        IND = M["IND"]
        sim = self.disease_sim(dis)
        if hide_self: sim[dis] = 0.0
        if exclude is not None and len(exclude): sim[np.asarray(list(exclude), dtype=int)] = 0.0
        out["dis_transfer"] = np.asarray(IND @ sim).ravel()[D]
        prof = np.asarray(M["DTn"].T @ np.asarray(IND @ sim).ravel()).ravel()   # target profile of drugs used in similar diseases
        out["drug_transfer"] = np.asarray(M["DTn"] @ _unit(prof)).ravel()[D]
        out["txgnn"] = self.txgnn_scores(dis)
        # ---------------- external layers (zero-filled when a layer is absent, so the model never sees NaN)
        z = np.zeros(len(D), np.float32)
        S = M.get("STRING")
        out["string_prox"] = tgt(np.asarray(S @ gvec).ravel() * M["idf"]) if S is not None else z
        HET = M.get("HET") or {}
        hb = HET.get("binds")
        if hb is not None:
            nb = np.sqrt(np.maximum(np.asarray((hb > 0).sum(1)).ravel(), 1)).astype(np.float32)
            out["het_binds"] = (np.asarray(hb @ gvec).ravel() / nb)[D]
            both = ((M["DT"] > 0).multiply(hb > 0))
            agree = np.asarray(both.sum(1)).ravel()
            tot = np.maximum(np.asarray((M["DT"] > 0).sum(1)).ravel(), 1)
            out["kg_consensus"] = ((agree / tot) * np.log1p(agree))[D].astype(np.float32)
        else:
            out["het_binds"] = z; out["kg_consensus"] = z
        # ---------------- chemical structure, as the molecular sibling of drug_transfer
        # drug_transfer asks "does this drug hit the targets of the drugs used in similar diseases?".
        # This asks the same question of the MOLECULE: is it the same kind of chemical matter? The reference
        # set is drawn from SIMILAR diseases, never from this one, so the disease's own labels cannot leak in,
        # and reference_similarity() refuses to let a molecule score against itself.
        out["chem_similarity"] = self._chem(np.asarray(IND @ sim).ravel()) if self.chem is not None else z
        # ---------------- protein domain architecture: the sequence-family sibling of ppi_proximity.
        # ppi_proximity asks "does the drug's target INTERACT with a disease gene?". This asks "is it the
        # same KIND of protein?" - which is the classical route to an off-target hypothesis the graph has
        # not already written down, and the one that puts imatinib on KIT from ABL1.
        out["domain_share"] = tgt(self._domain(gvec) * M["idf"]) if self._domA is not None else z
        # ---------------- direction. Absent signatures -> zeros AND support 0, never a confident zero.
        if self.sig is not None:
            out["sig_reverse"], out["target_direction"], out["_support"], out["_sig_how"] = self.sig.disease_channels(dis, exclude)
        else:
            out["sig_reverse"] = z; out["target_direction"] = z; out["_support"] = 0.0; out["_sig_how"] = "unavailable"
        return out

    # ---------------------------------------------------------------- protein domains
    def _domain(self, gvec: np.ndarray) -> np.ndarray:
        """Spread a gene weight across every protein sharing its domain architecture (L2-normalised)."""
        A = self._domA
        return np.asarray(A @ (A.T @ gvec)).ravel().astype(np.float32)

    # ---------------------------------------------------------------- molecular structure
    N_CHEM_REF = 60          # how many of the highest-weighted transfer drugs form the reference set

    def _chem(self, drug_weight: np.ndarray, top=3) -> np.ndarray:
        """Tanimoto of every drug to the best-supported drugs of similar diseases.

        drug_weight is a vector over ALL concepts (the output of IND @ disease_similarity), so the reference
        set is "the drugs that treat the diseases most like this one", weighted by how strongly.
        """
        z = np.zeros(len(self.drugs), np.float32)
        if self.chem is None: return z
        nz = np.flatnonzero(drug_weight)
        if not len(nz): return z
        nz = nz[np.argsort(-drug_weight[nz])][: self.N_CHEM_REF * 3]
        refs = [int(c) for c in nz if int(c) in self.chem.idx][: self.N_CHEM_REF]
        if not refs: return z
        w = {int(c): float(drug_weight[int(c)]) for c in refs}
        mx = max(w.values()) or 1.0
        w = {k: 0.5 + 0.5 * (v / mx) for k, v in w.items()}     # never zero a reference out entirely
        return self.chem.reference_similarity(refs, kind="morgan", top=top, weights=w)

    def _chem_drug(self, drug: int, hide=None) -> np.ndarray:
        """Drug direction: score every disease by how chemically like this drug its own drugs are.

        Reported as a mean over the disease's indicated drugs rather than a top-k, because a disease can have
        one drug or two hundred and a top-3 would make the sparse ones look artificially strong. The query
        molecule is zeroed out of its own row, and any disease in `hide` is zeroed, so neither the drug's
        identity nor a held-out label can come back through this channel.
        """
        M = self.M; X = self.diseases
        z = np.zeros(len(X), np.float32)
        s = self.chem.similarity_vector(int(drug), kind="morgan")
        if s is None: return z                                  # biologic, or no structure: honest zero
        full = np.zeros(M["N"], np.float32)
        full[self.chem.rows] = s
        full[int(drug)] = 0.0
        IND = (M["IND"] > 0).astype(np.float32)
        num = np.asarray(IND.T @ full).ravel()
        den = np.maximum(np.asarray(IND.T @ (full > 0).astype(np.float32)).ravel(), 1.0)
        v = (num / den)[X].astype(np.float32)
        if hide is not None and len(hide):
            pos = {int(c): i for i, c in enumerate(X)}
            for x in hide:
                i = pos.get(int(x))
                if i is not None: v[i] = 0.0
        return v

    # ------------------------------------------------ drug -> disease (the same evidence, transposed)
    def raw_drug(self, drug: int, hide=None) -> dict:
        """Score every disease for one drug. Each channel is the mirror image of its disease-side form, so the
        two directions ask the same questions and stay comparable."""
        M = self.M; X = self.diseases
        t = np.zeros(M["N"], np.float32)
        tg = M["DT"][drug].indices
        t[tg] = 1.0; t *= M["idf"]
        out = {}
        dg = lambda w: np.asarray(M["DG"] @ w).ravel()[X] / self.sq_g
        out["gene_direct"] = dg(t)
        out["ppi_proximity"] = dg(np.asarray(M["GG"] @ t).ravel() * M["idf"])
        for ch, key in (("pathway", "PG"), ("go_bp", "BG"), ("go_mf", "MG"), ("go_cc", "CG"), ("tissue", "AG")):
            out[ch] = dg(_share(M[key], t) * M["idf"])
        xg = np.asarray(M["XD"] @ np.zeros(M["N"], np.float32)).ravel()
        ex = np.asarray(M["XG"] @ t).ravel()                       # exposures touching the drug's targets
        out["exposure"] = np.asarray(M["XD"].T @ ex).ravel()[X]
        pin = np.asarray(M["PIND"][drug].todense()).ravel()
        padr = np.asarray(M["PADR"][drug].todense()).ravel()
        out["pheno_treat"] = np.asarray(M["DP"] @ pin).ravel()[X]
        out["pheno_adr"] = np.asarray(M["DP"] @ padr).ravel()[X]
        known = np.asarray(M["IND"][drug].todense()).ravel()       # diseases this drug already treats
        kn = known.nonzero()[0]
        if hide is not None and len(hide):
            h = set(int(x) for x in hide)
            kn = np.array([int(x) for x in kn if int(x) not in h], dtype=int)   # evaluation: these are the labels
        if len(kn):
            prof = np.asarray(M["DGn"][kn].sum(0)).ravel() + np.asarray(M["DPn"][kn].sum(0)).ravel()
            sim = (np.asarray(M["DGn"] @ _unit(prof)).ravel() + np.asarray(M["DPn"] @ _unit(prof)).ravel()) / 2.0
            sim[kn] = 0.0
            if hide is not None:
                for x in hide: sim[int(x)] = 0.0
            out["dis_transfer"] = sim[X]
        else:
            out["dis_transfer"] = np.zeros(len(X), np.float32)
        dsim = np.asarray(M["DTn"] @ M["DTn"][drug].T.todense()).ravel(); dsim[drug] = 0.0
        out["drug_transfer"] = np.asarray(M["IND"].T @ dsim).ravel()[X]
        out["txgnn"] = self.txgnn_drug(drug)
        z = np.zeros(len(X), np.float32)
        S = M.get("STRING")
        out["string_prox"] = dg(np.asarray(S @ t).ravel() * M["idf"]) if S is not None else z
        HET = M.get("HET") or {}
        hb = HET.get("binds")
        if hb is not None:
            hv = np.zeros(M["N"], np.float32); hv[hb[drug].indices] = 1.0
            out["het_binds"] = dg(hv * M["idf"])
            agree = len(set(M["DT"][drug].indices.tolist()) & set(hb[drug].indices.tolist()))
            out["kg_consensus"] = np.full(len(X), float(agree) / max(len(M["DT"][drug].indices), 1), np.float32)
        else:
            out["het_binds"] = z; out["kg_consensus"] = z
        # ---------------- chemical structure, mirrored: how like this MOLECULE are the drugs each disease
        # already uses? One Tanimoto pass over the pool, then averaged per disease through IND. The drug
        # itself is removed from every reference set, and `hide` removes the held-out indications too, so
        # the evaluation split survives into the structural channel as well.
        out["chem_similarity"] = self._chem_drug(drug, hide=hide) if self.chem is not None else z
        out["domain_share"] = dg(self._domain(t) * M["idf"]) if self._domA is not None else z
        dpos_ = self._drug_pos.get(int(drug)) if self.sig is not None else None
        if dpos_ is not None:
            out["sig_reverse"], out["target_direction"], out["_support"] = self.sig.drug_channels(dpos_)
        else:
            out["sig_reverse"] = z; out["target_direction"] = z; out["_support"] = np.zeros(len(X), np.float32)
        return out

    # ---------------------------------------------------------------- molecular structure
    N_CHEM_REF = 60          # how many of the highest-weighted transfer drugs form the reference set

    def _chem(self, drug_weight: np.ndarray, top=3) -> np.ndarray:
        """Tanimoto of every drug to the best-supported drugs of similar diseases.

        drug_weight is a vector over ALL concepts (the output of IND @ disease_similarity), so the reference
        set is "the drugs that treat the diseases most like this one", weighted by how strongly.
        """
        z = np.zeros(len(self.drugs), np.float32)
        if self.chem is None: return z
        nz = np.flatnonzero(drug_weight)
        if not len(nz): return z
        nz = nz[np.argsort(-drug_weight[nz])][: self.N_CHEM_REF * 3]
        refs = [int(c) for c in nz if int(c) in self.chem.idx][: self.N_CHEM_REF]
        if not refs: return z
        w = {int(c): float(drug_weight[int(c)]) for c in refs}
        mx = max(w.values()) or 1.0
        w = {k: 0.5 + 0.5 * (v / mx) for k, v in w.items()}     # never zero a reference out entirely
        return self.chem.reference_similarity(refs, kind="morgan", top=top, weights=w)

    def _chem_drug(self, drug: int, hide=None) -> np.ndarray:
        """Drug direction: score every disease by how chemically like this drug its own drugs are.

        Reported as a mean over the disease's indicated drugs rather than a top-k, because a disease can have
        one drug or two hundred and a top-3 would make the sparse ones look artificially strong. The query
        molecule is zeroed out of its own row, and any disease in `hide` is zeroed, so neither the drug's
        identity nor a held-out label can come back through this channel.
        """
        M = self.M; X = self.diseases
        z = np.zeros(len(X), np.float32)
        s = self.chem.similarity_vector(int(drug), kind="morgan")
        if s is None: return z                                  # biologic, or no structure: honest zero
        full = np.zeros(M["N"], np.float32)
        full[self.chem.rows] = s
        full[int(drug)] = 0.0
        IND = (M["IND"] > 0).astype(np.float32)
        num = np.asarray(IND.T @ full).ravel()
        den = np.maximum(np.asarray(IND.T @ (full > 0).astype(np.float32)).ravel(), 1.0)
        v = (num / den)[X].astype(np.float32)
        if hide is not None and len(hide):
            pos = {int(c): i for i, c in enumerate(X)}
            for x in hide:
                i = pos.get(int(x))
                if i is not None: v[i] = 0.0
        return v

    def txgnn_drug(self, drug: int) -> np.ndarray:
        if self.tx is None: return np.zeros(len(self.diseases), np.float32)
        t = self.tx
        if drug not in getattr(t, "drug_set", set()): return np.zeros(len(self.diseases), np.float32)
        u = t.h[drug] * t.v_ind
        s = t.hz @ u
        pos = {int(c): i for i, c in enumerate(t.dis_idx)}
        out = np.zeros(len(self.diseases), np.float32)
        for i, c in enumerate(self.diseases):
            j = pos.get(int(c))
            if j is not None: out[i] = s[j]
        return out

    def features_aug_drug(self, drug: int, hide=None):
        """z-scored channels over diseases + the disease-side priors (how much the graph already knows)."""
        r = self.raw_drug(drug, hide=hide)
        Z = np.stack([self.null_d.z(r[c]) * (-1.0 if c in PENALTY else 1.0) for c in CHANNELS], 1)
        def pds(v):
            v = np.log1p(np.clip(v, 0, None)); sd = v.std()
            return ((v - v.mean()) / sd if sd > 1e-9 else v * 0).astype(np.float32)
        extra = np.stack([self.prior_ndrug, self.prior_ngene, pds(r["gene_direct"]), pds(r["dis_transfer"]),
                          pds(r["pheno_treat"]), (Z > 1.5).sum(1).astype(np.float32) / 3.0], 1)
        return np.concatenate([Z, extra], 1).astype(np.float32), r

    def disease_sim(self, dis: int) -> np.ndarray:
        """cosine similarity to other diseases over gene AND phenotype profiles (multi-layer)."""
        M = self.M
        sg = np.asarray(M["DGn"] @ M["DGn"][dis].T.todense()).ravel()
        sp_ = np.asarray(M["DPn"] @ M["DPn"][dis].T.todense()).ravel()
        s = 0.5 * sg + 0.5 * sp_
        s[s < 0.05] = 0.0                       # keep it sparse / drop noise
        return s.astype(np.float32)

    def txgnn_scores(self, dis: int) -> np.ndarray:
        if self.tx is None or dis not in getattr(self.tx, "dpos", {}): return np.zeros(len(self.drugs), np.float32)
        t = self.tx
        z = t.hz[t.dpos[dis]]
        s = t.h[t.drug_idx] * t.v_ind @ z
        order = {int(c): i for i, c in enumerate(t.drug_idx)}
        out = np.zeros(len(self.drugs), np.float32)
        for i, c in enumerate(self.drugs):
            j = order.get(int(c))
            if j is not None: out[i] = s[j]
        return out

    def features_aug(self, dis: int, exclude=None):
        """z-scored channels + explicit confounder/prior features.

        The degree prior is a strong predictor AND the main confounder. Hiding it (pure degree-matched z-scores)
        throws away real signal; so it is handed to the combiner as its own feature, which lets the fitted model
        use it where it helps while the per-channel z-scores still carry the degree-independent biology. The
        reported headline metric is lift OVER this prior, so it cannot flatter the composite.
        """
        Z, r = self.features(dis, exclude=exclude)
        M = self.M; D = self.drugs
        def pds(v):
            v = np.log1p(np.clip(v, 0, None)); sd = v.std()
            return ((v - v.mean()) / sd if sd > 1e-9 else v * 0).astype(np.float32)
        extra = np.stack([self.prior_nind, self.prior_ntarget, pds(r["gene_direct"]), pds(r["dis_transfer"]),
                          pds(r["pheno_treat"]), (Z > 1.5).sum(1).astype(np.float32) / 3.0], 1)
        return np.concatenate([Z, extra], 1).astype(np.float32), r

    def features(self, dis: int, exclude=None) -> tuple[np.ndarray, dict]:
        """z-scored channel matrix (n_drugs x n_channels) + raw values for display."""
        r = self.raw(dis, exclude=exclude)
        Z = np.stack([self.null.z(r[c]) * (-1.0 if c in PENALTY else 1.0) for c in CHANNELS], 1)
        return Z.astype(np.float32), r
