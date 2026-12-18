"""Confounder detection for a drug-disease hypothesis.

A high composite score is not evidence if something other than biology explains it. For every candidate we run
explicit tests for the failure modes documented in the KG-repurposing literature, and return the ones that fire.
These are reported next to the score and also down-weight the decision policy.

  degree_prior      a degree-only "edge prior" explains the rank (Zietz/Bonner/Sosa: hub nodes rank high anywhere)
  ontology_leak     a parent/child of this disease already lists the drug -> relabelling, not repurposing
  comorbidity       the score collapses when one similar disease is removed -> backdoor D <- D' -> drug
  hub_gene          the gene evidence rests on promiscuous genes (CYPs, ALB, TP53) rather than specific ones
  single_source     the target evidence rests on ONE curated graph. Now that Hetionet (independently curated,
                    BindingDB-derived) is merged, a drug-gene edge asserted by both graphs is genuine
                    replication, while one asserted only by OptimusKG is a single curator's call.
  single_channel    one channel carries the whole composite -> no corroboration across evidence types
  adr_conflict      the drug is recorded as CAUSING the disease's phenotypes
  contraindicated   the KG records an explicit contraindication
"""
from __future__ import annotations
import numpy as np

FLAGS = ["degree_prior", "ontology_leak", "comorbidity", "hub_gene", "single_source",
         "single_channel", "adr_conflict", "contraindicated"]


class Confounders:
    def __init__(self, M, bank):
        self.M = M; self.bank = bank
        self.hub_cut = np.quantile(M["gene_dis_deg"][M["gene_dis_deg"] > 0], 0.95)

    def family(self, dis: int) -> set[int]:
        """the disease itself plus its ontology parents and children"""
        M = self.M
        kids = set(M["DDO"][dis].indices.tolist())
        par = set(M["DDO"][:, dis].tocoo().row.tolist())
        return {dis} | kids | par

    def analyse(self, dis: int, drug_rows: np.ndarray, Z: np.ndarray, raw: dict, prob: np.ndarray) -> list[dict]:
        """drug_rows: indices into bank.drugs for the candidates we are reporting."""
        M = self.M; D = self.bank.drugs
        fam = self.family(dis)
        sim = self.bank.disease_sim(dis); sim[dis] = 0
        top_sim = np.argsort(-sim)[:25]
        IND = M["IND"]
        gvec = np.asarray(M["DG"][dis].todense()).ravel()
        dis_genes = set(gvec.nonzero()[0].tolist())
        phen = set(M["DP"][dis].indices.tolist())
        # degree-only edge prior: P(edge) ~ #indications of drug x #drugs of disease
        prior = np.log1p(M["drug_nind"][D]); prior_rank = (-prior).argsort().argsort()
        comp_rank = (-prob).argsort().argsort()
        out = []
        for r in drug_rows:
            c = int(D[r]); f = {}
            # --- degree prior
            if prior_rank[r] < 0.02 * len(D) and comp_rank[r] >= prior_rank[r]:
                f["degree_prior"] = f"ranks in the top 2% by number of existing indications ({int(M['drug_nind'][c])}) alone"
            # --- ontology leak
            leak = [d for d in fam if d != dis and IND[c, d] > 0]
            if leak:
                f["ontology_leak"] = "already indicated for " + ", ".join(M["concepts"][d][1] for d in leak[:3]) + " (ontology neighbour of this disease)"
            # --- comorbidity / backdoor: which similar disease carries dis_transfer
            contrib = [(float(sim[d] * IND[c, d]), d) for d in top_sim if IND[c, d] > 0]
            contrib.sort(reverse=True)
            if contrib:
                tot = sum(x for x, _ in contrib)
                if tot > 0 and contrib[0][0] / tot > 0.6 and len(contrib) <= 2:
                    f["comorbidity"] = f"transfer evidence comes almost entirely from one similar disease: {M['concepts'][contrib[0][1]][1]}"
            # --- hub genes
            tg = M["DT"][c].indices
            shared = [g for g in tg if g in dis_genes]
            if shared:
                hub = [g for g in shared if M["gene_dis_deg"][g] >= self.hub_cut]
                if len(hub) == len(shared) and shared:
                    f["hub_gene"] = "shared genes are all highly promiscuous (" + ", ".join(M["concepts"][g][1] for g in hub[:3]) + ")"
            # --- adverse-reaction conflict
            adr = set(M["PADR"][c].indices.tolist()) & phen
            if adr:
                f["adr_conflict"] = "recorded as causing " + ", ".join(M["concepts"][p][1] for p in list(adr)[:3])
            if M["CON"][c, dis] > 0 or (set(M["PCON"][c].indices.tolist()) & phen):
                f["contraindicated"] = "explicit contraindication recorded in the graph"
            # --- single source: does any INDEPENDENT graph replicate this drug's target edges?
            het = (M.get("HET") or {}).get("binds")
            if het is not None and len(tg):
                shared = set(tg.tolist()) & set(het[c].indices.tolist())
                if not shared:
                    f["single_source"] = ("no independent graph replicates this drug's targets "
                                          "(OptimusKG only; Hetionet/BindingDB does not list them)")
            # --- single channel
            z = Z[r]; pos = np.clip(z, 0, None)
            if pos.sum() > 0 and pos.max() / pos.sum() > 0.75:
                f["single_channel"] = "supported by only one evidence channel"
            out.append({"flags": f, "n_flags": len(f)})
        return out

    @staticmethod
    def penalty(flags: dict) -> float:
        """multiplicative trust factor applied to the calibrated probability"""
        w = {"contraindicated": 0.25, "adr_conflict": 0.55, "ontology_leak": 0.5, "degree_prior": 0.7,
             "comorbidity": 0.75, "hub_gene": 0.8, "single_channel": 0.85, "single_source": 0.9}
        p = 1.0
        for k in flags: p *= w.get(k, 1.0)
        return p
