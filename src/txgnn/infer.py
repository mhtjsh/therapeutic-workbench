"""Inference over a trained run directory: rank drugs for a disease / diseases for a drug, with explanations of ranking context.
All outputs are HYPOTHESES (computational predictions)."""
from __future__ import annotations
import json, os, pickle
import numpy as np

class TxGNNInfer:
    def __init__(self, run_dir: str):
        self.dir = run_dir
        self.h = np.load(f"{run_dir}/h.npy").astype(np.float32)
        self.hz = np.load(f"{run_dir}/hz_dis.npy").astype(np.float32)
        self.dis_idx = np.load(f"{run_dir}/dis_idx.npy"); self.drug_idx = np.load(f"{run_dir}/drug_idx.npy")
        rv = np.load(f"{run_dir}/rel_vec.npy"); meta = pickle.load(open(f"{run_dir}/concepts.pkl", "rb"))
        st = __import__("torch").load(f"{run_dir}/model.pt", map_location="cpu")
        self.r_ind, self.r_con = int(st["R_IND"]), int(st["R_CON"]); self.v_ind, self.v_con = rv[self.r_ind], rv[self.r_con]
        self.concepts = meta["concepts"]
        self.dpos = {int(c): i for i, c in enumerate(self.dis_idx)}
        self.drug_set = set(map(int, self.drug_idx))
        pos = np.load(f"{run_dir}/train_pos.npy"); neg = np.load(f"{run_dir}/neg.npy")
        self.pos_by_dis, self.pos_by_drug, self.neg_by_dis, self.neg_by_drug = {}, {}, {}, {}
        for dr, di in pos: self.pos_by_dis.setdefault(int(di), set()).add(int(dr)); self.pos_by_drug.setdefault(int(dr), set()).add(int(di))
        for dr, di in neg: self.neg_by_dis.setdefault(int(di), set()).add(int(dr)); self.neg_by_drug.setdefault(int(dr), set()).add(int(di))
        self.metrics = json.load(open(f"{run_dir}/metrics.json")) if os.path.exists(f"{run_dir}/metrics.json") else {}
        # concept lookup by KG node id
        self.concept_of_id = {i: ci for ci, c in enumerate(self.concepts) for i in c[2]}
        self.drug_logits = self.h[self.drug_idx] * self.v_ind

    def concept_for_ids(self, ids):
        for i in ids:
            if i in self.concept_of_id: return self.concept_of_id[i]
        return None

    def name(self, c): return self.concepts[c][1]
    def ids(self, c): return self.concepts[c][2]

    def rank_drugs(self, disease_ids, k=50):
        cs = {self.concept_for_ids([i]) for i in disease_ids} - {None}
        out = []
        for c in cs:
            if c not in self.dpos: continue
            z = self.hz[self.dpos[c]]; s = self.drug_logits @ z
            con = self.h[self.drug_idx] * self.v_con @ z
            known = self.pos_by_dis.get(c, set()); ctr = self.neg_by_dis.get(c, set())
            order = np.argsort(-s); n = len(s); rank = np.empty(n, int); rank[order] = np.arange(1, n + 1)
            for j in order:
                dc = int(self.drug_idx[j])
                if dc in known: continue
                out.append({"drug_concept": dc, "drug": self.name(dc), "drug_ids": self.ids(dc)[:6], "score": float(s[j]), "rank": int(rank[j]),
                            "percentile": float(100.0 * (1 - (rank[j] - 1) / n)), "contraindication_score": float(con[j]),
                            "known_contraindication": dc in ctr, "disease_concept": c, "disease": self.name(c)})
                if len(out) >= k: break
        return sorted(out, key=lambda r: r["rank"])[:k]

    def rank_diseases(self, drug_ids, k=50):
        cs = {self.concept_for_ids([i]) for i in drug_ids} - {None}
        out = []
        for c in cs:
            if c not in self.drug_set: continue
            u = self.h[c] * self.v_ind; s = self.hz @ u
            known = self.pos_by_drug.get(c, set()); ctr = self.neg_by_drug.get(c, set())
            order = np.argsort(-s); n = len(s); rank = np.empty(n, int); rank[order] = np.arange(1, n + 1)
            for j in order:
                dc = int(self.dis_idx[j])
                if dc in known: continue
                out.append({"disease_concept": dc, "disease": self.name(dc), "disease_ids": self.ids(dc)[:6], "score": float(s[j]), "rank": int(rank[j]),
                            "percentile": float(100.0 * (1 - (rank[j] - 1) / n)), "known_contraindication": dc in ctr, "drug_concept": c, "drug": self.name(c)})
                if len(out) >= k: break
        return sorted(out, key=lambda r: r["rank"])[:k]

    def pair_score(self, drug_c, dis_c):
        s = float(self.h[drug_c] * self.v_ind @ self.hz[self.dpos[dis_c]]); return s
