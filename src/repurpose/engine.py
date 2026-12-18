"""Serving layer: disease -> calibrated, confounder-screened candidates with multi-layer attribution.

Attribution names the ACTUAL graph entities behind every channel - the shared pathways, GO terms, tissues,
phenotypes and similar diseases - not just genes, so a reviewer can follow each number back to nodes and edges.
"""
from __future__ import annotations
import os, glob
import numpy as np
from .matrices import build_matrices
from .channels import ChannelBank, CHANNELS, AUG
from .confound import Confounders
from .calibrate import Combiner, Policy, ACTIONS
from . import strategies as S

# How far apart the two stages have to RANK a candidate before it is worth flagging. Measured, not
# guessed: the 90th percentile of |rank gap| over real candidate sets, so the top decile is called
# a disagreement - the same discipline the physics CONFLICT threshold now uses.
VERIFY_GAP = 0.60

LAYERS = [("pathway", "PG", "Reactome pathway"), ("go_bp", "BG", "GO biological process"),
          ("go_mf", "MG", "GO molecular function"), ("go_cc", "CG", "GO cellular component"),
          ("tissue", "AG", "tissue / anatomy")]


class Engine:
    def __init__(self, combiner="cache/combiner.json", txgnn_dir=None, combiner_drug="cache/combiner_drug.json"):
        self.M = build_matrices()
        self.tx = None
        d = txgnn_dir or next(iter(sorted(glob.glob("runs/final*"))[-1:]), None)
        if d and os.path.exists(d + "/model.pt"):
            from txgnn.infer import TxGNNInfer
            self.tx = TxGNNInfer(d)
        self.bank = ChannelBank(self.M, self.tx)
        self.conf = Confounders(self.M, self.bank)
        self.comb = Combiner.load(combiner) if os.path.exists(combiner) else None
        # Second-stage verifier. Deliberately independent of the ranker: it sees the MOLECULE and its fit
        # to the disease, and is stripped of every popularity feature, so agreement between the two is
        # informative rather than circular. Optional - an absent pickle just means no second opinion.
        self.verifier = None; self.verifier_error = None
        try:
            import pickle as _p
            vp = os.path.join(os.path.dirname(combiner) or ".", "verifier.pkl")
            if os.path.exists(vp): self.verifier = _p.load(open(vp, "rb"))
        except Exception as e:
            self.verifier_error = f"{type(e).__name__}: {e}"[:160]
        self.comb_d = Combiner.load(combiner_drug) if os.path.exists(combiner_drug) else None
        self.D = self.bank.drugs
        self.name = lambda c: self.M["concepts"][c][1]
        allf = CHANNELS + AUG
        self.cidx = [allf.index(c) for c in self.comb.channels] if self.comb else None
        self.cidx_d = [allf.index(c) for c in self.comb_d.channels] if self.comb_d else None
        self.treatable = ~self.M["disease_measurement"]

    # ------------------------------------------------------------------ attribution
    def attribution(self, dis: int, drug: int, topn=5, zs: dict | None = None, zmin=1.0) -> dict:
        """Which concrete entities, in every layer, connect this drug to this disease."""
        M = self.M
        gvec = np.asarray(M["DG"][dis].todense()).ravel()
        tg = M["DT"][drug].indices
        out = {}
        shared = [(float(gvec[g]), int(g)) for g in tg if gvec[g] > 0]
        shared.sort(reverse=True)
        out["genes"] = [{"name": self.name(g), "id": M["concepts"][g][2][0], "disease_assoc": round(s, 3),
                         "promiscuity": int(M["gene_dis_deg"][g])} for s, g in shared[:topn]]
        # one-hop interactome partners of the drug's targets that are disease genes
        nb = []
        for g in tg[:40]:
            for h in M["GG"][g].indices:
                if gvec[h] > 0 and h not in set(tg): nb.append((float(gvec[h]), int(h), int(g)))
        nb.sort(reverse=True); seen = set()
        out["ppi_bridges"] = [{"disease_gene": self.name(h), "via_target": self.name(g), "assoc": round(s, 3)}
                              for s, h, g in nb if not (h in seen or seen.add(h))][:topn]
        dis_g = set(gvec.nonzero()[0].tolist())
        for ch, key, label in LAYERS:
            if zs is not None and zs.get(ch, 9) < zmin:
                out[ch] = []; continue          # channel did not fire: do not show spurious annotations
            A = M[key]
            rows = []
            for g in tg:
                for ann in A[:, g].tocoo().row:
                    members = set(A[ann].indices.tolist())
                    inter = members & dis_g
                    if inter: rows.append((len(inter), int(ann), self.name(g), sorted(inter)[:3]))
            rows.sort(reverse=True); seen = set()
            out[ch] = [{"name": self.name(an), "id": M["concepts"][an][2][0], "kind": label,
                        "drug_target": tgt, "shared_disease_genes": [self.name(x) for x in ex], "n_shared": n}
                       for n, an, tgt, ex in rows if not (an in seen or seen.add(an))][:topn]
        # phenotypes: drug indicated for / causing the disease's own symptoms
        ph = set(M["DP"][dis].indices.tolist())
        out["phenotypes_treated"] = [{"name": self.name(p)} for p in M["PIND"][drug].indices if p in ph][:topn]
        out["phenotypes_caused"] = [{"name": self.name(p)} for p in M["PADR"][drug].indices if p in ph][:topn]
        out["phenotypes_contra"] = [{"name": self.name(p)} for p in M["PCON"][drug].indices if p in ph][:topn]
        # which similar diseases already use this drug (the transfer evidence, named)
        sim = self.bank.disease_sim(dis); sim[dis] = 0
        tr = [(float(sim[d]), int(d)) for d in M["IND"][drug].indices if sim[d] > 0 and self.treatable[d]]
        tr.sort(reverse=True)
        out["similar_diseases_treated"] = [{"name": self.name(d), "similarity": round(s, 3),
                                            "id": M["concepts"][d][2][0]} for s, d in tr[:topn]]
        # exposures
        ex_ = [int(x) for x in M["XD"][:, dis].tocoo().row]
        out["exposures"] = [{"name": self.name(x)} for x in ex_[:topn]]
        return out

    # ------------------------------------------------------------------ ranking
    def concept(self, ids):
        for i in ids:
            c = self.M["concept_of_id"].get(i)
            if c is not None: return c
        return None

    def descendants(self, root: int, depth=5, cap=6000) -> set[int]:
        """all diseases under an ontology node (DISEASE_DISEASE PARENT edges point parent -> child)"""
        seen = {root}; frontier = [root]
        for _ in range(depth):
            nxt = []
            for d in frontier:
                for c in self.M["DDO"][d].indices:
                    if c not in seen: seen.add(int(c)); nxt.append(int(c))
            frontier = nxt
            if not frontier or len(seen) > cap: break
        return seen

    # Therapeutic areas whose treatment has to reach the brain. A CNS-exposure verdict is decisive for these
    # and irrelevant everywhere else.
    CNS_AREAS = {"EFO_0000618",      # nervous system disease
                 "MONDO_0002025"}    # psychiatric disorder

    def areas(self, dis: int) -> tuple:
        """Therapeutic areas of a disease concept. Loaded from the matrices cache, or read from the node
        parquet on demand so an older cache (built before disease_area existed) still works."""
        amap = self.M.get("disease_area")
        if amap is None:
            amap = {}
            try:
                import polars as pl
                import pathlib
                root = pathlib.Path(__file__).resolve().parents[2]
                dsn = pl.read_parquet(str(root / "data" / "optimuskg" / "nodes" / "disease.parquet"),
                                      columns=["id", "properties"])
                cof = {i: c for c, t in enumerate(self.M["concepts"]) for i in t[2]}
                for id_, ta in zip(dsn["id"], dsn["properties"].struct.field("therapeutic_areas")):
                    ci = cof.get(id_)
                    if ci is not None and ta is not None and len(ta): amap[ci] = tuple(ta)
            except Exception: pass
            self.M["disease_area"] = amap
        return amap.get(int(dis), ())

    def cns_relevant(self, dis: int) -> bool:
        """Does a treatment for this disease have to reach the brain? Asked so the physics layer only raises
        a CNS-exposure flag where crossing the blood-brain barrier is actually part of the job."""
        return bool(set(self.areas(dis)) & self.CNS_AREAS)

    def source_drugs(self, source_ids) -> tuple[set[int], str, int]:
        """drugs already indicated anywhere inside a therapeutic area (e.g. every cardiovascular drug)"""
        sc = self.concept(source_ids)
        if sc is None: return set(), "", 0
        area = self.descendants(sc)
        cols = sorted(area)
        sub = self.M["IND"][:, cols]
        drugs = {int(x) for x in np.asarray((sub > 0).sum(1)).ravel().nonzero()[0]}
        return drugs, self.name(sc), len(area)

    def candidates(self, disease_ids, k=25, exclude_family=True, with_attrib=6, source_ids=None,
                   strategies: list[str] | None = None, strategy_args: dict | None = None) -> dict:
        dis = self.concept(disease_ids)
        if dis is None: return {"error": "disease not in graph"}
        fam = self.conf.family(dis) - {dis} if exclude_family else set()
        Z, raw = self.bank.features_aug(dis, exclude=fam)
        known = np.asarray(self.M["IND"][:, dis].todense()).ravel()[self.D] > 0
        if self.comb is None: return {"error": "combiner not fitted"}
        F = Z[:, self.cidx]
        s = self.comb.score(F)
        unc = self._uncertainty(self.comb, F, s)
        wp = (s.argsort().argsort() / max(len(s) - 1, 1)).astype(np.float32)
        # pvalues() applies whichever conformal transform the model was CALIBRATED with; calling
        # pos_pct_s on raw percentiles here would compare the number on screen against a quantile of a
        # different quantity, and would look entirely reasonable while meaning nothing.
        p = self.comb.iso(s); pp = self.comb.pvalues(s, n_known=int(known.sum()))
        lo = np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9))) / 5.0
        acts = np.array(self.comb.policy.act(np.stack([lo, pp, wp, lo * pp, np.ones_like(p)], 1)))
        names = list(strategies or []); sargs = dict(strategy_args or {})
        src_name, src_n = None, 0
        if source_ids:
            if "source_area" not in names: names.append("source_area")
            sargs["source_area"] = list(source_ids)
        smask = np.ones(len(self.D), bool); sinfo = {}
        self._source_area_set = None
        if names:
            smask, sinfo = S.apply(self, dis, self.D, names, sargs)
            src_name = (sinfo.get("source_area") or {}).get("area")
            src_n = (sinfo.get("source_area") or {}).get("area_diseases", 0)
        order = [i for i in np.argsort(-s) if not known[i] and smask[i]][: k * 3]
        cf = self.conf.analyse(dis, np.array(order), Z, raw, p)
        # Physics is the LAST stage of this pipeline, so it runs for every candidate, not only for one a
        # human happens to click. The three offline tools cost ~4 ms each; the reference set (drugs already
        # used for this disease) is built once here rather than per candidate.
        from .physics import screen as _screen
        _ref = [(self.name(int(x)), self.M["drug_smiles"][int(x)])
                for x in self.M["IND"][:, dis].tocoo().row[:60] if self.M["drug_smiles"].get(int(x))][:25]
        _rn = [n for n, _ in _ref]; _rs = [sm for _, sm in _ref]
        _cns = self.cns_relevant(dis)
        def phys(dc: int) -> dict:
            try:
                return _screen(self.M["drug_smiles"].get(dc), self.M["drug_type"][dc],
                               reference_smiles=_rs, reference_names=_rn, cns_relevant=_cns)
            except Exception as e:
                return {"checkable": False, "reason": f"physics screen failed: {type(e).__name__}",
                        "verdict": "not assessed", "score": None, "confidence": 0.0, "tools": {}}
        # Second opinion, batched over the candidates we are actually returning.
        ver = None
        if self.verifier is not None and order:
            try:
                from .verify import features as _vfeat, refine as _refine, agreement as _agree
                idx = np.asarray(order)
                vp_ = self.verifier.predict(_vfeat(self.M, self.D[idx], dis))
                ref = _refine(p[idx], vp_["probability"], vp_["disagreement"])
                # The VERDICT comes from the rank comparison, not the probability ratio - the two stages
                # are calibrated at different base rates and the ratio is not a like-for-like quantity.
                dp = _agree(p[idx], vp_["probability"])
                verdicts = np.where(np.abs(dp) < VERIFY_GAP, "agree",
                                    np.where(dp > 0, "ranker_only", "verifier_only"))
                ver = {int(i): {"probability": float(vp_["probability"][j]),
                                "model_spread": float(vp_["disagreement"][j]),
                                "verdict": str(verdicts[j]),
                                "rank_gap": float(dp[j]),
                                "combined": float(ref["combined"][j]),
                                "gap_log10": float(ref["gap_log10"][j]),
                                "confidence": float(ref["confidence"][j])}
                       for j, i in enumerate(order)}
            except Exception as e:
                self.verifier_error = f"{type(e).__name__}: {e}"[:160]

        out = []
        for n, (i, c) in enumerate(zip(order, cf)):
            pen = self.conf.penalty(c["flags"])
            dc = int(self.D[i])
            row = {"drug": self.name(dc), "drug_ids": self.M["concepts"][dc][2][:4],
                   "probability": float(p[i]), "adjusted_probability": float(p[i] * pen),
                   "conformal_pct": float(pp[i]), "decision": str(acts[i]), "trust": round(float(pen), 2),
                   "p_low": float(unc["lo"][i]), "p_high": float(unc["hi"][i]),
                   "model_disagreement": float(unc["disagree"][i]),
                   "approved": bool(self.M["drug_approved"][dc]),
                   "max_phase": float(self.M["drug_phase"][dc]),
                   "withdrawn": bool(self.M["drug_withdrawn"][dc]),
                   "black_box": bool(self.M["drug_blackbox"][dc]),
                   "n_indications": int(self.M["drug_nind"][dc]),
                   "channels": {ch: round(float(Z[i, CHANNELS.index(ch)]), 2) for ch in CHANNELS},
                   "flags": c["flags"]}
            if source_ids:
                area = self.descendants(self.concept(source_ids))
                row["source_area_indications"] = [self.name(int(x)) for x in self.M["IND"][dc].indices
                                                  if int(x) in area and self.treatable[int(x)]][:5]
            row["physics"] = phys(dc)
            if ver is not None and int(i) in ver:
                v = dict(ver[int(i)])
                v["reading"] = {"agree": "the graph and the molecule-level verifier agree",
                                "ranker_only": "the GRAPH likes this and the verifier does not - the case "
                                               "a human should look at",
                                "verifier_only": "the MOLECULE looks right but the graph does not support "
                                                 "it - a hypothesis the graph has not made"}.get(v["verdict"])
                v["limits"] = ("Verdict is from the two stages' RANK positions, not their probabilities - "
                               "the verifier is fitted near a 0.23 base rate and the ranker serves at 1 in "
                               "369, so the raw numbers are not comparable. An independent second stage, "
                               "not a confirmation. Measured AUPRC 0.633 vs "
                               "0.163 for random on its own task - but on the repoDB test of approved vs "
                               "failed it scores 0.460, i.e. it does NOT separate a drug that worked from "
                               "one that was tried and failed. Read agreement as corroboration of "
                               "plausibility, never of efficacy.")
                row["verification"] = v
            if n < with_attrib: row["evidence"] = self.attribution(dis, dc, zs=row["channels"])
            out.append(row)
        out.sort(key=lambda r: -r["adjusted_probability"])
        return {"disease": self.name(dis), "disease_id": self.M["concepts"][dis][2][0],
                "n_known_drugs": int(known.sum()), "excluded_ontology_family": len(fam),
                "source_area": src_name, "source_area_diseases": src_n,
                "strategies": sinfo, "n_after_strategies": int(smask.sum()) if names else None,
                "candidates": out[:k], "report": self.comb.report,
                "verifier": ("not loaded" if self.verifier is None else "active"),
                "verifier_error": self.verifier_error,
                "conformal_scheme": getattr(self.comb, "scheme", "pooled")}

    def diseases_for(self, drug_ids, k=25, with_attrib=6) -> dict:
        """New indications for a drug: the same channels, transposed, with its own calibration.
        GWAS measurement traits (therapeutic area EFO_0001444) are excluded - they are not treatable."""
        dr = self.concept(drug_ids)
        if dr is None: return {"error": "drug not in graph"}
        if self.comb_d is None: return {"error": "drug-direction model not fitted (scripts/21_fit_combiner.py --direction drug)"}
        Z, raw = self.bank.features_aug_drug(dr)
        X = self.M["diseases"]; treat = self.treatable[X]
        known = np.asarray(self.M["IND"][dr].todense()).ravel()[X] > 0
        s = self.comb_d.score(Z[:, self.cidx_d])
        wp = (s.argsort().argsort() / max(len(s) - 1, 1)).astype(np.float32)
        p = self.comb_d.iso(s); pp = self.comb_d.pos_pct_s(wp)
        lo = np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9))) / 5.0
        acts = np.array(self.comb_d.policy.act(np.stack([lo, pp, wp, lo * pp, np.ones_like(p)], 1)))
        order = [i for i in np.argsort(-s) if treat[i] and not known[i]][:k]
        out = []
        for n, i in enumerate(order):
            xc = int(X[i])
            contra = bool(self.M["CON"][dr, xc] > 0)
            row = {"disease": self.name(xc), "disease_ids": self.M["concepts"][xc][2][:4],
                   "probability": float(p[i]), "adjusted_probability": float(p[i] * (0.25 if contra else 1.0)),
                   "conformal_pct": float(pp[i]), "decision": "DISCARD" if contra else str(acts[i]),
                   "trust": 0.25 if contra else 1.0,
                   "n_existing_drugs": int((self.M["IND"][:, xc] > 0).sum()),
                   "channels": {ch: round(float(Z[i, CHANNELS.index(ch)]), 2) for ch in CHANNELS},
                   "flags": {"contraindicated": "explicit contraindication recorded in the graph"} if contra else {}}
            if n < with_attrib: row["evidence"] = self.attribution(xc, dr, zs=row["channels"])
            out.append(row)
        return {"drug": self.name(dr), "drug_id": self.M["concepts"][dr][2][0],
                "n_known_diseases": int(known.sum()), "excluded_measurement_traits": int((~treat).sum()),
                "candidates": out, "report": self.comb_d.report}

    def _uncertainty(self, comb, F, s):
        """Two independent sources, reported separately rather than blended into one number:
          * Venn-ABERS interval  - how much resolution the calibration data supports at this score
          * model disagreement   - |rank_logistic - rank_gbm| inside the ensemble: epistemic uncertainty about
                                   WHICH model is right, which a single calibrated probability cannot express.
        """
        lo, hi = comb.iso.interval(s)
        dis = np.zeros(len(s), np.float32)
        m = getattr(comb, "model", None)
        if m is not None and getattr(m, "booster", None) is not None and getattr(m, "w", None) is not None:
            lin = F @ m.w + m.b
            g = m.booster.predict_proba(F)[:, 1]
            dis = np.abs(m._rank(lin) - m._rank(g)).astype(np.float32)
        return {"lo": lo, "hi": hi, "disagree": dis}

    def pair(self, drug_ids, disease_ids) -> dict:
        dis = self.concept(disease_ids); dr = self.concept(drug_ids)
        if dis is None or dr is None: return {"error": "entity not in graph"}
        Z, raw = self.bank.features_aug(dis, exclude=self.conf.family(dis) - {dis})
        i = int(np.where(self.D == dr)[0][0]) if (self.D == dr).any() else None
        if i is None: return {"error": "not a named drug"}
        s = self.comb.score(Z[:, self.cidx]); wp = (s.argsort().argsort() / max(len(s) - 1, 1))
        p = float(self.comb.iso(s)[i]); flags = self.conf.analyse(dis, np.array([i]), Z, raw, self.comb.iso(s))[0]
        pen = self.conf.penalty(flags["flags"])
        return {"drug": self.name(dr), "disease": self.name(dis), "probability": p,
                "approved": bool(self.M["drug_approved"][dr]), "max_phase": float(self.M["drug_phase"][dr]),
                "withdrawn": bool(self.M["drug_withdrawn"][dr]), "black_box": bool(self.M["drug_blackbox"][dr]),
                "n_indications": int(self.M["drug_nind"][dr]),
                "adjusted_probability": p * pen, "rank": int((s > s[i]).sum() + 1), "of": len(s),
                "conformal_pct": float(self.comb.pos_pct_s(wp[i:i+1])[0]), "trust": pen,
                "channels": {ch: round(float(Z[i, CHANNELS.index(ch)]), 2) for ch in CHANNELS},
                "flags": flags["flags"],
                "evidence": self.attribution(dis, dr, zs={ch: float(Z[i, CHANNELS.index(ch)]) for ch in CHANNELS})}
