"""T2 is chance. Which signal in this system, if any, knows the difference?

scripts/32 measured the thing that matters most and got nothing: among drug-disease pairs OptimusKG itself
calls INDICATION, the composite separates repoDB-approved from repoDB-failed at AUROC 0.496. This script
asks the obvious follow-up before anyone refits anything - is the information absent from the whole system,
or only absent from the ranker?

Each candidate signal is scored on the SAME pairs and reported with the same AUROC, chance 0.500:

  composite            the fitted ranker (the 0.496 we already have)
  degree prior         popularity, as the control
  trial phase          highest_clinical_trial_phase on the edge. NOT a fair signal - a pair that was
                       approved reached phase 4 more or less by construction - but if it is strongly
                       predictive then the graph is carrying the answer in a field the ranker ignores,
                       which is worth knowing before inventing anything new.
  DrugCentral label    is the edge asserted by a curated drug label rather than only by a trial record
  physics screen       Novelty 1, and the only signal here with no graph in it. If the molecule-level
                       check separates approved from failed where graph proximity cannot, the physics
                       layer stops being a sanity filter and becomes a prediction surface.
  ADMET                the absolute molecular criteria - hERG risk, structural alerts, elimination route.
                       These are the reason the probe is worth re-running: unlike every similarity channel,
                       they judge the molecule against a fixed standard with no reference set at all, which
                       is the one property that distinguished the physics screen last time.
  chem_similarity      the new ECFP4 channel - is this molecule like the ones used in similar diseases?
  domain_share         the new UniProt Pfam/InterPro channel - does the drug hit the disease genes' protein
                       FAMILY? Both are scored as RAW channel values here, before z-scoring, because the
                       question is whether the signal exists at all, not how the combiner weights it.
  verifier             src/repurpose/verify.py, deliberately stripped of popularity features
  drug withdrawn       did the molecule itself get pulled from market
  n indications        how many diseases the drug is already recorded for

  PYTHONPATH=src python scripts/34_t2_signals.py
"""
from __future__ import annotations
import json, os, pickle, sys, time
import numpy as np
sys.path.insert(0, "src")
from repurpose.engine import Engine
from repurpose.channels import CHANNELS, AUG
from repurpose import physics as PHYS
from repurpose.verify import features as vfeatures

OUT = "cache/t2_signals.json"


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos = pos[~np.isnan(pos)]; neg = neg[~np.isnan(neg)]
    if len(pos) == 0 or len(neg) == 0: return float("nan"), 0, 0
    a = np.concatenate([pos, neg])
    r = np.empty(len(a)); o = a.argsort(kind="mergesort"); r[o] = np.arange(1, len(a) + 1)
    s = a[o]; i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]: j += 1
        if j > i: r[o[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))), len(pos), len(neg)


def main():
    db = pickle.load(open("cache/repodb.pkl", "rb"))
    PH = pickle.load(open("cache/ind_phase.pkl", "rb"))     # written by scripts/33
    eng = Engine(); M, bank, conf, comb = eng.M, eng.bank, eng.conf, eng.comb
    D = eng.D; dpos = {int(c): i for i, c in enumerate(D)}
    allf = CHANNELS + AUG; cidx = [allf.index(c) for c in comb.channels]
    IND = M["IND"]

    POS = sorted({p for p in db["approved"] if IND[p[0], p[1]] != 0 and int(p[0]) in dpos})
    NEG = sorted({p for p in db["neg_asserted"] if int(p[0]) in dpos})
    print(f"T2 set: {len(POS)} approved, {len(NEG)} failed, all of them graph-asserted INDICATIONs")

    pairs = [(p, 1) for p in POS] + [(p, 0) for p in NEG]
    by_dis = {}
    for (dr, dd), y in pairs: by_dis.setdefault(dd, []).append((dr, y))

    V = pickle.load(open("cache/verifier.pkl", "rb")) if os.path.exists("cache/verifier.pkl") else None
    smiles, dtype = M["drug_smiles"], M["drug_type"]
    sig = {k: {1: [], 0: []} for k in
           ("composite", "degree_prior", "trial_phase", "label_backed", "physics", "verifier",
            "withdrawn", "n_indications", "chem_similarity", "domain_share",
            "admet_herg", "admet_alerts", "admet_renal")}
    prior = np.log1p(M["drug_nind"][D].astype(float))
    phys_cache: dict[int, float] = {}

    t0 = time.time()
    for n, (dis, items) in enumerate(sorted(by_dis.items())):
        # features_aug already returns the raw channel dict as its second value - calling raw() again
        # would recompute every channel for nothing.
        F, raw = bank.features_aug(dis, exclude=conf.family(dis) - {dis})
        s = comb.score(F[:, cidx])
        cns = eng.cns_relevant(dis)
        vp = None
        if V is not None:
            idx = np.array([dpos[int(dr)] for dr, _ in items])
            vp = V.predict(vfeatures(M, D[idx], dis))["probability"]
        for k, (dr, y) in enumerate(items):
            i = dpos[int(dr)]
            e = PH.get((int(dr), int(dis)), {"phase": None, "label": False})
            sig["composite"][y].append(float(s[i]))
            sig["degree_prior"][y].append(float(prior[i]))
            sig["trial_phase"][y].append(float(e["phase"]) if e["phase"] is not None else np.nan)
            sig["label_backed"][y].append(1.0 if e["label"] else 0.0)
            sig["withdrawn"][y].append(float(M["drug_withdrawn"][int(dr)]))
            sig["n_indications"][y].append(float(M["drug_nind"][int(dr)]))
            for ch in ("chem_similarity", "domain_share"):
                v = raw.get(ch)
                sig[ch][y].append(float(v[i]) if v is not None else np.nan)
            if vp is not None: sig["verifier"][y].append(float(vp[k]))
            # physics depends only on the molecule and on whether the brain matters, so cache per drug
            key = (int(dr), bool(cns))
            if key not in phys_cache:
                sm = smiles.get(int(dr)) if hasattr(smiles, "get") else None
                r = PHYS.screen(sm if sm else None, drug_type=dtype[int(dr)] if dtype is not None else None,
                                cns_relevant=cns)
                tl = r.get("tools") or {}
                def _sc(name):
                    v = tl.get(name) or {}
                    return float(v["score"]) if v.get("ok") and v.get("score") is not None else np.nan
                herg = _sc("herg"); alerts = _sc("toxicophore")
                renal = np.nan
                cl = tl.get("clearance") or {}
                if cl.get("ok"): renal = 0.0 if cl.get("verdict", "").find("renal") >= 0 else 1.0
                phys_cache[key] = (float(r["score"]) if r.get("score") is not None else np.nan,
                                   herg, alerts, renal)
            pv, hv, av, rv = phys_cache[key]
            sig["physics"][y].append(pv)
            sig["admet_herg"][y].append(hv)
            sig["admet_alerts"][y].append(av)
            sig["admet_renal"][y].append(rv)
        if (n + 1) % 40 == 0: print(f"  {n+1}/{len(by_dis)} diseases  {time.time()-t0:.0f}s", flush=True)

    res = {}
    print(f"\n{'signal':16s} {'AUROC':>7s} {'n pos':>7s} {'n neg':>7s}   direction")
    for k, v in sig.items():
        if not v[1] and not v[0]: continue
        a, npos, nneg = auroc(v[1], v[0])
        res[k] = {"auroc": a, "n_pos": npos, "n_neg": nneg,
                  "mean_pos": float(np.nanmean(v[1])) if v[1] else None,
                  "mean_neg": float(np.nanmean(v[0])) if v[0] else None}
        d = "approved higher" if a > 0.5 else "failed higher"
        print(f"{k:16s} {a:7.3f} {npos:7d} {nneg:7d}   {d}  "
              f"(mean {res[k]['mean_pos']:.3g} vs {res[k]['mean_neg']:.3g})")

    json.dump(res, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")
    print("\nchance is 0.500. A signal far from 0.500 is one the ranker is not using and could.")


if __name__ == "__main__":
    main()
