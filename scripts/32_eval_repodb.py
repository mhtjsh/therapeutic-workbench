"""External validation on repoDB: can the ranker tell a drug that WORKED from one that was TRIED AND FAILED?

Every number this project has reported so far comes from held-out edges of the same graph that trained it,
against negatives we assumed rather than observed. repoDB gives us the other thing: pairs that went into a
human trial and did not come out approved. Three tests, hardest last.

  T1  repoDB-approved vs repoDB-failed, over pairs BOTH ends of which map onto our concepts.
      This is the evaluation repoDB was built for and the one other papers run.

  T2  THE HARD ONE. Restricted to pairs OptimusKG itself calls INDICATION - i.e. drugs the graph already
      endorses for that disease - can the score separate the ones repoDB records as approved from the ones
      repoDB records as failed? The graph treats both identically, so every bit of discrimination here comes
      from the model, and chance is 0.5 whatever the base rate.

  T3  Where do unlisted failures (tried, failed, never asserted by the graph) sit in the full ranking of all
      ~15k drugs, against true indications and against the unknown drugs we currently CALL negatives? If a
      failed drug ranks like an unknown one, our negatives are not the thing we think they are.

Every test is run against the DEGREE PRIOR as well as the composite, because a drug that reached a human
trial is by construction a well-studied drug, and the whole trap this project documents elsewhere is that
popularity alone scores well. A composite result that the prior reproduces is a result about popularity.

  PYTHONPATH=src python scripts/32_eval_repodb.py
"""
from __future__ import annotations
import collections, json, os, pickle, sys, time
import numpy as np
sys.path.insert(0, "src")
from repurpose.engine import Engine
from repurpose.channels import CHANNELS, AUG

PKL = "cache/repodb.pkl"
OUT = "cache/repodb_eval.json"


def auroc(pos, neg):
    """Mann-Whitney U / |pos||neg|, ties at 0.5. No sklearn dependency, and explicit about ties."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    allv = np.concatenate([pos, neg]); order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv), float); ranks[order] = np.arange(1, len(allv) + 1)
    # average ranks within ties
    s = np.sort(allv); i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]: j += 1
        if j > i:
            m = (i + j + 2) / 2.0
            ranks[np.isin(allv, s[i])] = m
        i = j + 1
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def ap(y, s):
    """average precision, ranking convention: ties broken pessimistically by sort stability"""
    y = np.asarray(y); s = np.asarray(s, float)
    o = np.argsort(-s, kind="mergesort"); y = y[o]
    if y.sum() == 0: return float("nan")
    tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def main():
    db = pickle.load(open(PKL, "rb"))
    eng = Engine()
    M, bank, conf, comb = eng.M, eng.bank, eng.conf, eng.comb
    if comb is None: sys.exit("no cache/combiner.json - fit the composite first")
    D = eng.D; dpos = {int(c): i for i, c in enumerate(D)}
    allf = CHANNELS + AUG; cidx = [allf.index(c) for c in comb.channels]
    print(f"combiner channels={len(comb.channels)} txgnn={'yes' if eng.tx else 'no'} pool={len(D)} drugs")

    approved, failed = db["approved"], db["failed"]
    N1, N2 = db["neg_unlisted"], db["neg_asserted"]
    IND = M["IND"]

    diseases = sorted({b for _, b in approved | failed})
    diseases = [d for d in diseases if d < M["N"]]
    print(f"{len(diseases)} diseases carry repoDB evidence; scoring each over the full drug pool")

    pct = {}            # (drug, dis) -> percentile of its score within this disease's full ranking
    sc  = {}
    pct0, sc0 = {}, {}  # the same under the degree prior alone
    unknown_pct, pos_pct_all = [], []
    unknown_pct0, pos_pct_all0 = [], []
    prior = np.log1p(M["drug_nind"][D].astype(float))       # the confounder, as its own ranker
    t0 = time.time()
    for k, dis in enumerate(diseases):
        F, _ = bank.features_aug(dis, exclude=conf.family(dis) - {dis})
        s = comb.score(F[:, cidx])
        r = s.argsort().argsort() / (len(s) - 1)          # 0 = worst, 1 = best
        r0 = prior.argsort().argsort() / (len(prior) - 1)
        lab = np.asarray(IND[:, dis].todense()).ravel()[D] > 0
        for dr, dd in list(approved) + list(failed):
            if dd != dis: continue
            i = dpos.get(int(dr))
            if i is None: continue
            pct[(dr, dd)] = float(r[i]); sc[(dr, dd)] = float(s[i])
            pct0[(dr, dd)] = float(r0[i]); sc0[(dr, dd)] = float(prior[i])
        # reference distributions for T3, subsampled so one huge disease cannot dominate
        unk = np.where(~lab)[0]
        pick = np.random.default_rng(dis).choice(unk, size=min(40, len(unk)), replace=False)
        unknown_pct.extend(r[pick]); unknown_pct0.extend(r0[pick])
        pos_pct_all.extend(r[np.where(lab)[0]][:40]); pos_pct_all0.extend(r0[np.where(lab)[0]][:40])
        if (k + 1) % 50 == 0: print(f"  {k+1}/{len(diseases)}  {time.time()-t0:.0f}s", flush=True)
    print(f"scored in {time.time()-t0:.0f}s; {len(pct)} repoDB pairs landed in the drug pool")

    res = {}
    # ---- T1 approved vs failed, everything that mapped
    pa = [sc[p] for p in approved if p in sc]; pf = [sc[p] for p in failed if p in sc]
    y = np.r_[np.ones(len(pa)), np.zeros(len(pf))]; s = np.r_[pa, pf]
    pa0 = [sc0[p] for p in approved if p in sc0]; pf0 = [sc0[p] for p in failed if p in sc0]
    res["T1"] = {"n_pos": len(pa), "n_neg": len(pf), "auroc": auroc(pa, pf), "ap": ap(y, s),
                 "base_rate": len(pa) / max(len(pa) + len(pf), 1),
                 "auroc_degree_prior": auroc(pa0, pf0),
                 "ap_degree_prior": ap(np.r_[np.ones(len(pa0)), np.zeros(len(pf0))], np.r_[pa0, pf0])}
    print(f"\nT1  repoDB approved ({len(pa)}) vs repoDB failed ({len(pf)})")
    print(f"    composite     AUROC {res['T1']['auroc']:.3f}   AP {res['T1']['ap']:.3f}  "
          f"(base rate {res['T1']['base_rate']:.3f})")
    print(f"    degree prior  AUROC {res['T1']['auroc_degree_prior']:.3f}   AP {res['T1']['ap_degree_prior']:.3f}")

    # ---- T2 within the graph's own INDICATION set
    pa2 = [sc[p] for p in approved if p in sc and IND[p[0], p[1]] != 0]
    pf2 = [sc[p] for p in N2 if p in sc]
    pa20 = [sc0[p] for p in approved if p in sc0 and IND[p[0], p[1]] != 0]
    pf20 = [sc0[p] for p in N2 if p in sc0]
    res["T2"] = {"n_pos": len(pa2), "n_neg": len(pf2), "auroc": auroc(pa2, pf2),
                 "auroc_degree_prior": auroc(pa20, pf20),
                 "median_pct_pos": float(np.median([pct[p] for p in approved if p in pct and IND[p[0],p[1]]!=0])),
                 "median_pct_neg": float(np.median([pct[p] for p in N2 if p in pct]))}
    print(f"\nT2  HARD: within pairs OptimusKG calls INDICATION - approved ({len(pa2)}) vs failed ({len(pf2)})")
    print(f"    composite    AUROC {res['T2']['auroc']:.3f}   (chance 0.500)")
    print(f"    degree prior AUROC {res['T2']['auroc_degree_prior']:.3f}")
    print(f"    median ranking percentile: approved {res['T2']['median_pct_pos']:.3f} vs failed "
          f"{res['T2']['median_pct_neg']:.3f}")

    # ---- T3 where failures sit in the full ranking
    n1 = [pct[p] for p in N1 if p in pct]; n10 = [pct0[p] for p in N1 if p in pct0]
    res["T3"] = {"n_unlisted_failure": len(n1),
                 "composite": {"true_indication": float(np.median(pos_pct_all)),
                               "unlisted_failure": float(np.median(n1)),
                               "unknown_drug": float(np.median(unknown_pct)),
                               "auroc_failure_vs_unknown": auroc(n1, unknown_pct)},
                 "degree_prior": {"true_indication": float(np.median(pos_pct_all0)),
                                  "unlisted_failure": float(np.median(n10)),
                                  "unknown_drug": float(np.median(unknown_pct0)),
                                  "auroc_failure_vs_unknown": auroc(n10, unknown_pct0)}}
    print(f"\nT3  median position in the full {len(D)}-drug ranking (1.000 = top of the list), n={len(n1)}")
    print(f"    {'':24s} {'composite':>10s} {'degree prior':>13s}")
    for k, lbl in (("true_indication", "true indications"), ("unlisted_failure", "repoDB failures"),
                   ("unknown_drug", "unknown drugs")):
        print(f"    {lbl:24s} {res['T3']['composite'][k]:10.3f} {res['T3']['degree_prior'][k]:13.3f}")
    print(f"    {'AUROC failure-vs-unknown':24s} {res['T3']['composite']['auroc_failure_vs_unknown']:10.3f} "
          f"{res['T3']['degree_prior']['auroc_failure_vs_unknown']:13.3f}")
    print(f"    (>0.5 means a drug that FAILED looks more promising than the unknowns we call negatives)")

    json.dump(res, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
