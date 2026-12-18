"""Does DIRECTION carry signal the unsigned graph cannot?  (signed expression layer, src/repurpose/signatures.py)

Standalone test of the two direction channels, BEFORE they touch the combiner, against controls that would
expose the ways this kind of channel usually fools its author:

  real            the channel as shipped
  flipped         disease signature sign-reversed. If direction matters, a drug that REVERSES the disease must
                  beat a drug that MIMICS it; if it does not, the channel was only detecting "this drug has a
                  signature" (LINCS profiled popular, already-trialled compounds - a popularity confounder)
  wrong_disease   each disease is scored with a DIFFERENT disease's signature (a random other signature-bearing
                  disease). Keeps every popularity and coverage effect, destroys the biology.
  has_signature   the bare indicator "drug has any measured signature" - the confounder itself, as a baseline

Two drug pools: the FULL pool (14,920) and the signature-bearing pool (the drugs the instrument can see at all),
because on the full pool most drugs score exactly 0 and the metric mostly measures coverage.
Two disease populations: OWN (a measured signature exists) and IMPUTED (borrowed from the 5 most similar
signature-bearing diseases, shrunk by similarity). Every disease is scored with its own ontology family removed.

  PYTHONPATH=src python scripts/49_eval_signatures.py [--n-imputed 300] [--out cache/signature_eval.json]
"""
from __future__ import annotations
import argparse, json, sys, time
import numpy as np
sys.path.insert(0, "src")
from repurpose.matrices import build_matrices
from repurpose.channels import ChannelBank
from repurpose.confound import Confounders

ap = argparse.ArgumentParser()
ap.add_argument("--n-imputed", type=int, default=300); ap.add_argument("--min-drugs", type=int, default=3)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="cache/signature_eval.json")
a = ap.parse_args(); rng = np.random.default_rng(a.seed)
M = build_matrices(); bank = ChannelBank(M, None, chem=False, proteins=False, signatures=True); conf = Confounders(M, bank)
S = bank.sig; D = M["drugs"]; IND = M["IND"]
dpos = {int(c): i for i, c in enumerate(D)}
nind = np.asarray((IND > 0).sum(0)).ravel()
treat = ~M["disease_measurement"]


def metrics(s, y, pool=None):
    if pool is not None: s, y = s[pool], y[pool]
    n, m = len(y), int(y.sum())
    if m == 0 or m == n: return None
    # average ranks, so the many exact zeros share a rank instead of being ordered by index
    order = np.argsort(-s, kind="stable"); ss = s[order]; yy = y[order]
    first = np.r_[0, np.flatnonzero(np.diff(ss)) + 1]; last = np.r_[first[1:], n]
    rank = np.empty(n); rank_sorted = np.repeat((first + last + 1) / 2.0, last - first)
    rank[order] = rank_sorted
    auroc = 1.0 - (rank[y].mean() - (m + 1) / 2.0) / (n - m)
    # AP over tie groups: expected precision with ties broken at random (the honest convention)
    tp_cum = np.cumsum(yy); k = np.arange(1, n + 1)
    ap_ = 0.0
    for f, l in zip(first, last):
        g = yy[f:l].sum()
        if g: ap_ += g * (tp_cum[f:l].mean() / k[f:l].mean())     # approx within-group; exact when no ties
    return {"auroc": float(auroc), "ap": float(ap_ / m),
            "r50": float(np.mean(np.sort(rank[y])[:] <= 50)), "n_pos": m, "n": n}


def agg(rows):
    rows = [r for r in rows if r]
    if not rows: return None
    return {"n_diseases": len(rows), "median_auroc": round(float(np.median([r["auroc"] for r in rows])), 4),
            "mean_ap": round(float(np.mean([r["ap"] for r in rows])), 4),
            "mean_recall50": round(float(np.mean([r["r50"] for r in rows])), 4),
            "mean_positives": round(float(np.mean([r["n_pos"] for r in rows])), 1)}


own = [int(d) for d in S.sig_dis if treat[d] and nind[d] >= a.min_drugs]
cands = [int(d) for d in M["diseases"] if treat[d] and nind[d] >= a.min_drugs and int(d) not in S.pos]
imp = [int(x) for x in rng.choice(cands, size=min(a.n_imputed, len(cands)), replace=False)]
print(f"own-signature diseases with >={a.min_drugs} drugs: {len(own)} | imputed sample: {len(imp)}", flush=True)
has_sig = S.has_sd
sig_pool = np.where(has_sig)[0]
sigcols = list(S.sig_dis)


def run(dis_list, label):
    res = {k: {"full": [], "sigpool": []} for k in
           ("sig_reverse", "target_direction", "both", "flipped", "wrong_disease", "has_signature", "random")}
    for x in dis_list:
        fam = conf.family(x) - {x}
        y = (np.asarray(IND[:, x].todense()).ravel()[D] > 0)
        r = bank.raw(x, exclude=fam)
        zr = bank.null.z(r["sig_reverse"]) * r["_support"]; zt = bank.null.z(r["target_direction"]) * r["_support"]
        # wrong-disease control: same machinery, another disease's signature
        others = [c for c in sigcols if c != x and c not in fam]
        wd = int(rng.choice(others)); w_ = np.zeros(len(sigcols), np.float32); w_[S.pos[wd]] = 1.0
        wr = S.R @ w_; wr = bank.null.z(wr) * r["_support"]
        cand = {"sig_reverse": zr, "target_direction": zt, "both": zr + zt, "flipped": -zr, "wrong_disease": wr,
                "has_signature": has_sig.astype(np.float32), "random": rng.random(len(D))}
        for k, v in cand.items():
            res[k]["full"].append(metrics(v, y)); res[k]["sigpool"].append(metrics(v, y, sig_pool))
    return {k: {p: agg(v) for p, v in d.items()} for k, d in res.items()}


t0 = time.time()
out = {"own": run(own, "own"), "imputed": run(imp, "imputed"), "coverage": S.info,
       "n_sig_diseases": int(len(S.sig_dis)), "seed": a.seed}
for pop in ("own", "imputed"):
    print(f"\n== {pop} diseases ==")
    print(f"{'channel':18s} {'pool':8s} {'medAUROC':>9s} {'meanAP':>8s} {'R@50':>7s}")
    for k, d in out[pop].items():
        for p in ("full", "sigpool"):
            m = d[p]
            if m: print(f"{k:18s} {p:8s} {m['median_auroc']:9.3f} {m['mean_ap']:8.4f} {m['mean_recall50']:7.3f}")
json.dump(out, open(a.out, "w"), indent=1, default=str)
print(f"\nwrote {a.out} in {time.time()-t0:.0f}s")
