"""Fit the second-stage verifier (logistic + SVM + XGBoost, stacked and calibrated).
  PYTHONPATH=src python scripts/22_fit_verifier.py --n 600
"""
import argparse, json, pickle, sys, time
import numpy as np
sys.path.insert(0, "src")
from repurpose.matrices import build_matrices
from repurpose.verify import Verifier, features, FEATS
from repurpose.calibrate import calibration_report

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=600)
ap.add_argument("--neg", type=int, default=120); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="cache/verifier.pkl")
a = ap.parse_args(); rng = np.random.default_rng(a.seed); t0 = time.time()
M = build_matrices(); D = M["drugs"]; IND = M["IND"]
nind = np.asarray((IND > 0).sum(0)).ravel()
pool = [int(d) for d in M["diseases"] if nind[d] >= 2 and not M["disease_measurement"][d]]
rng.shuffle(pool)
tr_d, te_d = pool[: a.n], pool[a.n: a.n + 200]
def build(ds):
    X, Y = [], []
    for dis in ds:
        y = np.asarray(IND[:, dis].todense()).ravel()[D] > 0
        pi = np.where(y)[0]
        if not len(pi): continue
        ni = rng.choice(np.where(~y)[0], size=min(a.neg, int((~y).sum())), replace=False)
        idx = np.r_[pi, ni]
        X.append(features(M, D[idx], dis)); Y.append(np.r_[np.ones(len(pi)), np.zeros(len(ni))])
    return np.concatenate(X), np.concatenate(Y)
Xtr, ytr = build(tr_d); Xte, yte = build(te_d)
print(f"train {Xtr.shape} pos={int(ytr.sum())} | test {Xte.shape} pos={int(yte.sum())} ({time.time()-t0:.0f}s)", flush=True)
v = Verifier(seed=a.seed).fit(Xtr, ytr)
out = v.predict(Xte); p = out["probability"]
def auprc(y, s):
    o = np.argsort(-s); y = np.asarray(y)[o]; c = np.cumsum(y)
    return float(((c / np.arange(1, len(y) + 1)) * y).sum() / max(y.sum(), 1))
print("\nverifier (independent of the ranker, physicochemistry + tractability + exposure + safety):")
print(f"  stacked      AUPRC {auprc(yte, p):.4f}")
for k, pv in out["per_model"].items(): print(f"  {k:12s} AUPRC {auprc(yte, pv):.4f}")
print(f"  random       AUPRC {auprc(yte, rng.random(len(yte))):.4f}")
cr = calibration_report(p, yte)
print(f"\n  ECE {cr['ece']:.5f} | Cox slope {cr['calibration_slope']:.3f} intercept {cr['calibration_intercept']:+.3f} | z {cr['spiegelhalter_z']:+.2f}")
print(f"  decision region top1%: predicted {cr['decision_region']['mean_predicted']:.3f} observed {cr['decision_region']['observed']:.3f}")
print(f"  mean model disagreement {out['disagreement'].mean():.3f}")
imp = v.models["xgboost"].feature_importances_
print("\n  what the verifier actually uses:")
for c, w in sorted(zip(FEATS, imp), key=lambda x: -x[1])[:8]: print(f"    {c:22s} {w:.3f}")
pickle.dump(v, open(a.out, "wb"))
json.dump({"auprc": auprc(yte, p), "per_model": {k: auprc(yte, pv) for k, pv in out["per_model"].items()},
           "calibration": cr, "features": FEATS, "n_train_diseases": len(tr_d)},
          open(a.out.replace(".pkl", "_report.json"), "w"), indent=1, default=float)
print(f"\nwrote {a.out} in {time.time()-t0:.0f}s")
