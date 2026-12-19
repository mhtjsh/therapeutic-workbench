"""Fit the multi-channel composite: combiner -> isotonic calibration -> conformal -> decision policy.

Honesty rules enforced here:
  * split by DISEASE (train / calibration / test); no disease appears in two folds
  * calibration + evaluation rank the FULL drug pool (~15k), i.e. the real deployment base rate (~1 in 3000),
    not a convenient 1:60 negative sample
  * the test disease's ontology family (parents/children) is removed from the transfer channels, so a hit must
    be a discovery rather than a relabelling of what the parent disease already lists
  * --txgnn runs/zeroshot_v1 --zeroshot-only restricts cal/test to diseases that model never saw a drug for

  PYTHONPATH=src python scripts/21_fit_combiner.py --n 900 --txgnn none
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, "src")
from repurpose.matrices import build_matrices
from repurpose.channels import ChannelBank, CHANNELS, AUG
from repurpose.confound import Confounders
from repurpose.calibrate import (Combiner, Ensemble, Isotonic, Policy, logistic_fit, ece, reliability, calibration_report,
                                 sigmoid, UTILITY, ACT_ORDER, ACTIONS)

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=900, help="training diseases")
ap.add_argument("--eval-n", type=int, default=200, help="calibration and test diseases (each)")
ap.add_argument("--neg", type=int, default=80, help="sampled negatives per training disease")
ap.add_argument("--txgnn", default="none"); ap.add_argument("--zeroshot-only", action="store_true")
ap.add_argument("--out", default="cache/combiner.json"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--direction", default="disease", choices=["disease", "drug"])
ap.add_argument("--model", default="ensemble", choices=["logistic", "gbm", "ensemble"])
ap.add_argument("--no-chem", action="store_true",
                help="drop the molecular-structure channel - the control arm for its A/B")
ap.add_argument("--drop", default="", help="comma-separated channels to leave out (ablation)")
ap.add_argument("--conformal", default="mondrian_normalised",
                choices=["pooled", "mondrian", "normalised", "mondrian_normalised"],
                help="which conformal scheme to SHIP; all three are measured and printed either way")
ap.add_argument("--strata", type=int, default=4,
                help="Mondrian conformal bands of disease difficulty; 1 disables stratification")
ap.add_argument("--temporal", default="", metavar="C1,C2[,C3]",
                help="TIME split by drug approval year: train on what was known at the end of year C1, calibrate on drugs "
                     "first approved in (C1, C2], test on drugs approved after C2. The held drugs' indication, phenotype "
                     "and contraindication rows are removed from every feature, so nothing about them is known in advance. "
                     "Pair with a TxGNN run trained with --mode temporal. "
                     "An optional third cutoff C3 BOUNDS the test window to (C2, C3]: drugs approved after C3 are still "
                     "held out of every feature, so there is no leakage from the future, but they are neither scored nor "
                     "offered as candidates. That is what lets one fold's test drugs be disjoint from another's.")
ap.add_argument("--cold-start", action="store_true",
                help="drop every feature that depends on a drug's own recorded history (dis_transfer, pheno_treat, pheno_adr, "
                     "prior_nind and their raw copies). For drugs with no indications yet those are blind, and a model trained "
                     "to lean on them collapses on new drugs (see the temporal split).")
a = ap.parse_args(); rng = np.random.default_rng(a.seed); t0 = time.time()

M = build_matrices()
TEMPORAL = None
if a.temporal:
    import scipy.sparse as _sp
    _cuts = [int(x) for x in a.temporal.split(",")]
    c1, c2 = _cuts[0], _cuts[1]; c3 = _cuts[2] if len(_cuts) > 2 else None
    _yr = M["drug_year"]
    _hc = (_yr > c1) & (_yr <= c2)                                      # calibration-period drugs
    _ht = (_yr > c2) & (_yr <= c3) if c3 is not None else (_yr > c2)    # test-period drugs
    _hf = (_yr > c3) if c3 is not None else np.zeros_like(_hc)          # past the test window: held, but never scored
    IND_FULL = M["IND"]
    _keep = _sp.diags((~(_hc | _ht | _hf)).astype(np.float32))
    M = dict(M)
    for _k in ("IND", "PIND", "PADR", "PCON", "CON"): M[_k] = (_keep @ M[_k]).tocsr()
    M["drug_nind"] = np.asarray((M["IND"] > 0).sum(1)).ravel()
    TEMPORAL = {"c1": c1, "c2": c2, "c3": c3, "hc": _hc, "ht": _ht, "hf": _hf}
    print(f"TEMPORAL split: known <= {c1}; calibrate on {int(_hc.sum())} drugs first approved {c1+1}-{c2}; "
          f"test on {int(_ht.sum())} drugs approved {c2+1}" + (f"-{c3}" if c3 is not None else " onward") + ". "
          + (f"{int(_hf.sum())} drugs approved after {c3} are held out of every feature but never scored. "
             if c3 is not None else "")
          + "Held drugs have no indication/phenotype/CON rows in any feature.", flush=True)
tx = None
if a.txgnn != "none":
    from txgnn.infer import TxGNNInfer
    tx = TxGNNInfer(a.txgnn)
bank = ChannelBank(M, tx, chem=not a.no_chem); conf_mod = Confounders(M, bank); D = bank.drugs; nD = len(D)
drop = {c.strip() for c in a.drop.split(",") if c.strip()}
if a.no_chem: drop.add("chem_similarity")
if bank.chem is None and not a.no_chem:
    print(f"!! molecular-structure channel unavailable ({bank.chem_unavailable}); dropping it", flush=True)
    drop.add("chem_similarity")
if a.cold_start: drop |= {"dis_transfer", "pheno_treat", "pheno_adr"}
AUG_USE = [x for x in AUG if not (a.cold_start and x in ("prior_nind", "raw_dis_transfer", "raw_pheno_treat", "n_pos_channels"))]
BASE = [c for c in CHANNELS if c not in drop and (tx or c != "txgnn")]
cidx = [CHANNELS.index(c) for c in BASE] + [len(CHANNELS) + AUG.index(x) for x in AUG_USE]
USE = BASE + AUG_USE
print(f"channels={len(USE)} txgnn={'yes' if tx else 'no'} "
      f"chem={'yes' if 'chem_similarity' in BASE else 'no'} drugs={nD} "
      f"{('dropped=' + ','.join(sorted(drop))) if drop else ''} ({time.time()-t0:.0f}s)", flush=True)

IND = M["IND"]
DRUGDIR = a.direction == "drug"
# candidate space: drugs for the disease direction, treatable diseases for the drug direction
if DRUGDIR:
    POOL = M["diseases"]; TREAT = ~M["disease_measurement"][POOL]
    nD = int(len(POOL)); print(f"drug->disease direction: {int(TREAT.sum())} treatable of {nD} disease nodes", flush=True)
lab_full = {}
hold_half = {}
def labels(x, half=False):
    """half=True (drug direction, evaluation): hold out half of the drug's indications as the labels and let
    the model see the other half - the realistic setting, and the only one free of positive->positive leakage."""
    key = (x, half)
    if key not in lab_full:
        if DRUGDIR:
            full = (np.asarray(IND[x].todense()).ravel()[POOL] > 0) & TREAT
            if half:
                idx = np.where(full)[0]
                if len(idx) >= 2:
                    pick = rng.choice(idx, size=max(1, len(idx) // 2), replace=False)
                    hold_half[x] = set(int(POOL[i]) for i in pick)
                    m = np.zeros_like(full); m[pick] = True; lab_full[key] = m
                else:
                    hold_half[x] = set(); lab_full[key] = full
            else: lab_full[key] = full
        else: lab_full[key] = (np.asarray((IND_FULL if TEMPORAL else IND)[:, x].todense()).ravel()[D] > 0)
    return lab_full[key]

def feats(x, half=False):
    if DRUGDIR: return bank.features_aug_drug(x, hide=hold_half.get(x) if half else None)[0]
    return bank.features_aug(x, exclude=(set() if TEMPORAL else conf_mod.family(x) - {x}))[0]
if DRUGDIR:
    nn = np.asarray((IND > 0).sum(1)).ravel()
    cands = [int(x) for x in M["drugs"] if nn[x] >= 2]
else:
    nind = np.asarray((IND > 0).sum(0)).ravel()
    cands = [int(d) for d in M["diseases"] if nind[d] >= 2]

if a.zeroshot_only and tx is not None:
    tr = np.load(os.path.join(a.txgnn, "train_pos.npy"))
    seen = set(tr[:, 1].tolist())
    held = [d for d in cands if d not in seen]
    rest = [d for d in cands if d in seen]
    rng.shuffle(held); rng.shuffle(rest)
    k = len(held) // 2
    folds = {"train": rest[: a.n], "cal": held[:k], "test": held[k:]}
    print(f"zero-shot mode: {len(held)} diseases the model never saw a drug for", flush=True)
elif TEMPORAL:
    _col = lambda Mx, rows: np.asarray((Mx[rows] > 0).sum(0)).ravel()
    _full = IND_FULL
    n_tr = np.asarray((IND > 0).sum(0)).ravel()                           # known at the cutoff
    n_hc = _col(_full, np.where(TEMPORAL["hc"])[0]); n_ht = _col(_full, np.where(TEMPORAL["ht"])[0])
    dis_all = [int(d) for d in M["diseases"]]
    folds = {"train": [d for d in dis_all if n_tr[d] >= 2], "cal": [d for d in dis_all if n_hc[d] >= 1],
             "test": [d for d in dis_all if n_ht[d] >= 1]}
    for k in ("cal", "test"): rng.shuffle(folds[k])
    rng.shuffle(folds["train"]); folds["train"] = folds["train"][: a.n]; folds["cal"] = folds["cal"][: a.eval_n]; folds["test"] = folds["test"][: a.eval_n]
else:
    rng.shuffle(cands)
    folds = {"train": cands[: a.n], "cal": cands[a.n: a.n + a.eval_n], "test": cands[a.n + a.eval_n: a.n + 2 * a.eval_n]}
print({k: len(v) for k, v in folds.items()}, flush=True)

if TEMPORAL:
    HELD_D = np.isin(D, np.where(TEMPORAL["hc"] | TEMPORAL["ht"] | TEMPORAL["hf"])[0])
    HC_D = np.isin(D, np.where(TEMPORAL["hc"])[0]); HT_D = np.isin(D, np.where(TEMPORAL["ht"])[0])
    HF_D = np.isin(D, np.where(TEMPORAL["hf"])[0])
    def tlabels(dis, role):
        """(positives, candidate mask) for a disease in one period. train: what was known at the cutoff. cal: the
        pairs first recorded for drugs approved in (C1, C2]. test: pairs for drugs approved in the test window.
        Drugs already known for the disease at that point are not candidates - nobody asks for what is already
        listed. With a bounded window, drugs approved after C3 did not exist in the period being emulated, so
        they are not candidates either, in any role."""
        known = np.asarray(IND[:, dis].todense()).ravel()[D] > 0                    # masked: train-era + undated
        full = np.asarray(IND_FULL[:, dis].todense()).ravel()[D] > 0
        if role == "train": return known, ~HELD_D
        if role == "cal": return full & HC_D, ~known & ~HT_D & ~HF_D
        return full & HT_D, ~known & ~(full & HC_D) & ~HF_D

# ---------------------------------------------------------------- train fold: sampled negatives
X, Y = [], []
for n, dis in enumerate(folds["train"]):
    y = labels(dis, half=DRUGDIR) if not TEMPORAL else tlabels(dis, "train")[0]; Z = feats(dis, half=DRUGDIR); pi = np.where(y)[0]
    if not len(pi): continue
    _pool = np.where(~y)[0] if not TEMPORAL else np.where(~y & ~HELD_D)[0]
    ni = rng.choice(_pool, size=min(a.neg, len(_pool)), replace=False)
    idx = np.r_[pi, ni]; X.append(Z[idx][:, cidx]); Y.append(np.r_[np.ones(len(pi)), np.zeros(len(ni))])
    if n % 200 == 0: print(f"  train {n}/{len(folds['train'])} ({time.time()-t0:.0f}s)", flush=True)
Xtr = np.concatenate(X); ytr = np.concatenate(Y)
model = Ensemble(kind=a.model).fit(Xtr, ytr, l2=2.0, seed=a.seed)
w = model.w if model.w is not None else np.zeros(Xtr.shape[1]); b = model.b
print(f"\ntrain matrix {Xtr.shape}, pos={int(ytr.sum())}  model={a.model}")
if model.w is not None:
    print("linear weights:")
    for c, v in sorted(zip(USE, w), key=lambda x: -abs(x[1])): print(f"  {c:14s} {v:+.3f}")
if model.booster is not None:
    imp = model.booster.feature_importances_
    print("tree gain importance:")
    for c, v in sorted(zip(USE, imp), key=lambda x: -x[1])[:10]: print(f"  {c:14s} {v:.3f}")

# ---------------------------------------------------------------- cal/test folds: FULL drug pool
prior = (np.log1p(np.asarray((IND[:, POOL] > 0).sum(0)).ravel()) if DRUGDIR else np.log1p(M["drug_nind"][D])).astype(np.float32)
def sweep(ds, tag):
    """Also returns, per kept disease, how many drugs the graph already records for it. That count is the
    Mondrian stratum variable - a property of the DISEASE, fixed before any candidate is scored, and known
    at serving time, because when someone asks "what else for IBD" the graph already lists IBD's drugs."""
    S, L, extra, nk = [], [], {c: [] for c in ("gene_direct", "dis_transfer", "txgnn", "pheno_treat")}, []
    for n, dis in enumerate(ds):
        if TEMPORAL:
            y, kp = tlabels(dis, tag)
            y = y & kp
            if y.sum() == 0: continue
            Z = feats(dis)[kp]; y = y[kp]; KEEP[tag].append(kp)
            S.append(model.score(Z[:, cidx]).astype(np.float32)); L.append(y)
            nk.append(int((np.asarray(IND[:, dis].todense()).ravel()[D] > 0).sum()))     # drugs the graph lists at the cutoff
        else:
            y = labels(dis, half=DRUGDIR); Z = feats(dis, half=DRUGDIR)
            if y.sum() == 0: continue
            S.append(model.score(Z[:, cidx]).astype(np.float32)); L.append(y); nk.append(int(y.sum()))
        for c in extra: extra[c].append(Z[:, CHANNELS.index(c)].astype(np.float32) if (c != "txgnn" or tx) else np.zeros(Z.shape[0], np.float32))
        if n % 100 == 0: print(f"  {tag} {n}/{len(ds)} ({time.time()-t0:.0f}s)", flush=True)
    return S, L, extra, np.asarray(nk)
KEEP = {"cal": [], "test": []}
Sc, Lc, _, NKc = sweep(folds["cal"], "cal")
St, Lt, Et, NKt = sweep(folds["test"], "test")
def wpct(arrs):
    """within-disease percentile of the score: removes per-disease difficulty so the conformal
    calibration and test folds are exchangeable (Mondrian normalisation)."""
    return [ (v.argsort().argsort() / max(len(v) - 1, 1)).astype(np.float32) for v in arrs ]
Wc, Wt = wpct(Sc), wpct(St)
wc = np.concatenate(Wc); wt = np.concatenate(Wt)
sc = np.concatenate(Sc); yc = np.concatenate(Lc).astype(float)
st = np.concatenate(St); yt = np.concatenate(Lt).astype(float)
print(f"\nfull-pool calibration set {sc.shape} base rate 1 in {len(yc)/max(yc.sum(),1):.0f}", flush=True)

iso = Isotonic().fit(sc, yc)
cal_pos = np.sort(wc[yc == 1])          # conformal calibration = POSITIVES, on the within-disease scale
pt = iso(st); praw = sigmoid(st)
cr = calibration_report(pt, yt); cr_raw = calibration_report(praw, yt)
print(f"\ncalibration (held-out {'drugs' if DRUGDIR else 'diseases'}, full pool, base rate 1 in {1/cr['base_rate']:.0f}):")
print(f"  ECE            sigmoid {cr_raw['ece']:.5f} -> isotonic {cr['ece']:.5f}")
print(f"  Brier          sigmoid {cr_raw['brier']:.5f} -> isotonic {cr['brier']:.5f}  (skill vs base rate {cr['brier_skill']:+.4f})")
print(f"  Cox slope      {cr['calibration_slope']:.3f}  (1.0 = perfect)   intercept {cr['calibration_intercept']:+.3f}  (0 = perfect)")
print(f"  Spiegelhalter  z = {cr['spiegelhalter_z']:+.2f}  -> {'consistent with calibrated' if cr['calibrated_by_z'] else 'detectably off (n is large, so judge the magnitudes too)'}")
d_ = cr["decision_region"]
print(f"  decision region (top 1%, n={d_['n']}): predicted {d_['mean_predicted']:.4f} vs observed {d_['observed']:.4f}  (ECE {d_['ece_top1pct']:.5f})")
lo_i, hi_i = iso.interval(st)
print(f"  Venn-ABERS interval width: median {np.median(hi_i-lo_i):.2e}, at the top 1% {np.median((hi_i-lo_i)[np.argsort(-pt)[:max(len(pt)//100,50)]]):.2e}")
print("  reliability (predicted vs observed):")
for r in reliability(pt, yt, 8): print(f"    p={r['predicted']:.4f}  observed={r['observed']:.4f}  n={r['n']}")

# ---------------------------------------------------------------- ranking over the full pool
def auprc(y, s):
    o = np.argsort(-s); y = y[o]; c = np.cumsum(y)
    return float(((c / np.arange(1, len(y) + 1)) * y).sum() / max(y.sum(), 1))

def auroc(y, s):
    o = np.argsort(s); y = y[o].astype(bool); n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return float("nan")
    ranks = np.arange(1, len(y) + 1)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
methods = {"composite": St, "degree_prior": [prior] * len(St) if not TEMPORAL else [prior[k] for k in KEEP["test"]], "gene_direct": Et["gene_direct"],
           "dis_transfer": Et["dis_transfer"], "pheno_treat": Et["pheno_treat"],
           "random": [rng.random(len(v)).astype(np.float32) for v in St]}
if tx: methods["txgnn"] = Et["txgnn"]
res = {}
for nm, arrs in methods.items():
    ap_, r50, r100, mr, au = [], [], [], [], []
    for s, y in zip(arrs, Lt):
        ap_.append(auprc(y.astype(float), s)); au.append(auroc(y, s)); o = np.argsort(-s)
        yy = y[o]; r50.append(yy[:50].sum() / y.sum()); r100.append(yy[:100].sum() / y.sum())
        mr.append(np.median(np.where(yy)[0] + 1))
    res[nm] = {"AUPRC": float(np.mean(ap_)), "Recall@50": float(np.mean(r50)),
               "Recall@100": float(np.mean(r100)), "median_rank": float(np.median(mr)),
               "median_AUROC": float(np.nanmedian(au))}
print("  (MSI, Ruiz et al. Nat Commun 2021, reports median AUROC / mean AP / mean Recall@50 on a full ranking: 0.705 / 0.091 / 0.347 over 1,661 drugs)")
print(f"\nranking over the FULL {len(St[0])}-{'disease' if DRUGDIR else 'drug'} pool, {len(St)} held-out {'drugs' if DRUGDIR else 'diseases'}:")
for k, v in sorted(res.items(), key=lambda x: -x[1]["AUPRC"]):
    print(f"  {k:14s} medAUROC {v['median_AUROC']:.3f}  meanAP {v['AUPRC']:.4f}  R@50 {v['Recall@50']:.3f}  R@100 {v['Recall@100']:.3f}  med.rank {v['median_rank']:.0f}")

# ---------------------------------------------------------------- conformal + decision policy
#
# MONDRIAN STRATA. The pooled calibration set concatenates every positive from every calibration disease,
# so a disease with 200 recorded indications contributes 200 points and one with 2 contributes 2. Diseases
# with many indications are systematically EASIER - their positives rank higher - so the pooled quantile is
# dragged toward the easy end, and test positives from hard diseases fall below it far more often than
# 1-alpha. Measured consequence before this fix: 80.5% coverage at a 90% stated level.
#
# So the calibration positives are split into bands of disease difficulty, by how many drugs the graph
# already records for the disease, and a test disease is compared against its own band.
ALPHAS = (0.05, 0.1, 0.2, 0.5)
n_bands = max(2, int(a.strata))
edges = list(np.quantile(NKc, np.linspace(0, 1, n_bands + 1)[1:-1])) if n_bands > 1 else []
def band(v): return int(np.searchsorted(edges, float(v), "right"))
dis_of_pos_c = np.concatenate([np.full(len(v), i) for i, v in enumerate(Lc)])
dis_of_pos_t = np.concatenate([np.full(len(v), i) for i, v in enumerate(Lt)])
bc = np.array([band(NKc[i]) for i in dis_of_pos_c]); bt = np.array([band(NKt[i]) for i in dis_of_pos_t])
strata = {}
for k in range(n_bands):
    v = np.sort(wc[(yc == 1) & (bc == k)])
    if len(v) >= 50: strata[k] = v
print(f"\nconformal strata: {n_bands} bands of disease difficulty by recorded-drug count, "
      f"edges {[round(float(e),1) for e in edges]}")
for k in range(n_bands):
    nd = int((np.array([band(v) for v in NKc]) == k).sum())
    print(f"    band {k}: {nd:3d} calibration diseases, "
          f"{int(((yc == 1) & (bc == k)).sum()):5d} positives"
          f"{'' if k in strata else '   (too few - falls back to pooled)'}")

# NORMALISED NONCONFORMITY - the scheme the per-band numbers actually argue for.
#
# The band table says the UNDER-covered diseases are the ones with MANY recorded drugs (band 3: 0.857),
# not the rare ones (band 0: 0.939). That has a mechanical cause, not a statistical one. If a disease has
# m true indications among N=14,920 candidates, then even a PERFECT model puts its worst positive at
# within-disease percentile 1 - m/N. With m=200 that ceiling is 0.987; with m=2 it is 0.9999. Big diseases
# therefore have structurally lower-percentile positives, and a quantile pooled across diseases - or even
# within a band, because a band is still a range of m - under-covers them.
#
# So divide it out: for a drug at rank r from the top, score u = r / m. A perfect model gives every
# positive u < 1 whatever m is. Feeding -u into the same machinery keeps "higher is better" and the
# existing conformal arithmetic unchanged.
NDRUG = int(np.mean([len(v) for v in St]))
def normed(W, NK):
    return [-((NDRUG - 1) * (1.0 - v) / max(int(NK[i]), 1)).astype(np.float32) for i, v in enumerate(W)]
Uc, Ut = normed(Wc, NKc), normed(Wt, NKt)
uc, ut = np.concatenate(Uc), np.concatenate(Ut)
cal_norm = np.sort(uc[yc == 1])

comb_pooled = Combiner(USE, w, b, iso, cal_pos, Policy(), {}, model=model)
comb_mondrian = Combiner(USE, w, b, iso, cal_pos, Policy(), {}, model=model,
                         cal_strata=strata, strata_edges=edges, scheme="mondrian")
comb_norm = Combiner(USE, w, b, iso, cal_norm, Policy(), {}, model=model, scheme="normalised")
strata_n = {}
for k in range(n_bands):
    v = np.sort(uc[(yc == 1) & (bc == k)])
    if len(v) >= 50: strata_n[k] = v
comb_mn = Combiner(USE, w, b, iso, cal_norm, Policy(), {}, model=model,
                   cal_strata=strata_n, strata_edges=edges, scheme="mondrian_normalised")
# (combiner, test arrays, calibration arrays) - the array differs because the normalised schemes
# calibrate on u = rank_from_top / n_known rather than on the within-disease percentile.
SCHEMES = {"pooled": (comb_pooled, Wt, Wc), "mondrian": (comb_mondrian, Wt, Wc),
           "normalised": (comb_norm, Ut, Uc), "mondrian_normalised": (comb_mn, Ut, Uc)}
comb = SCHEMES.get(a.conformal, (comb_mn, Ut, Uc))[0]
def pvals(c, arrs, NK):
    return np.concatenate([c.pos_pct_s(v, n_known=NK[i]) for i, v in enumerate(arrs)])
PP = {k: pvals(c, at, NKt) for k, (c, at, _) in SCHEMES.items()}
COV = {k: {f"{al}": float((v[yt == 1] >= al).mean()) for al in ALPHAS} for k, v in PP.items()}
cov, cov_pooled = COV[a.conformal], COV["pooled"]
pp_t = PP[a.conformal]
_sel_arr = SCHEMES[a.conformal][1]
setsz = {f"{al}": float(np.median([(comb.pos_pct_s(v, n_known=NKt[i]) >= al).sum()
                                   for i, v in enumerate(_sel_arr)])) for al in ALPHAS}
NAMES = ["pooled", "mondrian", "normalised", "mondrian_normalised"]
print("\nconformal (label-conditional). alpha -> observed coverage of true indications [target 1-alpha]:")
print("    " + f"{'alpha':6s} {'target':>7s} " + " ".join(f"{n[:11]:>11s}" for n in NAMES)
      + f"   median candidates/disease ({a.conformal})")
for k in ALPHAS:
    kk = f"{k}"
    print("    " + f"{kk:6s} {1-k:7.2f} " + " ".join(f"{COV[n][kk]:11.3f}" for n in NAMES)
          + f"   {setsz[kk]:.0f}")
print(f"    (shipped scheme: {a.conformal})")
# the honest summary statistic: how far from nominal, worst case over the four levels
print("    worst |observed - target| over the four levels:")
for n in NAMES:
    print(f"      {n:22s} {max(abs(COV[n][f'{al}'] - (1-al)) for al in ALPHAS):.3f}")
# coverage per band, which a pooled number can hide entirely
print("    coverage by band (Mondrian), alpha=0.1:")
cov_band = {}
print(f"    {'band':8s} {'pooled':>8s} {'mondrian':>9s} {'normalised':>11s}   positives")
for k in range(n_bands):
    m = (yt == 1) & (bt == k)
    if m.sum() == 0: continue
    cov_band[k] = float((PP[a.conformal][m] >= 0.1).mean())
    print(f"    band {k}  " + " ".join(f"{float((PP[n][m] >= .1).mean()):11.3f}" for n in NAMES)
          + f"   {int(m.sum())}")

def pol_feats(p, cf, wp):
    lo = np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9))) / 5.0
    return np.stack([lo, cf, wp, lo * cf, np.ones_like(p)], 1).astype(np.float64)
pc = iso(sc)
cfc = pvals(comb, SCHEMES[a.conformal][2], NKc)
pos = np.where(yc > 0)[0]; neg = rng.choice(np.where(yc == 0)[0], size=min(300000, int((yc == 0).sum())), replace=False)
sub = np.r_[pos, neg]; sw = np.r_[np.ones(len(pos)), np.full(len(neg), (yc == 0).sum() / len(neg))]
pol = Policy().warm_start().fit(pol_feats(pc[sub], cfc[sub], wc[sub]), yc[sub], seed=a.seed, sw=sw, lr=0.01)
Ft = pol_feats(pt, pp_t, wt); acts = np.array(pol.act(Ft))
util = lambda arr: float(np.mean([UTILITY[ACT_ORDER[ACTIONS.index(x)], int(y)] for x, y in zip(arr, yt)]))
u_pol = util(acts)
fixed = max(((float(np.mean(np.where(pt >= th, UTILITY[0, yt.astype(int)], UTILITY[2, yt.astype(int)]))), float(th))
             for th in np.unique(np.quantile(pt, np.linspace(0.5, 0.99999, 40)))), key=lambda z: z[0])
print(f"\ndecision policy utility/pair {u_pol:+.4f}   best fixed threshold {fixed[0]:+.4f} (p>={fixed[1]:.5f})   always-discard {float(np.mean([UTILITY[2,int(y)] for y in yt])):+.4f}")
bayes = np.array(Policy().warm_start().act(Ft))
print(f"  (warm-start Bayes rule alone: {util(bayes):+.4f})")
print("action mix:", {k: int((acts == k).sum()) for k in ACTIONS},
      " | precision of PRIORITISE:", f"{yt[acts=='PRIORITISE'].mean():.3f}" if (acts == 'PRIORITISE').any() else "n/a")

report = {"mode": "temporal" if TEMPORAL else ("zeroshot" if a.zeroshot_only else "random"),
          "temporal": ({"known_through": TEMPORAL["c1"], "calibrate_through": TEMPORAL["c2"], "test_through": TEMPORAL["c3"],
                        "held_cal_drugs": int(TEMPORAL["hc"].sum()), "held_test_drugs": int(TEMPORAL["ht"].sum()),
                        "held_future_drugs": int(TEMPORAL["hf"].sum())} if TEMPORAL else None), "n_diseases": {k: len(v) for k, v in folds.items()},
          "n_drugs": int(len(St[0])), "direction": a.direction, "base_rate": float(yc.mean()), "ranking": res, "conformal_coverage": cov, "reward_ratio": float(__import__("os").environ.get("TRAG_REWARD", 200.0)),
          "conformal_set_size": setsz, "conformal_scheme": a.conformal,
          "conformal_coverage_all_schemes": COV, "conformal_coverage_pooled": cov_pooled,
          "conformal_coverage_by_band": {str(k): v for k, v in cov_band.items()},
          "conformal_strata_edges": [float(e) for e in edges],
          "ece_raw": ece(praw, yt), "ece_calibrated": ece(pt, yt),
          "brier": float(np.mean((pt - yt) ** 2)), "reliability": reliability(pt, yt, 8),
          "weights": dict(zip(USE, w.tolist())), "policy_utility": u_pol, "bayes_utility": None, "fixed_threshold_utility": fixed[0],
          "model": a.model, "txgnn": bool(tx), "trained": time.strftime("%Y-%m-%d %H:%M")}
Combiner(USE, w, b, iso, comb.cal, pol, report, model=model,
         cal_strata=comb.cal_strata, strata_edges=comb.strata_edges, scheme=comb.scheme).dump(a.out)
print(f"\nwrote {a.out} in {time.time()-t0:.0f}s")
