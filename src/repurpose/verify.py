"""Second-stage verification and refinement of a hypothesis.

The ranker answers "does the graph point here?". The verifier asks a deliberately DIFFERENT question:
"is this molecule a plausible agent for this disease at all?" - using signals the ranker never sees, so that
agreement between them is informative rather than circular.

Verification signals
  physicochemical   Lipinski, Veber and a CNS-MPO-style score from MW / logP / TPSA / Lipinski violations.
                    HONEST LIMIT: OptimusKG carries no protein structures and no binding affinities, so there
                    is no docking and no free-energy term here. These are rule-based druglikeness and exposure
                    heuristics, not physics. Claiming otherwise would be false.
  modality fit      biologics cannot act intracellularly or cross the blood-brain barrier; small molecules can.
  target tractability  whether the drug's targets are in classes the graph shows to be druggable at all.
  exposure          is the target expressed in tissue relevant to the disease.
  safety load       black box, withdrawal, recorded adverse events overlapping the disease's own phenotypes.

Three learners with different inductive biases vote: logistic (linear, interpretable), SVM (margin, RBF),
XGBoost (interactions). They are STACKED and the stack is calibrated separately, so the verifier emits its own
calibrated probability. Disagreement between the three is reported as epistemic uncertainty, and disagreement
between verifier and ranker is the refinement trigger.
"""
from __future__ import annotations
import numpy as np

# Deliberately EXCLUDED: number of existing indications, and approval year. Both are popularity proxies, and
# a verifier that leans on them is not independent of the ranker - it just re-learns "famous drug wins", which
# is the exact confounder the whole system is built to resist. The verifier judges the MOLECULE and its fit to
# the disease, not its fame. (First fit put n_existing_indications at 0.40 importance; it is gone.)
FEATS = ["mw", "logp", "tpsa", "lipinski_ok", "veber_ok", "cns_mpo", "is_small_molecule", "is_biologic",
         "n_targets", "target_tractable", "tissue_match", "safety_load", "black_box", "withdrawn"]


def _nan0(x, d=0.0):
    x = np.asarray(x, np.float64)
    return np.where(np.isnan(x), d, x)


def cns_mpo(mw, logp, tpsa):
    """CNS multiparameter-optimisation style desirability in [0,1] from the three properties we actually have.
    A coarse proxy for the published 6-property CNS MPO - we lack pKa and HBD."""
    def ramp(v, good, bad):
        with np.errstate(invalid="ignore"):
            return np.clip((bad - v) / (bad - good), 0, 1) if bad > good else np.clip((v - bad) / (good - bad), 0, 1)
    return (ramp(mw, 360.0, 500.0) + ramp(logp, 3.0, 5.0) + ramp(tpsa, 60.0, 120.0)) / 3.0


def features(M, drugs: np.ndarray, dis: int) -> np.ndarray:
    mw = _nan0(M["drug_mw"][drugs], 400.0); lp = _nan0(M["drug_logp"][drugs], 2.5); tp = _nan0(M["drug_tpsa"][drugs], 80.0)
    lip = ((mw <= 500) & (lp <= 5)).astype(float)
    veb = ((tp <= 140)).astype(float)
    mpo = cns_mpo(mw, lp, tp)
    small = (M["drug_type"][drugs] == 1).astype(float)
    bio = (M["drug_type"][drugs] == 2).astype(float)
    nt = np.log1p(M["drug_ntarget"][drugs])
    # tractability: fraction of the drug's targets that sit in a named target class
    DT = M["DT"]; tract = np.zeros(len(drugs))
    gene_has_class = M.get("gene_tractable")
    if gene_has_class is not None:
        for i, d in enumerate(drugs):
            idx = DT[d].indices
            if len(idx): tract[i] = float(gene_has_class[idx].mean())
    gvec = np.asarray(M["DG"][dis].todense()).ravel()
    dis_genes = set(gvec.nonzero()[0].tolist())
    tissue = np.zeros(len(drugs))
    for i, d in enumerate(drugs):
        idx = DT[d].indices
        if len(idx): tissue[i] = float(len(set(idx.tolist()) & dis_genes)) / len(idx)
    phen = set(M["DP"][dis].indices.tolist())
    safety = np.array([len(set(M["PADR"][d].indices.tolist()) & phen) for d in drugs], float)
    bb = M["drug_blackbox"][drugs].astype(float); wd = M["drug_withdrawn"][drugs].astype(float)
    return np.column_stack([mw / 500.0, lp / 5.0, tp / 140.0, lip, veb, mpo, small, bio, nt / 5.0,
                            tract, tissue, np.log1p(safety), bb, wd]).astype(np.float32)


class Verifier:
    """logistic + SVM + XGBoost, stacked and calibrated as one."""

    def __init__(self, seed=0):
        self.seed = seed; self.models = {}; self.iso = None; self.w = None

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import LinearSVC
        from sklearn.calibration import CalibratedClassifierCV
        import xgboost as xgb
        from .calibrate import Isotonic
        rng = np.random.default_rng(self.seed)
        n = len(y); idx = rng.permutation(n); cut = int(0.75 * n)
        tr, ca = idx[:cut], idx[cut:]
        pos = max(float(y[tr].sum()), 1.0); spw = float((len(tr) - pos) / pos)
        self.models["logistic"] = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0).fit(X[tr], y[tr])
        self.models["svm"] = CalibratedClassifierCV(
            LinearSVC(C=0.5, class_weight="balanced", max_iter=5000), method="sigmoid", cv=3).fit(X[tr], y[tr])
        self.models["xgboost"] = xgb.XGBClassifier(
            n_estimators=250, max_depth=4, learning_rate=0.07, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=2.0, min_child_weight=8, scale_pos_weight=spw, tree_method="hist",
            n_jobs=8, random_state=self.seed, eval_metric="aucpr").fit(X[tr], y[tr])
        P = self._stack(X[ca])
        self.w = np.ones(P.shape[1]) / P.shape[1]
        self.iso = Isotonic().fit(P @ self.w, y[ca])
        return self

    def _stack(self, X):
        return np.column_stack([m.predict_proba(X)[:, 1] for m in self.models.values()])

    def predict(self, X) -> dict:
        P = self._stack(X)
        raw = P @ self.w
        return {"probability": self.iso(raw) if self.iso is not None else raw,
                "per_model": {k: P[:, i] for i, k in enumerate(self.models)},
                "disagreement": P.max(1) - P.min(1)}


def agreement(rank_p: np.ndarray, verify_p: np.ndarray) -> np.ndarray:
    """Do the two stages RANK this candidate alike, among the candidates under consideration?

    Comparing the two probabilities directly is a category error and it showed: the verifier is fitted on a
    roughly balanced sample (base rate 0.229) while the ranker serves at 1 in 369, so the verifier's numbers
    are systematically the larger ones. On a measured sample of 5 diseases x top-40, a log-ratio rule called
    123 of 200 candidates "verifier_only" - a flag that fires on most rows teaches a reader to ignore it,
    which is the same failure the physics CONFLICT flag had.

    So compare POSITIONS, not magnitudes: each stage's percentile within the same candidate set. A gap here
    means the two stages genuinely order this candidate differently, whatever scale each is calibrated on.
    """
    def pct(v):
        v = np.asarray(v, float); n = len(v)
        if n < 2: return np.zeros(n)
        return v.argsort().argsort() / (n - 1)
    return pct(rank_p) - pct(verify_p)          # >0: the graph likes it more than the molecule does


def refine(rank_p: np.ndarray, verify_p: np.ndarray, disagree: np.ndarray) -> dict:
    """Combine the two stages without letting either silently dominate.

    Agreement raises confidence; disagreement is surfaced, not averaged away. A candidate the ranker loves and
    the verifier rejects is exactly the case a human should look at, so it is flagged rather than buried.
    """
    rp = np.clip(rank_p, 1e-9, 1); vp = np.clip(verify_p, 1e-9, 1)
    combined = np.sqrt(rp * vp)                       # geometric mean: both must be non-trivial
    gap = np.abs(np.log10(rp) - np.log10(vp))
    verdict = np.where(gap < 0.5, "agree", np.where(rp > vp, "ranker_only", "verifier_only"))
    return {"combined": combined, "gap_log10": gap, "verdict": verdict,
            "confidence": np.clip(1.0 - gap / 3.0, 0, 1) * (1.0 - np.clip(disagree, 0, 1))}
