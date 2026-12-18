"""Turn heterogeneous channel z-scores into a CALIBRATED probability, then into a decision.

Three stages, each with its own held-out data (split by DISEASE, never by pair, so no disease is in two splits):

 1. combiner   logistic regression over the channel z-scores. Linear on purpose: the weights are readable
               ("pathway evidence is worth this much"), and a linear model cannot memorise a hub drug.
 2. calibration isotonic regression on a separate fold maps the raw score to a probability that MEANS what it
               says: of the pairs given p=0.3, about 30% really are indications. Reported as ECE / Brier /
               reliability curve. A ranker without this step cannot support a decision rule.
 3. conformal   split-conformal p-values give a distribution-free guarantee: at confidence 1-alpha the returned
               candidate set contains a true indication at the stated rate, whatever the model's miscalibration.

On top sits a DECISION POLICY trained by policy gradient (REINFORCE, a one-step contextual bandit): given the
calibrated probability, the conformal p-value and the confounder flags, it chooses PRIORITISE / WATCHLIST /
DISCARD to maximise an explicit research utility (a wet-lab follow-up costs; a missed true indication costs
more). This is what "calibrated decision" means here: the threshold is derived from utility, not guessed.
"""
from __future__ import annotations
import json, os, numpy as np

# utility of (action, truth) -- deliberately explicit so it can be argued with
# Research utility. REWARD is the value of one confirmed repurposing relative to one wasted follow-up study.
# Published repurposing economics put this in the hundreds-to-thousands; 200 is deliberately conservative and
# is the single number to argue with -- it sets the prioritisation threshold at p > 1/(1+REWARD).
REWARD = float(__import__("os").environ.get("TRAG_REWARD", 200.0))
UTILITY = np.array([[-1.0, REWARD],            # PRIORITISE: a wasted follow-up vs a real find
                    [-0.05, 0.25 * REWARD],    # WATCHLIST : cheap to keep, partial credit
                    [0.0, -0.05 * REWARD]], np.float32)   # DISCARD: free, but a missed hit is the real cost
ACTIONS = ["DISCARD", "WATCHLIST", "PRIORITISE"]
ACT_ORDER = [2, 1, 0]   # index into UTILITY rows


def sigmoid(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class Isotonic:
    """weighted isotonic regression, stack-based PAVA. Scores are binned first so it scales to millions of pairs."""
    def fit(self, x, y, bins=2000):
        x = np.asarray(x, float); y = np.asarray(y, float)
        if len(x) > bins * 4:                      # bin by score quantile, then regress on bin means
            edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
            idx = np.clip(np.searchsorted(edges, x, "right") - 1, 0, len(edges) - 2)
            w = np.bincount(idx, minlength=len(edges) - 1).astype(float)
            sy = np.bincount(idx, weights=y, minlength=len(edges) - 1)
            sx = np.bincount(idx, weights=x, minlength=len(edges) - 1)
            keep = w > 0; w = w[keep]; v = sy[keep] / w; xs = sx[keep] / w
        else:
            o = np.argsort(x); xs = x[o]; v = y[o].copy(); w = np.ones_like(v)
        vx, vv, vw = [], [], []                    # PAVA with a stack of pooled blocks
        for xi, vi, wi in zip(xs, v, w):
            vx.append(xi); vv.append(vi); vw.append(wi)
            while len(vv) > 1 and vv[-2] > vv[-1] + 1e-12:
                v2 = vv.pop(); w2 = vw.pop(); x2 = vx.pop()
                v1 = vv.pop(); w1 = vw.pop(); vx.pop()
                vv.append((v1 * w1 + v2 * w2) / (w1 + w2)); vw.append(w1 + w2); vx.append(x2)
        self.x = np.array(vx); self.v = np.clip(np.array(vv), 1e-9, 1 - 1e-9); self.w = np.array(vw); return self

    def __call__(self, x): return np.interp(x, self.x, self.v)

    def interval(self, x):
        """Venn-ABERS-style probability INTERVAL: refit the local isotonic block with the test point labelled
        0 and then 1. The width is the resolution the calibration data actually supports at that score, so a
        candidate in a sparsely-populated score region honestly reports a wide interval instead of false
        precision. [p0, p1] brackets a calibrated probability."""
        x = np.asarray(x, float)
        i = np.clip(np.searchsorted(self.x, x, "left"), 0, len(self.x) - 1)
        n = np.maximum(self.w[i], 1.0); v = self.v[i]
        p0 = (v * n) / (n + 1.0)                 # test point pooled in as a negative
        p1 = (v * n + 1.0) / (n + 1.0)           # ... and as a positive
        return np.clip(p0, 0, 1), np.clip(p1, 0, 1)

    def dump(self): return {"x": self.x.tolist(), "v": self.v.tolist(), "w": self.w.tolist()}
    @classmethod
    def load(cls, d):
        o = cls(); o.x = np.array(d["x"]); o.v = np.array(d["v"])
        o.w = np.array(d.get("w", np.full(len(o.x), 100.0))); return o


def logistic_fit(X, y, l2=1.0, epochs=300, lr=0.25, class_balance=True):
    X = np.asarray(X, np.float64); y = np.asarray(y, np.float64)
    w = np.zeros(X.shape[1]); b = -3.0
    sw = np.ones_like(y)
    if class_balance:
        pos = y.sum(); neg = len(y) - pos
        sw = np.where(y > 0, neg / max(pos, 1), 1.0)
    sw = sw / sw.mean()
    for _ in range(epochs):
        p = sigmoid(X @ w + b); g = (p - y) * sw
        gw = X.T @ g / len(y) + l2 * w / len(y); gb = g.mean()
        w -= lr * gw; b -= lr * gb
    return w, b


def calibration_report(p, y, bins=12):
    """Calibration diagnostics that survive a 1-in-369 base rate.

    ECE alone is nearly meaningless here: predicting ~0 everywhere already scores a tiny ECE. So we also report
      * calibration slope / intercept (Cox): regress y on logit(p). Perfect = intercept 0, slope 1.
        Slope < 1 means over-confident spread, > 1 under-confident.
      * Spiegelhalter z: a formal test of calibration. |z| < 1.96 is consistent with being calibrated.
      * Brier skill score against the base rate: positive means better than always predicting prevalence.
      * ECE restricted to the DECISION REGION (top 1% of scores) - the only place calibration changes an action.
    """
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9); y = np.asarray(y, float)
    out = {"ece": ece(p, y, bins), "brier": float(np.mean((p - y) ** 2)), "base_rate": float(y.mean())}
    bb = float(np.mean((y.mean() - y) ** 2))
    out["brier_skill"] = float(1 - out["brier"] / bb) if bb > 0 else float("nan")
    # Cox calibration regression, solved by IRLS (Newton). Gradient descent does not converge on logits that
    # span +-20, and a half-converged slope looks exactly like miscalibration - so solve it exactly.
    lo = np.clip(np.log(p / (1 - p)), -15, 15)
    X = np.c_[np.ones(len(lo)), lo]; beta = np.zeros(2)
    for _ in range(60):
        eta = np.clip(X @ beta, -30, 30); mu = 1 / (1 + np.exp(-eta))
        W = np.maximum(mu * (1 - mu), 1e-12)
        g = X.T @ (y - mu); H = X.T @ (X * W[:, None])
        try: step = np.linalg.solve(H + 1e-9 * np.eye(2), g)
        except np.linalg.LinAlgError: break
        beta += step
        if np.max(np.abs(step)) < 1e-10: break
    out["calibration_intercept"] = float(beta[0]); out["calibration_slope"] = float(beta[1])
    num = float(np.sum((y - p) * (1 - 2 * p)))
    den = float(np.sqrt(np.sum((1 - 2 * p) ** 2 * p * (1 - p))))
    out["spiegelhalter_z"] = float(num / den) if den > 0 else float("nan")
    out["calibrated_by_z"] = bool(abs(out["spiegelhalter_z"]) < 1.96) if den > 0 else None
    k = max(int(0.01 * len(p)), 50)
    idx = np.argsort(-p)[:k]
    out["decision_region"] = {"top_frac": 0.01, "n": int(k), "mean_predicted": float(p[idx].mean()),
                              "observed": float(y[idx].mean()), "ece_top1pct": ece(p[idx], y[idx], 5)}
    return out


def ece(p, y, bins=10):
    p = np.asarray(p); y = np.asarray(y); e = 0.0
    edges = np.quantile(p, np.linspace(0, 1, bins + 1)); edges[0] -= 1e-9
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p > a) & (p <= b)
        if m.sum() < 5: continue
        e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def reliability(p, y, bins=10):
    out = []
    edges = np.quantile(p, np.linspace(0, 1, bins + 1)); edges[0] -= 1e-9
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p > a) & (p <= b)
        if m.sum() < 5: continue
        out.append({"predicted": float(p[m].mean()), "observed": float(y[m].mean()), "n": int(m.sum())})
    return out


class Policy:
    """3-action softmax policy over [p, conformal, n_flags, penalty, margin]; REINFORCE with a mean baseline."""
    def __init__(self, dim=5):
        self.W = np.zeros((dim, 3)); self.b = np.array([0.5, 0.0, -0.5])

    def probs(self, F):
        z = F @ self.W + self.b; z -= z.max(1, keepdims=True); e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def warm_start(self, K=8.0):
        """Start from the analytic Bayes rule for the utility matrix.

        With a calibrated probability the optimal decision is a threshold: prioritise when the expected value
        of a follow-up beats doing nothing. The thresholds are solved from UTILITY directly, so REINFORCE only
        has to learn the CORRECTION that the extra features (conformal percentile, confounder flags) justify,
        instead of rediscovering the economics from sparse rewards.
        """
        def indiff(a1, a2):
            n1, p1 = UTILITY[a1]; n2, p2 = UTILITY[a2]
            d0 = n1 - n2; d1 = p1 - p2
            if abs(d1 - d0) < 1e-12: return 0.5
            return float(np.clip(-d0 / (d1 - d0), 1e-9, 1 - 1e-9))
        lo = lambda q: np.log(q / (1 - q)) / 5.0
        lw, lp = lo(indiff(1, 2)), lo(indiff(0, 1))
        self.W[:] = 0.0; self.W[0] = [0.0, K, 2 * K]
        self.b = np.array([0.0, -K * lw, -K * (lp + lw)])
        return self

    def fit(self, F, y, epochs=400, lr=0.05, seed=0, sw=None):
        rng = np.random.default_rng(seed); base = 0.0
        sw = np.ones(len(F)) if sw is None else np.asarray(sw, float) / np.mean(sw)
        for _ in range(epochs):
            P = self.probs(F)
            a = (P.cumsum(1) > rng.random((len(F), 1))).argmax(1)
            r = UTILITY[[ACT_ORDER[i] for i in a], y.astype(int)]
            r = r * sw
            adv = r - base; base = 0.9 * base + 0.1 * r.mean()
            G = P.copy(); G[np.arange(len(F)), a] -= 1.0
            G *= -adv[:, None]
            self.W += lr * (F.T @ G) / len(F); self.b += lr * G.mean(0)
        return self

    def act(self, F): return [ACTIONS[i] for i in self.probs(F).argmax(1)]
    def dump(self): return {"W": self.W.tolist(), "b": self.b.tolist()}
    @classmethod
    def load(cls, d):
        o = cls(); o.W = np.array(d["W"]); o.b = np.array(d["b"]); return o


class Ensemble:
    """Gradient-boosted trees + the linear model, averaged in rank space.

    The linear combiner cannot represent interactions ("pathway evidence only counts when the target is also
    disease-associated"); trees can, but they happily memorise the degree prior. Averaging their RANKS keeps
    the tree model's interactions while the linear model anchors it, and the blend is then calibrated as one
    model so the probability still means what it says.
    """
    def __init__(self, w=None, b=0.0, booster=None, kind="ensemble"):
        self.w = None if w is None else np.asarray(w); self.b = b; self.booster = booster; self.kind = kind

    @staticmethod
    def _rank(x):
        o = np.argsort(x); r = np.empty(len(x), float); r[o] = np.arange(len(x))
        return r / max(len(x) - 1, 1)

    def fit(self, X, y, l2=2.0, seed=0, sw=None):
        if self.kind in ("logistic", "ensemble"):
            self.w, self.b = logistic_fit(X, y, l2=l2)
        if self.kind in ("gbm", "ensemble"):
            import xgboost as xgb
            pos = max(float(y.sum()), 1.0)
            self.booster = xgb.XGBClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.06, subsample=0.8, colsample_bytree=0.8,
                reg_lambda=2.0, min_child_weight=8, scale_pos_weight=float((len(y) - pos) / pos),
                tree_method="hist", n_jobs=8, random_state=seed, eval_metric="aucpr",
                device=__import__("os").environ.get("TRAG_XGB_DEVICE", "cpu"))   # TRAG_XGB_DEVICE=cuda trains the trees on the GPU
            self.booster.fit(X, y)
        return self

    def score(self, X):
        if self.kind == "logistic": return X @ self.w + self.b
        g = self.booster.predict_proba(X)[:, 1]
        if self.kind == "gbm": return np.log(np.clip(g, 1e-9, 1 - 1e-9) / (1 - np.clip(g, 1e-9, 1 - 1e-9)))
        lin = X @ self.w + self.b
        return 0.5 * self._rank(lin) + 0.5 * self._rank(g)      # rank-average: scale-free, no model dominates

    def dump(self, path_prefix):
        d = {"kind": self.kind, "w": None if self.w is None else self.w.tolist(), "b": float(self.b)}
        if self.booster is not None:
            self.booster.save_model(path_prefix + ".xgb"); d["booster"] = path_prefix + ".xgb"
        return d

    @classmethod
    def load(cls, d):
        o = cls(d.get("w"), d.get("b", 0.0), None, d.get("kind", "logistic"))
        if d.get("booster") and os.path.exists(d["booster"]):
            import xgboost as xgb
            o.booster = xgb.XGBClassifier(); o.booster.load_model(d["booster"])
        return o


class Combiner:
    """the fitted artefact: weights + isotonic calibrator + conformal scores + policy"""
    def __init__(self, channels, w, b, iso, cal_scores, policy, report, model=None,
                 cal_strata=None, strata_edges=None, scheme="pooled"):
        self.channels = channels; self.model = model
        self.w = np.asarray(w) if w is not None else None; self.b = b
        self.iso = iso; self.cal = np.sort(np.asarray(cal_scores)); self.policy = policy; self.report = report
        # Mondrian strata: one calibration set per band of disease difficulty. See pos_pct_s().
        self.cal_strata = ({int(k): np.sort(np.asarray(v, np.float32)) for k, v in cal_strata.items()}
                           if cal_strata else None)
        self.strata_edges = np.asarray(strata_edges, np.float64) if strata_edges is not None else None
        self.scheme = scheme or "pooled"

    def score(self, Z):
        if self.model is not None: return self.model.score(Z)
        return Z @ self.w + self.b
    def prob(self, Z): return self.iso(self.score(Z))

    def pvalues(self, s, n_known=None):
        """Conformal p-values for one disease's whole candidate vector, under the FITTED scheme.

        This exists so serving cannot silently use a different scale from calibration. The normalised
        scheme calibrates on u = rank_from_top / n_known; if the server kept feeding plain within-disease
        percentiles the number on screen would be compared against a quantile of something else entirely,
        and it would look perfectly reasonable while meaning nothing.
        """
        s = np.asarray(s); n = len(s)
        wp = (s.argsort().argsort() / max(n - 1, 1)).astype(np.float32)
        # "mondrian_normalised" does both: divide out the structural m-dependence, THEN compare against
        # the calibration positives of diseases with a comparable m. Measured separately, each fixes one
        # end of the range and breaks the other - normalising alone took rare diseases from 0.98 to 0.44.
        if "normalised" in self.scheme and n_known:
            u = -((n - 1) * (1.0 - wp) / max(int(n_known), 1)).astype(np.float32)
            return self.pos_pct_s(u)
        return self.pos_pct_s(wp, n_known=n_known)

    def stratum_of(self, n_known):
        """Which difficulty band a disease falls in, from how many drugs the graph already records for it.

        A legitimate Mondrian stratum has to be a function of the OBJECT being predicted (the disease),
        fixed before any candidate is scored - this is, and it is available at serving time, because when
        someone asks "what else for IBD" the graph already lists IBD's drugs.
        """
        if self.strata_edges is None: return None
        return int(np.searchsorted(self.strata_edges, float(n_known), "right"))

    def pos_pct_s(self, s, n_known=None):
        """Fraction of KNOWN TRUE indications (calibration fold) that this score outranks.

        Split-conformal, label-conditional: the set {pos_pct >= alpha} contains a genuine indication with
        probability 1-alpha by exchangeability. 0.85 reads as "scores above 85% of drugs that really are
        indicated for comparable diseases".

        TWO CORRECTIONS over the first version, both of which cost coverage:

        1. FINITE SAMPLE. Split conformal needs (1 + #{cal <= s}) / (n + 1), not the plain empirical
           quantile #{cal < s} / n. The plain form is anti-conservative by about 1/n. Small here, wrong
           everywhere, and free to fix.

        2. MONDRIAN STRATA, which is the one that mattered. The pooled calibration set concatenates every
           positive from every calibration disease, so a disease with 200 recorded indications contributes
           200 points and one with 2 contributes 2. Diseases with many indications are systematically
           EASIER - their positives rank higher - so the pooled quantile is dragged toward the easy end and
           test positives from hard diseases fall below it far more often than 1-alpha. Passing `n_known`
           compares a disease against the calibration positives of comparable diseases instead.

        Without `n_known`, or without fitted strata, this falls back to the pooled set - so an older
        artefact keeps working and simply keeps the old behaviour.
        """
        s = np.asarray(s)
        cal = self.cal
        if n_known is not None and self.cal_strata:
            k = self.stratum_of(n_known)
            c = self.cal_strata.get(k)
            # a thinly populated band is worse than no band at all; fall back rather than trust 20 points
            if c is not None and len(c) >= 50: cal = c
        n = max(len(cal), 1)
        return (1.0 + np.searchsorted(cal, s, "right")) / (n + 1.0)

    def pos_pct(self, Z, n_known=None): return self.pos_pct_s(self.score(Z), n_known=n_known)

    def conformal_set(self, s, alpha=0.1, n_known=None):
        """candidates retained at confidence 1-alpha"""
        return self.pos_pct_s(s, n_known=n_known) >= alpha

    def dump(self, path):
        d = {"channels": self.channels, "w": None if self.w is None else self.w.tolist(), "b": float(self.b),
             "iso": self.iso.dump(), "cal": self.cal.tolist(), "policy": self.policy.dump(), "report": self.report}
        d["scheme"] = self.scheme
        if self.cal_strata is not None:
            d["cal_strata"] = {str(k): v.tolist() for k, v in self.cal_strata.items()}
            d["strata_edges"] = self.strata_edges.tolist()
        if self.model is not None: d["model"] = self.model.dump(path.replace(".json", ""))
        json.dump(d, open(path, "w"))

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        model = Ensemble.load(d["model"]) if d.get("model") else None
        return cls(d["channels"], d["w"], d["b"], Isotonic.load(d["iso"]), d["cal"],
                   Policy.load(d["policy"]), d["report"], model=model,
                   cal_strata=d.get("cal_strata"), strata_edges=d.get("strata_edges"),
                   scheme=d.get("scheme", "pooled"))
