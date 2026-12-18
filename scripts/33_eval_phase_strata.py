"""What does a 'positive' actually mean here? Re-score the SAME ranking against stricter positive sets.

OptimusKG's INDICATION relation is overwhelmingly Open Targets' indication edge, which is derived from
ClinicalTrials.gov. A phase-1 trial that was abandoned and a drug on the FDA label are the same edge type.
So the headline AP 0.2728 answers "was a trial run?" at least as much as "does the drug work?".

This script does not refit anything. It takes the fitted composite, ranks the full drug pool for held-out
diseases exactly as scripts/21 does, and recomputes AP / R@50 / median rank under four definitions of the
positive label, from loosest to strictest:

  any         every INDICATION / OFF_LABEL edge                   (what we have been reporting)
  phase>=3    the trial reached phase 3
  phase 4     the trial reached phase 4                           (closest thing in the graph to "approved")
  label       DrugCentral asserts it, i.e. it is on a drug label  (curated, not trial-derived)

Drugs that are positive under a LOOSER definition but not the stricter one are REMOVED from the candidate
pool rather than counted as negatives: a phase-2 drug is not a known failure, it is unknown, and scoring it
as a negative would manufacture a penalty repoDB has not earned. scripts/32 handles the real failures.

  PYTHONPATH=src python scripts/33_eval_phase_strata.py --eval-n 200
"""
from __future__ import annotations
import argparse, json, os, pickle, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from repurpose.engine import Engine
from repurpose.channels import CHANNELS, AUG

PHASE_PKL = "cache/ind_phase.pkl"
OUT = "cache/phase_strata.json"


def indication_phase(M) -> dict[tuple[int, int], dict]:
    """(drug concept, disease concept) -> {'phase': float|None, 'label': bool, 'ncts': [...]}.

    Concept merge collapses parallel edges, so the max phase and the OR of the label flag are taken.
    """
    if os.path.exists(PHASE_PKL):
        return pickle.load(open(PHASE_PKL, "rb"))
    co = M["concept_of_id"]
    e = pd.read_parquet("data/optimuskg/edges/drug_disease.parquet")
    e = e[e.relation.isin(["INDICATION", "OFF_LABEL_USE"])]
    out: dict[tuple[int, int], dict] = {}
    for a, b, p in zip(e["from"], e["to"], e.properties):
        i, j = co.get(a), co.get(b)
        if i is None or j is None: continue
        s = p.get("sources") if isinstance(p.get("sources"), dict) else {}
        dv = s.get("direct")
        direct = set() if dv is None else {str(x) for x in dv}
        ph = p.get("highest_clinical_trial_phase")
        rv = p.get("reference_ids")
        ncts = [] if rv is None else [str(x) for x in rv if str(x).startswith("NCT")]
        d = out.setdefault((i, j), {"phase": None, "label": False, "ncts": []})
        if ph is not None and (d["phase"] is None or ph > d["phase"]): d["phase"] = float(ph)
        d["label"] |= "DRUG_CENTRAL" in direct
        d["ncts"].extend(ncts)
    for d in out.values(): d["ncts"] = sorted(set(d["ncts"]))
    os.makedirs("cache", exist_ok=True)
    pickle.dump(out, open(PHASE_PKL, "wb"))
    return out


STRATA = {
    "any":      lambda d: True,
    "phase>=3": lambda d: d["phase"] is not None and d["phase"] >= 3,
    "phase 4":  lambda d: d["phase"] is not None and d["phase"] >= 4,
    "label":    lambda d: d["label"],
}


def ap_at(y, s):
    o = np.argsort(-s, kind="mergesort"); y = y[o]
    if y.sum() == 0: return float("nan")
    tp = np.cumsum(y)
    return float(((tp / np.arange(1, len(y) + 1)) * y).sum() / y.sum())


def main():
    pr = argparse.ArgumentParser()
    pr.add_argument("--n", type=int, default=900, help="training diseases - only to reproduce the split")
    pr.add_argument("--eval-n", type=int, default=200)
    pr.add_argument("--seed", type=int, default=0)
    a = pr.parse_args()

    eng = Engine(); M, bank, conf, comb = eng.M, eng.bank, eng.conf, eng.comb
    if comb is None: sys.exit("no cache/combiner.json")
    D = eng.D; allf = CHANNELS + AUG; cidx = [allf.index(c) for c in comb.channels]
    PH = indication_phase(M)
    print(f"{len(PH)} merged indication edges carry phase/label provenance")

    # exactly the test fold scripts/21 uses: same candidate rule, same seed, same slice. The 'any' row below
    # therefore has to reproduce the README's headline AP; if it does not, this script is measuring something
    # else and nothing under it can be trusted.
    IND = M["IND"]; nind = np.asarray((IND > 0).sum(0)).ravel()
    cands = [int(d) for d in M["diseases"] if nind[d] >= 2]
    rng = np.random.default_rng(a.seed); rng.shuffle(cands)
    test = cands[a.n + a.eval_n: a.n + 2 * a.eval_n]
    print(f"{len(test)} held-out test diseases (seed {a.seed}, slice [{a.n+a.eval_n}:{a.n+2*a.eval_n}], "
          f"identical to scripts/21)")

    rows = {k: {"ap": [], "r50": [], "rank": [], "npos": []} for k in STRATA}
    t0 = time.time()
    for n, dis in enumerate(test):
        F, _ = bank.features_aug(dis, exclude=conf.family(dis) - {dis})
        s = comb.score(F[:, cidx])
        anypos = np.asarray(IND[:, dis].todense()).ravel()[D] > 0
        for name, keep in STRATA.items():
            strict = np.array([bool(anypos[i]) and keep(PH.get((int(c), dis), {"phase": None, "label": False}))
                               for i, c in enumerate(D)])
            drop = anypos & ~strict                      # looser-only positives: unknown, not negative
            m = ~drop
            y = strict[m].astype(int); sc = s[m]
            if y.sum() == 0: continue
            o = np.argsort(-sc, kind="mergesort")
            rows[name]["ap"].append(ap_at(y, sc))
            rows[name]["r50"].append(float(y[o][:50].sum() / y.sum()))
            rows[name]["rank"].append(float(np.median(np.where(y[o] == 1)[0] + 1)))
            rows[name]["npos"].append(int(y.sum()))
        if (n + 1) % 50 == 0: print(f"  {n+1}/{len(test)}  {time.time()-t0:.0f}s", flush=True)

    res = {}
    print(f"\n{'positive set':12s} {'diseases':>9s} {'mean pos':>9s} {'mean AP':>9s} {'R@50':>7s} {'med rank':>9s}")
    for k, v in rows.items():
        if not v["ap"]: continue
        res[k] = {"n_diseases": len(v["ap"]), "mean_positives": float(np.mean(v["npos"])),
                  "mean_ap": float(np.mean(v["ap"])), "r50": float(np.mean(v["r50"])),
                  "median_rank": float(np.median(v["rank"]))}
        r = res[k]
        print(f"{k:12s} {r['n_diseases']:9d} {r['mean_positives']:9.1f} {r['mean_ap']:9.4f} "
              f"{r['r50']:7.3f} {r['median_rank']:9.0f}")

    json.dump(res, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
