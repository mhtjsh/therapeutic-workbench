"""The first HELD-OUT number any physics tool in this project has had.

`ionization` reports 30/31 on passive BBB penetration. That number is in-sample twice over: the 31 drugs
were hand-picked (and re-picked after the first version's failures), and the CNS-MPO cutoff of 0.67 was
chosen on that same set, where 0.65-0.70 is a flat plateau. The README has said so, which is better than
hiding it, but saying so is not the same as measuring it.

B3DB (github.com/theochem/B3DB) is 7,807 compounds with BBB+/BBB- labels drawn mostly from in vivo rodent
logBB, brain uptake index and microdialysis. It was pointed at us by Lantern Pharma's predictBBB whitepaper,
whose own ensemble reaches 94% accuracy / 95% sensitivity / 89% specificity on the TDC BBB_Martins split,
with prior published work at AUC-ROC 0.849-0.905. Those are the numbers to be measured against.

THE RULE IS NOT RETUNED HERE. The tool is run exactly as it ships. If MPO 0.67 is wrong on 7,807 compounds
then the in-sample 30/31 was flattering and that is the finding - which is precisely what happened the last
time this tool was measured properly (11/13 -> it was matching acid/base groups with regexes over the SMILES
string and missing the piperidine of donepezil entirely). A validation script that tunes the thing it is
validating measures nothing.

  PYTHONPATH=src python scripts/39_validate_bbb.py [--dry]
"""
from __future__ import annotations
import argparse, csv, json, pathlib, sys
import numpy as np
sys.path.insert(0, "src")
from repurpose.physics import run as prun, ACC

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "layers" / "b3db" / "B3DB_classification.tsv"
OUT = ROOT / "cache" / "bbb_b3db.json"


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg): return float("nan")
    a = np.concatenate([pos, neg]); r = np.empty(len(a)); o = a.argsort(kind="mergesort")
    r[o] = np.arange(1, len(a) + 1)
    s = a[o]; i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]: j += 1
        if j > i: r[o[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def block(name, rows):
    """rows: (predicted_bool, truth_bool, mpo, mw)"""
    if not rows: return None
    tp = sum(1 for p, t, _, _ in rows if p and t)
    tn = sum(1 for p, t, _, _ in rows if not p and not t)
    fp = sum(1 for p, t, _, _ in rows if p and not t)
    fn = sum(1 for p, t, _, _ in rows if not p and t)
    n = len(rows)
    acc = (tp + tn) / n
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    bal = (sens + spec) / 2
    au = auroc([m for _, t, m, _ in rows if t], [m for _, t, m, _ in rows if not t])
    print(f"\n{name}  (n={n}, BBB+ {tp+fn}, BBB- {tn+fp})")
    print(f"  accuracy    {acc:.3f}      balanced {bal:.3f}")
    print(f"  sensitivity {sens:.3f}  (BBB+ found)      specificity {spec:.3f}  (BBB- rejected)")
    print(f"  AUROC of the CNS-MPO score {au:.3f}   <- threshold-free, so it is the rule's real ceiling")
    print(f"  confusion   TP {tp}  FP {fp}  FN {fn}  TN {tn}")
    return {"n": n, "n_pos": tp + fn, "n_neg": tn + fp, "accuracy": round(acc, 4),
            "balanced_accuracy": round(bal, 4), "sensitivity": round(sens, 4),
            "specificity": round(spec, 4), "auroc_mpo": round(au, 4),
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}


def main():
    dry = "--dry" in sys.argv
    if not DATA.exists():
        sys.exit(f"missing {DATA} - see scripts/40_download_b3db.sh")
    rows_all, rows_small, bad = [], [], 0
    with open(DATA, newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            smi = (r.get("SMILES") or "").strip()
            lab = (r.get("BBB+/BBB-") or "").strip()
            if not smi or lab not in ("BBB+", "BBB-"): continue
            res = prun(["ionization"], smiles=smi)["ionization"]
            if not res.get("ok"): bad += 1; continue
            pred = "consistent with passive CNS exposure" in (res.get("verdict") or "")
            mw = float(res["values"]["MW"])
            row = (pred, lab == "BBB+", float(res["score"]), mw)
            rows_all.append(row)
            if mw <= 500.0: rows_small.append(row)
    print(f"B3DB: {len(rows_all)} compounds scored, {bad} unparseable")
    print("The tool is run EXACTLY as it ships. Nothing here is tuned on this set.")

    out = {"source": "B3DB (github.com/theochem/B3DB), BBB+/BBB- classification set",
           "scored": len(rows_all), "unparseable": bad,
           "in_sample_reference": ACC.get("ionization", {}),
           "all": block("ALL COMPOUNDS", rows_all),
           "mw_le_500": block("MW <= 500 Da  (the passive-diffusion scope the tool actually claims)",
                              rows_small)}
    print("\nFor context, from the predictBBB whitepaper (Lantern Pharma, 2025-07-06), on the TDC "
          "BBB_Martins split:")
    print("  their ensemble  accuracy 0.94  sensitivity 0.95  specificity 0.89")
    print("  prior published work  AUC-ROC 0.849-0.905, accuracy 0.798")
    print("  (different split and different compound set, so this is context, not a head-to-head.)")
    print("\nWHAT THIS TOOL IS BLIND TO, and B3DB contains plenty of all of it: carrier-mediated transport,")
    print("receptor-mediated transcytosis, adsorptive-mediated transcytosis (the peptide route), efflux")
    print("pumps, and a disrupted barrier. It models PASSIVE DIFFUSION and nothing else.")
    out["blind_to"] = ["carrier-mediated transport", "receptor-mediated transcytosis",
                       "adsorptive-mediated transcytosis (the cationic-peptide route)",
                       "efflux pumps (P-gp) - the documented standing miss, domperidone",
                       "a disrupted/leaky barrier, as in glioma, meningitis, MS, acute injury"]
    if not dry:
        OUT.write_text(json.dumps(out, indent=1))
        print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
