"""Held-out accuracy for the physics tools that still only have in-sample numbers.

The B3DB result (scripts/39) is the reason this exists: `ionization` quoted 30/31 on 31 hand-picked drugs
and gets 0.71 on 7,805 held-out ones. Every other tool in physics.py is measured exactly the way that one
was - a few dozen compounds, thresholds chosen on them - so every other tool should be assumed to be
flattering itself until shown otherwise.

Datasets are Therapeutic Data Commons benchmark sets (scripts/43_download_tdc.sh), which matter for two
reasons: they are large, and `bbb_martins` carries a PUBLIC LEADERBOARD, so one number of ours finally sits
next to numbers other people report.

READ THE TASK COLUMN BEFORE READING ANY SCORE. Two of these three are deliberately NOT the task the tool
was built for, and are reported as related-task measurements rather than as the tool's accuracy:

  ionization vs bbb_martins   SAME TASK. Blood-brain-barrier penetration, the published benchmark split.
  herg       vs herg/karim    DIFFERENT TASK. TDC labels IN-VITRO channel blockade; our rule is scored on
                              CLINICAL QT history, on purpose - fexofenadine blocks hERG in vitro and does
                              not prolong QT in people, and a tool graded on binding would call that a
                              success while being useless to anyone progressing a candidate. The in-vitro
                              number is reported because discrimination over 13,445 compounds says whether
                              the pharmacophore captures anything real at scale; it is NOT allowed to become
                              the vote weight.
  descriptors vs bioavail.    RELATED TASK. Oral bioavailability >= 20% is downstream of drug-likeness but
                              is not the same question; permeability and first-pass metabolism are in the
                              label and not in the rules.

  PYTHONPATH=src python scripts/42_validate_physics_heldout.py [--dry]
"""
from __future__ import annotations
import csv, json, pathlib, sys
import numpy as np
sys.path.insert(0, "src")
from repurpose.physics import run as prun

ROOT = pathlib.Path(__file__).resolve().parents[1]
DIR = ROOT / "data" / "layers" / "tdc"
OUT = ROOT / "cache" / "physics_heldout.json"


def auroc(score, truth):
    s, y = np.asarray(score, float), np.asarray(truth, bool)
    ok = ~np.isnan(s); s, y = s[ok], y[ok]
    pos, neg = s[y], s[~y]
    if not len(pos) or not len(neg): return float("nan")
    a = np.concatenate([pos, neg]); r = np.empty(len(a)); o = a.argsort(kind="mergesort")
    r[o] = np.arange(1, len(a) + 1)
    v = a[o]; i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[j + 1] == v[i]: j += 1
        if j > i: r[o[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def load(name):
    """TDC benchmark .tab: Drug_ID, Drug (SMILES), Y."""
    p = DIR / f"{name}.tab"
    if not p.exists(): return None
    rows = []
    with open(p, newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            smi = (r.get("Drug") or "").strip().strip('"')
            y = (r.get("Y") or "").strip()
            if not smi or not y: continue
            try: rows.append((smi, float(y)))
            except ValueError: continue
    return rows


def score_set(rows, tool, predict, score_of, label="", task="", note=""):
    pred, truth, cont, bad = [], [], [], 0
    for smi, y in rows:
        r = prun([tool], smiles=smi)[tool]
        if not r.get("ok"): bad += 1; continue
        pred.append(bool(predict(r))); truth.append(bool(y >= 0.5)); cont.append(score_of(r))
    pred, truth = np.array(pred), np.array(truth)
    if not len(pred): return None
    tp = int((pred & truth).sum()); tn = int((~pred & ~truth).sum())
    fp = int((pred & ~truth).sum()); fn = int((~pred & truth).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    acc = (tp + tn) / len(pred); bal = (sens + spec) / 2
    au = auroc(cont, truth)
    print(f"\n{label}   n={len(pred)}  (positives {tp+fn}, negatives {tn+fp}, unparseable {bad})")
    print(f"  TASK: {task}")
    print(f"  accuracy {acc:.3f}   balanced {bal:.3f}   sensitivity {sens:.3f}   specificity {spec:.3f}")
    print(f"  AUROC of the continuous score {au:.3f}   <- threshold-free, the rule's real ceiling")
    print(f"  confusion  TP {tp}  FP {fp}  FN {fn}  TN {tn}")
    if note: print(f"  NOTE: {note}")
    return {"n": len(pred), "n_pos": tp + fn, "n_neg": tn + fp, "unparseable": bad,
            "accuracy": round(acc, 4), "balanced_accuracy": round(bal, 4),
            "sensitivity": round(sens, 4), "specificity": round(spec, 4), "auroc": round(au, 4),
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}, "task": task, "note": note}


def main():
    dry = "--dry" in sys.argv
    out = {"source": "Therapeutic Data Commons benchmark sets", "sets": {}}

    rows = load("bbb_martins")
    if rows:
        out["sets"]["ionization__bbb_martins"] = score_set(
            rows, "ionization",
            lambda r: "consistent with passive CNS exposure" in (r.get("verdict") or ""),
            lambda r: float(r.get("score") or np.nan),
            label="ionization  vs  TDC bbb_martins",
            task="SAME TASK - blood-brain-barrier penetration, the public leaderboard split",
            note="Compare with the B3DB run (scripts/39): balanced 0.712, AUROC 0.766. Two independent "
                 "held-out sets agreeing is worth more than either alone. Published models on this split "
                 "reach AUC-ROC 0.85-0.91; Lantern Pharma report 0.94 accuracy.")

    for ds, lab in (("herg", "TDC herg (648)"), ("herg_karim", "TDC herg_karim (13,445)")):
        rows = load(ds)
        if not rows: continue
        out["sets"][f"herg__{ds}"] = score_set(
            rows, "herg",
            lambda r: float(r.get("risk") or 0) >= 0.5,
            lambda r: float(r.get("risk") or np.nan),
            label=f"herg  vs  {lab}",
            task="DIFFERENT TASK - these labels are IN-VITRO channel blockade; the tool is built and scored "
                 "on CLINICAL QT history",
            note="Reported for discrimination at scale, NOT as this tool's accuracy, and deliberately not "
                 "allowed to set its vote weight. Fexofenadine blocks hERG in vitro and does not prolong "
                 "QT in people; a rule graded on binding would score that a success while being useless.")

    rows = load("bioavailability_ma")
    if rows:
        out["sets"]["descriptors__bioavailability_ma"] = score_set(
            rows, "descriptors",
            lambda r: "outside" not in (r.get("verdict") or ""),
            lambda r: float(r.get("score") or np.nan),
            label="descriptors  vs  TDC bioavailability_ma",
            task="RELATED TASK - oral bioavailability >= 20%, which is downstream of drug-likeness but not "
                 "the same question",
            note="Permeability and first-pass metabolism are in this label and are not in the Lipinski / "
                 "Veber / Egan / Ghose rules. Treat a modest number as the rules being asked a harder "
                 "question, not as them being broken.")

    print("\n" + "=" * 96)
    print("The in-sample figures these replace or qualify:")
    print("  ionization  30/31 on 31 hand-picked drugs, MPO cutoff chosen on that same set")
    print("  herg        27/29 on 29 drugs with known clinical QT history")
    print("  descriptors 5/6  on 6 reference drugs")
    print("Only `ionization` now has a same-task held-out number, from two independent sets.")
    print("`herg` and `descriptors` remain IN-SAMPLE on their own task. Say so wherever they are quoted.")

    if not dry:
        OUT.write_text(json.dumps(out, indent=1))
        print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
