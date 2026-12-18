"""Does the chemical layer reproduce what a medicinal chemist already knows?

Same contract as scripts/23_validate_physics.py: a tool ships with a MEASURED number or it ships saying it
has none. The cases are drug classes whose members are structural analogues by construction, so a
fingerprint that cannot group them is not measuring chemistry; plus traps that must NOT pass.

  PYTHONPATH=src python scripts/35_validate_chem.py [--dry]
"""
from __future__ import annotations
import argparse, json, sys
import numpy as np
sys.path.insert(0, "src")
from repurpose.matrices import build_matrices
from repurpose.chem import ChemBank, FP_KINDS

OUT = "cache/chem_accuracy.json"

# Each family: members that MUST come out as each other's nearest neighbours. Threshold is on ECFP4 Tanimoto
# to the family, deliberately modest - 0.35 is the conventional "probably related" line for Morgan radius 2,
# and claiming more would be inventing precision the fingerprint does not have.
FAMILIES = {
    "statins (HMG-CoA reductase)": ["atorvastatin", "simvastatin", "lovastatin", "pravastatin",
                                    "fluvastatin", "rosuvastatin", "pitavastatin", "cerivastatin"],
    "proton pump inhibitors":      ["omeprazole", "esomeprazole", "lansoprazole", "pantoprazole",
                                    "rabeprazole", "tenatoprazole"],
    "H2 antagonists":              ["cimetidine", "ranitidine", "famotidine", "nizatidine"],
    "beta blockers":               ["propranolol", "atenolol", "metoprolol", "bisoprolol", "nadolol",
                                    "timolol", "pindolol"],
    "benzodiazepines":             ["diazepam", "lorazepam", "oxazepam", "temazepam", "clonazepam",
                                    "nitrazepam"],
    "tetracyclines":               ["tetracycline", "doxycycline", "minocycline", "oxytetracycline"],
    "aminoglycosides":             ["gentamicin", "tobramycin", "amikacin", "kanamycin", "neomycin"],
    "fluoroquinolones":            ["ciprofloxacin", "levofloxacin", "moxifloxacin", "ofloxacin",
                                    "norfloxacin"],
}
FAMILY_T = 0.35

# Pairs that must come out all but identical - the salt-stripping contract. A drug and its own salt are one
# molecule; this project has already shipped opposite CNS verdicts for donepezil and donepezil HCl once.
SALTS = [("donepezil", "donepezil hydrochloride"), ("atorvastatin", "atorvastatin calcium"),
         ("omeprazole", "omeprazole sodium"), ("metformin", "metformin hydrochloride"),
         ("sertraline", "sertraline hydrochloride")]
SALT_T = 0.98

# Pairs that must NOT look alike: same indication, unrelated chemistry. If these score high the fingerprint
# is matching something trivial (size, heteroatom count) rather than substructure.
UNRELATED = [("metformin", "insulin glargine"), ("aspirin", "adalimumab"),
             ("lithium carbonate", "quetiapine"), ("warfarin", "heparin")]
UNRELATED_T = 0.30


def main(dry=False):
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true")
    dry = ap.parse_args().dry or dry
    M = build_matrices(); cb = ChemBank(M, verbose=True)
    name2c = {}
    for c in M["drugs"]:
        n = str(M["concepts"][int(c)][1]).lower()
        name2c.setdefault(n, int(c))

    def cid(n):
        return name2c.get(n.lower())

    report = {"coverage": cb.coverage(), "families": {}, "salts": [], "unrelated": [], "misses": {}}
    fam_ok = fam_n = 0
    print(f"\nFAMILIES  (ECFP4 Tanimoto to the rest of the family, pass >= {FAMILY_T})")
    for fam, members in FAMILIES.items():
        present = [(m, cid(m)) for m in members]
        have = [(m, c) for m, c in present if c is not None and c in cb.idx]
        missing = [m for m, c in present if c is None or c not in cb.idx]
        if len(have) < 2:
            print(f"  {fam:30s} SKIPPED - fewer than two members have a structure in this graph")
            report["families"][fam] = {"skipped": True, "missing": missing}
            continue
        rows = []
        for m, c in have:
            s = cb.reference_similarity([x for _, x in have if x != c], kind="morgan", top=1)
            pos = {int(x): i for i, x in enumerate(cb.drugs_all)}
            v = float(s[pos[c]])
            rows.append((m, v)); fam_n += 1; fam_ok += int(v >= FAMILY_T)
            if v < FAMILY_T: report["misses"].setdefault(fam, []).append({m: round(v, 3)})
        worst = min(rows, key=lambda r: r[1])
        print(f"  {fam:30s} n={len(have):2d}  median {np.median([v for _, v in rows]):.2f}  "
              f"worst {worst[0]} {worst[1]:.2f}" + (f"   [no structure: {', '.join(missing)}]" if missing else ""))
        report["families"][fam] = {"n": len(have), "median": float(np.median([v for _, v in rows])),
                                   "worst": {worst[0]: round(worst[1], 3)}, "missing": missing,
                                   "per_member": {m: round(v, 3) for m, v in rows}}

    print(f"\nSALT FORMS  (must be the same molecule after desalting, pass >= {SALT_T})")
    salt_ok = salt_n = 0
    for a, b in SALTS:
        ca, cb_ = cid(a), cid(b)
        if ca is None or cb_ is None or ca not in cb.idx or cb_ not in cb.idx:
            print(f"  {a} / {b}: not both in the graph with a structure"); continue
        s = cb.similarity_vector(ca); pos = {int(x): i for i, x in enumerate(cb.rows)}
        v = float(s[pos[cb_]]); salt_n += 1; salt_ok += int(v >= SALT_T)
        print(f"  {a:22s} vs {b:32s} {v:.3f}  {'ok' if v >= SALT_T else 'FAIL'}")
        report["salts"].append({"a": a, "b": b, "tanimoto": round(v, 3), "pass": bool(v >= SALT_T)})

    print(f"\nUNRELATED  (same clinical use, different chemistry - must stay below {UNRELATED_T})")
    un_ok = un_n = 0
    for a, b in UNRELATED:
        ca, cb_ = cid(a), cid(b)
        if ca is None or cb_ is None: print(f"  {a} / {b}: not in the graph"); continue
        if ca not in cb.idx or cb_ not in cb.idx:
            which = a if ca not in cb.idx else b
            print(f"  {a:22s} vs {b:22s} not comparable - {which} has no structure (correct: a biologic "
                  f"is not a molecule to compare)")
            report["unrelated"].append({"a": a, "b": b, "not_comparable": which}); continue
        s = cb.similarity_vector(ca); pos = {int(x): i for i, x in enumerate(cb.rows)}
        v = float(s[pos[cb_]]); un_n += 1; un_ok += int(v < UNRELATED_T)
        print(f"  {a:22s} vs {b:22s} {v:.3f}  {'ok' if v < UNRELATED_T else 'FAIL'}")
        report["unrelated"].append({"a": a, "b": b, "tanimoto": round(v, 3), "pass": bool(v < UNRELATED_T)})

    total_ok = fam_ok + salt_ok + un_ok; total_n = fam_n + salt_n + un_n
    report["summary"] = {"family_members": [fam_ok, fam_n], "salt_pairs": [salt_ok, salt_n],
                         "unrelated_pairs": [un_ok, un_n], "overall": [total_ok, total_n]}
    print(f"\nchem_similarity: {total_ok}/{total_n} "
          f"(families {fam_ok}/{fam_n}, salts {salt_ok}/{salt_n}, unrelated {un_ok}/{un_n})")
    print("\nSTANDING LIMITS, printed whether or not the numbers are good:")
    print("  * these cases are IN-SAMPLE - the thresholds were chosen knowing the classes, so this is a")
    print("    check that the tool reproduces textbook grouping, not a held-out accuracy.")
    print("  * 2D fingerprints cannot see stereochemistry as activity: thalidomide's two enantiomers are")
    print("    one sedative and one teratogen and score 1.000 here. No ECFP4 result can address chirality.")
    print("  * a shared fingerprint predicts a shared TARGET far better than a shared INDICATION, and says")
    print("    nothing at all about the 1,959 biologics in this pool that have no SMILES.")
    report["limits"] = ["thresholds chosen in-sample on these classes",
                        "2D fingerprints are blind to stereochemistry (thalidomide enantiomers score 1.000)",
                        "predicts shared target far better than shared indication",
                        "undefined for the 1,959 biologics with no SMILES"]
    if not dry:
        json.dump(report, open(OUT, "w"), indent=1)
        print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
