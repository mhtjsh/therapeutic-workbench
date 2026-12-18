"""Does the protein layer recover off-target families nobody told it about?

Same contract as scripts/23 and scripts/35: a measured number or an honest "not validated".

The cases are relationships a pharmacologist takes for granted and that the knowledge graph does NOT assert
as an edge - which is the whole point. If sequence and domain evidence cannot put KIT next to ABL1, it is
not going to find anything the graph has not already written down.

A deliberate second finding is built into the negative control: ABL1 against serum albumin aligns at ~34%
identity, HIGHER than ABL1 against KIT at ~32%. Percent identity alone is not a homology test. The
alignment SCORE (389 vs 21) and the shared Pfam domain separate them, and every surface that reports
identity has to report those too.

  PYTHONPATH=src python scripts/37_validate_proteins.py [--dry]
"""
from __future__ import annotations
import argparse, json, sys
import numpy as np
sys.path.insert(0, "src")
from repurpose.matrices import build_matrices
from repurpose.proteins import ProteinBank

OUT = "cache/protein_accuracy.json"

# (query, should-be-related, must-NOT-be-related, why it matters clinically)
CASES = [
    ("ABL1", ["KIT", "PDGFRA", "PDGFRB", "SRC", "LCK"], ["ALB", "INS", "TTR"],
     "imatinib was developed against BCR-ABL and is used for GIST through KIT - the canonical repurposing "
     "that homology predicts and a curated indication edge does not"),
    ("PTGS1", ["PTGS2"], ["ALB", "HBB"],
     "COX-1 vs COX-2 selectivity is the entire safety story of the NSAIDs"),
    ("ADRB1", ["ADRB2", "ADRB3", "ADRA1A"], ["ALB", "CFTR"],
     "beta-blocker cardioselectivity, and the bronchospasm that follows when it is lost"),
    ("EGFR", ["ERBB2", "ERBB3", "ERBB4"], ["ALB", "F2"],
     "the HER family - one inhibitor, four receptors, different cancers"),
    ("CYP3A4", ["CYP3A5", "CYP3A7", "CYP2D6"], ["ALB", "TP53"],
     "the metabolic-interaction family that decides whether two drugs can be co-prescribed"),
    ("HDAC1", ["HDAC2", "HDAC3", "HDAC8"], ["ALB", "APOE"],
     "class-I HDACs: a single inhibitor hits the class, which is why the toxicity is shared"),
    ("MAOA", ["MAOB"], ["ALB", "GFAP"],
     "MAO-A vs MAO-B is the difference between an antidepressant and a Parkinson's drug"),
]

IDENT_T = 0.25          # global identity that counts as "related" - low on purpose, see the docstring
SCORE_T = 150.0         # BLOSUM62 global score; the discriminating number, not identity


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true")
    dry = ap.parse_args().dry
    M = build_matrices(); pb = ProteinBank(M, verbose=True)
    genes = {str(M["concepts"][int(c)][1]).upper(): int(c)
             for c in np.where(M["ctype"] == M["TI"]["gene"])[0]}

    report = {"coverage": pb.coverage(), "cases": [], "domain": {}}
    pos_ok = pos_n = neg_ok = neg_n = dom_ok = dom_n = 0
    print(f"\n{'pair':26s} {'ident':>6s} {'score':>7s} {'cov':>5s}  shared Pfam")
    for q, rel, unrel, why in CASES:
        cq = genes.get(q)
        if cq is None: print(f"  {q}: not a gene concept in this graph"); continue
        print(f"\n{q}  —  {why}")
        case = {"query": q, "why": why, "related": [], "unrelated": []}
        for other, bucket, want in ((rel, "related", True), (unrel, "unrelated", False)):
            for o in other:
                co = genes.get(o)
                if co is None: continue
                r = pb.align(cq, co)
                if not r.get("ok"):
                    print(f"  {q}-{o:12s} skipped: {r['reason'][:60]}"); continue
                sh = r["shared_pfam"]
                passes = (r["score"] >= SCORE_T) if want else (r["score"] < SCORE_T)
                dpass = (len(sh) > 0) if want else (len(sh) == 0)
                if want: pos_n += 1; pos_ok += int(passes)
                else:    neg_n += 1; neg_ok += int(passes)
                dom_n += 1; dom_ok += int(dpass)
                print(f"  {q}-{o:12s} {r['identity']:6.3f} {r['score']:7.0f} {r['coverage']:5.2f}  "
                      f"{','.join(sh) if sh else '-':16s} {'ok' if passes else 'MISS'}"
                      f"{'' if dpass else '  [domain MISS]'}")
                case[bucket].append({"other": o, "identity": round(r["identity"], 3),
                                     "score": round(r["score"], 1), "coverage": round(r["coverage"], 3),
                                     "shared_pfam": sh, "score_pass": bool(passes), "domain_pass": bool(dpass)})
        report["cases"].append(case)

    report["summary"] = {"related_by_score": [pos_ok, pos_n], "unrelated_by_score": [neg_ok, neg_n],
                         "by_shared_domain": [dom_ok, dom_n],
                         "score_threshold": SCORE_T, "identity_threshold": IDENT_T}
    print(f"\nalignment score  : related {pos_ok}/{pos_n}   unrelated rejected {neg_ok}/{neg_n}")
    print(f"shared Pfam      : {dom_ok}/{dom_n}")

    # the identity-is-not-homology demonstration, measured rather than asserted
    ab, kit, alb = genes.get("ABL1"), genes.get("KIT"), genes.get("ALB")
    if ab and kit and alb:
        r1, r2 = pb.align(ab, kit), pb.align(ab, alb)
        if r1.get("ok") and r2.get("ok"):
            report["identity_trap"] = {
                "ABL1_vs_KIT": {"identity": round(r1["identity"], 3), "score": round(r1["score"], 1),
                                "shared_pfam": r1["shared_pfam"]},
                "ABL1_vs_ALB": {"identity": round(r2["identity"], 3), "score": round(r2["score"], 1),
                                "shared_pfam": r2["shared_pfam"]},
                "lesson": "percent identity ranks the unrelated pair higher; score and shared domain do not"}
            print(f"\nIDENTITY TRAP  ABL1-KIT identity {r1['identity']:.3f} score {r1['score']:.0f}"
                  f"  |  ABL1-ALB identity {r2['identity']:.3f} score {r2['score']:.0f}")
            print("  -> identity alone ranks the WRONG pair higher. Never report identity on its own.")

    report["limits"] = [
        "global sequence identity is a poor proxy for a shared BINDING SITE - two kinases 30% identical can "
        "share an ATP pocket, two proteins 60% identical can bind nothing in common",
        "a shared Pfam domain means shared fold, not shared ligand: every tyrosine kinase carries PF07714",
        "reviewed human proteome only - isoforms, unreviewed entries and non-human targets are absent",
        "thresholds were chosen on these cases, so this is in-sample",
    ]
    print("\nSTANDING LIMITS:")
    for l in report["limits"]: print("  * " + l)
    if not dry:
        json.dump(report, open(OUT, "w"), indent=1)
        print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
