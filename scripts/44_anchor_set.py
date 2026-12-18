"""The anchor set: does the system find the repurposings everyone already knows about?

Every metric in this project is an average over hundreds of held-out diseases. That is the right way to
measure, and it is useless for answering the question anyone actually asks first - *would it have found
sildenafil for pulmonary hypertension?* This script answers that question for the celebrated cases, one
row each, with no averaging to hide behind.

Two sets:

  FAMOUS      the canonical repurposings, hand-listed. Small, biased toward successes, and not a benchmark -
              a system can ace these and be useless, which is why this is reported BESIDE the held-out
              metrics and never instead of them. Its real job is to catch an embarrassment: if the ranking
              cannot find thalidomide for myeloma, something is broken in a way an average would hide.

  REPODB      the 3,139 externally corroborated approved pairs, as a sanity distribution. Where do pairs an
              INDEPENDENT curation calls approved actually land in our 14,920-drug ranking?

For each pair the drug is ranked with its own indication for that disease HIDDEN, so the question is
genuinely "would we have proposed it", not "can we read it back".

  PYTHONPATH=src python scripts/44_anchor_set.py
"""
from __future__ import annotations
import json, pickle, sys, time
import numpy as np
sys.path.insert(0, "src")
from repurpose.engine import Engine
from repurpose.channels import CHANNELS, AUG

OUT = "cache/anchor_set.json"

# (drug, disease, the story in one line). Diseases are named as the graph names them where possible;
# unresolved rows are reported as unresolved rather than quietly dropped.
FAMOUS = [
    ("THALIDOMIDE",   "multiple myeloma",                 "sedative withdrawn for teratogenicity, now a myeloma standard"),
    ("SILDENAFIL",    "pulmonary hypertension",           "angina trial, noticed in the volunteers"),
    ("MINOXIDIL",     "alopecia",                         "antihypertensive; hair growth was the side effect"),
    ("METFORMIN",     "polycystic ovary syndrome",        "antidiabetic, now first-line for PCOS anovulation"),
    ("ASPIRIN",       "myocardial infarction",            "analgesic, then antiplatelet prophylaxis"),
    ("RALOXIFENE",    "breast cancer",                    "osteoporosis drug, then chemoprevention"),
    ("ZIDOVUDINE",    "HIV infection",                    "failed anticancer, became the first antiretroviral"),
    ("DULOXETINE",    "fibromyalgia",                     "antidepressant, then a pain indication"),
    ("RITUXIMAB",     "rheumatoid arthritis",             "lymphoma antibody, then autoimmunity"),
    ("TOFACITINIB",   "ulcerative colitis",               "JAK inhibitor from rheumatoid arthritis"),
    ("BUPROPION",     "tobacco use disorder",             "antidepressant, then smoking cessation"),
    ("NALTREXONE",    "alcohol dependence",               "opioid antagonist, then alcohol use disorder"),
    ("COLCHICINE",    "coronary artery disease",          "gout drug, then cardiovascular inflammation"),
    ("DEXAMETHASONE", "COVID-19",                         "old corticosteroid, the first drug to cut COVID mortality"),
    ("AMANTADINE",    "Parkinson disease",                "antiviral, then parkinsonism"),
    ("CELECOXIB",     "familial adenomatous polyposis",   "COX-2 analgesic, then polyp reduction"),
]


def main():
    eng = Engine()
    M, bank, conf, comb = eng.M, eng.bank, eng.conf, eng.comb
    if comb is None: sys.exit("no cache/combiner.json")
    D = eng.D; dpos = {int(c): i for i, c in enumerate(D)}
    allf = CHANNELS + AUG; cidx = [allf.index(c) for c in comb.channels]
    IND = M["IND"]
    name_d = {}
    for c in M["diseases"]:
        name_d.setdefault(str(M["concepts"][int(c)][1]).lower(), int(c))
    name_x = {}
    for c in M["drugs"]:
        name_x.setdefault(str(M["concepts"][int(c)][1]).lower(), int(c))

    def rank_with_hidden(drug_c, dis_c):
        """Rank `drug_c` for `dis_c` with that very edge hidden, plus the disease's ontology family.

        Hiding the edge is the whole point. Leaving it in would score the system on reading back a record
        it was handed - the self-leak that once turned AUPRC 0.58 into a flattering 0.85 in the drug
        direction, and the reason `labels(x, half=True)` exists in scripts/21.
        """
        exclude = (conf.family(dis_c) - {dis_c})
        saved = IND[drug_c, dis_c]
        try:
            if saved != 0: IND[drug_c, dis_c] = 0
            bank_raw_cache = getattr(bank, "_cache", None)
            Z, _ = bank.features_aug(dis_c, exclude=exclude)
        finally:
            if saved != 0: IND[drug_c, dis_c] = saved
        s = comb.score(Z[:, cidx])
        i = dpos.get(int(drug_c))
        if i is None: return None
        order = np.argsort(-s)
        rank = int(np.where(order == i)[0][0]) + 1
        return {"rank": rank, "of": len(s), "percentile": float(1.0 - (rank - 1) / (len(s) - 1)),
                "probability": float(comb.iso(s)[i])}

    print(f"{'drug':16s} {'disease':34s} {'rank':>7s} {'pct':>6s} {'p':>7s}  recorded?")
    rows, unresolved = [], []
    for drug, dis, story in FAMOUS:
        dc, sc = name_x.get(drug.lower()), name_d.get(dis.lower())
        if dc is None or sc is None:
            unresolved.append({"drug": drug, "disease": dis,
                               "missing": "drug" if dc is None else "disease"})
            print(f"{drug:16s} {dis:34s}   not in the graph ({'drug' if dc is None else 'disease'})")
            continue
        recorded = IND[dc, sc] != 0
        r = rank_with_hidden(dc, sc)
        if r is None:
            unresolved.append({"drug": drug, "disease": dis, "missing": "drug not in scored pool"}); continue
        rows.append({"drug": drug, "disease": dis, "story": story, "recorded_in_graph": bool(recorded), **r})
        print(f"{drug:16s} {dis:34s} {r['rank']:7d} {r['percentile']:6.3f} {r['probability']:7.4f}  "
              f"{'yes' if recorded else 'NO - the graph does not even assert this'}")

    res = {"famous": rows, "unresolved": unresolved}
    if rows:
        rk = np.array([r["rank"] for r in rows])
        res["famous_summary"] = {"n": len(rk), "median_rank": int(np.median(rk)),
                                 "in_top_50": int((rk <= 50).sum()), "in_top_200": int((rk <= 200).sum()),
                                 "in_top_1000": int((rk <= 1000).sum())}
        s_ = res["famous_summary"]
        print(f"\nfamous repurposings: median rank {s_['median_rank']} of 14,920 · "
              f"{s_['in_top_50']}/{s_['n']} in the top 50 · {s_['in_top_200']}/{s_['n']} in the top 200 · "
              f"{s_['in_top_1000']}/{s_['n']} in the top 1,000")
        print("  (ranked with the drug's own edge for that disease HIDDEN, and the ontology family excluded)")

    # ---- repoDB approved pairs, as a distribution rather than anecdotes
    try:
        db = pickle.load(open("cache/repodb.pkl", "rb"))
    except Exception:
        db = None
    if db:
        pairs = sorted(db["approved"])
        by_dis = {}
        for dr, dd in pairs:
            if int(dr) in dpos: by_dis.setdefault(int(dd), []).append(int(dr))
        print(f"\nrepoDB approved pairs: {sum(len(v) for v in by_dis.values())} scorable "
              f"across {len(by_dis)} diseases - ranking each with its own edge hidden")
        ranks, t0 = [], time.time()
        for n, (dis_c, drugs) in enumerate(sorted(by_dis.items())):
            exclude = conf.family(dis_c) - {dis_c}
            saved = {d: IND[d, dis_c] for d in drugs}
            try:
                for d in drugs: IND[d, dis_c] = 0
                Z, _ = bank.features_aug(dis_c, exclude=exclude)
            finally:
                for d, v in saved.items():
                    if v != 0: IND[d, dis_c] = v
            s = comb.score(Z[:, cidx]); o = s.argsort()[::-1]
            pos_of = np.empty(len(s), int); pos_of[o] = np.arange(len(s))
            for d in drugs: ranks.append(int(pos_of[dpos[d]]) + 1)
            if (n + 1) % 60 == 0: print(f"  {n+1}/{len(by_dis)} diseases  {time.time()-t0:.0f}s", flush=True)
        rk = np.array(ranks)
        res["repodb_approved"] = {
            "n": int(len(rk)), "median_rank": int(np.median(rk)),
            "in_top_50": float((rk <= 50).mean()), "in_top_200": float((rk <= 200).mean()),
            "in_top_1000": float((rk <= 1000).mean()),
            "quartiles": [int(np.quantile(rk, q)) for q in (0.25, 0.5, 0.75)]}
        r = res["repodb_approved"]
        print(f"\n  n={r['n']}  median rank {r['median_rank']} of 14,920  "
              f"quartiles {r['quartiles']}")
        print(f"  in top 50: {r['in_top_50']:.1%}   top 200: {r['in_top_200']:.1%}   "
              f"top 1,000: {r['in_top_1000']:.1%}")
        print("  These pairs were curated by someone else entirely, and every one is ranked with its own")
        print("  edge hidden - so this is the closest thing here to 'would we have proposed it'.")

    json.dump(res, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")
    print("\nHOW TO READ THIS. The famous list is 16 hand-picked successes with no failures in it, so it")
    print("cannot measure accuracy and is not a benchmark - it is a smoke test against embarrassment, and")
    print("it belongs beside the held-out metrics, never instead of them. The repoDB distribution is the")
    print("one to quote: large, externally curated, and leak-controlled.")


if __name__ == "__main__":
    main()
