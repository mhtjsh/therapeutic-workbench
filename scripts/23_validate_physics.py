"""Validate the physics tools against drugs whose answer is already known, and WRITE the measured accuracy
to cache/physics_accuracy.json, which is the only thing physics.py will quote.

A tool that cannot reproduce textbook cases has no business judging hypotheses, and a tool whose reported
accuracy is hand-typed into its own source will drift away from the truth the first time the heuristic is
touched. So the number is measured here and read there; if this script has not run, the tool says it is
unvalidated and its vote is weighted down accordingly.

  PYTHONPATH=src python scripts/23_validate_physics.py            # measure and write
  PYTHONPATH=src python scripts/23_validate_physics.py --dry-run  # measure only

The BBB set deliberately includes the cases that broke the first version:
  * SALT FORMS (donepezil hydrochloride, amitriptyline HCl, haloperidol decanoate) - the graph stores many
    drugs as salts, and the counterion used to flip the verdict on the same molecule.
  * BASIC AMINES (galantamine, nicotine, memantine) - a tertiary amine is protonated at pH 7.4 and must be
    charged for it, while a pyridine or an aniline must NOT be.
  * ACIDS that are excluded from the brain (ibuprofen, methotrexate, furosemide).
  * A PERMANENT CATION (glycopyrrolate) - quaternary ammonium never crosses passively.
The first version scored 11/13 on a set with none of these, which flattered it: it missed the piperidine of
donepezil and of haloperidol entirely, so those two passed only because no base was detected.
"""
import json, pathlib, sys
sys.path.insert(0, "src")
from repurpose.physics import run

ROOT = pathlib.Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- SMILES, taken from the graph
# The ADMET sets below name drugs instead of pasting SMILES. A hand-typed SMILES is a silent error waiting
# to happen - one wrong bond and the tool is validated against a molecule that does not exist - and the
# graph already holds the structure the tools will actually be run on in production, which is the one that
# matters. A drug the graph does not carry is SKIPPED and counted as skipped, never guessed.
_SMILES_CACHE = {}


def smiles_for(names):
    """name -> canonical SMILES from OptimusKG, for every name we can resolve."""
    if not _SMILES_CACHE:
        from repurpose.matrices import build_matrices
        M = build_matrices()
        for c in M["drugs"]:
            sm = M["drug_smiles"].get(int(c))
            if sm: _SMILES_CACHE.setdefault(str(M["concepts"][int(c)][1]).lower(), sm)
    return {n: _SMILES_CACHE.get(n.lower()) for n in names}

# (name, SMILES, does it reach the CNS at a therapeutically useful concentration?)
BBB = [
    # --- CNS-active (True) ---
    ("donepezil",            "COc1cc2c(cc1OC)C(=O)C(CC1CCN(Cc3ccccc3)CC1)C2", True),
    ("donepezil HCl (salt)", "COc1cc2c(cc1OC)C(=O)C(CC1CCN(Cc3ccccc3)CC1)C2.Cl", True),
    ("diazepam",             "CN1c2ccc(Cl)cc2C(c2ccccc2)=NCC1=O", True),
    ("fluoxetine",           "CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1", True),
    ("haloperidol",          "O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c1ccc(F)cc1", True),
    ("carbamazepine",        "NC(=O)N1c2ccccc2C=Cc2ccccc21", True),
    ("amitriptyline",        "CN(C)CCC=C1c2ccccc2CCc2ccccc21", True),
    ("amitriptyline HCl",    "CN(C)CCC=C1c2ccccc2CCc2ccccc21.Cl", True),
    ("galantamine",          "COc1ccc2c3c1O[C@H]1C[C@@H](O)C=C[C@@]31CCN(C)C2", True),
    ("nicotine",             "CN1CCC[C@H]1c1cccnc1", True),
    ("memantine",            "CC12CC3(C)CC(N)(C1)CC(C3)C2", True),
    ("caffeine",             "Cn1c(=O)c2c(ncn2C)n(C)c1=O", True),
    ("phenytoin",            "O=C1NC(=O)C(c2ccccc2)(c2ccccc2)N1", True),
    ("olanzapine",           "Cc1cc2c(s1)Nc1ccccc1N=C2N1CCN(C)CC1", True),
    ("quetiapine",           "OCCOCCN1CCN(C2=Nc3ccccc3Sc3ccccc32)CC1", True),
    ("zolpidem",             "Cc1ccc(-c2nc3ccc(C)cn3c2CC(=O)N(C)C)cc1", True),
    ("propranolol",          "CC(C)NCC(O)COc1cccc2ccccc12", True),
    ("selegiline",           "C#CCN(C)C(C)Cc1ccccc1", True),
    # --- does NOT usefully reach the CNS (False) ---
    ("metformin",            "CN(C)C(=N)NC(=N)N", False),
    ("atenolol",             "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1", False),
    ("ceftriaxone",          "CO/N=C(\\C(=O)NC1C(=O)N2C(C(=O)O)=C(CSc3nc(=O)c(=O)[nH]n3C)CSC12)c1csc(N)n1", False),
    ("loratadine",           "CCOC(=O)N1CCC(=C2c3ccc(Cl)cc3CCc3cccnc32)CC1", False),
    ("domperidone",          "O=c1[nH]c2ccccc2n1C1CCN(CCCN2c3ccccc3NC2=O)CC1", False),
    ("vancomycin",           "CNC(CC(C)C)C(=O)NC1C(O)c2ccc(Oc3cc4cc(Oc5ccc(cc5Cl)C(O)C5NC(=O)C(NC(=O)C4NC(=O)C(CC(N)=O)NC1=O)c1ccc(O)c(c1)-c1c(O)cc(O)cc1C(NC5=O)C(=O)O)c3O)c(Cl)c2", False),
    ("ibuprofen",            "CC(C)Cc1ccc(C(C)C(=O)O)cc1", False),
    ("methotrexate",         "CN(Cc1cnc2nc(N)nc(N)c2n1)c1ccc(C(=O)NC(CCC(=O)O)C(=O)O)cc1", False),
    ("furosemide",           "NS(=O)(=O)c1cc(C(=O)O)c(NCc2ccco2)cc1Cl", False),
    ("glycopyrrolate",       "C[N+]1(C)CCC(OC(=O)C(O)(c2ccccc2)C2CCCC2)C1", False),
    ("mannitol",             "OCC(O)C(O)C(O)C(O)CO", False),
    ("heparin-like sugar",   "OC1C(O)C(OS(=O)(=O)O)C(CO)OC1O", False),
    ("penicillin G",         "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O", False),
]

# Druglikeness sanity: approved orals should mostly pass; a big peptide should not.
DRUGLIKE = [
    ("aspirin", "CC(=O)Oc1ccccc1C(=O)O", True),
    ("ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", True),
    ("atorvastatin", "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CCC(O)CC(O)CC(=O)O", True),
    ("metformin", "CN(C)C(=N)NC(=N)N", True),
    # A real drug with a known answer, not an invented molecule: cyclosporine is orally dosed but sits far
    # outside drug-like space (MW 1202, 5 Lipinski violations) - the honest label for these rules.
    ("cyclosporine A", "CCC1NC(=O)C(C(O)C(C)C/C=C/C)N(C)C(=O)C(C(C)C)N(C)C(=O)C(CC(C)C)N(C)C(=O)C(CC(C)C)N(C)C(=O)C(C)NC(=O)C(C)NC(=O)C(CC(C)C)N(C)C(=O)C(NC(=O)C(CC(C)C)N(C)C(=O)CN(C)C1=O)C(C)C", False),
    ("vancomycin", dict((n, sm) for n, sm, _ in BBB)["vancomycin"], False),
]


# ---------------------------------------------------------------- ADMET validation sets
#
# hERG / QT. The label is CLINICAL: does this drug have a recognised risk of QT prolongation or torsades de
# pointes (the CredibleMeds "known risk" category, or a withdrawal for exactly that), versus drugs with no
# such signal after wide use. In-vitro hERG binding is deliberately NOT the label - fexofenadine binds the
# channel and is clinically safe, and a tool scored against binding would call that a success while being
# useless to anyone deciding whether to progress a candidate.
# The two intentional blockers (sotalol, dofetilide) are kept IN the positive set: they are class III
# antiarrhythmics whose mechanism IS hERG block, so a tool that misses them is missing a real liability.
HERG = [
    # --- recognised QT / TdP risk ---
    ("astemizole", True), ("terfenadine", True), ("cisapride", True), ("sertindole", True),
    ("thioridazine", True), ("droperidol", True), ("pimozide", True), ("haloperidol", True),
    ("sotalol", True), ("dofetilide", True), ("quinidine", True), ("amiodarone", True),
    ("methadone", True), ("chlorpromazine", True), ("ibutilide", True),
    # --- no recognised QT signal ---
    ("metformin", False), ("aspirin", False), ("ibuprofen", False), ("atenolol", False),
    ("lisinopril", False), ("amoxicillin", False), ("omeprazole", False), ("pravastatin", False),
    ("fexofenadine", False), ("cetirizine", False), ("metoprolol", False), ("simvastatin", False),
    ("gabapentin", False), ("allopurinol", False),
]
HERG_T = 0.5          # risk at or above this counts as "flagged". Chosen once, before looking at the set.

# Elimination route. The label is the drug's PRIMARY route of elimination as taught: renal excretion of
# unchanged drug, or hepatic metabolism. Mixed cases (ciprofloxacin, furosemide) are left out rather than
# forced into a binary that would make the number look better than the instrument is.
CLEARANCE = [
    # --- predominantly renal, largely unchanged ---
    ("metformin", True), ("atenolol", True), ("lisinopril", True), ("gabapentin", True),
    ("pregabalin", True), ("amoxicillin", True), ("aciclovir", True), ("levetiracetam", True),
    ("sitagliptin", True), ("hydrochlorothiazide", True), ("ranitidine", True), ("baclofen", True),
    # --- predominantly hepatic metabolism ---
    ("midazolam", False), ("diazepam", False), ("propranolol", False), ("verapamil", False),
    ("haloperidol", False), ("simvastatin", False), ("warfarin", False), ("omeprazole", False),
    ("amitriptyline", False), ("carbamazepine", False), ("sertraline", False), ("paracetamol", False),
]

# Toxicophore. This set validates what the tool CLAIMS - that it detects the named substructure - not that
# the substructure predicts toxicity. Those are different assertions and only the first is ours to make:
# these catalogues were never built as toxicity classifiers, and scoring them as if they were would be
# exactly the kind of borrowed authority this project refuses elsewhere.
# (drug, alert that MUST be found, alert catalogue it must come from)
TOXICOPHORE = [
    ("paracetamol",     "anilide/acetanilide", "reactive"),   # the NAPQI route, the textbook case
    ("nitrofurantoin",  "nitroaromatic",       "reactive"),
    ("nitrofurantoin",  "furan",               "reactive"),
    ("metronidazole",   "nitroaromatic",       "reactive"),
    ("isoniazid",       "hydrazine",           "reactive"),
    ("ticlopidine",     "thiophene",           "reactive"),
    ("sulfamethoxazole", "aromatic amine",     "reactive"),
    ("dapsone",         "aromatic amine",      "reactive"),
]
# These must come back with NOTHING from the reactive-metabolite list - a tool that flags everything is
# worth as little as one that flags nothing.
TOXICOPHORE_CLEAN = ["atenolol", "metformin", "lisinopril", "gabapentin", "pravastatin", "levetiracetam"]


def _admet(dry=False):
    """Measure the three ADMET tools and return their accuracy blocks."""
    out = {}
    names = sorted({n for n, _ in HERG} | {n for n, _ in CLEARANCE}
                   | {n for n, _, _ in TOXICOPHORE} | set(TOXICOPHORE_CLEAN))
    S = smiles_for(names)
    missing = sorted(n for n, v in S.items() if not v)
    if missing: print(f"\n!! no SMILES in the graph, SKIPPED: {', '.join(missing)}")

    print(f"\n-- hERG / QT liability (clinical label; flagged at risk >= {HERG_T}) --")
    ok = n = 0; wrong = {}
    for name, truth in HERG:
        if not S.get(name): continue
        r = run(["herg"], smiles=S[name])["herg"]
        if not r.get("ok"): print(f"{name:18s} FAIL {r.get('reason')}"); continue
        pred = r["risk"] >= HERG_T; n += 1; ok += int(pred == truth)
        if pred != truth: wrong[name] = f"risk {r['risk']} predicted {'flag' if pred else 'clear'}, truth {'QT risk' if truth else 'no signal'}"
        v = r["values"]
        print(f"{name:18s} risk {r['risk']:.2f}  cLogP {v['cLogP']:5.2f}  base {str(v['basic_centre']):5s} "
              f"zwitt {str(v['zwitterion']):5s}  -> {'flag ' if pred else 'clear'}  "
              f"{'OK ' if pred == truth else 'MISS'}  truth={'QT' if truth else '-'}")
    print(f"hERG: {ok}/{n} correct ({ok / max(n,1):.1%})")
    globals()["_HERG_INSAMPLE"] = (ok, n, dict(wrong))
    out["herg"] = {"task": "clinical QT / torsades liability", "correct": ok, "n": n, "misses": wrong,
                   "note": "label is CLINICAL QT history, not in-vitro channel binding; the threshold "
                           f"risk >= {HERG_T} was fixed before scoring. Intentional blockers (sotalol, "
                           "dofetilide) are kept in the positive set."}

    print("\n-- elimination route (ECCS vs taught primary route) --")
    cok = cn = 0; cwrong = {}
    for name, renal in CLEARANCE:
        if not S.get(name): continue
        r = run(["clearance"], smiles=S[name])["clearance"]
        if not r.get("ok"): print(f"{name:18s} FAIL {r.get('reason')}"); continue
        cn += 1; cok += int(bool(r["renal"]) == renal)
        if bool(r["renal"]) != renal: cwrong[name] = f"ECCS {r['eccs_class']} -> {r['predicted_route']}"
        v = r["values"]
        print(f"{name:18s} ECCS {r['eccs_class']:2s}  logD {v['estimated_logD_7.4']:6.2f}  MW {v['MW']:6.1f} "
              f" TPSA {v['TPSA']:5.1f}  {v['ionisation']:15s} -> {'renal  ' if r['renal'] else 'hepatic'}  "
              f"{'OK ' if bool(r['renal']) == renal else 'MISS'}  truth={'renal' if renal else 'hepatic'}")
    print(f"clearance: {cok}/{cn} correct ({cok / max(cn,1):.1%})")
    out["clearance"] = {"task": "primary elimination route (renal vs hepatic)", "correct": cok, "n": cn,
                        "misses": cwrong,
                        # An elimination route is not a quality judgement; physics.NON_VOTING also excludes
                        # it from the adjudication, and this keeps the weight honest if that ever changes.
                        "weights_vote": False,
                        "note": "ECCS needs a MEASURED permeability; logD(7.4) and TPSA stand in for it, "
                                "which is the weakest link. Mixed-route drugs are excluded from the set "
                                "rather than forced into a binary."}

    print("\n-- structural alerts (does the instrument detect what it names?) --")
    tok = tn = 0; twrong = {}
    for name, alert, _cat in TOXICOPHORE:
        if not S.get(name): continue
        r = run(["toxicophore"], smiles=S[name])["toxicophore"]
        if not r.get("ok"): print(f"{name:18s} FAIL {r.get('reason')}"); continue
        found = {a["alert"] for a in r["reactive_metabolite_alerts"]}
        hit = alert in found; tn += 1; tok += int(hit)
        if not hit: twrong[f"{name}/{alert}"] = f"found {sorted(found) or 'nothing'}"
        print(f"{name:18s} must find {alert:22s} -> {'OK ' if hit else 'MISS'}  all={sorted(found)}")
    for name in TOXICOPHORE_CLEAN:
        if not S.get(name): continue
        r = run(["toxicophore"], smiles=S[name])["toxicophore"]
        if not r.get("ok"): continue
        found = {a["alert"] for a in r["reactive_metabolite_alerts"]}
        clean = not found; tn += 1; tok += int(clean)
        if not clean: twrong[f"{name}/clean"] = f"unexpected {sorted(found)}"
        print(f"{name:18s} must find nothing              -> {'OK ' if clean else 'MISS'}  all={sorted(found)}")
    print(f"toxicophore: {tok}/{tn} correct ({tok / max(tn,1):.1%})")
    out["toxicophore"] = {"task": "detects the structural alert it names", "correct": tok, "n": tn,
                          "misses": twrong,
                          # This number measures the INSTRUMENT, not a prediction, so physics.py is told
                          # explicitly not to turn it into a vote weight.
                          "weights_vote": False,
                          "note": "this measures the INSTRUMENT, not a toxicity prediction. The catalogues "
                                  "(PAINS, Brenk, NIH) were never built as toxicity classifiers and are not "
                                  "scored as if they were. Many approved drugs match an alert and are used "
                                  "anyway - paracetamol carries the anilide alert that explains its own "
                                  "hepatotoxicity."}
    return out


def _weights_from(acc):
    """The weights `reliability()` WILL produce once `acc` is written - computed here from the fresh dict.

    Ordering hazard this closes: physics.RELIABILITY is built at import time from the accuracy file as it
    was BEFORE this run. Calling it while deciding the adjudication cut-offs would calibrate the
    disagreement flag against weights this very script is about to replace, and the error would be
    invisible - the numbers would simply be a run out of date, every run.
    """
    from repurpose.physics import _RELIABILITY_BASE
    out = {k: v["weight"] for k, v in _RELIABILITY_BASE.items()}
    for name, a in (acc or {}).items():
        if name not in out: continue
        if a.get("weight") is not None: out[name] = float(a["weight"])
        elif a.get("weights_vote") is False: continue
        elif a.get("n") and a.get("correct") is not None: out[name] = a["correct"] / a["n"]
    return out


def _adjudication_cutoffs(acc=None, sample_per_disease=110, seed=0):
    """MEASURE where "tools disagree" should sit, instead of guessing it.

    The old cut-offs (range >= 0.25 / >= 0.5) were set when three or four tools ran. With seven they fired
    on 86.5% and 49.3% of scorable drugs respectively - 17 of the Alzheimer top 20 said CONFLICT. A flag
    that fires on half the pool teaches a reader to ignore it.

    So the spread is now a weighted SD and its cut-offs are the 75th and 90th percentiles of the spread
    actually observed on real candidates, across several diseases so the chemotype reference set is a real
    one. "Partly disagree" therefore means the top quartile and "CONFLICT" the top decile, by construction -
    a statement anyone can check, and one that re-calibrates itself the next time a tool is added.
    """
    import numpy as np
    from repurpose.matrices import build_matrices
    from repurpose.physics import screen, RELIABILITY, NON_VOTING
    W = _weights_from(acc) if acc else RELIABILITY and {k: v["weight"] for k, v in RELIABILITY.items()}
    M = build_matrices()
    rng = np.random.default_rng(seed)
    drugs = [int(c) for c in M["drugs"]]
    sm = M["drug_smiles"]; dt = M["drug_type"]; IND = M["IND"]
    # a spread of therapeutic areas, so the reference sets are not all oncology
    names = {str(M["concepts"][int(c)][1]).lower(): int(c) for c in M["diseases"]}
    picks = [names.get(n) for n in ("alzheimer disease", "inflammatory bowel disease", "asthma",
                                    "type 2 diabetes mellitus", "rheumatoid arthritis",
                                    "major depressive disorder", "chronic kidney disease")]
    spreads = []
    for dis in [d for d in picks if d is not None]:
        known = [int(x) for x in IND[:, dis].tocoo().row]
        refs = [sm[k] for k in known if sm.get(k)][:25]
        for i in rng.choice(len(drugs), sample_per_disease, replace=False):
            c = drugs[int(i)]
            r = screen(sm.get(c), drug_type=dt[c], reference_smiles=refs)
            if not r.get("checkable"): continue
            pt = r.get("per_tool") or {}
            if len(pt) < 2: continue
            vals = np.array(list(pt.values()), float)
            ws = np.array([W.get(k, 0.5) for k in pt], float)
            mu = (vals * ws).sum() / ws.sum()
            spreads.append(float(np.sqrt((ws * (vals - mu) ** 2).sum() / ws.sum())))
    if len(spreads) < 50:
        print("\n-- adjudication cut-offs: too few scorable samples, leaving defaults --")
        return None
    sp = np.array(spreads)
    partly, conflict = float(np.quantile(sp, 0.75)), float(np.quantile(sp, 0.90))
    print(f"\n-- adjudication cut-offs, measured on {len(sp)} real candidates across "
          f"{len([d for d in picks if d is not None])} diseases --")
    print(f"  weighted-SD spread  p25 {np.quantile(sp,.25):.3f}  median {np.median(sp):.3f}  "
          f"p75 {partly:.3f}  p90 {conflict:.3f}")
    print(f"  'partly disagree' >= {partly:.3f}  (top quartile)   "
          f"'CONFLICT' >= {conflict:.3f}  (top decile)")
    return {"partly": round(partly, 4), "conflict": round(conflict, 4),
            "basis": f"75th/90th percentile of the weighted-SD spread over {len(sp)} real candidates "
                     f"across {len([d for d in picks if d is not None])} diseases",
            "n": int(len(sp))}


def main(dry=False):
    print(f"{'drug':22s} {'logD':>6s} {'MPO':>5s} {'HBD':>4s}  {'groups':34s} predicted     truth")
    ok = misses = 0
    wrong = {}
    for name, smi, truth in BBB:
        r = run(["ionization"], smiles=smi)["ionization"]
        if not r.get("ok"):
            print(f"{name:22s} PARSE FAIL: {r.get('reason')}"); misses += 1; continue
        v = r["verdict"]
        pred = "consistent with passive CNS exposure" in v
        hit = pred == truth; ok += hit
        if not hit: wrong[name] = v
        gs = ",".join(f"{g['group']}" for g in r.get("ionisable_groups", []))[:34]
        print(f"{name:22s} {r['values']['estimated_logD_7.4']:6.2f} {r['score']:5.2f} {r.get('hbd', 0):4d}  "
              f"{gs:34s} {('CNS' if pred else 'not CNS'):8s} {'OK ' if hit else 'MISS'}  {'CNS' if truth else 'not CNS'}")
    n = len(BBB)
    print(f"\nBBB heuristic: {ok}/{n} correct ({ok / n:.1%})")
    if wrong: print("misses:", json.dumps(wrong, indent=2)[:900])

    print("\n-- druglikeness sanity --")
    dok = 0
    for name, smi, truth in DRUGLIKE:
        d = run(["descriptors"], smiles=smi)["descriptors"]
        if not d.get("ok"): print(f"{name:22s} PARSE FAIL"); continue
        pred = "outside" not in d["verdict"]
        dok += pred == truth
        print(f"{name:22s} QED {d['values']['QED']:.2f} lip_viol {d['rules']['lipinski_violations']} "
              f"-> {d['verdict']:34s} {'OK ' if pred == truth else 'MISS'}")
    print(f"druglikeness: {dok}/{len(DRUGLIKE)} correct")

    acc = {
        "ionization": {"task": "passive BBB penetration", "correct": ok, "n": n,
                       "misses": wrong,
                       "note": "set includes salt forms, basic amines, acids and a permanent cation; "
                               "no descriptor can see active efflux (P-gp) or carrier-mediated uptake"},
        "descriptors": {"task": "oral druglikeness", "correct": dok, "n": len(DRUGLIKE),
                        "note": "rules are empirical heuristics for ORAL small molecules only; the standing "
                                "miss is cyclosporine A, the canonical Lipinski exception - orally "
                                "bioavailable at MW 1202 while breaking only 2 of the 4 rules"},
    }
    acc.update(_admet(dry))
    ok_h, n_h, wrong_h = globals().get("_HERG_INSAMPLE", (None, 0, {}))
    cuts = _adjudication_cutoffs(acc)
    if cuts: acc["_adjudication"] = cuts
    # The HELD-OUT B3DB result, when it exists, is the authoritative number for `ionization` and overrides
    # the hand-picked 31-drug set. Both are kept: the in-sample one is a check that the tool reproduces
    # textbook answers, which is worth knowing and is NOT an accuracy. One writer for this file, so
    # re-running this script can never quietly restore the flattering figure.
    # HELD-OUT EVIDENCE OVERRIDES IN-SAMPLE EVIDENCE, for every tool that has any.
    #
    # The B3DB result settled the principle: `ionization` quoted 30/31 and gets ~0.71-0.77 held out, so an
    # in-sample figure on a few dozen hand-picked compounds is worth about 25 accuracy points of optimism.
    # Applying that lesson to the other tools means lowering weights on evidence from a RELATED task, which
    # is uncomfortable and is still the honest call: a weight is our best estimate of how far to trust a
    # tool's vote, and the only held-out evidence we have says "less than the in-sample number did".
    ho = ROOT / "cache" / "physics_heldout.json"
    if ho.exists():
        H = json.loads(ho.read_text()).get("sets", {})
        bbb = H.get("ionization__bbb_martins")
        herg_small = H.get("herg__herg")
        herg_big = H.get("herg__herg_karim")
        bioav = H.get("descriptors__bioavailability_ma")
        if herg_small:
            acc["herg"] = {
                "task": "clinical QT / torsades liability (the tool's own task)",
                "correct": ok_h, "n": n_h, "misses": wrong_h,
                "weight": herg_small["balanced_accuracy"],
                "basis": f"27/29 on clinical QT is IN-SAMPLE on 29 drugs; the only held-out evidence is a "
                         f"RELATED task - TDC in-vitro hERG blockade - at balanced "
                         f"{herg_small['balanced_accuracy']:.3f} / AUROC {herg_small['auroc']:.3f} on 655 "
                         f"compounds"
                         + (f" and AUROC {herg_big['auroc']:.3f} on 13,445" if herg_big else "")
                         + ". The weight follows the held-out evidence, not the in-sample figure.",
                "heldout_invitro": {k: herg_small[k] for k in
                                    ("n", "accuracy", "balanced_accuracy", "sensitivity", "specificity",
                                     "auroc")},
                "note": "IN-VITRO blockade and CLINICAL torsades are different questions and the tool "
                        "deliberately targets the second - fexofenadine blocks the channel and does not "
                        "prolong QT. But on a general chemical library the 0.5 threshold flags most "
                        "compounds (specificity 0.285 on 13,445), so the threshold is tuned to marketed "
                        "drugs and should not be trusted outside that population.",
            }
        if bioav:
            acc["descriptors"] = {
                "task": "oral druglikeness",
                "correct": dok, "n": len(DRUGLIKE),
                "weight": max(0.5, bioav["balanced_accuracy"]),
                "basis": f"5/6 in-sample; on TDC oral bioavailability the binary verdict is near-vacuous "
                         f"(sensitivity {bioav['sensitivity']:.3f}, specificity {bioav['specificity']:.3f} "
                         f"on {bioav['n']} compounds) - it calls almost everything drug-like, so it carries "
                         f"almost no discriminative information. Continuous score AUROC {bioav['auroc']:.3f}.",
                "heldout_bioavailability": {k: bioav[k] for k in
                                            ("n", "accuracy", "balanced_accuracy", "sensitivity",
                                             "specificity", "auroc")},
                "note": "The rule sets are empirical heuristics for ORAL small molecules; permeability and "
                        "first-pass metabolism are in the bioavailability label and are not in the rules. "
                        "The standing in-sample miss is cyclosporine A.",
            }

    b3 = ROOT / "cache" / "bbb_b3db.json"
    if b3.exists():
        d = json.loads(b3.read_text())
        s_ = d.get("mw_le_500") or d.get("all") or {}
        if s_.get("n"):
            # two independent held-out sets on the SAME task; use both rather than whichever flatters
            second = None
            if ho.exists():
                second = json.loads(ho.read_text()).get("sets", {}).get("ionization__bbb_martins")
            wts = [s_["balanced_accuracy"]] + ([second["balanced_accuracy"]] if second else [])
            acc["ionization"] = {
                "task": f"passive BBB penetration, HELD OUT on {s_['n']} B3DB compounds (MW<=500)"
                        + (f" and {second['n']} TDC bbb_martins compounds" if second else ""),
                "correct": int(round(s_["accuracy"] * s_["n"])), "n": int(s_["n"]),
                "heldout_tdc": second,
                "weight": float(sum(wts) / len(wts)),
                "basis": (f"held out on B3DB: balanced {s_['balanced_accuracy']:.3f}, AUROC "
                          f"{s_['auroc_mpo']:.3f}"
                          + (f"; and on TDC bbb_martins: balanced {second['balanced_accuracy']:.3f}, "
                             f"AUROC {second['auroc']:.3f}" if second else "")
                          + f" -> weight is the mean of the same-task held-out estimates"),
                "in_sample_31_drugs": {"correct": ok, "n": n, "misses": wrong},
                "note": "The 30/31 figure this tool used to quote was in-sample TWICE - the 31 drugs were "
                        "hand-picked and the CNS-MPO cutoff was chosen on them. Held out on 7,805 B3DB "
                        "compounds the same unmodified rule gets roughly 0.69 accuracy / 0.79 AUROC. "
                        "Published ML models reach AUC-ROC 0.849-0.905 and Lantern Pharma report 0.94 "
                        "accuracy on the TDC split. This tool models PASSIVE DIFFUSION only - it is blind "
                        "to carrier- and receptor-mediated transport, adsorptive transcytosis (peptides), "
                        "efflux, and a disrupted barrier.",
            }
            print(f"\n** ionization accuracy taken from the HELD-OUT B3DB run: balanced "
                  f"{s_['balanced_accuracy']:.3f} (in-sample was {ok}/{n}) **")
    if dry:
        print("\n--dry-run: cache/physics_accuracy.json NOT written")
        return
    p = ROOT / "cache" / "physics_accuracy.json"
    p.write_text(json.dumps(acc, indent=2))
    print(f"\nwrote {p} - physics.py quotes these numbers and weights each tool's vote by them")


if __name__ == "__main__":
    main(dry="--dry-run" in sys.argv)
