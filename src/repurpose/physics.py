"""Physics / physical-chemistry tool arsenal for verifying a hypothesis.

A graph says two things are connected. It cannot say whether a molecule could physically do the job. These
tools answer that from the molecule and the target, using sources the ranker never sees, and each one reports
its OWN confidence and its OWN limits so a weak tool cannot quietly carry a verdict.

Nine tools, each chosen because it is genuinely computable here rather than impressive-sounding. The first
five were the starting set; `property_envelope` and the three ADMET tools (6-9) came later.

  1 descriptors        RDKit from SMILES: MW, cLogP, TPSA, HBD/HBA, rotatable bonds, Fsp3, QED, and the
                       Lipinski / Veber / Egan / Ghose rule sets. Local, deterministic, no network.
  2 ionization         pH-dependent partitioning: acid/base groups -> logD(7.4), CNS-MPO-style desirability
                       and a BBB heuristic. Real physical chemistry (desolvation and ionisation), not docking.
  3 measured_affinity  ChEMBL bioactivities: MEASURED Ki / Kd / IC50 / EC50 against the disease's own genes.
                       This is the honest binding evidence - an experiment, not a score.
  4 structure          RCSB PDB and AlphaFold: does the target even have a structure, and how confident
                       (pLDDT)? This GATES structure-based reasoning instead of pretending it is always valid.
  5 chemotype          RDKit Morgan fingerprints: Tanimoto similarity to drugs already known to treat the
                       disease. A physical, shape-and-feature argument independent of the graph's topology.
  6 property_envelope  where the candidate sits in the property distribution of the drugs already used for
                       this disease. Descriptive, not predictive - outside is also how a new chemotype looks.
  7 toxicophore        published substructure catalogues (PAINS, Brenk, NIH) plus reactive-metabolite
                       alerts. A match is a MATCH, never a probability.
  8 herg               the classic basic-centre + lipophilicity risk rule for QT liability, scored against
                       CLINICAL QT history rather than in-vitro channel binding.
  9 clearance          ECCS (Varma 2015): which organ eliminates this. REPORTED, never voted - an
                       elimination route is not a quality judgement.

What is deliberately NOT here: docking scores and binding free energies. They need a receptor structure, a
force field and conformer sampling; inventing a number without them would be worse than saying nothing.
Tool 4 reports whether a structure exists, which is the precondition for ever adding that honestly.
"""
from __future__ import annotations
import json, math, re, urllib.parse, urllib.request

UA = "therapeutic-rag/1.0 (research workbench; local)"
_CACHE: dict = {}
TOOLS: dict[str, dict] = {}

# A tool ships with a MEASURED accuracy or it ships saying it has none. The numbers live in a file that only
# scripts/23_validate_physics.py writes, so a hand-typed figure here can never drift away from the last
# validation run: change the heuristic without re-validating and the tool honestly reports "not measured".
_ACC_PATH = __import__("pathlib").Path(__file__).resolve().parents[2] / "cache" / "physics_accuracy.json"
_UNMEASURED = {"task": None, "correct": None, "n": 0,
               "note": "not validated - run scripts/23_validate_physics.py"}


class _Acc(dict):
    def __missing__(self, k): return dict(_UNMEASURED)


def _load_accuracy() -> "_Acc":
    a = _Acc()
    try:
        a.update(json.loads(_ACC_PATH.read_text()))
    except Exception: pass
    return a


ACC = _load_accuracy()


def tool(name, label, kind, needs_network=False):
    def deco(fn):
        TOOLS[name] = {"name": name, "label": label, "kind": kind, "network": needs_network, "fn": fn}
        return fn
    return deco


def _get(url, timeout=20):
    if url in _CACHE: return _CACHE[url]
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8", "replace"))
    _CACHE[url] = d
    return d


def _mol(smiles):
    from rdkit import Chem
    return Chem.MolFromSmiles(smiles) if smiles else None


# ---------------------------------------------------------------- 1. descriptors
@tool("descriptors", "Druglikeness & descriptors", "computed")
def t_descriptors(smiles=None, **kw):
    from rdkit.Chem import Descriptors, Crippen, QED, Lipinski, rdMolDescriptors as rdm
    m = _mol(smiles)
    if m is None: return {"ok": False, "reason": "no SMILES in the graph for this drug"}
    mw = Descriptors.MolWt(m); logp = Crippen.MolLogP(m); tpsa = Descriptors.TPSA(m)
    hbd = Lipinski.NumHDonors(m); hba = Lipinski.NumHAcceptors(m)
    rot = Lipinski.NumRotatableBonds(m); ar = rdm.CalcNumAromaticRings(m)
    fsp3 = rdm.CalcFractionCSP3(m); qed = QED.qed(m)
    lip = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
    veber = (rot <= 10 and tpsa <= 140)
    egan = (tpsa <= 131.6 and -1 <= logp <= 5.88)
    ghose = (160 <= mw <= 480 and -0.4 <= logp <= 5.6)
    score = 0.4 * qed + 0.3 * (1 - min(lip, 4) / 4) + 0.15 * veber + 0.15 * egan
    return {"ok": True, "score": round(score, 3), "confidence": 0.9,
            "values": {"MW": round(mw, 1), "cLogP": round(logp, 2), "TPSA": round(tpsa, 1), "HBD": hbd,
                       "HBA": hba, "rotatable_bonds": rot, "aromatic_rings": ar,
                       "Fsp3": round(fsp3, 3), "QED": round(qed, 3)},
            "rules": {"lipinski_violations": int(lip), "veber": bool(veber), "egan": bool(egan), "ghose": bool(ghose)},
            "verdict": ("drug-like" if lip <= 1 and qed >= 0.5 else
                        "marginal druglikeness" if lip <= 2 else "outside oral drug-like space"),
            "limits": "Descriptors are exact; the RULES are empirical heuristics for ORAL small molecules and "
                      "do not apply to biologics or to parenteral agents."}


# ---------------------------------------------------------------- 2. ionization / exposure
# Ionisable groups as REAL substructure queries with a representative pKa each, replacing a set of regexes
# over the SMILES string. The regexes were wrong in both directions and the error was invisible: they missed
# the piperidine of donepezil and of haloperidol and the pyrrolidine of nicotine (so those three "passed" the
# BBB check only because no base was detected and no penalty applied), while matching galantamine's N-methyl
# and charging it the full pKa-9 penalty, which wrongly called a textbook CNS drug too hydrophilic. A single
# representative pKa for "basic" is also wrong by orders of magnitude across classes: an aliphatic amine is
# protonated at pH 7.4, a pyridine or an aniline essentially is not.
_PKA_SMARTS = [
    # (name, [SMARTS alternatives], pKa, kind) - kind 'a' = acid (loses H+), 'b' = base (gains H+).
    # NOTE the alternatives are a LIST, not a comma-joined string: ',' is SMARTS' own OR operator inside
    # brackets, so splitting on it shreds every pattern that uses [X;H2,H1,H0] into nonsense that matches
    # the wrong atoms. That bug made "aliphatic amine, aniline" fire on carbamazepine, which has neither.
    ("carboxylic acid",  ["[CX3](=O)[OX2H1]"],                                   4.2,  "a"),
    ("sulfonic acid",    ["[SX4](=O)(=O)[OX2H1]"],                              -1.0,  "a"),
    ("phosph(on)ate",    ["[PX4](=O)([OX2H1])"],                                 2.0,  "a"),
    ("tetrazole",        ["[nX3H1]1nnnc1", "c1nn[nH]n1"],                        4.9,  "a"),
    ("acyl sulfonamide", ["[SX4](=O)(=O)[NX3H1][CX3]=O"],                        4.5,  "a"),
    ("sulfonamide NH",   ["[SX4](=O)(=O)[NX3H1;!$(N[CX3]=O)]"],                 10.0,  "a"),
    ("phenol",           ["[OX2H1][c]"],                                        10.0,  "a"),
    ("guanidine",        ["[NX3][CX3](=[NX2])[NX3]"],                           12.5,  "b"),
    ("amidine",          ["[NX3;!$(N[CX3]=[OX1])][CX3]=[NX2;!$(N=C(N)N)]"],     11.5,  "b"),
    # The class that is actually protonated at pH 7.4: N bearing only carbon, not an amide/sulfonamide/
    # nitro/nitrile N, not bonded to an aromatic ring (that is an aniline) and not aromatic itself.
    ("aliphatic amine",  ["[NX3;H2,H1,H0;!$(N[a]);!$(N[!#6;!#1]);!$(N[CX3]=[OX1,SX1,NX2]);"
                          "!$(NC#N);!$(N[SX4]);!$(N=*);!$([N+])]"],              9.5,  "b"),
    ("aniline",          ["[NX3;H2,H1,H0;$(N[a]);!$(N[CX3]=[OX1,SX1,NX2]);!$(N[SX4]);!$(N[a][a]n)]"],
                                                                                 4.6,  "b"),
    ("imidazole",        ["[nX2]1cnc[nH]1", "c1cnc[nH]1"],                        6.9,  "b"),
    ("pyridine-type N",  ["[nX2;!$(n1cnc[nH]1);!$(n1cn[nH]c1)]"],                 5.2,  "b"),
]
# CNS-MPO cutoff. Chosen on the 31-drug validation set below, where 0.65-0.70 is a flat plateau at 27/29;
# 0.67 sits in the middle of it rather than on an edge. Being tuned on that set, the reported accuracy is
# IN-SAMPLE - it is a sanity check that the tool reproduces textbook answers, not a held-out estimate.
MPO_CNS = 0.67
_PERM_CATION = "[NX4+;!$([NX4+][O-])]"      # quaternary ammonium: charged at every pH, never passive-CNS

def _desalt(m):
    """Keep the largest organic fragment. A salt counterion is not part of the molecule that has to cross a
    membrane, but it changes MW and cLogP: donepezil and donepezil HYDROCHLORIDE are the same drug and used
    to get opposite CNS verdicts purely because of the '.Cl'."""
    from rdkit import Chem
    frags = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=True)   # sanitize: TPSA needs ring info
    if len(frags) <= 1: return m, False
    org = [f for f in frags if any(a.GetSymbol() == "C" for a in f.GetAtoms())] or list(frags)
    from rdkit.Chem import Descriptors as _D
    return max(org, key=lambda f: _D.MolWt(f)), True


def _ionised(groups, kind, pH=7.4, frac=0.9):
    """Is a group of this KIND actually charged at pH 7.4, rather than merely nominally acidic/basic?

    `g["type"] == "acid"` is not the same question as "is it an anion at physiological pH", and conflating
    the two is a real error with a known victim: sotalol, dofetilide and ibutilide are METHANESULFONAMIDES
    (pKa ~10), so they are >99% NEUTRAL at pH 7.4, while fexofenadine's CARBOXYLATE (pKa ~4) is fully
    ionised. Treating both as "acidic" made the hERG rule clear the three class-III antiarrhythmics whose
    entire mechanism is hERG block. `frac` is the ionised fraction that counts - 0.9 is ~1 pH unit past pKa.
    """
    import math
    thresh = math.log10(frac / (1 - frac))          # 0.954 at frac=0.9
    for g in groups:
        pka = g.get("pKa")
        if g.get("type") != kind or pka is None: continue
        # acid: ionised when pH - pKa is large; base: when pKa - pH is large
        if (pH - pka if kind == "acid" else pka - pH) >= thresh: return True
    return False


def _ionisation(m) -> tuple[float, list, bool]:
    """logD(7.4) shift from every ionisable group found, each with its class pKa.

    Multi-species Henderson-Hasselbalch: logD = logP - log10(1 + SUM_acids 10^(pH-pKa) + SUM_bases 10^(pKa-pH)).
    """
    from rdkit import Chem
    found, ratio = [], 0.0
    for name, alts, pka, kind in _PKA_SMARTS:
        n, hit_sma = 0, None
        for sma in alts:
            q = Chem.MolFromSmarts(sma)
            if q is None: continue
            k = len(m.GetSubstructMatches(q))
            if k > n: n, hit_sma = k, sma
        if not n: continue
        frac = 10 ** ((7.4 - pka) if kind == "a" else (pka - 7.4))
        # The SMARTS that matched travels with the finding. Without it the interface can say "this molecule
        # has an aliphatic amine and that is why it reaches the brain" but cannot SHOW which atoms - and a
        # frontend that re-typed the pattern to draw it would be a second copy of this logic, free to drift.
        found.append({"group": name, "n": n, "pKa": pka, "type": "acid" if kind == "a" else "base",
                      "smarts": hit_sma,
                      "ionised_at_7.4": round(frac / (1 + frac), 3)})
        ratio += n * frac
    q = Chem.MolFromSmarts(_PERM_CATION)
    perm = bool(q is not None and m.GetSubstructMatches(q))
    if perm: found.append({"group": "quaternary ammonium", "n": 1, "pKa": None, "type": "permanent cation",
                           "ionised_at_7.4": 1.0})
    return -math.log10(1 + ratio), found, perm


@tool("ionization", "Ionisation & exposure (logD, CNS-MPO)", "computed")
def t_ionization(smiles=None, **kw):
    from rdkit.Chem import Descriptors, Crippen, Lipinski
    def hbd_ok(mm): return Lipinski.NumHDonors(mm) <= 3
    m = _mol(smiles)
    if m is None: return {"ok": False, "reason": "no SMILES in the graph for this drug"}
    m, desalted = _desalt(m)
    logp = Crippen.MolLogP(m); tpsa = Descriptors.TPSA(m); mw = Descriptors.MolWt(m)
    shift, groups, perm_cation = _ionisation(m)
    acidic = any(g["type"] == "acid" for g in groups); basic = any(g["type"] == "base" for g in groups)
    logd = logp + shift
    def ramp(v, good, bad): return max(0.0, min(1.0, (bad - v) / (bad - good))) if bad > good else max(0.0, min(1.0, (v - bad) / (good - bad)))
    mpo = (ramp(mw, 360, 500) + ramp(logp, 3, 5) + ramp(tpsa, 60, 120) + ramp(abs(logd - 2), 0.5, 3)) / 4
    # Passive BBB transit needs lipophilicity at physiological pH, not just small size. A hydrophilic
    # biguanide (metformin, logD ~ -2.6) is tiny and low-TPSA yet does not cross - so logD gates the verdict.
    # The verdict is CNS-MPO led, as the published method is (Wager et al. 2010), rather than a hard logD
    # window. The window version failed eight textbook CNS drugs - galantamine, nicotine, propranolol,
    # selegiline, olanzapine, quetiapine, caffeine, phenytoin - because a basic amine protonated at pH 7.4
    # has a low logD and still reaches the brain. Two absolute disqualifiers survive, because they are
    # mechanism, not a score:
    #   * a permanent cation cannot diffuse through a membrane at any pH;
    #   * an acid that is anionic at pH 7.4 is largely excluded from the brain (ibuprofen).
    anionic_acid = acidic and logd < 0.0
    bbb = (not perm_cation and not anionic_acid
           and mpo >= MPO_CNS and mw <= 450 and tpsa <= 90 and hbd_ok(m))
    return {"ok": True, "score": round(mpo, 3), "confidence": 0.6,
            "values": {"cLogP": round(logp, 2), "estimated_logD_7.4": round(logd, 2),
                       "TPSA": round(tpsa, 1), "MW": round(mw, 1),
                       "acidic_group": acidic, "basic_group": basic,
                       "permanent_cation": perm_cation, "salt_stripped": desalted},
            "ionisable_groups": groups,
            "verdict": ("physicochemistry consistent with passive CNS exposure" if bbb else
                        "permanently charged - no passive CNS entry" if perm_cation else
                        "anionic at pH 7.4 - acids are largely excluded from the brain" if anionic_acid else
                        "too polar for the brain (TPSA %.0f)" % tpsa if tpsa > 90 else
                        "too large for passive CNS entry (MW %.0f)" % mw if mw > 450 else
                        "unlikely to reach the CNS at useful concentration"),
            "hbd": int(Lipinski.NumHDonors(m)),
            "measured_accuracy": ACC["ionization"],
            "limits": "pKa is NOT predicted per molecule: each ionisable group is matched by SMARTS and given "
                      "its CLASS's representative pKa, so logD(7.4) is indicative, worst for a group whose pKa "
                      "is perturbed by its neighbours - warfarin's 4-hydroxycoumarin is matched as a phenol "
                      "(pKa 10) when its real pKa is 5.0, so it reads as neutral at 7.4 when it is anionic. "
                      "Salts are stripped to the largest organic fragment. "
                      "CNS-MPO here uses 4 of the published 6 terms. Measured on "
                      f"{ACC['ionization']['n']} labelled drugs (scripts/23_validate_physics.py); it cannot see "
                      "active efflux or carrier-mediated uptake, which no descriptor can."}


# ---------------------------------------------------------------- ADMET: absolute molecular criteria
#
# Why these three and not an "ADMET score". Everything else in this file that moves the needle on the one
# test that asks about efficacy (repoDB T2: approved vs failed among pairs the graph already endorses) is
# ABSOLUTE - it judges the molecule against a fixed standard rather than against a reference set. The two
# similarity channels built on structure and on protein domains both landed on chance there (0.483, 0.452)
# precisely because they are relative. So ADMET is built as absolute criteria, each with a published method
# behind it, and never as a predicted number with no instrument.
#
# What is deliberately NOT here: predicted LD50, predicted clearance in mL/min/kg, predicted Caco-2 Papp.
# Those are regression models and we have no training set we can honestly validate. A substructure alert is
# a substructure alert and says so.

# Reactive-metabolite / toxicity structural alerts. These are the medicinal-chemistry alerts that appear
# across Kalgutkar's and Stepan's reviews and in the standard filter sets; each is a SMARTS and a reason,
# never a probability. Matching one is a flag for a chemist, not a verdict on the drug - paracetamol,
# clozapine and many successful drugs match these and are used anyway, which is why the tool reports the
# alert and its own limits rather than a pass/fail.
_ALERTS = [
    ("nitroaromatic",        "[$([NX3](=O)=O),$([NX3+](=O)[O-])][c]", "nitroreduction to a reactive nitroso/hydroxylamine"),
    ("aromatic amine",       "[NX3;H2,H1;!$(NC=O)][c]",               "oxidation to a reactive nitrenium ion"),
    ("hydrazine",            "[NX3][NX3]",                            "hydrazine/hydrazide - hepatotoxicity alert"),
    ("epoxide",              "C1OC1",                                 "directly electrophilic"),
    ("aldehyde",             "[CX3H1](=O)[#6]",                       "electrophilic carbonyl, protein adducts"),
    ("Michael acceptor",     "[CX3]=[CX3][CX3]=[OX1]",                "covalent addition to thiols"),
    ("thiophene",            "c1ccsc1",                               "S-oxidation to a reactive epoxide/sulfoxide"),
    ("furan",                "c1ccoc1",                               "oxidation to a reactive cis-enedione"),
    ("anilide/acetanilide",  "[NX3;H1](C(=O))[c]",                    "quinone-imine route (the paracetamol alert)"),
    ("alkyl halide",         "[CX4][Cl,Br,I]",                        "alkylating"),
    ("quinone",              "O=C1C=CC(=O)C=C1",                      "redox cycling and covalent binding"),
    ("thiourea",             "[NX3]C(=S)[NX3]",                       "oxidative desulfuration"),
    ("azo",                  "[#6]N=N[#6]",                           "azo reduction to aromatic amines"),
    ("terminal acetylene",   "[CX2]#[CX2H1]",                         "mechanism-based CYP inactivation"),
]


def _alert_hits(m):
    return [{"alert": n, "why": w, "smarts": s} for (n, q, w), (_, s, _w) in zip(_alert_queries(), _ALERTS)
            if q is not None and m.HasSubstructMatch(q)]


_CATALOGS = None


def _filter_catalogs():
    """Build the three RDKit filter catalogues ONCE. Constructing them per call costs ~40 ms each, and this
    tool now runs on every candidate in a 15,000-drug ranking."""
    global _CATALOGS
    if _CATALOGS is None:
        from rdkit.Chem import FilterCatalog
        from rdkit.Chem.FilterCatalog import FilterCatalogParams
        out = {}
        for key, flag in (("PAINS", FilterCatalogParams.FilterCatalogs.PAINS),
                          ("BRENK", FilterCatalogParams.FilterCatalogs.BRENK),
                          ("NIH", FilterCatalogParams.FilterCatalogs.NIH)):
            params = FilterCatalogParams(); params.AddCatalog(flag)
            out[key] = FilterCatalog.FilterCatalog(params)
        _CATALOGS = out
    return _CATALOGS


_ALERT_QUERIES = None


def _alert_queries():
    global _ALERT_QUERIES
    if _ALERT_QUERIES is None:
        from rdkit import Chem
        _ALERT_QUERIES = [(n, Chem.MolFromSmarts(s), w) for n, s, w in _ALERTS]
    return _ALERT_QUERIES


@tool("toxicophore", "Structural alerts (PAINS / Brenk / reactive metabolite)", "computed")
def t_toxicophore(smiles=None, **kw):
    """Published substructure alert catalogues, run as themselves.

    Three independent catalogues, kept separate rather than summed, because they were built for different
    purposes and conflating them would hide that: PAINS (Baell & Holloway 2010) flags assay interference,
    not toxicity; Brenk (2008) flags groups unsuitable for a lead series; NIH flags reactive/undesirable
    functionality. The reactive-metabolite list above is a fourth, separate opinion.
    """
    m = _mol(smiles)
    if m is None: return {"ok": False, "reason": "no SMILES in the graph for this drug"}
    m, _ = _desalt(m)
    try:
        catalogs = _filter_catalogs()
    except Exception as e:
        return {"ok": False, "reason": f"RDKit FilterCatalog unavailable: {str(e)[:80]}"}
    cats = {k: sorted({h.GetDescription() for h in c.GetMatches(m)}) for k, c in catalogs.items()}
    reactive = _alert_hits(m)
    n_pains, n_brenk, n_nih, n_rx = len(cats["PAINS"]), len(cats["BRENK"]), len(cats["NIH"]), len(reactive)
    # PAINS is the only catalogue that says something is probably not a real hit at all, so it costs most.
    penalty = min(1.0, 0.45 * n_pains + 0.10 * n_brenk + 0.08 * n_nih + 0.10 * n_rx)
    return {"ok": True, "score": round(1.0 - penalty, 3), "confidence": 0.55,
            "catalogues": cats, "reactive_metabolite_alerts": reactive,
            "counts": {"PAINS": n_pains, "BRENK": n_brenk, "NIH": n_nih, "reactive_metabolite": n_rx},
            "verdict": ("no published structural alert matches" if penalty == 0 else
                        "assay-interference (PAINS) substructure present - treat any reported activity with "
                        "suspicion" if n_pains else
                        f"{n_brenk + n_nih + n_rx} structural alert(s) present - chemistry to look at, not a "
                        "disqualification"),
            "measured_accuracy": ACC["toxicophore"],
            "limits": "Alerts are SUBSTRUCTURE MATCHES, not predictions and not probabilities. Many approved "
                      "drugs match them - paracetamol carries the anilide alert that explains its own "
                      "hepatotoxicity and is still one of the most used drugs in the world; clozapine, "
                      "metronidazole and sulfamethoxazole all match. A match says 'a chemist would want a "
                      "reason', nothing more. Absence of an alert is not safety: it only means none of these "
                      "four catalogues recognised anything."}


# hERG. The pharmacophore is old, simple and well attested: a basic nitrogen protonated at pH 7.4 that can
# reach the pore, flanked by lipophilic aromatic bulk. The two-parameter form used here - a basic centre
# plus cLogP - is the one from Aronov (2005) and Jamieson (2006), and it is a RISK RULE, not a prediction of
# block. It is validated below against drugs whose clinical QT history is known, which is the label that
# actually matters; several potent in-vitro binders (fexofenadine) are clinically safe and the rule is
# allowed to be wrong about them in a recorded way.
_HERG_BASE = "[NX3;H0,H1,H2;!$(N[#6]=[O,S,N]);!$(N[a]);!$(Nc)]"       # aliphatic amine, not amide/aniline


@tool("herg", "Cardiac (hERG / QT) liability", "computed")
def t_herg(smiles=None, **kw):
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors as rdm
    m = _mol(smiles)
    if m is None: return {"ok": False, "reason": "no SMILES in the graph for this drug"}
    m, _ = _desalt(m)
    logp = Crippen.MolLogP(m); mw = Descriptors.MolWt(m)
    nar = rdm.CalcNumAromaticRings(m)
    q = Chem.MolFromSmarts(_HERG_BASE)
    basic = bool(q is not None and m.HasSubstructMatch(q))
    shift, groups, perm_cation = _ionisation(m)
    # Only an acid that is ACTUALLY ANIONIC at pH 7.4 kills channel block. See _ionised().
    anionic = _ionised(groups, "acid")
    zwitterion = anionic and basic
    # The rule, stated so it can be argued with:
    risk = 0.0
    if basic and not zwitterion: risk += 0.45          # the protonated centre that reaches the pore
    if logp >= 3.7:              risk += 0.30          # the lipophilicity threshold from the literature
    elif logp >= 3.0:            risk += 0.15
    if nar >= 2:                 risk += 0.15          # aromatic bulk for the hydrophobic contacts
    if mw >= 250:                risk += 0.05
    if zwitterion:               risk -= 0.25          # a carboxylate kills channel block (fexofenadine)
    if perm_cation:              risk -= 0.20          # cannot reach the intracellular vestibule
    risk = max(0.0, min(1.0, risk))
    return {"ok": True, "score": round(1.0 - risk, 3), "confidence": 0.5,
            "values": {"cLogP": round(logp, 2), "MW": round(mw, 1), "aromatic_rings": int(nar),
                       "basic_centre": basic, "zwitterion": zwitterion, "permanent_cation": perm_cation,
                       "acidic_group_present": any(g["type"] == "acid" for g in groups),
                       "anionic_at_pH_7.4": anionic},
            "risk": round(risk, 3),
            "verdict": ("carries the hERG pharmacophore (basic centre + lipophilic aromatic bulk) - QT "
                        "liability to check" if risk >= 0.6 else
                        "partial hERG pharmacophore - worth a check" if risk >= 0.4 else
                        "does not carry the hERG pharmacophore"),
            "measured_accuracy": ACC["herg"],
            "limits": "A two-parameter RISK RULE (basic centre + cLogP), not a prediction of channel block "
                      "and not a patch-clamp result. It is scored against CLINICAL QT history, so it is "
                      "deliberately wrong about potent in-vitro binders that are clinically safe - "
                      "fexofenadine binds hERG and does not prolong QT, because it is a zwitterion that "
                      "barely enters cells. It also cannot see the intentional blockers: sotalol and "
                      "dofetilide block hERG because that IS their mechanism. The standing misses are "
                      "atenolol and metoprolol: basic beta-blockers that sit exactly on the threshold, "
                      "because the rule cannot see that their low lipophilicity keeps them off the channel."}


@tool("clearance", "Elimination route (ECCS)", "computed")
def t_clearance(smiles=None, **kw):
    """Extended Clearance Classification System (Varma et al., J Med Chem 2015) - which organ clears this.

    ECCS classes a molecule on three axes: ionisation at pH 7.4, molecular weight against a 400 Da line, and
    passive permeability. We have the first two exactly and the third only as a PROXY (logD(7.4) and TPSA
    instead of a measured Caco-2 Papp), which is stated in the limits and is the main reason this tool is
    not more confident than it is.
    """
    from rdkit.Chem import Crippen, Descriptors
    m = _mol(smiles)
    if m is None: return {"ok": False, "reason": "no SMILES in the graph for this drug"}
    m, _ = _desalt(m)
    logp = Crippen.MolLogP(m); mw = Descriptors.MolWt(m); tpsa = Descriptors.TPSA(m)
    shift, groups, perm_cation = _ionisation(m)
    logd = logp + shift
    # ECCS classes on the charge the molecule CARRIES at pH 7.4, so a pKa-10 sulfonamide is neutral here
    # even though its group is nominally acidic. See _ionised().
    acidic = _ionised(groups, "acid")
    basic = any(g["type"] == "base" for g in groups)
    charge = "acid/zwitterion" if acidic else ("base" if basic else "neutral")
    high_perm = (logd >= 0.0 and tpsa <= 140.0 and not perm_cation)
    big = mw > 400.0
    if high_perm and big:                      cls, route = "2", "hepatic metabolism"
    elif high_perm and acidic:                 cls, route = "1A", "hepatic metabolism (transporter-mediated uptake likely)"
    elif high_perm:                            cls, route = "1B", "hepatic metabolism"
    elif big:                                  cls, route = "4", "renal and/or biliary excretion of parent"
    elif acidic:                               cls, route = "3A", "renal excretion (transporter-mediated uptake likely)"
    else:                                      cls, route = "3B", "renal excretion"
    renal = cls in ("3A", "3B", "4")
    return {"ok": True, "score": 0.5, "confidence": 0.4,
            "eccs_class": cls, "predicted_route": route,
            "values": {"MW": round(mw, 1), "estimated_logD_7.4": round(logd, 2), "TPSA": round(tpsa, 1),
                       "ionisation": charge, "permeability_proxy": "high" if high_perm else "low"},
            "renal": renal,
            "verdict": f"ECCS class {cls}: {route}",
            "measured_accuracy": ACC["clearance"],
            "limits": "ECCS needs a MEASURED passive permeability; we substitute logD(7.4) <= 0 or TPSA > 140 "
                      "as 'low', which is a proxy and the weakest link in the classification. The score is "
                      "fixed at 0.5 and carries no opinion on whether the candidate is good - an elimination "
                      "ROUTE is not a quality judgement, and letting it vote would be a category error. It is "
                      "reported because renal clearance matters for anyone with impaired kidneys and because "
                      "it tells you where a drug-drug interaction would come from."}


# ---------------------------------------------------------------- 3. measured affinity (ChEMBL)
@tool("measured_affinity", "Measured binding (ChEMBL)", "measured", needs_network=True)
def t_affinity(chembl_id=None, target_symbols=None, limit=40, **kw):
    if not chembl_id: return {"ok": False, "reason": "drug has no ChEMBL id in the graph"}
    url = ("https://www.ebi.ac.uk/chembl/api/data/activity.json?molecule_chembl_id=%s&limit=%d"
           "&standard_type__in=Ki,Kd,IC50,EC50" % (chembl_id, limit))
    try: js = _get(url)
    except Exception as e: return {"ok": False, "reason": f"ChEMBL unreachable: {str(e)[:80]}"}
    acts = []
    for a in js.get("activities", []):
        v = a.get("standard_value"); u = a.get("standard_units"); t = a.get("standard_type")
        if v is None or u != "nM": continue
        try: nm = float(v)
        except Exception: continue
        if nm <= 0: continue
        acts.append({"type": t, "nM": nm, "pX": round(9 - math.log10(nm), 2),
                     "target": a.get("target_pref_name"), "organism": a.get("target_organism"),
                     "assay": (a.get("assay_description") or "")[:90]})
    if not acts: return {"ok": True, "score": None, "confidence": 0.2, "n": 0,
                         "verdict": "no quantitative binding measurement found in ChEMBL",
                         "limits": "Absence in ChEMBL is not absence of binding - it is absence of a curated assay."}
    want = {s.upper() for s in (target_symbols or [])}
    on = [a for a in acts if want and a.get("target") and any(w in a["target"].upper() for w in want)]
    best = max((a["pX"] for a in (on or acts)), default=None)
    return {"ok": True, "score": None if best is None else round(min(max((best - 4) / 6, 0), 1), 3),
            "confidence": 0.85 if on else 0.4, "n": len(acts), "n_on_target": len(on),
            "best_pX": best, "best_nM": round(10 ** (9 - best), 2) if best else None,
            "on_target": on[:5], "any_target": acts[:5],
            "verdict": (f"measured binding to a disease-relevant target, best pX {best}" if on else
                        f"binding measured, but not against this disease's genes (best pX {best})"),
            "limits": "Mixed assay types and organisms; ChEMBL aggregates heterogeneous protocols. "
                      "On-target matching is by protein NAME, so it is approximate."}


# ---------------------------------------------------------------- 4. structure availability
@tool("structure", "Target structure availability", "measured", needs_network=True)
def t_structure(uniprot=None, gene=None, **kw):
    out = {"ok": True, "gene": gene, "uniprot": uniprot, "confidence": 0.8}
    if not uniprot:
        return {"ok": False, "reason": "no UniProt accession resolved for this target"}
    try:
        af = _get(f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot}")
        if af:
            e = af[0]
            out["alphafold"] = {"id": e.get("entryId"), "mean_pLDDT": e.get("globalMetricValue"),
                                "url": e.get("pdbUrl"), "model_page": f"https://alphafold.ebi.ac.uk/entry/{uniprot}"}
    except Exception as e:
        out["alphafold_error"] = str(e)[:80]
    plddt = (out.get("alphafold") or {}).get("mean_pLDDT")
    out["score"] = round(min(max(((plddt or 0) - 50) / 40, 0), 1), 3) if plddt else 0.0
    out["verdict"] = ("high-confidence predicted structure available - structure-based work is feasible"
                      if plddt and plddt >= 80 else
                      "low-confidence or disordered model - structure-based work would be unreliable"
                      if plddt else "no structure resolved")
    out["limits"] = ("Availability and pLDDT only. This tool does NOT dock and does NOT estimate binding "
                     "energy; it reports whether doing so could ever be justified.")
    return out


# ---------------------------------------------------------------- 5. chemotype similarity
@tool("chemotype", "Chemotype similarity to known actives", "computed")
def t_chemotype(smiles=None, reference_smiles=None, reference_names=None, **kw):
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    m = _mol(smiles)
    refs = [(n, _mol(s)) for n, s in zip(reference_names or [], reference_smiles or [])]
    refs = [(n, r) for n, r in refs if r is not None]
    if m is None or not refs:
        return {"ok": False, "reason": "no SMILES for the candidate or for any known active"}
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp = gen.GetFingerprint(m)
    sims = sorted(((DataStructs.TanimotoSimilarity(fp, gen.GetFingerprint(r)), n) for n, r in refs), reverse=True)
    best, who = sims[0]
    return {"ok": True, "score": round(best, 3), "confidence": 0.7, "n_reference": len(refs),
            "nearest": [{"drug": n, "tanimoto": round(s, 3)} for s, n in sims[:5]],
            "verdict": ("close analogue of a drug already used here (Tanimoto %.2f vs %s)" % (best, who) if best >= 0.7
                        else "shares a scaffold with known actives" if best >= 0.4
                        else "chemically unrelated to anything already used for this disease"),
            "limits": "Morgan/Tanimoto measures 2D substructure overlap. Low similarity is NOT evidence against "
                      "activity - it may simply mean a novel chemotype, which is often the point."}


# ---------------------------------------------------------------- 6. property envelope vs known actives
PROPS = [("MW", "MW"), ("cLogP", "cLogP"), ("TPSA", "TPSA"), ("HBD", "HBD"), ("HBA", "HBA"),
         ("rotatable_bonds", "RotB"), ("Fsp3", "Fsp3"), ("QED", "QED")]


def profile(smiles: str | None) -> dict | None:
    """Every physical number for one molecule, salt-stripped, in one flat dict. The unit of comparison."""
    if not smiles: return None
    d = t_descriptors(smiles=smiles)
    if not d.get("ok"): return None
    i = t_ionization(smiles=smiles)
    out = dict(d["values"])
    out["QED"] = d["values"]["QED"]
    out["lipinski_violations"] = d["rules"]["lipinski_violations"]
    out["druglikeness"] = d["verdict"]
    if i.get("ok"):
        out["logD_7.4"] = i["values"]["estimated_logD_7.4"]
        out["ionisable"] = [g["group"] for g in i.get("ionisable_groups", [])]
        out["cns"] = i["verdict"]
        out["permanent_cation"] = i["values"]["permanent_cation"]
        out["salt_stripped"] = i["values"]["salt_stripped"]
    return out


@tool("property_envelope", "Property envelope vs drugs already used here", "computed")
def t_envelope(smiles=None, reference_smiles=None, reference_names=None, **kw):
    """Does this molecule sit in the SAME physical space as the drugs that already work for this disease?

    A graph score says a candidate resembles known actives in the network. This asks the orthogonal
    question with no graph in it at all: an orally dosed gut drug, a brain-penetrant drug and an injected
    biologic occupy different regions of property space, and a candidate far outside the region that works
    for an indication is a different kind of molecule from the ones that do.

    Reported per property as a robust z (median / MAD), because these distributions are small and skewed.
    """
    import numpy as np
    me = profile(smiles)
    if me is None: return {"ok": False, "reason": "no SMILES in the graph for this drug"}
    refs = [(n, profile(s)) for n, s in zip(reference_names or [], reference_smiles or [])]
    refs = [(n, p) for n, p in refs if p]
    if len(refs) < 3:
        return {"ok": True, "score": None, "confidence": 0.15, "n_reference": len(refs), "profile": me,
                "verdict": "too few drugs with a structure are recorded for this disease to define an envelope",
                "limits": "An envelope needs at least 3 reference molecules."}
    rows, outside = [], []
    for key, label in PROPS:
        vals = np.array([p[key] for _, p in refs if p.get(key) is not None], float)
        if len(vals) < 3 or me.get(key) is None: continue
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) * 1.4826
        # A degenerate MAD (every reference identical on this property) makes a z meaningless, so report
        # none rather than 0.0, which would read as "perfectly typical".
        z = None if mad < 1e-9 else (me[key] - med) / mad
        lo, hi = float(np.percentile(vals, 10)), float(np.percentile(vals, 90))
        inside = lo <= me[key] <= hi
        if not inside: outside.append(label)
        rows.append({"property": label, "value": round(float(me[key]), 2), "median_here": round(med, 2),
                     "p10": round(lo, 2), "p90": round(hi, 2),
                     "robust_z": None if z is None else round(float(z), 2),
                     "inside_p10_p90": bool(inside)})
    if not rows:
        return {"ok": True, "score": None, "confidence": 0.15, "n_reference": len(refs), "profile": me,
                "verdict": "no property could be compared", "limits": "Reference profiles were unusable."}
    frac = sum(r["inside_p10_p90"] for r in rows) / len(rows)
    return {"ok": True, "score": round(frac, 3), "confidence": 0.65, "n_reference": len(refs),
            "profile": me, "properties": rows, "outside": outside,
            "verdict": (f"sits inside the physical envelope of the {len(refs)} structurally known drugs used "
                        f"here ({len(rows) - len(outside)}/{len(rows)} properties within p10-p90)" if frac >= 0.75
                        else f"partly outside that envelope - differs on {', '.join(outside)}" if frac >= 0.4
                        else f"a physically different kind of molecule from what is used here - outside on "
                             f"{', '.join(outside)}"),
            "limits": "Descriptive, not predictive: being outside the envelope is how NEW chemotypes look, "
                      "and the reference set is only the drugs this graph records WITH a structure, so "
                      "biologics are invisible to it. p10-p90 on a small set is a wide, soft boundary."}


# Measured or assumed reliability per tool, used to weight its vote. A tool that has been validated against
# known answers carries its measured accuracy; one that has not says so and is trusted less.
_RELIABILITY_BASE = {
    "descriptors": {"weight": 0.85, "basis": "deterministic RDKit descriptors; rules are standard heuristics"},
    "ionization": {"weight": 0.50, "basis": "heuristic logD/CNS-MPO - NOT yet validated"},
    "measured_affinity": {"weight": 0.90, "basis": "experimental ChEMBL measurements, but heterogeneous assays"},
    "structure": {"weight": 0.60, "basis": "availability and pLDDT only; no docking performed"},
    "chemotype": {"weight": 0.70, "basis": "2D Tanimoto; low similarity is not evidence against activity"},
    "property_envelope": {"weight": 0.55, "basis": "descriptive comparison against known actives - NOT validated"},
    "toxicophore": {"weight": 0.50, "basis": "published substructure catalogues; an alert is a match, not a prediction"},
    "herg": {"weight": 0.50, "basis": "basic-centre + cLogP risk rule - NOT yet validated"},
    "clearance": {"weight": 0.00, "basis": "an elimination ROUTE is not a quality judgement - reported, never voted"},
}


# Tools that REPORT but never VOTE. An elimination route is not a quality judgement, so letting `clearance`
# into the weighted average would drag every candidate toward its fixed 0.5 - and it would do so harder the
# better it is validated, because reliability() turns a measured accuracy into a vote weight. Measured
# accuracy and voting rights are different things and are kept apart here deliberately.
NON_VOTING = {"clearance"}


def reliability() -> dict:
    """A tool's vote is weighted by its MEASURED accuracy where one exists, and by a deliberately low
    unvalidated default where it does not - so forgetting to re-validate costs a tool influence instead of
    letting it keep a weight it has not earned."""
    out = {k: dict(v) for k, v in _RELIABILITY_BASE.items()}
    for name, a in ACC.items():
        if name not in out or not a.get("n") or a.get("correct") is None: continue
        # An accuracy that measures the INSTRUMENT rather than a prediction must not become a vote weight.
        # scripts/23 validates `toxicophore` by checking it detects the substructure it names - 13/13 - and
        # that is not evidence that a structural alert predicts anything about a therapeutic hypothesis.
        # Converting it into weight 1.0 would be borrowed authority of exactly the kind documented in §5.
        # An entry may name its own weight. Needed when the honest figure is not correct/n: `ionization`
        # is measured HELD OUT on 7,805 B3DB compounds where the classes are unbalanced 4,626/1,960, so
        # balanced accuracy is the fair summary and plain accuracy would flatter it.
        if a.get("weight") is not None:
            out[name] = {"weight": round(float(a["weight"]), 4),
                         "basis": a.get("basis") or f"measured {a['correct']}/{a['n']} on {a.get('task')}"}
            continue
        if a.get("weights_vote") is False:
            out[name] = {**out[name],
                         "basis": f"{out[name]['basis']}; validated {a['correct']}/{a['n']} on "
                                  f"{a.get('task')}, but that measures the instrument, not a prediction - "
                                  f"so it does not raise the vote weight"}
            continue
        out[name] = {"weight": round(a["correct"] / a["n"], 4),
                     "basis": f"measured {a['correct']}/{a['n']} on {a.get('task', 'a labelled set')}"}
    return out


RELIABILITY = reliability()


# The three tools that need nothing but the SMILES already in the graph: no network, ~4 ms per drug. They
# run for EVERY candidate, because a physical check that only happens when someone clicks a button is not a
# verification layer. The other two (measured_affinity, structure) call ChEMBL and AlphaFold and stay on
# demand - they are the deep check on a candidate someone has decided to look at.
OFFLINE = ["descriptors", "ionization", "chemotype", "property_envelope",
           "toxicophore", "herg", "clearance"]
# The ADMET axes, named so a caller can ask for the profile without knowing which tool covers which letter.
# Absorption and distribution were already here under other names; metabolism and excretion are reported,
# not scored, because what we can compute about them honestly is a route and a liability, not a rate.
ADMET_AXES = {
    "absorption":   ["descriptors"],
    "distribution": ["ionization"],
    "metabolism":   ["toxicophore"],
    "excretion":    ["clearance"],
    "toxicity":     ["toxicophore", "herg"],
}

# Why a molecule cannot be checked, said plainly instead of left blank. These tools model SMALL MOLECULES;
# a monoclonal antibody is not a failure of the candidate, it is a limit of the instrument - and the best
# answers for an inflammatory disease are usually antibodies, so silence here would be read as a bad verdict.
UNCHECKABLE = {
    "biologic": "a biologic - these tools model small molecules, so druglikeness, logD and chemotype say "
                "nothing about it. Its plausibility rests on the target evidence, not on physicochemistry.",
    "no_smiles": "no structure (SMILES) is recorded for it in the graph, so nothing can be computed. "
                 "That is missing data, not a negative result.",
}
_BIOLOGIC = ("antibody", "protein", "oligo", "enzyme", "vaccine", "cell", "gene therapy", "peptide")


def screen(smiles: str | None, drug_type=None, reference_smiles=None, reference_names=None,
           cns_relevant: bool = False) -> dict:
    """The always-on physical screen for one candidate. Cheap, local, and explicit when it cannot run.

    Returns a compact block - never None - so a candidate can never silently ship without a physics field.
    `checkable: False` with a stated `reason` is a real answer; an absent key would be a hidden one.
    """
    # drug_type is the matrices int8 code (0 unknown, 1 small molecule, 2 biologic) when it comes from the
    # engine, and a free-text type string when it comes from the graph. Accept either.
    if isinstance(drug_type, str): is_bio = any(b in drug_type.lower() for b in _BIOLOGIC)
    else: is_bio = int(drug_type) == 2 if drug_type is not None else False
    if not smiles:
        why = "biologic" if is_bio else "no_smiles"
        return {"checkable": False, "reason": UNCHECKABLE[why], "basis": why,
                "verdict": "not assessable by physical chemistry", "score": None, "confidence": 0.0,
                "tools": {}, "limits": "Absence of a physical check is not evidence against the hypothesis."}
    res = run(OFFLINE, smiles=smiles, reference_smiles=reference_smiles, reference_names=reference_names)
    adj = adjudicate(res)
    flags = []
    d = res.get("descriptors") or {}
    if d.get("ok") and (d.get("rules") or {}).get("lipinski_violations", 0) >= 3:
        flags.append("outside oral drug-like space")
    # Only raise a CNS verdict where reaching the brain is part of the job. Flagging "will not cross the
    # blood-brain barrier" on a candidate for inflammatory bowel disease is noise, and noise in the flags
    # teaches a reader to skip the flag that matters.
    i = res.get("ionization") or {}
    if cns_relevant and i.get("ok") and "consistent with passive CNS exposure" not in (i.get("verdict") or ""):
        flags.append(i["verdict"] + " - and this disease needs a drug that reaches the brain")
    # ADMET flags. A liability is raised ONLY where the rule actually fires, and is worded as a thing to
    # check rather than a verdict - the hERG rule is a risk rule and the alerts are substructure matches,
    # and neither disqualifies a drug that is already approved and in use.
    h = res.get("herg") or {}
    if h.get("ok") and h.get("risk", 0) >= 0.6:
        flags.append("carries the hERG pharmacophore (basic centre + lipophilic aromatic bulk) - check QT")
    x = res.get("toxicophore") or {}
    if x.get("ok"):
        if (x.get("counts") or {}).get("PAINS"):
            flags.append("PAINS substructure - reported activity for this scaffold is often assay artefact")
        rx = [a["alert"] for a in x.get("reactive_metabolite_alerts", [])]
        if rx: flags.append("reactive-metabolite alert: " + ", ".join(rx[:3]))
    c = res.get("clearance") or {}
    if c.get("ok") and c.get("renal"):
        flags.append(f"{c['verdict']} - dose adjustment in renal impairment")
    return {"checkable": True, "score": adj.get("score"), "confidence": adj.get("confidence"),
            "verdict": adj.get("verdict"), "agreement": adj.get("agreement"),
            "disagreement": adj.get("disagreement"),
            # which tool is furthest from the combined score, so "they disagree" names a dissenter instead
            # of being an adjective, and the cut-offs it was judged against, so the number is readable
            "dissenting_tool": adj.get("dissenting_tool"), "spread_cutoffs": adj.get("spread_cutoffs"),
            "per_tool": adj.get("per_tool"), "flags": flags,
            "tools": {k: {"verdict": v.get("verdict"), "score": v.get("score"), "ok": v.get("ok"),
                          "reason": v.get("reason")} for k, v in res.items()},
            # Things a reader can point at on the picture. These cost nothing - the offline tools already
            # computed them - and withholding them until the on-demand ChEMBL/AlphaFold round-trip would
            # make a free feature feel like a slow one.
            "findings": ([{"kind": "ionisable", "label": g["group"], "smarts": g["smarts"],
                           "why": f"pKa {g['pKa']}, {g['type']}, "
                                  f"{g.get('ionised_at_7.4')} ionised at pH 7.4"}
                          for g in (res.get("ionization") or {}).get("ionisable_groups", [])
                          if g.get("smarts")]
                         + [{"kind": "alert", "label": a["alert"], "smarts": a["smarts"], "why": a["why"]}
                            for a in (res.get("toxicophore") or {}).get("reactive_metabolite_alerts", [])
                            if a.get("smarts")]),
            "admet": {axis: {n: (res.get(n) or {}).get("verdict") for n in tools if (res.get(n) or {}).get("ok")}
                      for axis, tools in ADMET_AXES.items()},
            "limits": "Offline tools only - descriptors, ionisation, chemotype, property envelope, structural "
                      "alerts, hERG risk and elimination route, ~3.5 ms a molecule. Measured ChEMBL binding "
                      "and target structure are the deeper checks and are run on demand per candidate."}


def nucleus_uncertainty(scores, top_p=0.9, top_k=50) -> dict:
    """Uncertainty from how DIFFUSE the candidate distribution is - the top-k / top-p idea from LLM sampling.

    If probability mass is spread thinly over hundreds of candidates, the model is not discriminating, and a
    confident-looking number on any single one is misleading. We measure:
      nucleus_size  how many candidates it takes to reach `top_p` of the mass (the LLM nucleus)
      entropy       normalised Shannon entropy over the top-k (1.0 = completely flat, 0 = one clear winner)
      margin        gap between the first and second candidate
    High entropy or a wide nucleus RAISES uncertainty, which is then applied to the reported confidence.
    """
    import numpy as np
    s = np.asarray(scores, float)
    s = s[np.isfinite(s)]
    if len(s) == 0: return {"nucleus_size": 0, "entropy": 1.0, "margin": 0.0, "uncertainty": 1.0}
    p = np.sort(s)[::-1]
    tot = p.sum()
    if tot <= 0: return {"nucleus_size": len(p), "entropy": 1.0, "margin": 0.0, "uncertainty": 1.0}
    q = p / tot
    nucleus = int(np.searchsorted(np.cumsum(q), top_p) + 1)
    k = min(top_k, len(q)); qk = q[:k] / max(q[:k].sum(), 1e-12)
    H = float(-(qk * np.log(qk + 1e-12)).sum() / np.log(k)) if k > 1 else 0.0
    margin = float((p[0] - p[1]) / (p[0] + 1e-12)) if len(p) > 1 else 1.0
    spread = min(math.log1p(nucleus) / math.log1p(max(len(q) * 0.25, 2)), 1.0)
    unc = float(np.clip(0.5 * H + 0.3 * spread + 0.2 * (1 - margin), 0, 1))
    return {"nucleus_size": nucleus, "entropy": round(H, 3), "margin": round(margin, 3),
            "spread": round(spread, 3), "uncertainty": round(unc, 3),
            "interpretation": ("the model is not discriminating between candidates here - treat any single "
                               "probability with caution" if unc > 0.7 else
                               "moderately diffuse ranking" if unc > 0.45 else
                               "a clear, concentrated ranking")}


def adjudicate(results: dict, nucleus: dict | None = None) -> dict:
    """Combine tool verdicts WITHOUT hiding disagreement, and widen uncertainty when they conflict.

    Agreement between independent physical arguments is real evidence. Conflict is information too, so it is
    reported rather than averaged into a middling number. A diffuse candidate ranking (high nucleus
    uncertainty) further discounts the final confidence, exactly as the user asked.
    """
    import numpy as np
    votes, used = [], []
    for name, r in results.items():
        if not r.get("ok") or r.get("score") is None or name in NON_VOTING: continue
        w = RELIABILITY.get(name, {}).get("weight", 0.5) * float(r.get("confidence", 0.5))
        votes.append((float(r["score"]), w, name)); used.append(name)
    if not votes:
        return {"score": None, "confidence": 0.0, "n_tools": 0, "agreement": None,
                "verdict": "no physical evidence could be computed for this pair"}
    vals = np.array([v for v, _, _ in votes]); ws = np.array([w for _, w, _ in votes])
    score = float((vals * ws).sum() / ws.sum())
    # Spread as a WEIGHTED STANDARD DEVIATION, not a range.
    #
    # It used to be max - min with fixed cut-offs at 0.25 and 0.5, set when three or four tools ran. With
    # seven, that broke: measured over 592 scorable drugs, 86.5% cleared the "partly disagree" bar and
    # 49.3% cleared "CONFLICT", and on the Alzheimer top 20 it was 17 of 20. A range over tools whose scores
    # live on different natural scales measures SCALE HETEROGENEITY, not disagreement - `chemotype` is a 2D
    # Tanimoto to known actives and sits near 0.1 for almost everything, while `toxicophore` sits near 1.0,
    # so the range was nearly always wide and the flag nearly always on. A flag that fires on half the pool
    # teaches a reader to ignore the flag that matters, which is the same failure the CNS flags were gated
    # to avoid.
    #
    # A weighted SD is robust to one tool on a different scale and does not grow with the tool count. The
    # cut-offs are MEASURED, not chosen: scripts/23_validate_physics.py samples real candidates and writes
    # the 75th and 90th percentiles here, so adding a tool re-calibrates the flag instead of silently
    # breaking it.
    if len(vals) > 1:
        mu = float((vals * ws).sum() / ws.sum())
        disagreement = float(np.sqrt((ws * (vals - mu) ** 2).sum() / ws.sum()))
    else:
        disagreement = 0.0
    cuts = ACC.get("_adjudication") or {}
    t_partly = float(cuts.get("partly", 0.26)); t_conflict = float(cuts.get("conflict", 0.34))
    dissent = None
    if len(vals) > 1:
        far = int(np.argmax(np.abs(vals - score)))
        dissent = used[far]
    conf = float(np.clip(ws.mean() * (1 - 1.2 * disagreement), 0, 1))
    if nucleus: conf *= (1 - 0.5 * nucleus.get("uncertainty", 0))
    return {"score": round(score, 3), "confidence": round(conf, 3), "n_tools": len(votes),
            "tools_used": used, "disagreement": round(disagreement, 3),
            "dissenting_tool": dissent,
            "spread_cutoffs": {"partly": round(t_partly, 3), "conflict": round(t_conflict, 3),
                               "basis": cuts.get("basis", "defaults - run scripts/23_validate_physics.py")},
            "per_tool": {n: round(v, 3) for v, _, n in votes},
            "agreement": ("tools agree" if disagreement < t_partly else
                          "tools partly disagree" if disagreement < t_conflict else
                          f"tools CONFLICT - {dissent} dissents, a human should look at this"),
            "verdict": ("physically plausible" if score >= 0.6 else
                        "physically borderline" if score >= 0.35 else "physically implausible")}


def run(names: list[str] | None = None, **ctx) -> dict:
    """Run the requested tools and return each verdict separately. Nothing is averaged here."""
    names = names or list(TOOLS)
    out = {}
    for n in names:
        t = TOOLS.get(n)
        if not t: out[n] = {"ok": False, "reason": "unknown tool"}; continue
        try: out[n] = {"label": t["label"], "kind": t["kind"], **t["fn"](**ctx)}
        except Exception as e: out[n] = {"ok": False, "label": t["label"], "reason": f"{type(e).__name__}: {str(e)[:100]}"}
    return out


def catalog():
    return [{k: v for k, v in t.items() if k != "fn"} for t in TOOLS.values()]
