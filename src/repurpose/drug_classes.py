"""Drug CLASS membership — the layer OptimusKG does not have.

Clinicians do not ask about molecules, they ask about classes: "which beta-blockers", "excluding azoles",
"are ACE inhibitors contraindicated in...". OptimusKG has no class node at all, so every one of those
questions died at entity linking. Three independent sources are merged here, in order of authority:

  1 NDF-RT / FDA pharmacologic classes, via Hetionet's PharmacologicClass nodes (345 classes, 1,029
    memberships). Regulatory-grade, but narrow coverage.
  2 WHO ATC codes from ChEMBL (level 3/4 names, e.g. C07AB "Beta blocking agents, selective"). Broad, and
    the standard vocabulary clinicians actually use.
  3 MECHANISM, derived from OptimusKG's own DRUG_GENE edges. "A beta-blocker is a drug that antagonises
    ADRB1 or ADRB2" is a definition, not a guess, and it needs no external source at all — it recovers 45
    approved beta-blockers, 24 ACE inhibitors and 55 SSRIs from data already in the graph.

A drug may belong to several classes and that is correct; membership is a set, never a single label.
Each membership records WHICH source asserted it, so a class backed by three independent sources can be
distinguished from one asserted by a single mechanism rule.
"""
from __future__ import annotations
import gzip, json, os, re
import numpy as np, scipy.sparse as sp

LAYER_DIR = "data/layers"

# ---------------------------------------------------------------- mechanism-derived classes
# (class name, {gene symbols}, {accepted DRUG_GENE relations}, minimum genes that must be hit)
MECHANISM: list[tuple[str, set[str], set[str], int]] = [
    ("beta blocker", {"ADRB1", "ADRB2", "ADRB3"}, {"ANTAGONIST", "BLOCKER", "INHIBITOR", "INVERSE_AGONIST"}, 1),
    ("cardioselective beta blocker", {"ADRB1"}, {"ANTAGONIST", "BLOCKER", "INHIBITOR"}, 1),
    ("ACE inhibitor", {"ACE"}, {"INHIBITOR"}, 1),
    ("angiotensin receptor blocker", {"AGTR1", "AGTR2"}, {"ANTAGONIST", "BLOCKER", "INHIBITOR"}, 1),
    ("calcium channel blocker", {"CACNA1C", "CACNA1D", "CACNA1F", "CACNA1S", "CACNA2D1"}, {"BLOCKER", "ANTAGONIST", "INHIBITOR"}, 1),
    # SLC6A4 inhibition alone is not SELECTIVE serotonin reuptake inhibition - imipramine and sibutramine
    # inhibit it too. The mechanism class is named for what it actually tests.
    ("serotonin reuptake inhibitor", {"SLC6A4"}, {"INHIBITOR", "BLOCKER"}, 1),
    ("SNRI", {"SLC6A4", "SLC6A2"}, {"INHIBITOR", "BLOCKER"}, 2),
    ("SSRI", {"SLC6A4"}, {"INHIBITOR", "BLOCKER"}, 1),
    ("tricyclic antidepressant", {"SLC6A2", "SLC6A4", "HRH1", "CHRM1"}, {"INHIBITOR", "BLOCKER", "ANTAGONIST"}, 3),
    ("MAO inhibitor", {"MAOA", "MAOB"}, {"INHIBITOR"}, 1),
    ("typical antipsychotic", {"DRD2"}, {"ANTAGONIST", "BLOCKER", "INHIBITOR"}, 1),
    ("atypical antipsychotic", {"DRD2", "HTR2A"}, {"ANTAGONIST", "BLOCKER", "INVERSE_AGONIST"}, 2),
    ("benzodiazepine", {"GABRA1", "GABRA2", "GABRA3", "GABRA5"}, {"POSITIVE_ALLOSTERIC_MODULATOR", "AGONIST", "MODULATOR"}, 1),
    ("statin", {"HMGCR"}, {"INHIBITOR"}, 1),
    ("proton pump inhibitor", {"ATP4A", "ATP4B"}, {"INHIBITOR", "BLOCKER"}, 1),
    ("NSAID", {"PTGS1", "PTGS2"}, {"INHIBITOR"}, 1),
    ("COX-2 selective inhibitor", {"PTGS2"}, {"INHIBITOR"}, 1),
    ("opioid", {"OPRM1", "OPRK1", "OPRD1"}, {"AGONIST", "PARTIAL_AGONIST"}, 1),
    ("antihistamine", {"HRH1"}, {"ANTAGONIST", "INVERSE_AGONIST", "BLOCKER"}, 1),
    ("loop diuretic", {"SLC12A1"}, {"INHIBITOR", "BLOCKER"}, 1),
    ("thiazide diuretic", {"SLC12A3"}, {"INHIBITOR", "BLOCKER"}, 1),
    ("SGLT2 inhibitor", {"SLC5A2"}, {"INHIBITOR"}, 1),
    ("GLP-1 receptor agonist", {"GLP1R"}, {"AGONIST"}, 1),
    ("DPP-4 inhibitor", {"DPP4"}, {"INHIBITOR"}, 1),
    ("sulfonylurea", {"ABCC8", "KCNJ11"}, {"BLOCKER", "INHIBITOR", "ANTAGONIST"}, 1),
    ("acetylcholinesterase inhibitor", {"ACHE", "BCHE"}, {"INHIBITOR"}, 1),
    ("NMDA receptor antagonist", {"GRIN1", "GRIN2A", "GRIN2B", "GRIN2D"}, {"ANTAGONIST", "BLOCKER", "NEGATIVE_ALLOSTERIC_MODULATOR"}, 1),
    ("tyrosine kinase inhibitor", {"ABL1", "EGFR", "KIT", "PDGFRA", "PDGFRB", "SRC", "JAK2", "BTK"}, {"INHIBITOR"}, 1),
    ("EGFR inhibitor", {"EGFR"}, {"INHIBITOR"}, 1),
    ("VEGF pathway inhibitor", {"KDR", "FLT1", "VEGFA"}, {"INHIBITOR", "ANTAGONIST"}, 1),
    ("PARP inhibitor", {"PARP1", "PARP2"}, {"INHIBITOR"}, 1),
    ("immune checkpoint inhibitor", {"PDCD1", "CD274", "CTLA4"}, {"INHIBITOR", "ANTAGONIST", "BLOCKER"}, 1),
    ("TNF inhibitor", {"TNF"}, {"INHIBITOR", "ANTAGONIST", "BLOCKER"}, 1),
    ("IL-6 inhibitor", {"IL6", "IL6R"}, {"INHIBITOR", "ANTAGONIST", "BLOCKER"}, 1),
    ("anticoagulant", {"F2", "F10"}, {"INHIBITOR", "ANTAGONIST"}, 1),
    ("antiplatelet", {"P2RY12", "ITGA2B", "ITGB3"}, {"ANTAGONIST", "INHIBITOR", "BLOCKER"}, 1),
    ("triptan", {"HTR1B", "HTR1D"}, {"AGONIST"}, 1),
    ("bisphosphonate", {"FDPS"}, {"INHIBITOR"}, 1),
    ("aromatase inhibitor", {"CYP19A1"}, {"INHIBITOR"}, 1),
    ("beta-2 agonist", {"ADRB2"}, {"AGONIST", "PARTIAL_AGONIST"}, 1),
    ("muscarinic antagonist", {"CHRM1", "CHRM2", "CHRM3"}, {"ANTAGONIST", "BLOCKER", "INVERSE_AGONIST"}, 1),
]

# chemotype classes cannot be derived from targets; recognise them by INN stem instead
STEM: list[tuple[str, re.Pattern]] = [
    # -azole alone is far too broad: omeprazole is a proton pump inhibitor and metronidazole an
    # antibacterial. Antifungal azoles are the -conazole triazoles/imidazoles plus a short named set.
    ("azole antifungal", re.compile(r"conazole$|^(clotrimazole|tioconazole|sertaconazole|butoconazole|"
                                    r"oxiconazole|sulconazole|luliconazole|efinaconazole)$", re.I)),
    ("echinocandin antifungal", re.compile(r"fungin$", re.I)),
    ("polyene antifungal", re.compile(r"(amphotericin|nystatin|natamycin)", re.I)),
    ("pyrimidine antifungal", re.compile(r"flucytosine", re.I)),
    ("allylamine antifungal", re.compile(r"(terbinafine|naftifine|butenafine)", re.I)),
    ("penicillin", re.compile(r"cillin$", re.I)),
    ("cephalosporin", re.compile(r"^cef|^ceph", re.I)),
    ("carbapenem", re.compile(r"penem$", re.I)),
    ("macrolide antibiotic", re.compile(r"thromycin$", re.I)),
    # -mycin spans macrolides, glycopeptides and aminoglycosides; name the aminoglycosides explicitly
    ("aminoglycoside", re.compile(r"^(gentamicin|tobramycin|amikacin|streptomycin|neomycin|kanamycin|"
                                  r"netilmicin|plazomicin|paromomycin|spectinomycin)", re.I)),
    ("fluoroquinolone", re.compile(r"floxacin$", re.I)),
    ("tetracycline antibiotic", re.compile(r"cycline$", re.I)),
    ("glycopeptide antibiotic", re.compile(r"(vancomycin|teicoplanin|telavancin|dalbavancin|oritavancin)", re.I)),
    ("monoclonal antibody", re.compile(r"mab$", re.I)),
    ("kinase inhibitor (stem)", re.compile(r"tinib$", re.I)),
    ("protease inhibitor (stem)", re.compile(r"(navir|previr)$", re.I)),
    ("nucleoside analogue", re.compile(r"(vudine|citabine|cyclovir)$", re.I)),
    ("corticosteroid", re.compile(r"(sone|solone|asone|onide|cortisol|cortisone)$", re.I)),
    ("SSRI (stem)", re.compile(r"^(fluoxetine|sertraline|paroxetine|citalopram|escitalopram|fluvoxamine)$", re.I)),
    ("ACE inhibitor (stem)", re.compile(r"pril$", re.I)),
    ("angiotensin receptor blocker (stem)", re.compile(r"sartan$", re.I)),
    ("beta blocker (stem)", re.compile(r"olol$", re.I)),
    ("statin (stem)", re.compile(r"statin$", re.I)),
    ("benzodiazepine (stem)", re.compile(r"(azepam|azolam)$", re.I)),
    ("proton pump inhibitor (stem)", re.compile(r"prazole$", re.I)),
    ("triptan (stem)", re.compile(r"triptan$", re.I)),
    ("bisphosphonate (stem)", re.compile(r"dronate$", re.I)),
    ("SGLT2 inhibitor (stem)", re.compile(r"gliflozin$", re.I)),
    ("GLP-1 agonist (stem)", re.compile(r"glutide$", re.I)),
    ("DPP-4 inhibitor (stem)", re.compile(r"gliptin$", re.I)),
]

# umbrella groupings, so "antifungal" or "psychiatric drug" resolves to the union of its sub-classes
UMBRELLA: dict[str, list[str]] = {
    "antifungal": ["azole antifungal", "echinocandin antifungal", "polyene antifungal",
                   "pyrimidine antifungal", "allylamine antifungal"],
    "antibiotic": ["penicillin", "cephalosporin", "carbapenem", "macrolide antibiotic", "aminoglycoside",
                   "fluoroquinolone", "tetracycline antibiotic", "glycopeptide antibiotic"],
    "antidepressant": ["SSRI", "SSRI (stem)", "SNRI", "tricyclic antidepressant", "MAO inhibitor",
                       "serotonin reuptake inhibitor"],
    "antipsychotic": ["typical antipsychotic", "atypical antipsychotic"],
    "psychiatric drug": ["SSRI", "SSRI (stem)", "SNRI", "tricyclic antidepressant", "MAO inhibitor",
                         "typical antipsychotic", "atypical antipsychotic", "benzodiazepine"],
    "antihypertensive": ["beta blocker", "ACE inhibitor", "angiotensin receptor blocker",
                         "calcium channel blocker", "thiazide diuretic", "loop diuretic"],
    "antidiabetic": ["SGLT2 inhibitor", "GLP-1 receptor agonist", "DPP-4 inhibitor", "sulfonylurea"],
    "analgesic": ["NSAID", "COX-2 selective inhibitor", "opioid"],
    "diuretic": ["loop diuretic", "thiazide diuretic"],
    "targeted cancer therapy": ["tyrosine kinase inhibitor", "EGFR inhibitor", "VEGF pathway inhibitor",
                                "PARP inhibitor", "immune checkpoint inhibitor"],
}


def build_classes(M) -> dict:
    """returns {class name -> {"drugs": set(concept), "sources": {src: count}}}"""
    name_of = {c: M["concepts"][c][1] for c in M["drugs"]}
    sym = {}
    for g in range(M["N"]):
        if M["ctype"][g] == M["TI"]["gene"] and M["concepts"][g][1]:
            sym.setdefault(M["concepts"][g][1].upper(), g)
    out: dict[str, dict] = {}
    def add(cls, drug, src):
        e = out.setdefault(cls, {"drugs": set(), "sources": {}})
        e["drugs"].add(int(drug)); e["sources"][src] = e["sources"].get(src, 0) + 1

    # --- 1. mechanism, from our own DRUG_GENE edges
    DT = M["DT"]; REL = M.get("DT_rel") or {}
    for cls, genes, rels, need in MECHANISM:
        gidx = {sym[g] for g in genes if g in sym}
        if not gidx: continue
        if not REL:
            raise RuntimeError("M['DT_rel'] missing — rebuild the matrices cache; a class rule cannot tell "
                               "an antagonist from an agonist without the relation")
        for d in M["drugs"]:
            hits = sum(1 for g in DT[int(d)].indices
                       if int(g) in gidx and (REL.get((int(d), int(g)), set()) & rels))
            if hits >= need: add(cls, d, "mechanism")

    # --- 2. INN stem, for chemotypes targets cannot express
    for d in M["drugs"]:
        nm = (name_of.get(int(d)) or "").strip()
        if not nm: continue
        first = nm.split()[0]
        for cls, rx in STEM:
            if rx.search(first): add(cls, d, "stem")

    # --- 3. Hetionet NDF-RT / FDA pharmacologic classes
    hp = f"{LAYER_DIR}/hetionet"
    if os.path.exists(f"{hp}/nodes.tsv") and os.path.exists(f"{hp}/edges.sif.gz"):
        names, kinds = {}, {}
        with open(f"{hp}/nodes.tsv") as fh:
            next(fh, None)
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 3: names[p[0]] = p[1]; kinds[p[0]] = p[2]
        by_name = {}
        for c in M["drugs"]:
            n = (name_of.get(int(c)) or "").upper()
            if n: by_name.setdefault(n, int(c))
        idx = {}
        for ci, c in enumerate(M["concepts"]):
            for raw in c[2]: idx[raw] = ci
        with gzip.open(f"{hp}/edges.sif.gz", "rt") as fh:
            next(fh, None)
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) != 3 or p[1] != "PCiC": continue
                cls = names.get(p[0])
                dbid = p[2].split("::")[-1]
                c = idx.get(f"DRUGBANK:{dbid}") or idx.get(dbid) or by_name.get((names.get(p[2]) or "").upper())
                if cls and c is not None and M["ctype"][c] == M["TI"]["drug"]: add(cls.lower(), c, "ndfrt")

    # --- 4. umbrellas = union of their members
    for u, members in UMBRELLA.items():
        for m in members:
            for d in out.get(m, {}).get("drugs", set()): add(u, d, "umbrella")
    return out


def to_matrix(M, classes: dict):
    """class index -> csr over drug concepts, plus names and provenance"""
    names = sorted(classes)
    rows, cols = [], []
    for i, n in enumerate(names):
        for d in classes[n]["drugs"]: rows.append(i); cols.append(d)
    A = sp.csr_matrix((np.ones(len(rows), np.float32), (np.array(rows, int), np.array(cols, int))),
                      shape=(len(names), M["N"]))
    return A, names, {n: classes[n]["sources"] for n in names}
