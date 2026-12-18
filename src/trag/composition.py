"""What a drug is MADE OF: parent molecule vs salt/formulation, formula, structure, key groups, targets.

Questions like "which compound does Montelukast contain as the lead molecule?" ask for the ACTIVE MOIETY - the
parent molecule a marketed form is built on - not for a target list. The graph stores forms as separate nodes
("MONTELUKAST" CHEMBL787 and "MONTELUKAST SODIUM" CHEMBL1200681), so the answer is a computation over the
structures, done here with RDKit on the graph's own SMILES, never from model memory:

  1. desalt: keep the largest organic fragment; whatever else is present is the counter-ion (Na+, Ca2+, HCl ...)
  2. neutralise it - charge state belongs to the formulation, not to the molecule (same rule as chem.standardize)
  3. group every form by the connectivity layer of its InChIKey (first 14 characters): same skeleton = one parent
  4. name the functional groups that define the chemotype, from SMARTS - each one is reported with the SMARTS
     that matched, so the claim is checkable

It does NOT say which part of the molecule is "the pharmacophore" beyond named groups, and it makes no claim about
binding. Formulation excipients are not in the graph at all and are not invented.
"""
from __future__ import annotations
import re

# name -> SMARTS. Deliberately a short, conventional list; extending it is one line.
GROUPS = {
    "carboxylic acid": "[CX3](=O)[OX2H1,OX1-]", "tertiary alcohol": "[CX4;H0]([#6])([#6])([#6])[OX2H]",
    "thioether": "[#6][SX2][#6]", "quinoline": "c1ccc2ncccc2c1", "cyclopropane": "C1CC1",
    "styryl (aryl-vinyl-aryl)": "c/C=C/c", "primary amine": "[NX3;H2][CX4]", "secondary amine": "[NX3;H1]([CX4])[CX4]",
    "tertiary amine": "[NX3;H0]([CX4])([CX4])[CX4]", "amide": "[NX3][CX3](=O)", "sulfonamide": "S(=O)(=O)N",
    "ester": "[CX3](=O)[OX2][#6]", "phenol": "c[OH]", "halogen on aromatic ring": "c[F,Cl,Br,I]",
    "nitrile": "C#N", "guanidine": "NC(=N)N", "imidazole": "c1cnc[nH]1", "indole": "c1ccc2[nH]ccc2c1",
    "piperidine": "C1CCNCC1", "piperazine": "N1CCNCC1", "benzimidazole": "c1ccc2[nH]cnc2c1",
    "steroid nucleus": "C1CCC2C(C1)CCC1C2CCC2CCCC12", "beta-lactam": "O=C1CCN1", "sulfonylurea": "S(=O)(=O)NC(=O)N",
}


def _rd():
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors
    from rdkit.Chem.Scaffolds import MurckoScaffold
    return Chem, Descriptors, rdMolDescriptors, MurckoScaffold


def analyse(smiles: str) -> dict | None:
    Chem, Desc, rdd, Murcko = _rd()
    from repurpose.chem import standardize
    from repurpose.physics import _mol
    m = _mol(smiles) if smiles else None
    if m is None: return None
    frags = Chem.GetMolFrags(m, asMols=True)
    parent = standardize(m)
    if parent is None: return None
    heavy = lambda f: f.GetNumHeavyAtoms()
    big = max(frags, key=heavy)
    counter = []
    psmi = Chem.MolToSmiles(parent)
    for f in frags:
        if f is big: continue
        fs = standardize(f)
        if fs is not None and Chem.MolToSmiles(fs) == psmi: continue      # a second copy of the parent (Ca2+ salts hold two)
        counter.append(Chem.MolToSmiles(f))
    groups = []
    for name, sm in GROUPS.items():
        q = Chem.MolFromSmarts(sm)
        if q is not None and parent.HasSubstructMatch(q):
            groups.append({"group": name, "smarts": sm, "count": len(parent.GetSubstructMatches(q))})
    try: scaf = Chem.MolToSmiles(Murcko.GetScaffoldForMol(parent))
    except Exception: scaf = ""
    return {"parent_smiles": Chem.MolToSmiles(parent), "parent_formula": rdd.CalcMolFormula(parent),
            "parent_mw": round(Desc.MolWt(parent), 2), "counter_ions": sorted(set(counter)),
            "is_salt": bool(counter), "groups": groups, "scaffold": scaf,
            "rings": rdd.CalcNumRings(parent), "stereocentres": len(Chem.FindMolChiralCenters(parent, includeUnassigned=True)),
            "inchikey_block": __import__("rdkit.Chem.inchi", fromlist=["x"]).MolToInchiKey(parent).split("-")[0]}


def compose(rows: list[dict], graph=None) -> dict:
    """rows from the drug_composition template -> {'parents': [...], 'forms': [...]}"""
    forms = []
    for r in rows:
        a = analyse(r.get("smiles") or "")
        forms.append({"id": r.get("id"), "name": r.get("name"), "formula_graph": r.get("formula"),
                      "mw_graph": r.get("mw"), "trade_names": r.get("trade") or [], "cas": r.get("cas"),
                      "type": r.get("dtype"), "targets": r.get("targets") or [], "approved": r.get("approved"),
                      "year": r.get("year"), "analysis": a})
    parents: dict[str, dict] = {}
    for f in forms:
        a = f["analysis"]
        if not a: continue
        p = parents.setdefault(a["inchikey_block"], {"parent_smiles": a["parent_smiles"], "parent_formula": a["parent_formula"],
                                                    "parent_mw": a["parent_mw"], "groups": a["groups"], "scaffold": a["scaffold"],
                                                    "stereocentres": a["stereocentres"], "rings": a["rings"], "forms": []})
        p["forms"].append({"id": f["id"], "name": f["name"], "counter_ions": a["counter_ions"]})
    # other graph nodes that are the SAME skeleton (other salts, hydrates, labelled forms)
    if graph is not None and parents:
        try:
            rel = graph.run("MATCH (o:Drug) WHERE o.inchi_key IS NOT NULL AND substring(o.inchi_key,0,14) IN $b "
                            "RETURN substring(o.inchi_key,0,14) AS b, o.id AS id, o.name AS name LIMIT 60", {"b": list(parents)})
            for r in rel:
                p = parents.get(r["b"])
                if p and all(x["id"] != r["id"] for x in p["forms"]):
                    p["forms"].append({"id": r["id"], "name": r["name"], "counter_ions": None})
        except Exception:
            pass
    return {"parents": list(parents.values()), "forms": forms}


def describe(c: dict) -> list[str]:
    """Plain sentences, every one derived from the structure."""
    out = []
    for p in c["parents"]:
        names = [f["name"] for f in p["forms"]]
        salts = [f for f in p["forms"] if f.get("counter_ions")]
        parent_name = min(names, key=len) if names else "the parent"
        s = f"The lead (parent) molecule is {parent_name.title()}, {p['parent_formula']}, molecular weight {p['parent_mw']}"
        out.append(s + ".")
        if salts:
            for f in salts:
                out.append(f"{f['name'].title()} is the same molecule supplied as a salt: parent + counter-ion "
                           f"{', '.join(f['counter_ions'])}. The counter-ion is formulation, not the active part.")
        if p["groups"]:
            out.append("Defining groups: " + ", ".join(f"{g['group']}" + (f" x{g['count']}" if g['count'] > 1 else "") for g in p["groups"]) + ".")
        if p["scaffold"]:
            out.append(f"Ring scaffold (Murcko): {p['scaffold']}; {p['rings']} ring(s), {p['stereocentres']} stereocentre(s).")
    return out
