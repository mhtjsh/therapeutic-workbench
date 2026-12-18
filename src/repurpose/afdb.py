"""AlphaFold Database (EMBL-EBI) structure + confidence for a target protein, joined to curated contact residues.

Source: https://alphafold.ebi.ac.uk/api/prediction/<UniProt accession> (free, no key, DeepMind/EMBL-EBI).

What this adds and what it does not:
  * a predicted 3D model of the target and its per-residue confidence (pLDDT, 0-100)
  * for every ligand with CURATED contact residues (proteins.binding_sites), the mean pLDDT over exactly those
    residues - "is the part of the protein a curator says binds this ligand confidently modelled?"
It is NOT docking, NOT a binding pose, NOT a pocket detector. pLDDT is the model's confidence in the backbone
placement, not in any ligand interaction; a disordered region (pLDDT < 50) is a region the model cannot place,
and a binding claim resting on it should be read with that in mind. Bands follow EMBL-EBI: >90 very high,
70-90 confident, 50-70 low, <50 very low.
"""
from __future__ import annotations
import json, os, urllib.request

API = "https://alphafold.ebi.ac.uk/api/prediction/"
DIR = "cache/afdb"


def _get(url, path):
    if os.path.exists(path): return open(path, "rb").read()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "therapeutic-workbench"})
    b = urllib.request.urlopen(req, timeout=40).read(); open(path, "wb").write(b); return b


def band(p):
    return "very high" if p > 90 else "confident" if p > 70 else "low" if p > 50 else "very low"


def structure(acc: str, sites: dict | None = None) -> dict:
    try:
        meta = json.loads(_get(API + acc, f"{DIR}/{acc}.json"))[0]
    except Exception as e:
        return {"ok": False, "accession": acc, "reason": f"AlphaFold DB has no entry or was unreachable ({type(e).__name__})"}
    out = {"ok": True, "accession": acc, "entry": meta["entryId"], "version": meta.get("latestVersion"),
           "mean_plddt": float(meta["globalMetricValue"]), "pdb_url": meta["pdbUrl"], "cif_url": meta["cifUrl"],
           "pae_image": meta.get("paeImageUrl"), "length": int(meta["sequenceEnd"]),
           "fractions": {"very_high": meta["fractionPlddtVeryHigh"], "confident": meta["fractionPlddtConfident"],
                         "low": meta["fractionPlddtLow"], "very_low": meta["fractionPlddtVeryLow"]},
           "tool": meta.get("toolUsed"), "source": "AlphaFold Protein Structure Database (EMBL-EBI / Google DeepMind)"}
    if sites and sites.get("ok"):
        try:
            conf = json.loads(_get(meta["plddtDocUrl"], f"{DIR}/{acc}.conf.json"))
            pl = dict(zip(conf["residueNumber"], conf["confidenceScore"]))
            rows = []
            for lg in sites["ligands"]:
                v = [pl[r] for r in lg["residues"] if r in pl]
                if v: rows.append({"ligand": lg["ligand"], "n_residues": len(v), "mean_plddt": round(sum(v) / len(v), 1),
                                   "min_plddt": round(min(v), 1), "band": band(sum(v) / len(v)), "evidence": lg["best_evidence"]})
            out["contact_residue_confidence"] = rows
        except Exception as e:
            out["contact_residue_confidence_error"] = f"{type(e).__name__}"
    out["limits"] = ("A predicted monomer from sequence. pLDDT is confidence in backbone placement, not in a ligand "
                     "interaction. No docking, pocket detection or binding pose is implied.")
    return out
