"""Draw the molecule. Server-side, with RDKit, because the structure is the evidence.

Until now a drug was a NAME and a SMILES string on screen. A SMILES string is not a structure to anyone who
is not a cheminformatician, and every physical argument this system makes - the ionisable group that decides
BBB exposure, the reactive-metabolite alert, the shared scaffold behind a chemotype score - is an argument
about a *part of a picture* that was never drawn. So the picture is drawn here, with the part that carries
the argument highlighted.

WHY SERVER-SIDE. RDKit already parses, desalts and neutralises every molecule in this system (chem.py), so
drawing from the same object guarantees the picture matches the number. Doing it in the browser would mean a
second toolkit with its own aromaticity perception and its own idea of what the molecule is - two renderers
that disagree about a tautomer is a bug nobody ever finds.

WHAT IS HERE
  svg_2d()        a 2D depiction, optionally highlighting atoms that matter (ionisable groups, alerts,
                  a shared scaffold)
  molblock_3d()   an ETKDG conformer, MMFF-optimised, as a MOL block for a 3D viewer
  compare()       TWO molecules with their maximum common substructure highlighted in one colour and
                  everything that differs in another - the question "how is this drug different from the
                  one that already works here" answered as a picture rather than a Tanimoto number

HONEST LIMITS, which belong next to any picture this produces
  * A 2D depiction is a DIAGRAM, not a shape. Bond angles and lengths on screen are drawing conventions.
  * A 3D conformer here is ONE low-energy conformer in vacuum from a force field. It is not the bound pose,
    not a crystal structure, and not evidence of how the molecule sits in a protein. Nothing in this module
    docks anything.
  * Molecules with no SMILES - 1,959 of the 2,234 biologics in this graph - cannot be drawn at all, and say
    so rather than rendering blank.
"""
from __future__ import annotations

from .physics import _mol
from .chem import standardize

# Flat ink, matching the workbench palette rather than RDKit's defaults.
SHARED = (0.18, 0.64, 0.56)        # teal   - the common core
DIFFER = (0.89, 0.34, 0.18)        # orange - what differs
MARKED = (0.18, 0.44, 0.66)        # blue   - an explicitly requested substructure


def _prep(smiles, standardise=True):
    m = _mol(smiles)
    if m is None: return None
    return standardize(m) if standardise else m


def _draw(m, size, highlight=None, colours=None, legend="", wedge=True):
    from rdkit.Chem.Draw import rdMolDraw2D
    from rdkit.Chem import rdDepictor
    rdDepictor.SetPreferCoordGen(True)
    d = rdMolDraw2D.MolDraw2DSVG(size[0], size[1])
    o = d.drawOptions()
    o.clearBackground = False          # inherit the page, so it works in both themes
    o.bondLineWidth = 2
    o.minFontSize = 11
    o.addStereoAnnotation = True
    o.explicitMethyl = False
    if legend: o.legendFontSize = 13
    rdMolDraw2D.PrepareAndDrawMolecule(
        d, m, legend=legend,
        highlightAtoms=list(highlight or []),
        highlightAtomColors=colours or {},
        highlightBonds=[])
    d.FinishDrawing()
    return d.GetDrawingText()


def svg_2d(smiles, width=340, height=260, smarts=None, legend="", standardise=True) -> dict:
    """One molecule, drawn. `smarts` highlights a substructure - the group an argument is about.

    Returns a dict rather than a bare string so a caller can never accidentally render an error as a
    picture: `ok: False` with a reason is a real answer, a blank SVG is a hidden one.
    """
    m = _prep(smiles, standardise)
    if m is None:
        return {"ok": False, "reason": "no parseable structure for this drug"}
    hit, colours = [], {}
    if smarts:
        from rdkit import Chem
        q = Chem.MolFromSmarts(smarts)
        if q is not None:
            for match in m.GetSubstructMatches(q):
                for a in match: hit.append(a); colours[a] = MARKED
    return {"ok": True, "svg": _draw(m, (width, height), hit, colours, legend),
            "n_atoms": m.GetNumAtoms(), "highlighted": sorted(set(hit)),
            "limits": "A 2D depiction is a diagram, not a shape - bond angles and lengths on screen are "
                      "drawing conventions."}


def molblock_3d(smiles, seed=0xF00D, optimise=True) -> dict:
    """One low-energy conformer, for a 3D viewer.

    ETKDG for the embedding, MMFF94 for the relaxation. Both are standard and both are *vacuum* methods:
    the result is a plausible shape, not a bound pose.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = _prep(smiles)
    if m is None: return {"ok": False, "reason": "no parseable structure for this drug"}
    mh = Chem.AddHs(m)
    ps = AllChem.ETKDGv3(); ps.randomSeed = seed
    if AllChem.EmbedMolecule(mh, ps) != 0:
        ps.useRandomCoords = True
        if AllChem.EmbedMolecule(mh, ps) != 0:
            return {"ok": False, "reason": "no 3D conformer could be generated for this molecule"}
    converged = None
    if optimise:
        try: converged = AllChem.MMFFOptimizeMolecule(mh, maxIters=400) == 0
        except Exception: converged = None
    return {"ok": True, "molblock": Chem.MolToMolBlock(mh), "n_atoms": mh.GetNumAtoms(),
            "mmff_converged": converged,
            "limits": "ONE low-energy conformer in vacuum, from a force field. Not the bound pose, not a "
                      "crystal structure, and not evidence of how this molecule sits in a protein. "
                      "Nothing here docks anything."}


def compare(smiles_a, smiles_b, width=340, height=260, names=("A", "B")) -> dict:
    """Two molecules, with the shared core and the differences coloured.

    This is the picture behind every chemotype and similarity number in the system. A Tanimoto of 0.42 says
    "somewhat alike" and tells you nothing about HOW; the maximum common substructure says exactly which
    rings and chains the two share, and leaves everything else to be read as the difference.

    Settings were chosen by measuring them on a known analogue pair (atorvastatin vs fluvastatin), not by
    taking the strictest-looking option:

      ringMatchesRingOnly=True   a ring atom only ever matches a ring atom. Without it the search happily
                                 maps a benzene carbon onto a chain carbon and reports a 22-atom "shared
                                 core" no chemist would accept.
      completeRingsOnly=False    partial ring matches ARE allowed. With it forced on, the two statins shared
                                 only 10 atoms - the hydroxy-acid chain - and their related heterocycles
                                 were dropped entirely. Off, they share 15, which is the chemically useful
                                 answer.
      CompareOrderExact          an aromatic bond does not match a single bond.
    """
    from rdkit import Chem
    from rdkit.Chem import rdFMCS
    ma, mb = _prep(smiles_a), _prep(smiles_b)
    if ma is None or mb is None:
        which = names[0] if ma is None else names[1]
        return {"ok": False, "reason": f"no parseable structure for {which}"}
    try:
        res = rdFMCS.FindMCS([ma, mb], timeout=10,
                             ringMatchesRingOnly=True, completeRingsOnly=False,
                             bondCompare=rdFMCS.BondCompare.CompareOrderExact)
    except Exception as e:
        return {"ok": False, "reason": f"MCS failed: {type(e).__name__}"}
    q = Chem.MolFromSmarts(res.smartsString) if res.smartsString else None
    out = {}
    for key, m, nm in (("a", ma, names[0]), ("b", mb, names[1])):
        match = m.GetSubstructMatch(q) if q is not None else ()
        shared = set(match)
        colours = {i: (SHARED if i in shared else DIFFER) for i in range(m.GetNumAtoms())}
        out[key] = {"name": nm, "svg": _draw(m, (width, height), list(range(m.GetNumAtoms())), colours),
                    "n_atoms": m.GetNumAtoms(), "n_shared": len(shared),
                    "fraction_shared": round(len(shared) / max(m.GetNumAtoms(), 1), 3)}
    from rdkit.Chem import rdMolDescriptors as rdm
    tan = None
    try:
        from rdkit.Chem import rdFingerprintGenerator
        g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        from rdkit import DataStructs
        tan = round(float(DataStructs.TanimotoSimilarity(g.GetFingerprint(ma), g.GetFingerprint(mb))), 3)
    except Exception: pass
    return {"ok": True, **out, "mcs_smarts": res.smartsString or None,
            "mcs_atoms": int(res.numAtoms), "mcs_bonds": int(res.numBonds),
            "tanimoto_ecfp4": tan,
            "legend": {"shared": "the maximum common substructure - what these two molecules have in common",
                       "differs": "everything else - what makes them different"},
            "limits": "A shared 2D core predicts a shared TARGET far better than a shared INDICATION, and "
                      "says nothing about stereochemistry: thalidomide's two enantiomers share 100% of this "
                      "core and one is a sedative while the other is a teratogen."}
