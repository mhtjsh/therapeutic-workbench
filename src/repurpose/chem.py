"""Chemical structure as a first-class evidence surface, not just a check on something the graph chose.

Until now SMILES entered this system in exactly one place: physics.py's `chemotype` tool, which scores a
candidate the GRAPH had already nominated against the drugs already used for the disease. Structure could
confirm a hypothesis; it could never propose one.

This module makes the molecule a retrieval surface of its own - the chemical counterpart of what the
`structure` tool does with AlphaFold and the PDB for proteins. It exists because of a measured result:
on the repoDB T2 set (approved vs failed among pairs OptimusKG already calls indications) every
graph-proximity channel scores chance, and the physics screen - descriptors, ionisation, chemotype, no graph
anywhere in it - is the ONLY independent signal above it, at AUROC 0.563. Molecular structure is where the
remaining information lives, so it gets promoted.

WHAT IS HERE
  resolve()     one entry point for every notation the graph actually carries: canonical SMILES, InChI,
                InChIKey, DrugBank accession, ChEMBL id, UNII, CAS, or a concept index. Salt-stripped through
                physics._desalt, because `donepezil` and `donepezil hydrochloride` are the same molecule and
                once gave opposite CNS verdicts in this codebase.
  FingerprintBank  FOUR representations, not one: Morgan/ECFP4 (what chemotype uses), MACCS structural keys,
                the RDKit topological path fingerprint, and the Bemis-Murcko scaffold. They disagree, and the
                disagreement is reported rather than averaged - four methods agreeing is corroboration, one
                method asserting four times is one method.
  similar_to()  nearest molecules to a drug, with their indications: walk from molecule to disease.
  reference_similarity()  vector over the whole drug pool against a reference set - the channel primitive.

HONEST LIMITS, to be printed wherever a number from here is shown
  * 2D fingerprint similarity predicts a shared TARGET far better than it predicts a shared INDICATION. Two
    molecules can hit the same receptor to opposite effect; salbutamol and propranolol both "touch" ADRB2.
  * It is blind to biologics. 1,959 of the 2,234 biologic drugs in this graph have no SMILES at all, and a
    structural score must never be reported for them - physics.py's `checkable: False` contract is reused
    here verbatim, because silence next to adalimumab reads as a negative verdict rather than a missing
    instrument.
  * Coverage: 10,112 of 14,920 named drugs (67.8%) carry a SMILES. Everything below is over that subset and
    says so.
"""
from __future__ import annotations
import os, pickle
import numpy as np

from .physics import _mol, _desalt

CACHE = "cache/fingerprints.pkl"

_UNCHARGER = None


def standardize(m):
    """Largest organic fragment, then neutralised. Returns None if nothing survives.

    Desalting alone is not enough for a FINGERPRINT. The graph stores `omeprazole` as the neutral acid and
    `omeprazole sodium` as the deprotonated anion plus Na+; strip the sodium and the two still differ by one
    proton, which ECFP4 reads as a different atom environment - they scored 0.638 before this, and
    atorvastatin vs atorvastatin calcium 0.871, when both pairs are one molecule. Charge state is a property
    of the formulation, not of the chemotype, so it is normalised away HERE and only here: physics.py keeps
    its own ionisation model, where the charge at pH 7.4 is the whole point.
    """
    global _UNCHARGER
    if m is None: return None
    m, _ = _desalt(m)
    if m is None: return None
    try:
        from rdkit.Chem.MolStandardize import rdMolStandardize
        if _UNCHARGER is None: _UNCHARGER = rdMolStandardize.Uncharger()
        n = _UNCHARGER.uncharge(m)
        if n is not None and n.GetNumAtoms(): m = n
    except Exception:
        pass                                   # an old RDKit without the standardizer still desalts
    return m if m.GetNumAtoms() else None

# Each entry: (nbits, builder). Four representations with genuinely different inductive biases - circular
# substructure, curated structural keys, topological paths, and ring-system identity.
FP_KINDS = ("morgan", "maccs", "rdkit", "scaffold")


def _fp_builders():
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold
    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rdk = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048)
    def b_morgan(m): return morgan.GetFingerprintAsNumPy(m)
    def b_maccs(m):  return np.frombuffer(MACCSkeys.GenMACCSKeys(m).ToBitString().encode(), "u1") - ord("0")
    def b_rdkit(m):  return rdk.GetFingerprintAsNumPy(m)
    def b_scaffold(m):
        s = MurckoScaffold.GetScaffoldForMol(m)
        return morgan.GetFingerprintAsNumPy(s) if s is not None and s.GetNumAtoms() else np.zeros(2048, "u1")
    return {"morgan": b_morgan, "maccs": b_maccs, "rdkit": b_rdkit, "scaffold": b_scaffold}


def _pack(bits: np.ndarray) -> np.ndarray:
    """bit vector -> uint64 words, so Tanimoto over 10k molecules is numpy popcounts rather than RDKit calls."""
    n = int(np.ceil(len(bits) / 64) * 64)          # pad to whole 64-bit words; MACCS is 167 bits
    b = np.zeros(n, np.uint8); b[: len(bits)] = (np.asarray(bits) != 0).astype(np.uint8)
    return np.packbits(b, bitorder="little").view(np.uint64)


def _tanimoto(q: np.ndarray, Mx: np.ndarray) -> np.ndarray:
    """one packed fingerprint against a packed matrix. |A&B| / (|A| + |B| - |A&B|)."""
    inter = np.bitwise_count(q & Mx).sum(1).astype(np.float32)
    a = float(np.bitwise_count(q).sum()); b = np.bitwise_count(Mx).sum(1).astype(np.float32)
    den = a + b - inter
    return np.where(den > 0, inter / np.maximum(den, 1e-9), 0.0).astype(np.float32)


# ------------------------------------------------------------------ notation resolution
def _norm_inchikey(k: str) -> str:
    return k.strip().upper()


class ChemBank:
    """Packed fingerprints for every drug concept that has a structure, plus notation lookup.

    Built once and cached. The cache is keyed by nothing clever on purpose: delete cache/fingerprints.pkl to
    rebuild it, the same contract cache/matrices.pkl has.
    """

    def __init__(self, M, cache=CACHE, verbose=True):
        self.M = M
        self.drugs_all = np.asarray(M["drugs"])
        if os.path.exists(cache):
            d = pickle.load(open(cache, "rb"))
        else:
            d = self._build(verbose=verbose)
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            pickle.dump(d, open(cache, "wb"))
        self.idx = d["idx"]                       # concept index -> row in the fingerprint matrices
        self.rows = d["rows"]                     # row -> concept index
        self.fp = d["fp"]                         # kind -> packed uint64 matrix (n_rows, words)
        self.inchikey = d["inchikey"]             # row -> InChIKey
        self.by_key = d["by_key"]                 # InChIKey and its 14-char connectivity block -> concept
        self.by_ident = d["by_ident"]             # DrugBank / ChEMBL / UNII / CAS / InChI -> concept

    # -------------------------------------------------------------- build
    def _build(self, verbose=True):
        import polars as pl
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        M = self.M
        cof = M["concept_of_id"]
        smiles = M["drug_smiles"]
        builders = _fp_builders()

        # every other notation the drug nodes carry, so a lookup never has to fall back on a name
        by_ident: dict[str, int] = {}
        dp = pl.read_parquet("data/optimuskg/nodes/drug.parquet", columns=["id", "properties"])
        pr = dp["properties"]
        for id_, inchi, key, unii, cas, srcs in zip(
                dp["id"], pr.struct.field("inchi"), pr.struct.field("inchi_key"),
                pr.struct.field("unique_ingredient_identifier"),
                pr.struct.field("chemical_abstracts_service_number"), pr.struct.field("source_ids")):
            ci = cof.get(id_)
            if ci is None: continue
            by_ident.setdefault(str(id_).upper(), ci)
            for v in (inchi, key, unii, cas):
                if v: by_ident.setdefault(str(v).strip().upper(), ci)
            if srcs is not None:
                for s in srcs:
                    s = str(s).strip().upper()
                    if s: by_ident.setdefault(s, ci)

        rows, idx, keys = [], {}, []
        packed = {k: [] for k in FP_KINDS}
        bad = 0
        for ci in self.drugs_all:
            sm = smiles.get(int(ci))
            if not sm: continue
            m = _mol(sm)
            if m is None: bad += 1; continue
            m = standardize(m)                   # desalt AND neutralise: see standardize() for why both
            if m is None: bad += 1; continue
            try:
                fps = {k: _pack(b(m)) for k, b in builders.items()}
                ik = Chem.MolToInchiKey(m) or ""
            except Exception:
                bad += 1; continue
            idx[int(ci)] = len(rows); rows.append(int(ci)); keys.append(ik)
            for k in FP_KINDS: packed[k].append(fps[k])
        by_key: dict[str, int] = {}
        for ci, ik in zip(rows, keys):
            if not ik: continue
            by_key.setdefault(_norm_inchikey(ik), ci)
            by_key.setdefault(_norm_inchikey(ik).split("-")[0], ci)   # connectivity block: same skeleton
        if verbose:
            print(f"chem: {len(rows)} drug structures fingerprinted "
                  f"({len(rows)/max(len(self.drugs_all),1):.1%} of the pool), {bad} unparseable")
        return {"idx": idx, "rows": np.asarray(rows), "inchikey": keys,
                "fp": {k: np.vstack(v) for k, v in packed.items()},
                "by_key": by_key, "by_ident": by_ident}

    # -------------------------------------------------------------- resolution
    def resolve(self, ident) -> int | None:
        """Any notation -> concept index. Identifiers only; no name matching, ever.

        Accepts a concept index, a DrugBank / ChEMBL / UNII / CAS id, an InChI, an InChIKey (full or the
        14-character connectivity block, which is the right key for "same scaffold, different salt or
        stereochemistry"), or a SMILES string.
        """
        if isinstance(ident, (int, np.integer)):
            return int(ident) if int(ident) in self.idx else None
        s = str(ident).strip()
        if not s: return None
        u = s.upper()
        if u in self.by_ident: return self.by_ident[u]
        if u in self.by_key: return self.by_key[u]
        if "-" in u and len(u.split("-")[0]) == 14 and u.split("-")[0] in self.by_key:
            return self.by_key[u.split("-")[0]]
        m = standardize(_mol(s))                   # last resort: it parses as a structure
        if m is not None:
            try:
                from rdkit import Chem
                k = _norm_inchikey(Chem.MolToInchiKey(m) or "")
            except Exception:
                return None
            return self.by_key.get(k) or self.by_key.get(k.split("-")[0])
        return None

    def structure_of(self, ident):
        """-> (concept index, RDKit mol) or (None, None). Never raises on a biologic; returns None."""
        ci = self.resolve(ident)
        if ci is None: return None, None
        sm = self.M["drug_smiles"].get(int(ci))
        if not sm: return ci, None
        return ci, standardize(_mol(sm))

    # -------------------------------------------------------------- similarity
    def _query(self, ci: int, kind: str):
        r = self.idx.get(int(ci))
        return None if r is None else self.fp[kind][r]

    def similarity_vector(self, ci: int, kind="morgan") -> np.ndarray | None:
        """Tanimoto from one drug to every fingerprinted drug, in `self.rows` order."""
        q = self._query(ci, kind)
        return None if q is None else _tanimoto(q, self.fp[kind])

    def similar_to(self, ident, k=15, kind="morgan", exclude_self=True) -> dict:
        """Nearest molecules, with the agreement of the other three representations on each one.

        Returns `checkable: False` with a reason rather than an empty list when the query has no structure -
        an absent answer and a negative answer must not look alike.
        """
        ci = self.resolve(ident)
        if ci is None or int(ci) not in self.idx:
            is_bio = int(self.M["drug_type"][int(ci)]) == 2 if ci is not None else False
            return {"checkable": False, "query": None if ci is None else int(ci),
                    "reason": ("this is a biologic and carries no SMILES - structural similarity is not "
                               "defined for it" if is_bio else
                               "no structure recorded for this drug in the graph"),
                    "hits": []}
        s = self.similarity_vector(ci, kind)
        order = np.argsort(-s)
        out = []
        for r in order[: k + (1 if exclude_self else 0)]:
            c = int(self.rows[r])
            if exclude_self and c == int(ci): continue
            agree = {kk: float(_tanimoto(self._query(ci, kk), self.fp[kk][r: r + 1])[0]) for kk in FP_KINDS}
            out.append({"drug": c, "name": self.M["concepts"][c][1],
                        "tanimoto": float(s[r]), "per_fingerprint": agree,
                        "same_scaffold": agree["scaffold"] >= 0.95,
                        "n_fingerprints_agreeing": int(sum(v >= 0.4 for v in agree.values()))})
            if len(out) >= k: break
        return {"checkable": True, "query": int(ci), "query_name": self.M["concepts"][int(ci)][1],
                "primary": kind, "hits": out,
                "limits": "2D fingerprint similarity predicts a shared TARGET much better than a shared "
                          "INDICATION, and says nothing at all about biologics."}

    def reference_similarity(self, refs, kind="morgan", top=3, weights=None) -> np.ndarray:
        """Score EVERY drug in the pool against a reference set - the channel primitive.

        Returns a vector over M["drugs"] (not over self.rows), zero where a drug has no structure, so it
        drops straight into the channel bank. The score is the mean of the `top` best Tanimotos, not the
        single best: one lucky near-duplicate should not make a molecule look like the whole class.

        A reference drug NEVER scores against itself. Without that mask any drug in the reference set gets
        1.0 for free, which is the self-leak this project has already been bitten by once (`labels(x,
        half=True)` in scripts/21, AUPRC 0.85 -> 0.58). It is masked here at the source so no caller can
        forget it.
        """
        D = self.drugs_all
        out = np.zeros(len(D), np.float32)
        rr = [self.idx[int(c)] for c in refs if int(c) in self.idx]
        if not rr: return out
        Mx = self.fp[kind]
        Q = Mx[rr]
        pc_ref = np.bitwise_count(Q).sum(1).astype(np.float32)
        pc_all = np.bitwise_count(Mx).sum(1).astype(np.float32)
        acc = np.empty((len(Mx), len(rr)), np.float32)
        for i in range(len(rr)):
            inter = np.bitwise_count(Q[i] & Mx).sum(1).astype(np.float32)
            den = pc_ref[i] + pc_all - inter
            acc[:, i] = np.where(den > 0, inter / np.maximum(den, 1e-9), 0.0)
        if weights is not None:
            w = np.asarray([weights.get(int(self.rows[r]), 1.0) for r in rr], np.float32)
            acc *= w[None, :]
        acc[rr, np.arange(len(rr))] = -1.0                     # a molecule is not evidence about itself
        k = min(top, max(len(rr) - 1, 1))
        part = np.sort(acc, axis=1)[:, ::-1][:, :k]
        v = np.clip(part, 0.0, None).mean(1)
        pos = {int(c): r for r, c in enumerate(self.rows)}
        for i, c in enumerate(D):
            r = pos.get(int(c))
            if r is not None: out[i] = v[r]
        return out

    def coverage(self) -> dict:
        D = self.drugs_all
        n = sum(1 for c in D if int(c) in self.idx)
        bio = sum(1 for c in D if int(c) not in self.idx and int(self.M["drug_type"][int(c)]) == 2)
        return {"pool": int(len(D)), "with_structure": int(n), "fraction": float(n / max(len(D), 1)),
                "biologics_without_structure": int(bio)}
