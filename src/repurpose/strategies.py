"""Composable search strategies over the candidate set.

The composite says how plausible a drug is. A strategy says which part of drug space you are willing to look
in, and why - the question a researcher actually asks ("show me cardiology drugs for IBD", "only things that
cross the blood-brain barrier", "only off-patent molecules I can trial cheaply").

Strategies never touch the evidence or the probability. They mask the candidate set and optionally re-rank, so
the calibration stays valid on whatever subset survives. Adding one means adding an entry to STRATEGIES.
"""
from __future__ import annotations
import numpy as np

STRATEGIES: dict[str, dict] = {}


def strategy(name, label, desc, needs=()):
    def deco(fn):
        STRATEGIES[name] = {"name": name, "label": label, "description": desc, "fn": fn, "needs": list(needs)}
        return fn
    return deco


# ---------------------------------------------------------------- therapeutic-area transfer
@strategy("source_area", "From another area",
          "Only drugs already indicated somewhere inside a named therapeutic area (cross-domain repurposing).",
          needs=("area",))
def _source_area(E, dis, drugs, arg=None, **kw):
    if not arg: return np.ones(len(drugs), bool), {}
    ids = arg if isinstance(arg, (list, tuple)) else [arg]
    sd, name, n = E.source_drugs(ids)
    E._source_area_set = sd            # kept so each surviving candidate can show WHY it qualifies
    return np.array([int(d) in sd for d in drugs]), {"area": name, "area_diseases": n, "area_drugs": len(sd)}


# ---------------------------------------------------------------- physicochemistry
@strategy("cns_penetrant", "Brain-penetrant",
          "Small molecules whose physicochemistry suggests CNS exposure (MW<=400, logP 1-4, TPSA<=90). "
          "A coarse CNS-MPO-style filter; only ~1,900 drugs in the graph carry these properties at all.")
def _cns(E, dis, drugs, arg=None, **kw):
    M = E.M
    mw, lp, tp = M["drug_mw"][drugs], M["drug_logp"][drugs], M["drug_tpsa"][drugs]
    ok = (mw <= 400) & (lp >= 1) & (lp <= 4) & (tp <= 90)
    return np.nan_to_num(ok, nan=False).astype(bool), {"note": "physicochemistry known for only part of the graph"}


@strategy("off_patent", "Off-patent",
          "Approved before 2005, so generic and cheap to put into an investigator-led trial.")
def _off_patent(E, dis, drugs, arg=None, **kw):
    y = E.M["drug_year"][drugs]
    return (y > 0) & (y < 2005), {}


@strategy("small_molecule", "Small molecules", "Exclude antibodies, proteins and cell/gene therapies.")
def _small(E, dis, drugs, arg=None, **kw):
    return E.M["drug_type"][drugs] == 1, {}


@strategy("biologic", "Biologics", "Antibodies, proteins, oligonucleotides, cell and gene therapies only.")
def _bio(E, dis, drugs, arg=None, **kw):
    return E.M["drug_type"][drugs] == 2, {}


# ---------------------------------------------------------------- safety
@strategy("safety_first", "Safety first",
          "Drop anything withdrawn, carrying a black-box warning, contraindicated in this disease, or recorded "
          "as causing the disease's own symptoms.")
def _safety(E, dis, drugs, arg=None, **kw):
    M = E.M
    ok = ~M["drug_withdrawn"][drugs] & ~M["drug_blackbox"][drugs]
    phen = set(M["DP"][dis].indices.tolist())
    bad = []
    for i, d in enumerate(drugs):
        if not ok[i]: bad.append(i); continue
        if M["CON"][d, dis] > 0: bad.append(i); continue
        if set(M["PADR"][d].indices.tolist()) & phen: bad.append(i); continue
        if set(M["PCON"][d].indices.tolist()) & phen: bad.append(i)
    m = ok.copy(); m[bad] = False
    return m, {}


# ---------------------------------------------------------------- novelty
@strategy("untried", "Never trialled here",
          "Exclude drugs that already have ANY recorded trial, off-label use or contraindication for this "
          "disease - what is left is genuinely unexplored.")
def _untried(E, dis, drugs, arg=None, **kw):
    M = E.M
    touched = set(M["IND"][:, dis].tocoo().row.tolist()) | set(M["CON"][:, dis].tocoo().row.tolist())
    fam = E.conf.family(dis)
    for f in fam: touched |= set(M["IND"][:, f].tocoo().row.tolist())
    return np.array([int(d) not in touched for d in drugs]), {"already_touched": len(touched)}


@strategy("mechanism_echo", "Mechanism of what works",
          "Drugs that hit the same target CLASS as the drugs already known to work in this disease - a "
          "me-too search along a validated mechanism.")
def _mech(E, dis, drugs, arg=None, **kw):
    M = E.M
    known = M["IND"][:, dis].tocoo().row.tolist()
    if not known: return np.ones(len(drugs), bool), {"note": "no known drug for this disease; filter skipped"}
    tg = set()
    for d in known: tg |= set(M["DT"][d].indices.tolist())
    if not tg: return np.ones(len(drugs), bool), {"note": "known drugs have no recorded targets"}
    hit = np.array([bool(set(M["DT"][d].indices.tolist()) & tg) for d in drugs])
    return hit, {"validated_targets": len(tg)}


@strategy("orthogonal", "Orthogonal mechanism",
          "The opposite of mechanism-echo: drugs that share NO target with anything already used here, so a "
          "hit would be a genuinely new mechanism.")
def _orth(E, dis, drugs, arg=None, **kw):
    m, info = _mech(E, dis, drugs, arg)
    if "note" in info: return np.ones(len(drugs), bool), info
    return ~m, info


def apply(E, dis, drugs: np.ndarray, names: list[str], args: dict | None = None):
    """AND together the requested strategies; returns (mask, per-strategy info)."""
    args = args or {}
    mask = np.ones(len(drugs), bool); info = {}
    for n in names:
        st = STRATEGIES.get(n)
        if not st: info[n] = {"error": "unknown strategy"}; continue
        m, meta = st["fn"](E, dis, drugs, arg=args.get(n))
        kept = int((mask & m).sum())
        info[n] = {"label": st["label"], "kept": kept, **meta}
        mask &= m
    return mask, info


def catalog():
    return [{k: v for k, v in s.items() if k != "fn"} for s in STRATEGIES.values()]
