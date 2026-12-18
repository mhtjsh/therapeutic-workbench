"""repoDB -> OptimusKG concept space: REAL negatives, and a consistency check on our own labels.

repoDB (Brown & Patel, Sci Data 2017, doi:10.1038/sdata.2017.29) exists to kill the assumption this project
still makes - that an unknown drug-indication pair is a negative. It records 6,677 APPROVED pairs and 4,123
pairs that were TRIED IN A HUMAN TRIAL AND FAILED (Terminated / Withdrawn / Suspended). A failed pair is a
negative somebody paid for; an unknown pair is a negative we assumed.

PROVENANCE. All three historical repoDB download URLs now 404. The live app serves the table through a Shiny
downloadHandler - a button - with no static URL behind it. We did not drive the button: the author's own
repository ships Shiny_Application/data/shiny.RData, which IS the object that handler reads, and server.R
shows the handler is a column subset of it. `repodb_frame()` below reproduces that subset. The resulting row
counts match the published paper exactly (6,677 / 2,877 / 662 / 584), so this is the dataset, not a
re-derivation of it. See scripts/30_download_repodb.sh.

JOINS ARE ON IDENTIFIERS ONLY. DrugBank accession for drugs; UMLS CUI for indications, bridged to
EFO/MONDO/Orphanet/DOID through MONDO's own SSSOM mapping table. repoDB's indication names are UMLS preferred
terms and OptimusKG's are ontology labels; joining those as strings would be exactly the free-text join this
project refuses everywhere else - "Diabetes Mellitus, Non-Insulin-Dependent" vs "type 2 diabetes mellitus"
shows why. Unmapped rows are reported, never rescued by name.

  PYTHONPATH=src python scripts/31_build_repodb.py
"""
from __future__ import annotations
import collections, csv, os, pickle, re, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from repurpose.matrices import build_matrices

RDATA = "data/layers/repodb/shiny.RData"
RAW   = "data/layers/repodb/repodb_full.csv"
SSSOM = "data/layers/mondo/mondo.sssom.tsv"
OUT   = "cache/repodb.pkl"


# ---------------------------------------------------------------- repoDB itself
def repodb_frame() -> pd.DataFrame:
    """The exact table the Shiny app's `downloadFull` handler writes, rebuilt from shiny.RData.

        output$downloadFull <- downloadHandler(filename='full.csv', content=function(file){
            table <- subset(drug.fr, select=c('drug_name','drug_id','ind_name','ind_id','NCT',
                                              'status','phase','DetailedStatus'))
            write.table(table, file, sep=',', row.names=FALSE) })

    shiny.RData has no literal NCT column - the app renders the trial as an HTML anchor in TrialStatus - so
    NCT is read back out of that anchor, which is where the app itself puts it.
    """
    if os.path.exists(RAW):
        return pd.read_csv(RAW)
    import rdata
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = rdata.read_rda(RDATA, default_encoding="utf-8")["drug.fr"]
    df = df.assign(NCT=df["TrialStatus"].astype(str).str.extract(r"(NCT\d{8})", expand=False))
    # drug_name is NA on 260 rows; the anchor text always carries it
    df["drug_name"] = df["drug_name"].fillna(
        df["Drug"].astype(str).str.extract(r">\s*(.*?)\s*\(DBID:", expand=False))
    cols = ["drug_name", "drug_id", "ind_name", "ind_id", "NCT", "status", "phase", "DetailedStatus"]
    os.makedirs(os.path.dirname(RAW), exist_ok=True)
    df[cols].to_csv(RAW, index=False)
    return df[cols]


# ---------------------------------------------------------------- identifier plumbing
def _lst(v):
    """node properties hold numpy arrays, lists, scalars or None - normalise to list[str]."""
    if v is None: return []
    if isinstance(v, float): return []
    if isinstance(v, str): return [v]
    try: return [str(x) for x in v]
    except TypeError: return [str(v)]


def _curie(x: str) -> str | None:
    """'EFO_0000400' / 'EFO:0000400' / a PURL -> 'EFO:0000400'. Case-normalised prefix."""
    x = str(x).strip()
    if not x: return None
    x = x.rsplit("/", 1)[-1].rsplit("#", 1)[-1]
    m = re.match(r"^([A-Za-z][A-Za-z0-9.]*)[:_](.+)$", x)
    if not m: return None
    pre, loc = m.group(1), m.group(2)
    pre = {"MESH": "MESH", "mesh": "MESH", "ORPHANET": "Orphanet", "ORPHA": "Orphanet",
           "SCTID": "SCTID", "UMLS_CUI": "UMLS"}.get(pre, pre.upper() if pre.isupper() else pre)
    return f"{pre.upper()}:{loc}"


def drugbank_index(M) -> dict[str, int]:
    """DrugBank accession -> concept index, from each drug node's own source_ids."""
    co = M["concept_of_id"]; out: dict[str, int] = {}
    d = pd.read_parquet("data/optimuskg/nodes/drug.parquet")
    for nid, p in zip(d.id, d.properties):
        c = co.get(nid)
        if c is None: continue
        for x in _lst(p.get("source_ids")):
            if x.startswith("DB") and x[2:].isdigit(): out.setdefault(x, c)
    return out


def disease_curie_index(M) -> dict[str, int]:
    """Every controlled-vocabulary id an OptimusKG disease concept is known by -> concept index."""
    co = M["concept_of_id"]; out: dict[str, int] = {}
    d = pd.read_parquet("data/optimuskg/nodes/disease.parquet")
    for nid, p in zip(d.id, d.properties):
        c = co.get(nid)
        if c is None: continue
        ids = [str(nid)] + _lst(p.get("xrefs")) + [str(p.get("code") or "")]
        for x in _lst(p.get("umls_cui")):
            if x.startswith("C") and x[1:].isdigit(): ids.append("UMLS:" + x)
        for x in ids:
            k = _curie(x)
            if k: out.setdefault(k, c)
    return out


def umls_to_concept(M) -> tuple[dict[str, int], dict[str, str]]:
    """UMLS CUI -> OptimusKG disease concept, directly or bridged through MONDO's SSSOM table.

    Returns the map and, per CUI, which route found it, so coverage can be reported honestly rather than as
    one aggregate number.
    """
    curie = disease_curie_index(M)
    out: dict[str, int] = {}
    route: dict[str, str] = {}
    for k, c in curie.items():
        if k.startswith("UMLS:"):
            out.setdefault(k[5:], c); route.setdefault(k[5:], "direct")

    if not os.path.exists(SSSOM):
        print(f"  (no {SSSOM}; UMLS bridge disabled - run scripts/30_download_repodb.sh)")
        return out, route

    # MONDO <-> everything, exact matches only. equivalentTo/exactMatch are the only predicates we trust to
    # carry a label across: narrower/broader would quietly change what the pair means.
    EXACT = {"skos:exactMatch", "owl:equivalentClass"}
    cui_of_mondo: dict[str, set[str]] = collections.defaultdict(set)
    ext_of_mondo: dict[str, set[str]] = collections.defaultdict(set)
    with open(SSSOM, newline="") as fh:
        rows = (ln for ln in fh if not ln.startswith("#"))
        for row in csv.DictReader(rows, delimiter="\t"):
            if row.get("predicate_id") not in EXACT: continue
            s = _curie(row.get("subject_id") or ""); o = _curie(row.get("object_id") or "")
            if not s or not o or not s.startswith("MONDO:"): continue
            if o.startswith("UMLS:"): cui_of_mondo[s].add(o[5:])
            else: ext_of_mondo[s].add(o)

    for mondo, cuis in cui_of_mondo.items():
        c = curie.get(mondo)
        via = "mondo-self"
        if c is None:
            for ext in ext_of_mondo.get(mondo, ()):            # MONDO -> EFO/DOID/Orphanet/NCIT/... -> us
                c = curie.get(ext)
                if c is not None: via = "mondo-" + ext.split(":")[0].lower(); break
        if c is None: continue
        for cu in cuis:
            if cu not in out: out[cu] = c; route[cu] = via
    return out, route


# ---------------------------------------------------------------- main
def main():
    M = build_matrices()
    r = repodb_frame()
    DBI = drugbank_index(M)
    CUI, ROUTE = umls_to_concept(M)
    print(f"index: {len(DBI)} DrugBank accessions, {len(CUI)} UMLS CUIs on the OptimusKG concept space")
    print("  CUI routes:", dict(collections.Counter(ROUTE.values()).most_common()))

    r = r.assign(dc=r.drug_id.map(DBI.get), ic=r.ind_id.map(CUI.get))
    ok = r.dc.notna() & r.ic.notna()
    print(f"\nrepoDB rows {len(r)}  drug mapped {int(r.dc.notna().sum())}  "
          f"indication mapped {int(r.ic.notna().sum())}  both {int(ok.sum())} ({ok.mean():.1%})")
    print(pd.crosstab(r.status, ok).rename(columns={False: "unmapped", True: "mapped"}).to_string())
    print(f"distinct drugs  {r.drug_id.nunique():5d} -> {int(r[ok].dc.nunique()):5d} mapped")
    print(f"distinct indics {r.ind_id.nunique():5d} -> {int(r[ok].ic.nunique()):5d} mapped")

    m = r[ok].copy(); m["dc"] = m.dc.astype(int); m["ic"] = m.ic.astype(int)
    IND, CON = M["IND"], M["CON"]
    phase_kg = M.get("ind_phase")

    approved = {(a, b) for a, b in zip(m[m.status == "Approved"].dc, m[m.status == "Approved"].ic)}
    fr = m[m.status != "Approved"]
    failed = {(a, b) for a, b in zip(fr.dc, fr.ic)}
    both = approved & failed                     # distinct CUIs that collapse onto one concept after merge
    approved -= both; failed -= both

    ka = sum(1 for a, b in approved if IND[a, b] != 0)
    kf = sum(1 for a, b in failed if IND[a, b] != 0)
    kc = sum(1 for a, b in failed if CON[a, b] != 0)
    print(f"\nafter concept merge: {len(approved)} approved pairs, {len(failed)} failed pairs, "
          f"{len(both)} dropped as both")
    print(f"  repoDB APPROVED that OptimusKG lists as INDICATION: {ka}/{len(approved)} "
          f"({ka/max(len(approved),1):.1%})   <- external agreement on our positives")
    print(f"  repoDB FAILED   that OptimusKG lists as INDICATION: {kf}/{len(failed)} "
          f"({kf/max(len(failed),1):.1%})   <- our positives contain known failures")
    print(f"  repoDB FAILED   that OptimusKG lists as CONTRAINDICATION: {kc}")

    unlisted = {p for p in failed if IND[p[0], p[1]] == 0}
    asserted = failed - unlisted
    print(f"\nNEGATIVE SETS")
    print(f"  N1 unlisted failures : {len(unlisted):5d}  tried in humans, failed, graph never claimed them")
    print(f"  N2 asserted failures : {len(asserted):5d}  tried in humans, failed, GRAPH CALLS THEM INDICATIONS")
    print(f"     N2 is the hard set: every one is a pair the ranker is currently rewarded for liking.")
    for nm, s in (("N1", unlisted), ("N2", asserted)):
        print(f"  {nm}: {len({p[0] for p in s})} drugs, {len({p[1] for p in s})} diseases, "
              f"status={dict(collections.Counter(st for a,b,st in zip(fr.dc,fr.ic,fr.status) if (a,b) in s))}")

    nct, phase = collections.defaultdict(list), collections.defaultdict(list)
    for a, b, n, p in zip(fr.dc, fr.ic, fr.NCT, fr.phase):
        if isinstance(n, str) and n.startswith("NCT"): nct[(a, b)].append(n)
        if isinstance(p, str) and p.strip(): phase[(a, b)].append(p)

    os.makedirs("cache", exist_ok=True)
    pickle.dump({"approved": approved, "failed": failed,
                 "neg_unlisted": unlisted, "neg_asserted": asserted,
                 "nct": dict(nct), "phase": dict(phase),
                 "n_rows": len(r), "n_mapped": int(ok.sum()),
                 "agree_on_positives": (ka, len(approved)),
                 "source": "github.com/adam-sam-brown/repoDB Shiny_Application/data/shiny.RData"},
                open(OUT, "wb"))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
