"""External evidence for a hypothesis: real papers and real trials, with links.

The knowledge graph says what is recorded; this says what has been published and what is being tested right
now. Both are shown separately and never merged - a graph edge and a PubMed hit are different kinds of claim.

Sources (all public, no key, no user data sent - only drug and disease names):
  PubMed E-utilities   https://eutils.ncbi.nlm.nih.gov/entrez/eutils/
  ClinicalTrials.gov   https://clinicaltrials.gov/api/v2/studies
  Europe PMC           https://www.ebi.ac.uk/europepmc/webservices/rest/search   (fallback; often 503)
"""
from __future__ import annotations
import json, time, urllib.parse, urllib.request

UA = "therapeutic-rag/1.0 (research workbench; local)"
_CACHE: dict = {}
TTL = 3600


def _get(url: str, timeout=20):
    now = time.time()
    hit = _CACHE.get(url)
    if hit and now - hit[0] < TTL: return hit[1]
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8", "replace"))
    _CACHE[url] = (now, data)
    return data


def pubmed(terms: list[str], n=8) -> list[dict]:
    q = " AND ".join(f'"{t}"' for t in terms if t)
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    try:
        ids = _get(base + "esearch.fcgi?db=pubmed&retmode=json&sort=relevance&retmax=%d&term=%s"
                   % (n, urllib.parse.quote(q)))["esearchresult"].get("idlist", [])
        if not ids: return []
        summ = _get(base + "esummary.fcgi?db=pubmed&retmode=json&id=" + ",".join(ids))["result"]
    except Exception as e:
        return [{"error": str(e)[:120]}]
    out = []
    for i in ids:
        r = summ.get(i) or {}
        doi = next((x.get("value") for x in r.get("articleids", []) if x.get("idtype") == "doi"), None)
        out.append({"pmid": i, "title": r.get("title", "").rstrip("."), "journal": r.get("fulljournalname") or r.get("source"),
                    "year": (r.get("pubdate") or "")[:4], "doi": doi,
                    "type": ", ".join(r.get("pubtype", [])[:2]),
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{i}/",
                    "doi_url": f"https://doi.org/{doi}" if doi else None})
    return out


def trials(terms: list[str], n=8) -> list[dict]:
    q = urllib.parse.quote(" ".join(t for t in terms if t))
    url = ("https://clinicaltrials.gov/api/v2/studies?format=json&pageSize=%d"
           "&query.term=%s&fields=NCTId,BriefTitle,OverallStatus,Phase,StudyType,StartDate,"
           "PrimaryCompletionDate,LeadSponsorName,Condition,InterventionName" % (n, q))
    try:
        js = _get(url)
    except Exception as e:
        return [{"error": str(e)[:120]}]
    out = []
    for st in js.get("studies", []):
        p = st.get("protocolSection", {})
        ident = p.get("identificationModule", {}); st_m = p.get("statusModule", {}); d = p.get("designModule", {})
        nct = ident.get("nctId")
        out.append({"nct": nct, "title": ident.get("briefTitle"),
                    "status": st_m.get("overallStatus"),
                    "phase": ", ".join(d.get("phases", []) or []),
                    "study_type": d.get("studyType"),
                    "start": (st_m.get("startDateStruct") or {}).get("date"),
                    "sponsor": (p.get("sponsorCollaboratorsModule", {}).get("leadSponsor") or {}).get("name"),
                    "conditions": (p.get("conditionsModule", {}) or {}).get("conditions", [])[:3],
                    "url": f"https://clinicaltrials.gov/study/{nct}" if nct else None})
    return out


def europepmc(terms: list[str], n=6) -> list[dict]:
    q = urllib.parse.quote(" AND ".join(f'"{t}"' for t in terms if t))
    try:
        js = _get("https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json&pageSize=%d&query=%s" % (n, q))
    except Exception as e:
        return [{"error": str(e)[:120]}]
    return [{"pmid": r.get("pmid"), "doi": r.get("doi"), "title": r.get("title"),
             "journal": r.get("journalTitle"), "year": r.get("pubYear"), "cited_by": r.get("citedByCount"),
             "url": f"https://europepmc.org/article/{r.get('source','MED')}/{r.get('id')}"}
            for r in (js.get("resultList", {}) or {}).get("result", [])]


def evidence(drug: str, disease: str, n=8) -> dict:
    """everything externally published about this exact pair"""
    pm = pubmed([drug, disease], n)
    tr = trials([drug, disease], n)
    phases = sorted({t.get("phase") for t in tr if t.get("phase")})
    active = [t for t in tr if (t.get("status") or "").upper() in
              ("RECRUITING", "ACTIVE_NOT_RECRUITING", "ENROLLING_BY_INVITATION", "NOT_YET_RECRUITING")]
    return {"drug": drug, "disease": disease,
            "pubmed": [x for x in pm if "error" not in x], "trials": [x for x in tr if "error" not in x],
            "n_pubmed": len([x for x in pm if "error" not in x]),
            "n_trials": len([x for x in tr if "error" not in x]),
            "n_active_trials": len(active), "trial_phases": phases,
            "errors": [x["error"] for x in pm + tr if isinstance(x, dict) and "error" in x],
            "sources": ["PubMed E-utilities", "ClinicalTrials.gov API v2"],
            "note": "External literature and registry records. A hit means the pair has been written about or "
                    "tested - it is not evidence of efficacy, and absence is not evidence of none."}
