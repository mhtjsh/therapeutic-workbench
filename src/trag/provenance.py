"""Which source wins, and why.

The system has two kinds of evidence and they are NOT interchangeable, so they are never averaged into one
number. Each claim carries a TIER, and the tiers have a strict precedence for answering:

  T1  CURATED        a curated edge in OptimusKG with a named source (DrugBank, DrugCentral, Open Targets).
                     Highest trust for "what is recorded". Authoritative for factual questions.
  T2  REGISTRY       a trial registration (ClinicalTrials.gov) for this exact pair. Fact about the world:
                     somebody is testing it. Phase and status carry the weight.
  T3  LITERATURE     PubMed/Europe PMC co-occurrence. Real but unstructured: includes negative results,
                     reviews and speculation. Corroborates, never establishes.
  T4  DERIVED        multi-hop graph inference (shared pathway, interactome bridge, similar disease).
  T5  MODEL          the calibrated composite / TxGNN prediction. Lowest evidential standing; it is a
                     hypothesis ABOUT tiers 1-4, not an observation.

Precedence for ANSWERING a factual question: T1 > T2 > T3. If T1 is silent the answer says so explicitly
rather than quietly promoting T3 - "not in the graph" and "not true" are different statements.

Precedence for RANKING a hypothesis: the calibrated probability comes from T1/T4 signals ONLY. Literature is
deliberately excluded from the model, because a drug-disease pair that is already an indication is also
already in PubMed - using co-occurrence as a feature would leak the label and inflate every metric. So
literature enters afterwards, as independent CORROBORATION of a prediction the model made without it.
"""
from __future__ import annotations
import math

TIERS = {
    "CURATED":    {"rank": 1, "label": "Curated KG edge", "weight": 1.00,
                   "answers": True, "note": "named source database"},
    "REGISTRY":   {"rank": 2, "label": "Trial registry", "weight": 0.80,
                   "answers": True, "note": "somebody is testing this"},
    "LITERATURE": {"rank": 3, "label": "Published literature", "weight": 0.45,
                   "answers": False, "note": "corroborates; may be negative or speculative"},
    "DERIVED":    {"rank": 4, "label": "Multi-hop graph inference", "weight": 0.35,
                   "answers": False, "note": "inferred, not asserted"},
    "MODEL":      {"rank": 5, "label": "Model prediction", "weight": 0.15,
                   "answers": False, "note": "hypothesis about the tiers above"},
}
PHASE_W = {"PHASE4": 1.0, "PHASE3": 0.85, "PHASE2/PHASE3": 0.7, "PHASE2": 0.55, "PHASE1/PHASE2": 0.4,
           "PHASE1": 0.3, "EARLY_PHASE1": 0.2, "NA": 0.1, "": 0.1}
ACTIVE = {"RECRUITING", "ACTIVE_NOT_RECRUITING", "ENROLLING_BY_INVITATION", "NOT_YET_RECRUITING"}


def corroboration(lit: dict, kg_has_edge: bool, drug_popularity: int = 0, disease_popularity: int = 0) -> dict:
    """Independent external support for a hypothesis the model made WITHOUT seeing the literature.

    Raw PubMed counts favour famous drugs, so the count is normalised by how much is written about the two
    entities separately - the same popularity correction used inside the graph channels.
    """
    pm = lit.get("pubmed") or []
    tr = lit.get("trials") or []
    n_pm = len(pm); n_tr = len(tr)
    best_phase = max((PHASE_W.get((t.get("phase") or "").upper(), 0.1) for t in tr), default=0.0)
    n_active = sum(1 for t in tr if (t.get("status") or "").upper() in ACTIVE)
    denom = math.log1p(max(drug_popularity, 0)) + math.log1p(max(disease_popularity, 0)) + 2.0
    lit_score = math.log1p(n_pm) / denom
    trial_score = best_phase * (1.0 + 0.2 * min(n_active, 3))
    score = min(1.0, 0.45 * lit_score + 0.55 * trial_score)
    if n_tr and best_phase >= 0.85: tier, verdict = "REGISTRY", "already in late-stage trials for this exact pair"
    elif n_tr: tier, verdict = "REGISTRY", "registered trials exist for this pair"
    elif n_pm >= 3: tier, verdict = "LITERATURE", "discussed in the literature, no registered trial found"
    elif n_pm: tier, verdict = "LITERATURE", "thin literature, no registered trial found"
    else: tier, verdict = None, "no external literature or trial found for this pair"
    novelty = "known" if (kg_has_edge or best_phase >= 0.85) else ("emerging" if n_tr or n_pm >= 3 else "unexplored")
    return {"score": round(score, 3), "tier": tier, "verdict": verdict, "novelty": novelty,
            "n_pubmed": n_pm, "n_trials": n_tr, "n_active_trials": n_active,
            "max_phase_weight": round(best_phase, 2),
            "top_papers": [{"title": p.get("title"), "year": p.get("year"), "journal": p.get("journal"),
                            "url": p.get("url"), "doi_url": p.get("doi_url")} for p in pm[:4]],
            "top_trials": [{"nct": t.get("nct"), "title": t.get("title"), "phase": t.get("phase"),
                            "status": t.get("status"), "url": t.get("url")} for t in tr[:4]],
            "note": "Computed AFTER the model scored the pair, from sources the model never saw. It is "
                    "independent corroboration, not part of the calibrated probability."}


def tier_of(evidence_line: str) -> str:
    l = (evidence_line or "").lower()
    if l.startswith("hypothesis"): return "MODEL"
    if "sources:" in l or "refs:" in l: return "CURATED"
    if "shared pathway" in l or "interactome bridge" in l or "similar disease" in l: return "DERIVED"
    return "CURATED"


def explain_precedence() -> list[dict]:
    return [{"tier": k, **v} for k, v in sorted(TIERS.items(), key=lambda kv: kv[1]["rank"])]
