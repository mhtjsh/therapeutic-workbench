"""Question -> {intent, entities[{mention,type}]} with TxGemma, constrained to a JSON schema (cannot emit unknown intents/types)."""
from __future__ import annotations
import re
from .templates import CATALOG, T
from .llm import LLM
from .nlu import preprocess

TYPES = ["Drug", "Gene", "Disease", "Pathway", "Phenotype"]
SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": list(CATALOG) + ["other"]},
        "entities": {"type": "array", "maxItems": 3, "items": {
            "type": "object",
            "properties": {"mention": {"type": "string"}, "type": {"type": "string", "enum": TYPES}},
            "required": ["mention", "type"]}},
    },
    "required": ["intent", "entities"],
}
PROMPT = """You convert a therapeutic / pharmacology question into a structured query over a biomedical knowledge graph.
Choose exactly one intent:
{catalog}
 - other: the question cannot be answered by any intent above

Entity types: Drug, Gene, Disease, Pathway, Phenotype. Copy each mention EXACTLY as written in the question (do not correct or expand it).
List the entity the question is about FIRST; a second entity (second drug, or the other end of a connection) after it.
Rules: "side effects"/"adverse" -> drug_side_effects; "what does X treat / indications" -> drug_indications; "what treats / drugs for disease" -> disease_drugs;
"mechanism / targets / binds / inhibits" -> drug_targets; "metabolized by / CYP / transporter" -> drug_metabolism;
"repurpose / new uses / candidates for <disease>" -> repurpose_for_disease; "repurpose <drug> / new indications for <drug>" -> repurpose_for_drug.
"drugs that target / act on <GENE>" -> gene_drugs (entity type Gene); "what does <DRUG> target" -> drug_targets (entity type Drug); "which genes cause/are linked to <disease>" -> disease_genes; "diseases linked to <GENE>" -> gene_diseases.

Examples:
Q: What are the molecular targets of imatinib? -> {{"intent":"drug_targets","entities":[{{"mention":"imatinib","type":"Drug"}}]}}
Q: Which drugs could be repurposed for Alzheimer's disease? -> {{"intent":"repurpose_for_disease","entities":[{{"mention":"Alzheimer's disease","type":"Disease"}}]}}
Q: Do warfarin and aspirin interact? -> {{"intent":"drug_interactions","entities":[{{"mention":"warfarin","type":"Drug"}},{{"mention":"aspirin","type":"Drug"}}]}}
Q: Which genes are linked to cystic fibrosis? -> {{"intent":"disease_genes","entities":[{{"mention":"cystic fibrosis","type":"Disease"}}]}}

Q: {question} ->"""

def extract(llm: LLM, question: str) -> dict:
    """Deterministic NLU first (lay terms, exclusions, filters, rule intent); the model only sees the cleaned core."""
    nl = preprocess(question)
    core = nl["core"] or question
    catalog = "\n".join(f" - {k}: {v['description']}" for k, v in CATALOG.items())
    out = {"intent": "other", "entities": []}
    try:
        out = llm.complete_json(PROMPT.format(catalog=catalog, question=core), SCHEMA)
    except Exception as e:
        out = {"intent": "other", "entities": [], "error": str(e)[:120]}
    q = core.lower()
    out["entities"] = [e for e in out.get("entities", []) if e["mention"].strip() and e["mention"].lower() in q]
    # rules are high precision and ordered; prefer them when they fire, keep the model for the rest
    if nl["rule_intent"]:
        if out.get("intent") != nl["rule_intent"]:
            out["intent_llm"] = out.get("intent")
        out["intent"] = nl["rule_intent"]
    out = pair_route(out, None) if False else out
    out["nlu"] = {k: nl[k] for k in ("core", "exclusions", "filters", "lay_substitutions", "rule_intent", "source_area", "gene_symbols", "target_class")}
    return out

# intent <-> entity-type consistency: if the primary entity has the type that a sibling intent expects, switch intent
SIBLING = {("drug_targets", "Gene"): "gene_drugs", ("drug_metabolism", "Gene"): "gene_drugs", ("gene_drugs", "Drug"): "drug_targets",
           ("drug_indications", "Disease"): "disease_drugs", ("disease_drugs", "Drug"): "drug_indications",
           ("disease_genes", "Gene"): "gene_diseases", ("gene_diseases", "Disease"): "disease_genes",
           ("drug_side_effects", "Disease"): "disease_drugs",
           ("repurpose_for_disease", "Drug"): "repurpose_for_drug", ("repurpose_for_drug", "Disease"): "repurpose_for_disease",
           ("gene_pathways", "Disease"): "disease_genes", ("gene_interactors", "Drug"): "drug_interactions",
           ("disease_genes", "Phenotype"): "phenotype_genes", ("disease_drugs", "Phenotype"): "phenotype_drugs",
           ("disease_phenotypes", "Phenotype"): "phenotype_genes"}
PAIRED = {"drug_indications": "drug_for_disease", "drug_side_effects": "drug_causes_condition",
          "drug_contraindications": "drug_causes_condition", "disease_drugs": "drug_for_disease"}


def pair_route(ex: dict, linker) -> dict:
    """A question naming BOTH a drug (or class) and a condition is asking about that PAIR.

    Without this, "which beta-blockers are prescribed for performance anxiety" lists every indication of every
    beta-blocker, and "which psychiatric drugs cause drug-induced lupus" lists every adverse reaction they
    have. Both are technically retrievals and both are useless answers.
    """
    ents = ex.get("entities") or []
    if len(ents) < 2: return ex
    tgt = PAIRED.get(ex.get("intent"))
    if not tgt: return ex
    from .linker import norm
    has_drug = any(e.get("type") == "Drug" or norm(e["mention"]) in getattr(linker, "classes", {}) for e in ents)
    has_cond = any(e.get("type") in ("Disease", "Phenotype") for e in ents)
    if has_drug and has_cond:
        ex["intent_paired_from"] = ex["intent"]; ex["intent"] = tgt
    return ex


def reconcile(ex: dict, linker) -> dict:
    """Use the KG (linker dictionary) as ground truth for entity types; fix an intent the LLM paired with the wrong type."""
    ents = ex.get("entities") or []
    if not ents or ex.get("intent") not in T: return ex
    prim = ents[0]
    kg_types = {linker.meta[i][0] for i, _ in linker.alias.get(__import__("trag.linker", fromlist=["norm"]).norm(prim["mention"]), [])}
    want = list(T[ex["intent"]].slots.values())[0]
    if kg_types and want and not (kg_types & set(want)):
        sib = [SIBLING.get((ex["intent"], t)) for t in sorted(kg_types)]; sib = [x for x in sib if x]
        if sib:
            ex["intent_corrected_from"] = ex["intent"]; ex["intent"] = sib[0]; prim["type"] = sorted(kg_types)[0]
    return ex
