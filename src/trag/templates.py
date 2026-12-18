"""Intent -> parameterised, read-only Cypher templates over the OptimusKG Neo4j schema.

Every template:
  * takes ONLY resolved KG ids (from the linker) as parameters - never raw strings from the user/LLM
  * returns rows that the verbalizer turns into numbered, provenance-carrying evidence lines
  * keeps pharmacodynamic targets (INHIBITOR/AGONIST/TARGET...) separate from pharmacokinetic
    relations (ENZYME/TRANSPORTER/CARRIER) - mixing them ruins mechanism & repurposing answers.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable

PK_RELS = ["ENZYME", "TRANSPORTER", "CARRIER"]
# Open Targets association score a disease gene must reach before "the drug targets a disease gene" is shown as a
# mechanistic link. IBD has >1,000 associated genes; without a floor, ergocalciferol "targets" CACNA1E at 0.005.
# Caveat: Open Targets folds known-drug (ChEMBL) evidence into the score, so the link can partly echo the label.
MIN_ASSOC = 0.3

def _uniq(xs, n=4):
    out = []
    for x in xs or []:
        if x and x not in out: out.append(x)
    return ", ".join(out[:n])

@dataclass
class Template:
    intent: str
    desc: str
    slots: dict[str, list[str]]           # slot -> allowed KG node types
    cypher: str
    fmt: Callable[[dict], str]            # row -> evidence line
    params: Callable[[dict, list[str]], dict] = lambda ents, pd_rels: {}
    limit: int = 25
    note: str = ""

def ids(ents, slot): return ents[slot].ids

T: dict[str, Template] = {}
def reg(t: Template): T[t.intent] = t

reg(Template(
    "drug_targets", "Molecular targets / mechanism of action of a drug (genes/proteins it inhibits, activates, binds)",
    {"drug": ["Drug"]},
    """MATCH (d:Drug)-[r:DRUG_GENE]->(g:Gene) WHERE d.id IN $ids AND r.relation IN $rels
       RETURN collect(DISTINCT d.name)[0] AS drug, g.name AS gene, g.full_name AS gene_name, collect(DISTINCT r.relation) AS relations,
              reduce(a=[], x IN collect(r.mechanisms_of_action) | a + coalesce(x, [])) AS moa,
              reduce(a=[], x IN collect(r.sources_direct) | a + coalesce(x, [])) AS sources
       ORDER BY size(relations) DESC, gene LIMIT $limit""",
    lambda r: f"{r['drug']} --[{_uniq(r['relations'])}]--> gene {r['gene']}" + (f" ({r['gene_name']})" if r.get('gene_name') else "") +
              (f"; mechanism: {_uniq(r['moa'],2)}" if r.get('moa') else "") + f"; sources: {_uniq(r['sources'])}",
    lambda e, pd: {"ids": ids(e, "drug"), "rels": pd}))

reg(Template(
    "drug_metabolism", "Enzymes, transporters and carriers involved in a drug's metabolism/transport/pharmacokinetics",
    {"drug": ["Drug"]},
    """MATCH (d:Drug)-[r:DRUG_GENE]->(g:Gene) WHERE d.id IN $ids AND r.relation IN $rels
       RETURN d.name AS drug, g.name AS gene, g.full_name AS gene_name, collect(DISTINCT r.relation) AS relations,
              reduce(a=[], x IN collect(r.sources_direct) | a + coalesce(x, [])) AS sources
       ORDER BY gene LIMIT $limit""",
    lambda r: f"{r['drug']} --[{_uniq(r['relations'])}]--> {r['gene']}" + (f" ({r['gene_name']})" if r.get('gene_name') else "") + f"; sources: {_uniq(r['sources'])}",
    lambda e, pd: {"ids": ids(e, "drug"), "rels": PK_RELS}))

reg(Template(
    "drug_indications", "Diseases a drug is indicated for / approved to treat (also off-label use)",
    {"drug": ["Drug"]},
    """MATCH (d:Drug)-[r:DRUG_DISEASE]->(x:Disease) WHERE d.id IN $ids AND r.relation IN $rels AND x.name IS NOT NULL
       RETURN collect(DISTINCT d.name)[0] AS drug, x.name AS disease, r.relation AS relation, max(r.highest_clinical_trial_phase) AS phase,
              reduce(a=[], x IN collect(r.sources_direct) | a + coalesce(x, [])) AS sources,
              reduce(a=[], x IN collect(r.reference_ids) | a + coalesce(x, [])) AS refs
       ORDER BY relation, phase DESC, disease LIMIT $limit""",
    lambda r: f"{r['drug']} --[{r['relation']}]--> {r['disease']}" + (f"; max clinical phase {int(r['phase'])}" if r.get('phase') is not None else "") +
              f"; sources: {_uniq(r['sources'])}" + (f"; refs: {_uniq(r['refs'],2)}" if r.get('refs') else ""),
    lambda e, pd: {"ids": ids(e, "drug"), "rels": ["INDICATION", "OFF_LABEL_USE"]}))

reg(Template(
    "drug_contraindications", "Diseases/conditions in which a drug is contraindicated",
    {"drug": ["Drug"]},
    """MATCH (d:Drug)-[r:DRUG_DISEASE|DRUG_PHENOTYPE]->(x) WHERE d.id IN $ids AND r.relation = 'CONTRAINDICATION' AND x.name IS NOT NULL
       RETURN d.name AS drug, x.name AS condition, labels(x)[0] AS kind,
              reduce(a=[], y IN collect(r.sources_direct) | a + coalesce(y, [])) AS sources
       ORDER BY condition LIMIT $limit""",
    lambda r: f"{r['drug']} --[CONTRAINDICATION]--> {r['condition']} ({r['kind']}); sources: {_uniq(r['sources'])}",
    lambda e, pd: {"ids": ids(e, "drug")}, limit=40))

reg(Template(
    "drug_side_effects", "Adverse drug reactions / side effects of a drug",
    {"drug": ["Drug"]},
    """MATCH (d:Drug)-[r:DRUG_PHENOTYPE]->(p:Phenotype) WHERE d.id IN $ids AND r.relation = 'ADVERSE_DRUG_REACTION' AND p.name IS NOT NULL
       RETURN d.name AS drug, p.name AS phenotype,
              reduce(a=[], y IN collect(r.sources_direct) | a + coalesce(y, [])) AS sources
       ORDER BY phenotype LIMIT $limit""",
    lambda r: f"{r['drug']} --[ADVERSE_DRUG_REACTION]--> {r['phenotype']}; sources: {_uniq(r['sources'])}",
    lambda e, pd: {"ids": ids(e, "drug")}, limit=40))

reg(Template(
    "drug_interactions", "Drug-drug interactions of a drug (optionally with a second drug)",
    {"drug": ["Drug"], "drug2?": ["Drug"]},
    """MATCH (d:Drug)-[r:DRUG_DRUG]-(o:Drug) WHERE d.id IN $ids AND r.relation = 'SYNERGISTIC_INTERACTION' AND o.name IS NOT NULL
             AND ($ids2 = [] OR o.id IN $ids2)
       RETURN d.name AS drug, o.name AS other, r.interaction_description AS description, r.sources_direct AS sources
       ORDER BY other LIMIT $limit""",
    lambda r: f"{r['drug']} <-> {r['other']}: {(r.get('description') or 'interaction recorded').strip()}",
    lambda e, pd: {"ids": ids(e, "drug"), "ids2": e["drug2"].ids if "drug2" in e and e["drug2"].ok else []}, limit=15))

_DIS_EXP = """MATCH (x:Disease) WHERE x.id IN $ids
       OPTIONAL MATCH (x)-[:DISEASE_DISEASE]->(c:Disease)
       WITH collect(DISTINCT x) + collect(DISTINCT c) AS ds
       UNWIND ds AS dx"""
def _fmt_disease_drug(r: dict) -> str:
    """One evidence line per drug that never lets a subtype record pass as a record for the asked disease.

    Ontology roll-up is the trap: EFO lists proctitis and appendicitis as children of inflammatory bowel
    disease, so a hemorrhoid cream indexed to proctitis used to read as "indicated for IBD".
    """
    root = r.get("root") or "the disease"
    if r.get("direct"):
        head = _uniq(r["direct"], 1)
    else:
        head = f"{_uniq(r['via'], 2)} (subtype of {root})"
    line = f"{r['drug']} --[INDICATION]--> {head}"
    if r.get("phase") is not None:
        line += f"; max clinical phase {int(r['phase'])}"
        # DrugCentral indications come from drug labels, so a label record outranks a lower trial phase.
        if r["phase"] < 4 and "DRUG_CENTRAL" not in (r.get("sources") or []):
            line += "; trial-stage evidence only, not an established treatment"
    if r.get("approved"): line += "; approved"
    if r.get("withdrawn"): line += "; WITHDRAWN from market"
    line += f"; sources: {_uniq(r['sources'])}"
    if r.get("direct") and r.get("via"): line += f"; also recorded for subtypes {_uniq(r['via'], 3)}"
    if r.get("mech"): line += f"; targets disease genes {_uniq(r['mech'], 4)}"
    else: line += "; no drug target among this disease's well-supported genes"
    if r.get("conflict"): line += f"; CONFLICT: also recorded as CONTRAINDICATED in {root}"
    return line

reg(Template(
    "disease_drugs", "Drugs indicated / approved / in trials for a disease (direct records first; subtype-only records labelled as such)",
    {"disease": ["Disease"]},
    # Ranking, most trustworthy first:
    #   1. recorded for the asked disease itself, not only for an ontology child
    #   2. no contraindication edge to that same disease (DrugCentral can carry both)
    #   3. strength of the record: a DrugCentral LABEL indication counts as approved use (there is no trial
    #      phase on a label row, and ranking by raw phase put label records below phase-1 trials); otherwise
    #      the trial phase, coalesced because Neo4j sorts NULL FIRST under DESC
    #   4. not withdrawn from the market
    #   5. corroborated by more than one independent source
    #   6. a target of the drug is one of the disease's associated genes (a mechanistic bridge)
    """MATCH (x:Disease) WHERE x.id IN $ids
       OPTIONAL MATCH (x)-[:DISEASE_DISEASE]->(c:Disease)
       WITH collect(DISTINCT x) AS roots, collect(DISTINCT c) AS kids
       WITH roots, roots + [k IN kids WHERE NOT k IN roots] AS ds
       UNWIND ds AS dx
       MATCH (d:Drug)-[r:DRUG_DISEASE]->(dx) WHERE r.relation IN $rels AND d.name IS NOT NULL
       WITH d, roots,
            collect(DISTINCT CASE WHEN dx IN roots THEN dx.name END) AS direct,
            collect(DISTINCT CASE WHEN NOT dx IN roots THEN dx.name END) AS via,
            max(r.highest_clinical_trial_phase) AS phase,
            reduce(a=[], y IN collect(r.sources_direct) | a + coalesce(y, [])) AS srcs
       OPTIONAL MATCH (d)-[k:DRUG_DISEASE]->(rx:Disease) WHERE rx IN roots AND k.relation = 'CONTRAINDICATION'
       WITH d, roots, direct, via, phase, srcs, count(k) > 0 AS conflict
       OPTIONAL MATCH (d)-[t:DRUG_GENE]->(g:Gene)<-[ra:DISEASE_GENE]-(rg:Disease)
            WHERE rg IN roots AND NOT t.relation IN $pk AND ra.evidence_score >= $min_assoc
       WITH d, roots, direct, via, phase, conflict, srcs, g, max(ra.evidence_score) AS gs ORDER BY gs DESC
       WITH d, roots, direct, via, phase, conflict, srcs, collect(DISTINCT g.name)[0..6] AS mech
       WITH d, roots, direct, via, phase, conflict, mech,
            reduce(s=[], y IN srcs | CASE WHEN y IN s THEN s ELSE s + y END) AS sources
       RETURN d.name AS drug, coalesce(d.is_approved,false) AS approved, roots[0].name AS root,
              coalesce(d.has_been_withdrawn,false) AS withdrawn,
              direct, via, phase, sources, conflict, mech,
              CASE WHEN 'DRUG_CENTRAL' IN sources THEN 4.0 ELSE coalesce(phase, -1.0) END AS strength
       ORDER BY size(direct) > 0 DESC, conflict ASC, strength DESC, withdrawn ASC,
                size(sources) DESC, size(mech) > 0 DESC, approved DESC, drug
       LIMIT $limit""",
    _fmt_disease_drug,
    lambda e, pd: {"ids": ids(e, "disease"), "rels": ["INDICATION"], "pk": PK_RELS, "min_assoc": MIN_ASSOC}, limit=30,
    note="'INDICATION' means a curated source records this use; 'approved' means the DRUG is approved for "
         "something, not that it is approved for this disease. A line marked '(subtype of ...)' is a record for "
         "the narrower condition only and must not be described as a treatment for the parent disease. 'Trial-stage "
         "evidence only' means it was tested, not that it works. Prefer "
         "drugs that also 'target disease genes'; mention any CONFLICT."))

reg(Template(
    "disease_genes", "Genes associated with a disease, ranked by association evidence score",
    {"disease": ["Disease"]},
    """MATCH (x:Disease)-[r:DISEASE_GENE]->(g:Gene) WHERE x.id IN $ids AND g.name IS NOT NULL
       RETURN x.name AS disease, g.name AS gene, g.full_name AS gene_name, max(r.evidence_score) AS score,
              sum(coalesce(r.evidence_count,0)) AS n_evidence,
              reduce(a=[], y IN collect(r.sources_direct) | a + coalesce(y, [])) AS sources
       ORDER BY score DESC LIMIT $limit""",
    lambda r: f"{r['disease']} --[ASSOCIATED_WITH score={r['score']:.2f}]--> gene {r['gene']}" + (f" ({r['gene_name']})" if r.get('gene_name') else "") + f"; sources: {_uniq(r['sources'])}",
    lambda e, pd: {"ids": ids(e, "disease")}, limit=20))

reg(Template(
    "disease_phenotypes", "Phenotypes / symptoms / clinical features of a disease",
    {"disease": ["Disease"]},
    """MATCH (x:Disease)-[r:DISEASE_PHENOTYPE]->(p:Phenotype) WHERE x.id IN $ids AND p.name IS NOT NULL
       RETURN x.name AS disease, p.name AS phenotype, collect(DISTINCT r.frequency)[0] AS freq
       ORDER BY phenotype LIMIT $limit""",
    lambda r: f"{r['disease']} --[PHENOTYPE_PRESENT]--> {r['phenotype']}" + (f" (frequency {_uniq(r['freq'],2)})" if r.get('freq') else ""),
    lambda e, pd: {"ids": ids(e, "disease")}, limit=40))

reg(Template(
    "phenotype_genes", "Genes associated with a phenotype / symptom / clinical sign",
    {"phenotype": ["Phenotype"]},
    """MATCH (p:Phenotype)-[r:PHENOTYPE_GENE]->(g:Gene) WHERE p.id IN $ids AND g.name IS NOT NULL
       RETURN p.name AS phenotype, g.name AS gene, g.full_name AS gene_name,
              reduce(a=[], y IN collect(r.sources_direct) | a + coalesce(y, [])) AS sources
       ORDER BY gene LIMIT $limit""",
    lambda r: f"{r['phenotype']} --[ASSOCIATED_WITH]--> gene {r['gene']}" + (f" ({r['gene_name']})" if r.get('gene_name') else "") + f"; sources: {_uniq(r['sources'])}",
    lambda e, pd: {"ids": ids(e, "phenotype")}, limit=25))

reg(Template(
    "phenotype_drugs", "Drugs indicated for, or causing, a phenotype / symptom",
    {"phenotype": ["Phenotype"]},
    """MATCH (d:Drug)-[r:DRUG_PHENOTYPE]->(p:Phenotype) WHERE p.id IN $ids AND d.name IS NOT NULL AND r.relation IN ['INDICATION','OFF_LABEL_USE']
       RETURN d.name AS drug, p.name AS phenotype, collect(DISTINCT r.relation) AS relations,
              reduce(a=[], y IN collect(r.sources_direct) | a + coalesce(y, [])) AS sources
       ORDER BY drug LIMIT $limit""",
    lambda r: f"{r['drug']} --[{_uniq(r['relations'])}]--> {r['phenotype']}; sources: {_uniq(r['sources'])}",
    lambda e, pd: {"ids": ids(e, "phenotype")}, limit=25))

reg(Template(
    "gene_diseases", "Diseases associated with a gene, ranked by evidence score",
    {"gene": ["Gene"]},
    """MATCH (x:Disease)-[r:DISEASE_GENE]->(g:Gene) WHERE g.id IN $ids AND x.name IS NOT NULL
       RETURN g.name AS gene, x.name AS disease, max(r.evidence_score) AS score,
              reduce(a=[], y IN collect(r.sources_direct) | a + coalesce(y, [])) AS sources
       ORDER BY score DESC LIMIT $limit""",
    lambda r: f"gene {r['gene']} --[ASSOCIATED_WITH score={r['score']:.2f}]--> {r['disease']}; sources: {_uniq(r['sources'])}",
    lambda e, pd: {"ids": ids(e, "gene")}, limit=20))

reg(Template(
    "gene_drugs", "Drugs that target (act on) a gene/protein",
    {"gene": ["Gene"]},
    """MATCH (d:Drug)-[r:DRUG_GENE]->(g:Gene) WHERE g.id IN $ids AND r.relation IN $rels AND d.name IS NOT NULL
       RETURN d.name AS drug, g.name AS gene, collect(DISTINCT r.relation) AS relations, coalesce(d.is_approved,false) AS approved,
              d.maximum_clinical_trial_phase AS phase,
              reduce(a=[], y IN collect(r.sources_direct) | a + coalesce(y, [])) AS sources
       ORDER BY approved DESC, phase DESC, drug LIMIT $limit""",
    lambda r: f"{r['drug']} --[{_uniq(r['relations'])}]--> gene {r['gene']}" + ("; approved" if r.get('approved') else "") + f"; sources: {_uniq(r['sources'])}",
    lambda e, pd: {"ids": ids(e, "gene"), "rels": pd}, limit=30))

reg(Template(
    "gene_pathways", "Pathways a gene participates in",
    {"gene": ["Gene"]},
    """MATCH (p:Pathway)-[r:PATHWAY_GENE]->(g:Gene) WHERE g.id IN $ids
       RETURN g.name AS gene, p.name AS pathway, p.id AS pid ORDER BY pathway LIMIT $limit""",
    lambda r: f"gene {r['gene']} --[member of]--> pathway {r['pathway']} ({r['pid']})",
    lambda e, pd: {"ids": ids(e, "gene")}, limit=40))

reg(Template(
    "pathway_genes", "Genes belonging to a pathway",
    {"pathway": ["Pathway"]},
    """MATCH (p:Pathway)-[r:PATHWAY_GENE]->(g:Gene) WHERE p.id IN $ids
       RETURN p.name AS pathway, g.name AS gene, g.full_name AS gene_name ORDER BY gene LIMIT $limit""",
    lambda r: f"pathway {r['pathway']} --[has member]--> gene {r['gene']}" + (f" ({r['gene_name']})" if r.get('gene_name') else ""),
    lambda e, pd: {"ids": ids(e, "pathway")}, limit=60))

reg(Template(
    "gene_interactors", "Genes/proteins that interact with a gene (protein-protein interaction)",
    {"gene": ["Gene"]},
    """MATCH (g:Gene)-[r:GENE_GENE]-(o:Gene) WHERE g.id IN $ids AND o.name IS NOT NULL
       RETURN g.name AS gene, o.name AS other, o.full_name AS other_name ORDER BY other LIMIT $limit""",
    lambda r: f"gene {r['gene']} --[INTERACTS_WITH]--> {r['other']}" + (f" ({r['other_name']})" if r.get('other_name') else ""),
    lambda e, pd: {"ids": ids(e, "gene")}, limit=40))

reg(Template(
    "shared_targets", "Targets shared by two drugs (mechanistic overlap)",
    {"drug": ["Drug"], "drug2": ["Drug"]},
    """MATCH (a:Drug)-[r1:DRUG_GENE]->(g:Gene)<-[r2:DRUG_GENE]-(b:Drug)
       WHERE a.id IN $ids AND b.id IN $ids2 AND r1.relation IN $rels AND r2.relation IN $rels
       RETURN collect(DISTINCT a.name)[0] AS drug1, collect(DISTINCT b.name)[0] AS drug2, g.name AS gene, collect(DISTINCT r1.relation) AS rel1, collect(DISTINCT r2.relation) AS rel2
       ORDER BY gene LIMIT $limit""",
    lambda r: f"gene {r['gene']}: {r['drug1']} [{_uniq(r['rel1'])}] and {r['drug2']} [{_uniq(r['rel2'])}]",
    lambda e, pd: {"ids": ids(e, "drug"), "ids2": ids(e, "drug2"), "rels": pd}, limit=40))

# ---------------------------------------------------------------- repurposing (graph evidence; TxGNN scores plug in later)
reg(Template(
    "repurpose_for_disease",
    "Drug repurposing candidates for a disease: drugs NOT indicated for it whose pharmacological targets are strongly disease-associated genes",
    {"disease": ["Disease"]},
    """MATCH (x:Disease)-[a:DISEASE_GENE]->(g:Gene) WHERE x.id IN $ids AND a.evidence_score >= $min_score
       WITH g, max(a.evidence_score) AS gscore ORDER BY gscore DESC LIMIT $top_genes
       MATCH (d:Drug)-[t:DRUG_GENE]->(g) WHERE t.relation IN $rels AND d.name IS NOT NULL
       WITH d, g, gscore, collect(DISTINCT t.relation) AS mech
       WITH d, collect({gene: g.name, assoc: gscore, mech: mech}) AS support, sum(gscore) AS raw
       WHERE NOT EXISTS { MATCH (d)-[i:DRUG_DISEASE]->(y:Disease) WHERE y.id IN $ids2 AND i.relation IN ['INDICATION','OFF_LABEL_USE'] }
       WITH d, support, raw, size([(d)-[tt:DRUG_GENE]->(:Gene) WHERE tt.relation IN $rels | 1]) AS n_targets
       OPTIONAL MATCH (d)-[c:DRUG_DISEASE {relation:'CONTRAINDICATION'}]->(y:Disease) WHERE y.id IN $ids2
       WITH d, support, raw, n_targets, count(c) > 0 AS contraindicated
       RETURN d.name AS drug, coalesce(d.is_approved,false) AS approved, d.maximum_clinical_trial_phase AS phase,
              raw / sqrt(toFloat(n_targets)) AS score, n_targets, size(support) AS n_hit,
              [s IN support | s.gene + ' (' + toString(round(s.assoc*100)/100.0) + ', ' + s.mech[0] + ')'][0..4] AS genes, contraindicated
       ORDER BY score DESC LIMIT $limit""",
    lambda r: (f"HYPOTHESIS {r['drug']}: calibrated P={r['p']*100:.1f}% (after confounder penalties {r['adj']*100:.1f}%), "
               f"outranks {r['conf']*100:.0f}% of known true indications, decision {r['decision']}. "
               f"Status: {r['status']}. "
               f"Evidence: {r['why']}." + (f" CONFOUNDERS -- {r['flags']}." if r.get('flags') else ""))
    if "p" in r else
    (f"HYPOTHESIS: {r['drug']}" + (" [approved drug]" if r.get('approved') else "") +
     (f" — TxGNN rank {r['tx_rank']} (top {100-r['tx_pct']:.1f}%)" if r.get('tx_rank') else "") +
     (f"; graph: hits {r['n_hit']}/{r['n_targets']} of its targets among top disease genes: {_uniq(r['genes'],4)}; score={r['score']:.2f}" if r.get('n_hit') else "; no direct target overlap (model-only prediction)") +
     ("; WARNING: KG lists a contraindication for this disease" if r.get('contraindicated') else "")),
    lambda e, pd: {"ids": ids(e, "disease"), "ids2": ids(e, "disease"), "rels": pd, "min_score": 0.3, "top_genes": 100},
    limit=15, note="Calibrated multi-layer composite (gene, interactome, pathway, GO, tissue, symptom, comorbidity-transfer and TxGNN channels), screened for confounders. Probabilities are calibrated against held-out indications; they are research hypotheses, not clinical evidence."))

reg(Template(
    "repurpose_for_drug",
    "Repurposing opportunities for a drug: diseases (not currently indicated) strongly associated with the drug's pharmacological targets",
    {"drug": ["Drug"]},
    """MATCH (d:Drug)-[t:DRUG_GENE]->(g:Gene) WHERE d.id IN $ids AND t.relation IN $rels
       WITH DISTINCT g LIMIT 25
       MATCH (x:Disease)-[a:DISEASE_GENE]->(g) WHERE a.evidence_score >= $min_score AND x.name IS NOT NULL AND x.therapeutic_areas IS NOT NULL AND NOT EXISTS { (x)-[:DISEASE_DISEASE]->(:Disease) }
         AND NOT EXISTS { MATCH (dd:Drug)-[i:DRUG_DISEASE]->(x) WHERE dd.id IN $ids AND i.relation IN ['INDICATION','OFF_LABEL_USE'] }
       WITH x, collect({gene: g.name, assoc: a.evidence_score}) AS support, sum(a.evidence_score) AS score
       RETURN x.name AS disease, score, size(support) AS n_genes,
              [s IN support | s.gene + ' (' + toString(round(s.assoc*100)/100.0) + ')'][0..4] AS genes
       ORDER BY n_genes DESC, score DESC LIMIT $limit""",
    lambda r: f"HYPOTHESIS: {r['disease']}" + (f" — TxGNN rank {r['tx_rank']} (top {100-r['tx_pct']:.1f}%)" if r.get('tx_rank') else "") +
              (f"; graph: associated with {r['n_genes']} target gene(s) of the drug: {_uniq(r['genes'],4)}; score={r['score']:.2f}" if r.get('n_genes') else "; no direct target-gene association (model-only prediction)"),
    lambda e, pd: {"ids": ids(e, "drug"), "rels": pd, "min_score": 0.5}, limit=15,
    note="Graph-evidence hypotheses (not validated)."))

reg(Template(
    "connection", "How two entities (drug/gene/disease/pathway/phenotype) are connected in the knowledge graph (shortest paths)",
    {"a": [], "b": []},
    """MATCH (a) WHERE a.id IN $ids MATCH (b) WHERE b.id IN $ids2
       MATCH p = shortestPath((a)-[:DRUG_GENE|DRUG_DISEASE|DISEASE_GENE|PATHWAY_GENE|GENE_GENE|DISEASE_PHENOTYPE|DRUG_PHENOTYPE*..3]-(b))
       RETURN [n IN nodes(p) | coalesce(n.name, n.id) + ' (' + labels(n)[0] + ')'] AS nodes,
              [r IN relationships(p) | type(r) + ':' + coalesce(r.relation,'')] AS rels LIMIT $limit""",
    lambda r: " -- ".join(f"{n}" if i == 0 else f"[{r['rels'][i-1]}]-- {n}" for i, n in enumerate(r["nodes"])),
    lambda e, pd: {"ids": e["a"].ids[:3], "ids2": e["b"].ids[:3]}, limit=3))

reg(Template(
    "drug_composition", "What a drug is made of: its lead/parent (active) molecule vs salt or formulation form, chemical formula, structure (SMILES), key functional groups, brand names",
    {"drug": ["Drug"]},
    """MATCH (d:Drug) WHERE d.id IN $ids
       OPTIONAL MATCH (d)-[r:DRUG_GENE]->(g:Gene) WHERE r.relation IN $rels
       WITH d, collect(DISTINCT g.name + ' (' + r.relation + ')')[0..8] AS targets
       RETURN d.id AS id, d.name AS name, d.canonical_smiles AS smiles, d.cd_formula AS formula, d.cd_mol_weight AS mw,
              d.trade_names AS trade, d.chemical_abstracts_service_number AS cas, d.type AS dtype,
              d.is_approved AS approved, d.year_of_first_approval AS year, targets
       ORDER BY size(d.name) LIMIT $limit""",
    lambda r: f"{r['name']} ({r['id']}): " + "; ".join(x for x in [
        f"formula {r['formula']}" if r.get('formula') else "", f"MW {r['mw']}" if r.get('mw') else "",
        f"SMILES {r['smiles']}" if r.get('smiles') else "no structure recorded",
        f"brand names: {_uniq(r['trade'],4)}" if r.get('trade') else "", f"CAS {r['cas']}" if r.get('cas') else "",
        f"acts on: {', '.join(r['targets'])}" if r.get('targets') else ""] if x),
    lambda e, pd: {"ids": ids(e, "drug"), "rels": pd}))

reg(Template(
    "entity_info", "Description / basic facts about a drug, gene, disease, pathway or phenotype",
    {"a": []},
    """MATCH (n) WHERE n.id IN $ids
       RETURN labels(n)[0] AS kind, n.id AS id, n.name AS name, coalesce(n.description, n.full_name, '') AS description,
              n.type AS dtype, n.is_approved AS approved, n.year_of_first_approval AS year, n.black_box_warning AS bbw,
              n.synonyms AS synonyms, n.function_descriptions AS fn, n.biotype AS biotype, n.cd_formula AS formula
       LIMIT $limit""",
    lambda r: f"{r['kind']} {r['name']} ({r['id']}): " + "; ".join(x for x in [
        (r.get('description') or '')[:400], f"type {r['dtype']}" if r.get('dtype') else "", "approved" if r.get('approved') else "",
        f"first approved {r['year']}" if r.get('year') else "", "BLACK BOX WARNING" if r.get('bbw') else "",
        f"formula {r['formula']}" if r.get('formula') else "", f"biotype {r['biotype']}" if r.get('biotype') else "",
        ("function: " + (r['fn'][0][:300])) if r.get('fn') else "", f"synonyms: {_uniq(r['synonyms'],5)}" if r.get('synonyms') else ""] if x),
    lambda e, pd: {"ids": e["a"].ids[:3]}, limit=3))


# ---------------------------------------------------------------- intersection / pair-check intents
reg(Template(
    "shared_genes", "Genes associated with BOTH of two diseases (shared molecular basis)",
    {"disease": ["Disease"], "disease2": ["Disease"]},
    """MATCH (a:Disease)-[r1:DISEASE_GENE]->(g:Gene)<-[r2:DISEASE_GENE]-(b:Disease)
       WHERE a.id IN $ids AND b.id IN $ids2 AND g.name IS NOT NULL
       RETURN g.name AS gene, g.full_name AS gene_name, max(r1.evidence_score) AS s1, max(r2.evidence_score) AS s2,
              collect(DISTINCT a.name)[0] AS d1, collect(DISTINCT b.name)[0] AS d2
       ORDER BY (s1 + s2) DESC LIMIT $limit""",
    lambda r: f"gene {r['gene']}" + (f" ({r['gene_name']})" if r.get('gene_name') else "") +
              f" is associated with BOTH {r['d1']} (score {r['s1']:.2f}) and {r['d2']} (score {r['s2']:.2f})",
    lambda e, pd: {"ids": ids(e, "disease"), "ids2": ids(e, "disease2")}, limit=25))

reg(Template(
    "shared_drugs", "Drugs indicated for BOTH of two diseases",
    {"disease": ["Disease"], "disease2": ["Disease"]},
    """MATCH (d:Drug)-[r1:DRUG_DISEASE]->(a:Disease), (d)-[r2:DRUG_DISEASE]->(b:Disease)
       WHERE a.id IN $ids AND b.id IN $ids2 AND r1.relation IN ['INDICATION','OFF_LABEL_USE']
         AND r2.relation IN ['INDICATION','OFF_LABEL_USE'] AND d.name IS NOT NULL
       RETURN d.name AS drug, coalesce(d.is_approved,false) AS approved,
              collect(DISTINCT a.name)[0] AS d1, collect(DISTINCT b.name)[0] AS d2,
              max(r1.highest_clinical_trial_phase) AS p1, max(r2.highest_clinical_trial_phase) AS p2
       ORDER BY approved DESC, drug LIMIT $limit""",
    lambda r: f"{r['drug']}" + (" [approved]" if r.get('approved') else "") +
              f" is indicated for BOTH {r['d1']}" + (f" (phase {int(r['p1'])})" if r.get('p1') else "") +
              f" and {r['d2']}" + (f" (phase {int(r['p2'])})" if r.get('p2') else ""),
    lambda e, pd: {"ids": ids(e, "disease"), "ids2": ids(e, "disease2")}, limit=25))

reg(Template(
    "multi_target_drugs", "Drugs that act on BOTH of two genes/proteins",
    {"gene": ["Gene"], "gene2": ["Gene"]},
    """MATCH (d:Drug)-[r1:DRUG_GENE]->(g:Gene), (d)-[r2:DRUG_GENE]->(h:Gene)
       WHERE g.id IN $ids AND h.id IN $ids2 AND r1.relation IN $rels AND r2.relation IN $rels AND d.name IS NOT NULL
       RETURN d.name AS drug, coalesce(d.is_approved,false) AS approved, collect(DISTINCT g.name)[0] AS g1,
              collect(DISTINCT h.name)[0] AS g2, collect(DISTINCT r1.relation) AS rel1, collect(DISTINCT r2.relation) AS rel2
       ORDER BY approved DESC, drug LIMIT $limit""",
    lambda r: f"{r['drug']}" + (" [approved]" if r.get('approved') else "") +
              f" acts on BOTH {r['g1']} [{_uniq(r['rel1'])}] and {r['g2']} [{_uniq(r['rel2'])}]",
    lambda e, pd: {"ids": ids(e, "gene"), "ids2": ids(e, "gene2"), "rels": pd}, limit=25))

reg(Template(
    "pair_check", "Every recorded relationship between one drug and one disease (is it indicated? contraindicated? trialled?)",
    {"drug": ["Drug"], "disease": ["Disease"]},
    """MATCH (d:Drug)-[r:DRUG_DISEASE]->(x:Disease) WHERE d.id IN $ids AND x.id IN $ids2
       RETURN collect(DISTINCT d.name)[0] AS drug, x.name AS disease, r.relation AS relation,
              max(r.highest_clinical_trial_phase) AS phase,
              reduce(a=[], y IN collect(r.sources_direct) | a + coalesce(y, [])) AS sources,
              reduce(a=[], y IN collect(r.reference_ids) | a + coalesce(y, [])) AS refs
       ORDER BY relation LIMIT $limit""",
    lambda r: f"{r['drug']} --[{r['relation']}]--> {r['disease']}" +
              (f"; max clinical phase {int(r['phase'])}" if r.get('phase') is not None else "") +
              f"; sources: {_uniq(r['sources'])}" + (f"; refs: {_uniq(r['refs'],2)}" if r.get('refs') else ""),
    lambda e, pd: {"ids": ids(e, "drug"), "ids2": ids(e, "disease")}, limit=15,
    note="If no row is returned the graph records NO relationship between this drug and this disease - that is absence of evidence, not evidence of safety."))

reg(Template(
    "target_class_drugs", "Drugs acting on a whole target class (kinases, GPCRs, ion channels, proteases...)",
    {"a": []},
    """MATCH (g:Gene) WHERE any(c IN coalesce(g.target_classes,[]) WHERE toLower(c) CONTAINS $cls)
       WITH g LIMIT 400
       MATCH (d:Drug)-[r:DRUG_GENE]->(g) WHERE r.relation IN $rels AND d.name IS NOT NULL AND d.is_approved
       RETURN d.name AS drug, collect(DISTINCT g.name)[0..4] AS genes, count(DISTINCT g) AS n_targets
       ORDER BY n_targets DESC, drug LIMIT $limit""",
    lambda r: f"{r['drug']} acts on {r["n_targets"]} targets of this class: {_uniq(r['genes'],4)}",
    lambda e, pd: {"cls": "", "rels": pd}, limit=30))

reg(Template(
    "drug_for_disease", "Which of these drugs (or drug class members) are indicated for ONE named disease",
    {"drug": ["Drug", "DrugClass"], "disease": ["Disease", "Phenotype"]},
    """MATCH (d:Drug)-[r:DRUG_DISEASE|DRUG_PHENOTYPE]->(x) WHERE d.id IN $ids AND x.id IN $ids2
       RETURN d.name AS drug, x.name AS disease, r.relation AS relation,
              max(r.highest_clinical_trial_phase) AS phase, coalesce(d.is_approved,false) AS approved,
              reduce(a=[], y IN collect(r.sources_direct) | a + coalesce(y, [])) AS sources,
              reduce(a=[], y IN collect(r.reference_ids) | a + coalesce(y, [])) AS refs
       ORDER BY relation, phase DESC, drug LIMIT $limit""",
    lambda r: f"{r['drug']} --[{r['relation']}]--> {r['disease']}" +
              (f"; max clinical phase {int(r['phase'])}" if r.get('phase') is not None else "") +
              ("; approved" if r.get('approved') else "") + f"; sources: {_uniq(r['sources'])}" +
              (f"; refs: {_uniq(r['refs'],2)}" if r.get('refs') else ""),
    lambda e, pd: {"ids": ids(e, "drug"), "ids2": ids(e, "disease")}, limit=40,
    note="Only relationships the graph actually records between these drugs and this condition. No row means "
         "the graph records nothing for that pair - which is not the same as the pair being unsafe or untried."))

reg(Template(
    "drug_causes_condition", "Which of these drugs (or class members) are recorded as CAUSING one named condition",
    {"drug": ["Drug", "DrugClass"], "disease": ["Disease", "Phenotype"]},
    """MATCH (d:Drug)-[r:DRUG_PHENOTYPE|DRUG_DISEASE]->(x) WHERE d.id IN $ids AND x.id IN $ids2
         AND r.relation IN ['ADVERSE_DRUG_REACTION','CONTRAINDICATION','ASSOCIATED_WITH']
       RETURN d.name AS drug, x.name AS condition, collect(DISTINCT r.relation) AS relations,
              reduce(a=[], y IN collect(r.sources_direct) | a + coalesce(y, [])) AS sources
       ORDER BY drug LIMIT $limit""",
    lambda r: f"{r['drug']} --[{_uniq(r['relations'])}]--> {r['condition']}; sources: {_uniq(r['sources'])}",
    lambda e, pd: {"ids": ids(e, "drug"), "ids2": ids(e, "disease")}, limit=40,
    note="Adverse-reaction and contraindication records only. Absence of a row is absence of a curated record, "
         "not evidence that the drug is safe."))

CATALOG = {k: {"description": t.desc, "slots": list(t.slots)} for k, t in T.items()}
