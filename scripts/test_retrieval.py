"""Exercise linker + every Cypher template on the live graph without the LLM."""
import sys, time, json
sys.path.insert(0, "src")
from trag.pipeline import RAG, Result
rag = RAG(use_llm=False)
CASES = [
  ("drug_targets", [("imatinib","Drug","primary")]),
  ("drug_metabolism", [("Warfarin","Drug","primary")]),
  ("drug_indications", [("metformin","Drug","primary")]),
  ("drug_contraindications", [("ibuprofen","Drug","primary")]),
  ("drug_side_effects", [("clozapine","Drug","primary")]),
  ("drug_interactions", [("warfarin","Drug","primary"),("aspirin","Drug","secondary")]),
  ("disease_drugs", [("type 2 diabetes","Disease","primary")]),
  ("disease_genes", [("cystic fibrosis","Disease","primary")]),
  ("disease_phenotypes", [("Marfan syndrome","Disease","primary")]),
  ("gene_diseases", [("BRCA1","Gene","primary")]),
  ("gene_drugs", [("EGFR","Gene","primary")]),
  ("gene_pathways", [("TP53","Gene","primary")]),
  ("gene_interactors", [("KRAS","Gene","primary")]),
  ("shared_targets", [("imatinib","Drug","primary"),("dasatinib","Drug","secondary")]),
  ("repurpose_for_disease", [("Alzheimer's disease","Disease","primary")]),
  ("repurpose_for_drug", [("metformin","Drug","primary")]),
  ("connection", [("metformin","Drug","primary"),("type 2 diabetes mellitus","Disease","secondary")]),
  ("entity_info", [("pembrolizumab","Drug","primary")]),
  # typo / synonym / brand-name robustness
  ("drug_targets", [("Gleevec","Drug","primary")]),
  ("drug_targets", [("imatinb","Drug","primary")]),
  ("disease_drugs", [("high blood pressure","Disease","primary")]),
  ("disease_genes", [("lou gehrig disease","Disease","primary")]),
]
for intent, ms in CASES:
    res = Result(question=intent); t=time.time()
    ex = {"intent": intent, "entities": [{"mention":m,"type":t_,"role":r} for m,t_,r in ms]}
    ents = rag.resolve(ex, " ".join(m for m,_,_ in ms), res)
    if not ents: print(f"\n## {intent} {ms[0][0]}: LINK FAIL {res.warnings}"); continue
    try: rows = rag.retrieve(intent, ents, res)
    except Exception as e: print(f"\n## {intent}: RETRIEVAL ERROR {str(e)[:300]}"); continue
    ev = rag.verbalize(intent, rows)
    print(f"\n## {intent} | " + " ; ".join(f"{e.mention}->{e.name}[{len(e.ids)} ids,{e.score},{e.how}]" for e in ents.values()) + f" | {len(ev)} evidence | {time.time()-t:.1f}s")
    for l in ev[:3]: print("   ", l[:230])
