# Therapeutic QA + Drug-Repurposing RAG (OptimusKG × TxGemma-9B)

## Goal
Natural-language therapeutic questions → **precise Cypher over OptimusKG (Neo4j)** → verified
evidence rows → TxGemma-9B writes a grounded, cited answer. Later: TxGNN link prediction plugs
into the same retrieval interface for drug repurposing.

## Hardware budget (GB10, 16–18 GB usable, GPU is shared with other jobs)
| component | where | VRAM |
|---|---|---|
| TxGemma-9B-chat, GGUF Q4_K_M, KV cache 8k ctx (q8) | llama.cpp (CUDA) | ~6.5–7.5 GB |
| Embedder (small, entity linking) | CPU or GPU | 0–0.5 GB |
| Neo4j, parsing, linking | CPU / RAM | 0 |

## Key design decision: retrieval is *not* free-form text2cypher
A 9B model that writes arbitrary Cypher against a 190k-node / multi-million-edge graph with
10 node types will hallucinate labels, relationship names and IDs. For "the first system to do
this perfectly" the retrieval layer is **deterministic and typed**:

```
question
  └─► 1. Intent + slot extraction (TxGemma, JSON-constrained via GBNF grammar)
        intent ∈ {drug_targets, drug_indications, disease_genes, disease_drugs, gene_diseases,
                  drug_side_effects/phenotypes, drug_interactions, pathway_members, shared_target
                  repurposing_candidates, neighbors, path_between ...}
        entities = raw mentions
  └─► 2. Entity linking (exact → alias → fuzzy/embedding, type-filtered, scored; ambiguous ⇒ ask)
  └─► 3. Query planner: intent → *parameterised, schema-validated Cypher template* (read-only)
        + Cypher validator (EXPLAIN against Neo4j, read-only tx, LIMIT, timeout)
  └─► 4. Execute → rows with provenance (source DB, edge type, evidence fields)
  └─► 5. Verbalizer: rows → compact structured context (ranked, de-duplicated, capped)
  └─► 6. TxGemma answers ONLY from context, cites [n]; post-hoc citation/entity check
```
A guarded free-form fallback (LLM writes Cypher → validator rejects anything not read-only or
using unknown labels/rel-types, auto-repair loop ≤2) exists for questions no template covers.

### Repurposing (pre-TxGNN) retrieval
Graph-based candidates: drugs that hit ≥1 target of the disease's genes / pathways, ranked by
shared-gene count & pathway overlap, excluding drugs already indicated. Output is explicitly
labelled *hypothesis*. TxGNN scores replace/augment the ranking in phase 2.

## Phases
1. Scaffold + download OptimusKG (Dataverse) and GGUF TxGemma
2. Inspect schema → write `schema.json` (labels, rel types, properties) used by linker/validator
3. Load into Neo4j (own container, ports 27474/27687, indexes + fulltext)
4. `trag` package: graph client, linker, templates, validator, verbalizer, LLM wrapper, pipeline
5. End-to-end tests (gold questions w/ graph-verified answers) + LLM runs
6. Docs/README, run scripts

## RL / "RLCD"
Not used in phase 1: there's no reward signal yet and training would need the VRAM we're saving.
Hook point reserved: `eval/gold.jsonl` + execution-match reward could later drive DPO/GRPO of the
slot-extractor. Retrieval correctness is achieved by construction (templates + linking + validation).

## Open item
Official `google/txgemma-9b-chat` is license-gated on HF; local HF token is invalid. We use the
public bartowski GGUF quantization (same weights, Q4_K_M + imatrix). Swap to official weights
by providing a valid token.
