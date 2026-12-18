# How the knowledge graph, the models and the provenance fit together

A map for someone joining the project: how the knowledge graph (KG) feeds the models, how the GNN works, and
how a claim in the UI is traced back to the exact graph edges and papers behind it. It is a map and not a setup
guide. Setup is in `DEPLOY.md`, measured numbers are in `README.md`, and
`docs/Therapeutic-Workbench-Scientist-Handoff.pdf` is the biology-first tour. Paths are relative to the repo root.

---

## 1. One picture

```
data/optimuskg/*.parquet  ──┬──►  Neo4j (typed Cypher)  ──► question answering + UI graph + provenance
 (OptimusKG, the base KG)   │      scripts/03_build_import.py, neo4j/import_csv, neo4j/data
                            │
                            ├──►  src/txgnn/graph_data.py  ──►  TxGNN (R-GCN + DistMult)  ──► runs/*/h.npy
                            │      "concepts" = merged duplicate ids                              (embeddings)
                            │                                                                           │
                            └──►  src/repurpose/matrices.py (sparse operators)                          │
                                   └─► channels.py (17 evidence channels, z-scored vs degree null) ◄────┘ (channel "txgnn")
                                        └─► confound.py (8 confounder tests)
                                             └─► calibrate.py (ensemble → isotonic → conformal)
                                                  └─► physics.py + verify.py (molecule-level, independent of the graph)
                                                       └─► engine.py ─► /api/candidates, /api/pair, /api/physics
 
 extra KG layers (data/layers/: STRING, Hetionet, PrimeKG, UniProt, MONDO) ── layers.py ──► extra channels
 live literature (PubMed, ClinicalTrials.gov) ── src/trag/literature.py ── provenance.py ──► AFTER ranking only
```

Three things read the same parquet files and nothing else:
1. **Neo4j**, for retrieval, the graph view and provenance. It is read-only at serve time.
2. **TxGNN**, which learns embeddings from the graph.
3. **The sparse-matrix channels**, which compute explicit, explainable graph evidence.

---

## 2. The knowledge graph

**OptimusKG** is the base layer: 10 node types, 27 edge files, **192,813 nodes and 21,834,669 edges**.

| node type | count | | edge file | count |
|---|---|---|---|---|
| gene | 61,306 | | disease_gene | 9,734,774 |
| disease | 36,753 | | anatomy_gene | 8,787,955 |
| biological_process | 25,754 | | drug_drug | 1,345,376 |
| phenotype | 19,341 | | phenotype_gene | 793,279 |
| drug | 18,640 | | gene_gene | 327,924 |
| anatomy | 13,120 | | drug_disease | 70,380 |
| molecular_function | 10,161 | | drug_gene | 36,611 |
| cellular_component | 4,052 | | pathway_gene | 46,977 |
| pathway | 2,805 | | … | |
| exposure | 881 | | | |

- **Parquet layout.** `nodes/<type>.parquet` has `id` and a `properties` struct. `edges/<a>_<b>.parquet` has
  `from`, `to`, `relation` and `properties`. The `properties` struct carries the provenance: `sources.direct`,
  `sources.indirect`, `reference_ids` (NCT and PMID ids), `highest_clinical_trial_phase`, `evidence_score`,
  `relation_assertions` and `relation_conflict`.
- **Neo4j shape.** `scripts/03_build_import.py` turns that into bulk-import CSVs. Labels are readable (`Drug`,
  `Gene`, `Disease`, …). The relationship type is the file pair (`DRUG_GENE`, `DRUG_DISEASE`, …). The
  fine-grained OptimusKG relation (`INHIBITOR`, `INDICATION`, `CONTRAINDICATION`, `OFF_LABEL_USE`, …) is the
  `relation` property. `neo4j/import_args.txt` is the exact `neo4j-admin import` argument list, and the CSVs in
  `neo4j/import_csv/` are mounted at `/csv` in the container. `neo4j/data/` is the already-built store.
- **Concepts.** The same drug or disease appears under several ids (ChEMBL / DrugBank / RxNorm, or
  MONDO / EFO / DOID). Everything downstream, in both the linker and the models, merges nodes with the same
  *(type, normalised name)* into one **concept**. That way, a drug "indicated" under one id is not counted as
  "repurposed" under its twin id. This is done in `src/txgnn/graph_data.py::build`.
- **Extra layers** (`src/repurpose/layers.py`, files in `data/layers/`):
  - STRING: weighted PPI.
  - Hetionet: BindingDB-derived binding.
  - PrimeKG.
  - UniProt: sequence, domains and curated binding sites.
  - MONDO.
  - repoDB: the benchmark of approved and failed repurposings.
  - B3DB and TDC: held-out physics validation.

  They are joined only on shared identifiers or controlled vocabulary, never on free-text names. The point is
  independence: agreement between separately curated graphs counts as evidence.

---

## 3. From a question to an answer (retrieval path)

`src/trag/`, orchestrated by `pipeline.py`:

1. `nlu.py` runs deterministic language understanding first. It handles lay terms, exclusions ("other than X"),
   filters ("only approved", "phase 3", "top 5") and a 26-intent regex router.
2. `extractor.py` runs the local LLM (TxGemma, served by llama.cpp), which only sees the cleaned core of the
   question and answers in a JSON schema. `reconcile()` corrects the intent when the KG says an entity is a
   different type.
3. `linker.py` links entity text to KG ids: exact, then alias, then fuzzy plus an embedding rerank. It returns
   the merged id group for a concept.
4. `templates.py` holds 26 parameterised, read-only Cypher templates that take ids only. **The main path never
   uses free-form text-to-Cypher.** Retrieval is meant to be precise.
5. `graph.py` is the safety validator: a read-only session, write and admin statements rejected, a
   label/relationship whitelist, a mandatory `LIMIT`, `EXPLAIN` and a timeout. It also guards the fallback path.
6. The result is an evidence list. Each line already carries its provenance: `sources:`, `refs:`, phase, score.
7. `statement()` returns a plain answer instantly with no LLM, and the LLM only polishes it afterwards.

---

## 4. The GNN (TxGNN re-implementation) — `src/txgnn/`

A pure-PyTorch re-implementation of TxGNN (Huang et al., Nature Medicine 2024). The official package needs DGL
and an old torch, which can't run on this aarch64 / CUDA 13 box. Its published weights are for PrimeKG, not
OptimusKG.

| file | role |
|---|---|
| `graph_data.py` | parquet → integer-indexed heterogeneous graph over concepts. It caps `disease_gene` (200 per disease, evidence ≥ 0.3) and `anatomy_gene` (2000 per anatomy), and also returns the drug→disease labels (`INDICATION` / `OFF_LABEL_USE` are positives, `CONTRAINDICATION` are negatives). |
| `model.py` | `RGCN` encoder: a 128-d node embedding, 2 layers, per-relation weight matrices, mean aggregation, LayerNorm. `TxGNN` adds a **DistMult decoder** (one learned vector per relation), plus a **zero-shot disease module** that mixes in the embeddings of *similar* diseases, gated by how few known drugs the disease has. |
| `train.py` | Phase 1 pretrains on **all-relation link prediction**. Phase 2 fine-tunes on drug→disease indication and contraindication. The `--mode` option is `random` (random pair split), `zeroshot` (whole diseases held out) or `final` (train on everything). |
| `infer.py` | loads a run directory and ranks drugs for a disease or diseases for a drug, hiding already-known pairs. |

Leak control, which matters:
- Drug→disease **label edges are removed from message passing** (they are what we predict).
- Drug→phenotype and drug→biological-process **indication** edges are also excluded (`LEAK` in `train.py`),
  because they would leak the label.

A run directory (`runs/final_v1/`) holds `h.npy` (concept embeddings), `hz_dis.npy` (disease embeddings after the
zero-shot module), `rel_vec.npy`, `dis_idx.npy`, `drug_idx.npy`, `concepts.pkl` (so the model's concepts map back
to KG ids), the training pairs, `metrics.json` and `model.pt`. **Inference only needs the `.npy` and `.pkl`
files**. `model.pt` is 108 MiB per run and only retraining needs it.

Held-out TxGNN-alone numbers (`runs/random_v1`, `runs/zeroshot_v1`), against popularity and random baselines:

| split | AUROC / disease | AUPRC / disease | popularity AUPRC | random AUPRC |
|---|---|---|---|---|
| random pairs | 0.949 | 0.097 | 0.039 | 0.0009 |
| zero-shot (diseases never seen with a drug) | 0.929 | 0.115 | 0.067 | 0.0021 |

TxGNN is **one channel out of 17** in the composite, called `txgnn`. It is not the product, and on its own it is
weaker than the composite (`docs/TECHNICAL_REPORT.md` §measured numbers). The `txgnn` channel is dropped when no run directory is
supplied.

---

## 5. How the KG becomes evidence — `src/repurpose/`

1. `matrices.py` converts every relation into a sparse operator over concepts and caches it in
   `cache/matrices.pkl`:
   - `DT` / `DTk`: drug × gene, pharmacodynamic and pharmacokinetic.
   - `DG`: disease × gene (`evidence_score`).
   - `GG`: gene × gene interactome.
   - `PG`, `BG`, `MG`, `CG`, `AG`: pathway, GO process, GO function, GO component and anatomy, each × gene.
   - `DP`, `PIND`, `PADR`, `PCON`: disease and drug × phenotype.
   - `IND`, `CON`: drug × disease.
   - `DDO`: disease ontology.
   - `XD`, `XG`: exposure.
2. `channels.py` has the evidence channels (17 in the shipped fit). Each one answers a different biological
   question for a disease over all drugs at once:
   - **Graph channels**: `gene_direct`, `ppi_proximity`, `pathway`, `go_bp`, `go_mf`, `go_cc`, `tissue`,
     `pheno_treat`, `pheno_adr` (counter-evidence), `dis_transfer`, `drug_transfer`, `exposure`, `txgnn`.
   - **Extra-layer channels**: `string_prox`, `het_binds`, `kg_consensus`.
   - **Structure channels**: `chem_similarity` and `domain_share`, which use no graph at all.

   Each channel is **z-scored against a degree-matched null**. Without that, promiscuous drugs and hub genes win
   everywhere.
3. `confound.py` runs 8 explicit ways a KG can fool you, such as a single-source edge or a popularity artefact.
4. `calibrate.py` fits the ensemble, then isotonic and Venn-ABERS calibration, then conformal prediction sets.
   Coverage is Mondrian-normalised and is measured per stratum, because the pooled number hid the problem.
5. `physics.py` and `verify.py` are the last stage: 9 molecule-level tools, each with its own verdict, confidence,
   measured accuracy and limits, plus a stacked verifier that is deliberately stripped of popularity features.
6. `engine.py` serves all of it. `attribution()` names the **actual graph entities** behind every channel:
   the shared genes, interactome bridges, pathways, GO terms and tissues. A reviewer can follow every number back
   to nodes and edges.

---

## 6. Provenance — and how the frontend fetches it

### 6.1 Five tiers (`src/trag/provenance.py`)

| tier | meaning | can answer a factual question? |
|---|---|---|
| T1 CURATED | a curated KG edge with a named source database (DrugBank, DrugCentral, Open Targets) | yes |
| T2 REGISTRY | a ClinicalTrials.gov registration for this exact pair | yes |
| T3 LITERATURE | PubMed co-occurrence: real, but includes negative results and speculation | no, it corroborates |
| T4 DERIVED | multi-hop graph inference (shared pathway, interactome bridge, similar disease) | no |
| T5 MODEL | the calibrated composite or TxGNN score | no, it is a hypothesis about T1–T4 |

Tiers are **never averaged into one number**. If T1 is silent, the answer says so, because "not in the graph"
and "not true" are different statements.

**Literature is deliberately not a model feature.** A pair that is already an indication is already in PubMed,
so using co-occurrence would leak the label. It is scored only *after* ranking (`provenance.corroboration`), and
it is normalised by how much is written about the drug and disease separately. `/api/corroborate` calls
`literature.evidence()` (PubMed E-utilities plus ClinicalTrials.gov v2, no key needed) and returns a score, a
tier, a "known / emerging / unexplored" novelty label and the top papers and trials with links.

### 6.2 Where the provenance lives in the graph

Every edge in Neo4j carries `sources_direct`, `sources_indirect`, `reference_ids` (NCT / PMID),
`highest_clinical_trial_phase`, `evidence_score`, `assertions` and `relation_conflict`. `GET /api/edge?src=&dst=&type=`
returns all of them for one edge, plus the Cypher that produced them.

### 6.3 What the frontend does (`frontend/src/`)

- `api.ts` holds the typed fetch wrappers for every endpoint. It sends a bearer token and has a promise cache
  (`cached()`), so a hover card and a trace never fetch the same thing twice. The helpers `entityInfo`,
  `inducedEdges`, `anchoredEdges` and `nodesById` run small read-only Cypher through `POST /api/cypher`. That
  endpoint goes through the same validator as the pipeline.
- `entities.tsx` parses each evidence line into a typed **Claim** (`edge`, `hypothesis` or `info`). It colours
  every entity mention with the graph's own colours, so the text and the subgraph agree. It assigns a tier
  (`tierOf()`: has sources → CURATED, has an NCT id → REGISTRY, otherwise DERIVED, and hypotheses are MODEL).
  `RefChip` and `refUrl()` turn `NCT…`, `PMID:…` and DOI ids into links to ClinicalTrials.gov, PubMed and doi.org.
  Hovering a mention shows a provenance card with the tier, the sources, the phase, the score and the references.
- `trace.ts::buildTrace()` is the click-through. It resolves a claim into the **exact nodes and edges** it came
  from, in three modes:
  - *Edge claim*: it links both entities to KG ids (`/api/link`), then fetches the induced or anchored edges
    between them and keeps only the edges the claim itself asserts.
  - *Hypothesis* (a model prediction): it pulls `/api/pair` for that drug and disease, keeps only the
    drug→gene, disease→gene, interactome-bridge, drug→disease and phenotype edges that the claim names, and
    returns the steps. Anything it could not find is listed in `missing`, so nothing is silently dropped.
  - *Node*: it returns a light neighbourhood.

  The result is drawn in the graph panel (`GraphCanvas.tsx` for 2D, `Graph3D.tsx` for 3D) with the traced
  nodes and edges highlighted.
- `Answer.tsx` shows the plain statement, the evidence grouped by tier, and the external corroboration.
  `Evidence.tsx` and `Candidates.tsx` show per-candidate evidence, and `PhysicsView.tsx` shows the physics stage.
- Physics findings carry the SMARTS pattern that matched. The server draws the molecule (`/api/depict`, RDKit)
  from the same object the numbers came from, so the picture can't disagree with them. The frontend never
  re-types a SMARTS.

### 6.4 API surface that matters for provenance

| endpoint | returns |
|---|---|
| `POST /api/ask` | answer, intent, linked entities, evidence lines (with sources and refs), the Cypher used |
| `GET /api/link` | name → KG id group |
| `GET /api/edge` | one edge, all provenance properties, and the Cypher |
| `GET /api/subgraph`, `/api/expand` | neighbourhoods for the graph panel |
| `GET /api/pair` | full multi-layer evidence and attribution for one drug–disease hypothesis |
| `GET /api/explain` | drug→gene→disease mechanistic paths with weights |
| `GET /api/corroborate`, `/api/literature` | PubMed and trial evidence, scored and tiered |
| `GET /api/candidates` | calibrated, confounder-screened ranking |
| `GET /api/physics`, `/api/similar`, `/api/protein`, `/api/binding_sites`, `/api/depict*` | the physics and structure stage |
| `GET /api/schema`, `/api/model` | the KG schema, and what model is loaded |

The server is `src/trag/server/app.py` (FastAPI). It also serves the built UI from `frontend/dist`.

---

## 7. Where to read first

1. `src/txgnn/graph_data.py`: how the KG becomes concepts.
2. `src/trag/templates.py` and `pipeline.py`: retrieval.
3. `src/repurpose/channels.py`, then `engine.py::attribution`: the evidence.
4. `src/trag/provenance.py`: the tier rules.
5. `frontend/src/trace.ts` and `entities.tsx`: how the UI proves a claim.
6. `docs/TECHNICAL_REPORT.md`: measured numbers and the honest caveats.

## 8. What not to claim

- Docking and binding free energy are **not** implemented. Binding sites are *curated* UniProt contact
  residues, not detected pockets and not docked poses.
- The composite ranks plausible candidates, and the held-out result is on repoDB. It does not establish efficacy.
- Quote **held-out** physics accuracy, not the small in-sample counts.
