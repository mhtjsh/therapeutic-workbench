# Technical report — Therapeutic Workbench

A research workbench, not a chatbot. A disease goes in; a **calibrated, confounder-screened ranking of all
14,920 drugs** comes out, with the evidence named in every layer of the graph and a probability that means
what it says. Served locally on port 8765.

> **Running it:** see [DEPLOY.md](../DEPLOY.md). `cp .env.example .env`, fill it in, then
> `scripts/00_bootstrap.sh` goes from clone to a serving system in eight idempotent steps.


    scripts/serve_all.sh        →  http://127.0.0.1:8765
    scripts/publish_cloudflare.sh --bg                               (optional public URL)

## The two things that make this different

**1. A physics and verification layer at the end, carrying its own uncertainty.** Most systems stop when the
graph says two nodes are connected. Here that is the *input* to the last stage: a calibrated probability, an
eight-way confounder screen, then nine independent physical checks — druglikeness, ionisation and CNS
exposure, chemotype similarity, property envelope, structural alerts, hERG liability, elimination route,
measured ChEMBL binding, structure availability — each reporting its own verdict, confidence and
**limits**, adjudicated without hiding disagreement. Uncertainty widens when the
ranking is diffuse (the top-k/top-p idea from LLM sampling) and when the tools conflict.

**2. Evidence that accretes.** Independently curated graphs are merged on shared identifiers, and agreement
between them is treated as real corroboration while a single-source claim is flagged as such. Live PubMed and
ClinicalTrials.gov sit on top under a strict precedence, deliberately *outside* the model so they can
corroborate a prediction the model made without them.

## What it does

**1. Retrieval (RAG).** Question → intent + entities (TxGemma, JSON-schema-constrained) → entity linking
(exact/alias/fuzzy + Qwen3-Embedding rerank, id-group merge) → **parameterised read-only Cypher templates** →
evidence with provenance → grounded answer. No free-form text2cypher except as a validated fallback.

**2. Repurposing.** Not one heuristic — a composite over **every layer in the graph**:

| channel | question it asks |
|---|---|
| `gene_direct` | are the drug's targets the disease's genes? (idf-weighted: hub genes count less) |
| `ppi_proximity` | do its targets sit next to disease genes in the interactome? (network proximity) |
| `pathway` / `go_bp` / `go_mf` / `go_cc` | shared Reactome pathways, GO process/function/component |
| `tissue` | are its targets expressed where the disease genes are? |
| `pheno_treat` | is it already indicated for the disease's own symptoms? |
| `pheno_adr` | does it **cause** those symptoms? (counter-evidence) |
| `dis_transfer` | is it used in diseases similar to this one? (gene + phenotype similarity) |
| `drug_transfer` | is it similar to the drugs that already treat it? |
| `exposure` | does it touch genes linked to the disease's environmental exposures? |
| `txgnn` | TxGNN-style graph foundation model (PyTorch re-implementation, trained here) |

Channels are fused by an **ensemble** (XGBoost + logistic, rank-averaged). Trees capture interactions the
linear model cannot; the linear model stops the trees memorising the degree prior. Measured on a common split:
ensemble AUPRC 0.269 > gbm 0.258 > logistic 0.227. On the ZERO-SHOT split the ensemble is slightly *worse*
(0.197 vs 0.208) - trees overfit the training diseases' structure - so the linear model is kept for that mode.

### Search strategies (`src/repurpose/strategies.py`)
Composable masks over the candidate set, each answering a question a researcher actually asks. Strategies never
touch the evidence or the probability, so calibration stays valid on whatever subset survives:
`source_area` (cross-domain: "best drug for IBD **from cardiac pathology**" - 1,806 cardiovascular drugs),
`cns_penetrant` (MW<=400, logP 1-4, TPSA<=90), `off_patent` (pre-2005), `small_molecule` / `biologic`,
`safety_first`, `untried`, `mechanism_echo`, `orthogonal`.

**3. Confounding control.** Every channel is z-scored against a **degree-matched null**, and each candidate is
tested for: `degree_prior` (rank explained by popularity alone), `ontology_leak` (a parent/child disease already
lists it), `comorbidity` (one similar disease carries all the transfer evidence — a backdoor path), `hub_gene`,
`single_channel`, `adr_conflict`, `contraindicated`. Flags are shown and multiply a trust factor into the score.

**4. Calibration + decision.** Logistic combiner → **isotonic calibration** → **label-conditional conformal**
→ **decision policy** (REINFORCE warm-started from the analytic Bayes rule for an explicit research utility:
one confirmed repurposing is worth 200 wasted follow-ups, `TRAG_REWARD`).

## How to read these numbers (important)

**AUPRC on a ranking task and AUPRC on a balanced task are different quantities with the same name.**
TxGNN's headline 0.913 (Huang et al., *Nat Med* 2024) is computed against **one sampled negative per positive**
— see `TxGNN.py`, `evaluate_graph_construct(self.df_test, self.G, 'fix_dst', 1, ...)` with `k=1`
(https://github.com/mims-harvard/TxGNN). On a 1:1 set, chance is AUPRC ≈ 0.5, so 0.913 is a ~1.8× lift over
chance. Everything below is **full ranking over every candidate**, where chance is the positive prevalence
(~1 in 369). Do not compare the two directly.

The one published protocol that matches ours is the **multiscale interactome**
(Ruiz, Gao, Zitnik, Leskovec, *Nat Commun* 2021, DOI 10.1038/s41467-021-21770-8), which ranks every drug per
disease and reports median AUROC / mean AP / mean Recall@50 = **0.705 / 0.091 / 0.347** over 1,661 drugs.
We report the same triple over a 9× larger pool. Caveat honestly: different KG, different indication set, and
MSI holds out drugs where we hold out diseases.

## Measured results (held-out diseases, ranking all 14,920 drugs)

Ordinary disease split (`cache/combiner.json`, 900/200/200 diseases, base rate 1 in 369):

Reported in MSI's metric triple so the comparison is explicit (median AUROC / mean AP / mean Recall@50):

| method | med AUROC | mean AP | R@50 | R@100 | median rank |
|---|---|---|---|---|---|
| **composite (ensemble)** | **0.993** | **0.2762** | **0.510** | **0.653** | **51** |
| dis_transfer | 0.728 | 0.0791 | 0.194 | 0.258 | 853 |
| degree prior | 0.941 | 0.0775 | 0.175 | 0.264 | 418 |
| txgnn (z-scored) | 0.956 | 0.0282 | 0.055 | 0.126 | 504 |
| gene_direct | 0.599 | 0.0328 | 0.078 | 0.118 | 5985 |
| random | 0.494 | 0.0027 | 0.002 | 0.004 | 7504 |
| *MSI, published (1,661 drugs)* | *0.705* | *0.091* | *0.347* | — | — |

**Read AP, not AUROC.** At a 1-in-369 base rate AUROC is nearly uninformative — the degree prior alone scores
0.941, and Rephetio reported the same trap (prior AUROC 0.979 in-sample collapsing to 0.541 externally). Mean
AP is the metric that separates methods here. On AP we are ~3.0× MSI and ~3.5× the degree prior, over a 9×
larger candidate pool. Caveat: different KG, different indication set, and MSI holds out drugs where we hold
out diseases, so this is indicative rather than a controlled comparison.

**Zero-shot** (`cache/combiner_zeroshot.json`): TxGNN never saw a single drug for these 147 diseases —
composite med AUROC 0.962 / mean AP **0.2078** / R@50 0.387, median rank 118, vs degree prior 0.949 / 0.0833 /
0.172. The ensemble is marginally *worse* zero-shot (AP 0.1971) — trees overfit the training diseases'
structure — so the linear combiner is kept for that mode.

**Drug → disease** (`cache/combiner_drug.json`): new indications for a held-out drug, ranking all 36,441
disease nodes. The model is shown HALF of the drug's recorded indications and scored on the other half —
without that split, the drug's own indications leak into the similarity profile that predicts them and AUPRC
is inflated from 0.58 to 0.85. Corrected: composite AUPRC **0.583**, R@50 0.985, median rank 4, vs TxGNN
alone 0.123 and degree prior 0.085. 18,601 GWAS *measurement traits* (therapeutic area EFO_0001444,
"orotic acid measurement") are excluded from candidates — they are graph context, not treatable indications.

Calibration: ECE **0.618 → 0.00081** after isotonic; Brier 0.00210.
Conformal coverage, after the stratified+normalised fix below: **0.960 at a 0.95 target, 0.908 at 0.90,
0.791 at 0.80**, and every difficulty band within 0.003–0.026 of nominal. It errs slightly conservative,
which is the safe direction. (Before the fix: 0.850 / 0.803 / 0.720, with bands ranging 0.741–0.990.)
Decision policy utility +0.302/pair vs −0.023 for always-discard; PRIORITISE precision 2.5–5% against a
0.15–0.27% base rate (≈20–35× enrichment). The learned policy adds ~0.000 over its analytic warm start —
the economics, not the RL, do the work.

TxGNN alone (its own held-out split): AUPRC 0.097 random-split / 0.115 zero-shot, vs 0.039 / 0.068 popularity.

## Natural-language understanding
A deterministic NLU layer (`src/trag/nlu.py`) runs BEFORE the model, so the hard parts are testable without a
GPU: colloquial terms ("sugar"->diabetes, "BP"->hypertension, "fits"->seizure), exclusion clauses ("other than
obesity and sugar"), filters ("only approved", "phase 3 or above", "top 5"), stage qualifiers, target classes
("kinases"), cross-domain source areas ("from cardiac pathology"), and a 26-intent high-precision regex router.
The model only sees the cleaned core and only supplies entity spans. Rules-only accuracy on
`eval/hard_nl.jsonl` (40 deliberately tricky questions): **intent 39/40, exclusions 5/5, filters 4/4**; the
remaining case is fixed at runtime by the KG-type reconciler. End-to-end with the LLM, entity linking 17/20.

Worked example — *"semaglutide is used for which diseases other than obesity and sugar?"* returns Alzheimer
disease (NCT04777409), coronary artery disease (NCT05071417), NASH/NAFLD, Parkinson disease and alcohol
dependence, with obesity and diabetes filtered out.

## Ontology roll-up — a retrieval trap, and what we do about it
"Best drug for IBD" used to return PHENYLEPHRINE, PRAMOXINE and ZINC ACETATE — hemorrhoid-cream ingredients.
None of it was hallucination: EFO lists **proctitis and appendicitis as children of inflammatory bowel
disease**, the template unioned direct subtypes, and a DrugCentral label record for proctitis then read as a
record for IBD. Three compounding defects, all fixed in `disease_drugs`:

| defect | fix |
|---|---|
| subtype record indistinguishable from a direct one | rows carry `direct` / `via` separately; a subtype-only row is printed as `proctitis (subtype of inflammatory bowel disease)` and sorts last. The frontend anchors such a claim to the **subtype** node, not the asked disease |
| `ORDER BY phase DESC` put NULL first (Neo4j sorts nulls first under DESC), so every phase-less DrugCentral row outranked phase-4 Open Targets records | explicit strength key: a DrugCentral **label** indication counts as approved use (4.0), otherwise `coalesce(phase, -1)`; then not-withdrawn, then source count |
| a label edge and a `CONTRAINDICATION` edge to the same disease could both exist and only the first was shown | `conflict` flag; PHENYLEPHRINE is contraindicated in IBD and is now marked and demoted |

Each row also reports whether a drug target is a gene with Open Targets association **≥ 0.3** to the disease —
a mechanistic bridge rather than a bare label. Honest caveat: Open Targets folds known-drug (ChEMBL) evidence
into that score, so the bridge partly echoes the label and is shown as context, never as independent proof.

**A named disease can now be the cross-domain source.** `parse_source` previously only matched a fixed area
map (`cardiac` → cardiovascular disease), so *"best drug for IBD from rheumatoid arthritis pathology"* silently
dropped the clause and degenerated into a plain lookup. A named disease is now linked as the source area, and
because the ranker deliberately excludes drugs already indicated for the target, a separate **bridge query**
returns the drugs recorded for *both* diseases — ranked by a target gene associated with both, which puts
anti-TNF and JAK inhibitors above the broad corticosteroids that share only NR3C1. Those are curated records,
listed before the hypotheses, never mixed with them.

**Narrative guard.** `approved` in the graph is a property of the **drug**, not of the pair. `check_answer`
now warns whenever the model writes "approved for \<disease\>" or names a subtype-only record, because the
evidence cannot carry either claim.

*Honest regression:* one gold case (`BUFORMIN` expected in the top 30 for type 2 diabetes) now fails. BUFORMIN
is a **withdrawn** biguanide whose only record is a single-source DrugCentral label with no trial phase; it
ranked 30th purely because NULL sorted first, and now ranks 95th. The gold expectation encoded the old bug.
It is left failing rather than rewritten to match.

## Layout
```
scripts/01..04      OptimusKG download → neo4j-admin CSV → Neo4j + indexes
src/txgnn/train.py  TxGNN training (random / zeroshot / final splits); see §retrain in DEPLOY.md
scripts/21,22       fit composite (combiner → isotonic → conformal → policy); fit the independent verifier
scripts/23          validate every physics tool (BBB, druglikeness, hERG, ECCS clearance, structural
                    alerts) against textbook answers; writes cache/physics_accuracy.json
scripts/30,31       external layers (STRING/Hetionet/PrimeKG); repoDB + MONDO SSSOM → cache/repodb.pkl
scripts/32,33       external validation on repoDB; AP under stricter definitions of "positive"
scripts/34          which signal separates approved from failed - the probe that found physics is the only one
scripts/35          validate the chemical layer (drug classes, salt forms, unrelated pairs)
scripts/36,37       UniProt proteome download; validate the protein layer on known off-target families
scripts/39,40       B3DB download; BBB tool held out on 7,805 compounds
scripts/45          3D graph driven in a real browser; every gesture checked by pixel diff
scripts/41          build the scientist handoff PDF from docs/handoff.html
scripts/42,43       TDC benchmark download; held-out accuracy for herg / descriptors / ionization
scripts/44          anchor set: the celebrated repurposings + all repoDB approved pairs, own edge hidden
scripts/serve_all.sh  Neo4j + llama-server (127.0.0.1) + workbench (Tailscale IP)
src/trag/           RAG: graph, linker, templates, extractor, llm, pipeline, server/
src/txgnn/          graph_data, model (RGCN+DistMult+zero-shot module), train, infer
src/repurpose/      matrices, channels, confound, calibrate, engine, physics, verify, layers,
                    chem (fingerprints + notation resolver), proteins (UniProt sequence/domain + alignment)
frontend/           React + Vite workbench; Cytoscape 2D canvas + WebGL 3D scene (Graph3D.tsx)
```

## Baselines and prior art
- **MSI** (DOI 10.1038/s41467-021-21770-8) — the protocol-matched comparison; see above.
- **Rephetio / Hetionet** (DOI 10.7554/eLife.26726) — got to degree-confounder control first, in 2017, with
  degree-preserving network permutation and an explicit prior term. Our treatment of the degree prior as a
  feature rather than something to z-score away follows them. Their result is the warning that justifies it:
  a pure degree prior scores AUROC 0.979 in-sample and **0.541** on external validation.
- **KG-bench** (DOI 10.1093/bioinformatics/btag159) — time-split Open Targets; shows a GCN with *no node
  features* reaches AUC 0.82 from degree alone.
- **Data-leakage benchmark** (DOI 10.1093/bioinformatics/btag608) — published KGE numbers fall by one to two
  orders of magnitude under honest splits.
- **Retrieval is not novel.** OptimusKG ships its own NL MCP bundle from the same lab
  (https://github.com/mims-harvard/OptimusKG/blob/main/mcpb/README.md); KG-RAG/SPOKE
  (DOI 10.1093/bioinformatics/btae560) and text-to-Cypher on PrimeKG (DOI 10.3233/SHTI261000) precede us.
  What is ours is the typed-intent router, the NLU front-end, and the coupling to a calibrated predictor.
- **Conformal prediction in KG repurposing is NOT ours.** Farquhar, *"Calibrated uncertainty for computational
  drug repurposing via conformal prediction on the Open Targets knowledge graph"* (SSRN 6669645, preprint, not
  peer reviewed; code at https://github.com/hayden-farquhar/conformal-drug-repurposing) states it first and
  explicitly: *"First conformal prediction framework for knowledge-graph drug repurposing."* 6.4M Open Targets
  pairs, 30 features, XGBoost AUROC 0.906 (beats GraphSAGE 0.833, logistic 0.795), **91.1% empirical coverage
  at a 90% nominal level**, mean set size 1.09, 91% singletons, Mondrian conformal across seven therapeutic
  areas (87.8–100%), exchangeability permutation p = 0.514. **Any claim that we are first to use conformal
  prediction in drug repurposing is false and must not be made.**

  What remains genuinely ours, after reading it:
  * **Calibration AND conformal, not conformal instead of calibration.** Farquhar names Platt and isotonic
    once, to dismiss them as lacking finite-sample guarantees, and reports no ECE and no reliability curve.
    We do both: isotonic with ECE 0.00081, Cox slope, Spiegelhalter z, and a decision-region check.
  * **Label-conditional** conformal (stratified on the positive class). Theirs is **group**-conditional,
    stratified by therapeutic area. Different axis, both legitimately Mondrian.
  * **Confounder control.** The words "confound" and "popularity" do not appear in their paper; degree
    centrality is used as a *feature*, not as a bias to correct. We z-score against a degree-matched null and
    flag eight confounders per prediction.
  * **Full-ranking evaluation.** Their test set is 504 pairs / 84 positives with negatives sampled **5:1**;
    AUROC 0.906 is on that balanced-ish set. We rank all 14,920 drugs at a ~1-in-369 base rate.
  * Physics verification, multi-layer evidence attribution, and the natural-language interface have no
    counterpart there.

  Where they are **ahead of us**: their coverage is better behaved (91.1% vs our 90%-nominal 85.4% in the
  disease direction; our drug direction is 93.1%), and they use a **strict temporal split** — train on evidence
  ≤2019, calibrate 2020–2022, test on 2023–2025 FDA approvals. That is a harder and more honest protocol than
  our random disease hold-out, and we should adopt it.

## External KG layers — and an honest negative result
Three further graphs are merged onto the same concept space (`src/repurpose/layers.py`), joined only on shared
identifiers (Ensembl/Entrez gene, DrugBank/ChEMBL drug, MONDO/DOID disease) or on HGNC gene SYMBOL, which is
controlled vocabulary. Free-text names are never used as a key.

| layer | what it adds | mapped |
|---|---|---|
| **STRING v12.0** (CC-BY) | *weighted* human PPI — OptimusKG's GENE_GENE is unweighted, so a hub partner and a specific one currently count the same | 19,687 proteins, 927,198 edges; **1.68M edges OptimusKG does not have** |
| **Hetionet v1.0** (Himmelstein, *eLife* 2017, CC0) | independently curated; `Compound-binds-Gene` comes from BindingDB — *measured* binding | 527,530 of 2,250,197 edges mapped |
| **PrimeKG** (doi:10.7910/DVN/IXA7BM) | the graph published benchmarks use — our comparability target | downloaded, not yet merged |

**Independence check.** Hetionet's binding edges overlap OptimusKG's drug–gene edges by only **13.7%**
(4,519 shared, 6,229 new). Two graphs agreeing is real corroboration; one graph asserting something twice is
one curator counted twice. This is what gives the `single_source` confounder flag something to check against.

**But it does not improve ranking.** Measured A/B on the same 260 train / 100 test diseases:

| | mean AP | R@50 | median rank |
|---|---|---|---|
| without external layers | 0.2451 | 0.471 | 76 |
| with STRING + Hetionet | 0.2485 | 0.472 | **79** |

+1.4% on AP, no change in R@50, and median rank slightly *worse* — within noise. The existing channels already
carry the signal, and the gene-level channels were weak to begin with (`gene_direct` AP 0.033). The layers earn
their place as **corroboration and confounder evidence**, not as accuracy. Reporting this the other way round
would be dishonest.

## Physics / physical-chemistry arsenal (`src/repurpose/physics.py`)
A hypothesis that the graph likes still has to be physically possible. Nine tools, each reporting its own
verdict, confidence and **limits**, adjudicated without hiding disagreement (`GET /api/physics`):

| tool | what it is | weight | when |
|---|---|---|---|
| `descriptors` | RDKit MW/cLogP/TPSA/HBD/HBA/Fsp3/QED + Lipinski, Veber, Egan, Ghose | **0.833** (5/6) | always |
| `toxicophore` | PAINS / Brenk / NIH catalogues + 14 reactive-metabolite alerts | 0.50 — 13/13, but that validates the *instrument*, so it earns no vote weight | always |
| `herg` | basic centre + cLogP hERG risk rule, scored on clinical QT history | **0.931** (27/29) | always |
| `clearance` | ECCS (Varma 2015): which organ eliminates it | **never votes** — 22/22, but a route is not a quality judgement | always |
| `ionization` | ionisable-group SMARTS → logD(7.4), CNS-MPO, BBB verdict | **0.968** (30/31) | always |
| `chemotype` | Morgan/Tanimoto vs drugs already used for the disease | 0.70 | always |
| `measured_affinity` | ChEMBL Ki/Kd/IC50/EC50 — measured biophysics, not a score | 0.90 | on demand |
| `structure` | AlphaFold pLDDT + PDB availability; *gates* structure-based reasoning | 0.60 | on demand |

**Every candidate carries a physical verdict, not just the one you click.** The seven offline tools cost
~3.5 ms per drug in total, so they run inside the ranker for every candidate; the two that call ChEMBL and
AlphaFold stay on demand. A weight is the tool's **measured** accuracy, read from `cache/physics_accuracy.json`, which
only `scripts/23_validate_physics.py` writes — change a heuristic without re-validating and the tool honestly
reports "not validated" and its vote is weighted down to 0.5 instead of keeping a number it has not earned.

When a candidate **cannot** be checked it says so and why — `biologic` (these tools model small molecules) or
`no structure recorded`. That is never left blank: for an inflammatory disease the strongest candidates are
antibodies, and silence next to adalimumab would read as a negative verdict rather than a missing instrument.

A CNS verdict is only raised for diseases where reaching the brain is part of the job (therapeutic area
`EFO_0000618` nervous system or `MONDO_0002025` psychiatric). "Will not cross the blood–brain barrier" on an
IBD candidate is noise, and noise in the flags teaches a reader to ignore the flag that matters.

### What the ionisation tool got wrong, and what fixed it
The first version scored **11/13** — and that number was flattering. It matched acid/base groups with
**regexes over the SMILES string**, which missed the piperidine of donepezil and of haloperidol and the
pyrrolidine of nicotine entirely: those three "passed" the BBB check only because no base was detected and
no penalty was applied. Meanwhile it matched galantamine's N-methyl, charged it a full pKa-9 penalty, and
called a textbook CNS drug too hydrophilic. The 13-drug validation set contained no salt forms and no basic
amines, so none of this was visible.

| fix | why |
|---|---|
| real RDKit **SMARTS** per ionisable class, each with its class pKa | one representative pKa for "basic" is wrong by orders of magnitude: an aliphatic amine (9.5) is protonated at pH 7.4, a pyridine (5.2) or aniline (4.6) is not |
| **salt stripping** to the largest organic fragment | the graph stores many drugs as salts; `donepezil` and `donepezil hydrochloride` got **opposite** CNS verdicts from the same molecule |
| verdict led by **CNS-MPO**, not a hard logD window | a basic amine has a low logD at pH 7.4 and still reaches the brain — the window failed 8 textbook CNS drugs |
| two absolute disqualifiers: permanent cation, anionic acid | mechanism rather than score — a quaternary ammonium cannot diffuse at any pH, and an acid anionic at 7.4 is largely excluded from the brain |

Re-measured on **31** drugs that now include salt forms, basic amines, acids and a permanent cation:
**30/31 (96.8%)**. The single remaining miss is **domperidone** — physicochemically fine but a P-glycoprotein
efflux substrate, which no descriptor can see. Honest caveat: the MPO cutoff (0.67) was chosen on this set,
where 0.65–0.70 is a flat plateau, so 30/31 is **in-sample** — a check that the tool reproduces textbook
answers, not a held-out estimate. Druglikeness is 5/6; the standing miss is cyclosporine A, the canonical
Lipinski exception.

**No docking and no binding free energy.** Those need a receptor structure, a force field and conformer
sampling; inventing the number without them would be worse than silence. `structure` reports whether doing it
could ever be justified. The `ionization` tool's two known failure modes are documented from its validation:
very small hydrophilic molecules that cross anyway (caffeine) and P-glycoprotein efflux substrates that do not
(domperidone) — no descriptor can see efflux.

Worked check: donepezil + Alzheimer's → correctly selects **ACHE** (its real target), pLDDT 92.9, drug-like,
CNS-exposed — and `donepezil hydrochloride` now returns the identical logD 2.26 / MPO 0.80, which it did not
before salt stripping. metformin + Alzheimer's → physics 0.45, "unlikely to reach the CNS at useful
concentration — and this disease needs a drug that reaches the brain", even though the graph ranks it first.
That tension is surfaced, not averaged away.

### Drug-level comparison — the physics layer as its own prediction surface (`GET /api/compare`)
The ranker asks whether the *graph* connects a drug to a disease. This panel asks the orthogonal question
with no graph in it: **as a molecule, is this the same kind of thing as what already works here?**

`property_envelope` builds a per-property envelope (median / MAD and the 10th–90th percentile) from every
drug the graph records for the disease **that has a structure**, then places the candidate in it property by
property — MW, cLogP, TPSA, HBD, HBA, rotatable bonds, Fsp3, QED — alongside its SMILES, its ionisable
groups and logD(7.4). Worked check on inflammatory bowel disease (34 reference structures): **tofacitinib
0.875 inside**, aspirin 0.75, **everolimus 0.50 — outside on MW, TPSA, HBA and QED**, and adalimumab
reported as a biologic with no structure to compare rather than scored.

It is deliberately **descriptive, not predictive**, and the UI says so: being outside the envelope is also
exactly how a genuinely new chemotype looks, and the reference set is only what this graph records *with a
structure*, so biologics are invisible to every number in it.

### Uncertainty from a diffuse ranking
`nucleus_uncertainty()` applies the top-k / top-p idea from LLM sampling to the candidate distribution: the
nucleus size at `top_p`, the normalised entropy over `top_k`, and the first-vs-second margin. A flat ranking
means the model is not discriminating, so confidence is discounted — measured: 0.298 → 0.156 when the same
tool verdicts sit on a flat ranking instead of a peaked one. `GET /api/uncertainty?disease=`.

## External validation on repoDB — real negatives, and what they say about the labels

Every number above comes from held-out edges of the same graph that trained the model, scored against
negatives we *assumed*. **repoDB** (Brown & Patel, *Sci Data* 2017, DOI 10.1038/sdata.2017.29) exists to end
that assumption: 6,677 approved drug–indication pairs and **4,123 pairs that went into a human trial and did
not come out approved** (Terminated / Withdrawn / Suspended). A failed pair is a negative somebody paid for.

**Getting it.** All three historical repoDB download URLs now 404. The live app serves the table through a
Shiny `downloadHandler` — a button, with no static URL behind it. We did not drive the button: the author's
own repository ships `Shiny_Application/data/shiny.RData`, which *is* the object that handler reads, and
`server.R` shows the handler is a column subset of it. `scripts/31_build_repodb.py` reproduces that subset
and the row counts match the paper exactly (6,677 / 2,877 / 662 / 584), so this is the published dataset and
not a re-derivation. `scripts/30_download_repodb.sh` fetches it.

**Landing it on our concepts — identifiers only.** DrugBank accession for drugs, UMLS CUI for indications,
bridged to EFO/MONDO/Orphanet/DOID through MONDO's own SSSOM table (`skos:exactMatch` / `owl:equivalentClass`
only). repoDB's indication names are UMLS preferred terms and ours are ontology labels; joining those as
strings would be the free-text join this project refuses everywhere else — "Diabetes Mellitus, Non-Insulin-
Dependent" against "type 2 diabetes mellitus" shows why. The MONDO bridge raises the CUI index from 8,698 to
13,132 concepts. **4,582 of 10,800 repoDB rows (42.4%) map at both ends**; the other 58% are reported as
unmapped, never rescued by name. After the concept merge: 3,139 approved pairs and 1,039 failed pairs.

### The one number that goes our way
**94.7% of repoDB's approved pairs (2,973/3,139) are already OptimusKG indications.** An independently
curated gold standard agrees with our positive labels almost everywhere they overlap. That is the first
external check this project has passed.

### The three that do not
| | what it asks | composite | degree prior |
|---|---|---|---|
| **T1** | approved (3,139) vs failed (1,039), everything that mapped | AUROC **0.559**, AP 0.788 | AUROC 0.337, AP 0.685 |
| **T2** | *within pairs OptimusKG itself calls INDICATION*: approved (2,973) vs failed (550) | AUROC **0.496** | AUROC 0.296 |
| **T3** | median position of a failed drug in the full 14,920-drug ranking | **0.992** (true indications 0.995, unknown drugs 0.499) | 0.987 |

**T2 is chance.** Given two drugs the graph endorses equally for a disease — one that was approved, one that
was terminated — the composite cannot tell them apart (0.496 against a chance of 0.500; median percentile
0.998 vs 0.997). The degree prior is *inverted* at 0.296, which is its own small finding: the drugs that fail
are the **more** popular ones, because blockbusters get trialled for everything. So the composite is at least
not reading popularity here. It is reading nothing.

**T3 is the uncomfortable one.** A drug that was tried for a disease and failed sits at percentile **0.992**,
where true indications sit (0.995), while the unknown drugs we *call* negatives sit at 0.499. AUROC
failure-vs-unknown is 0.938 — but the degree prior alone gets 0.914, so most of that gap is popularity, not
biology.

Read charitably, T3 says the ranker nominates the same compounds human investigators thought worth a trial —
which is what a hypothesis generator is for, and no trial list was ever shown to it. Read strictly, it says
the model ranks *plausibility of being tried*, and has no signal for *whether it worked*. **T2 settles which
reading is right: there is no efficacy signal in the score.** The ranker is a trial-worthiness model. That is
still useful and it is not what the headline AP sounds like.

### The anchor set — would it have found the ones everyone knows about?
Every metric above is an average over hundreds of held-out diseases. That is the right way to measure and it
does not answer the question anyone asks first. `scripts/44_anchor_set.py` answers it directly, ranking each
pair **with that drug's own edge for that disease deleted**, plus the ontology family excluded — so the
question is "would we have proposed it", not "can we read it back".

**The celebrated repurposings** (16 listed; 15 resolve in this graph):

| | rank of 14,920 | | | rank |
|---|---|---|---|---|
| sildenafil → pulmonary hypertension | **2** | | rituximab → rheumatoid arthritis | 5 |
| celecoxib → familial adenomatous polyposis | **2** | | duloxetine → fibromyalgia | 6 |
| thalidomide → multiple myeloma | **4** | | amantadine → Parkinson disease | 6 |
| naltrexone → alcohol dependence | 10 | | tofacitinib → ulcerative colitis | 12 |
| minoxidil → alopecia | 14 | | aspirin → myocardial infarction | 23 |
| dexamethasone → COVID-19 | 55 | | zidovudine → HIV | 56 |
| colchicine → coronary artery disease | 306 | | raloxifene → breast cancer | 500 |

**Median rank 10. 11 of 15 in the top 50, 15 of 15 in the top 1,000.**

**The distribution that actually counts** — all **3,139 repoDB approved pairs**, curated by a group with no
connection to this project, each ranked with its own edge hidden:

| | value |
|---|---|
| median rank of 14,920 | **43** |
| quartiles | 11 / 43 / 151 |
| in the top 50 | **53.9%** |
| in the top 200 | 80.2% |
| in the top 1,000 | 96.8% |

**Read both with the caveat the script prints.** The famous list is 16 hand-picked successes with no
failures in it, so it cannot measure accuracy — it is a smoke test against embarrassment, and a system could
ace it and still be useless. Deleting the single edge also does not remove everything: the drug's *other*
indications and the disease's *other* drugs stay, and these pairs are well documented precisely because they
are real, so the graph is rich around them. The repoDB distribution is the number to quote — large,
externally curated, leak-controlled in the way that matters — and it still says nothing about the pairs that
failed, which is what page after page above is about.

### Which signal in the system does know the difference? (`scripts/34_t2_signals.py`)
Before refitting anything, the obvious question: is the information absent from the whole system, or only
from the ranker? Every candidate signal, scored on the **same** 2,973 approved / 550 failed pairs, chance
0.500:

| signal | AUROC | reading |
|---|---|---|
| **DrugCentral label-backed** | 0.951 | **circular — ignore** |
| **trial phase on the edge** | 0.800 | **circular by construction — ignore** |
| physics screen | **0.563** | the only independent signal above chance |
| drug withdrawn | 0.511 | nothing |
| composite (the ranker) | 0.496 | chance |
| verifier (`verify.py`) | 0.460 | slightly *inverted* |
| degree prior | 0.296 | strongly inverted |
| n existing indications | 0.296 | strongly inverted |

**Why the top two rows are thrown away.** repoDB's reproduction scripts are in the author's repository and
say exactly how it was built. `drugcentral.R` takes the approved set from DrugCentral's
`omop_relationship` where `relationship_name == 'indication'` — the same table OptimusKG imports, so
"DrugCentral asserts this edge" *is* the positive label wearing a different hat. `clinicaltrials_gov.R`
takes the failed set from AACT filtered to `PHASE %in% c('Phase 0','Phase 1','Phase 1/Phase 2','Phase 2',
'Phase 2/Phase 3','Phase 3')` — every failure is phase ≤ 3 **by construction**, so a phase feature is
reading the sampling rule. Both numbers measure agreement between two imports of one source. Reporting 0.951
as a result would be the fourth leak in this project's history; it is written down here so it is not
rediscovered as a success later.

**What survives.** The physics screen — descriptors, ionisation and chemotype, no graph in it anywhere and
no trial record — separates approved from failed at **0.563**. Small, but it is the only honest signal above
chance in the table, and it is the part of the system the two novelties are built on. The ranker's own
feature, the degree prior, runs the *wrong way* at 0.296: the drugs that fail are the more popular ones,
because blockbusters get trialled for everything. That inversion is usable signal, but it is a property of
how repoDB was assembled rather than of biology, and a model that exploits it is learning the dataset.

**Conclusion, stated plainly.** The graph-proximity channels carry no efficacy information. Molecular
structure carries a little. Everything else in the table is either the label in disguise or popularity
running backwards. This is what motivates the chemical-structure channel and the protein/peptide layer, and
it is why "train on the real negatives" is not by itself expected to fix anything — there has to be a
feature that differs between the two classes for a combiner to find.

### So is the headline AP just measuring "was a trial run?"
Partly, but not as badly as T2 suggests. OptimusKG's INDICATION relation is overwhelmingly Open Targets'
trial-derived edge — 53,181 of 59,001 edges have `OPEN_TARGETS` as their only direct source and 47,431 cite
`CLINICAL_TRIALS` as the evidence — and only 7,873 (13.3%) reached phase 4:

| highest phase | 1 | 2 | 3 | 4 | other / none |
|---|---|---|---|---|---|
| edges | 12,283 | 20,354 | 13,327 | **7,873** | 5,164 |

`scripts/33_eval_phase_strata.py` re-scores the *same* ranking on the *same* 200 held-out test diseases under
stricter definitions of "positive". Looser-only positives are **removed from the pool, not counted as
negatives** — a phase-2 drug is unknown, not a known failure.

| positive set | diseases | mean positives | mean AP | R@50 | median rank |
|---|---|---|---|---|---|
| any INDICATION *(what we report)* | 200 | 33.9 | 0.2710 | 0.504 | 55 |
| phase ≥ 3 | 150 | 14.4 | **0.3139** | 0.601 | 38 |
| phase 4 | 83 | 10.4 | 0.2946 | 0.627 | 30 |
| DrugCentral label-backed | 77 | 7.4 | **0.3170** | 0.665 | 28 |

AP goes **up**, not down, as the label gets stricter. The composite is not merely detecting that a trial
exists. (The `any` row reproduces the headline 0.2728 to within 0.002 on the identical split, which is what
makes the rest of the column trustworthy. Fewer diseases qualify in the stricter rows, and removing the
looser positives shrinks the pool slightly, so these are not interchangeable with the headline number.)

Both things are true at once: the ranking survives a stricter positive set, **and** it cannot separate a
success from a failure among pairs the graph already likes. The second is the open problem, and the 550
asserted failures are the training signal it has been missing — every one is a pair the ranker is currently
*rewarded* for liking.

## The molecular layer — structure as a source of hypotheses, not just a check on them

The knowledge graph and the literature are the **base layer**. They can only return what a curator already
wrote down. Everything in this section can assert something no curator wrote down, which is the only way the
system is more than a very careful fetch — and the repoDB result above is the evidence that it has to:
every graph-proximity channel scores chance on the one test that asks about efficacy, and the physics
screen, which contains no graph at all, is the only thing above it.

### Chemical structure (`src/repurpose/chem.py`, `GET /api/similar`)
SMILES used to enter this system in exactly one place — physics `chemotype`, scoring a candidate the graph
had already nominated. It is now a retrieval surface of its own.

**Every notation the graph carries, one resolver.** `resolve()` accepts a concept index, DrugBank accession,
ChEMBL id, UNII, CAS number, InChI, InChIKey (full, or the 14-character connectivity block — the right key
for "same scaffold, different salt or stereochemistry"), or a raw SMILES. Identifiers only; a drug is never
looked up by name.

**Four fingerprints, and their disagreement is kept.** Morgan/ECFP4, MACCS structural keys, the RDKit
topological path fingerprint, and the Bemis–Murcko scaffold. Four methods agreeing is corroboration; one
method asserting four times is one method — the same rule `physics.adjudicate` already applies to tools and
`layers.py` applies to knowledge graphs.

**Standardisation, and the bug it kills.** Molecules are desalted *and* neutralised before fingerprinting.
Desalting alone is not enough: the graph stores `omeprazole` as the neutral acid and `omeprazole sodium` as
the anion plus Na⁺, so after stripping the sodium the two still differed by one proton and scored **0.638**;
`atorvastatin` vs `atorvastatin calcium` scored 0.871. Charge state is a property of the formulation, not of
the chemotype. After neutralisation both are **1.000**. (physics.py keeps its own ionisation model untouched
— there, the charge at pH 7.4 is the whole point.)

**Measured** (`scripts/35_validate_chem.py` → `cache/chem_accuracy.json`): **47/50**.

| check | result |
|---|---|
| drug classes whose members must group (statins, PPIs, H2 antagonists, β-blockers, benzodiazepines, tetracyclines, aminoglycosides, fluoroquinolones) | 41/44 |
| a drug vs its own salt — must be the same molecule | **5/5** |
| same clinical use, unrelated chemistry — must stay apart | 1/1 (3 more pairs correctly reported *not comparable*: the partner is a biologic) |

The three family misses are honest chemistry, not bugs: **cimetidine** 0.18 against the other H2 antagonists
(imidazole where they have furan or thiazole), **gentamicin** 0.29 against the other aminoglycosides, and
**nadolol** 0.39. Coverage is **10,112 of 14,920 drugs (67.8%)**; the 1,959 biologics with no SMILES return
`checkable: false` with the reason, never a zero.

### Protein sequence and domain family (`src/repurpose/proteins.py`, `GET /api/protein`, `GET /api/align`)
Source: **UniProt reviewed human proteome (SwissProt), CC-BY 4.0** — 20,429 entries, joined on **accession**
only, which `M["gene_uniprot"]` already carries for 19,411 gene concepts. 19,409 of them match a sequence.
Protein names are never a key; the Hetionet ENTREZ-vs-ENSEMBL merge that mapped 1 edge of 2.25M is the
standing warning.

The prediction rule: **if two proteins are homologous, a drug that binds one plausibly binds the other, so
an indication transfers across the pair without the graph asserting the edge.** Two instruments, because
they answer different questions at different costs:

| instrument | what it is | cost | where it is used |
|---|---|---|---|
| **domain architecture** | Pfam / InterPro assignments. A Pfam family *is* a curated multiple sequence alignment, so joining on it buys the MSA signal over the whole proteome without running one | one sparse product | the `domain_share` **channel** |
| **Needleman–Wunsch** | exact global alignment, BLOSUM62, gap open −11 / extend −1, free end gaps (Biopython `PairwiseAligner`) | ~5 ms a pair | **on demand**, per hypothesis, and for validation |

Exact alignment is on demand for a reason: 3,284 drug targets against 12,470 disease-associated genes is
**41 million alignments**, which is not happening on a contended GPU box. 3,284 of 3,313 drug targets and
12,470 of 12,696 disease genes carry a sequence.

**Measured** (`scripts/37_validate_proteins.py` → `cache/protein_accuracy.json`), on seven families the graph
does *not* assert as edges: alignment score **19/19** related pairs found, **15/15** unrelated pairs
rejected, shared Pfam domain **34/34**. ABL1→KIT/PDGFRA/PDGFRB/SRC/LCK (the imatinib-to-GIST route),
PTGS1↔PTGS2, the β-adrenergic subtypes, the HER family, CYP3A4/3A5/3A7, class-I HDACs, MAO-A↔MAO-B.

**The identity trap, measured rather than asserted.** ABL1 vs KIT aligns at **31.7% identity, score 389**,
sharing PF07714. ABL1 vs serum albumin aligns at **34.4% identity, score 21**, sharing nothing. *Percent
identity ranks the wrong pair higher.* Unrelated proteins routinely align at ~30% identity over a short
stretch. Every surface that reports identity reports the score, the coverage and the shared domains beside
it, and `/api/align` carries that caution in its response.

**Honest limits, printed wherever these numbers appear**
- Global identity is a poor proxy for a shared **binding site**. Two kinases 30% identical can share an ATP
  pocket; two proteins 60% identical can bind nothing in common. Pocket comparison is the right instrument
  and we do not have it.
- A shared Pfam domain means shared **fold**, not shared ligand. Every tyrosine kinase carries PF07714;
  imatinib does not hit every tyrosine kinase.
- Reviewed human proteome only — isoforms, unreviewed entries and non-human targets are absent. A gene
  without an accession scores zero, and that is a **missing measurement, not a negative**.
- 2D fingerprints are blind to stereochemistry. Thalidomide's two enantiomers — one sedative, one teratogen
  — score **1.000**. No ECFP4 result can address chirality.
- Both validation sets are **in-sample**: the thresholds were chosen knowing the classes. These are checks
  that the tools reproduce textbook grouping, not held-out accuracy.

### Conformal coverage, fixed — and why a pooled number hid the problem
Coverage was 8–10 points below nominal, the one calibration number this project lost on. Diagnosing it
properly meant measuring coverage **per stratum**, not pooled, and the per-stratum table immediately
contradicted the obvious hypothesis.

**It was the easy diseases that under-covered, not the rare ones.** Splitting the held-out diseases into
four bands by how many drugs the graph already records for them, at a 90% stated level:

| band (recorded drugs) | pooled | mondrian | normalised | **mondrian + normalised** | test positives |
|---|---|---|---|---|---|
| 0 (1–4) | 0.976 | 0.939 | 0.439 | **0.939** | 82 |
| 1 (5–9) | 0.981 | 0.938 | 0.658 | **0.926** | 257 |
| 2 (10–22) | 0.962 | 0.889 | 0.795 | **0.922** | 424 |
| 3 (23+) | **0.827** | 0.857 | 0.978 | **0.944** | 4,738 |
| *pooled* | *0.847* | *0.865* | *0.941* | ***0.942*** | 5,501 |

Band 3 holds 86% of the test positives, so the pooled number was essentially band 3's number, and the
four-fold spread above it was invisible.

**The cause is mechanical, not statistical.** If a disease has *m* true indications among N = 14,920
candidates, even a *perfect* model puts its worst positive at within-disease percentile 1 − m/N. At m = 200
that ceiling is 0.987; at m = 2 it is 0.9999. Diseases with many recorded drugs therefore have structurally
lower-percentile positives, and any quantile pooled across diseases under-covers them.

**Two fixes, each of which alone makes it worse somewhere else.** Dividing out the structural term — scoring
a drug at rank *r* by **u = r / m**, so a perfect model gives u < 1 whatever m is — rescues band 3 (0.827 →
0.978) and destroys band 0 (0.976 → **0.439**), because with m = 2 a drug at rank 10 scores u = 5. Mondrian
strata alone (compare a disease against calibration positives of comparable *m*) evens things out but still
under-covers. **Doing both** — normalise, then compare within a band of comparable *m* — puts every band
between **0.922 and 0.944** against a 0.90 target: a spread of 0.022 where pooled had 0.154.

It now errs **conservative and uniformly so**, which is the right direction: a set that contains more than
promised is safe, one that contains less is a false guarantee. Also fixed in passing: the p-value used the
plain empirical quantile rather than split conformal's (1 + #{cal ≤ s}) / (n + 1), anti-conservative by
about 1/n — small here, wrong everywhere, free to fix.

**The serving path applies the scheme the model was calibrated with** (`Combiner.pvalues`). It has to: the
normalised schemes calibrate on u, and if the server kept feeding plain percentiles the number on screen
would be compared against a quantile of a different quantity and would look entirely reasonable while
meaning nothing.

**The lesson worth keeping: report coverage per stratum.** A pooled conformal number is an average over
strata that can be wrong in opposite directions, and the stratum carrying most of the mass will dominate it.

### Holding out the rest of the tools — and two more flattering numbers
The B3DB result set the rule: an in-sample figure on a few dozen hand-picked compounds is worth roughly
25 accuracy points of optimism. `scripts/42_validate_physics_heldout.py` applies it to the others, against
Therapeutic Data Commons benchmark sets — one of which, `bbb_martins`, carries a **public leaderboard**, so
a number of ours finally sits next to numbers other people report.

**Read the task column before reading any score.** Two of these three are deliberately *not* the task the
tool was built for, and are reported as related-task measurements rather than as the tool's accuracy.

| tool vs set | n | task | balanced | AUROC | was (in-sample) |
|---|---|---|---|---|---|
| `ionization` vs **bbb_martins** | 2,039 | **same task** | **0.772** | **0.811** | 30/31 = 0.968 |
| `ionization` vs B3DB *(scripts/39)* | 7,805 | **same task** | 0.712 | 0.766 | — |
| `herg` vs TDC herg | 655 | *in-vitro blockade* | 0.628 | 0.673 | 27/29 = 0.931 |
| `herg` vs TDC herg_karim | 13,445 | *in-vitro blockade* | 0.595 | 0.708 | — |
| `descriptors` vs bioavailability | 640 | *oral bioavailability* | 0.540 | 0.679 | 5/6 = 0.833 |

**`ionization` holds up.** Two independent held-out sets, both same-task, land at 0.71–0.77 balanced and
0.77–0.81 AUROC. Published models on the leaderboard split reach 0.85–0.91, so the rule is respectable and
below the state of the art — which is exactly what an honest physicochemical heuristic should look like. Its
vote weight is now the **mean of the two**, 0.742.

**`herg` was the most inflated.** 27/29 in-sample became 0.628 balanced on held-out compounds. The task
genuinely differs — TDC labels in-vitro channel blockade and the tool deliberately targets *clinical* QT
history, because fexofenadine blocks the channel and does not prolong QT in people — so this is not a
like-for-like refutation. But it is the only held-out evidence that exists, and a worse finding came with it:
on the 13,445-compound library the 0.5 threshold gives **specificity 0.285**. It flags four compounds in five.
**The threshold is tuned to marketed drugs and must not be trusted on a general chemical library.** Weight
lowered 0.931 → 0.628.

**`descriptors` is close to vacuous as a classifier.** Sensitivity 0.998, specificity 0.081 — it calls
essentially everything drug-like, which is unsurprising for rule sets built from marketed drugs applied to a
set of marketed drugs. The 5/6 never meant anything. The continuous score carries some signal (AUROC 0.679);
the binary verdict carries almost none. Weight lowered 0.833 → 0.539, which is near 0.5 — *no information* —
and that is the correct answer rather than a harsh one.

**What this costs.** The physics screen's votes are now weighted 0.742 / 0.628 / 0.539 instead of
0.968 / 0.931 / 0.833. Three of the nine tools lost roughly a quarter of their influence on the strength of
evidence that did not exist a day ago. That is the mechanism working as designed: `reliability()` turns
measured accuracy into influence, and the measurement moved.

### The disagreement flag was firing on half the pool — recalibrated
Adding three ADMET tools broke a threshold nobody revisited. `adjudicate()` measured disagreement as
**max − min** over tool scores, with cut-offs of 0.25 and 0.5 chosen when three or four tools ran. With
seven, measured over 592 scorable drugs: **86.5% cleared "partly disagree" and 49.3% cleared "CONFLICT"**.
On the Alzheimer top 20 it was **17 of 20**.

A range over tools whose scores live on different natural scales measures **scale heterogeneity, not
disagreement**. `chemotype` is a 2D Tanimoto to known actives and sits near 0.1 for almost everything;
`toxicophore` sits near 1.0. So the range was nearly always wide, and "a human should look at this" was
printed on half the pool — the exact failure the CNS flags were gated to avoid: *noise in the flags teaches
a reader to ignore the flag that matters*.

Fixed two ways:
- **Weighted standard deviation**, not range — robust to one tool on a different scale, and it does not
  grow with the tool count.
- **The cut-offs are measured, not chosen.** `scripts/23_validate_physics.py` samples real candidates
  across seven diseases (so the chemotype reference sets are real ones) and writes the 75th and 90th
  percentiles of the observed spread into `cache/physics_accuracy.json`. "Partly disagree" therefore *means*
  the top quartile and "CONFLICT" the top decile, by construction — and adding a tool re-calibrates the flag
  instead of silently breaking it. Current values: 0.269 and 0.341 over 532 candidates.

A conflict now also **names the dissenter** (`dissenting_tool`) rather than being an adjective. Alzheimer's
top 15 went from 17/20 CONFLICT to **6 agree, 7 partly disagree, 0 conflict, 2 not assessable** — and the
dissenter, when there is one, is `chemotype`, which is exactly the tool whose scale caused it.

### The first held-out number — and the physics tools were flattering themselves
`ionization` has quoted **30/31 (96.8%)** on passive BBB penetration. That figure is in-sample *twice*: the
31 drugs were hand-picked (and re-picked after the first version's failures), and the CNS-MPO cutoff of 0.67
was chosen on that same set. The README has always said so. Saying so is not measuring it.

**B3DB** (Meng et al., *Sci Data* 2021; github.com/theochem/B3DB) is **7,807 compounds** with BBB+/BBB-
labels from in vivo rodent logBB, brain uptake index and microdialysis. `scripts/39_validate_bbb.py` runs
the tool over all of them **exactly as it ships** — nothing retuned, because a validation script that tunes
the thing it is validating measures nothing.

| | accuracy | balanced | sensitivity | specificity | AUROC of the MPO score |
|---|---|---|---|---|---|
| **held out, all 7,805 scored** | 0.697 | 0.727 | 0.616 | 0.838 | **0.794** |
| **held out, MW ≤ 500** (the scope the tool claims) | 0.691 | **0.712** | 0.660 | 0.765 | 0.766 |
| *in-sample, 31 hand-picked drugs* | *0.968* | — | — | — | — |
| *published ML, for context* | *~0.80* | — | — | — | *0.849–0.905* |
| *Lantern Pharma RADR, TDC split* | *0.94* | — | *0.95* | *0.89* | — |

**96.8% → 71%.** The in-sample figure was flattering by about 25 points. This is the third time in this
project a number that looked good turned out to be an artefact of how it was measured, and the second time
for this exact tool — the version before this one scored 11/13 while matching acid/base groups with regexes
over the SMILES string and missing the piperidine of donepezil entirely.

**The vote weight now follows the honest number.** `reliability()` weights each tool's vote by its measured
accuracy, so `ionization` dropped from **0.968 to 0.712** and the physics adjudication was re-measured
afterwards — the T2 number is **unchanged at 0.589**, which is worth knowing: the result does not depend on
the weight that just moved by a quarter. `cache/physics_accuracy.json` keeps both figures: the held-out one is authoritative and the
31-drug set is retained as what it actually is — a check that the tool reproduces textbook answers, which is
worth knowing and is not an accuracy. `scripts/23_validate_physics.py` reads the B3DB result and prefers it,
so re-running the in-sample script can never quietly restore the flattering figure.

**Read the sensitivity column.** Specificity 0.765 and sensitivity 0.660: the rule is better at rejecting
compounds that do not cross than at finding ones that do. That is the expected failure shape — every route
it cannot see is a route *into* the brain:

| route | modelled? |
|---|---|
| passive diffusion | **yes — this is all it does** |
| carrier-mediated transport (glucose, amino acids) | no |
| receptor-mediated transcytosis (insulin, transferrin) | no |
| adsorptive-mediated transcytosis | no — **and this is the cationic-peptide route** |
| efflux pumps (P-gp) | no — the documented standing miss, domperidone |
| a disrupted, leaky barrier | no — and that is glioma, meningitis, MS, acute injury |

**The same caution now applies to `herg`.** Its 27/29 is in-sample on 29 drugs, exactly the shape of claim
that just collapsed. Treat it as a textbook-reproduction check until it has a held-out set of its own.

*(Pointed at B3DB and the TDC benchmark by Lantern Pharma's predictBBB whitepaper, 2025-07-06. Their model
is proprietary; the datasets and the leaderboard are not, and those were the valuable part. The paper is
also explicit that data for large molecules on active transport is "scarce, less standardized, and often
proprietary" — so there is **no public peptide BBB model to adopt**, and a peptide must keep returning
`checkable: false` with the AMT reason rather than a small-molecule rule applied where it does not hold.)*

### ADMET — absolute molecular criteria (`toxicophore`, `herg`, `clearance`)
The T2 probe said molecular structure is the only place independent signal lives, and the A/B above said
*relative* structure (similarity to a reference set) is not enough. ADMET is the other kind: it judges a
molecule against a fixed standard with no reference set at all. Three tools, each a published method, each
measured, none of them a predicted number dressed up as an instrument.

| tool | method | measured | votes? |
|---|---|---|---|
| `toxicophore` | PAINS (Baell & Holloway 2010), Brenk (2008) and NIH filter catalogues, run as themselves and kept **separate**, plus a 14-alert reactive-metabolite list | **13/13** — but see below | **no** |
| `herg` | the classic two-parameter risk rule: a basic centre protonated at 7.4 plus lipophilic aromatic bulk (Aronov 2005, Jamieson 2006) | **27/29 (93.1%)** on *clinical* QT history | yes, weight 0.931 |
| `clearance` | ECCS (Varma et al., *J Med Chem* 2015): ionisation × MW × permeability → eliminating organ | **22/22 (100%)** | **no** |

All seven offline tools now run on **every** candidate at **3.5 ms a molecule** — faster than the four did
before, because the RDKit filter catalogues are built once instead of per call.

**`herg` is scored against clinical QT history, not in-vitro binding**, and that choice is the point.
Fexofenadine binds hERG and does not prolong QT — it is a zwitterion that barely enters cells — so a tool
graded on binding would call that a success while being useless to anyone deciding whether to progress a
candidate. The intentional blockers stay in the positive set: sotalol and dofetilide block hERG *because
that is their mechanism*, and a tool that misses them is missing a real liability.

Terfenadine (withdrawn for QT) scores risk 0.95; **fexofenadine, its own safe metabolite, scores 0.25**.
That is the distinction the tool exists to make. The two standing misses are atenolol and metoprolol —
basic β-blockers sitting exactly on the 0.5 threshold, because the rule cannot see that their low
lipophilicity keeps them off the channel. The threshold was fixed before scoring and has not been moved.

**A chemistry bug the validation set found.** The first version cleared sotalol, dofetilide and ibutilide —
the three class-III antiarrhythmics. Cause: the zwitterion exemption tested `group type == "acid"`, but
those are **methanesulfonamides (pKa ~10)**, >99% *neutral* at pH 7.4, while fexofenadine's carboxylate
(pKa ~4) is fully ionised. "Nominally acidic" and "anionic at physiological pH" are different questions.
`_ionised()` now tests the pKa, and the same correction was applied to the ECCS charge class. 24/29 → 27/29.

**Measured accuracy and voting rights are kept apart.** `toxicophore` scores 13/13, but that validation asks
*does the instrument detect the substructure it names* — paracetamol must carry the anilide alert,
nitrofurantoin the nitroaromatic and the furan, atenolol and metformin nothing. It is **not** evidence that
a structural alert predicts anything about a therapeutic hypothesis, so `weights_vote: false` keeps the
number visible and keeps its vote weight at the unvalidated 0.5. `clearance` never votes at all: an
elimination route is not a quality judgement, and letting a fixed 0.5 into the weighted average would drag
every candidate toward the middle — *harder the better it is validated*, since `reliability()` turns
accuracy into influence. That was a live bug for the length of one commit and is now `NON_VOTING`.

**And it is the first thing that moves the efficacy number.** Re-running the T2 probe — approved vs failed
among pairs the graph already endorses, chance 0.500 — with the ADMET tools in:

| signal | AUROC | kind |
|---|---|---|
| **physics screen (now with ADMET)** | **0.587** | absolute, was 0.563 |
| `herg` alone | **0.565** | absolute |
| `toxicophore` alone | 0.539 | absolute |
| `clearance` (renal vs hepatic) | 0.510 | absolute |
| composite (the ranker) | 0.496 | graph |
| `chem_similarity` | 0.483 | relative |
| `domain_share` | 0.452 | relative |
| degree prior | 0.296 | graph |

**The hERG rule alone, on nothing but the molecule, beats the entire 18-channel composite.** Mean score
0.701 for approved vs 0.641 for failed — i.e. the drugs that failed carry *more* cardiac liability, which
is mechanistically what you would expect, since QT is a real reason trials get stopped. The prediction made
before building this — that absolute criteria would beat relative similarity — is the one that held.

The result survived a stress test it was not designed for: when the held-out sweep later cut
`ionization` 0.968 → 0.742, `herg` 0.931 → 0.628 and `descriptors` 0.833 → 0.539, the physics screen's T2
score moved from **0.589 to 0.587**. A number that does not care about a quarter-weight change in three of
its seven inputs is measuring something, not fitting the weights.

Two cautions, because 0.587 is a modest number on a small set: repoDB's failures skew toward oncology and
CNS, where lipophilic basic amines are common, so part of the hERG gap may be therapeutic-area composition
rather than cardiac risk; and `herg`'s own 27/29 is in-sample on 29 drugs. This is a signal worth pursuing,
not a result to put in an abstract.

**What it adds on screen.** Flags are raised only where a rule actually fires, worded as something to check
rather than a verdict: `terfenadine → carries the hERG pharmacophore — check QT`; `nitrofurantoin →
reactive-metabolite alert: nitroaromatic, furan`; `metformin → ECCS class 3B: renal excretion — dose
adjustment in renal impairment`. None of these disqualifies an approved drug, and the limits say so.

**Honest limits**
- An alert is a **substructure match**, not a probability. Paracetamol carries the anilide alert that
  explains its own hepatotoxicity and is still one of the most-used drugs in the world; clozapine,
  metronidazole and sulfamethoxazole all match. Absence of an alert is not safety — it means four
  catalogues recognised nothing.
- ECCS needs a **measured** permeability; logD(7.4) ≤ 0 or TPSA > 140 stands in for it. That proxy is the
  weakest link in the classification.
- No predicted LD50, no predicted clearance in mL/min/kg, no predicted Caco-2 Papp. Those are regression
  models and there is no training set here we could honestly validate.
- Class pKa assignment is still per *class*, not per molecule: warfarin's 4-hydroxycoumarin is matched as a
  phenol (pKa 10) when its real pKa is 5.0, so it reads as neutral at 7.4 when it is anionic.

### Do the new layers help? Two honest negatives and one design lesson

**Ranking A/B** — identical protocol, 600 train / 150 cal / 150 test diseases, same seed, full 14,920-drug
pool, only the channel set differs:

| channels | mean AP | R@50 | median rank |
|---|---|---|---|
| baseline (21 channels) | **0.2771** | 0.468 | 61 |
| + `chem_similarity` | 0.2752 | 0.468 | 60 |
| + `domain_share` | 0.2789 | **0.475** | 60 |
| + both | 0.2760 | 0.468 | **59** |

−0.7%, +0.6%, −0.4%. All inside the noise, which is the same verdict STRING and Hetionet earned
(+1.4% AP, median rank slightly worse). The existing channels already carry the ranking signal.

**And on the test that matters, both are chance.** Re-running the T2 probe with the new channels scored as
raw values on the same 2,973 approved / 550 failed pairs:

| signal | AUROC |
|---|---|
| physics screen | **0.563** (0.589 once ADMET was added — see below) |
| composite | 0.496 |
| `chem_similarity` | 0.483 |
| `domain_share` | 0.452 |
| degree prior | 0.296 |

*(`label_backed` 0.951 and `trial_phase` 0.800 are excluded here — both are circular, see above.)*

**The design lesson, which is the useful part.** `chem_similarity` and `domain_share` are both *transfer*
channels: they score a candidate against the drugs and genes the graph already associates with the disease.
A similarity channel anchored on the graph's own reference set is **still a graph channel**, whatever
substrate it is computed on — which is exactly why they behave like graph channels and land on chance.

The physics screen is different in kind. It judges the molecule against an **absolute** standard —
druglikeness, ionisation, exposure — with no reference set at all, and it is the only thing in the table
above chance. That is the distinction worth building on: **absolute molecular criteria, not relative
similarity.** It is the direct argument for the ADMET work (CYP liability, hERG, clearance route,
substructure alerts), which is absolute by construction.

The two layers still earn their place for what layers in this project are *for*: corroboration, modality
awareness, and a hypothesis the graph never asserted — `/api/similar` walks from a molecule to the
indications of its structural neighbours, and `/api/align` puts KIT next to ABL1 without an edge between
them. They are not reported as accuracy, because they are not.

## Structure: drawing the molecule, and where things are known to bind

Until now a drug was a name and a SMILES string on screen. A SMILES string is not a structure to anyone who
is not a cheminformatician, and every physical argument here — the ionisable group behind a BBB verdict, the
reactive-metabolite alert, the scaffold behind a chemotype score — is an argument about *part of a picture
that was never drawn*.

**Molecules are now drawn server-side** (`src/repurpose/depict.py`), with RDKit, from the **same object the
numbers come from**. That is deliberate: rendering in the browser would mean a second toolkit with its own
aromaticity perception, and two renderers disagreeing about a tautomer is a bug nobody ever finds.

| endpoint | what it gives |
|---|---|
| `GET /api/depict` | 2D depiction as SVG with a transparent background, so it works in both themes. `smarts=` highlights the substructure an argument is about |
| `GET /api/binding_sites` | curated residue-level sites, grouped by ligand, with evidence tier and PDB |
| `GET /api/depict3d` | an ETKDG conformer, MMFF94-relaxed, as a MOL block |
| `GET /api/compare_structures` | **two molecules with their maximum common substructure coloured** — teal for the shared core, orange for everything that differs, plus the Tanimoto |

The comparison is the point. A Tanimoto of 0.42 says "somewhat alike" and tells you nothing about *how*;
the MCS says exactly which rings and chains are shared. Its settings were **measured on a known analogue
pair**, not assumed: forcing `completeRingsOnly` dropped atorvastatin-vs-fluvastatin from 15 shared atoms to
10 by discarding their related heterocycles entirely.

**The picture points at what the tool is talking about.** Every physics finding now carries the SMARTS that
matched it — the ionisable group behind a BBB verdict, the reactive-metabolite alert — so the interface can
highlight those exact atoms. Metformin's Physics panel offers a `guanidine` chip that lights up the seven
atoms the ionisation model actually measured. The pattern travels **from the server with the finding**: a
frontend that re-typed it to draw it would be a second copy of the logic, free to drift from the one that
produced the number. Those findings ride on the always-on screen rather than the on-demand ChEMBL/AlphaFold
call, because they are computed offline anyway and withholding them would make a free feature feel slow.

A 3D conformer here is **one low-energy conformer in vacuum from a force field** — not a bound pose, not a
crystal structure, and not evidence of how the molecule sits in a protein. Nothing in `depict.py` docks
anything, and the response says so.

### Binding sites — curated, and carefully not called pockets
The honest answer to "do we have binding sites" was **no**: `structure` fetched AlphaFold's *global* mean
pLDDT and a URL, and the word "pocket" appeared in this codebase only in text explaining what we could not
do. It now has a better answer.

UniProt curates **residue-level** `BINDING`, `ACT_SITE` and `SITE` features, each naming the ligand, with a
ChEBI id, an evidence code and often a PDB entry. Those are parsed into the protein layer and served by
`GET /api/binding_sites?gene=`:

| | coverage |
|---|---|
| gene concepts with curated residue-level sites | **6,259** |
| of the 3,313 **drug targets** | **2,128 (64.2%)** |
| …of those, with a **PDB-backed** site | 563 |
| of the 12,696 disease-associated genes | 4,727 (37.2%) |

Worked check — ACHE returns the contact residues for **galanthamine** (a drug), **huprine W** and
**huperzine A**, each marked `structure`-evidence, with PDB 4EY5 / 4EY6 / 4BDT.

**Evidence tiers are kept apart, not merged**: `structure` (a PDB entry) > `experiment` (a published assay)
> `curator` (inference by similarity) > `rule` (an automatic sequence rule). A residue seen in a crystal and
one inferred by a sequence motif are different kinds of fact — collapsing them would be the same error as
treating a trial-derived indication as an approval.

**These are curated contact residues, not pockets and not docking.** There is still no pocket detection and
no docking in this system. A protein with no annotation is **unannotated, not unbindable**, and the endpoint
returns that sentence rather than an empty list that would read like an answer.

### The knowledge subgraph in real 3D (`frontend/src/Graph3D.tsx`)

**The 3D button switches renderer, not layout.** The graph is drawn by WebGL — a perspective camera you
orbit, pan and dolly, meshes with a depth buffer so a gene genuinely *occludes* the pathway behind it, tube
edges with directional arrows, depth fog, and labels as camera-facing sprites that shrink with distance.
The 2D button goes back to the Cytoscape canvas. Both draw the same nodes and edges, with the same palette,
the same shape-per-type convention and the same tier order: switching renderer must not change what a
colour means.

**The previous attempt was a dead end and is recorded as one.** It projected 3D coordinates into Cytoscape,
which is a 2D renderer: no depth buffer, no camera, edges drawn as flat lines whatever their z, and nodes
painted in document order so the picture contradicted the geometry it came from. It could be made prettier.
It could not be made correct. The ink-on-paper bowl survives in the 2D view, where being a flat projection
is the point; *Turn* still drags it between angles.

What the 3D view gives you:

| | |
|---|---|
| orbit | left-drag |
| pan | right-drag, shift-drag, or the arrow keys while the pointer is over the scene |
| dolly | wheel, or `+` / `-` |
| move a node | drag it — it pins where you drop it, in every layout, until *Unpin all* |
| open a node | click (evidence panel) · double-click (expand its neighbourhood) · right-click (fly to it) |
| select | shift-click; `Delete` removes the selection from the graph, in both renderers |
| layouts | **Shells** (concentric spheres by distance from the subject) · **Mechanism** (tiers as parallel planes along drug → gene → pathway → phenotype → disease) · **Force** (d3-force in three dimensions) |
| switches | labels all/key/none · Spin · Flow (particles along traced edges) · Depth (fog) · Home · Focus · Fit · PNG |

Five things this took that are worth writing down, because four of them were invisible in a screenshot and
only a browser caught them:

- **Fitting on a timer put the camera inside the graph.** The first version framed the scene 420 ms after
  handing over the data. At that point the nodes had not yet been moved to their fixed positions, so the
  bounding box was a few units across, the fit computed a camera distance of **21**, and the camera was
  parked in the middle of the volume looking at the one node it was sitting on. A fit is now *requested*
  and taken on the first tick where the graph is actually larger than a node, then again when the engine
  settles — early so nothing appears to hang, accurate once it has stopped moving.
- **Shells were numbered by tier gap, not by rank.** A disease (tier 4) surrounded only by genes (tier 1)
  has a gap of three, which put the genes on the fourth shell with three empty ones inside: a graph four
  times wider than its contents, which the camera then had to pull back from until the nodes were specks.
  Shells are now ranked among the tiers that are actually present.
- **Fog was swallowing the graph.** With the near plane *in front* of the content every node was 30–60%
  blended into the paper and the whole thing looked like a watermark. Fog is now placed relative to where
  the fitted camera ends up, so the front is untouched and the back fades by about a quarter.
- **Edges are drawn unlit.** three-forcegraph gives a tube edge a `MeshLambertMaterial`, so the same graph
  had legible edges on paper and nearly black ones on the dark theme, from one set of lights. An edge is a
  statement, not a surface: it is given a flat `MeshBasicMaterial` of exactly the colour the legend claims,
  cached by colour string. Nodes are mostly self-lit for the same reason — lighting only *shades* the
  palette rather than deciding it.
- **A rotation that ends on a node is not a click on it.** Without a drag guard, orbiting fired a trace
  almost every time you let go. For the same reason the right mouse button — which is also the pan gesture —
  flies the camera to a node rather than deleting it; removal is on a button and on `Delete`, where a
  misfire is impossible.

Two smaller decisions. Labels are **sprites, not DOM elements**: a CSS2D label always paints on top of the
scene, so the name of a node hidden behind the disease would float in front of it and the depth would read
as a lie. And the canvas takes **no focus and no tabindex** — a focusable div draws a focus ring on every
click — so the keyboard shortcuts key off the pointer being over the scene, the way a 3D viewer does.

`scripts/45_check_graph3d.py` is the check, and it exists because *a screenshot cannot tell real 3D from a
baked projection*. It drives the real browser and compares pixels before and after every gesture: if the
renderer has a camera, orbiting changes the image; if "3D" is a projection frozen into node positions,
orbiting changes nothing. 30 checks, including node drag, double-click expansion and a theme round-trip.

**Nothing in the retrieval or ranking path was touched, and the app now loads faster.** Three.js and the
force engine are 1.55 MB that most sessions never open, so the scene is a lazy chunk fetched the first time
somebody clicks **3D**; the default is 2D and is remembered. First load went from 2.88 MB to **1.33 MB**.
Measured on the live instance after the change: `/api/link` 0.27 s, `/api/subgraph` 0.065 s,
`/api/candidates` (k=40) 4.5–4.8 s, `/api/physics` 0.96 s — all unchanged, because no file under `src/`
and no artefact under `cache/` is involved in this work.

Rendering cost, measured, and stated as what it is: **59 fps at 21 nodes and 40 fps at 125 nodes / 150
edges while orbiting continuously** — under *SwiftShader*, the software rasteriser headless Chrome falls
back to, with no GPU at all. A real GPU will do considerably better; that is the floor, not the figure.
Getting from 25 fps to 40 at 125 nodes meant dropping the per-node outline hull above ~80 nodes, where it
doubles the node draw calls and stops earning them: at that density you are reading structure, not
individual nodes. The hull is still drawn wherever it means something — selected, traced, focused, pinned.

## Known gaps (be honest about these)
- **Every physics tool that has been measured held out fell, and two still have not been.** `ionization`
  went 30/31 → 0.71–0.77 balanced across two same-task sets; `herg` 27/29 → 0.628; `descriptors` 5/6 → 0.540
  and is near-vacuous as a classifier. All three vote weights were lowered to match. Still in-sample on a
  few dozen compounds: `clearance` (22/22) and `toxicophore` (13/13, and that one validates the instrument
  rather than a prediction). `chemotype`, `measured_affinity`, `structure` and `property_envelope` have no
  measured accuracy at all and carry assumed weights that say so.
- **External validation is now partial, and mixed.** repoDB agrees with 94.7% of our positives, and the
  composite cannot separate approved from failed within the graph's own indication set (AUROC 0.496). It is
  still not *prospective*: TxGNN has 1.27M-patient EMR enrichment and post-cutoff FDA approvals; Rephetio has
  DrugCentral (AUROC 0.855) and clinical-trial (0.700) external sets. We have one retrospective gold standard.
- **Real negatives now exist but are not yet trained on.** repoDB is mapped (1,039 failed pairs: 489 the
  graph never asserted, 550 it calls indications) and the composite is measured against them — it scores
  **0.496, chance,** on the hard set. The fit still uses sampled unknowns; using the 550 asserted failures as
  explicit negatives is the obvious next step and has not been done.
- **The time split now exists, on two folds, and the honest cold-start figure is AP 0.111.** Dates come from
  `year_of_first_approval` on 3,384 drug nodes, not from repoDB, whose columns are drug/indication/NCT/status/phase
  and nothing else. Fold A (`scripts/48_temporal_split.sh`) trains through 2018, calibrates on 2019–20 approvals
  and tests on 2021–23; five model variants were tried on it and the best kept, giving AP 0.163. Fold B
  (`scripts/51_temporal_fold_b.sh`) fixed that variant in advance and tested it on the 170 drugs first approved
  2017–18, a window fold A never scored: **AP 0.111, median rank 334 of 14,566**, a 32% fall. Quote 0.111.
  The full ensemble collapses on both folds (AP 0.0005 and 0.0004) because trees fitted on drugs with long
  histories learn proxies for "well studied". Calibration survives the shift (ECE 0.000029 on fold B); conformal
  coverage does not (0.808 and 0.853 against a 0.90 target), because a time shift breaks exchangeability.
  **Farquhar's exact protocol cannot be run here**: it tests on 2023–25 FDA approvals and OptimusKG records no
  drug approved after 2023, so the latest window this graph supports is 2021–23.
- **Conformal coverage is worse than the published alternative**, and by more than previously stated. Read
  from the shipped artefact: 95% target → **85.2%**, 90% → **80.5%**, 80% → **72.1%**, 50% → 47.2%. That is
  8–10 points below nominal, against Farquhar's 91.1% at a 90% level. The UI shows the measured column, not
  the target. (An earlier note here quoted "85.4% at 90% nominal", which conflated two rows of that table.)
- **No numbers on a graph others have published on.** OptimusKG has no published ML baseline at all, so our
  figures float free until we also report on PrimeKG.
- **Efficacy prediction is weak, not absent.** The one test that asks the question directly — approved vs
  failed among pairs the graph already endorses — returns chance for the composite (0.496), for
  `chem_similarity` (0.483) and for `domain_share` (0.452). The physics screen reaches **0.587** with ADMET
  in, and the hERG rule alone reaches 0.565 on nothing but the molecule. That is a real effect and it is
  still small, on instruments validated in-sample against a few dozen compounds. Every headline number in
  this README is about *ranking plausible hypotheses*, which is a different and easier job, and should be
  read that way.

## Caveats
Candidates are computational hypotheses from a knowledge graph, never clinical advice. The graph's own biases
(curation, publication, prescribing) are inside the labels, so a "true indication" means *recorded in
OptimusKG*. Conformal coverage is anti-conservative as measured. The `tissue` channel keys on raw expression,
not tissue-specificity, and carries almost no weight. TxGemma is the public Q4 quantization: the official
`google/txgemma-9b-chat` is still license-gated on this account.
