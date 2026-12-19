<div align="center">

# Therapeutic Workbench

### A drug-repurposing system built to be *argued with*

It ranks all 14,920 drugs for a disease from five merged knowledge graphs, attaches a calibrated probability and a conformal set to every candidate, then checks each molecule against physical chemistry that is allowed to disagree.

[**Project page**](https://mhtjsh.github.io/therapeutic-rag/) &nbsp;·&nbsp; [Quick start](#quick-start) &nbsp;·&nbsp; [Results](#results) &nbsp;·&nbsp; [80/10/10 split](#the-80--10--10-split) &nbsp;·&nbsp; [Licences](DATA_LICENSES.md)

</div>

| 166 of 14,920 | 9.30% vs 9.29% | 53.9% in the top 50 |
|---|---|---|
| Median rank of a true indication for diseases the network never saw (80/10/10 split). Ranking by popularity alone gives 550. | Predicted and observed hit rate among the top 1% of pairs, on held-out diseases. | Of 3,139 approved drug-disease pairs from repoDB, 53.9% rank in the top 50 of 14,920 drugs (median rank 43) with that pair's own edge deleted from the graph first. |

> Candidates are computational hypotheses, never clinical advice. This README states where the system fails as well as where it works.

## One question: what could be repurposed for inflammatory bowel disease?

<p align="center"><img src="docs/img/workbench-rich.png" alt="Workbench after one query on inflammatory bowel disease" width="100%"></p>

The 42 drugs already indicated are removed and the rest ranked. How to read the screen:

1. **Left column.** Each row has a calibrated probability (P) and one after confounder penalties (ADJ). Where they differ, a flag explains why.
2. **Centre.** The pink path is the claim "ustekinumab, IBD", traced through 2 genes, 2 pathways, 2 processes and 3 similar diseases.
3. **Right.** Two flags cut ustekinumab's probability by 55%, from 37.8% to 17.0%: colitis and Crohn's disease already list the drug (ontology leak), and only one source graph records its targets.

## What the penalties do to a ranking

<p align="center"><img src="docs/img/penalty-graph.png" alt="Top 8 candidates drawn with height as probability, hollow sphere before penalties, solid after" width="100%"></p>

Height is probability. The hollow sphere is the probability before the confounder tests, the solid sphere is after, and the red line is what was removed. Teal spheres on the floor are disease genes that a drug targets, so drugs sharing a gene sit together. The interactive version, where you click a drug for its numbers, is on the [project page](https://mhtjsh.github.io/therapeutic-rag/#graph3d).

Ustekinumab, guselkumab and risankizumab all link to IL12B and IL23A, the IL-23 pathway, and hold 3 of the 8 slots. Each loses 55% (0.378 to 0.170) because a parent disease already lists them. Etanercept (0.365 raw, 0.246 adjusted) ends up first. Only aspirin, 1 of the 8, can be scored by the small-molecule physics tools; the other seven are biologics and are marked not assessable.

## The four screens

| screen | question it answers | number to look at |
|---|---|---|
| Answer | Which drugs, in plain language? | 12 hypotheses for Alzheimer disease, metformin first at 38% |
| Workbench | Why this drug, from which evidence? | Melatonin: dis_transfer is the strongest channel at 2.7, then txgnn at 2.0 |
| Uncertainty tiles | Is the ranking discriminating at all? | 152 of 200 candidates share the probability mass, entropy 0.967, so every number is discounted |
| Physics | Can the molecule do the job? | Melatonin scores 0.78 and the tools partly disagree (disagreement 0.31) |

<table>
<tr>
<td width="50%"><img src="docs/img/answer-light.png" alt="Answer view"></td>
<td width="50%"><img src="docs/img/physics-top-light.png" alt="Uncertainty tiles and physics table"></td>
</tr>
<tr>
<td><sub>Answer: ranked hypotheses with calibrated probabilities.</sub></td>
<td><sub>Uncertainty tiles: nucleus 152 of 200, entropy 0.967.</sub></td>
</tr>
<tr>
<td><img src="docs/img/physics-detail-light.png" alt="Physics tool scores for melatonin"></td>
<td><img src="docs/img/physics-detail2-light.png" alt="Per-tool verdicts with limits"></td>
</tr>
<tr>
<td><sub>Physics: each tool scored separately, never averaged.</sub></td>
<td><sub>Each tool prints its measured accuracy and what it cannot see.</sub></td>
</tr>
</table>

## The system in one figure

<p align="center"><img src="docs/img/figure1-system.svg" alt="Figure 1: system from question to decision" width="100%"></p>

<sub><b>Figure 1.</b> Retrieval uses 26 fixed read-only Cypher templates, so the language model never writes a query. Seventeen evidence channels feed a 24-feature model; calibration, conformal sets and 8 confounder tests follow; then 9 physics tools; then a decision with the graph edges behind each claim. Regenerate with <code>scripts/47_make_figures.py</code>.</sub>

---

## The two cornerstones

Retrieval over a knowledge graph is the base layer, and it is not new: others ship it. The product is what comes
after retrieval.

```
multi-layer evidence ─► calibrated probability ─► confounder screen ─► PHYSICS & VERIFICATION ─► decision
 17 channels over genes,   isotonic + ECE +         8 explicit tests      is this molecule even      PRIORITISE /
 interactome, pathways,    label-conditional        for the ways a KG     physically capable of      WATCHLIST /
 GO, tissue, symptoms,     conformal sets           fools you             doing this job?            DISCARD
 comorbidity, exposures
```

### 1. Uncertainty quantification you can audit

Most repurposing systems output a score. This one outputs a probability and then proves it is one.

* **Isotonic calibration.** Expected calibration error falls from **0.618 to 0.00081** on held-out diseases.
  In the decision region the model predicts 0.0930 and the observed rate is 0.0929.
* **Label-conditional conformal sets**, stratified by how well studied a disease is (Mondrian) and normalised.
  Coverage is **0.908 at a 0.90 target** and every difficulty band lands within 0.003 to 0.026 of nominal.
  The pooled number hid a 15-point gap between easy and rare diseases before this fix; the table is in the
  [technical report](docs/TECHNICAL_REPORT.md#conformal-coverage-fixed--and-why-a-pooled-number-hid-the-problem).
* **Uncertainty rises when the ranking is diffuse.** The top-k / top-p idea from LLM sampling, applied to
  candidates: if the probability mass is spread over 152 of 200 candidates, every number is discounted and the
  screen says so in plain words.
* **Eight confounder tests** (degree prior, ontology leakage, comorbidity backdoor, hub genes, single source,
  ADR conflict, contraindication, single channel) multiply a trust factor into the score and show their flags.

<table>
<tr>
<td width="50%"><img src="docs/img/physics-top-light.png" alt="How diffuse is the ranking: nucleus size, entropy, first-vs-second gap, ranking uncertainty"></td>
<td width="50%"><img src="docs/img/workbench-why-light.png" alt="Calibrated probability, evidence channels and a traced claim in the graph"></td>
</tr>
<tr>
<td><sub>Ranking uncertainty tiles. A flat distribution warns you before you trust any single number.</sub></td>
<td><sub>Calibrated P, the evidence channels behind it, and the claim traced to the exact graph edges.</sub></td>
</tr>
</table>

<p align="center"><img src="docs/img/figure2-uncertainty.png" alt="Figure 2: conformal coverage versus target, coverage by difficulty band, physics tool weights" width="100%"></p>

<sub><b>Figure 2.</b> Drawn from the shipped artefacts (<code>cache/combiner.json</code>), not from a notebook. A: coverage against target.
B: coverage in each disease-difficulty band. C: each physics tool's vote weight is its held-out balanced accuracy.</sub>

### 2. Physics calibration, as the last stage

Nine independent physical checks run on every candidate: druglikeness, ionisation and CNS exposure, chemotype
similarity, property envelope, structural alerts, hERG liability, elimination route, measured ChEMBL binding and
structure availability. Each tool reports a verdict, a confidence and **its own limits**, and disagreement is
shown, not averaged away.

What keeps it honest:

* **Every tool ships with a held-out accuracy or says it has none.** The ionisation tool scored 30/31 on a
  handful of textbook drugs. On 7,805 held-out B3DB compounds it is **0.697 accuracy, 0.727 balanced, AUROC
  0.794**, and its vote weight dropped accordingly. We report the held-out number.
* **Tool agreement is measured, not eyeballed.** "Partly disagree" means the top quartile of spread over real
  candidates and "conflict" the top decile, and adding a tool re-calibrates the flag.
* **Measured accuracy and voting rights are separate.** Clearance is shown but does not vote, because an
  elimination route is not a quality judgement.
* **No docking claims.** There is no receptor, force field or conformer sampling, and the screen never pretends
  otherwise. Curated binding-site residues (UniProt) are labelled as curated contact residues, not pockets.

<table>
<tr>
<td width="50%"><img src="docs/img/physics-detail-light.png" alt="Physics screen for melatonin: structure, per-tool scores, disagreement"></td>
<td width="50%"><img src="docs/img/physics-detail2-light.png" alt="Per-tool verdicts with measured accuracy and limits, and ADMET block"></td>
</tr>
<tr>
<td><sub>Per-tool scores for one candidate, with disagreement and confidence.</sub></td>
<td><sub>Each tool's measured accuracy and what it cannot see.</sub></td>
</tr>
</table>

---

## What it looks like

<table>
<tr>
<td width="50%"><img src="docs/img/answer-light.png" alt="Answer view: ranked hypotheses with calibrated probabilities"></td>
<td width="50%"><img src="docs/img/workbench-light.png" alt="Workbench: candidate table, knowledge subgraph, evidence"></td>
</tr>
<tr>
<td><sub><b>Answer.</b> A plain statement first, then every claim with its source.</sub></td>
<td><sub><b>Workbench.</b> Candidates, flags, the knowledge subgraph (2D and real WebGL 3D) and the evidence.</sub></td>
</tr>
</table>

---

## Results

Ranking **all 14,920 drugs** for 200 held-out diseases (the family of each disease excluded), base rate about
1 in 369. Reported in the metric triple of the multiscale interactome paper. Read AP, not AUROC: at this base
rate a popularity prior alone scores AUROC 0.941.

| method | median AUROC | mean AP | Recall@50 | median rank |
|---|---|---|---|---|
| **composite (ensemble)** | 0.993 | **0.276** | 0.510 | **51** |
| degree prior (popularity only) | 0.941 | 0.078 | 0.175 | 418 |
| TxGNN channel alone | 0.956 | 0.028 | 0.055 | 504 |
| random | 0.494 | 0.003 | 0.002 | 7,504 |
| *MSI, published (1,661 drugs)* | *0.705* | *0.091* | *0.347* | n/a |

The strictest split is the [80/10/10 below](#the-80--10--10-split) (composite AP 0.172, 2.4x the popularity prior); in the 900/200/200 fit the TxGNN embeddings were trained on edge-level, not disease-level, holdout (see `report.mode` in `cache/combiner.json`), so TxGNN had seen most drugs of the test diseases; treat those numbers as an upper bound. Not a controlled comparison with MSI: different graph, different indication set, and MSI holds out drugs where
we hold out diseases.

**Where it does not work, stated plainly.** On the repoDB benchmark, which includes genuinely failed trials, the
composite cannot separate approved from failed pairs *among pairs the graph already calls indications*
(**AUROC 0.496, chance**). It ranks trial-worthiness, not efficacy. The physics screen is the only signal above
chance there (0.563), and the popularity prior is inverted (0.296). Full write-up, including three earlier
results that turned out to be leaks, is in the [technical report](docs/TECHNICAL_REPORT.md).

---

## Knowledge graph layers

Evidence accretes. Independently curated graphs are merged **only on shared identifiers or controlled
vocabulary, never free-text names**, and agreement between independent sources counts as corroboration while a
single-source claim is flagged as one.

| layer | adds | licence | in repo |
|---|---|---|---|
| **OptimusKG** | base graph: 14,920 drugs, 36,441 diseases, genes, pathways, GO, anatomy, phenotypes, exposures | CC BY-NC-SA 4.0 | `data/optimuskg/` |
| **PrimeKG** | second curated graph; also our comparability graph | CC0 | `data/layers/primekg/` (gzipped) |
| **Hetionet** | BindingDB-derived drug-gene binding (only 13.7% overlap with OptimusKG) | CC0 | `data/layers/hetionet/` |
| **STRING v12** | weighted protein-protein interactions (1.68M edges OptimusKG lacks) | CC BY 4.0 | `data/layers/string/` |
| **UniProt** | sequences, domains, curated binding-site residues | CC BY 4.0 | `data/layers/uniprot/` |
| **repoDB, B3DB, TDC** | external validation: failed trials, BBB, hERG, bioavailability | see [DATA_LICENSES.md](DATA_LICENSES.md) | `data/layers/` |
| **PubMed, ClinicalTrials.gov** | live literature and registry, scored *after* ranking | public APIs | fetched at run time |

Literature is deliberately **not** a model feature: a pair already recorded as an indication is already in
PubMed, so co-occurrence would leak the label. It corroborates, under a strict precedence
(curated, registry, literature, derived, model).

**Getting the data.** Nothing to fetch by hand. The datasets above are committed, and
`scripts/00_bootstrap.sh data` unpacks PrimeKG. If you ever take the repo without `data/`, the same step
re-downloads every layer from its original source (`scripts/01_download_kg.sh`, `scripts/30_download_layers.sh`,
and friends), skipping whatever is already on disk. Licences are in [DATA_LICENSES.md](DATA_LICENSES.md).

---

## Quick start

You need a Linux box with an NVIDIA GPU (8 GB free VRAM or more), Docker, Python 3.12, CUDA, git and cmake.
About 25 GB of disk. Full details and a symptom table: [DEPLOY.md](DEPLOY.md).

```bash
git clone https://github.com/mhtjsh/therapeutic-workbench.git
cd therapeutic-workbench

cp .env.example .env && chmod 600 .env
$EDITOR .env                      # HF_TOKEN, NEO4J_PASSWORD, UI_TOKEN

scripts/00_bootstrap.sh           # python, node, llama.cpp (pinned), TxGemma GGUF, data, Neo4j, frontend
scripts/serve_all.sh              # Neo4j + llama-server + the workbench at http://127.0.0.1:8765
```

**Where does the Neo4j password come from?** You choose it. Put any password of 8+ characters in `NEO4J_PASSWORD` in `.env`
*before* the first `docker compose up` (`scripts/00_bootstrap.sh` does that step). Docker creates the database user with it, and the
workbench reads the same variable to connect. It is only applied while `neo4j/data` is empty: after the first start it lives inside the
store, so changing `.env` later does nothing (delete `neo4j/data` and re-import to reset). `UI_TOKEN` is also yours to generate
(`openssl rand -hex 32`); only `HF_TOKEN` comes from outside (huggingface.co/settings/tokens).

Eight idempotent steps (`py node llama model data kg neo4j frontend`); each skips work already done, so a re-run
costs only the step that failed. `google/txgemma-9b-chat` is license-gated on Hugging Face: accept its terms with
the account behind `HF_TOKEN` first.

Checks once it is up:

```bash
set -a; . ./.env; set +a; export PYTHONPATH=src
.venv/bin/python scripts/eval_nl.py                  # language understanding
.venv/bin/python scripts/verify_against_parquet.py   # Cypher results equal the raw parquet
.venv/bin/python scripts/23_validate_physics.py      # physics tools vs textbook answers
```

---

## The 80 / 10 / 10 split

Disease-level split, no disease in two folds: **80% train, 10% calibrate, 10% test**. Run it end to end with
`scripts/46_split_80_10_10.sh` (about 40 minutes on one GPU).

| fold | share | diseases | what it does | does TxGNN see its drugs? |
|---|---|---|---|---|
| train | 80% | 1,559 | fits the 24-feature ensemble (sampled negatives) | yes |
| calibrate | 10% | 197 | isotonic calibration, conformal quantiles | **no** |
| test | 10% | 197 | everything below | **no** |

The share is taken over every disease with a recorded indication; 394 of them were held out of TxGNN's training
and split evenly into calibrate and test. TxGNN reaches those diseases only through its zero-shot disease module.
Trained model: `runs/split801010_v1/` (embeddings in the repo; the 108 MiB `model.pt` is a
[release asset](https://github.com/mhtjsh/therapeutic-workbench/releases/tag/split-80-10-10-v1) because GitHub caps repo files at 100 MiB).
Fitted combiner: `cache/combiner_split801010.json`.

Full ranking of all 14,920 drugs for the 197 test diseases (base rate 1 in 531):

| method | median AUROC | mean AP | Recall@50 | median rank |
|---|---|---|---|---|
| **composite (ensemble)** | 0.962 | **0.172** | 0.350 | **166** |
| degree prior | 0.937 | 0.071 | 0.174 | 550 |
| dis_transfer | 0.750 | 0.073 | 0.189 | 1,175 |
| TxGNN channel alone | 0.864 | 0.010 | 0.006 | 1,310 |
| random | 0.491 | 0.003 | 0.004 | 7,561 |

Uncertainty on the same held-out diseases: ECE **0.618 → 0.00024** after isotonic (Brier 0.00195). Conformal coverage is
**0.949 at a 0.95 target, 0.890 at 0.90, 0.771 at 0.80, 0.466 at 0.50**, and by difficulty band 0.941, 0.917, 0.934,
0.881 at 0.90. It under-covers slightly at the 0.90 level, where the shipped 900/200/200 fit reports 0.908.

**Read this next to the headline table, not instead of it.** Mean AP falls from 0.276 to 0.172 here. The two numbers
are not a controlled comparison (different diseases, and about 1,559 rather than 900 training diseases), but the
direction is what you would expect if the earlier split flattered the model, and this is the stricter number. We have not run an ablation that isolates the cause. The
composite still beats the popularity prior by 2.4x on AP. We quote the 80/10/10 figure as the conservative one.

### Time split, fold A: train through 2018, calibrate on drugs approved 2019-2020, test on 2021-2023

`scripts/48_temporal_split.sh`. Held drugs (approved after 2018) lose their indication, phenotype and contraindication rows
in every feature, and TxGNN is retrained without their pairs (`runs/temporal_v1`; the 108 MiB `model.pt` is not in git). This is the
cold-start case: a drug with no recorded indication. Undated drugs (about a third of pairs) stay as background.

**There is no 2023-25 test window to build.** Farquhar's protocol trains through 2019 and tests on 2023-25 FDA approvals;
OptimusKG's `year_of_first_approval` stops at 2023 and holds no 2024 or 2025 drug, so the latest window this data supports
is 2021-23. That is fold A.

| variant (all on the same 473 test diseases) | mean AP | Recall@50 | median rank |
|---|---|---|---|
| ensemble, all features | 0.0005 | 0.000 | 3,840 |
| ensemble, all features, no TxGNN | 0.0008 | 0.000 | 3,606 |
| ensemble, history-free | 0.0016 | 0.005 | 2,079 |
| logistic, history-free, no TxGNN | 0.079 | 0.202 | 539 |
| **logistic, history-free (shipped variant)** | **0.163** | **0.411** | **200** |
| gene_direct channel alone | 0.103 | 0.308 | 2,188 |
| TxGNN channel alone | 0.103 | 0.307 | 535 |
| popularity prior | 0.0001 | 0.000 | 12,859 |
| random | 0.0006 | 0.002 | 7,770 |

Read this carefully. (1) The full ensemble **collapses to chance**: trees fit on drugs with long histories learn proxies for "well studied",
which a new drug lacks, and it also memorises TxGNN scores on training pairs. (2) The logistic model on history-free features works, with
AP 0.163 and median rank 200, but **five variants were tried on this one test fold and the best was kept**, so 0.163 is optimistic.
(An earlier version of this table said four and omitted the no-TxGNN ensemble row, which is now in it.) (3) Conformal coverage does
**not** hold under this shift: **0.81 at a 0.90 target (shipped scheme; pooled 0.76)**. The guarantee assumes exchangeability and a time
split breaks it. (4) The composite does not beat the gene_direct channel on AP, only on median rank.

### Time split, fold B: the confirmation fold, with nothing selected on it

`scripts/51_temporal_fold_b.sh`. Fold A's 0.163 is the best of five on a single fold, so it needed an untouched number behind it.
Fold B trains on what was known at the end of 2014, calibrates on the 124 drugs first approved 2015-16, and tests on the 170 drugs
first approved 2017-18. The 354 drugs approved after 2018 are stripped from every feature as well, so nothing leaks backwards from
the future, but they are never scored and never offered as candidates (`--temporal C1,C2,C3`, the bounded test window added for this).
Fold B's test drugs are therefore disjoint from the 2021-23 drugs the variant was chosen on. TxGNN is retrained with all 648
post-2014 drugs held out (`runs/temporal_v2`).

**One variant was fixed before the fold was run**: logistic, history-free, with TxGNN, exactly what fold A shipped. The full
ensemble was run alongside it as a declared control for the collapse claim, not as a second candidate.

| 494 test diseases, 14,566 candidate drugs | mean AP | Recall@50 | median rank |
|---|---|---|---|
| **logistic, history-free (pre-registered)** | **0.111** | **0.293** | **334** |
| ensemble, all features (control) | 0.0004 | 0.000 | 4,096 |
| gene_direct channel alone | 0.109 | 0.278 | 3,000 |
| TxGNN channel alone | 0.059 | 0.229 | 742 |
| popularity prior | 0.0001 | 0.000 | 12,896 |
| random | 0.0006 | 0.001 | 7,630 |

<img src="docs/img/figure3-timesplit.png" alt="Average precision across the disease split and both time folds; median rank by method on fold B; conformal coverage against its target on all three">

<sub><b>Figure 3.</b> Left: what the cold-start setting costs, and what was left of fold A's figure once a fold with no
selection on it was run. Centre: on fold B the history-free logistic model puts the median true indication at rank 334 of
14,566 while the ensemble lands at 4,096, between random and the popularity prior. Right: the conformal sets under-cover on
both time folds and track their target on the disease split, because a time shift breaks the exchangeability the guarantee
needs. Calibration is unharmed by the same shift. Every number is read from the fitted artefact by
<code>scripts/47_make_figures.py</code>.</sub>

**The number went down, from 0.163 to 0.111.** That is a 32% fall, and it is the size of correction the selection warning above
predicted. Quote 0.111 as the cold-start figure from now on; 0.163 is the in-selection number and belongs beside it only as the
thing being corrected. The fall is not purely selection, and we cannot split the two with one fold each: fold B also trains on four
fewer years of evidence (2,754 fewer dated drugs' worth of history) and is the harder setting for that reason too.

Three things did hold. (1) **The ensemble collapse replicates**: AP 0.0004, median rank 4,096 of 14,566, on a fold it was not tuned
against. Trees are the wrong model for a drug with no history, and that is now a finding rather than an observation on one split.
(2) **Calibration survives the shift** where ranking does not: ECE 0.2027 raw, **0.000029** after isotonic, Brier 0.000180, and the
decision policy still earns +0.0057 utility per pair against +0.0010 for the best fixed threshold. (3) **Conformal coverage is short
but less short than fold A**: 0.853 against a 0.90 target (pooled 0.857; by band 0.911 / 0.864 / 0.809 / 0.853), where fold A gave
0.808. Both under-cover. A time split breaks exchangeability and the guarantee goes with it, so the conformal set is a heuristic
here, not a guarantee, and the system should say so when the query is a drug with no history.

The ranking caveat from fold A also replicates, in a sharper form. On AP the composite and the `gene_direct` channel are the same
model: 0.111 against 0.109. What the composite buys is the rest of the list, and it buys a lot of it: the median true indication
sits at rank 334 against `gene_direct`'s 3,000, nine times higher. Top-of-list precision is coming from one channel; combining
seventeen of them is what makes the whole ranking usable.

Fitted artefacts: `cache/combiner_temporal_b_coldstart_logit.json` (primary) and `cache/combiner_temporal_b_ensemble.json`
(control). Embeddings in `runs/temporal_v2/`; its 108 MiB `model.pt` is not in git and is rebuilt by the script.

---

## How it is built

```
question
 └─ NLU (deterministic first: lay terms, exclusions, filters, 26 intents)
 └─ TxGemma-9B extracts entities, JSON-schema constrained
 └─ entity linker (exact, alias, fuzzy + embedding rerank)
 └─ 26 typed, read-only Cypher templates (never free-form text2cypher on the main path)
 └─ repurposing engine: 17 channels → ensemble → isotonic → conformal → decision
 └─ confounder screen → physics & verification (9 tools) → answer with provenance
```

| path | what |
|---|---|
| `src/trag/` | retrieval: NLU, linker, templates, validator, pipeline, FastAPI server |
| `src/repurpose/` | channels, calibration, confounders, physics, verifier, layers, chemistry, proteins |
| `src/txgnn/` | TxGNN re-implementation in pure PyTorch (no DGL) |
| `frontend/` | React + Vite UI; Cytoscape 2D and a real WebGL 3D graph |
| `scripts/` | bootstrap, fitting, every validation, every browser check |
| `data/`, `cache/`, `runs/` | datasets, fitted artefacts, TxGNN embeddings |
| `docs/` | [technical report](docs/TECHNICAL_REPORT.md), [KG / model / provenance map](docs/KG_MODEL_PROVENANCE_GUIDE.md), scientist handoff PDF |

## Prior art, and what is claimed

* **Not the first conformal prediction for repurposing.** Farquhar (SSRN 6669645) did that. What we claim is
  narrower: calibrated probabilities with a reported ECE, label-conditional conformal sets, and per-prediction
  confounder flags, evaluated by full ranking rather than sampled negatives.
* **Retrieval is not novel**: OptimusKG, KG-RAG/SPOKE and text-to-Cypher on PrimeKG precede it.
* TxGNN's published 0.913 uses one sampled negative per positive (chance about 0.5). It is not comparable to the
  full-ranking AP above.

### Capabilities and limits, in one table

| capability | what is measured | limit |
|---|---|---|
| Rank all 14,920 drugs for a disease with a calibrated probability | Yes. Disease split AP 0.172 (80/10/10), 2.4x the popularity prior | Ranks trial-worthiness, not efficacy (repoDB approved vs failed AUROC 0.496) |
| Calibration (ECE) | Yes: ECE 0.00024 on the 80/10/10 test diseases | Calibrated to the recorded-indication label; unknown pairs are treated as negatives |
| Conformal coverage at a 0.90 target | 0.908 (900/200/200), 0.890 (80/10/10) | 0.808 and 0.853 on the two time folds: the guarantee needs exchangeability and a time shift breaks it |
| Propose indications for a drug with no history (cold start) | Partly: history-free logistic AP **0.111**, median rank 334, on a fold nothing was selected on | 0.163 was the best of five variants on one fold and did not hold; the ensemble collapses to chance on both folds (AP 0.0005, 0.0004); ties the gene_direct channel on AP and only wins on median rank |
| Physical plausibility screen | Yes, 9 tools; BBB balanced accuracy 0.727 (B3DB, 7,805) | Weaker than published ML (0.85-0.91 AUROC); hERG 0.628; descriptors near chance; no docking or binding free energy |
| Biologics and drugs without a structure | Ranked by graph evidence | Marked not assessable by the physics tools; SMILES covers 67.8% of drugs |

## Direction (up / down-regulation): tested twice, no ranking gain

Two attempts, both measured against controls (`scripts/49_eval_signatures.py`, `scripts/50_eval_reasoning.py`).

1. **Signature reversal** (LINCS, CREEDS, Hetionet signed expression; `src/repurpose/signatures.py`). On 183
   diseases with a measured signature, a drug that *mimics* the disease scored the same as one that *reverses* it
   (mean AP 0.0413 vs 0.0422, base rate 0.0184), and unsigned overlap beat both (0.0516). The cause is the data,
   not its size: where we can compare two independent measurements of the same thing they barely agree.
   The same drug in LINCS and in CREEDS: sign concordance 0.11 (69 drugs, 57% of drugs above zero). The same
   disease in two GEO studies: 0.14 (496 pairs). A product of two such noisy signs cannot rank drugs.
2. **Signed causal reasoning** (`src/repurpose/reasoning.py`, `GET /api/reason`): drug action sign x 55,877
   signed OmniPath regulatory edges x the disease's direction, summed over paths of up to three steps, with a
   conflict score. As a ranker it does not beat the unsigned graph (lift over base rate 16.9x signed, 20.4x
   unsigned, 24.4x for `gene_direct`); shuffling the regulatory signs changes nothing; inverting the *drug's*
   action sign does hurt (17x to 7.7x), so a drug's own direction carries a little information.

Both are therefore **not** in the combiner (`ChannelBank(signatures=True)` is opt-in). `/api/reason` is kept as an
experimental, readable chain for one pair and is not validated: it calls metformin for type 2 diabetes
"opposes", which is a reason to read it as a mechanism sketch, not a verdict.

## Questions about what a drug is made of

"Which compound does Montelukast contain as the lead molecule?" is not a target question. New intent
`drug_composition` (rule in `nlu.py`, template in `templates.py`, `src/trag/composition.py`): the graph keeps
MONTELUKAST (CHEMBL787) and MONTELUKAST SODIUM (CHEMBL1200681) as separate nodes, so the answer is computed
from their structures with RDKit: desalt, neutralise, group by InChIKey skeleton. Montelukast sodium returns
"parent montelukast, C35H36ClNO3S, MW 586.2, supplied as the Na+ salt", with defining groups (quinoline,
thioether, cyclopropane, carboxylic acid ...), each backed by its SMARTS, plus the graph's targets
(CYSLTR1 antagonist). The Answer page renders it as a card: the parent structure, a table of forms (parent, salt, counter-ion) and
clickable defining groups that highlight the matching atoms on the drawing. Phrasings covered: lead / parent / active molecule, active ingredient, "made of",
"contains", formula, SMILES, salt form, scaffold, composition (11 new cases in `eval/hard_nl.jsonl`;
intent routing 53/54, the one miss predates this). Excipients are not in the graph and are never invented.

## Target structure: AlphaFold DB

`GET /api/structure?gene=` (`src/repurpose/afdb.py`) fetches the EMBL-EBI AlphaFold DB model for a target
and reports the model's pLDDT at exactly the **curated** contact residues of each ligand. ACHE: mean pLDDT
92.9, and 98.4-98.9 at the residues curated for huprine W, galanthamine and huperzine A. It is shown in the Physics
view under the protein lookup (confidence bar, per-ligand table). This says the
backbone is confidently placed where a curator says ligands contact it. It is not docking and not a pose.
Boltz-2/BoltzGen and Proteina-Complexa are not wired in (see the handoff note: they need GPU weights and a
validated receptor + sampling protocol before any binding claim is allowed).

## Known limits

Biologics are not assessable by the small-molecule physics tools. The SMILES layer covers 67.8% of drugs. The
GPU is shared and a visitor's question runs an LLM, so there is no queue or rate limit: fine for a few users,
not for a widely posted link. See the technical report for the full list.

## Licence

Code: [MIT](LICENSE). Data keeps its own licences, and anything derived from OptimusKG is **non-commercial,
share-alike**: see [DATA_LICENSES.md](DATA_LICENSES.md).
