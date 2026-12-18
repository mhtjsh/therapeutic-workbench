<div align="center">

# Therapeutic Workbench

**A research workbench for drug repurposing, where every probability is calibrated and every candidate is checked against physics.**

Ask in plain language. Get a ranking of all 14,920 drugs, the graph evidence behind each one, a probability that
means what it says, and a physical-chemistry verdict that is allowed to disagree.

[Quick start](#quick-start) · [The two cornerstones](#the-two-cornerstones) · [Results](#results) · [Knowledge graphs](#knowledge-graph-layers) · [80/10/10 split](#the-80--10--10-split) · [Technical report](docs/TECHNICAL_REPORT.md)

<img src="docs/img/landing-light.png" alt="Therapeutic Workbench landing page: ask a question in plain language" width="900">

</div>

> Candidates are **computational hypotheses**, never clinical advice. A calibrated probability here means
> "this pair resembles a true indication", not "this drug will work in patients".

---

## The whole system in one figure

<p align="center"><img src="docs/img/figure1-system.svg" alt="Figure 1: question, evidence layers, retrieval, repurposing engine, the two cornerstones, decision" width="100%"></p>

<p align="center"><img src="docs/img/system-3d.png" alt="The system as a 3D force graph" width="70%"></p>
<sub>The same system as a 3D force graph (orbit it interactively on the <a href="https://mhtjsh.github.io/therapeutic-rag/#graph3d">project page</a>).</sub>

<sub><b>Figure 1.</b> A question is resolved against independent knowledge graphs by typed, read-only queries and scored by 17 evidence
channels. The two cornerstones come after: calibrated uncertainty (isotonic, conformal, confounder screens, diffuse-ranking
discount), then nine physical checks that may disagree with the ranker. The output is a decision with its provenance.
Regenerate with <code>scripts/47_make_figures.py</code>.</sub>

## See it work

<p align="center"><img src="docs/img/workbench-rich.png" alt="Workbench on inflammatory bowel disease: candidates with flags, a 121-node knowledge subgraph with a traced claim, confounders and evidence channels" width="100%"></p>

<sub>Ranking drugs for inflammatory bowel disease. Left: candidates with calibrated P and flags. Centre: a 121-node, 158-edge
subgraph with the selected claim traced through genes, pathways and similar diseases in pink. Right: the confounders that cut
ustekinumab's probability from 37.8% to 17.0% (an ontology leak and a single-source claim), and the evidence channels that built it.</sub>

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

### Time split: train through 2018, calibrate on drugs approved 2019-2020, test on 2021-2023

`scripts/48_temporal_split.sh`. Held drugs (approved after 2018) lose their indication, phenotype and contraindication rows
in every feature, and TxGNN is retrained without their pairs (`runs/temporal_v1`; the 108 MiB `model.pt` is not in git). This is the
cold-start case: a drug with no recorded indication. Undated drugs (about a third of pairs) stay as background; OptimusKG
ends at 2023, so the windows are 2019-20 and 2021-23.

| variant (all on the same 473 test diseases) | mean AP | Recall@50 | median rank |
|---|---|---|---|
| ensemble, all features | 0.0005 | 0.000 | 3,840 |
| ensemble, history-free | 0.0016 | 0.005 | 2,079 |
| logistic, history-free, no TxGNN | 0.079 | 0.202 | 539 |
| **logistic, history-free (shipped variant)** | **0.163** | **0.411** | **200** |
| gene_direct channel alone | 0.103 | 0.308 | 2,188 |
| TxGNN channel alone | 0.103 | 0.307 | 535 |
| popularity prior | 0.0001 | 0.000 | 12,859 |
| random | 0.0006 | 0.002 | 7,770 |

Read this carefully. (1) The full ensemble **collapses to chance**: trees fit on drugs with long histories learn proxies for "well studied",
which a new drug lacks, and it also memorises TxGNN scores on training pairs. (2) The logistic model on history-free features works, with
AP 0.163 and median rank 200, but **we tried four variants on this one test fold and picked the best**, so 0.163 is optimistic and there is no
untouched fold behind it. (3) Conformal coverage does **not** hold under this shift: **0.81 at a 0.90 target (shipped scheme; pooled 0.76)**. The guarantee assumes
exchangeability and a time split breaks it. (4) The composite does not beat the gene_direct channel on AP, only on median rank.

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
| Conformal coverage at a 0.90 target | 0.908 (900/200/200), 0.890 (80/10/10) | 0.808 under the time split: the guarantee needs exchangeability and a time shift breaks it |
| Propose indications for a drug with no history (cold start) | Partly: history-free logistic AP 0.163, median rank 200 | Four variants tried on one test fold, so optimistic; the ensemble collapses to chance (AP 0.0005); does not beat the gene_direct channel on AP |
| Physical plausibility screen | Yes, 9 tools; BBB balanced accuracy 0.727 (B3DB, 7,805) | Weaker than published ML (0.85-0.91 AUROC); hERG 0.628; descriptors near chance; no docking or binding free energy |
| Biologics and drugs without a structure | Ranked by graph evidence | Marked not assessable by the physics tools; SMILES covers 67.8% of drugs |

## Known limits

Biologics are not assessable by the small-molecule physics tools. The SMILES layer covers 67.8% of drugs. The
GPU is shared and a visitor's question runs an LLM, so there is no queue or rate limit: fine for a few users,
not for a widely posted link. See the technical report for the full list.

## Licence

Code: [MIT](LICENSE). Data keeps its own licences, and anything derived from OptimusKG is **non-commercial,
share-alike**: see [DATA_LICENSES.md](DATA_LICENSES.md).
