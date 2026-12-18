# Deploying the Therapeutic Workbench

From a clone to a running system. Read `README.md` (and `docs/TECHNICAL_REPORT.md` for the numbers) for what the thing *does* and
what its numbers mean; this file is only about getting it up.

## What you need

| | |
|---|---|
| GPU | one NVIDIA card with **≥ 8 GB free VRAM**. TxGemma-9B Q4_K_M takes ~5.8 GB of weights plus a q8 KV cache ≈ 7 GB at 8k context. Built and run on a GB10 (compute capability 12.1, `aarch64`, CUDA 13). |
| RAM | 16 GB is enough to serve. The one-off Neo4j bulk import wants more headroom than serving does. |
| Disk | **~25 GB.** Repo ~0.5 GB · GGUF 5.8 GB · Neo4j store 7.7 GB · import CSVs 2.5 GB · PrimeKG 0.4 GB · llama.cpp build ~0.6 GB · venv (with torch) ~6 GB. |
| Software | Docker with the compose plugin · Python 3.12 · CUDA toolkit matching your driver · git · curl · cmake. Node 22 is fetched by the bootstrap into `tools/`, not taken from the system. |

CPU-only will not work as shipped: `scripts/05_build_llama.sh` builds with
`-DGGML_CUDA=ON` and `serve_llm.sh` offloads every layer with `-ngl 99`.

## Setup

```bash
git clone git@github.com:mhtjsh/<repo>.git therapeutic-rag
cd therapeutic-rag

cp .env.example .env && chmod 600 .env
$EDITOR .env          # HF_TOKEN, NEO4J_PASSWORD, UI_TOKEN

scripts/00_bootstrap.sh
```

That runs eight idempotent steps — `py node llama model data kg neo4j frontend` —
and each one skips work already done, so a re-run after a failure costs only the
step that failed. Run them individually by name:

```bash
scripts/00_bootstrap.sh llama model      # just rebuild llama.cpp and refetch the GGUF
```

Set `NEO4J_PASSWORD` **before** the first `docker compose up`. It is only applied
while `neo4j/data` is empty; after that the password lives inside the store and
changing the variable does nothing.

Pick the right GPU architecture for the llama.cpp build if you are not on a GB10:

```bash
nvidia-smi --query-gpu=compute_cap --format=csv,noheader   # e.g. 12.1 -> 121
CUDA_ARCH=90 scripts/00_bootstrap.sh llama                 # H100
```

Expect the first run to take a while: the GGUF is 5.8 GB, PrimeKG is 369 MB, and
the Neo4j bulk import of ~37 relationship files is not quick.

## Running it

```bash
scripts/serve_all.sh
```

Starts the Neo4j container if it is down, `llama-server` on `127.0.0.1:8089` if it
is not already healthy, and the workbench API+UI. The API serves `frontend/dist`
from disk, so `npm run build` is live with no restart.

```bash
scripts/restart_workbench.sh          # API only
scripts/publish_cloudflare.sh         # a public URL via a Cloudflare Quick Tunnel
scripts/publish_funnel.sh             # or Tailscale Funnel
```

A Quick Tunnel gets a **new random hostname every time `cloudflared` restarts**.
`UI_ALLOWED_HOSTS` already carries the suffix entry `.trycloudflare.com`, so a new
hostname works without an edit; the current one is in `logs/tunnel_url.txt`.

## Checks worth running once it is up

```bash
set -a; . ./.env; set +a; export PYTHONPATH=src
.venv/bin/python scripts/eval_nl.py                  # NLU intents, exclusions, filters
.venv/bin/python scripts/verify_against_parquet.py   # Cypher results == the raw parquet
.venv/bin/python scripts/23_validate_physics.py      # physics tools vs textbook answers
.venv/bin/python scripts/45_check_graph3d.py http://127.0.0.1:8765/   # the 3D graph, in a browser
.venv/bin/python scripts/38_check_public.py          # what a stranger sees at the public URL
```

`38_check_public.py` is the one that matters before you share a link: a fresh
Playwright context is an incognito window, which is the only way to see what a
recipient sees rather than what your own browser's `localStorage` lets you see.

Both browser checks want the cached Chromium build **1248**, at
`~/.cache/ms-playwright/chromium-1248/chrome-linux-arm64/chrome`, and the 3D one
needs `--enable-unsafe-swiftshader` because headless Chrome has no GPU.

## Retraining TxGNN (optional)

`runs/{random,zeroshot,final}_v1/h.npy` ships in the repo and is what the `txgnn`
evidence channel reads at serving time, so you never have to train to run the
system. The checkpoints (`model.pt`, 108 MiB each) are not in the repo. To train
from scratch:

```bash
set -a; . ./.env; set +a; export PYTHONPATH=src
.venv/bin/python -m txgnn.train --mode random   --name random_v1
.venv/bin/python -m txgnn.train --mode zeroshot --name zeroshot_v1
```

`--mode` is `random` or `zeroshot`; `--pre`/`--ft` set pre-training and fine-tuning
epochs (300 each by default), `--dim` the embedding width. Output lands in
`runs/<name>/`. **Only two trainings fit on one GPU at a time** — a third makes the
CPU setup phase about twenty times slower.

This is a pure-PyTorch re-implementation (`src/txgnn/`). The official package needs
DGL 0.5 and an old torch, and its published weights are for PrimeKG, not OptimusKG.

## Exposing it, and the limits of doing so

`UI_AUTH=on` requires `UI_TOKEN` on every request. `UI_AUTH=off` serves anonymously
and should only ever sit behind a tunnel you control.

There is **no queue and no rate limit**. Every visitor's question runs TxGemma on
the one GPU — roughly 6 s for retrieval and 14 s for the narrative. A handful of
concurrent users is fine; a widely-posted link is not.

Candidates are computational hypotheses. The UI says so on screen and so should you.

## What is in the repo and what is fetched

Tracked: all source, every dataset under `data/` (PrimeKG's 369 MiB `edges.csv`
ships gzipped at 25.8 MiB and is unpacked by the bootstrap), and the fitted artefacts
under `cache/` (~133 MiB — the combiner, verifier, sparse matrices, fingerprints and
protein bank), so a clone can serve without refitting anything.

Fetched or built by the bootstrap, and deliberately not tracked:

| | why |
|---|---|
| `models/` | 5.4 GB of GGUF weights |
| `neo4j/data`, `neo4j/import_csv` | 7.7 GB + 2.5 GB, rebuilt from `data/optimuskg` |
| `runs/**/*.pt` | TxGNN checkpoints, 108 MiB each — over GitHub's 100 MiB per-file limit. Only needed to resume training; `h.npy` is what serving reads and it is tracked |
| `third_party_llama.cpp/`, `tools/`, `.venv/`, `frontend/node_modules`, `frontend/dist` | build trees and vendored runtimes |
| `paper.pdf` | a third-party preprint (Farquhar, SSRN 6669645), not ours to redistribute |

## When something is wrong

| symptom | cause |
|---|---|
| `403` from the API in a browser | the hostname is not in `UI_ALLOWED_HOSTS` |
| `401` | `UI_AUTH=on` and no `UI_TOKEN` on the request |
| API hangs on the first question | TxGemma is loading, or another job owns the GPU — `nvidia-smi` |
| `neo4j-admin` refuses to import | the database is running; `docker compose down` first |
| Neo4j auth fails after changing `.env` | the password is in `neo4j/data`, not in the variable |
| `npm` not found | Node is at `tools/node/bin`, deliberately not on `PATH` — `export PATH=$PWD/tools/node/bin:$PATH` |
| Harvard Dataverse returns 403 | it rejects Python clients; the download scripts use `curl` for exactly this reason |
