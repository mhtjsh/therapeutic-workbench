#!/usr/bin/env bash
# Clone -> running Therapeutic Workbench, in one script.
#
# Every step is idempotent and skips work that is already done, so re-running after
# a failure costs only the step that failed. Steps can be run individually:
#
#   scripts/00_bootstrap.sh              everything
#   scripts/00_bootstrap.sh py node      just those steps
#
# Steps: py node llama model data kg neo4j frontend
#
# What the repo already ships, so these steps have less to do than they look:
#   data/            OptimusKG parquet + STRING/Hetionet/UniProt/B3DB/TDC layers
#   cache/           fitted combiner, verifier, matrices, fingerprints, proteins
#   Not shipped (too large or not ours): the GGUF weights, the built Neo4j store,
#   PrimeKG's 369 MiB edges.csv, llama.cpp's build tree.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD

STEPS=("$@")
[ ${#STEPS[@]} -eq 0 ] && STEPS=(py node llama model data kg neo4j frontend)
want () { for s in "${STEPS[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }
say  () { printf '\n\033[1m==> %s\033[0m\n' "$*"; }

if [ ! -f .env ]; then
  echo "No .env. Copy .env.example to .env, fill it in, then re-run:"
  echo "    cp .env.example .env && chmod 600 .env && \$EDITOR .env"
  exit 1
fi
set -a; . ./.env; set +a

# ── python ─────────────────────────────────────────────────────────────────────
if want py; then
  say "python venv (3.12)"
  [ -d .venv ] || python3.12 -m venv .venv 2>/dev/null || python3 -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  # torch first and on its own: it decides which nvidia-* wheels come in, and letting
  # the resolver discover that halfway through the list wastes a 2 GB download.
  .venv/bin/pip install -q torch==2.15.0
  .venv/bin/pip install -q -r requirements.txt
  .venv/bin/python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
fi

# ── node (user-level, not on PATH by default) ──────────────────────────────────
if want node; then
  say "node 22 under tools/node"
  if [ ! -x tools/node/bin/node ]; then
    mkdir -p tools
    ARCH=$(uname -m); case "$ARCH" in aarch64) NA=arm64;; x86_64) NA=x64;; *) NA=$ARCH;; esac
    V=${NODE_VERSION:-v22.14.0}
    curl -fsSL "https://nodejs.org/dist/$V/node-$V-linux-$NA.tar.xz" | tar -xJ -C tools
    mv "tools/node-$V-linux-$NA" tools/node
  fi
  tools/node/bin/node -v
fi

# ── llama.cpp ──────────────────────────────────────────────────────────────────
if want llama; then
  say "llama.cpp (pinned commit, CUDA)"
  [ -x third_party_llama.cpp/build/bin/llama-server ] || scripts/05_build_llama.sh
fi

# ── model weights ──────────────────────────────────────────────────────────────
if want model; then
  say "TxGemma-9B-chat Q4_K_M GGUF (~5.8 GB)"
  [ -s models/txgemma-9b-chat-Q4_K_M.gguf ] || scripts/02_download_gguf.sh
  # Qwen3-Embedding is pulled from the Hub on first use by src/trag/linker.py and
  # cached under ~/.cache/huggingface; nothing to do here.
fi

# ── datasets ───────────────────────────────────────────────────────────────────
if want data; then
  say "datasets (most are already in the repo; this fills the gaps)"
  # PrimeKG ships compressed: 369 MiB of edges is 25.8 MiB gzipped, which fits in an
  # ordinary git object and costs no LFS quota. src/repurpose/layers.py reads the
  # plain CSV (polars' scan_csv does not take a compressed path), so unpack it here
  # rather than changing a code path on the serving side.
  if [ -s data/layers/primekg/edges.csv.gz ] && [ ! -s data/layers/primekg/edges.csv ]; then
    echo "unpacking PrimeKG edges (25.8 MiB -> 369 MiB)"
    gunzip -k data/layers/primekg/edges.csv.gz
  fi
  # Fallbacks, in case the repo was taken without its data: both scripts skip
  # anything already on disk, so a complete clone makes them no-ops.
  [ -s data/optimuskg/nodes/drug.parquet ] || scripts/01_download_kg.sh
  [ -s data/layers/string/links.txt.gz ] || scripts/30_download_layers.sh
fi

# ── Neo4j store ────────────────────────────────────────────────────────────────
if want kg; then
  say "build bulk-import CSVs from the OptimusKG parquet"
  if [ ! -s neo4j/import_csv/node_drug.csv ]; then
    mkdir -p neo4j/import_csv neo4j/import neo4j/data
    .venv/bin/python scripts/03_build_import.py data/optimuskg neo4j/import_csv
  else
    echo "neo4j/import_csv already built — delete it to rebuild"
  fi
fi

if want neo4j; then
  say "import into Neo4j and start it"
  if [ ! -d neo4j/data/databases/neo4j ]; then
    # neo4j-admin needs the database stopped, so the import runs in a throwaway
    # container against the same volumes rather than inside the serving one.
    docker compose down 2>/dev/null || true
    # shellcheck disable=SC2046
    docker compose run --rm --entrypoint neo4j-admin neo4j \
      database import full neo4j $(cat neo4j/import_args.txt) --overwrite-destination
  else
    echo "neo4j/data already populated — delete it to re-import"
  fi
  docker compose up -d
  say "constraints, indexes and the fulltext index"
  .venv/bin/python scripts/04_setup_neo4j.py
fi

# ── frontend ───────────────────────────────────────────────────────────────────
if want frontend; then
  say "build the workbench UI"
  export PATH="$ROOT/tools/node/bin:$PATH"
  (cd frontend && npm ci && npm run build)
fi

say "done"
cat <<'MSG'
Start everything:      scripts/serve_all.sh
Check the 3D graph:    PYTHONPATH=src .venv/bin/python scripts/45_check_graph3d.py http://127.0.0.1:8765/
Expose it (optional):  scripts/publish_cloudflare.sh
MSG
