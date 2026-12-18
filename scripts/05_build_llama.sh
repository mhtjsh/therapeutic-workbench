#!/usr/bin/env bash
# Clone and build llama.cpp at the exact commit this system was validated against.
#
# Pinned, not "latest": llama.cpp changes its CLI flags and its GGUF handling often
# enough that an unpinned build is a different program. scripts/serve_llm.sh passes
# `-fa on` and `--cache-type-k q8_0`, both of which have changed spelling in living
# memory.
set -euo pipefail
cd "$(dirname "$0")/.."

# tag b13004
LLAMA_COMMIT=${LLAMA_COMMIT:-a105b192467c08611c1a00aec4f322bb947275ee}
DIR=third_party_llama.cpp

# CUDA compute capability of the target GPU. 121 is GB10 (Blackwell), which is what
# this was built on. 90 = H100, 89 = L40S/4090, 86 = A10/3090, 80 = A100.
# `nvidia-smi --query-gpu=compute_cap --format=csv,noheader` gives it as e.g. 12.1.
CUDA_ARCH=${CUDA_ARCH:-121}

if [ ! -d "$DIR/.git" ]; then
  git clone https://github.com/ggml-org/llama.cpp "$DIR"
fi
git -C "$DIR" fetch --depth 1 origin "$LLAMA_COMMIT" 2>/dev/null || git -C "$DIR" fetch origin
git -C "$DIR" checkout -q "$LLAMA_COMMIT"

# LLAMA_CURL=OFF because the server never fetches a model over the network here —
# scripts/02_download_gguf.sh puts it on disk first — and curl's dev headers are one
# more thing to install on a GPU box.
cmake -S "$DIR" -B "$DIR/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
  -DGGML_NATIVE=ON \
  -DLLAMA_CURL=OFF
cmake --build "$DIR/build" -j "$(nproc)" --target llama-server

echo "built: $DIR/build/bin/llama-server"
"$DIR/build/bin/llama-server" --version 2>&1 | head -2 || true
