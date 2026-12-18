#!/usr/bin/env bash
# TxGemma-9B-chat Q4_K_M on llama.cpp (CUDA). ~5.8 GB weights + q8 KV cache => ~7 GB VRAM at 8k ctx.
cd "$(dirname "$0")/.."
MODEL=${MODEL:-models/txgemma-9b-chat-Q4_K_M.gguf}
export LD_LIBRARY_PATH=$PWD/third_party_llama.cpp/build/bin:$LD_LIBRARY_PATH
exec third_party_llama.cpp/build/bin/llama-server -m "$MODEL" -ngl 99 -c ${CTX:-8192} -fa on \
  --cache-type-k q8_0 --cache-type-v q8_0 --host 127.0.0.1 --port ${PORT:-8089} --parallel 1 --no-webui
