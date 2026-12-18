#!/usr/bin/env bash
# Resumable download of TxGemma-9B-chat Q4_K_M GGUF (HF_TOKEN from .env)
set -a; . "$(dirname "$0")/../.env"; set +a
mkdir -p models
until curl -fL -C - --retry 5 --retry-delay 3 -H "Authorization: Bearer $HF_TOKEN" \
  -o models/txgemma-9b-chat-Q4_K_M.gguf \
  https://huggingface.co/bartowski/google_txgemma-9b-chat-GGUF/resolve/main/google_txgemma-9b-chat-Q4_K_M.gguf; do sleep 3; done
echo done
