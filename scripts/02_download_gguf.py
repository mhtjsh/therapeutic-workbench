"""Download quantized TxGemma-9B-chat GGUF (public community quant). Reads HF_TOKEN from env."""
import os
from huggingface_hub import hf_hub_download
print(hf_hub_download("bartowski/google_txgemma-9b-chat-GGUF", "google_txgemma-9b-chat-Q4_K_M.gguf",
                      local_dir="models", token=os.environ.get("HF_TOKEN")))
