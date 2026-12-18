"""TxGemma-9B-chat (GGUF Q4_K_M) via a local llama.cpp server; JSON-schema-constrained decoding for extraction."""
import json, requests
from . import config

class LLM:
    def __init__(self, url=config.LLM_URL): self.url = url
    def alive(self) -> bool:
        try: return requests.get(self.url + "/health", timeout=2).status_code == 200
        except Exception: return False

    @staticmethod
    def chat_prompt(user: str) -> str:   # Gemma chat template (no system role)
        return f"<start_of_turn>user\n{user}<end_of_turn>\n<start_of_turn>model\n"

    def complete(self, user: str, max_tokens=600, temperature=0.1, json_schema: dict | None = None, stop=None) -> str:
        body = {"prompt": self.chat_prompt(user), "n_predict": max_tokens, "temperature": temperature, "top_p": 0.9,
                "cache_prompt": True, "stop": (stop or []) + ["<end_of_turn>"]}
        if json_schema: body["json_schema"] = json_schema
        r = requests.post(self.url + "/completion", json=body, timeout=300); r.raise_for_status()
        return r.json()["content"].strip()

    def complete_json(self, user: str, schema: dict, max_tokens=300) -> dict:
        return json.loads(self.complete(user, max_tokens=max_tokens, temperature=0.0, json_schema=schema))
