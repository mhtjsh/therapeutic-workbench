import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]

def load_env():
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1); os.environ.setdefault(k.strip(), v.strip())
load_env()

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://127.0.0.1:27687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
ENTITY_INDEX = ROOT / "neo4j" / "import_csv" / "entity_index.parquet"
LLM_URL = os.environ.get("LLM_URL", "http://127.0.0.1:8089")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "Qwen/Qwen3-Embedding-0.6B")
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cuda")
QUERY_TIMEOUT_S = 30
MAX_ROWS = 200
