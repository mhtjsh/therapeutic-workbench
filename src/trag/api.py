"""uvicorn trag.api:app --port 8000   (POST /ask {question})"""
from dataclasses import asdict
from fastapi import FastAPI
from pydantic import BaseModel
from .pipeline import RAG
app = FastAPI(title="Therapeutic RAG (OptimusKG + TxGemma-9B)")
rag = RAG()
class Q(BaseModel): question: str; answer: bool = True
@app.post("/ask")
def ask(q: Q): return asdict(rag.ask(q.question, answer=q.answer))
@app.get("/intents")
def intents():
    from .templates import CATALOG; return CATALOG
