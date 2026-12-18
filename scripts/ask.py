"""Ask a question: python scripts/ask.py "What are the targets of imatinib?" [--no-answer] [--json]"""
import sys, json
sys.path.insert(0, "src")
from trag.pipeline import RAG
from dataclasses import asdict
args = [a for a in sys.argv[1:] if not a.startswith("--")]
rag = RAG()
qs = args or [input("question> ")]
for q in qs:
    r = rag.ask(q, answer="--no-answer" not in sys.argv)
    if "--json" in sys.argv: print(json.dumps(asdict(r), indent=2, default=str)); continue
    print(f"\n=== {q}\nintent={r.intent} route={r.route} rows={r.rows} timings={r.timings}")
    for e in r.entities: print("  entity:", e)
    print("  cypher:", r.cypher[:400])
    for i, l in enumerate(r.evidence[:12]): print(f"  [{i+1}] {l[:200]}")
    if r.warnings: print("  WARNINGS:", r.warnings)
    print("\nANSWER:", r.answer)
