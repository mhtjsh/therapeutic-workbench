"""Probe the system with tricky questions and report how it coped. Used to find limitations to fix.
  PYTHONPATH=src python scripts/probe.py [--n N]
"""
import json, sys, argparse, time
sys.path.insert(0, "src")
from trag.pipeline import RAG
from trag.nlu import preprocess
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=99); a = ap.parse_args()
rag = RAG()
rows = [json.loads(l) for l in open("eval/probe.jsonl")][: a.n]
weak = []
for g in rows:
    t = time.time(); r = rag.ask(g["q"], answer=False); nl = preprocess(g["q"])
    ents = [f"{e.get('mention')}->{e.get('resolved')}[{e.get('type')}]" for e in r.entities]
    status = "OK " if r.rows else ("EMPTY" if r.intent != "other" else "NOINTENT")
    print(f"{status:9s} {r.intent:22s} rows={r.rows:3d} {time.time()-t:4.1f}s | {g['q'][:62]}")
    print(f"          ents={ents} excl={nl['exclusions']} filt={nl['filters']}")
    if r.evidence: print(f"          -> {r.evidence[0][:110]}")
    if r.warnings: print(f"          !! {r.warnings[:2]}")
    if not r.rows: weak.append((g["q"], g["why"], r.intent, ents, r.warnings[:1]))
print(f"\n{len(rows)-len(weak)}/{len(rows)} returned evidence")
print("\nLIMITATIONS FOUND:")
for q, why, i, e, w in weak: print(f"  - {q}\n      why hard: {why}\n      got intent={i} ents={e} warn={w}")
