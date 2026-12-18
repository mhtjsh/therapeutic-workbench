"""Run eval/gold.jsonl end-to-end (needs llama-server up). Metrics: intent acc, entity-link acc, retrieval hit (expected strings in evidence), answer grounding."""
import sys, json
from dataclasses import asdict
sys.path.insert(0, "src")
from trag.pipeline import RAG
rag = RAG()
rows = [json.loads(l) for l in open("eval/gold.jsonl")]
out = open('logs/eval_gold_results.jsonl','w'); ia = ea = rh = n_ent = n_hit = ans_ok = 0; fails = []
for g in rows:
    r = rag.ask(g["q"]); out.write(json.dumps({'gold': g, 'result': asdict(r)}, default=str) + '\n'); out.flush()
    i_ok = r.intent == g["intent"]; ia += i_ok
    if g["intent"] != "other":
        n_ent += 1
        e_ok = bool(r.entities) and r.entities[0].get("resolved", "").lower() == g["entity"].lower(); ea += e_ok
        ev = " ".join(r.evidence).lower(); h = all(x.lower() in ev for x in g["expect"]); rh += h
        a = r.answer.lower(); a_ok = all(x.lower() in a for x in g["expect"] if x != "HYPOTHESIS") and not any("cites non-existent" in w for w in r.warnings); ans_ok += a_ok
        if not a_ok: print("      answer missing:", [x for x in g["expect"] if x != "HYPOTHESIS" and x.lower() not in a], "| warnings:", r.warnings[:2])
        if not (i_ok and e_ok and h): fails.append((g["q"], r.intent, [e.get("resolved") for e in r.entities], h, r.warnings))
    sys.stdout.flush(); print(f"{'OK ' if i_ok else 'BAD'} intent={r.intent:24s} rows={r.rows:3d} {g['q']}")
    print("      ->", r.answer[:200].replace("\n", " "))
N = len(rows)
print(f"\nintent accuracy {ia}/{N}\nentity link accuracy {ea}/{n_ent}\nretrieval hit {rh}/{n_ent}\nanswer contains expected facts {ans_ok}/{n_ent}")
for f in fails: print("FAIL", f)
