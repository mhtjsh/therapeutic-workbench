"""Hard natural-language eval: intent routing, lay-term mapping, exclusion and filter handling.
  PYTHONPATH=src python scripts/eval_nl.py [--llm]
Without --llm it tests the deterministic NLU alone (fast, no GPU); with --llm it runs the full pipeline.
"""
import json, sys, argparse
sys.path.insert(0, "src")
from trag.nlu import preprocess
ap = argparse.ArgumentParser(); ap.add_argument("--llm", action="store_true"); a = ap.parse_args()
rows = [json.loads(l) for l in open("eval/hard_nl.jsonl")]
rag = None
if a.llm:
    from trag.pipeline import RAG
    rag = RAG()
ok_i = ok_f = ok_e = n_f = n_e = ok_ent = n_ent = 0
bad = []
for g in rows:
    nl = preprocess(g["q"])
    intent = nl["rule_intent"]
    res = None
    if rag:
        res = rag.ask(g["q"], answer=False); intent = res.intent
    i_ok = intent == g["intent"]; ok_i += i_ok
    if "filters" in g:
        n_f += 1; f_ok = all(nl["filters"].get(k) == v for k, v in g["filters"].items()); ok_f += f_ok
    else: f_ok = True
    if "excl" in g:
        n_e += 1
        got = {x.lower() for x in nl["exclusions"]}
        e_ok = all(any(w.split()[0] in x for x in got) for w in g["excl"]); ok_e += e_ok
    else: e_ok = True
    if res is not None and g.get("entity"):
        n_ent += 1
        got = [e.get("resolved", "") for e in res.entities]
        ent_ok = any(g["entity"].lower() == x.lower() for x in got); ok_ent += ent_ok
    else: ent_ok = True
    mark = "OK " if (i_ok and f_ok and e_ok and ent_ok) else "BAD"
    if mark == "BAD": bad.append((g["q"], f"intent={intent} (want {g['intent']})" if not i_ok else "",
                                  f"excl={nl['exclusions']}" if not e_ok else "", f"filters={nl['filters']}" if not f_ok else "",
                                  f"entities={[e.get('resolved') for e in res.entities]}" if res is not None and not ent_ok else ""))
    print(f"{mark} {intent or '-':24s} {g['q'][:66]}")
    if res is not None and getattr(res, "rows", 0):
        print(f"      {res.rows} rows | {res.evidence[0][:92] if res.evidence else ''}")
print(f"\nintent   {ok_i}/{len(rows)}")
print(f"exclusions {ok_e}/{n_e}" if n_e else "")
print(f"filters  {ok_f}/{n_f}" if n_f else "")
if n_ent: print(f"entity link {ok_ent}/{n_ent}")
for b in bad: print("FAIL", [x for x in b if x])
