#!/usr/bin/env bash
# Everything that can be checked without refitting a model. Each writes its own log; the summary at the
# end is the thing to read. Nothing here tunes anything - a validation script that tunes what it validates
# measures nothing, which is how `ionization` came to quote 30/31 for a rule that gets 0.71 held out.
cd "$(dirname "$0")/.."; export PYTHONPATH=src
mkdir -p logs
run () { printf '%-26s' "$1"; shift; if "$@" >"$LOG" 2>&1; then echo "ok   -> $LOG"; else echo "FAILED -> $LOG"; fi; }

LOG=logs/eval_nl.log        run "NLU (rules + LLM)"      .venv/bin/python -u scripts/eval_nl.py --llm
LOG=logs/eval_gold.log      run "gold end-to-end"        .venv/bin/python -u scripts/eval_gold.py
LOG=logs/verify_parquet.log run "Cypher == parquet"      .venv/bin/python -u scripts/verify_against_parquet.py
LOG=logs/val_physics.log    run "physics tools"          .venv/bin/python -u scripts/23_validate_physics.py
LOG=logs/val_chem.log       run "chemical layer"         .venv/bin/python -u scripts/35_validate_chem.py
LOG=logs/val_proteins.log   run "protein layer"          .venv/bin/python -u scripts/37_validate_proteins.py
LOG=logs/val_bbb.log        run "BBB held out (B3DB)"    .venv/bin/python -u scripts/39_validate_bbb.py
LOG=logs/check_public.log   run "public URL, incognito"  .venv/bin/python -u scripts/38_check_public.py

echo
echo "---------------- summary ----------------"
grep -hE "^intent |^exclusions |^filters " logs/eval_nl.log 2>/dev/null
grep -hE "verified [0-9]+ checks" logs/verify_parquet.log 2>/dev/null
grep -hE "^BBB heuristic|^druglikeness:|^hERG:|^clearance:|^toxicophore:" logs/val_physics.log 2>/dev/null
grep -hE "^chem_similarity:" logs/val_chem.log 2>/dev/null
grep -hE "^alignment score|^shared Pfam" logs/val_proteins.log 2>/dev/null
grep -hA3 "MW <= 500" logs/val_bbb.log 2>/dev/null | grep -E "accuracy|AUROC"
grep -hE "^RESULT:" logs/check_public.log 2>/dev/null
echo "EVALS_DONE"
