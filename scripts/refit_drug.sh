#!/usr/bin/env bash
cd "$(dirname "$0")/.."; export PYTHONPATH=src
while pgrep -f "21_fit_combiner" >/dev/null; do sleep 20; done
nice -n 5 .venv/bin/python -u scripts/21_fit_combiner.py --model ensemble --direction drug --n 900 --eval-n 200 \
  --txgnn runs/final_v1 --out cache/combiner_drug.json > logs/fit_drug3.log 2>&1
echo DRUG_REFIT_DONE
