#!/usr/bin/env bash
cd "$(dirname "$0")/.."; export PYTHONPATH=src
nice -n 5 .venv/bin/python -u scripts/21_fit_combiner.py --model ensemble --n 900 --eval-n 200 \
  --txgnn runs/final_v1 --out cache/combiner.json > logs/fit_deploy2.log 2>&1
nice -n 5 .venv/bin/python -u scripts/21_fit_combiner.py --model ensemble --direction drug --n 900 --eval-n 200 \
  --txgnn runs/final_v1 --out cache/combiner_drug.json > logs/fit_drug2.log 2>&1
nice -n 5 .venv/bin/python -u scripts/21_fit_combiner.py --model ensemble --n 900 --eval-n 200 \
  --txgnn runs/zeroshot_v1 --zeroshot-only --out cache/combiner_zeroshot.json > logs/fit_zeroshot2.log 2>&1
echo ALL_FITS_DONE
