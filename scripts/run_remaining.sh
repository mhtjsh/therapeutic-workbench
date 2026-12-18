#!/usr/bin/env bash
cd "$(dirname "$0")/.."; export PYTHONPATH=src
nice -n 5 .venv/bin/python -u scripts/21_fit_combiner.py --model ensemble --n 900 --eval-n 200 \
  --txgnn runs/final_v1 --out cache/combiner.json > logs/fit_deploy3.log 2>&1
nice -n 5 .venv/bin/python -u scripts/21_fit_combiner.py --model logistic --n 900 --eval-n 200 \
  --txgnn runs/zeroshot_v1 --zeroshot-only --out cache/combiner_zeroshot.json > logs/fit_zeroshot3.log 2>&1
nice -n 5 .venv/bin/python -u scripts/22_fit_verifier.py --n 1200 > logs/fit_verifier.log 2>&1
echo REMAINING_DONE
