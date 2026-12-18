#!/usr/bin/env bash
cd "$(dirname "$0")/.."
export PYTHONPATH=src
# 1) HONEST evaluation: TxGNN that never saw these diseases' drugs, evaluated only on those diseases
nice -n 5 .venv/bin/python scripts/21_fit_combiner.py --n 900 --eval-n 200 \
     --txgnn runs/zeroshot_v1 --zeroshot-only --out cache/combiner_zeroshot.json > logs/fit_zeroshot.log 2>&1
# 2) DEPLOYMENT model: strongest TxGNN, ordinary disease split
nice -n 5 .venv/bin/python scripts/21_fit_combiner.py --n 900 --eval-n 200 \
     --txgnn runs/final_v1 --out cache/combiner.json > logs/fit_deploy.log 2>&1
echo FITS_DONE
