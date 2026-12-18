#!/usr/bin/env bash
# The 80 / 10 / 10 disease split, end to end: train / calibrate / test, no disease in two folds,
# and - the part that matters - the TxGNN channel never saw a drug for a calibration or test disease.
#
#   scripts/46_split_80_10_10.sh            -> runs/split801010_v1 , cache/combiner_split801010.json
#
# Why this exists. The shipped combiner (cache/combiner.json) splits DISEASES 900/200/200, but the TxGNN
# embeddings it consumes (runs/random_v1) were trained with a random 10% of EDGES held out, so TxGNN had
# seen ~90% of the indications of every calibration and test disease. Here TxGNN is trained on the 80%
# training diseases only, held-out diseases reach it through its zero-shot disease module, and the combiner
# trains on the same 80%.
#
#   fold   diseases   TxGNN sees its drugs?   role
#   train     80%            yes              fit the combiner (sampled negatives)
#   cal       10%            NO               isotonic calibration + conformal quantiles
#   test      10%            NO               everything reported
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a; export PYTHONPATH=src
PY=.venv/bin/python; RUN=${RUN:-split801010_v1}
[ -s runs/$RUN/h.npy ] || $PY -m txgnn.train --mode zeroshot --name "$RUN" \
    --test-frac 0.10 --val-frac 0.10 --pre 150 --ft 200
$PY scripts/21_fit_combiner.py --model ensemble --n 100000 --txgnn runs/$RUN --zeroshot-only \
    --out cache/combiner_split801010.json
