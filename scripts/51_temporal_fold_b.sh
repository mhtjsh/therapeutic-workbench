#!/usr/bin/env bash
# The CONFIRMATION time fold. scripts/48 ran one time split (train <= 2018, calibrate 2019-20, test 2021-23)
# and FOUR model variants were tried on it, so the 0.163 AP reported there is the best of four on a single
# fold and is optimistic. This script exists to put one untouched number behind it.
#
#   scripts/51_temporal_fold_b.sh   -> runs/temporal_v2 , cache/combiner_temporal_b_{coldstart_logit,ensemble}.json
#
# Fold B: train on what was known at the end of 2014, calibrate on the 124 drugs first approved 2015-2016,
# test on the 170 drugs first approved 2017-2018. The 354 drugs approved after 2018 are held out of every
# feature too - no leakage from the future - but they are never scored and never offered as candidates, so
# fold B's test drugs are DISJOINT from the 2021-23 drugs the variant was chosen on.
#
# ONE variant is pre-registered as the primary number: logistic, history-free, with TxGNN - exactly what
# scripts/48 shipped, fixed before this fold was run. The full ensemble is also run, as a declared control
# for the claim that trees collapse on cold-start drugs, NOT as a second candidate to pick from. Whatever
# the logistic model scores here is the number, better or worse.
#
# OptimusKG's last approval year is 2023 and it has no 2024 or 2025 drugs, so a test window after 2023
# cannot be built from this data at all.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a; export PYTHONPATH=src
PY=.venv/bin/python; C1=${C1:-2014}; C2=${C2:-2016}; C3=${C3:-2018}; RUN=${RUN:-runs/temporal_v2}

$PY - <<PYEOF
import sys, numpy as np; sys.path.insert(0, "src")
from repurpose.matrices import build_matrices
np.save("cache/temporal_held_drugs_$C1.npy", np.where(build_matrices()["drug_year"] > $C1)[0])
PYEOF

[ -s $RUN/h.npy ] || $PY -m txgnn.train --mode temporal --name "$(basename $RUN)" \
    --held-drugs cache/temporal_held_drugs_$C1.npy --pre 150 --ft 200

# primary, pre-registered
$PY scripts/21_fit_combiner.py --model logistic --cold-start --txgnn $RUN \
    --temporal $C1,$C2,$C3 --n 100000 --eval-n 100000 --out cache/combiner_temporal_b_coldstart_logit.json
# declared control, not a candidate
$PY scripts/21_fit_combiner.py --model ensemble --txgnn $RUN \
    --temporal $C1,$C2,$C3 --n 100000 --eval-n 100000 --out cache/combiner_temporal_b_ensemble.json
