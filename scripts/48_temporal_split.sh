#!/usr/bin/env bash
# The TIME split: train on what was known at the end of 2018, calibrate on drugs first approved 2019-2020,
# test on drugs first approved 2021-2023 (OptimusKG's last approval year is 2023).
#
#   scripts/48_temporal_split.sh   -> runs/temporal_v1 , cache/combiner_temporal.json
#
# Every held drug (approved after 2018) loses its indication, phenotype and contraindication rows in EVERY
# feature, and TxGNN is trained without their drug-disease pairs, so nothing about them is known in advance.
# Pairs of drugs with no approval year (about a third of all pairs, mostly investigational) cannot be dated and
# stay in the graph as background knowledge. A drug already listed for a disease is not a candidate for it.
#
# This is the COLD-START setting: a drug nobody has recorded an indication for yet. It is deliberately hard -
# the popularity prior, which carries much of the disease-split result, is blind to a brand-new drug.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a; export PYTHONPATH=src
PY=.venv/bin/python; C1=${C1:-2018}; C2=${C2:-2020}
$PY - <<PYEOF
import sys, numpy as np; sys.path.insert(0, "src")
from repurpose.matrices import build_matrices
np.save("cache/temporal_held_drugs_$C1.npy", np.where(build_matrices()["drug_year"] > $C1)[0])
PYEOF
[ -s runs/temporal_v1/h.npy ] || $PY -m txgnn.train --mode temporal --name temporal_v1 \
    --held-drugs cache/temporal_held_drugs_$C1.npy --pre 150 --ft 200
$PY scripts/21_fit_combiner.py --model ensemble --n 100000 --eval-n 100000 --txgnn runs/temporal_v1 \
    --temporal $C1,$C2 --out cache/combiner_temporal.json
