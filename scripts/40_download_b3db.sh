#!/usr/bin/env bash
# B3DB - Blood-Brain Barrier Database (Meng et al., Sci Data 2021; github.com/theochem/B3DB).
# 7,807 compounds with BBB+/BBB- labels from in vivo rodent logBB, brain uptake index and microdialysis.
# Used by scripts/39_validate_bbb.py to give `ionization` its first HELD-OUT accuracy - the 30/31 it quotes
# today is in-sample on 31 hand-picked drugs with the MPO cutoff chosen on that same set.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/layers/b3db
B="https://raw.githubusercontent.com/theochem/B3DB/main/B3DB"
for f in B3DB_classification.tsv B3DB_regression.tsv; do
  [ -s "data/layers/b3db/$f" ] || curl -fsSL --retry 5 --retry-delay 2 -o "data/layers/b3db/$f" "$B/$f" || \
    echo "could not fetch $f (the regression file is optional)"
done
ls -la data/layers/b3db
echo B3DB_DOWNLOAD_DONE
