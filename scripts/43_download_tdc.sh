#!/usr/bin/env bash
# Therapeutic Data Commons benchmark sets, used by scripts/42_validate_physics_heldout.py to give the
# physics tools held-out numbers instead of the few-dozen-compound in-sample ones they shipped with.
#
# `bbb_martins` is the one that matters most: it carries a PUBLIC LEADERBOARD, so one number of ours sits
# next to numbers other people report - the same argument as PrimeKG for the ranker.
#
# File ids come from tdc/metadata.py in mims-harvard/TDC. Harvard Dataverse 403s some python clients;
# plain curl works, which is why this is a shell script.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/layers/tdc
get () {  # name id
  [ -s "data/layers/tdc/$1.tab" ] && { echo "have $1"; return 0; }
  curl -fsSL --retry 3 -o "data/layers/tdc/$1.tab" \
    "https://dataverse.harvard.edu/api/access/datafile/$2" && echo "ok $1"
}
get bbb_martins        4259566   # blood-brain barrier, same task as `ionization`
get herg               4259588   # in-vitro hERG blockade, 648 compounds
get herg_karim         6822246   # in-vitro hERG blockade, 13,445 compounds
get bioavailability_ma 4259567   # oral bioavailability >= 20%
ls -la data/layers/tdc
echo TDC_DOWNLOAD_DONE
