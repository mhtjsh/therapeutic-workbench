#!/usr/bin/env bash
# repoDB (Brown & Patel, Sci Data 2017, doi:10.1038/sdata.2017.29) + the MONDO cross-reference table
# used to land its UMLS CUIs on our concept space.
#
# repoDB's three historical download URLs are all dead:
#   http://apps.chiragjpgroup.org/repoDB/            404
#   https://unmtid-shinyapps.net/.../repoDB_full.csv 404
#   the Dataverse copy                               404
# The live app (https://unmtid-shinyapps.net/shiny/repodb/) serves the table from a Shiny downloadHandler,
# i.e. a button, with no static URL behind it. Rather than drive a browser we take the SAME OBJECT the
# handler reads: the author's repository ships it as Shiny_Application/data/shiny.RData, and server.R shows
# the handler is nothing but a column subset of it. scripts/31_build_repodb.py reproduces that subset and
# the row counts match the paper exactly (6,677 approved / 2,877 terminated / 662 withdrawn / 584 suspended).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/layers/repodb data/layers/mondo

if [ ! -s data/layers/repodb/shiny.RData ]; then
  curl -fsSL --retry 3 -o data/layers/repodb/shiny.RData \
    -H "Accept: application/vnd.github.raw" \
    "https://api.github.com/repos/adam-sam-brown/repoDB/contents/Shiny_Application/data/shiny.RData"
fi
echo "have data/layers/repodb/shiny.RData"

# MONDO's SSSOM mapping table: UMLS CUI <-> MONDO <-> DOID/EFO/Orphanet/NCIT/MeSH/OMIM/SCTID.
# repoDB keys indications by UMLS CUI; OptimusKG keys them by EFO/MONDO/Orphanet. Only 1,073 OptimusKG
# disease nodes carry umls_cui and 8,052 carry a UMLS xref, so without this bridge most of repoDB is lost.
if [ ! -s data/layers/mondo/mondo.sssom.tsv ]; then
  curl -fsSL --retry 3 -o data/layers/mondo/mondo.sssom.tsv \
    "http://purl.obolibrary.org/obo/mondo/mappings/mondo.sssom.tsv"
fi
echo "have data/layers/mondo/mondo.sssom.tsv"
echo REPODB_DOWNLOAD_DONE
