#!/usr/bin/env bash
# Additional reputable KG layers, merged onto the OptimusKG concept space by shared identifiers.
#   PrimeKG   Harvard/Zitnik Lab, doi:10.7910/DVN/IXA7BM  (MONDO/DrugBank/NCBI-gene; also our comparability graph)
#   Hetionet  Himmelstein et al. eLife 2017, CC0          (adds Compound-binds-Gene from BindingDB)
#   STRING    v12.0 human, CC-BY                          (WEIGHTED protein-protein: the layer OptimusKG lacks)
set -uo pipefail
cd "$(dirname "$0")/.."
UA="Mozilla/5.0"
# try each mirror in turn; LFS endpoints reset mid-transfer, so retry and fall through
get () {
  local out="$1"; shift
  [ -s "$out" ] && { echo "have $out"; return 0; }
  mkdir -p "$(dirname "$out")"
  for url in "$@"; do
    for attempt in 1 2 3; do
      if curl -fsSL --retry 3 --retry-delay 2 --speed-time 60 --speed-limit 1000 \
              -A "$UA" -o "$out.part" "$url" && [ -s "$out.part" ]; then
        mv "$out.part" "$out"; echo "ok $out  <- $url"; return 0
      fi
      sleep 3
    done
  done
  rm -f "$out.part"; echo "FAILED $out (all mirrors)"; return 1
}

get data/layers/primekg/nodes.tab "https://dataverse.harvard.edu/api/access/datafile/6180617"
get data/layers/primekg/edges.csv "https://dataverse.harvard.edu/api/access/datafile/6180616"

get data/layers/string/links.txt.gz   "https://stringdb-downloads.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz"
get data/layers/string/info.txt.gz    "https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz"
get data/layers/string/aliases.txt.gz "https://stringdb-downloads.org/download/protein.aliases.v12.0/9606.protein.aliases.v12.0.txt.gz"

get data/layers/hetionet/edges.sif.gz \
    "https://media.githubusercontent.com/media/hetio/hetionet/refs/heads/main/hetnet/tsv/hetionet-v1.0-edges.sif.gz" \
    "https://github.com/hetio/hetionet/raw/refs/heads/main/hetnet/tsv/hetionet-v1.0-edges.sif.gz" \
    "https://zenodo.org/records/268568/files/hetionet-v1.0-edges.sif.gz"
get data/layers/hetionet/nodes.tsv \
    "https://media.githubusercontent.com/media/hetio/hetionet/refs/heads/main/hetnet/tsv/hetionet-v1.0-nodes.tsv" \
    "https://github.com/hetio/hetionet/raw/refs/heads/main/hetnet/tsv/hetionet-v1.0-nodes.tsv"
echo LAYERS_DONE
