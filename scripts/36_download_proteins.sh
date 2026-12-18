#!/usr/bin/env bash
# UniProt reviewed human proteome (SwissProt), CC-BY 4.0. Two files, one join key: the ACCESSION, which
# M["gene_uniprot"] already carries for 19,411 gene concepts.
#   human_reviewed.fasta.gz   20,429 sequences - what Needleman-Wunsch aligns
#   human_features.tsv.gz     Pfam / InterPro / protein family / domain / signal peptide / peptide /
#                             subcellular location - a Pfam family IS a curated multiple alignment, so
#                             joining on it buys the MSA signal over the whole proteome without running one
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/layers/uniprot
Q="reviewed:true%20AND%20organism_id:9606"
[ -s data/layers/uniprot/human_reviewed.fasta.gz ] || curl -fsSL --retry 3 --compressed \
  -o data/layers/uniprot/human_reviewed.fasta.gz \
  "https://rest.uniprot.org/uniprotkb/stream?query=${Q}&format=fasta&compressed=true"
[ -s data/layers/uniprot/human_features.tsv.gz ] || curl -fsSL --retry 3 --compressed \
  -o data/layers/uniprot/human_features.tsv.gz \
  "https://rest.uniprot.org/uniprotkb/stream?query=${Q}&format=tsv&compressed=true&fields=accession,id,gene_primary,protein_name,length,xref_pfam,xref_interpro,protein_families,ft_domain,ft_signal,ft_peptide,cc_subcellular_location"
# Residue-level CURATED sites: which residues contact which ligand, with the evidence code and any PDB
# entry behind it. 4,828 human proteins carry BINDING, 2,322 carry ACT_SITE. This is the honest half of
# "where does a drug bind" - annotations a curator made from an experiment or a structure. It is NOT a
# pocket prediction and nothing downstream may present it as one.
[ -s data/layers/uniprot/human_sites.tsv.gz ] || curl -fsSL --retry 3 --compressed \
  -o data/layers/uniprot/human_sites.tsv.gz \
  "https://rest.uniprot.org/uniprotkb/stream?query=${Q}&format=tsv&compressed=true&fields=accession,ft_binding,ft_act_site,ft_site,ft_transmem,ft_topo_dom"

ls -la data/layers/uniprot
echo PROTEINS_DOWNLOAD_DONE
