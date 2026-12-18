# Data licences

The **code** in this repository is MIT (see `LICENSE`). The **data** is not ours, and it is not all MIT.
`data/` ships third-party datasets so that a clone is self-contained; each keeps its own licence, listed
here. `cache/` and `runs/` are *derived* from them (fitted models, embeddings, matrices) and inherit the
most restrictive licence among their inputs.

| dataset | where in the repo | licence | source |
|---|---|---|---|
| **OptimusKG** (the base graph) | `data/optimuskg/` | **CC BY-NC-SA 4.0** (read from the Dataverse record) | doi:10.7910/DVN/IYNGEV |
| PrimeKG | `data/layers/primekg/` | CC0 1.0 (Dataverse record) | doi:10.7910/DVN/IXA7BM |
| Hetionet | `data/layers/hetionet/` | CC0 (as stated by the authors, eLife 2017) | github.com/hetio/hetionet |
| STRING v12.0 | `data/layers/string/` | CC BY 4.0 | string-db.org |
| UniProt (reviewed human) | `data/layers/uniprot/` | CC BY 4.0 | uniprot.org |
| MONDO SSSOM mappings | `data/layers/mondo/` | CC BY 4.0 | obofoundry.org/ontology/mondo |
| B3DB (BBB permeability) | `data/layers/b3db/` | CC0 1.0 (GitHub licence) | github.com/theochem/B3DB |
| Therapeutic Data Commons sets | `data/layers/tdc/` | code MIT; each dataset follows its original paper | tdcommons.ai |
| repoDB | `data/layers/repodb/` | no licence file in the repository; published with doi:10.1038/sdata.2017.29 | github.com/adam-sam-brown/repoDB |

## What that means in practice

* **Non-commercial use only** for anything that contains OptimusKG: the NC term applies to the graph and to
  everything fitted on it (`cache/`, `runs/`). Share-alike applies to redistributed derivatives.
* OptimusKG itself integrates upstream sources (Open Targets, DrugCentral, ...), each with its own terms; its
  authors state that it does not override them. Check those before any commercial or redistributive use.
* If you need a fully permissive stack, delete `data/optimuskg`, `cache/` and `runs/` and rebuild on a graph
  you are licensed to use; the loaders read identifiers, not OptimusKG-specific structure beyond
  `src/repurpose/matrices.py`.
* repoDB and Hetionet ship without an explicit licence file; they are included as published research
  resources and cited. Remove them if you need to be certain.

This is a summary for convenience, not legal advice. The authoritative text is each source's own record.
