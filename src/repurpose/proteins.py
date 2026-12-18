"""The protein layer: sequence, domain family and peptide features for every gene the graph knows.

WHY THIS EXISTS. Until now a "gene" in this system was an identifier with edges hanging off it. Nothing in
the pipeline could say what the protein IS - how long, what families it belongs to, where it sits in the
cell, whether it is a secreted peptide. The graph could tell you that drug X targets gene G and that disease
D involves gene H; it could never tell you that G and H are the same protein family, which is the oldest and
most defensible route to an off-target hypothesis the graph has not already written down.

The prediction rule the user asked for, stated plainly: if protein A and protein B are homologous, a drug
that binds A plausibly binds B, so a drug indicated through A transfers to the diseases that run through B.

TWO INSTRUMENTS, deliberately, because they answer different questions at different costs:

  domain architecture   Pfam and InterPro assignments from UniProt. These ARE multiple-sequence alignments -
                        a Pfam family is an HMM profile built from a curated MSA of the family - so joining
                        on them buys the MSA signal without running an MSA, over all 20,429 reviewed human
                        proteins instead of a feasible subset. This is what becomes a CHANNEL.
  Needleman-Wunsch      exact global alignment, BLOSUM62, affine gaps, through Biopython's PairwiseAligner.
                        Run ON DEMAND for a named pair, because 3,284 drug targets against 12,470
                        disease-associated genes is 41 million alignments and nobody is doing that on a
                        shared GPU box. This is what a researcher inspecting one hypothesis gets, and what
                        the validation set is scored with.

Source: UniProt reviewed human proteome (SwissProt), CC-BY 4.0, 20,429 entries. Joined on ACCESSION only -
M["gene_uniprot"] already maps 19,411 gene concepts to a reviewed accession. Protein NAMES are never used as
a key; the Hetionet ENTREZ-vs-ENSEMBL merge that mapped 1 edge of 2.25M is the standing warning.

HONEST LIMITS, to print wherever a number from here appears
  * Global sequence identity is a poor proxy for a shared BINDING SITE. Two kinases can be 30% identical
    overall with near-identical ATP pockets; two proteins 60% identical can bind nothing in common. Pocket
    comparison is the right instrument and we do not have it.
  * A shared Pfam domain means shared fold and usually shared chemistry, not shared ligand. ABL1 and every
    other tyrosine kinase share PF07714; imatinib does not hit every other tyrosine kinase.
  * Coverage is the REVIEWED human proteome only. Unreviewed entries, isoforms and non-human targets are
    absent, and a gene without an accession scores zero - which is a missing measurement, not a negative.
"""
from __future__ import annotations
import gzip, os, pickle
import numpy as np
import scipy.sparse as sp

FASTA = "data/layers/uniprot/human_reviewed.fasta.gz"
FEATS = "data/layers/uniprot/human_features.tsv.gz"
SITES = "data/layers/uniprot/human_sites.tsv.gz"
CACHE = "cache/proteins.pkl"

# How far a residue-level claim can be trusted. UniProt stamps every feature with an ECO evidence code and
# they are NOT equivalent: a residue seen in a crystal structure is a different kind of fact from one
# inferred by a sequence rule. Collapsing them would be the same error as treating a trial-derived
# indication as an approval.
EVIDENCE_TIER = [
    ("structure",   ("ECO:0007744",)),                    # from a PDB entry
    ("experiment",  ("ECO:0000269",)),                    # published experiment
    ("curator",     ("ECO:0000305", "ECO:0000250")),      # curator inference / similarity
    ("rule",        ("ECO:0000255", "ECO:0000256")),      # sequence rule, automatic
]


def _tier(ev: str) -> str:
    for name, codes in EVIDENCE_TIER:
        if any(c in ev for c in codes): return name
    return "unstated"


def _parse_sites(cell: str, kind: str) -> list[dict]:
    """UniProt's flat feature column -> one dict per annotated residue (or span).

    The column looks like:
      BINDING 124; /ligand="3-oxoeicosanoyl-CoA"; /ligand_id="ChEBI:CHEBI:65115"; /evidence="ECO:0000269|
      PubMed:34117479, ECO:0007744|PDB:6Y7F"; BINDING 137; ...
    Entries are separated by "; " and a new one starts at the keyword, so split on the keyword rather than
    on semicolons - ligand names contain both.
    """
    import re
    out = []
    if not cell or not cell.strip(): return out
    for chunk in re.split(rf"(?={kind}\s)", cell):
        chunk = chunk.strip()
        if not chunk.startswith(kind): continue
        m = re.match(rf"{kind}\s+(\d+)(?:\.\.(\d+))?", chunk)
        if not m: continue
        start = int(m.group(1)); end = int(m.group(2) or m.group(1))
        lig = re.search(r'/ligand="([^"]+)"', chunk)
        lid = re.search(r'/ligand_id="([^"]+)"', chunk)
        note = re.search(r'/ligand_note="([^"]+)"', chunk)
        ev = re.search(r'/evidence="([^"]+)"', chunk)
        pdbs = re.findall(r"PDB:([0-9A-Za-z]{4})", chunk)
        out.append({"kind": kind, "start": start, "end": end,
                    "ligand": lig.group(1) if lig else None,
                    "ligand_id": lid.group(1) if lid else None,
                    "note": note.group(1) if note else None,
                    "evidence": _tier(ev.group(1) if ev else ""),
                    "pdb": sorted(set(pdbs))[:4]})
    return out


def _read_fasta(path):
    seqs = {}
    with gzip.open(path, "rt") as f:
        acc, buf = None, []
        for ln in f:
            if ln.startswith(">"):
                if acc: seqs[acc] = "".join(buf)
                parts = ln[1:].split("|")
                acc = parts[1] if len(parts) > 2 else parts[0].split()[0]
                buf = []
            else:
                buf.append(ln.strip())
        if acc: seqs[acc] = "".join(buf)
    return seqs


def _split(v):
    return [x for x in str(v or "").replace(" ", "").split(";") if x]


class ProteinBank:
    """UniProt facts, keyed by gene CONCEPT index so everything else in repurpose/ can use them directly."""

    def __init__(self, M, cache=CACHE, verbose=True):
        self.M = M
        self.uni = M.get("gene_uniprot") or {}
        if os.path.exists(cache):
            d = pickle.load(open(cache, "rb"))
        else:
            d = self._build(verbose=verbose)
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            pickle.dump(d, open(cache, "wb"))
        self.seq = d["seq"]                 # concept -> amino-acid sequence
        self.pfam = d["pfam"]               # concept -> set of Pfam ids
        self.interpro = d["interpro"]       # concept -> set of InterPro ids
        self.family = d["family"]           # concept -> UniProt "Protein families" string
        self.location = d["location"]       # concept -> subcellular location text
        self.signal = d["signal"]           # concept -> True if a signal peptide is annotated
        self.peptide = d["peptide"]         # concept -> True if PEPTIDE features are annotated
        self.length = d["length"]
        self.sites = d.get("sites", {})            # concept -> list of residue-level site dicts
        self._dom = None; self._dom_cols = None
        self._aligner = None
        if verbose:
            print(f"proteins: {len(self.seq)} sequences, {sum(1 for v in self.pfam.values() if v)} with Pfam, "
                  f"{sum(1 for v in self.peptide.values() if v)} carrying peptide features")

    # ---------------------------------------------------------------- build
    def _build(self, verbose=True):
        if not (os.path.exists(FASTA) and os.path.exists(FEATS)):
            raise FileNotFoundError(f"missing {FASTA} / {FEATS} - run scripts/36_download_proteins.sh")
        raw = _read_fasta(FASTA)
        by_acc = {}
        with gzip.open(FEATS, "rt") as f:
            head = f.readline().rstrip("\n").split("\t")
            col = {h: i for i, h in enumerate(head)}
            for ln in f:
                r = ln.rstrip("\n").split("\t")
                if len(r) < len(head): r += [""] * (len(head) - len(r))
                a = r[col["Entry"]]
                by_acc[a] = {
                    "pfam": set(_split(r[col["Pfam"]])),
                    "interpro": set(_split(r[col["InterPro"]])),
                    "family": r[col["Protein families"]],
                    "location": r[col["Subcellular location [CC]"]][:300],
                    "signal": bool(r[col["Signal peptide"]].strip()),
                    "peptide": bool(r[col["Peptide"]].strip()),
                    "length": int(r[col["Length"]] or 0),
                }
        # Curated residue-level sites: BINDING (ligand-contacting), ACT_SITE (catalytic), SITE (other).
        # Real annotations with named ligands and evidence codes - not a pocket prediction, and the
        # distinction matters: this says "this residue contacts this ligand", not "a drug would bind here".
        sites_by_acc = {}
        if os.path.exists(SITES):
            with gzip.open(SITES, "rt") as f:
                h = f.readline().rstrip("\n").split("\t")
                col = {k: i for i, k in enumerate(h)}
                for ln in f:
                    r = ln.rstrip("\n").split("\t")
                    if len(r) < len(h): r += [""] * (len(h) - len(r))
                    rec = []
                    for label, kw in (("Binding site", "BINDING"), ("Active site", "ACT_SITE"),
                                      ("Site", "SITE")):
                        if label in col: rec += _parse_sites(r[col[label]], kw)
                    if rec: sites_by_acc[r[col["Entry"]]] = rec

        seq, pfam, ipr, fam, loc, sig, pep, ln_, sites = {}, {}, {}, {}, {}, {}, {}, {}, {}
        for ci, acc in self.uni.items():
            s = raw.get(acc)
            if s is None: continue
            seq[int(ci)] = s
            f = by_acc.get(acc, {})
            pfam[int(ci)] = f.get("pfam", set()); ipr[int(ci)] = f.get("interpro", set())
            fam[int(ci)] = f.get("family", ""); loc[int(ci)] = f.get("location", "")
            sig[int(ci)] = f.get("signal", False); pep[int(ci)] = f.get("peptide", False)
            ln_[int(ci)] = f.get("length", len(s))
            if acc in sites_by_acc: sites[int(ci)] = sites_by_acc[acc]
        if verbose:
            print(f"proteins: matched {len(seq)} of {len(self.uni)} gene concepts to a reviewed sequence")
        if verbose:
            print(f"proteins: {len(sites)} gene concepts carry curated residue-level sites")
        return {"seq": seq, "pfam": pfam, "interpro": ipr, "family": fam,
                "location": loc, "signal": sig, "peptide": pep, "length": ln_, "sites": sites}

    # ---------------------------------------------------------------- domain architecture
    def domain_matrix(self, which="interpro") -> sp.csr_matrix:
        """gene concept x domain, L2-normalised per gene, over the full concept space.

        L2 rather than raw counts so a 40-domain titin does not dominate every dot product it appears in -
        the same correction `DGn`/`DTn` already apply on the graph side.
        """
        if self._dom is not None and self._dom_cols == which: return self._dom
        src = self.interpro if which == "interpro" else self.pfam
        cols: dict[str, int] = {}
        rows, cs = [], []
        for ci, ds in src.items():
            for d in ds:
                rows.append(int(ci)); cs.append(cols.setdefault(d, len(cols)))
        if not rows:
            self._dom = sp.csr_matrix((self.M["N"], 1), dtype=np.float32); self._dom_cols = which
            return self._dom
        A = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cs)),
                          shape=(self.M["N"], len(cols)), dtype=np.float32)
        nrm = np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel()); nrm[nrm == 0] = 1.0
        self._dom = sp.diags(1.0 / nrm) @ A
        self._dom_cols = which
        return self._dom.tocsr()

    def domain_similarity(self, gvec: np.ndarray, which="interpro") -> np.ndarray:
        """Spread a gene weight vector across every protein that shares its domain architecture.

        This is the channel primitive and the cheap stand-in for an MSA: a Pfam/InterPro family IS a curated
        multiple alignment, so two proteins in one family have already been aligned by someone who did it
        properly.
        """
        A = self.domain_matrix(which)
        return np.asarray(A @ (A.T @ gvec)).ravel().astype(np.float32)

    # ---------------------------------------------------------------- exact alignment, on demand
    def _get_aligner(self):
        if self._aligner is None:
            from Bio import Align
            from Bio.Align import substitution_matrices
            al = Align.PairwiseAligner()
            al.mode = "global"                              # Needleman-Wunsch
            al.substitution_matrix = substitution_matrices.load("BLOSUM62")
            al.open_gap_score = -11.0                       # the standard BLAST/EMBOSS affine pair
            al.extend_gap_score = -1.0
            al.end_gap_score = 0.0                          # free end gaps: domains of unequal length
            self._aligner = al
        return self._aligner

    def align(self, a, b, max_len=4000) -> dict:
        """Needleman-Wunsch between two gene concepts. Returns `ok: False` with a reason, never an exception.

        `max_len` is a real guard, not timidity: alignment is O(n*m) and titin is 34,350 residues, so a
        single unguarded pair would hang the request that asked for it.
        """
        sa, sb = self.seq.get(int(a)), self.seq.get(int(b))
        nm = lambda c: self.M["concepts"][int(c)][1]
        if sa is None or sb is None:
            missing = nm(a) if sa is None else nm(b)
            return {"ok": False, "reason": f"no reviewed human sequence recorded for {missing}"}
        if len(sa) > max_len or len(sb) > max_len:
            return {"ok": False, "reason": f"sequence longer than {max_len} residues "
                                           f"({len(sa)} / {len(sb)}); global alignment is O(n*m)"}
        try:
            al = self._get_aligner()
            aln = al.align(sa.replace("U", "C").replace("X", "A"), sb.replace("U", "C").replace("X", "A"))
            best = aln[0]
            ta, tb = best[0], best[1]
            ident = sum(1 for x, y in zip(ta, tb) if x == y and x != "-")
            aligned = sum(1 for x, y in zip(ta, tb) if x != "-" and y != "-")
            return {"ok": True, "a": nm(a), "b": nm(b),
                    "accession": [self.uni.get(int(a)), self.uni.get(int(b))],
                    "length": [len(sa), len(sb)],
                    "score": float(best.score),
                    "identity": float(ident / max(aligned, 1)),
                    "aligned_residues": int(aligned),
                    "coverage": float(aligned / max(min(len(sa), len(sb)), 1)),
                    "shared_pfam": sorted(self.pfam.get(int(a), set()) & self.pfam.get(int(b), set())),
                    "shared_interpro": sorted(self.interpro.get(int(a), set())
                                              & self.interpro.get(int(b), set()))[:12],
                    "method": "Needleman-Wunsch global, BLOSUM62, gap open -11 / extend -1, free end gaps",
                    "limits": "Global identity is a poor proxy for a shared BINDING SITE. Two kinases can be "
                              "30% identical overall and share an ATP pocket; two proteins 60% identical can "
                              "bind nothing in common."}
        except Exception as e:
            return {"ok": False, "reason": f"{type(e).__name__}: {e}"[:200]}

    # ---------------------------------------------------------------- binding sites
    def binding_sites(self, ci: int) -> dict:
        """Curated residue-level sites for this protein, grouped by the ligand they contact.

        THIS IS NOT A POCKET PREDICTION and must never be presented as one. Every residue here was put
        there by a curator reading an experiment or a structure; the system does no pocket detection and no
        docking. What it gives you is the honest half of the question "where does something bind": the
        places where something is KNOWN to.
        """
        ci = int(ci)
        rec = self.sites.get(ci)
        if not rec:
            if ci not in self.seq:
                return {"ok": False, "reason": "no reviewed human sequence recorded for this gene"}
            return {"ok": False, "gene": self.M["concepts"][ci][1],
                    "accession": self.uni.get(ci),
                    "reason": "no residue-level binding or active site is curated for this protein. That is "
                              "missing annotation, not evidence that nothing binds it."}
        by_lig: dict[str, list] = {}
        for s in rec:
            key = s.get("ligand") or ("catalytic" if s["kind"] == "ACT_SITE" else "unspecified")
            by_lig.setdefault(key, []).append(s)
        best = {}
        for k, v in by_lig.items():
            tiers = [s["evidence"] for s in v]
            order = [n for n, _ in EVIDENCE_TIER] + ["unstated"]
            best[k] = min(tiers, key=lambda x: order.index(x) if x in order else 99)
        pdbs = sorted({p for s in rec for p in s.get("pdb", [])})
        return {"ok": True, "gene": self.M["concepts"][ci][1], "accession": self.uni.get(ci),
                "n_sites": len(rec), "n_ligands": len(by_lig),
                "ligands": [{"ligand": k, "residues": sorted({s["start"] for s in v})[:40],
                             "n_residues": len({s["start"] for s in v}),
                             "chebi": next((s["ligand_id"] for s in v if s.get("ligand_id")), None),
                             "note": next((s["note"] for s in v if s.get("note")), None),
                             "best_evidence": best[k]}
                            for k, v in sorted(by_lig.items(), key=lambda kv: -len(kv[1]))],
                "pdb_entries": pdbs[:8],
                "source": "UniProt curated BINDING / ACT_SITE / SITE features",
                "limits": "These are CURATED CONTACT RESIDUES for the ligands listed, not a druggable "
                          "pocket and not a docking result. A protein with no annotation here is "
                          "unannotated, not unbindable. Nothing in this system detects pockets or docks."}

    # ---------------------------------------------------------------- peptide modality
    def is_peptide_like(self, ci: int) -> bool:
        """A protein that is processed into peptides or carries a signal peptide - the secreted/peptide axis
        the small-molecule physics tools are blind to."""
        return bool(self.peptide.get(int(ci)) or self.signal.get(int(ci)))

    def describe(self, ci: int) -> dict:
        ci = int(ci)
        if ci not in self.seq:
            return {"ok": False, "reason": "no reviewed human sequence recorded for this gene"}
        return {"ok": True, "accession": self.uni.get(ci), "length": self.length.get(ci),
                "family": self.family.get(ci) or None,
                "pfam": sorted(self.pfam.get(ci, set())), "interpro": sorted(self.interpro.get(ci, set()))[:12],
                "subcellular_location": self.location.get(ci) or None,
                "signal_peptide": bool(self.signal.get(ci)), "peptide_features": bool(self.peptide.get(ci)),
                "source": "UniProt reviewed human proteome (SwissProt), CC-BY 4.0"}

    def coverage(self) -> dict:
        M = self.M
        genes = np.where(M["ctype"] == M["TI"]["gene"])[0]
        tgt = np.asarray((M["DT"] > 0).sum(0)).ravel()
        dg = np.asarray((M["DG"] > 0).sum(0)).ravel()
        t = [int(g) for g in genes if tgt[g] > 0]; d = [int(g) for g in genes if dg[g] > 0]
        return {"sequences": len(self.seq),
                "drug_targets": len(t), "drug_targets_with_sequence": sum(1 for g in t if g in self.seq),
                "disease_genes": len(d), "disease_genes_with_sequence": sum(1 for g in d if g in self.seq),
                "with_pfam": sum(1 for v in self.pfam.values() if v),
                "with_peptide_features": sum(1 for v in self.peptide.values() if v)}
