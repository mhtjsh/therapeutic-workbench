"""Entity linking: mention -> KG node group.

Candidate sources (all derived from the KG itself):
  1. exact / normalised match against node `name`, `synonyms`, `trade_names`, gene full name  (entity_index.parquet)
  2. Neo4j fulltext index `entity_names` (fuzzy)  -> handles typos / partial names
Rerank: Qwen3-Embedding-0.6B cosine between mention and candidate name (computed only for the few candidates).
A resolved entity is a *group*: all ids sharing the same normalised name & type (ontology duplicates such as
MONDO/EFO/DOID diseases), plus, for drugs, salt/formulation relatives via DRUG_DRUG PARENT edges.
"""
from __future__ import annotations
import re, math
from dataclasses import dataclass, field
import polars as pl
from . import config

def norm(s: str) -> str:
    s = s.lower().replace("’", "'")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

@dataclass
class Entity:
    mention: str; type: str; name: str; ids: list[str]; score: float; how: str
    alternatives: list[dict] = field(default_factory=list)
    @property
    def ok(self): return bool(self.ids)

class Linker:
    def __init__(self, graph, use_embeddings=True):
        self.g = graph
        df = pl.read_parquet(config.ENTITY_INDEX).filter(pl.col("name").is_not_null())
        self.meta: dict[str, tuple[str, str]] = {}      # id -> (type, name)
        self.alias: dict[str, list[tuple[str, int]]] = {}  # norm alias -> [(id, kind 0=name 1=alias)]
        self.group: dict[tuple[str, str], list[str]] = {}  # (type, norm name) -> ids
        for id_, name, aliases, typ in df.select("id", "name", "aliases", "type").iter_rows():
            self.meta[id_] = (typ, name)
            n = norm(name)
            if n:
                self.alias.setdefault(n, []).append((id_, 0)); self.group.setdefault((typ, n), []).append(id_)
            for a in set(aliases or []):
                na = norm(a)
                if na and na != n: self.alias.setdefault(na, []).append((id_, 1))
        self._emb = None; self.use_embeddings = use_embeddings
        self._deg = None
        import collections, math
        df = collections.Counter()
        for a in self.alias: df.update(set(a.split()))
        n = max(len(self.alias), 1)
        self._idf = {t: math.log(1 + n / (1 + c)) for t, c in df.items()}
        self._idf_default = math.log(1 + n)
        self._load_classes()

    def _load_classes(self):
        """Drug CLASSES as first-class linkable entities.

        A class resolves to the KG ids of its MEMBER DRUGS, which means every existing drug template works on
        a class with no change: ask for the indications of 'beta blockers' and the same Cypher runs with 49
        drugs' ids instead of one. OptimusKG has no class node, so this layer comes from
        src/repurpose/drug_classes.py (mechanism rules over our own DRUG_GENE edges, INN stems, NDF-RT).
        """
        self.classes: dict[str, list[str]] = {}
        self.class_sources: dict[str, dict] = {}
        try:
            import pickle, os, sys
            cache = config.ROOT / "cache" / "matrices.pkl"
            if not os.path.exists(cache): return
            sys.path.insert(0, str(config.ROOT / "src"))
            M = pickle.load(open(cache, "rb"))
            A = M.get("CLASS"); names = M.get("class_names")
            if A is None or not names: return
            self.class_sources = M.get("class_sources") or {}
            for i, nm in enumerate(names):
                ids: list[str] = []
                for c in A[i].indices: ids.extend(M["concepts"][int(c)][2])
                if ids: self.classes[norm(nm)] = ids
                # plural and hyphen variants people actually type
                for v in {nm + "s", nm.replace(" ", "-"), nm.replace("-", " "), nm + " drugs",
                          nm + " medications", nm + " agents"}:
                    if norm(v) and norm(v) not in self.classes: self.classes[norm(v)] = ids
        except Exception:
            self.classes = {}

    @property
    def deg(self) -> dict[str, float]:
        """KG degree per node, normalised to 0..1 on a log scale.

        Used only to break near-ties: among candidates that match a mention equally well, the one the graph
        knows most about is the canonical reading. Without it, a generic mention like "high cholesterol" can
        land on a rare sub-type ("hypercholesterolemia, familial, 1") instead of the common concept.
        """
        if self._deg is None:
            try:
                rows = self.g.driver.session().run(
                    "MATCH (n) WHERE n.name IS NOT NULL RETURN n.id AS id, count{(n)--()} AS d").data()
                import math
                self._deg = {r["id"]: math.log1p(r["d"]) for r in rows}
                mx = max(self._deg.values()) or 1.0
                self._deg = {k: v / mx for k, v in self._deg.items()}
            except Exception:
                self._deg = {}
        return self._deg

    # ---------- embeddings
    _EMB_LOCK = __import__("threading").Lock()

    def _embedder(self):
        """Load Qwen3-Embedding once, under a lock, and prove it works before publishing it.

        Two bugs lived here, both of which only ever hit the FIRST request after a restart - which is
        exactly the request a person is watching:

        * RACE. `warm()` loads the model on a background thread while an incoming request loads it on the
          worker thread. Both constructed a SentenceTransformer; the second load left the module half-cast
          and the request died with "expected mat1 and mat2 to have the same dtype, but got:
          float != c10::Half". The next request worked, which is why it went unnoticed.
        * UNVERIFIED FALLBACK. The old chain assumed that a constructor which did not raise had produced a
          usable model. On a shared GPU it can produce one that raises on first encode instead.

        So the model is now built inside the lock, test-encoded immediately, and only assigned if that
        succeeds; each fallback is tried the same way. The ladder is cuda-fp16 -> cuda-fp32 -> cpu, because
        only a handful of short strings are encoded per query and CPU is a perfectly acceptable floor.
        """
        if self._emb is not None: return self._emb
        with Linker._EMB_LOCK:
            if self._emb is not None: return self._emb        # another thread won the race
            from sentence_transformers import SentenceTransformer
            import torch
            dev = config.EMBED_DEVICE if torch.cuda.is_available() else "cpu"
            attempts = ([("cuda", {"torch_dtype": "float16"}), ("cuda", {}), ("cpu", {})]
                        if dev == "cuda" else [("cpu", {})])
            last = None
            for device, kwargs in attempts:
                try:
                    m = SentenceTransformer(config.EMBED_MODEL, device=device, model_kwargs=kwargs)
                    m.encode(["warm"], normalize_embeddings=True)   # prove it before publishing it
                    self._emb = m
                    return self._emb
                except Exception as e:
                    last = e
            raise RuntimeError(f"could not load {config.EMBED_MODEL} on any device: {last}")

    def _cos(self, mention: str, texts: list[str]) -> list[float]:
        if not texts: return []
        m = self._embedder()
        q = m.encode([f"Instruct: Given a biomedical entity mention, retrieve the official name of the entity\nQuery: {mention}"], normalize_embeddings=True)
        d = m.encode(texts, normalize_embeddings=True, batch_size=32)
        return (d @ q[0]).tolist()

    # ---------- candidates
    def _fulltext(self, mention: str, types: set[str], k=25) -> list[tuple[str, float]]:
        toks = [t for t in norm(mention).split() if t]
        if not toks: return []
        esc = lambda t: re.sub(r'([+\-&|!(){}\[\]^"~*?:\\/])', r"\\\1", t)
        # Requiring EVERY token (AND) means one extra word kills the match: "drug-induced SYSTEMIC lupus
        # erythematosus" could never reach "drug-induced lupus erythematosus". Score on overlap instead and
        # let the ranking decide, with the exact phrase boosted hard.
        phrase = '"' + " ".join(esc(t) for t in toks) + '"^8'
        loose = " OR ".join(esc(t) + ("~" if len(t) > 4 else "") for t in toks)
        q = f"{phrase} OR ({loose})"
        try:
            rows = self.g.driver.session().run(
                "CALL db.index.fulltext.queryNodes('entity_names', $q, {limit: $k}) YIELD node, score "
                "RETURN node.id AS id, score", q=q, k=k * 3).data()
        except Exception:
            return []
        out = [(r["id"], r["score"]) for r in rows if r["id"] in self.meta and (not types or self.meta[r["id"]][0] in types)]
        return out[:k]

    def _coverage(self, mention: str, cand_name: str) -> float:
        """How much of the mention's INFORMATION the candidate actually accounts for.

        Plain string similarity says "bilateral renal artery stenosis" and "bilateral renal agenesis" are
        close - they share two of three leading words. But the words they do not share, 'artery' and
        'stenosis', are the ones that carry the diagnosis: one is a narrowed vessel, the other a missing
        kidney. Weighting each token by its inverse document frequency makes the rare clinical noun count
        for far more than the common modifier, so dropping it is penalised properly.
        """
        mt = [t for t in norm(mention).split() if len(t) > 2]
        if not mt: return 1.0
        ct = set(norm(cand_name).split())
        from rapidfuzz import fuzz
        def covered(t: str) -> bool:
            # Tolerate typos and morphology (imatinb~imatinib 93, alzheimers~alzheimer 95) while still
            # refusing a different clinical noun (stenosis~agenesis 63, cancer~carcinoma 40). 85 sits in
            # the gap, measured on exactly those pairs.
            if t in ct: return True
            return any(len(c) >= 4 and fuzz.ratio(t, c) >= 85 for c in ct)
        tot = sum(self._idf.get(t, self._idf_default) for t in mt)
        hit = sum(self._idf.get(t, self._idf_default) for t in mt if covered(t))
        return hit / tot if tot else 1.0

    def link(self, mention: str, types: list[str] | None = None, min_score=0.55) -> Entity:
        T = set(types or [])
        n = norm(mention)
        # a drug CLASS answers any question a drug answers, so it is tried first when a Drug was asked for
        if (not T or "Drug" in T or "DrugClass" in T) and n in getattr(self, "classes", {}):
            ids = self.classes[n]
            canon = next((k for k in self.classes if self.classes[k] is ids), n)
            return Entity(mention, "DrugClass", mention.strip(), ids, 1.0,
                          "drug class (" + ", ".join(f"{k}:{v}" for k, v in
                                                     (self.class_sources.get(canon) or {}).items()) + ")" or "drug class")
        cands: dict[str, dict] = {}
        for id_, kind in self.alias.get(n, []):
            typ, name = self.meta[id_]
            if T and typ not in T: continue
            c = cands.setdefault(id_, {"ft": 0.0, "exact": 0})
            c["exact"] = max(c["exact"], 2 if (kind == 0) else 1)
        ft = self._fulltext(mention, T)
        top = ft[0][1] if ft else 1
        for id_, sc in ft:
            cands.setdefault(id_, {"ft": 0.0, "exact": 0})["ft"] = sc / top
        if not cands:
            return Entity(mention, (types or ["?"])[0], "", [], 0.0, "none")
        ids = list(cands)
        names = [self.meta[i][1] for i in ids]
        cos = self._cos(mention, names) if self.use_embeddings else [0.0] * len(ids)
        scored = []
        for i, name, cs in zip(ids, names, cos):
            c = cands[i]
            if c["exact"] == 2: s = 1.0
            elif c["exact"] == 1: s = 0.93 + 0.05 * max(cs, 0)
            else: s = 0.6 * max(cs, 0) + 0.4 * c["ft"] if self.use_embeddings else 0.7 * c["ft"]
            s += 0.03 * self.deg.get(i, 0.0)          # tie-break toward the canonical (better-connected) concept
            if cands[i]["exact"] == 0:                # fuzzy matches must also ACCOUNT for the mention
                cov = self._coverage(mention, name)
                s *= 0.35 + 0.65 * cov
                if cov < 0.5: s *= 0.5                # dropped the diagnosis-carrying word: push it below threshold
            scored.append((min(s, 1.0), i, name))
        scored.sort(key=lambda x: (-x[0], len(x[2])))
        best_s, best_id, best_name = scored[0]
        typ = self.meta[best_id][0]
        # If several unrelated concepts score about the same, the top one is a coin toss. Saying "not
        # confident" and showing the alternatives is strictly better than committing to a guess, because a
        # confidently wrong disease is more dangerous downstream than no answer at all.
        rivals = [x for x in scored[1:4] if norm(x[2]) != norm(best_name)]
        ambiguous = bool(rivals) and (best_s - rivals[0][0]) < 0.04 and cands[best_id]["exact"] == 0
        if ambiguous:
            return Entity(mention, typ, best_name, [], round(best_s, 3), "not confident: several concepts score alike",
                          [{"id": i, "name": nm, "type": self.meta[i][0], "score": round(sc, 3)} for sc, i, nm in scored[:5]])
        if best_s < min_score:
            return Entity(mention, typ, best_name, [], best_s, "below_threshold",
                          [{"id": i, "name": nm, "type": self.meta[i][0], "score": round(s, 3)} for s, i, nm in scored[:5]])
        grp = list(self.group.get((typ, norm(best_name)), [best_id]))
        if typ == "Drug": grp = self._drug_family(grp)
        alts, seen = [], {norm(best_name)}
        for s, i, nm in scored[1:]:
            if norm(nm) in seen: continue
            seen.add(norm(nm)); alts.append({"id": i, "name": nm, "type": self.meta[i][0], "score": round(s, 3)})
            if len(alts) == 4: break
        how = "exact" if cands[best_id]["exact"] else "fuzzy+embedding"
        return Entity(mention, typ, best_name, grp, round(best_s, 3), how, alts)

    def _drug_family(self, ids: list[str]) -> list[str]:
        """Add parent/child forms (salts, formulations) recorded in the KG as DRUG_DRUG PARENT edges."""
        try:
            rows = self.g.driver.session().run(
                "MATCH (a:Drug)-[r:DRUG_DRUG]-(b:Drug) WHERE a.id IN $ids AND r.relation='PARENT' RETURN DISTINCT b.id AS id", ids=ids).data()
        except Exception:
            return ids
        return list(dict.fromkeys(ids + [r["id"] for r in rows]))

    # ---------- dictionary scan (n-gram) for mentions the extractor missed / answer verification
    STOP = set("a an the of in for to and or with by on is are what which who how does do can may it its be as at from that this these those used use treat treats treatment drug drugs gene genes disease diseases target targets side effect effects interact interaction candidates candidate repurpose repurposing".split())
    def scan(self, text: str, max_n=6) -> list[dict]:
        toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-']*", text)
        out, i = [], 0
        while i < len(toks):
            hit = None
            for n in range(min(max_n, len(toks) - i), 0, -1):
                span = " ".join(toks[i:i + n]); nn = norm(span)
                if not nn or nn in self.STOP or (n == 1 and (len(nn) < 4 and not span.isupper())): continue
                if nn in self.alias:
                    cand = [(x, k) for x, k in self.alias[nn]]
                    # single lower-case word hits must be an official name (avoid common words that are drug synonyms)
                    if n == 1 and not any(k == 0 for _, k in cand) and not span.isupper(): continue
                    hit = (n, span, cand); break
            if hit:
                n, span, cand = hit
                types = sorted({self.meta[x][0] for x, _ in cand})
                out.append({"mention": span, "types": types}); i += n
            else: i += 1
        return out
