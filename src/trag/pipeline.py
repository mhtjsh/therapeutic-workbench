"""End-to-end: question -> intent/slots -> entity linking -> template Cypher -> evidence -> grounded answer."""
from __future__ import annotations
import re, time
from dataclasses import dataclass, field, asdict
from . import config
from .graph import Graph, CypherRejected
from .linker import Linker, Entity
from .llm import LLM
from .extractor import extract, reconcile, pair_route
from . import literature
from .templates import T, PK_RELS, MIN_ASSOC

ANSWER_PROMPT = """You are a pharmacology assistant. Answer the question using ONLY the numbered evidence below, which was retrieved from the OptimusKG biomedical knowledge graph.
Rules:
- Cite evidence as [n] after each claim. Never state a fact that is not in the evidence.
- If the evidence is empty or does not answer the question, say so plainly; absence from the graph is not proof of absence in reality.
- Evidence marked HYPOTHESIS is computational (graph-derived) and unvalidated: present it as candidates for further study, not as established treatments.
- Be concise (at most ~110 words); group similar items; mention the strongest evidence first.

Question: {question}

Entities resolved: {entities}

Evidence:
{evidence}

Answer:"""

SCHEMA_TEXT = """Node labels & key properties: Drug(id,name,is_approved,type,description,synonyms,trade_names,maximum_clinical_trial_phase), Gene(id,name=symbol,full_name,synonyms),
Disease(id,name,description,synonyms), Phenotype(id,name), Pathway(id,name), Anatomy, BiologicalProcess, CellularComponent, MolecularFunction, Exposure (all have id,name).
Relationship types (all carry property relation and sources_direct): DRUG_GENE(relation: TARGET|INHIBITOR|AGONIST|ANTAGONIST|ENZYME|TRANSPORTER|CARRIER|...),
DRUG_DISEASE(relation: INDICATION|CONTRAINDICATION|OFF_LABEL_USE; highest_clinical_trial_phase), DRUG_PHENOTYPE(relation: ADVERSE_DRUG_REACTION|CONTRAINDICATION|...),
DRUG_DRUG(relation: SYNERGISTIC_INTERACTION|PARENT; interaction_description), DISEASE_GENE(evidence_score), DISEASE_PHENOTYPE, DISEASE_DISEASE(relation PARENT: parent->child),
PATHWAY_GENE, GENE_GENE, PHENOTYPE_GENE, ANATOMY_GENE, PATHWAY_PATHWAY, plus *_BIOLOGICAL_PROCESS/_CELLULAR_COMPONENT/_MOLECULAR_FUNCTION links."""

@dataclass
class Result:
    question: str
    intent: str = ""
    entities: list = field(default_factory=list)
    cypher: str = ""
    params: dict = field(default_factory=dict)
    rows: int = 0
    evidence: list = field(default_factory=list)
    answer: str = ""
    warnings: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    route: str = "template"

class RAG:
    def __init__(self, use_llm=True, use_embeddings=True):
        self.graph = Graph()
        self.linker = Linker(self.graph, use_embeddings=use_embeddings)
        self.llm = LLM()
        self.use_llm = use_llm
        with self.graph.driver.session() as s:
            rels = {r[0] for r in s.run("MATCH ()-[r:DRUG_GENE]->() RETURN DISTINCT r.relation")}
        self.pd_rels = sorted(rels - set(PK_RELS))

    # ------------------------------------------------------------------ steps
    def understand(self, q: str) -> dict:
        if self.use_llm and self.llm.alive():
            try: return pair_route(reconcile(extract(self.llm, q), self.linker), self.linker)
            except Exception as e: return {"intent": "other", "entities": [], "error": str(e)}
        return {"intent": "other", "entities": [], "error": "llm unavailable"}

    def resolve(self, ex: dict, q: str, res: Result) -> dict[str, Entity] | None:
        t = T[ex["intent"]]
        mentions = list(ex["entities"])
        # dictionary scan backs up the LLM when it missed an entity of a needed type
        need = [s.rstrip("?") for s in t.slots if not s.endswith("?")]
        ents: dict[str, Entity] = {}
        order = sorted(mentions, key=lambda m: m.get("role") != "primary")
        used = set()
        for slot in t.slots:
            opt = slot.endswith("?"); name = slot.rstrip("?"); types = t.slots[slot]
            pick = next((m for m in order if id(m) not in used and (not types or m["type"] in types)), None)
            if pick is None and not types:
                pick = next((m for m in order if id(m) not in used), None)
            if pick is None:
                scan = [h for h in self.linker.scan(q) if (not types or set(h["types"]) & set(types))]
                scan = [h for h in scan if h["mention"] not in {m["mention"] for m in mentions if id(m) in used}]
                if scan: pick = {"mention": scan[0]["mention"], "type": (set(types) & set(scan[0]["types"]) or set(scan[0]["types"])).pop()}
            if pick is None:
                if opt: continue
                res.warnings.append(f"no {'/'.join(types) or 'entity'} mention found for slot '{name}'"); return None
            used.add(id(pick))
            e = self.linker.link(pick["mention"], types or None)
            if not e.ok:
                if opt: continue
                res.warnings.append(f"could not link '{pick['mention']}' (best: {e.name or '-'} {e.score}; alternatives {[a['name'] for a in e.alternatives[:3]]})"); return None
            ents[name] = e
        return ents

    def retrieve(self, intent: str, ents: dict[str, Entity], res: Result) -> list[dict]:
        t = T[intent]
        params = t.params(ents, self.pd_rels); params["limit"] = t.limit
        if intent == "target_class_drugs":
            params["cls"] = (res.extra.get("nlu") or {}).get("target_class") or ""
        res.cypher = " ".join(t.cypher.split()); res.params = {k: (v if not isinstance(v, list) or len(v) < 12 else v[:12] + ["…"]) for k, v in params.items()}
        rows = self.graph.run(t.cypher, params)
        if intent == "drug_composition" and rows:
            from .composition import compose, describe
            comp = compose(rows, self.graph); res.extra["composition"] = comp; res.extra["composition_text"] = describe(comp)
        if intent in ("repurpose_for_disease", "repurpose_for_drug"):
            try: rows = self._composite(intent, ents, rows, res) if intent == "repurpose_for_disease" else self._blend(intent, ents, rows)
            except Exception as e: res.warnings.append(f"txgnn blend skipped: {str(e)[:120]}")
        return rows

    def tx(self):
        if not hasattr(self, "_tx") or self._tx is None:
            import glob, os, sys
            runs = [r for r in sorted(glob.glob(str(config.ROOT / "runs" / "final*"))) if os.path.exists(r + "/model.pt")]
            if not runs: self._tx = None; return None
            sys.path.insert(0, str(config.ROOT / "src")); from txgnn.infer import TxGNNInfer
            self._tx = TxGNNInfer(runs[-1])
        return self._tx

    def engine(self):
        """multi-channel repurposing engine (calibrated composite over all graph layers)"""
        if not hasattr(self, "_eng"):
            self._eng = None
            try:
                import sys, os
                if os.path.exists(str(config.ROOT / "cache" / "combiner.json")):
                    sys.path.insert(0, str(config.ROOT / "src"))
                    from repurpose.engine import Engine
                    self._eng = Engine(str(config.ROOT / "cache" / "combiner.json"))
            except Exception: self._eng = None
        return self._eng

    def _composite(self, intent: str, ents: dict, rows: list[dict], res: Result) -> list[dict]:
        """Replace the single-channel graph heuristic with the calibrated multi-layer composite.

        Evidence lines name the actual supporting entities in EVERY layer the channel fired on - genes,
        Reactome pathways, GO terms, symptoms, similar diseases - so the model can cite them.
        """
        E = self.engine()
        if E is None or intent != "repurpose_for_disease": return rows
        src = None
        nl = res.extra.get("nlu") or {}
        if nl.get("source_area"):
            se = self.linker.link(nl["source_area"], ["Disease"])
            if se.ok:
                src = se.ids
                try: self._bridge(ents["disease"].ids, se.ids, ents["disease"].name, se.name, res)
                except Exception as e: res.warnings.append(f"bridge lookup skipped: {str(e)[:120]}")
            else: res.warnings.append(f"could not resolve source area '{nl['source_area']}'")
        out = E.candidates(ents["disease"].ids, k=12, with_attrib=12, source_ids=src)
        if "error" in out: res.warnings.append(out["error"]); return rows
        res.route = "template+composite"
        res.extra.update({"disease": out["disease"], "n_known_drugs": out["n_known_drugs"],
                          "excluded_ontology_family": out["excluded_ontology_family"],
                          "source_area": out.get("source_area"), "strategies": out.get("strategies"),
                          "n_after_strategies": out.get("n_after_strategies")})
        new = []
        for c in out["candidates"]:
            e = c.get("evidence", {})
            bits = []
            if e.get("genes"): bits.append("targets disease genes " + ", ".join(f"{g['name']}({g['disease_assoc']})" for g in e["genes"][:3]))
            if e.get("ppi_bridges"): bits.append("interactome bridges " + ", ".join(f"{b['via_target']}->{b['disease_gene']}" for b in e["ppi_bridges"][:2]))
            if e.get("pathway"): bits.append("shared pathways " + ", ".join(p["name"] for p in e["pathway"][:2]))
            if e.get("go_bp"): bits.append("shared processes " + ", ".join(p["name"] for p in e["go_bp"][:2]))
            if e.get("tissue"): bits.append("shared tissue " + ", ".join(p["name"] for p in e["tissue"][:2]))
            if e.get("phenotypes_treated"): bits.append("already treats symptoms " + ", ".join(p["name"] for p in e["phenotypes_treated"][:3]))
            if e.get("similar_diseases_treated"): bits.append("used in similar diseases " + ", ".join(f"{d['name']}(sim {d['similarity']})" for d in e["similar_diseases_treated"][:3]))
            if e.get("phenotypes_caused"): bits.append("WARNING also causes " + ", ".join(p["name"] for p in e["phenotypes_caused"][:2]))
            if e.get("exposures"): bits.append("disease exposures " + ", ".join(x["name"] for x in e["exposures"][:2]))
            status = []
            if c.get("approved"): status.append(f"APPROVED drug (phase {c['max_phase']:.0f}, {c['n_indications']} existing indications)")
            else: status.append(f"not approved (max phase {c['max_phase']:.0f})" if c.get("max_phase") else "investigational / not approved")
            if c.get("withdrawn"): status.append("WITHDRAWN from market")
            if c.get("black_box"): status.append("carries a black-box warning")
            if c.get("source_area_indications"):
                status.append("already used in this area for " + ", ".join(c["source_area_indications"][:3]))
            flags = "; ".join(f"{k}: {v}" for k, v in c["flags"].items())
            new.append({"drug": c["drug"], "status": "; ".join(status), "p": c["probability"], "adj": c["adjusted_probability"],
                        "decision": c["decision"], "conf": c["conformal_pct"], "trust": c["trust"],
                        "why": "; ".join(bits) or "model-level evidence only", "flags": flags})
        return new

    _BRIDGE = """MATCH (t:Disease) WHERE t.id IN $tids
       WITH collect(t) AS ts
       MATCH (s:Disease) WHERE s.id IN $sids
       WITH ts, collect(s) AS ss
       MATCH (d:Drug)-[rt:DRUG_DISEASE]->(t2:Disease) WHERE t2 IN ts AND rt.relation = 'INDICATION' AND d.name IS NOT NULL
       MATCH (d)-[rs:DRUG_DISEASE]->(s2:Disease) WHERE s2 IN ss AND rs.relation = 'INDICATION'
       WITH d, ts, ss, max(rt.highest_clinical_trial_phase) AS pt, max(rs.highest_clinical_trial_phase) AS ps
       OPTIONAL MATCH (d)-[k:DRUG_DISEASE]->(kt:Disease) WHERE kt IN ts AND k.relation = 'CONTRAINDICATION'
       WITH d, ts, ss, pt, ps, count(k) > 0 AS conflict
       OPTIONAL MATCH (d)-[g1:DRUG_GENE]->(g:Gene)<-[a1:DISEASE_GENE]-(gt:Disease) WHERE gt IN ts AND NOT g1.relation IN $pk AND a1.evidence_score >= $min_assoc
       WITH d, ss, pt, ps, conflict, collect(DISTINCT g) AS tg
       WITH d, pt, ps, conflict, [x IN tg WHERE EXISTS { MATCH (x)<-[a2:DISEASE_GENE]-(sx:Disease) WHERE sx IN ss AND a2.evidence_score >= $min_assoc }] AS shared, tg
       RETURN d.name AS drug, coalesce(d.is_approved,false) AS approved, pt, ps, conflict,
              [x IN shared | x.name][0..5] AS shared_genes, size(tg) AS n_target_genes
       ORDER BY conflict ASC, size(shared) DESC, coalesce(pt,-1) DESC, coalesce(ps,-1) DESC, drug LIMIT 15"""

    def _bridge(self, tids: list[str], sids: list[str], tname: str, sname: str, res: Result):
        """Drugs ALREADY recorded for both the target disease and the named source disease.

        Repurposing ranks only drugs not yet indicated for the target, so for "best drug for IBD from RA
        pathology" it hides exactly the established bridges (anti-TNF, JAK inhibitors). Those come back here,
        as curated records - never as hypotheses - ranked by whether a drug target is a gene associated with
        BOTH diseases (a shared mechanism) rather than by label count, which favours broad steroids.
        """
        rows = self.graph.run(self._BRIDGE, {"tids": tids, "sids": sids, "pk": PK_RELS, "min_assoc": MIN_ASSOC})
        lines = []
        for r in rows:
            ph = max([x for x in (r.get("pt"), r.get("ps")) if x is not None], default=None)
            l = f"{r['drug']} --[INDICATION]--> {tname} (also indicated for {sname})"
            if ph is not None: l += f"; max clinical phase {int(ph)}"
            if r.get("approved"): l += "; approved"
            l += (f"; shared mechanism: targets {', '.join(r['shared_genes'])}, associated with both diseases"
                  if r.get("shared_genes") else "; no target gene shared by both diseases (class or label effect)")
            if r.get("conflict"): l += f"; CONFLICT: also recorded as CONTRAINDICATED in {tname}"
            lines.append(l)
        res.extra["bridge"] = {"source": sname, "n": len(rows),
                               "mechanistic": [r["drug"] for r in rows if r.get("shared_genes") and not r.get("conflict")]}
        res.extra["bridge_evidence"] = lines

    def _excluded_names(self, phrases: list[str]) -> set[str]:
        """Expand each excluded phrase to every name it can appear under: the linked concept, its id-group,
        drug salt/parent family, and disease ontology descendants (so 'other than sugar' also drops type 2 diabetes)."""
        names: set[str] = set()
        for ph in phrases:
            cn = __import__("trag.linker", fromlist=["norm"]).norm(ph)
            cls = getattr(self.linker, "classes", {}).get(cn)
            if cls:                                  # "excluding azoles" must drop every azole, not a drug named azole
                for i in cls:
                    c = self.linker.meta.get(i)
                    if c: names.add(c[1].lower())
                names.add(ph.lower()); continue
            e = self.linker.link(ph)
            if not e.ok:
                names.add(ph.lower()); continue
            names.add(e.name.lower()); names.add(ph.lower())
            try:
                if e.type == "Disease":
                    rows = self.graph.run(
                        "MATCH (d:Disease) WHERE d.id IN $ids OPTIONAL MATCH (d)-[:DISEASE_DISEASE*1..3]->(c:Disease) "
                        "RETURN collect(DISTINCT c.name) + collect(DISTINCT d.name) AS n LIMIT 1", {"ids": e.ids})
                else:
                    rows = self.graph.run(
                        "MATCH (d:Drug) WHERE d.id IN $ids OPTIONAL MATCH (d)-[r:DRUG_DRUG]-(o:Drug) WHERE r.relation='PARENT' "
                        "RETURN collect(DISTINCT o.name) + collect(DISTINCT d.name) AS n LIMIT 1", {"ids": e.ids})
                for x in (rows[0]["n"] if rows else []):
                    if x: names.add(x.lower())
            except Exception: pass
        return {n for n in names if n}

    def _filter_rows(self, rows: list[dict], excl: set[str], filters: dict, res: Result) -> list[dict]:
        """Apply exclusion clauses and filters that the question stated."""
        if not rows: return rows
        out, dropped = [], 0
        for r in rows:
            vals = [str(r.get(k, "")).lower() for k in ("drug", "disease", "gene", "phenotype", "condition", "other") if r.get(k)]
            if any(any(v == x or (len(x) > 4 and x in v) for x in excl) for v in vals): dropped += 1; continue
            if filters.get("approved_only") and r.get("approved") is False: dropped += 1; continue
            if filters.get("unapproved_only") and r.get("approved") is True: dropped += 1; continue
            if filters.get("exclude_withdrawn") and r.get("withdrawn"): dropped += 1; continue
            if filters.get("exclude_blackbox") and r.get("black_box"): dropped += 1; continue
            mp = filters.get("min_phase")
            if mp is not None:
                ph = r.get("max_phase", r.get("phase"))
                if ph is None or ph < mp: dropped += 1; continue
            out.append(r)
        if dropped: res.warnings.append(f"filtered out {dropped} row(s) by the question's exclusions/filters")
        if filters.get("limit"): out = out[: filters["limit"]]
        return out

    def verbalize(self, intent: str, rows: list[dict]) -> list[str]:
        t = T[intent]; out, seen = [], set()
        for r in rows:
            try: line = t.fmt(r)
            except Exception: continue
            if line not in seen: seen.add(line); out.append(line)
        return out

    def statement(self, res: "Result", rows: list[dict] | None = None) -> dict:
        """A complete, plain answer composed from the rows themselves - no model involved.

        This is what the Answer tab shows first: it is instant, it cannot hallucinate, and it says plainly
        when the graph holds nothing. The LLM narrative arrives afterwards as commentary on the same rows.
        """
        ev = res.evidence or []
        ent = res.entities[0].get("resolved") if res.entities else None
        x = res.extra or {}
        n = len(ev)
        def names(pat, cap=12):
            out = []
            for l in ev:
                m = re.search(pat, l)
                if m and m.group(1).strip() not in out: out.append(m.group(1).strip())
            return out[:cap]
        I = res.intent
        head, body, items = "", [], []
        if n == 0:
            head = f"The knowledge graph records nothing for this question{(' about ' + ent) if ent else ''}."
            body = ["Absence from OptimusKG is not evidence of absence in reality - it may simply be uncurated.",
                    "Try the literature panel, or rephrase the question."]
        elif I == "drug_indications":
            items = names(r"--> ([^;]+?)(?:;|$)")
            head = f"{ent} is recorded as indicated for {n} condition(s)."
            body = [f"They are: {', '.join(items)}." if items else ""]
            if x.get("nlu", {}).get("exclusions"):
                body.append("Excluded at your request: " + ", ".join(x["nlu"]["exclusions"]) + ".")
        elif I in ("disease_drugs", "phenotype_drugs"):
            items = names(r"^([A-Z0-9][^-]*?) --\[")
            sub = [l for l in ev if "(subtype of " in l]
            n_dir = n - len(sub)
            mech = [l for l in ev if "; targets disease genes " in l]
            conf = names(r"^([A-Z0-9][^-]*?) --\[.*CONFLICT", 6)
            head = (f"{n_dir} drug(s) are recorded as indicated for {ent} itself"
                    + (f"; {len(sub)} more only for one of its subtypes." if sub else "."))
            body = [f"Including: {', '.join(items)}.",
                    f"{len(mech)} of {n} act on a gene with Open Targets association >= 0.3 to {ent} (a mechanistic link, though the score partly includes known-drug evidence)."]
            if sub:
                body.append("Subtype-only records (" + ", ".join(names(r"^([A-Z0-9][^-]*?) --\[.*\(subtype of ", 6))
                            + ") were curated for a narrower condition and are not evidence for the parent disease.")
            if conf:
                body.append("Conflicting records - indicated and contraindicated for the same disease: " + ", ".join(conf) + ".")
        elif I == "drug_composition":
            txt = x.get("composition_text") or []
            head = txt[0] if txt else f"{ent}: structure recorded in the graph."
            body = txt[1:] + ["Derived by RDKit from the graph's own SMILES (desalted, neutralised, grouped by InChIKey skeleton); "
                              "excipients are not in the graph."]
        elif I == "drug_targets":
            items = names(r"--> gene ([A-Z0-9\-]+)")
            head = f"{ent} acts on {n} target(s) in the graph."
            body = [f"Targets: {', '.join(items)}."]
        elif I in ("disease_genes", "phenotype_genes", "gene_diseases"):
            items = names(r"gene ([A-Z0-9\-]+)") or names(r"--> ([^;]+?)(?:;|$)")
            head = f"{n} association(s) recorded for {ent}."
            body = [f"Strongest: {', '.join(items[:8])}."]
        elif I == "drug_side_effects":
            items = names(r"--> ([^;]+?)(?:;|$)")
            head = f"{n} adverse reaction(s) recorded for {ent}."
            body = [f"Including: {', '.join(items)}."]
        elif I == "drug_contraindications":
            items = names(r"--> ([^(;]+)")
            head = f"{ent} is contraindicated in {n} recorded condition(s)."
            body = [f"Including: {', '.join(items)}."]
        elif I == "pair_check":
            rels = sorted({m.group(1) for l in ev if (m := re.search(r"--\[([A-Z_]+)\]-->", l))})
            head = ("The graph records: " + ", ".join(r.replace('_', ' ').lower() for r in rels) + ".") if rels else "No relationship recorded."
            body = ["This answers only what is curated in OptimusKG; check the literature panel before acting on it."]
        elif I in ("repurpose_for_disease", "repurpose_for_drug"):
            items = names(r"HYPOTHESIS ([A-Z0-9][^:]*?):")
            nh = sum(1 for l in ev if l.startswith("HYPOTHESIS"))
            head = f"{nh} repurposing hypothesis(es) for {x.get('disease') or ent}, ranked by calibrated probability."
            br = x.get("bridge") or {}
            if br.get("n"):
                mech = br.get("mechanistic") or []
                head = (f"{br['n']} drug(s) are already recorded for both {ent} and {br['source']}"
                        + (f" - {len(mech)} through a shared target gene ({', '.join(mech[:6])})." if mech else ".")
                        + f" Beyond those, {nh} new hypothesis(es) ranked by calibrated probability.")
            body = [f"Top candidates: {', '.join(items[:8])}.",
                    "These are computational hypotheses from graph evidence, not clinical recommendations."]
            if x.get("source_area"): body.insert(0, f"Restricted to drugs already used in {x['source_area']}.")
            if x.get("n_known_drugs") is not None:
                body.append(f"{x['n_known_drugs']} drug(s) are already indicated and were excluded, "
                            f"along with {x.get('excluded_ontology_family', 0)} ontology neighbour(s).")
        elif I in ("shared_genes", "shared_drugs", "multi_target_drugs", "shared_targets"):
            items = names(r"^(?:gene )?([A-Z0-9][^ ]*)")
            head = f"{n} entity(ies) are shared by both."
            body = [f"They are: {', '.join(items)}."]
        else:
            items = names(r"--> ([^;]+?)(?:;|$)")
            head = f"{n} record(s) found for {ent}." if ent else f"{n} record(s) found."
            body = [f"Including: {', '.join(items[:8])}." if items else ""]
        cav = "; ".join(w for w in res.warnings if "filtered out" in w or "could not" in w)
        if cav: body.append("Caveats: " + cav)
        return {"headline": head, "body": [b for b in body if b], "items": items,
                "n_evidence": n, "entity": ent, "intent": I}

    def answer(self, q: str, ents: dict[str, Entity], evidence: list[str], note: str) -> str:
        ev = "\n".join(f"[{i+1}] {l}" for i, l in enumerate(evidence)) if evidence else "(no records found)"
        if note: ev += f"\nNote: {note}"
        es = "; ".join(f"'{e.mention}' -> {e.name} ({e.type})" for e in ents.values())
        return self.llm.complete(ANSWER_PROMPT.format(question=q, entities=es, evidence=ev), max_tokens=300, temperature=0.1)

    @staticmethod
    def _subject(line: str) -> str:
        m = re.match(r"HYPOTHESIS: (.+?)(?: \[approved drug\]| hits| associated with)", line)
        if m: return m.group(1).strip()
        m = re.match(r"(?:gene |pathway )?(.+?)(?: --|\s<->| \(|:)", line)
        return m.group(1).strip() if m else ""

    def repair_names(self, ans: str, evidence: list[str], q: str, res: Result) -> str:
        """The 9B model can mangle rare names. For `**name** ... [n]`, if name is not literally in evidence, snap it to the
        subject of evidence line n (the authoritative source it cites); flag when the two are too dissimilar."""
        from rapidfuzz import fuzz
        ev_text = " ".join(evidence).lower() + " " + q.lower()
        def fix(m):
            name, mid, n = m.group(1), m.group(2), int(m.group(3))
            if name.lower() in ev_text or not (1 <= n <= len(evidence)): return m.group(0)
            subj = self._subject(evidence[n - 1])
            if subj and fuzz.WRatio(name.lower(), subj.lower()) >= 60:
                res.warnings.append(f"repaired name '{name}' -> '{subj}' (from [{n}])")
                return f"**{subj}**{mid}[{n}]"
            res.warnings.append(f"name '{name}' not found in evidence line [{n}]"); return m.group(0)
        return re.sub(r"\*\*([^*\n]{3,60})\*\*((?:[^\n\[]|\[[A-Za-z][^\]\n]*\])*?)\[(\d+)\]", fix, ans)

    def _degenerate(self, ans: str, evidence: list[str]) -> bool:
        """An answer is useless if it names none of the (first ten) evidence subjects, e.g. it is just '[1, 2, 3 ...]'."""
        subs = [x.lower() for x in (self._subject(l) for l in evidence[:10]) if x]
        hit = sum(1 for x in subs if x in ans.lower())
        return len(re.findall(r"[A-Za-z]{3,}", re.sub(r"\[[\d,\s\-]+\]", "", ans))) < 6 or (bool(subs) and hit < min(2, len(subs)))
    def summarize(self, question: str, intent: str, entities: list[dict], evidence: list[str]) -> dict:
        """LLM summary for an already-retrieved result (lets the UI show retrieval first)."""
        res = Result(question=question, intent=intent)
        ev = "\n".join(f"[{i+1}] {l}" for i, l in enumerate(evidence)) if evidence else "(no records found)"
        note = T[intent].note if intent in T else ""
        if note: ev += f"\nNote: {note}"
        es = "; ".join(f"'{e.get('mention')}' -> {e.get('resolved')} ({e.get('type')})" for e in entities)
        t = time.time(); ans = self.llm.complete(ANSWER_PROMPT.format(question=question, entities=es, evidence=ev), max_tokens=300, temperature=0.1)
        ans = self.repair_names(ans, evidence, question, res)
        if self._degenerate(ans, evidence):
            res.warnings.append("LLM answer degenerate; used deterministic evidence summary")
            ans = "Evidence from OptimusKG:\n" + "\n".join(f"[{i+1}] {l}" for i, l in enumerate(evidence[:12]))
        self.check_answer(ans, evidence, res)
        return {"answer": ans, "warnings": res.warnings, "seconds": round(time.time() - t, 1)}

    def check_answer(self, ans: str, evidence: list[str], res: Result):
        n = len(evidence)
        bad = sorted({int(c) for c in re.findall(r"\[(\d+)\]", ans) if int(c) > n or int(c) < 1})
        if bad: res.warnings.append(f"answer cites non-existent evidence {bad}")
        ev_text = " ".join(evidence).lower()
        ungrounded = [h["mention"] for h in self.linker.scan(ans) if h["mention"].lower() not in ev_text and h["mention"].lower() not in res.question.lower()]
        if ungrounded: res.warnings.append(f"answer mentions KG entities absent from evidence: {sorted(set(ungrounded))[:6]}")
        # The graph's `approved` flag is a property of the DRUG (approved for something), never of the pair. A
        # narrative that turns it into "approved for treating <disease>" is an overclaim the evidence cannot carry.
        if re.search(r"\bapproved\s+(?:for|to\s+treat|in)\b", ans, re.I):
            res.warnings.append("answer says 'approved for <disease>': the graph only records that the drug is "
                                "approved for some indication and that a source lists this use - not a regulatory "
                                "approval for this disease")
        sub = {self._subject(l).lower() for l in evidence if "(subtype of " in l}
        named = [s for s in sub if s and re.search(r"\b" + re.escape(s) + r"\b", ans, re.I)]
        if named:
            res.warnings.append(f"answer mentions subtype-only records {sorted(named)[:6]} - they were curated for a "
                                "narrower condition; check it does not present them as treatments for the parent")

    # ------------------------------------------------------------------ fallback: guarded text2cypher
    def fallback(self, q: str, ents_hint: list[dict], res: Result) -> list[dict] | None:
        if not (self.use_llm and self.llm.alive()): return None
        linked = []
        for m in ents_hint:
            e = self.linker.link(m["mention"], [m["type"]]) if m.get("type") else self.linker.link(m["mention"])
            if e.ok: linked.append(f"{e.name} ({e.type}) ids={e.ids[:5]}")
        prompt = (f"Write ONE read-only Neo4j Cypher query answering the question. {SCHEMA_TEXT}\n"
                  f"Use entity ids (n.id IN [...]) not names. Entities: {linked}\nRules: only MATCH/WHERE/WITH/RETURN/ORDER BY/LIMIT; always end with LIMIT <=50; return readable names.\n"
                  f"Question: {q}\nCypher:")
        err = ""
        for _ in range(3):
            cy = self.llm.complete(prompt + (f"\nPrevious attempt failed: {err}\nFix it.\nCypher:" if err else ""), max_tokens=300, temperature=0.0, stop=["```\n"])
            cy = re.sub(r"^```(?:cypher)?|```$", "", cy.strip(), flags=re.M).strip()
            try:
                rows = self.graph.run(cy); res.cypher = " ".join(cy.split()); res.route = "fallback_text2cypher"; return rows
            except CypherRejected as e: err = str(e)
            except Exception as e: err = str(e)[:200]
        res.warnings.append(f"fallback cypher failed: {err}")
        return None

    # ------------------------------------------------------------------ main
    def ask(self, q: str, answer=True) -> Result:
        res = Result(question=q); t0 = time.time()
        ex = self.understand(q); res.timings["understand"] = round(time.time() - t0, 2)
        res.intent = ex.get("intent", "other"); res.entities = ex.get("entities", [])
        if ex.get("nlu"): res.extra["nlu"] = ex["nlu"]
        if ex.get("error"): res.warnings.append(ex["error"])
        rows, ents, note = None, None, ""
        if res.intent in T:
            t1 = time.time(); ents = self.resolve(ex, q, res); res.timings["link"] = round(time.time() - t1, 2)
            if ents:
                res.entities = [{"mention": e.mention, "resolved": e.name, "type": e.type, "n_ids": len(e.ids), "score": e.score, "how": e.how,
                                 "alternatives": [a["name"] for a in e.alternatives[:3]]} for e in ents.values()]
                t1 = time.time()
                try: rows = self.retrieve(res.intent, ents, res)
                except Exception as e: res.warnings.append(f"retrieval error: {str(e)[:200]}")
                nl = ex.get("nlu") or {}
                if rows and (nl.get("exclusions") or nl.get("filters")):
                    rows = self._filter_rows(rows, self._excluded_names(nl["exclusions"]), nl.get("filters") or {}, res)
                res.timings["retrieve"] = round(time.time() - t1, 2); note = T[res.intent].note
        if ex.get("intent_corrected_from"): res.warnings.append(f"intent corrected {ex['intent_corrected_from']} -> {res.intent} (entity type mismatch)")
        if rows is None and ex.get("entities"):
            rows = self.fallback(q, ex.get("entities", []), res)
        res.rows = len(rows or [])
        if rows is not None:
            if res.route.startswith("template"):
                res.evidence = self.verbalize(res.intent, rows)
                if res.extra.get("bridge_evidence"):        # curated bridges first, hypotheses after
                    res.evidence = res.extra.pop("bridge_evidence") + res.evidence
            else: res.evidence = [", ".join(f"{k}={v}" for k, v in r.items()) for r in rows[:30]]
        if answer and self.use_llm and self.llm.alive():
            t1 = time.time()
            if rows is None:
                res.answer = ("This question is outside what the OptimusKG-backed system can answer (no therapeutic entity/relation recognised)." if not res.entities
                              else "I could not map this question onto the knowledge graph (" + "; ".join(res.warnings) + ").")
            else:
                res.answer = self.answer(q, ents or {}, res.evidence, note) if ents else self.answer(q, {}, res.evidence, "")
                res.answer = self.repair_names(res.answer, res.evidence, q, res)
                if self._degenerate(res.answer, res.evidence):
                    res.warnings.append("LLM answer degenerate; used deterministic evidence summary")
                    res.answer = "Evidence from OptimusKG:\n" + "\n".join(f"[{i+1}] {l}" for i, l in enumerate(res.evidence[:12]))
                self.check_answer(res.answer, res.evidence, res)
            res.timings["answer"] = round(time.time() - t1, 2)
        return res
