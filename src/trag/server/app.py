"""Workbench API. Bind to the Tailscale IP only; every /api route needs the bearer token (UI_TOKEN in .env).
Read-only access to Neo4j via trag.graph.Graph (EXPLAIN, whitelist, LIMIT, timeout)."""
from __future__ import annotations
import hmac, os, re, time, glob
from dataclasses import asdict
from fastapi import FastAPI, Request, HTTPException, Query
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from .. import config
from ..pipeline import RAG
from ..templates import T, CATALOG

TOKEN = os.environ.get("UI_TOKEN", "").strip()
AUTH_REQUIRED = os.environ.get("UI_AUTH", "on").lower() != "off"   # secure by default; set UI_AUTH=off in .env to disable the login
# Auth on with no token locks EVERYONE out silently: the middleware 401s every request whatever the visitor
# types, and the UI just bounces back to the gate with no explanation. That is a misconfiguration, not a
# security posture, so refuse to start rather than hand out a URL nobody can open. It happens whenever the
# server is launched without sourcing .env (use scripts/serve_all.sh, which does).
if AUTH_REQUIRED and not TOKEN:
    raise SystemExit("UI_AUTH=on but UI_TOKEN is empty - every request would be rejected. "
                     "Start with scripts/serve_all.sh (it sources .env), or set UI_AUTH=off.")
ALLOWED_HOSTS = {h.strip() for h in os.environ.get("UI_ALLOWED_HOSTS", "").split(",") if h.strip()}
DIST = config.ROOT / "frontend" / "dist"
MAX_EXPAND = 60

app = FastAPI(title="Therapeutic Workbench", docs_url=None, redoc_url=None, openapi_url=None)
_state: dict = {}

# Every lazy singleton below is built under this lock. Without it the FIRST request after a restart can
# fail: warm() builds the RAG on a background thread while an incoming request builds it on the worker
# thread, both load Qwen3-Embedding into the same process, and the second load leaves the module
# half-cast - "expected mat1 and mat2 to have the same dtype, but got: float != c10::Half". It recovers on
# the next request, which is exactly why it went unnoticed; the user still saw a dead first request.
_build_lock = __import__("threading").Lock()

def rag() -> RAG:
    with _build_lock:
        if "rag" not in _state: _state["rag"] = RAG()
        return _state["rag"]

def engine():
    """multi-channel repurposing engine (lazy: matrices + combiner + TxGNN)"""
    with _build_lock:
        if "eng" not in _state:
            import os as _os
            if not _os.path.exists(str(config.ROOT / "cache" / "combiner.json")): return None
            import sys as _sys; _sys.path.insert(0, str(config.ROOT / "src"))
            from repurpose.engine import Engine
            _state["eng"] = Engine(str(config.ROOT / "cache" / "combiner.json"))
        return _state["eng"]

def txgnn():
    with _build_lock:
        if "tx" not in _state:
            runs = [r for r in sorted(glob.glob(str(config.ROOT / "runs" / "final*"))) if os.path.exists(r + "/model.pt")]
            if not runs: return None                  # not trained yet; re-check on next request
            from txgnn.infer import TxGNNInfer
            _state["tx"] = TxGNNInfer(runs[-1])
        return _state["tx"]

@app.middleware("http")
async def guard(request: Request, call_next):
    host = request.headers.get("host", "").split(":")[0]
    # A Cloudflare Quick Tunnel hands out a different random *.trycloudflare.com name on every run, so the
    # allow-list supports a leading-dot suffix entry (".trycloudflare.com") as well as exact hostnames.
    if ALLOWED_HOSTS and not (host in ALLOWED_HOSTS or
                              any(a.startswith(".") and host.endswith(a) for a in ALLOWED_HOSTS)):
        return JSONResponse({"detail": "bad host"}, status_code=403)
    if AUTH_REQUIRED and request.url.path.startswith("/api/") and request.url.path != "/api/auth-mode":
        # Accept the key from the header or from ?key= on the URL, so one shared link can carry it. A token
        # pasted out of a chat app often arrives wrapped in quotes or with a stray newline - strip those
        # rather than reject a key that is actually correct.
        tok = (request.headers.get("authorization", "").removeprefix("Bearer ")
               or request.query_params.get("key", "")).strip().strip('"\'')
        if not TOKEN or not hmac.compare_digest(tok.encode(), TOKEN.encode()):
            return JSONResponse({"detail": "unauthorized"}, status_code=401)
    resp = await call_next(request)
    resp.headers["Cache-Control"] = "no-store"; resp.headers["X-Content-Type-Options"] = "nosniff"
    return resp

# ---------------------------------------------------------------- helpers
def node_dict(n: dict) -> dict:
    return {"id": n["id"], "label": n["label"], "name": n.get("name") or n["id"], "approved": n.get("approved"), "deg": n.get("deg")}

# ---------------------------------------------------------------- routes
class AskReq(BaseModel): question: str; answer: bool = True
class CypherReq(BaseModel): cypher: str; params: dict | None = None

@app.get("/api/auth-mode")
def auth_mode(): return {"required": AUTH_REQUIRED}

@app.get("/api/auth-check")
def auth_check():
    """Reached only when the middleware has already accepted the key, so the UI can tell a visitor their key
    was wrong INSTEAD of silently returning them to the login box."""
    return {"ok": True}

@app.post("/api/ask")
def ask(q: AskReq):
    r = rag().ask(q.question, answer=q.answer)
    d = asdict(r)
    try: d["statement"] = rag().statement(r)
    except Exception as e: d["statement"] = {"headline": "", "body": [], "error": str(e)[:120]}
    return d

class SumReq(BaseModel): question: str; intent: str; entities: list[dict]; evidence: list[str]

@app.post("/api/summarize")
def summarize(r: SumReq): return rag().summarize(r.question, r.intent, r.entities, r.evidence)

@app.on_event("startup")
def warm():
    import threading
    def w():
        try: x = rag(); x.linker.link("imatinib", ["Drug"]); txgnn(); engine()
        except Exception: pass
    threading.Thread(target=w, daemon=True).start()

@app.get("/api/literature")
def lit(drug: str | None = None, disease: str | None = None, q: str | None = None, n: int = Query(8, ge=1, le=25)):
    """Real papers and trials for a pair, with links. External public APIs; only entity names leave the box."""
    from ..literature import evidence, pubmed, trials
    if drug and disease: return evidence(drug, disease, n)
    terms = [t for t in (drug, disease, q) if t]
    if not terms: raise HTTPException(400, "give drug= and/or disease= (or q=)")
    return {"pubmed": pubmed(terms, n), "trials": trials(terms, n), "terms": terms,
            "sources": ["PubMed E-utilities", "ClinicalTrials.gov API v2"]}


@app.get("/api/physics")
def physics(drug: str, disease: str | None = None, tools: str | None = None):
    """Run the physics/physical-chemistry arsenal on a hypothesis. Every tool reports its own verdict,
    its own confidence and its own limits; `adjudication` combines them WITHOUT hiding disagreement."""
    import sys as _s; _s.path.insert(0, str(config.ROOT / "src"))
    from repurpose.physics import run as prun, adjudicate, nucleus_uncertainty, catalog
    E = engine(); r = rag()
    de = r.linker.link(drug, ["Drug"])
    if not de.ok: return {"error": f"could not link '{drug}'", "alternatives": de.alternatives}
    if E is None: raise HTTPException(503, "composite model not fitted")
    dc = E.concept(de.ids)
    smiles = E.M["drug_smiles"].get(dc)
    chembl = next((i for i in E.M["concepts"][dc][2] if i.startswith("CHEMBL")), None)
    ctx = {"smiles": smiles, "chembl_id": chembl}
    nucleus = None
    if disease:
        se = r.linker.link(disease, ["Disease"])
        if se.ok:
            sc = E.concept(se.ids)
            tgi = list(E.M["DT"][dc].indices)
            ctx["target_symbols"] = [E.name(g) for g in tgi][:25]
            # structure lookup needs ONE target: prefer a target that is also a disease gene, else the first
            dg = set(E.M["DG"][sc].indices.tolist())
            pick = next((g for g in tgi if int(g) in dg), tgi[0] if tgi else None)
            if pick is not None:
                ctx["gene"] = E.name(int(pick)); ctx["uniprot"] = E.M["gene_uniprot"].get(int(pick))
            known = [int(x) for x in E.M["IND"][:, sc].tocoo().row][:40]
            ctx["reference_names"] = [E.name(k) for k in known if E.M["drug_smiles"].get(k)][:25]
            ctx["reference_smiles"] = [E.M["drug_smiles"][k] for k in known if E.M["drug_smiles"].get(k)][:25]
            try:
                cand = E.candidates(se.ids, k=1, with_attrib=0)
                probs = [c["probability"] for c in cand.get("candidates", [])]
                if probs: nucleus = nucleus_uncertainty(probs + [0.0] * 200)
            except Exception: pass
    names = [t for t in (tools or "").split(",") if t] or None
    res = prun(names, **ctx)
    return {"drug": de.name, "disease": disease, "smiles": smiles, "chembl_id": chembl,
            "tools": res, "adjudication": adjudicate(res, nucleus), "nucleus_uncertainty": nucleus,
            "catalog": catalog()}


@app.get("/api/compare")
def compare(drugs: str, disease: str | None = None):
    """Drug-level physical comparison: every candidate side by side with the drugs already used here.

    The ranking layer answers "does the graph connect this drug to this disease". This answers the
    orthogonal question, with no graph in it: as a MOLECULE, is this the same kind of thing as what already
    works for this indication? SMILES, every descriptor, the ionisable groups, logD(7.4), and - when a
    disease is given - a per-property envelope built from the structurally known drugs for it.
    """
    import sys as _s; _s.path.insert(0, str(config.ROOT / "src"))
    from repurpose.physics import profile, t_envelope, PROPS
    E = engine(); r = rag()
    if E is None: raise HTTPException(503, "composite model not fitted")
    ref_s, ref_n, dis_name = [], [], None
    if disease:
        se = r.linker.link(disease, ["Disease"])
        if se.ok:
            sc = E.concept(se.ids); dis_name = E.name(sc)
            for x in E.M["IND"][:, sc].tocoo().row[:80]:
                sm = E.M["drug_smiles"].get(int(x))
                if sm and len(ref_s) < 40: ref_s.append(sm); ref_n.append(E.name(int(x)))
    out, unresolved = [], []
    for raw in [d.strip() for d in drugs.split(",") if d.strip()][:12]:
        de = r.linker.link(raw, ["Drug"])
        if not de.ok: unresolved.append({"query": raw, "alternatives": [a["name"] for a in de.alternatives[:3]]}); continue
        dc = E.concept(de.ids)
        sm = E.M["drug_smiles"].get(dc) if dc is not None else None
        row = {"query": raw, "drug": de.name, "smiles": sm,
               "approved": bool(E.M["drug_approved"][dc]) if dc is not None else None,
               "biologic": (int(E.M["drug_type"][dc]) == 2) if dc is not None else None,
               "profile": profile(sm)}
        if row["profile"] is None:
            row["reason"] = ("a biologic - these tools model small molecules" if row["biologic"]
                             else "no structure (SMILES) recorded for it in the graph")
        elif ref_s:
            row["envelope"] = t_envelope(smiles=sm, reference_smiles=ref_s, reference_names=ref_n)
        out.append(row)
    return {"disease": dis_name, "n_reference": len(ref_s), "reference_drugs": ref_n[:40],
            "properties": [p[1] for p in PROPS], "drugs": out, "unresolved": unresolved,
            "note": "Physical comparison only. A molecule outside the envelope is not disqualified - that is "
                    "also how a genuinely new chemotype looks. Biologics have no structure here and are "
                    "invisible to every one of these numbers."}


@app.get("/api/similar")
def similar(drug: str, k: int = Query(15, ge=1, le=50), fingerprint: str = "morgan"):
    """Structurally nearest molecules, with what each one is used for.

    This is the chemical counterpart of walking the graph: no edge is consulted, only the molecule. The
    answer a researcher wants from it is "this compound looks like these drugs, and those drugs are used for
    these diseases" - a hypothesis the knowledge graph never asserted.

    Four fingerprints are reported per hit (ECFP4, MACCS, RDKit path, Murcko scaffold) and their agreement
    is kept visible, on the same rule the physics adjudication uses: four methods agreeing is corroboration,
    one method asserting four times is one method.
    """
    import sys as _s; _s.path.insert(0, str(config.ROOT / "src"))
    from repurpose.chem import ChemBank, FP_KINDS
    if fingerprint not in FP_KINDS:
        raise HTTPException(400, f"fingerprint must be one of {list(FP_KINDS)}")
    E = engine(); r = rag()
    if E is None: raise HTTPException(503, "composite model not fitted")
    de = r.linker.link(drug, ["Drug"])
    if not de.ok: return {"error": f"could not link '{drug}'", "alternatives": de.alternatives}
    dc = E.concept(de.ids)
    cb = ChemBank(E.M, verbose=False)
    res = cb.similar_to(dc, k=k, kind=fingerprint)
    if not res.get("checkable"): return res
    IND = E.M["IND"]
    for h in res["hits"]:
        rows = IND[int(h["drug"])].tocoo().col
        h["indications"] = [E.name(int(x)) for x in rows[:8]]
        h["n_indications"] = int(len(rows))
    res["coverage"] = cb.coverage()
    return res


@app.get("/api/protein")
def protein(gene: str):
    """What this protein actually is: UniProt accession, length, family, Pfam/InterPro domains, subcellular
    location, and whether it carries signal-peptide or peptide features."""
    import sys as _s; _s.path.insert(0, str(config.ROOT / "src"))
    from repurpose.proteins import ProteinBank
    E = engine(); r = rag()
    if E is None: raise HTTPException(503, "composite model not fitted")
    ge = r.linker.link(gene, ["Gene"])
    if not ge.ok: return {"error": f"could not link '{gene}'", "alternatives": ge.alternatives}
    gc = E.concept(ge.ids)
    pb = ProteinBank(E.M, verbose=False)
    out = pb.describe(gc)
    out["gene"] = E.name(gc)
    return out


@app.get("/api/binding_sites")
def binding_sites(gene: str):
    """Which residues of this protein are curated as contacting which ligand, and on what evidence.

    THIS IS NOT POCKET DETECTION AND NOT DOCKING. Every residue here was placed by a UniProt curator
    reading an experiment or a structure, and each ligand carries the strongest evidence tier behind it -
    `structure` (a PDB entry), `experiment` (a published assay), `curator` (inference by similarity) or
    `rule` (an automatic sequence rule). Those are not the same kind of fact and are not merged.

    A protein with nothing here is UNANNOTATED, not unbindable, and the response says so rather than
    returning an empty list that reads like an answer.
    """
    import sys as _s; _s.path.insert(0, str(config.ROOT / "src"))
    from repurpose.proteins import ProteinBank
    E = engine(); r = rag()
    if E is None: raise HTTPException(503, "composite model not fitted")
    ge = r.linker.link(gene, ["Gene"])
    if not ge.ok: return {"error": f"could not link '{gene}'", "alternatives": ge.alternatives}
    gc = E.concept(ge.ids)
    pb = ProteinBank(E.M, verbose=False)
    out = pb.binding_sites(gc)
    # which drugs in the graph target this protein - the honest link between a ligand annotation and a
    # therapeutic, without claiming the drug binds at those residues
    drugs = [int(x) for x in E.M["DT"][:, gc].tocoo().row][:25]
    out["drugs_targeting_this_protein"] = [E.name(d) for d in drugs]
    out["caution"] = ("The drugs listed target this protein according to the knowledge graph. That is NOT "
                      "a claim that they bind at the residues above - no docking has been performed.")
    return out


_REASONER = {}


@app.get("/api/reason")
def reason(drug: str, disease: str, mode: str = "auto"):
    """Signed causal reasoning for one drug-disease pair (repurpose/reasoning.py): the chain of up/down effects
    from the drug's target to the genes the disease moves, each step signed and sourced, with a verdict and an
    explicit conflict / assumption / limits block. mode: auto | measured | assumed."""
    import sys as _s; _s.path.insert(0, str(config.ROOT / "src"))
    from repurpose.reasoning import Reasoner
    E = engine(); r = rag()
    if E is None: raise HTTPException(503, "composite model not fitted")
    de = r.linker.link(drug, ["Drug"]); di = r.linker.link(disease, ["Disease"])
    if not de.ok or not di.ok: return {"error": "could not link", "drug_ok": de.ok, "disease_ok": di.ok}
    if "R" not in _REASONER: _REASONER["R"] = Reasoner(E.M)
    R = _REASONER["R"]; dc, xc = int(E.concept(de.ids)), int(E.concept(di.ids))
    out = R.explain(dc, xc, mode=mode)
    out.update({"drug": E.name(dc), "disease": E.name(xc)})
    return out


@app.get("/api/structure")
def structure(gene: str):
    """AlphaFold DB model of a target + the model's confidence at the curated contact residues (see repurpose/afdb.py)."""
    import sys as _s; _s.path.insert(0, str(config.ROOT / "src"))
    from repurpose.proteins import ProteinBank
    from repurpose.afdb import structure as _afdb
    E = engine(); r = rag()
    if E is None: raise HTTPException(503, "composite model not fitted")
    ge = r.linker.link(gene, ["Gene"])
    if not ge.ok: return {"error": f"could not link '{gene}'", "alternatives": ge.alternatives}
    gc = E.concept(ge.ids); pb = ProteinBank(E.M, verbose=False)
    acc = pb.uni.get(int(gc))
    if not acc: return {"ok": False, "gene": gene, "reason": "no reviewed UniProt accession for this gene"}
    out = _afdb(acc, pb.binding_sites(gc)); out["gene"] = E.name(int(gc)); return out


@app.get("/api/align")
def align(a: str, b: str):
    """Needleman-Wunsch global alignment between two proteins - BLOSUM62, gap open -11 / extend -1.

    The prediction it supports: if two proteins are homologous, a drug that binds one plausibly binds the
    other, so an indication can transfer across the pair without the graph ever asserting the edge.

    Percent identity alone is NOT a homology test and the response says so - two unrelated proteins routinely
    align at ~30% identity over a short stretch. Read the alignment SCORE, the coverage, and the shared Pfam
    domains together. ABL1 vs KIT: identity 0.317, score 389, shared PF07714. ABL1 vs albumin: identity
    0.344, score 21, no shared domain.
    """
    import sys as _s; _s.path.insert(0, str(config.ROOT / "src"))
    from repurpose.proteins import ProteinBank
    E = engine(); r = rag()
    if E is None: raise HTTPException(503, "composite model not fitted")
    ea, eb = r.linker.link(a, ["Gene"]), r.linker.link(b, ["Gene"])
    if not ea.ok: return {"error": f"could not link '{a}'", "alternatives": ea.alternatives}
    if not eb.ok: return {"error": f"could not link '{b}'", "alternatives": eb.alternatives}
    pb = ProteinBank(E.M, verbose=False)
    res = pb.align(E.concept(ea.ids), E.concept(eb.ids))
    if res.get("ok"):
        res["caution"] = ("Identity alone is not a homology test: unrelated proteins align at ~30% identity "
                          "over short stretches. Read score, coverage and shared domains together.")
    return res


def _resolve_smiles(E, r, ident: str):
    """A drug name, any identifier chem.py knows, or a raw SMILES -> (name, SMILES, concept or None)."""
    import sys as _s; _s.path.insert(0, str(config.ROOT / "src"))
    from repurpose.chem import ChemBank
    cb = ChemBank(E.M, verbose=False)
    ci = cb.resolve(ident)
    if ci is not None:
        return E.name(int(ci)), E.M["drug_smiles"].get(int(ci)), int(ci)
    de = r.linker.link(ident, ["Drug"])
    if de.ok:
        dc = E.concept(de.ids)
        return E.name(dc), E.M["drug_smiles"].get(dc), dc
    from repurpose.physics import _mol
    if _mol(ident) is not None: return ident, ident, None
    return None, None, None


@app.get("/api/depict")
def depict(drug: str, smarts: str | None = None, w: int = Query(340, ge=120, le=1400),
           h: int = Query(260, ge=100, le=1200), legend: str | None = None):
    """The molecule, drawn. Optionally with a substructure highlighted.

    Every physical argument this system makes is an argument about a part of a picture that was never
    drawn - the ionisable group behind a BBB verdict, the reactive-metabolite alert, the shared scaffold
    behind a chemotype score. `smarts` highlights the part the argument is about. Rendering is server-side
    from the SAME RDKit object the numbers come from, so the picture cannot disagree with them.
    """
    import sys as _s; _s.path.insert(0, str(config.ROOT / "src"))
    from repurpose.depict import svg_2d
    E = engine(); r = rag()
    if E is None: raise HTTPException(503, "composite model not fitted")
    name, smi, ci = _resolve_smiles(E, r, drug)
    if name is None: return {"ok": False, "reason": f"could not resolve '{drug}'"}
    if not smi:
        is_bio = ci is not None and int(E.M["drug_type"][ci]) == 2
        return {"ok": False, "drug": name,
                "reason": ("this is a biologic and carries no SMILES - there is no small-molecule structure "
                           "to draw" if is_bio else "no structure is recorded for this drug in the graph")}
    out = svg_2d(smi, width=w, height=h, smarts=smarts, legend=legend or "")
    out["drug"] = name; out["smiles"] = smi
    return out


@app.get("/api/depict3d")
def depict3d(drug: str):
    """One low-energy conformer as a MOL block, for a 3D viewer.

    ETKDG embedding, MMFF94 relaxation - both standard, both in vacuum. This is a plausible SHAPE, not a
    bound pose and not a crystal structure, and the response says so. Nothing here docks anything.
    """
    import sys as _s; _s.path.insert(0, str(config.ROOT / "src"))
    from repurpose.depict import molblock_3d
    E = engine(); r = rag()
    if E is None: raise HTTPException(503, "composite model not fitted")
    name, smi, ci = _resolve_smiles(E, r, drug)
    if name is None: return {"ok": False, "reason": f"could not resolve '{drug}'"}
    if not smi:
        is_bio = ci is not None and int(E.M["drug_type"][ci]) == 2
        return {"ok": False, "drug": name,
                "reason": ("a biologic - no small-molecule conformer exists to generate" if is_bio
                           else "no structure is recorded for this drug in the graph")}
    out = molblock_3d(smi)
    out["drug"] = name; out["smiles"] = smi
    return out


@app.get("/api/compare_structures")
def compare_structures(a: str, b: str, w: int = Query(380, ge=160, le=1400),
                       h: int = Query(300, ge=120, le=1200)):
    """Two molecules side by side, with their maximum common substructure coloured.

    This is the picture behind every similarity number in the system. A Tanimoto of 0.42 says "somewhat
    alike" and tells you nothing about HOW; the MCS says exactly which rings and chains the two share and
    leaves the rest to be read as the difference.
    """
    import sys as _s; _s.path.insert(0, str(config.ROOT / "src"))
    from repurpose.depict import compare as _cmp
    E = engine(); r = rag()
    if E is None: raise HTTPException(503, "composite model not fitted")
    na, sa, ca = _resolve_smiles(E, r, a)
    nb, sb, cb_ = _resolve_smiles(E, r, b)
    for nm, smi, raw in ((na, sa, a), (nb, sb, b)):
        if nm is None: return {"ok": False, "reason": f"could not resolve '{raw}'"}
        if not smi: return {"ok": False, "reason": f"{nm} has no recorded structure - it cannot be compared "
                                                   f"as a molecule. That is a missing instrument, not a "
                                                   f"negative result."}
    out = _cmp(sa, sb, width=w, height=h, names=(na, nb))
    out["smiles"] = {"a": sa, "b": sb}
    if ca is not None and cb_ is not None:
        IND = E.M["IND"]
        out["indications"] = {"a": [E.name(int(x)) for x in IND[ca].tocoo().col[:8]],
                              "b": [E.name(int(x)) for x in IND[cb_].tocoo().col[:8]]}
    return out


@app.get("/api/uncertainty")
def uncertainty(disease: str, top_p: float = 0.9, top_k: int = 50):
    """How diffuse is the candidate ranking for this disease? The top-k / top-p idea from LLM sampling:
    a wide nucleus means the model is not discriminating, so every individual probability deserves less trust."""
    import sys as _s; _s.path.insert(0, str(config.ROOT / "src"))
    from repurpose.physics import nucleus_uncertainty
    E = engine(); r = rag()
    se = r.linker.link(disease, ["Disease"])
    if not se.ok: return {"error": f"could not link '{disease}'", "alternatives": se.alternatives}
    if E is None: raise HTTPException(503, "composite model not fitted")
    out = E.candidates(se.ids, k=200, with_attrib=0)
    probs = [c["probability"] for c in out.get("candidates", [])]
    return {"disease": out.get("disease"), "n_scored": len(probs),
            "nucleus": nucleus_uncertainty(probs, top_p, top_k),
            "top": [{"drug": c["drug"], "p": c["probability"]} for c in out.get("candidates", [])[:10]]}


@app.get("/api/corroborate")
def corroborate(drug: str, disease: str, n: int = Query(8, ge=1, le=25)):
    """External, independent check on a model prediction: papers + trials, scored and tiered.
    Deliberately computed AFTER ranking, from sources the ranking model never saw."""
    from ..literature import evidence as lit_ev
    from ..provenance import corroboration, explain_precedence
    r = rag()
    de = r.linker.link(drug, ["Drug"]); se = r.linker.link(disease, ["Disease"])
    dn = de.name if de.ok else drug; sn = se.name if se.ok else disease
    lit = lit_ev(dn, sn, n)
    kg = False; dpop = spop = 0
    try:
        rows = r.graph.run("MATCH (d:Drug)-[x:DRUG_DISEASE]->(y:Disease) WHERE d.id IN $a AND y.id IN $b "
                           "RETURN count(x) AS n LIMIT 1", {"a": de.ids, "b": se.ids}) if (de.ok and se.ok) else []
        kg = bool(rows and rows[0]["n"])
        if de.ok:
            dpop = (r.graph.run("MATCH (d:Drug)-[x:DRUG_DISEASE]->() WHERE d.id IN $a RETURN count(x) AS n LIMIT 1",
                                {"a": de.ids}) or [{"n": 0}])[0]["n"]
        if se.ok:
            spop = (r.graph.run("MATCH ()-[x:DRUG_DISEASE]->(y:Disease) WHERE y.id IN $b RETURN count(x) AS n LIMIT 1",
                                {"b": se.ids}) or [{"n": 0}])[0]["n"]
    except Exception: pass
    return {"drug": dn, "disease": sn, "kg_edge_exists": kg,
            "corroboration": corroboration(lit, kg, dpop, spop),
            "literature": lit, "precedence": explain_precedence()}


@app.get("/api/link")
def link(q: str, type: str | None = None):
    r = rag(); e = r.linker.link(q, [type] if type else None)
    return {"mention": e.mention, "type": e.type, "name": e.name, "ids": e.ids[:20], "n_ids": len(e.ids), "score": e.score, "how": e.how, "alternatives": e.alternatives}

@app.get("/api/schema")
def schema():
    r = rag()
    return {"labels": sorted(r.graph.labels), "rel_types": sorted(r.graph.rel_types),
            "templates": [{"intent": k, "description": t.desc, "slots": list(t.slots), "cypher": " ".join(t.cypher.split()), "limit": t.limit} for k, t in T.items()],
            "properties": {"Drug": ["id", "name", "is_approved", "type", "description", "synonyms", "trade_names", "maximum_clinical_trial_phase"],
                           "Gene": ["id", "name", "full_name", "synonyms"], "Disease": ["id", "name", "description", "synonyms"],
                           "Phenotype": ["id", "name"], "Pathway": ["id", "name"], "*REL*": ["relation", "sources_direct", "sources_indirect", "evidence_score", "highest_clinical_trial_phase", "reference_ids", "interaction_description"]}}

@app.post("/api/cypher")
def cypher(req: CypherReq):
    g = rag().graph; cy = req.cypher.strip().rstrip(";")
    if not re.search(r"\bLIMIT\b", cy, re.I): cy += f" LIMIT {config.MAX_ROWS}"
    t = time.time()
    try:
        rows = g.run(cy, req.params or {})
    except Exception as e:
        return {"ok": False, "error": str(e)[:600]}
    rows = rows[: config.MAX_ROWS]
    cols = list(rows[0].keys()) if rows else []
    return {"ok": True, "cypher": cy, "columns": cols, "rows": rows, "n": len(rows), "ms": int((time.time() - t) * 1000)}

REL_WHITELIST = None
def _rels(g, rels: str | None):
    allowed = [r for r in g.rel_types if r not in ("ANATOMY_GENE",)]
    if not rels: return [r for r in allowed]
    want = [r for r in rels.split(",") if r in g.rel_types]
    return want or allowed

def _expand(ids: list[str], rels: list[str], limit: int):
    g = rag().graph
    # degree-aware: per-source cap via ordering by a cheap stable key; evidence-scored rels first
    cy = """MATCH (a) WHERE a.id IN $ids
            CALL { WITH a MATCH (a)-[r]-(b) WHERE type(r) IN $rels AND b.name IS NOT NULL
                   RETURN r, b ORDER BY coalesce(r.evidence_score, 0) DESC, coalesce(r.highest_clinical_trial_phase, 0) DESC LIMIT $per }
            RETURN a.id AS a_id, coalesce(a.name,a.id) AS a_name, labels(a)[0] AS a_label,
                   b.id AS b_id, b.name AS b_name, labels(b)[0] AS b_label, coalesce(b.is_approved,false) AS b_approved,
                   type(r) AS type, r.relation AS relation, startNode(r).id AS src, r.evidence_score AS score,
                   r.highest_clinical_trial_phase AS phase, r.sources_direct AS sources LIMIT $limit"""
    rows = g.run(cy, {"ids": ids, "rels": rels, "per": limit, "limit": limit * max(1, len(ids))})
    nodes, edges = {}, {}
    for r in rows:
        nodes[r["a_id"]] = {"id": r["a_id"], "label": r["a_label"], "name": r["a_name"]}
        nodes[r["b_id"]] = {"id": r["b_id"], "label": r["b_label"], "name": r["b_name"], "approved": r["b_approved"]}
        s, d = (r["a_id"], r["b_id"]) if r["src"] == r["a_id"] else (r["b_id"], r["a_id"])
        k = f"{s}|{d}|{r['type']}|{r['relation']}"
        edges[k] = {"id": k, "source": s, "target": d, "type": r["type"], "relation": r["relation"], "score": r["score"], "phase": r["phase"], "sources": r["sources"]}
    return {"nodes": list(nodes.values()), "edges": list(edges.values())}

@app.get("/api/expand")
def expand(id: str, rels: str | None = None, limit: int = Query(25, ge=1, le=MAX_EXPAND)):
    g = rag().graph; return _expand([id], _rels(g, rels), limit)

@app.get("/api/subgraph")
def subgraph(ids: str, rels: str | None = None, limit: int = Query(15, ge=1, le=MAX_EXPAND)):
    g = rag().graph; idl = [i for i in ids.split(",") if i][:12]
    return _expand(idl, _rels(g, rels), limit)

@app.get("/api/edge")
def edge(src: str, dst: str, type: str):
    g = rag().graph
    if type not in g.rel_types: raise HTTPException(400, "unknown relationship type")
    cy = f"""MATCH (a {{id:$src}})-[r:{type}]->(b {{id:$dst}})
             RETURN a.name AS source, labels(a)[0] AS source_label, b.name AS target, labels(b)[0] AS target_label, type(r) AS type, r.relation AS relation,
                    r.sources_direct AS sources_direct, r.sources_indirect AS sources_indirect, r.assertions AS assertions, r.reference_ids AS reference_ids,
                    r.references AS references, r.highest_clinical_trial_phase AS phase, r.evidence_score AS evidence_score, r.evidence_count AS evidence_count,
                    r.number_of_pmids AS pmids, r.disgenet_score AS disgenet_score, r.mechanisms_of_action AS moa, r.interaction_description AS interaction,
                    r.relation_conflict AS conflict, r.frequency AS frequency LIMIT 10"""
    rows = g.run(cy, {"src": src, "dst": dst})
    return {"cypher": " ".join(cy.split()), "params": {"src": src, "dst": dst}, "records": rows}

@app.get("/api/candidates")
def candidates(disease: str | None = None, drug: str | None = None, k: int = Query(25, ge=1, le=100),
               exclude_family: bool = True, source_area: str | None = None, strategies: str | None = None):
    """Calibrated, confounder-screened repurposing candidates with multi-layer evidence."""
    r = rag(); E = engine()
    if disease:
        e = r.linker.link(disease, ["Disease"])
        if not e.ok: return {"error": f"could not link '{disease}'", "alternatives": e.alternatives}
        if E is None: return {"error": "composite model not fitted (run scripts/21_fit_combiner.py)", "entity": {"name": e.name}}
        src = None
        if source_area:
            se = r.linker.link(source_area, ["Disease"])
            if se.ok: src = se.ids
        out = E.candidates(e.ids, k=k, exclude_family=exclude_family, source_ids=src,
                           strategies=[x for x in (strategies or "").split(",") if x])
        out["entity"] = {"name": e.name, "type": e.type, "ids": e.ids[:10], "score": e.score}
        return out
    if drug:
        e = r.linker.link(drug, ["Drug"])
        if not e.ok: return {"error": f"could not link '{drug}'", "alternatives": e.alternatives}
        if E is None: return {"error": "composite model not fitted", "entity": {"name": e.name}}
        out = E.diseases_for(e.ids, k=k)
        out["entity"] = {"name": e.name, "type": e.type, "ids": e.ids[:10], "score": e.score}
        return out
    raise HTTPException(400, "give disease= or drug=")


@app.get("/api/pair")
def pair(drug: str, disease: str):
    """Full multi-layer evidence for one drug-disease hypothesis."""
    r = rag(); E = engine()
    if E is None: raise HTTPException(503, "composite model not fitted")
    de = r.linker.link(drug, ["Drug"]); se = r.linker.link(disease, ["Disease"])
    if not de.ok or not se.ok: raise HTTPException(404, "entity not linked")
    return E.pair(de.ids, se.ids)


@app.get("/api/explain")
def explain(drug: str, disease: str, max_paths: int = 12):
    """Mechanistic paths connecting a candidate drug to the disease in the KG (drug -> gene -> [pathway/gene] -> disease).
    Path weight = disease-gene association evidence x drug-gene pharmacodynamic link. (Model attribution paths are in the Model tab metadata.)"""
    r = rag(); de = r.linker.link(drug, ["Drug"]); se = r.linker.link(disease, ["Disease"])
    if not de.ok or not se.ok: raise HTTPException(404, "entity not linked")
    cy = """MATCH (d:Drug)-[t:DRUG_GENE]->(g:Gene)<-[a:DISEASE_GENE]-(x:Disease) WHERE d.id IN $dids AND x.id IN $xids AND t.relation IN $rels
            RETURN collect(DISTINCT d.name)[0] AS drug, g.name AS gene, g.id AS gene_id, collect(DISTINCT t.relation) AS mech, max(a.evidence_score) AS assoc, 'direct' AS kind LIMIT 40"""
    direct = r.graph.run(cy, {"dids": de.ids, "xids": se.ids, "rels": r.pd_rels})
    cy2 = """MATCH (d:Drug)-[t:DRUG_GENE]->(g:Gene)-[:GENE_GENE]-(h:Gene)<-[a:DISEASE_GENE]-(x:Disease) WHERE d.id IN $dids AND x.id IN $xids AND t.relation IN $rels AND a.evidence_score >= 0.5
             RETURN g.name AS gene, g.id AS gene_id, h.name AS gene2, h.id AS gene2_id, collect(DISTINCT t.relation) AS mech, max(a.evidence_score) AS assoc LIMIT 40"""
    two = r.graph.run(cy2, {"dids": de.ids, "xids": se.ids, "rels": r.pd_rels})
    paths = [{"nodes": [{"id": de.ids[0], "label": "Drug", "name": de.name}, {"id": x["gene_id"], "label": "Gene", "name": x["gene"]}, {"id": se.ids[0], "label": "Disease", "name": se.name}],
              "mech": x["mech"], "weight": x["assoc"], "kind": "drug→gene→disease"} for x in direct]
    paths += [{"nodes": [{"id": de.ids[0], "label": "Drug", "name": de.name}, {"id": x["gene_id"], "label": "Gene", "name": x["gene"]}, {"id": x["gene2_id"], "label": "Gene", "name": x["gene2"]}, {"id": se.ids[0], "label": "Disease", "name": se.name}],
               "mech": x["mech"], "weight": x["assoc"] * 0.5, "kind": "drug→gene–gene→disease"} for x in two]
    paths.sort(key=lambda p: -(p["weight"] or 0))
    return {"drug": de.name, "disease": se.name, "paths": paths[:max_paths], "cypher": [" ".join(cy.split()), " ".join(cy2.split())]}

@app.get("/api/strategies")
def strategies_list():
    import sys as _s; _s.path.insert(0, str(config.ROOT / "src"))
    from repurpose.strategies import catalog
    return {"strategies": catalog()}


@app.get("/api/model")
def model():
    tx = txgnn()
    runs = []
    for d in sorted(glob.glob(str(config.ROOT / "runs" / "*"))):
        try:
            import json; m = json.load(open(d + "/metrics.json")); runs.append({"run": os.path.basename(d), **{k: m[k] for k in m if k in ("mode", "n_train", "n_test", "n_test_diseases", "txgnn", "popularity", "target_overlap", "random")}})
        except Exception: pass
    E = engine()
    return {"active": os.path.basename(tx.dir) if tx else None, "runs": runs,
            "composite": E.comb.report if (E and E.comb) else None,
            "composite_zeroshot": (lambda p: __import__("json").load(open(p))["report"] if os.path.exists(p) else None)(str(config.ROOT / "cache" / "combiner_zeroshot.json")),
            "caveat": "TxGNN-style model re-implemented in PyTorch and trained on OptimusKG. Candidates are computational hypotheses, not clinical recommendations."}

# ---------------------------------------------------------------- static frontend
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")
    @app.get("/{path:path}")
    def spa(path: str):
        f = DIST / path
        return FileResponse(f if f.is_file() else DIST / "index.html")
