"""Natural-language understanding in front of the retrieval templates.

The LLM alone is brittle on real clinical phrasing: colloquial names ("sugar", "BP"), exclusion clauses
("other than obesity and sugar"), and filters ("only approved", "phase 3"). Those are handled deterministically
here, BEFORE the model sees the question, so the model is left with the easy part (intent + entity spans).

  1. normalise   lay / colloquial / abbreviated terms -> canonical disease and drug names
  2. carve out   exclusion clauses ("other than X and Y", "besides", "apart from", "except", "excluding")
  3. carve out   filters ("approved only", "phase 3 or above", "not withdrawn")
  4. rule intent high-precision regex router; the LLM is only consulted when the rules abstain or disagree

Everything here is testable without a GPU, which is why the hard parts live here rather than in the prompt.
"""
from __future__ import annotations
import re

# ---------------------------------------------------------------- colloquial / lay vocabulary
LAY = {
    "sugar": "diabetes mellitus", "sugar disease": "diabetes mellitus", "blood sugar": "diabetes mellitus",
    "high sugar": "diabetes mellitus", "sugar problem": "diabetes mellitus", "diabetes": "diabetes mellitus",
    "t2d": "type 2 diabetes mellitus", "t2dm": "type 2 diabetes mellitus", "t1d": "type 1 diabetes mellitus",
    "bp": "hypertension", "high bp": "hypertension", "high blood pressure": "hypertension",
    "low bp": "hypotension", "blood pressure": "hypertension",
    "heart attack": "myocardial infarction", "mi": "myocardial infarction", "cardiac arrest": "heart arrest",
    "heart failure": "heart failure", "chf": "congestive heart failure", "cad": "coronary artery disease",
    "stroke": "stroke", "brain stroke": "stroke", "paralysis attack": "stroke",
    "fits": "seizure", "fit": "seizure", "epilepsy attack": "seizure", "convulsions": "seizure",
    "tb": "tuberculosis", "piles": "hemorrhoid", "jaundice": "jaundice", "sugar level": "diabetes mellitus",
    "kidney failure": "kidney failure", "renal failure": "kidney failure", "ckd": "chronic kidney disease",
    "liver failure": "liver failure", "fatty liver": "fatty liver disease", "nash": "nonalcoholic steatohepatitis",
    "nafld": "non-alcoholic fatty liver disease",
    "thyroid": "thyroid disease", "under active thyroid": "hypothyroidism", "over active thyroid": "hyperthyroidism",
    "asthma attack": "asthma", "copd": "chronic obstructive pulmonary disease",
    "acidity": "gastroesophageal reflux disease", "gerd": "gastroesophageal reflux disease",
    "acid reflux": "gastroesophageal reflux disease", "heartburn": "gastroesophageal reflux disease",
    "ulcer": "peptic ulcer", "ibd": "inflammatory bowel disease", "ibs": "irritable bowel syndrome",
    "ra": "rheumatoid arthritis", "oa": "osteoarthritis", "joint pain": "arthralgia", "gout": "gout",
    "obesity": "obesity", "overweight": "obesity", "weight problem": "obesity", "fat": "obesity",
    "depression": "major depressive disorder", "anxiety": "anxiety disorder", "bipolar": "bipolar disorder",
    "adhd": "attention deficit hyperactivity disorder", "ocd": "obsessive-compulsive disorder",
    "alzheimers": "alzheimer disease", "alzheimer's": "alzheimer disease", "dementia": "dementia",
    "parkinsons": "parkinson disease", "parkinson's": "parkinson disease", "ms": "multiple sclerosis",
    "als": "amyotrophic lateral sclerosis", "lou gehrig disease": "amyotrophic lateral sclerosis",
    "migraine attack": "migraine", "cancer": "cancer", "tumour": "neoplasm", "tumor": "neoplasm",
    "breast cancer": "breast carcinoma", "lung cancer": "lung carcinoma", "blood cancer": "leukemia",
    "cml": "chronic myeloid leukemia", "aml": "acute myeloid leukemia", "cll": "chronic lymphocytic leukemia",
    "pcos": "polycystic ovary syndrome", "uti": "urinary tract infection", "hiv": "HIV infection",
    "aids": "acquired immunodeficiency syndrome", "covid": "COVID-19", "flu": "influenza",
    "sle": "systemic lupus erythematosus", "lupus": "systemic lupus erythematosus", "psoriasis": "psoriasis",
    "eczema": "atopic dermatitis", "osteoporosis": "osteoporosis", "anaemia": "anemia", "anemia": "anemia",
    "cholesterol": "hypercholesterolemia", "high cholesterol": "hypercholesterolemia",
    "lipids": "hyperlipidemia", "triglycerides": "hypertriglyceridemia",
    "sleep problem": "insomnia", "sleeplessness": "insomnia", "osa": "obstructive sleep apnea",
    "painkiller": "analgesic", "painkillers": "analgesic", "pain killers": "analgesic", "pain killer": "analgesic", "blood thinner": "anticoagulant", "water pill": "diuretic",
    "ppis": "proton pump inhibitor", "ppi": "proton pump inhibitor", "statins": "statin",
    "beta blockers": "beta blocker", "ace inhibitors": "ACE inhibitor", "nsaids": "NSAID", "nsaid": "NSAID",
    "ssris": "SSRI", "ssri": "SSRI", "steroids": "corticosteroid", "antibiotics": "antibiotic",
    "biologics": "biologic", "chemo": "chemotherapy", "blood thinners": "anticoagulant",
}
TARGET_CLASS = {"kinase": "kinase", "kinases": "kinase", "gpcr": "gpcr", "gpcrs": "gpcr",
                "ion channel": "ion channel", "ion channels": "ion channel", "protease": "protease",
                "proteases": "protease", "transporter": "transporter", "transporters": "transporter",
                "nuclear receptor": "nuclear receptor", "transcription factor": "transcription factor",
                "phosphatase": "phosphatase", "epigenetic": "epigenetic"}
STAGE = re.compile(r"\b(?:early|late|advanced|mild|moderate|severe|end[- ]stage|refractory|relapsed|newly\s+diagnosed)\s+(?:stage\s+)?", re.I)
# longest first so "high blood pressure" wins over "blood pressure"
_LAY_RE = re.compile(r"\b(" + "|".join(sorted((re.escape(k) for k in LAY), key=len, reverse=True)) + r")\b", re.I)

EXCL = re.compile(
    r"\b(?:other\s+than|apart\s+from|aside\s+from|besides|except(?:\s+for)?|excluding|exclude|not\s+counting|"
    r"leaving\s+out|ignoring|but\s+not|rather\s+than|instead\s+of)\b\s+(?P<what>.+?)"
    r"(?=\s*(?:[?.;,]|$|\bwhich\b|\bwhat\b|\bthat\b|\bfor\b\s+\bwhich\b))", re.I)

SOURCE = re.compile(
    r"\b(?:from|out\s+of|within|among(?:st)?|amongst|in)\s+(?:the\s+)?(?P<src>[a-z][a-z \-]{2,40}?)\s*"
    r"(?:pathology|patholog\w*|drugs?|agents?|medicines?|therapeutics?|area|space|class|field|portfolio)\b", re.I)
# "cardiac drugs for IBD" is a cross-domain ask; "psychiatric drugs cause lupus" is a CLASS question. Only
# treat it as a source area when the sentence also points at a different target disease ("for X", "in X").
SOURCE2 = re.compile(r"\b(?P<src>cardiac|cardiovascular|oncolog\w*|cancer|neurolog\w*|dermatolog\w*|"
                     r"respiratory|renal|hepatic|metabolic|immunolog\w*)\s+"
                     r"(?:drugs?|agents?|medicines?|therapeutics?)\b(?=.*\b(?:for|in|against)\b)", re.I)
AREA_MAP = {"cardiac": "cardiovascular disease", "cardiology": "cardiovascular disease",
            "cardiovascular": "cardiovascular disease", "heart": "cardiovascular disease",
            "oncology": "cancer", "onc": "cancer", "cancer": "cancer", "tumour": "cancer",
            "psychiatric": "psychiatric disorder", "psychiatry": "psychiatric disorder", "mental": "psychiatric disorder",
            "neurological": "nervous system disease", "neurology": "nervous system disease", "neuro": "nervous system disease",
            "dermatological": "skin disease", "dermatology": "skin disease", "skin": "skin disease",
            "respiratory": "respiratory system disease", "lung": "respiratory system disease",
            "renal": "kidney disease", "kidney": "kidney disease", "hepatic": "liver disease", "liver": "liver disease",
            "metabolic": "metabolic disease", "immunological": "immune system disease", "immunology": "immune system disease",
            "gastro": "gastrointestinal disease", "gastrointestinal": "gastrointestinal disease",
            "antiviral": "viral infectious disease", "antibiotic": "bacterial infectious disease",
            "anti-infective": "infectious disease", "antiinfective": "infectious disease"}

FILTERS = [
    (re.compile(r"\b(?:only\s+)?(?:fda[- ]?)?approved\b|\balready\s+approved\b|\bon\s+the\s+market\b", re.I), ("approved_only", True)),
    (re.compile(r"\bnot\s+approved\b|\binvestigational\b|\bexperimental\b|\bpreclinical\b", re.I), ("unapproved_only", True)),
    (re.compile(r"\bphase\s*(?:of\s*)?([1-4iv]+)\s*(?:or\s+(?:above|higher|more))?\b", re.I), ("min_phase", None)),
    (re.compile(r"\bnot\s+withdrawn\b|\bstill\s+(?:on\s+the\s+)?market\b", re.I), ("exclude_withdrawn", True)),
    (re.compile(r"\bno\s+black[- ]?box\b|\bwithout\s+black[- ]?box\b", re.I), ("exclude_blackbox", True)),
    (re.compile(r"\btop\s+(\d{1,3})\b|\bfirst\s+(\d{1,3})\b|\b(\d{1,3})\s+(?:drugs|candidates|genes|diseases)\b", re.I), ("limit", None)),
]
ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4}

# ---------------------------------------------------------------- rule-based intent router (high precision)
GENE_RX = re.compile(r"\b([A-Z][A-Z0-9]{2,}\d*|[A-Z]{2,}\d+)\b")      # gene-symbol shape: TP53, EGFR, BRCA1

RULES: list[tuple[str, re.Pattern, dict]] = [
    # --- an anchored "what is used for <disease>" is a disease lookup, never a pair check
    ("disease_drugs", re.compile(r"^\s*(?:so\s+)?(?:what|which|any)\s+(?:drugs?|medicines?|medications?|treatments?|therap(?:y|ies)|options?)?\s*(?:is|are|can\s+be)?\s*(?:used|useful|given|prescribed|indicated|recommended)\s+(?:for|in|against)\b", re.I), {"disease": "Disease"}),
    # --- "safe to take X with Y" is an interaction question, not a pair check
    ("drug_interactions", re.compile(r"\b(?:safe\s+to\s+)?take\w*\s+\w[\w\- ]*\s+(?:with|together\s+with|alongside)\s+\w", re.I), {"drug": "Drug", "drug2?": "Drug"}),
    # --- explicit drug-in-disease pair check: needs a safety/appropriateness word AND a named condition
    ("pair_check", re.compile(r"\b(?:contraindicated|safe)\b\s*(?:in|for|with|to\s+(?:use|give))\b|"
                              r"^\s*can\s+(?:i|we|you)\s+(?:use|give|prescribe|start)\b.*\b(?:in|for)\s+(?:a\s+)?(?:patient\s+with\s+)?\w|"
                              r"\bany\s+(?:evidence|data|trials?)\s+for\b.*\bin\b|"
                              r"\bis\s+\w[\w\- ]*\s+(?:indicated|approved)\s+(?:in|for)\s+\w", re.I), {"drug": "Drug", "disease": "Disease"}),
    # --- intersections: "common to A and B", "both A and B"
    ("shared_genes", re.compile(r"\bgenes?\b.*\b(?:common\s+to|shared\s+(?:between|by)|in\s+common|both)\b|\b(?:common|shared)\s+genes?\b", re.I), {"disease": "Disease", "disease2": "Disease"}),
    ("multi_target_drugs", re.compile(r"\bdrugs?\b.*\b(?:hit|target|inhibit|block)\w*\s+both\b|\bboth\s+[A-Z][A-Z0-9]+\s+and\s+[A-Z][A-Z0-9]+\b|\bdual\s+(?:inhibitors?|targets?)\b", re.I), {"gene": "Gene", "gene2": "Gene"}),
    ("shared_drugs", re.compile(r"\b(?:drugs?|medicines?|treatments?)\b.*\btreat\s+both\b|\bboth\s+\w[\w ]*\s+and\s+\w[\w ]*\b.*\b(?:drugs?|treat)\b|\bwork\s+for\s+both\b", re.I), {"disease": "Disease", "disease2": "Disease"}),
    ("target_class_drugs", re.compile(r"\bdrugs?\b.*\btarget\w*\s+(?:the\s+)?(?:kinases?|gpcrs?|ion\s+channels?|proteases?|nuclear\s+receptors?|transcription\s+factors?|phosphatases?)\b|\b(?:kinase|gpcr|protease)\s+inhibitors?\b", re.I), {"a": ""}),
    # --- most specific first: a later rule must never be able to steal a more specific one's question
    # --- composition: "which compound does X contain as the lead molecule", "active ingredient of X", "formula of X"
    ("drug_composition", re.compile(r"\b(?:lead|parent|active|core|main|key|base)\s+(?:molecule|compound|ingredient|moiety|substance|agent|chemical|scaffold)\b|\bactive\s+(?:principle|pharmaceutical)\b|\bmade\s+(?:of|from|up\s+of)\b|\bwhat\s+(?:does|do)\s+.+\s+contain\b|\bwhat\s+is\s+in\s+\w+|\b(?:contain|contains|containing|composed\s+of|made\s+(?:of|from|up\s+of)|comprised\s+of|derived\s+from|based\s+on)\b.*\b(?:compound|molecule|ingredient|chemical|substance)\b|\bwhat\s+(?:compound|molecule|chemical|substance)\s+(?:is|does)\b|\b(?:chemical|molecular|structural)\s+(?:structure|formula|composition|name|weight|makeup|class)\b|\bsmiles\b|\binchi\b|\bsalt\s+(?:form|of)\b|\bcomposition\b|\bformulat(?:ion|ed)\b|\bpharmacophore\b|\bscaffold\b|\bwhat\s+is\s+in\s+\S+\s*\??$|\bingredients?\b", re.I), {"drug": "Drug"}),
    ("shared_targets", re.compile(r"\b(?:shared|common|same|both)\s+(?:targets?|genes?)\b|\btargets?\b.*\bshare\b|\bshare\b.*\btargets?\b|\bin\s+common\b", re.I), {"drug": "Drug", "drug2": "Drug"}),
    ("gene_interactors", re.compile(r"\b(?:proteins?|genes?)\b.*\binteract|\binteract\w*\s+with\s+(?:the\s+)?(?:protein|gene)\b|\bprotein[- ]protein\b|\bbinding\s+partners?\b|\binteractors?\b", re.I), {"gene": "Gene"}),
    ("drug_side_effects", re.compile(r"\bside[- ]?effects?\b|\badverse\s+(?:drug\s+)?(?:reactions?|events?|effects?)\b|\badrs?\b|\btoxicit(?:y|ies)\b|\bharms?\s+(?:of|from)\b", re.I), {"drug": "Drug"}),
    ("drug_contraindications", re.compile(r"\bcontra[- ]?indicat|\bshould\s+not\s+be\s+(?:used|given|taken)\b|\bavoid\b|\bunsafe\b|\bnot\s+safe\b|\bwhen\s+not\s+to\s+(?:use|give)\b", re.I), {"drug": "Drug"}),
    ("drug_metabolism", re.compile(r"\bmetaboli[sz]|\bcyp\d|\bpharmacokinetic|\bexcret|\bcleared?\s+(?:by|from)\b|\bbreak\s*s?\s*down\b|\btransporters?\b|\benzymes?\b", re.I), {"drug": "Drug"}),
    ("drug_interactions", re.compile(r"\binteract(?:ion|s|ing)?\b|\btake\w*\s+.+\s+(?:with|together|alongside)\b|\bco[- ]?administ|\bcombin(?:e|ed|ation)\s+with\b|\bsafe\s+to\s+(?:take|use)\b.*\bwith\b", re.I), {"drug": "Drug", "drug2?": "Drug"}),
    ("gene_pathways", re.compile(r"\bpathways?\b", re.I), {"gene": "Gene"}),
    ("disease_phenotypes", re.compile(r"\b(?:symptoms?|signs?|phenotypes?|clinical\s+features?|presentation|manifestations?)\b", re.I), {"disease": "Disease"}),
    ("gene_drugs", re.compile(r"\b(?:drugs?|compounds?|inhibitors?|agents?|medicines?)\b.*\b(?:target|inhibit|block|activate|modulate|antagonis|agonis)\w*\b|\btargeted?\s+by\b|\binhibitors?\s+of\b", re.I), {"gene": "Gene"}),
    # a question with no drug subject ("what is given in TB?") asks for the DISEASE's drugs
    ("disease_drugs", re.compile(r"^\s*(?:so\s+)?(?:what|which|any)\s+(?:drugs?|medicines?|medications?|treatments?|therap(?:y|ies)|options?)?\s*(?:is|are|can\s+be)?\s*(?:used|useful|given|prescribed|indicated|recommended)\s+(?:for|in|against)\b", re.I), {"disease": "Disease"}),
    # "repurposed FOR <disease>" is disease-side; "new indications for <drug>" is drug-side
    ("repurpose_for_disease", re.compile(r"\brepurpos\w*\s+(?:drugs?\s+)?(?:for|in|against)\b|\breposition\w*\s+(?:for|in)\b|\brepurposing\s+candidates?\s+for\b|\bcandidates?\s+for\b|\bcould\s+(?:be\s+)?(?:used|work|help)\s+(?:for|in|against)\b|\bpotential\s+(?:drugs?|treatments?|therap)\w*\s+for\b|\bwhat\s+else\s+(?:might|could)\b", re.I), {"disease": "Disease"}),
    ("repurpose_for_drug", re.compile(r"\bnew\s+(?:use|uses|indication)s?\s+(?:for|of)\b|\bother\s+uses\s+(?:for|of)\b|\brepurpos\w*\b(?!\s+(?:for|in|against))", re.I), {"drug": "Drug"}),
    ("disease_genes", re.compile(r"\bgenes?\b.*\b(?:associated|linked|related|implicated|cause|underl|behind|responsible)|\bgenes?\s+(?:behind|for|in)\b|\b(?:genetic|genomic)\s+(?:basis|cause)\b|\bwhich\s+genes?\b|\bgenes?\s+(?:are\s+)?(?:involved|known)\b", re.I), {"disease": "Disease"}),
    ("gene_diseases", re.compile(r"\b(?:diseases?|conditions?|disorders?|cancers?)\b.*\b(?:implicated|associated|linked|caused\s+by|related)\b|\bwhat\s+(?:does|is)\s+\S+\s+(?:associated|linked|implicated)\b", re.I), {"gene": "Gene"}),
    ("drug_indications", re.compile(r"\bwhat\s+else\s+does\b.*\btreats?\b|\b(?:used|useful|indicated|prescribed|given|approved)\s+(?:for|in|to\s+treat)\b|\bwhat\s+does\s+.+\s+treats?\b|\btreats?\s+what\b|\bindications?\s+(?:of|for)\b", re.I), {"drug": "Drug"}),
    ("disease_drugs", re.compile(r"^\s*(?:what|which|any)\s+(?:drugs?|medicines?|medications?|is|are)?\s*(?:is|are)?\s*(?:used|useful|given|prescribed|indicated)\s+(?:for|in)\b|\b(?:drugs?|medicines?|medications?|treatments?|therap(?:y|ies)|options?)\s+(?:for|against|of|in|to\s+treat)\b|\b(?:drugs?|medicines?)\b.*\btreats?\b|\bwhat\s+(?:treats?|cures?)\b|\bhow\s+(?:is|do\s+you)\s+.+\s+treated\b|\btreatments?\s+for\b", re.I), {"disease": "Disease"}),
    ("drug_targets", re.compile(r"\b(?:molecular\s+)?targets?\b|\bmechanism\s+of\s+action\b|\bmoa\b|\bbinds?\b|\binhibits?\b|\bacts?\s+on\b|\bhow\s+does\s+.+\s+(?:work|act)\b|\breceptors?\b", re.I), {"drug": "Drug"}),
    ("entity_info", re.compile(r"\b(?:tell\s+me\s+about|what\s+is\s+\S+\s*\??$|describe|information\s+(?:on|about)|profile\s+of|details?\s+(?:on|about))\b", re.I), {"a": ""}),
]


def normalise(q: str) -> tuple[str, dict[str, str]]:
    """expand colloquial terms; returns the rewritten question and the substitutions made"""
    subs: dict[str, str] = {}
    def rep(m):
        k = m.group(0); v = LAY[k.lower()]
        if v.lower() != k.lower(): subs[k] = v
        return v
    return _LAY_RE.sub(rep, q), subs


def split_exclusions(q: str) -> tuple[str, list[str]]:
    """pull 'other than X and Y' clauses out of the question and return them as separate terms"""
    out: list[str] = []
    def take(m):
        what = m.group("what")
        for part in re.split(r"\s*(?:,|/|\band\b|\bor\b)\s*", what):
            part = part.strip(" .?;:")
            part = re.sub(r"^(?:the|its|their|those|these)\s+", "", part, flags=re.I)
            if part and len(part) > 1 and part.lower() not in ("that", "this", "it"): out.append(part)
        return " "
    core = EXCL.sub(take, q)
    return re.sub(r"\s{2,}", " ", core).strip(), out


def parse_source(q: str) -> tuple[str, str | None]:
    """'best drug for IBD from cardiac pathology' -> source area = cardiovascular disease.

    Cross-domain repurposing: rank candidates for the target disease, then keep only drugs already used in the
    named source area. The constraint is applied to the candidate set, never to the evidence.
    """
    for rx in (SOURCE, SOURCE2):
        m = rx.search(q)
        if not m: continue
        raw = m.group("src").strip().lower()
        raw = re.sub(r"^(?:the|a|an)\s+", "", raw)
        key = raw.split()[-1] if raw.split() else raw
        area = AREA_MAP.get(raw) or AREA_MAP.get(key) or AREA_MAP.get(raw.rstrip("s"))
        if area:
            return (q[:m.start()] + " " + q[m.end():]).strip(), area
        # A NAMED disease as the source: "best drug for IBD from rheumatoid arthritis pathology". Accepted only
        # from the explicit "from/out of ... pathology|area|drugs" form (SOURCE, not the bare-adjective SOURCE2),
        # never for a target class ("kinase class"), and only when a target disease remains in the sentence.
        # The pipeline links it as a Disease and warns + falls back if that fails.
        rest = (q[:m.start()] + " " + q[m.end():]).strip()
        suffix = q[m.end() - 12:m.end()].lower()
        if (rx is SOURCE and len(raw) >= 4 and raw not in TARGET_CLASS and raw.rstrip("s") not in TARGET_CLASS
                and "class" not in suffix and re.search(r"\b(?:for|against|treat\w*)\b", rest, re.I)
                and re.match(r"\s*(?:from|out\s+of)\b", q[m.start():], re.I)):
            return rest, raw
    return q, None


def parse_filters(q: str) -> tuple[str, dict]:
    f: dict = {}
    core = q
    for rx, (key, val) in FILTERS:
        m = rx.search(core)
        if not m: continue
        if key == "min_phase":
            g = (m.group(1) or "").lower(); f[key] = ROMAN.get(g, int(g) if g.isdigit() else None)
        elif key == "limit":
            g = next((x for x in m.groups() if x), None)
            if g: f[key] = min(int(g), 100)
        else: f[key] = val
        core = (core[:m.start()] + " " + core[m.end():])
    return re.sub(r"\s{2,}", " ", core).strip(), {k: v for k, v in f.items() if v is not None}


def rule_intent(q: str) -> tuple[str | None, dict]:
    """first matching rule wins; ordered most-specific first. Returns (intent, slot->type)."""
    for intent, rx, slots in RULES:
        if rx.search(q): return intent, slots
    return None, {}


def preprocess(q: str) -> dict:
    """full deterministic pass. The LLM sees `core` only."""
    norm, subs = normalise(q)
    core, excl = split_exclusions(norm)
    core = STAGE.sub("", core)                       # "early parkinsons" -> "parkinsons": stage is not in the graph
    core, source = parse_source(core)
    core, filters = parse_filters(core)
    tclass = next((v for k, v in sorted(TARGET_CLASS.items(), key=lambda kv: -len(kv[0]))
                   if re.search(r"\b" + re.escape(k) + r"\b", norm, re.I)), None)
    intent, slots = rule_intent(core)
    if intent is None and core != norm:
        intent, slots = rule_intent(norm)        # the source-area clause may have carried the verb
    tclass = next((v for k, v in sorted(TARGET_CLASS.items(), key=lambda kv: -len(kv[0])) if re.search(r"\b" + re.escape(k) + r"\b", core, re.I)), None)
    genes = [g for g in GENE_RX.findall(core) if g.lower() not in ("tb", "bp", "mi", "ra", "oa", "ms", "hiv", "aids")]
    if tclass and intent in (None, "drug_targets", "gene_drugs", "gene_interactors"):
        intent, slots = "target_class_drugs", {"a": ""}      # "drugs that target kinases" is a class query
    if source and intent in (None, "disease_drugs", "drug_indications"):
        intent, slots = "repurpose_for_disease", {"disease": "Disease"}   # cross-domain ask, not a lookup
    if genes:
        if intent == "disease_genes": intent, slots = "gene_diseases", {"gene": "Gene"}
        elif intent == "drug_interactions" and re.search(r"\bproteins?\b", core, re.I): intent, slots = "gene_interactors", {"gene": "Gene"}
    return {"original": q, "normalised": norm, "core": core, "exclusions": excl,
            "filters": filters, "lay_substitutions": subs, "rule_intent": intent, "rule_slots": slots,
            "gene_symbols": genes, "source_area": source, "target_class": tclass}
