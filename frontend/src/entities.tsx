/* Entity layer: typed, colour-coded, hoverable mentions with provenance cards.
 * The colours are the graph's own (COLORS in GraphCanvas) so text and subgraph agree. */
import React, { createContext, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { COLORS } from './GraphCanvas'
import { api, cached, entityInfo } from './api'

/* ------------------------------------------------------------------ types */
export type Ref = { name: string; type: string }
export type Tier = 'CURATED' | 'REGISTRY' | 'MODEL' | 'DERIVED'
export type ClaimEdge = { a: Ref; b: Ref; rels?: string[] }
export type Hyp = {
  drug: string; disease?: string; p?: number; adj?: number; conf?: number; decision?: string; status?: string
  flags: { key: string; text: string }[]; evidence?: string; usedIn: string[]
}
export type Claim = {
  id: string; text: string; kind: 'edge' | 'hypothesis' | 'info'; tier: Tier
  edges: ClaimEdge[]; parts: Ref[]; roles: Record<string, string>
  kinds?: Record<string, string>; bridges?: [string, string][]
  rels: string[]; phase?: number | null; score?: number | null
  sources: string[]; refs: string[]; mechanism?: string; hyp?: Hyp
}
export type LexEntry = { ref: Ref; claims: Claim[]; names: Set<string>; note?: string }
export type Lexicon = { map: Map<string, LexEntry>; re: RegExp | null; claims: Claim[]; types: string[]; question: Ref[] }

export const typeColor = (t: string) => (COLORS as Record<string, string>)[t] || '#9ca3af'
export const TYPE_NOUN: Record<string, string> = {
  Drug: 'Drug', Gene: 'Gene', Disease: 'Disease', Phenotype: 'Phenotype', Pathway: 'Pathway', Anatomy: 'Anatomy',
  BiologicalProcess: 'Biological process', CellularComponent: 'Cellular component', MolecularFunction: 'Molecular function', Exposure: 'Exposure',
}
export const TIER_NOTE: Record<Tier, string> = {
  CURATED: 'Curated database assertion', REGISTRY: 'Clinical-trial registry record',
  MODEL: 'Model hypothesis, not a curated fact', DERIVED: 'Derived from graph structure',
}
const PHASE_NOTE: Record<number, string> = { 4: 'approved / post-marketing', 3: 'pivotal efficacy trials', 2: 'proof-of-concept trials', 1: 'first-in-human safety', 0: 'preclinical' }

const uniq = <T,>(a: T[]) => Array.from(new Set(a))
const list = (s: string) => s.split(/,\s+/).map((x) => x.trim()).filter(Boolean)

/* ------------------------------------------------------------------ external references */
export function refUrl(id: string): string | null {
  const s = id.trim()
  if (/^NCT\d{8}$/i.test(s)) return `https://clinicaltrials.gov/study/${s.toUpperCase()}`
  const pm = s.match(/^PMID:?\s*(\d{5,9})$/i); if (pm) return `https://pubmed.ncbi.nlm.nih.gov/${pm[1]}/`
  const doi = s.match(/^(?:doi:\s*)?(10\.\d{4,9}\/\S+)$/i); if (doi) return `https://doi.org/${doi[1]}`
  return null
}
const Ext = () => <svg className="ext" viewBox="0 0 12 12" width="9" height="9" aria-hidden="true"><path d="M4 2h6v6M10 2 3 9" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" /></svg>
export function RefChip({ id, label, href }: { id: string; label?: string; href?: string }) {
  const u = href || refUrl(id)
  if (!u) return <span className="refchip plain">{label || id}</span>
  return <a className="refchip" href={u} target="_blank" rel="noreferrer noopener" onClick={(e) => e.stopPropagation()}
            title={`Open ${id} in a new tab`}>{label || id}<Ext /></a>
}

/* ------------------------------------------------------------------ evidence-line parsing */
const INTENT_TYPES: Record<string, [string, string]> = {
  drug_targets: ['Drug', 'Gene'], drug_metabolism: ['Drug', 'Gene'], drug_indications: ['Drug', 'Disease'],
  drug_contraindications: ['Drug', 'Disease'], drug_side_effects: ['Drug', 'Phenotype'], drug_interactions: ['Drug', 'Drug'],
  disease_drugs: ['Drug', 'Disease'], disease_genes: ['Disease', 'Gene'], disease_phenotypes: ['Disease', 'Phenotype'],
  phenotype_genes: ['Phenotype', 'Gene'], phenotype_drugs: ['Drug', 'Phenotype'], gene_diseases: ['Gene', 'Disease'],
  gene_drugs: ['Drug', 'Gene'], gene_pathways: ['Gene', 'Pathway'], pathway_genes: ['Pathway', 'Gene'],
  gene_interactors: ['Gene', 'Gene'], pair_check: ['Drug', 'Disease'], target_class_drugs: ['Drug', 'Gene'],
  // Without these two the generic arrow parser falls back to ['Drug','Gene'] and tries to resolve a DISEASE
  // as a gene, which silently yields no ids and so no edge is ever drawn for the claim.
  drug_for_disease: ['Drug', 'Disease'], drug_causes_condition: ['Drug', 'Phenotype'],
  shared_drugs: ['Drug', 'Disease'], shared_genes: ['Disease', 'Gene'], multi_target_drugs: ['Drug', 'Gene'],
}
const ANSWER_SIDE_A = new Set(['disease_drugs', 'gene_drugs', 'phenotype_drugs', 'target_class_drugs', 'drug_for_disease', 'drug_causes_condition', 'repurpose_for_disease', 'shared_drugs', 'multi_target_drugs', 'shared_targets'])
const itemType = (intent: string): string | null => {
  if (intent === 'repurpose_for_disease' || intent === 'shared_drugs' || intent === 'multi_target_drugs') return 'Drug'
  if (intent === 'repurpose_for_drug') return 'Disease'
  if (intent === 'shared_genes' || intent === 'shared_targets') return 'Gene'
  const t = INTENT_TYPES[intent]; if (!t) return null
  return ANSWER_SIDE_A.has(intent) ? t[0] : t[1]
}
const LABEL_TO_TYPE = (l: string) => Object.keys(COLORS).find((k) => k.toLowerCase() === l.replace(/[\s_]/g, '').toLowerCase()) || 'Disease'

function metaFrom(parts: string[]) {
  const sources: string[] = []; const refs: string[] = []; let phase: number | null = null; let mechanism: string | undefined
  for (const p of parts) {
    let m
    if ((m = p.match(/^sources: (.*)$/))) sources.push(...list(m[1]))
    else if ((m = p.match(/^refs: (.*)$/))) refs.push(...list(m[1]))
    else if ((m = p.match(/^max clinical phase (\d)/))) phase = Number(m[1])
    else if ((m = p.match(/^mechanism: (.*)$/))) mechanism = m[1]
  }
  return { sources: uniq(sources), refs: uniq(refs), phase, mechanism }
}
const tierOf = (sources: string[], refs: string[]): Tier => sources.length ? 'CURATED' : refs.some((r) => /^NCT/.test(r)) ? 'REGISTRY' : 'DERIVED'

function parseHyp(line: string, id: string, intent: string, q: any[]): Claim {
  const name = (line.match(/^HYPOTHESIS:?\s+(.+?)(?::\s|\s\[|\s—|;|$)/)?.[1] || '').trim()
  const num = (re: RegExp) => { const x = line.match(re); return x ? parseFloat(x[1]) : undefined }
  const qd = q.find((e) => e.type === 'Disease')?.resolved, qr = q.find((e) => e.type === 'Drug')?.resolved
  const drug = intent === 'repurpose_for_drug' ? qr : name, disease = intent === 'repurpose_for_drug' ? name : qd
  const ev = line.includes('Evidence: ') ? line.split('Evidence: ')[1].split(' CONFOUNDERS -- ')[0].replace(/\.$/, '') : (line.split('graph: ')[1] || '')
  const flagTxt = line.includes(' CONFOUNDERS -- ') ? line.split(' CONFOUNDERS -- ')[1].replace(/\.$/, '') : ''
  const status = line.match(/Status: (.*?)\. Evidence:/)?.[1] || line.match(/Status: (.*?)(?:\.|$)/)?.[1]
  const parts: Ref[] = []; const roles: Record<string, string> = {}; const kinds: Record<string, string> = {}; const bridges: [string, string][] = []
  const add = (n: string, t: string, role: string, kind = 'term') => {
    n = n.trim(); if (!n) return; const k = n.toLowerCase()
    if (!parts.some((p) => p.name.toLowerCase() === k)) parts.push({ name: n, type: t })
    roles[k] = roles[k] && !roles[k].includes(role) ? `${roles[k]}; ${role}` : roles[k] || role
    if (!kinds[k] || kinds[k] === 'term') kinds[k] = kind
  }
  if (drug) add(drug, 'Drug', disease ? `candidate drug for ${disease}` : 'candidate drug', 'drug')
  if (disease) add(disease, 'Disease', drug ? 'disease the hypothesis targets' : 'disease', 'disease')
  const usedIn: string[] = []
  const used = (status || '').match(/already used in this area for (.*)$/)
  if (used) list(used[1]).forEach((d) => { usedIn.push(d); add(d, 'Disease', `already treated by ${drug || 'this drug'} (same therapeutic area)`, 'usedIn') })
  for (const seg of ev.split('; ')) {
    let m
    if ((m = seg.match(/^targets disease genes (.*)$/))) for (const g of m[1].matchAll(/([^,()\s][^,()]*?)\(([\d.]+)\)/g)) add(g[1], 'Gene', `disease gene (association ${g[2]}) targeted by ${drug}`, 'gene')
    else if ((m = seg.match(/^interactome bridges (.*)$/))) for (const g of m[1].matchAll(/([A-Za-z0-9\-.]+)->([A-Za-z0-9\-.]+)/g)) { add(g[1], 'Gene', `${drug} target, one interaction away from a disease gene`, 'gene'); add(g[2], 'Gene', `disease gene reached through the interactome from ${g[1]}`, 'gene'); bridges.push([g[1], g[2]]) }
    else if ((m = seg.match(/^shared pathways (.*)$/))) list(m[1]).forEach((n) => add(n, 'Pathway', `Reactome pathway shared by the drug's targets and the disease genes`, 'term'))
    else if ((m = seg.match(/^shared processes (.*)$/))) list(m[1]).forEach((n) => add(n, 'BiologicalProcess', 'GO process shared by the drug and the disease'))
    else if ((m = seg.match(/^shared tissue (.*)$/))) list(m[1]).forEach((n) => add(n, 'Anatomy', 'tissue where drug target and disease genes are both expressed'))
    else if ((m = seg.match(/^already treats symptoms (.*)$/))) list(m[1]).forEach((n) => add(n, 'Phenotype', `symptom of the disease that ${drug} already treats`, 'phenotype'))
    else if ((m = seg.match(/^used in similar diseases (.*)$/))) for (const d of m[1].matchAll(/([^,]+?)\(sim ([\d.]+)\)/g)) add(d[1].replace(/^\s*/, ''), 'Disease', `similar disease (similarity ${d[2]}) where ${drug} is already used`, 'similar')
    else if ((m = seg.match(/^disease exposures (.*)$/))) list(m[1]).forEach((n) => add(n, 'Exposure', 'environmental exposure linked to the disease', 'exposure'))
    else if (/hits \d+\/\d+/.test(seg) || /target gene\(s\) of the drug/.test(seg) || /top disease genes/.test(seg))
      for (const g of seg.matchAll(/([A-Za-z0-9][A-Za-z0-9\-.]*) \((\d\.\d+)/g)) add(g[1], 'Gene', `disease gene (association ${g[2]}) among the drug's targets`, 'gene')
  }
  const flags = flagTxt ? flagTxt.split(/; (?=[a-z_]+: )/).map((f) => { const i = f.indexOf(': '); return i > 0 ? { key: f.slice(0, i), text: f.slice(i + 2) } : { key: 'flag', text: f } }) : []
  const c: Claim = {
    id, text: line, kind: 'hypothesis', tier: 'MODEL', edges: [], parts, roles, kinds, bridges, rels: [], sources: [], refs: [],
    hyp: { drug: drug || name, disease, p: num(/calibrated P=([\d.]+)%/), adj: num(/penalties ([\d.]+)%/), conf: num(/outranks ([\d.]+)%/), decision: line.match(/decision ([A-Z]+)/)?.[1], status, flags, evidence: ev, usedIn },
  }
  return c
}

export function parseClaim(line: string, idx: number, intent: string, q: any[], items: string[]): Claim {
  const id = `c${idx}`
  const base: Claim = { id, text: line, kind: 'info', tier: 'DERIVED', edges: [], parts: [], roles: {}, rels: [], sources: [], refs: [] }
  if (/^HYPOTHESIS/i.test(line)) return parseHyp(line, id, intent, q)

  let m = line.match(/^gene (\S+)(?: \((.*?)\))? is associated with BOTH (.+?) \(score ([\d.]+)\) and (.+?) \(score ([\d.]+)\)/)
  if (m) {
    const g = { name: m[1], type: 'Gene' }, d1 = { name: m[3], type: 'Disease' }, d2 = { name: m[5], type: 'Disease' }
    return { ...base, kind: 'edge', tier: 'CURATED', parts: [g, d1, d2], edges: [{ a: d1, b: g, rels: ['ASSOCIATED_WITH'] }, { a: d2, b: g, rels: ['ASSOCIATED_WITH'] }], rels: ['ASSOCIATED_WITH'], score: Math.max(+m[4], +m[6]),
      roles: { [g.name.toLowerCase()]: `associated with both ${d1.name} (score ${m[4]}) and ${d2.name} (score ${m[6]})` } }
  }
  m = line.match(/^(.+?)(?: \[approved\])? is indicated for BOTH (.+?)(?: \(phase (\d)\))? and (.+?)(?: \(phase (\d)\))?$/)
  if (m) {
    const dr = { name: m[1], type: 'Drug' }, d1 = { name: m[2], type: 'Disease' }, d2 = { name: m[4], type: 'Disease' }
    return { ...base, kind: 'edge', tier: 'CURATED', parts: [dr, d1, d2], rels: ['INDICATION'], phase: Math.max(+(m[3] || 0), +(m[5] || 0)) || null,
      edges: [{ a: dr, b: d1, rels: ['INDICATION', 'OFF_LABEL_USE'] }, { a: dr, b: d2, rels: ['INDICATION', 'OFF_LABEL_USE'] }] }
  }
  m = line.match(/^(.+?)(?: \[approved\])? acts on BOTH (.+?) \[(.*?)\] and (.+?) \[(.*?)\]$/)
  if (m) {
    const dr = { name: m[1], type: 'Drug' }, g1 = { name: m[2], type: 'Gene' }, g2 = { name: m[4], type: 'Gene' }
    return { ...base, kind: 'edge', tier: 'CURATED', parts: [dr, g1, g2], rels: list(m[3] + ', ' + m[5]), edges: [{ a: dr, b: g1 }, { a: dr, b: g2 }] }
  }
  m = line.match(/^gene (.+?): (.+?) \[(.*?)\] and (.+?) \[(.*?)\]$/)
  if (m) {
    const g = { name: m[1], type: 'Gene' }, d1 = { name: m[2], type: 'Drug' }, d2 = { name: m[4], type: 'Drug' }
    return { ...base, kind: 'edge', tier: 'CURATED', parts: [g, d1, d2], rels: list(m[3] + ', ' + m[5]), edges: [{ a: d1, b: g }, { a: d2, b: g }] }
  }
  m = line.match(/^(.+?) <-> (.+?): (.*)$/)
  if (m && intent === 'drug_interactions') {
    const a = { name: m[1], type: 'Drug' }, b = { name: m[2], type: 'Drug' }
    return { ...base, kind: 'edge', tier: 'CURATED', parts: [a, b], edges: [{ a, b }], rels: ['SYNERGISTIC_INTERACTION'], roles: { [b.name.toLowerCase()]: m[3].slice(0, 160) } }
  }
  if (intent === 'connection' && / -- \[/.test(line)) {
    const bits = line.split(/ -- \[([^\]]*)\]-- /); const nodes: Ref[] = []; const rels: string[] = []
    bits.forEach((b, i) => {
      if (i % 2 === 0) { const mm = b.match(/^(.*) \(([A-Za-z]+)\)$/); nodes.push(mm ? { name: mm[1], type: LABEL_TO_TYPE(mm[2]) } : { name: b, type: 'Gene' }) } else rels.push(b)
    })
    return { ...base, kind: 'edge', tier: 'CURATED', parts: nodes, rels: uniq(rels.map((r) => r.split(':').pop() || r)),
      edges: nodes.slice(1).map((n, i) => ({ a: nodes[i], b: n, rels: [(rels[i] || '').split(':').pop() || ''].filter(Boolean) })) }
  }
  // generic: A --[REL]--> B (desc); k: v; ...
  m = line.match(/^(?:(gene|pathway) )?(.+?) --\[([^\]]*)\]--> (?:(gene|pathway) )?(.*)$/)
  if (m) {
    const [ta, tb] = INTENT_TYPES[intent] || ['Drug', 'Gene']
    const aT = m[1] ? (m[1] === 'gene' ? 'Gene' : 'Pathway') : ta
    let bT = m[4] ? (m[4] === 'gene' ? 'Gene' : 'Pathway') : tb
    const segs = m[5].split('; '); let head = segs[0]; const meta = metaFrom(segs.slice(1))
    if (/^approved$/.test(segs.slice(1).join(';'))) meta.sources = meta.sources
    let bName = head
    const full = items.find((it) => it === head); const pm = head.match(/^(.*?) \(([^()]*)\)$/)
    if (!full && pm) {
      bName = pm[1]
      if (intent === 'drug_contraindications') bT = /phenotype/i.test(pm[2]) ? 'Phenotype' : 'Disease'
    }
    // A subtype-only record ("proctitis (subtype of inflammatory bowel disease)") must point at the subtype it
    // was actually curated for - drawing it onto the asked disease is the ontology roll-up we are guarding against.
    if (intent === 'disease_drugs' && !/\(subtype of /.test(head)) { const d = q.find((e) => e.type === 'Disease'); if (d) bName = d.resolved }
    const relTxt = m[3]; const score = relTxt.match(/score=([\d.]+)/)?.[1]
    const rels = uniq(list(relTxt.replace(/\s*score=[\d.]+/, '')).map((r) => r.replace(/\s/g, '_')))
    const a: Ref = { name: m[2], type: aT }, b: Ref = { name: bName, type: bT }
    const roles: Record<string, string> = {}
    if (meta.mechanism) roles[b.name.toLowerCase()] = `mechanism: ${meta.mechanism}`
    return { ...base, kind: 'edge', tier: tierOf(meta.sources, meta.refs), parts: [a, b], edges: [{ a, b, rels }], rels, score: score ? +score : null,
      phase: meta.phase, sources: meta.sources, refs: meta.refs, mechanism: meta.mechanism, roles }
  }
  return base
}

/* ------------------------------------------------------------------ lexicon */
const esc = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
export function buildLexicon(res: any): Lexicon {
  const intent: string = res?.intent || ''
  const q: any[] = res?.entities || []
  const items: string[] = res?.statement?.items || []
  const claims: Claim[] = (res?.evidence || []).map((l: string, i: number) => parseClaim(l, i, intent, q, items))
  const map = new Map<string, LexEntry>()
  const put = (ref: Ref, alias?: string, note?: string) => {
    const key = ref.name.toLowerCase(); if (key.length < 2) return null
    let e = map.get(key); if (!e) { e = { ref, claims: [], names: new Set([ref.name]), note }; map.set(key, e) }
    if (note && !e.note) e.note = note
    if (alias && alias.length > 1) { e.names.add(alias); if (!map.has(alias.toLowerCase())) map.set(alias.toLowerCase(), e) }
    return e
  }
  q.forEach((e) => put({ name: e.resolved, type: e.type }, e.mention))
  claims.forEach((c) => c.parts.forEach((p) => put(p)))
  const it = itemType(intent)
  if (it) items.forEach((n) => put({ name: n, type: it }))
  const exc: string[] = res?.extra?.nlu?.exclusions || []
  if (it) exc.forEach((n) => put({ name: n, type: it }, undefined, 'Excluded from this answer at your request.'))
  claims.forEach((c) => c.parts.forEach((p) => { const e = map.get(p.name.toLowerCase()); if (e && !e.claims.includes(c)) e.claims.push(c) }))
  // sort claims so the most informative come first
  map.forEach((e) => e.claims.sort((a, b) => (b.phase ?? -1) - (a.phase ?? -1)))
  const keys = Array.from(map.keys()).filter((k) => k.length >= 2).sort((a, b) => b.length - a.length)
  const re = keys.length ? new RegExp(`(?<![A-Za-z0-9_])(?:${keys.map(esc).join('|')})(?![A-Za-z0-9_])`, 'gi') : null
  return { map, re, claims, types: uniq(Array.from(map.values()).map((e) => e.ref.type)), question: q.map((e) => ({ name: e.resolved, type: e.type })) }
}
export const emptyLex: Lexicon = { map: new Map(), re: null, claims: [], types: [], question: [] }

type Piece = { t: string } | { e: LexEntry; t: string }
function splitEntities(s: string, lex: Lexicon): Piece[] {
  if (!lex.re || !s) return [{ t: s }]
  const out: Piece[] = []; let last = 0; lex.re.lastIndex = 0
  for (let m = lex.re.exec(s); m; m = lex.re.exec(s)) {
    const e = lex.map.get(m[0].toLowerCase()); if (!e) continue
    const strict = e.ref.type === 'Gene' || m[0].length < 4
    if (strict && !e.names.has(m[0])) continue
    if (m.index > last) out.push({ t: s.slice(last, m.index) })
    out.push({ e, t: m[0] }); last = m.index + m[0].length
  }
  if (last < s.length) out.push({ t: s.slice(last) })
  return out
}

/* ------------------------------------------------------------------ context + hover card */
type Payload = { ref: Ref; claims: Claim[]; el: HTMLElement; x: number; y: number; via: 'hover' | 'focus' }
type Ctx = { enter: (p: Payload) => void; leave: () => void; open: (ref: Ref, claims: Claim[]) => void; cardId: string; openId: string | null }
const EntCtx = createContext<Ctx>({ enter() {}, leave() {}, open() {}, cardId: '', openId: null })

export function EntityProvider({ children, model, onOpen }: { children: React.ReactNode; model?: any; onOpen: (ref: Ref, claims: Claim[]) => void }) {
  const [p, setP] = useState<Payload | null>(null)
  const [pos, setPos] = useState<{ left: number; top: number; place: 'below' | 'above' } | null>(null)
  const [shown, setShown] = useState(false)
  const t1 = useRef<number>(), t2 = useRef<number>(); const card = useRef<HTMLDivElement>(null)
  const cardId = 'ent-card'
  const clear = () => { window.clearTimeout(t1.current); window.clearTimeout(t2.current) }
  const enter = useCallback((n: Payload) => {
    clear()
    const go = () => { setP(n); setPos(null); setShown(false) }
    if (n.via === 'focus') go(); else t1.current = window.setTimeout(go, p ? 60 : 200)
  }, [p])
  const leave = useCallback(() => { clear(); t2.current = window.setTimeout(() => { setShown(false); t2.current = window.setTimeout(() => setP(null), 160) }, 140) }, [])
  const open = useCallback((r: Ref, c: Claim[]) => { clear(); setShown(false); setP(null); onOpen(r, c) }, [onOpen])
  useEffect(() => {
    if (!p) return
    const k = (e: KeyboardEvent) => { if (e.key === 'Escape') { clear(); setShown(false); setP(null) } }
    window.addEventListener('keydown', k); return () => window.removeEventListener('keydown', k)
  }, [p])
  useEffect(() => () => clear(), [])

  useLayoutEffect(() => {
    if (!p || !card.current) return
    const cw = card.current.offsetWidth, ch = card.current.offsetHeight
    const rects = Array.from(p.el.getClientRects()); const r = rects.find((x) => p.y >= x.top - 2 && p.y <= x.bottom + 2) || rects[0] || p.el.getBoundingClientRect()
    const vw = window.innerWidth, vh = window.innerHeight
    let left = r.left + r.width / 2 - cw / 2; left = Math.max(12, Math.min(vw - cw - 12, left))
    const below = r.bottom + 10 + ch <= vh - 12 || r.top - 10 - ch < 12
    const top = below ? r.bottom + 10 : r.top - 10 - ch
    setPos({ left, top, place: below ? 'below' : 'above' })
    requestAnimationFrame(() => setShown(true))
  }, [p])

  const ctx = useMemo<Ctx>(() => ({ enter, leave, open, cardId, openId: p ? p.ref.type + ':' + p.ref.name : null }), [enter, leave, open, p])
  return <EntCtx.Provider value={ctx}>
    {children}
    {p && createPortal(
      <div ref={card} id={cardId} role="dialog" aria-label={`${p.ref.name} provenance`} className="hc" data-shown={shown && pos ? '' : undefined} data-place={pos?.place}
           style={{ left: pos?.left ?? 0, top: pos?.top ?? 0, visibility: pos ? 'visible' : 'hidden', ['--c' as any]: typeColor(p.ref.type) }}
           onMouseEnter={() => { clear() }} onMouseLeave={leave}>
        <ProvCard ref_={p.ref} claims={p.claims} model={model} />
      </div>, document.body)}
  </EntCtx.Provider>
}

/* ------------------------------------------------------------------ the mention itself */
export function Mention({ name, type, claims = [], plain, label, pill, extra, onActivate }: {
  name: string; type: string; claims?: Claim[]; plain?: boolean; label?: React.ReactNode; pill?: boolean; extra?: React.ReactNode; onActivate?: () => void }) {
  const c = useContext(EntCtx); const ref: Ref = { name, type }
  const at = (e: React.MouseEvent | React.FocusEvent, via: 'hover' | 'focus') => {
    const el = e.currentTarget as HTMLElement; const me = e as React.MouseEvent
    c.enter({ ref, claims, el, x: me.clientX ?? 0, y: me.clientY ?? el.getBoundingClientRect().top, via })
  }
  const act = (e: React.SyntheticEvent) => {
    if (onActivate) { e.stopPropagation(); onActivate(); return }
    if (plain) return; e.stopPropagation(); c.open(ref, claims)
  }
  const isOpen = c.openId === type + ':' + name
  return <span className={'em' + (pill ? ' pill' : '') + (plain ? ' plain' : '')} data-t={type} role={plain ? undefined : 'button'} tabIndex={0}
               style={{ ['--c' as any]: typeColor(type) }} aria-haspopup="dialog" aria-describedby={isOpen ? c.cardId : undefined}
               aria-label={`${TYPE_NOUN[type] || type}: ${name}`}
               onMouseEnter={(e) => at(e, 'hover')} onMouseLeave={c.leave} onFocus={(e) => at(e, 'focus')} onBlur={c.leave}
               onClick={act} onKeyDown={(e) => {
                 if (e.key !== 'Enter' && e.key !== ' ') return
                 e.preventDefault()
                 if (plain && !onActivate) (e.currentTarget.closest('[data-row]') as HTMLElement | null)?.click(); else act(e)
               }}>
    <span className="em-t">{label ?? name}</span>{extra}
  </span>
}

/* ------------------------------------------------------------------ rich text */
const TOKEN = /(\*\*[^*\n]+\*\*|\[\d+(?:,\s*\d+)*\]|NCT\d{8}|PMID:?\s?\d{5,9}|\b10\.\d{4,9}\/[^\s,;)\]]+)/g
export function Rich({ text, lex, claim, plain, onCite, arrows }: {
  text: string; lex: Lexicon; claim?: Claim; plain?: boolean; onCite?: (n: number) => void; arrows?: boolean }) {
  const nodes: React.ReactNode[] = []; let k = 0
  const ent = (s: string) => {
    for (const piece of splitEntities(s, lex)) {
      if ('e' in piece) {
        const cl = claim && piece.e.claims.includes(claim) ? [claim] : piece.e.claims
        nodes.push(<Mention key={k++} name={piece.e.ref.name} type={piece.e.ref.type} claims={cl} plain={plain} label={piece.t} />)
      } else if (arrows) {
        piece.t.split(/(--\[[^\]]*\]-->)/).forEach((x) => {
          const mm = x.match(/^--\[([^\]]*)\]-->$/)
          nodes.push(mm ? <span key={k++} className="rel"><span>{mm[1].replace(/_/g, ' ').toLowerCase()}</span><i>→</i></span> : x)
        })
      } else nodes.push(piece.t.includes('->') ? piece.t.replace(/->/g, ' → ') : piece.t)
    }
  }
  text.split(TOKEN).forEach((seg) => {
    if (!seg) return
    let m
    if ((m = seg.match(/^\*\*(.+)\*\*$/))) { nodes.push(<b key={k++}>{(() => { const sub: React.ReactNode[] = []; for (const pc of splitEntities(m[1], lex)) sub.push('e' in pc ? <Mention key={sub.length} name={pc.e.ref.name} type={pc.e.ref.type} claims={pc.e.claims} plain={plain} label={pc.t} /> : pc.t); return sub })()}</b>) }
    else if (/^\[\d/.test(seg)) {
      const ns = (seg.match(/\d+/g) || []).map(Number)
      nodes.push(<sup key={k++} className="cite">{ns.map((n, i) => <button key={n} type="button" className="citeb" onClick={() => onCite?.(n)} aria-label={`evidence ${n}`}>{n}{i < ns.length - 1 ? ',' : ''}</button>)}</sup>)
    }
    else if (/^(NCT|PMID|10\.)/.test(seg)) nodes.push(<RefChip key={k++} id={seg.replace(/^PMID:?\s?/, 'PMID:')} label={seg} />)
    else ent(seg)
  })
  return <>{nodes}</>
}

/* ------------------------------------------------------------------ small bits */
export const TierTag = ({ tier }: { tier: Tier }) => <span className={'tag t-' + tier.toLowerCase()} title={TIER_NOTE[tier]}>{tier.toLowerCase()}</span>
export function PhaseMeter({ phase }: { phase: number }) {
  return <span className="phasem" title={`Clinical phase ${phase}: ${PHASE_NOTE[Math.floor(phase)] || ''}`} aria-label={`phase ${phase}`}>
    {[1, 2, 3, 4].map((i) => <i key={i} className={i <= phase ? 'on' : ''} />)}</span>
}
export function Meter({ v, max = 1, label, value }: { v: number; max?: number; label: string; value: string }) {
  return <div className="meter" role="img" aria-label={`${label} ${value}`}>
    <div className="meter-t"><span>{label}</span><b>{value}</b></div>
    <div className="meter-b"><i style={{ width: `${Math.max(2, Math.min(100, (v / max) * 100))}%` }} /></div></div>
}

export function TypeLegend({ types }: { types: string[] }) {
  const order = Object.keys(COLORS); const ts = order.filter((t) => types.includes(t))
  if (!ts.length) return null
  return <div className="tlegend" aria-label="entity colour key">{ts.map((t) => <span key={t} style={{ ['--c' as any]: typeColor(t) }}><i />{TYPE_NOUN[t] || t}</span>)}</div>
}

/* ------------------------------------------------------------------ structured claim row */
export function ClaimRow({ claim, lex, index, onCite }: { claim: Claim; lex: Lexicon; index?: number; onCite?: (n: number) => void }) {
  const one = claim.kind === 'edge' && claim.edges.length === 1 ? claim.edges[0] : null
  const h = claim.hyp
  return <div className="claim" data-tier={claim.tier} id={index !== undefined ? `claim-${index + 1}` : undefined}>
    {index !== undefined && <span className="claim-n">{index + 1}</span>}
    <div className="claim-body">
      {one ? <div className="claim-main">
        <Mention name={one.a.name} type={one.a.type} claims={[claim]} />
        <span className="rel"><span>{(one.rels?.length ? one.rels : claim.rels).join(' · ').replace(/_/g, ' ').toLowerCase() || 'linked to'}</span><i>→</i></span>
        <Mention name={one.b.name} type={one.b.type} claims={[claim]} />
        {claim.mechanism && <span className="claim-note">{claim.mechanism}</span>}
      </div> : h ? <div className="claim-main">
        <Mention name={h.drug} type="Drug" claims={[claim]} />
        {h.p !== undefined && <span className="stat"><b>{h.p.toFixed(1)}%</b> calibrated P</span>}
        {h.adj !== undefined && h.adj !== h.p && <span className="stat">→ <b>{h.adj.toFixed(1)}%</b> after penalties</span>}
        {h.decision && <span className={'dec ' + (h.decision === 'PRIORITISE' ? 'go' : h.decision === 'WATCHLIST' ? 'mid' : 'no')}>{h.decision.toLowerCase()}</span>}
      </div> : <div className="claim-main"><Rich text={claim.text} lex={lex} claim={claim} arrows onCite={onCite} /></div>}
      {h && <>
        {h.status && <div className="claim-sub"><Rich text={h.status} lex={lex} claim={claim} /></div>}
        {h.evidence && <div className="claim-sub"><span className="k">evidence</span> <Rich text={h.evidence} lex={lex} claim={claim} /></div>}
        {h.flags.map((f) => <div key={f.key} className="flag"><b>{f.key.replace(/_/g, ' ')}</b> {f.text}</div>)}
      </>}
      {claim.kind === 'edge' && !one && <div className="claim-sub"><Rich text={claim.text} lex={lex} claim={claim} arrows /></div>}
      <div className="claim-meta">
        <TierTag tier={claim.tier} />
        {claim.phase != null && <span className="pillm"><PhaseMeter phase={claim.phase} />phase {claim.phase}</span>}
        {claim.score != null && <span className="pillm">score {claim.score.toFixed(2)}</span>}
        {claim.sources.map((s) => <span key={s} className="srcchip">{s.replace(/_/g, ' ').toLowerCase()}</span>)}
        {claim.refs.map((r) => <RefChip key={r} id={r} />)}
      </div>
    </div>
  </div>
}

/* synthetic claim from a ranked candidate (Workbench table / Why panel) */
export function candidateClaim(c: any, ctx: { drug?: string; disease?: string } = {}): Claim {
  const drug: string = c.drug ?? ctx.drug ?? '', disease: string | undefined = c.disease ?? ctx.disease
  const flags = Object.entries(c.flags || {}).map(([key, text]) => ({ key, text: String(text) }))
  const status = c.approved ? `APPROVED drug (phase ${c.max_phase})` : c.max_phase > 0 ? `phase ${c.max_phase} drug` : c.approved === undefined ? undefined : 'investigational'
  return { id: 'cand:' + drug + '|' + disease, text: `HYPOTHESIS ${drug}`, kind: 'hypothesis', tier: 'MODEL', edges: [], parts: [{ name: drug, type: 'Drug' }, ...(disease ? [{ name: disease, type: 'Disease' }] : [])], roles: {}, rels: [], sources: [], refs: [],
    hyp: { drug, disease, p: c.probability * 100, adj: c.adjusted_probability * 100, conf: (c.conformal_pct ?? 0) * 100, decision: c.decision, flags, usedIn: [], status } }
}

/* ------------------------------------------------------------------ the provenance card */
function useAsync<T>(key: string, f: () => Promise<T>, on = true) {
  const [s, setS] = useState<{ loading: boolean; data?: T }>({ loading: on })
  useEffect(() => {
    let live = true; if (!on) { setS({ loading: false }); return }
    setS({ loading: true }); f().then((d) => live && setS({ loading: false, data: d })).catch(() => live && setS({ loading: false }))
    return () => { live = false }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, on])
  return s
}
const sentence = (c: Claim, ref: Ref) => {
  const e = c.edges[0]; if (!e) return null
  const rel = (e.rels?.length ? e.rels : c.rels).join(' · ').replace(/_/g, ' ').toLowerCase() || 'linked to'
  return <span className="sent"><b className={e.a.name === ref.name ? 'me' : ''}>{e.a.name}</b> <em>{rel} →</em> <b className={e.b.name === ref.name ? 'me' : ''}>{e.b.name}</b></span>
}

function ProvCard({ ref_, claims, model }: { ref_: Ref; claims: Claim[]; model?: any }) {
  const { name, type } = ref_
  const info = useAsync(`info:${type}:${name}`, () => entityInfo(type, name))
  const claim = claims[0]; const multi = claims.length > 1
  const hyp = claims.find((c) => c.hyp)?.hyp
  const unc = useAsync(`unc:${hyp?.disease}`, () => cached(`unc:${hyp?.disease}`, () => api.uncertainty(hyp!.disease!)), !!hyp?.disease)
  const sources = uniq(claims.flatMap((c) => c.sources)); const refs = uniq(claims.flatMap((c) => c.refs))
  const phases = claims.map((c) => c.phase).filter((x): x is number => x != null); const phase = phases.length ? Math.max(...phases) : null
  const scores = claims.map((c) => c.score).filter((x): x is number => x != null)
  const role = claim?.roles[name.toLowerCase()]
    const d = info.data as any
  const tier = claim?.tier
  const ece = model?.composite?.ece_calibrated
  const nuc = unc.data?.nucleus
  return <>
    <div className="hc-head">
      <span className="hc-type"><i />{TYPE_NOUN[type] || type}</span>
      <h4>{name}</h4>
      <div className="hc-badges">
        {d?.approved && <span className="tag ok">approved</span>}
        {type === 'Drug' && !d?.approved && d?.phase > 0 && <span className="tag ph">phase {d.phase}</span>}
        {d?.bbw && <span className="tag warn">black box</span>}
        {d?.dtype && <span className="tag inv">{String(d.dtype).toLowerCase()}</span>}
      </div>
    </div>
    <p className="hc-what">
      {info.loading ? <span className="skel s1" /> : d?.description ? d.description : <span className="muted">{TYPE_NOUN[type]} node in the OptimusKG knowledge graph.</span>}
    </p>
    {role && <div className="hc-role">{role}</div>}
    {claim ? <>
      <div className="hc-sec">
        <div className="hc-k">{multi ? `Recorded in ${claims.length} claims` : 'Claim'}</div>
        {!multi && claim.kind === 'edge' && sentence(claim, ref_)}
        {!multi && claim.kind === 'hypothesis' && <span className="sent"><b className="me">{claim.hyp?.drug}</b> <em>hypothesised for →</em> <b>{claim.hyp?.disease || 'this disease'}</b></span>}
        {multi && <div className="sents">{claims.slice(0, 3).map((c) => <div key={c.id}>{sentence(c, ref_) || <span className="sent">{c.hyp?.drug}</span>}</div>)}{claims.length > 3 && <div className="muted">+ {claims.length - 3} more</div>}</div>}
      </div>
      <div className="hc-sec">
        <div className="hc-k">Where it came from</div>
        <div className="hc-row">{uniq(claims.map((c) => c.tier)).map((t) => <TierTag key={t} tier={t} />)}<span className="muted">{TIER_NOTE[tier!]}</span></div>
        {sources.length > 0 && <div className="hc-row">{sources.map((s) => <span key={s} className="srcchip">{s.replace(/_/g, ' ').toLowerCase()}</span>)}</div>}
        {refs.length > 0 && <div className="hc-row">{refs.slice(0, 4).map((r) => <RefChip key={r} id={r} />)}{refs.length > 4 && <span className="muted">+{refs.length - 4}</span>}</div>}
        {claim.mechanism && <div className="hc-row muted">mechanism: {claim.mechanism}</div>}
        {!sources.length && !refs.length && claim.kind !== 'hypothesis' && <div className="muted">No source is attached to this line.</div>}
        {claim.kind === 'hypothesis' && <div className="muted">Scored from graph evidence across several channels; every channel is shown in the Workbench.</div>}
      </div>
      <div className="hc-sec">
        <div className="hc-k">How confident</div>
        {hyp?.p !== undefined && <Meter v={hyp.p} max={100} label="Calibrated probability" value={`${hyp.p.toFixed(1)}%`} />}
        {hyp?.adj !== undefined && hyp.adj !== hyp.p && <div className="hc-row muted">{hyp.adj.toFixed(1)}% after confounder penalties</div>}
        {hyp?.conf !== undefined && <div className="hc-row muted">Outranks {hyp.conf.toFixed(0)}% of known true indications.</div>}
        {hyp?.flags?.length ? <div className="hc-row">{hyp.flags.map((f) => <span key={f.key} className="pill bad" title={f.text}>{f.key.replace(/_/g, ' ')}</span>)}</div> : null}
        {hyp && <p className="hc-fine">{ece !== undefined ? `Calibrated on held-out indications (ECE ${Number(ece).toFixed(4)}). ` : ''}A probability that this pair resembles a true indication, not the chance of clinical success.</p>}
        {hyp && nuc && <p className="hc-fine warnish">Ranking certainty: {nuc.interpretation}.</p>}
        {!hyp && scores.length > 0 && <Meter v={Math.max(...scores)} label="Association evidence score" value={Math.max(...scores).toFixed(2)} />}
        {!hyp && phase != null && <div className="hc-row"><PhaseMeter phase={phase} /><span>Phase {phase}</span><span className="muted">{PHASE_NOTE[Math.floor(phase)]}</span></div>}
        {!hyp && sources.length > 0 && <div className="hc-row muted">{sources.length} independent source{sources.length > 1 ? 's' : ''} {sources.length > 1 ? 'agree' : 'record this'}.</div>}
        {!hyp && !scores.length && phase == null && !sources.length && <div className="muted">No quantitative confidence is recorded for this claim.</div>}
        {!hyp && claim.kind === 'edge' && <p className="hc-fine">A curated edge is only as reliable as its sources. It records an assertion, not an effect size.</p>}
      </div>
    </> : <div className="hc-sec"><div className="muted">{TYPE_NOUN[type]} mentioned in the answer; no recorded claim names it directly.</div></div>}
    <div className="hc-foot"><kbd>click</kbd><span>trace in the graph</span><kbd>esc</kbd><span>close</span></div>
  </>
}
