/* Resolve a claim into the exact nodes and edges of the knowledge graph it came from. */
import { api, anchoredEdges, cached, inducedEdges, linkC, nodesById } from './api'
import type { GEdge, GNode } from './GraphCanvas'
import type { Claim, Ref } from './entities'

export type Step = { a: Ref; b: Ref; rel?: string; phase?: number | null; sources?: string[]; score?: number | null }
export type Trace = {
  title: string; kind: 'edge' | 'hypothesis' | 'node'; clicked: Ref; claims: Claim[]
  nodes: GNode[]; edges: GEdge[]; ctxNodes: GNode[]; ctxEdges: GEdge[]
  hlNodes: Set<string>; hlEdges: Set<string>; focusIds: string[]
  steps: Step[]; nSteps: number; summary: string; probe?: { src: string; dst: string; type: string }
  missing: string[]
}

const key = (n: string) => n.trim().toLowerCase()
const edgeId = (r: any) => `${r.s}|${r.t}|${r.type}|${r.relation}`
const toEdge = (r: any): GEdge => ({ id: edgeId(r), source: r.s, target: r.t, type: r.type, relation: r.relation, score: r.score, phase: r.phase, sources: r.sources })
const ids = (r: Ref) => linkC(r.name, r.type).then((l: any) => (l?.ids || []) as string[]).catch(() => [] as string[])
const uniqBy = <T,>(a: T[], f: (x: T) => string) => { const m = new Map<string, T>(); a.forEach((x) => m.has(f(x)) || m.set(f(x), x)); return [...m.values()] }

export async function buildTrace(clicked: Ref, claims: Claim[], opts: { evidence?: any; contextLimit?: number } = {}): Promise<Trace> {
  const hyp = claims.length === 1 && claims[0].kind === 'hypothesis' ? claims[0] : null
  const edgeClaims = claims.filter((c) => c.kind === 'edge' && c.edges.length)
  const clickedIds = await ids(clicked)
  const rowsKept: any[] = []; let steps: Step[] = []; const refIds = new Map<string, string[]>(); const missing: string[] = []
  let kind: Trace['kind'] = 'node'; let title = clicked.name; let summary = ''

  if (hyp?.hyp) {
    kind = 'hypothesis'
    const { drug, disease } = hyp.hyp
    title = `${drug}${disease ? ' → ' + disease : ''}`
    const pair = opts.evidence ? { evidence: opts.evidence } : disease ? await cached(`pair:${drug}|${disease}`, () => api.pair(drug, disease)).catch(() => null) : null
    const pool: any[] = Object.entries(pair?.evidence || {}).flatMap(([k, v]) => ((v as any[]) || []).map((x) => ({ ...x, _k: k })))
    const byName = (n: string) => pool.find((x) => x.id && key(x.name || '') === key(n))?.id as string | undefined
    const kinds = hyp.kinds || {}; const kd = (n: string) => kinds[key(n)] || 'term'
    const wanted = hyp.parts.filter((p) => key(p.name) !== key(drug) && key(p.name) !== key(disease || '') && kd(p.name) !== 'usedIn')
    const resolved = await Promise.all(wanted.map(async (p) => { const i = byName(p.name); return [p, i ? [i] : (await ids(p)).slice(0, 1)] as [Ref, string[]] }))
    const targets = uniqBy(pool.filter((x) => x.drug_target && wanted.some((p) => key(p.name) === key(x.name))).map((x) => ({ name: x.drug_target as string, type: 'Gene' })), (x) => key(x.name))
    const tres = await Promise.all(targets.map(async (t) => [t, (await ids(t)).slice(0, 1)] as [Ref, string[]]))
    const dIds = await ids({ name: drug, type: 'Drug' }); const xIds = disease ? await ids({ name: disease, type: 'Disease' }) : []
    refIds.set(key(drug), dIds); if (disease) refIds.set(key(disease), xIds)
    resolved.concat(tres).forEach(([p, i]) => { if (i.length) refIds.set(key(p.name), i); else missing.push(p.name) })
    // role sets: only edges that the claim itself asserts are kept
    const idsOf = (pred: (p: Ref) => boolean) => new Set(resolved.filter(([p]) => pred(p)).flatMap(([, i]) => i))
    const D = new Set(dIds), X = new Set(xIds), G = idsOf((p) => kd(p.name) === 'gene'), TERM = idsOf((p) => kd(p.name) === 'term')
    const S = idsOf((p) => kd(p.name) === 'similar'), PH = idsOf((p) => kd(p.name) === 'phenotype'), EX = idsOf((p) => kd(p.name) === 'exposure')
    const T = new Set([...tres.flatMap(([, i]) => i), ...(hyp.bridges || []).map(([a]) => refIds.get(key(a))?.[0]).filter(Boolean) as string[]])
    const bridgeIds = (hyp.bridges || []).map(([a, b]) => [refIds.get(key(a))?.[0], refIds.get(key(b))?.[0]])
    const has = (set: Set<string>, id: string) => set.has(id)
    const keep = (r: any) => {
      const A = r.s, B = r.t, ty: string = r.type
      if (ty === 'DRUG_GENE') return has(D, A) && has(G, B)
      if (ty === 'DISEASE_GENE') return has(X, A) && has(G, B)
      if (ty === 'GENE_GENE') return bridgeIds.some(([p, q]) => (p === A && q === B) || (p === B && q === A))
      // Keep the drug's edge to the TARGET disease whatever its relation. An existing indication or trial
      // is exactly the context a reader needs next to a repurposing claim, and hiding it left the trace
      // reporting "no edge drawn" for pairs the graph plainly records.
      if (ty === 'DRUG_DISEASE') return has(D, A) && (has(S, B) || has(X, B))
      if (ty === 'EXPOSURE_DISEASE') return has(EX, A) && has(X, B)
      if (/PHENOTYPE/.test(ty)) return (has(PH, A) || has(PH, B)) && (has(X, A) || has(X, B) || has(D, A) || has(D, B))
      if (ty.endsWith('_GENE')) return (has(TERM, A) && has(T, B)) || (has(TERM, B) && has(T, A))
      return false
    }
    const all = uniqBy([...dIds, ...xIds, ...[...refIds.values()].flat()].map((x) => ({ x })), (o) => o.x).map((o) => o.x)
    const prio: Record<string, number> = { DRUG_DISEASE: 0, DRUG_GENE: 1, DISEASE_GENE: 2, GENE_GENE: 3 }
    rowsKept.push(...(await inducedEdges(all)).filter(keep).sort((p, q) => (prio[p.type] ?? 9) - (prio[q.type] ?? 9)).slice(0, 60))
    const touched = new Set<string>(); rowsKept.forEach((r) => { touched.add(r.s); touched.add(r.t) })
    wanted.forEach((p) => { const i = refIds.get(key(p.name)); if (i?.length && !i.some((x) => touched.has(x)) && !missing.includes(p.name)) missing.push(p.name) })
    const cnt = (t: string) => wanted.filter((p) => p.type === t && (refIds.get(key(p.name)) || []).some((x) => touched.has(x))).length
    const lbl = (n: number, one: string, many = one + 's') => (n ? `${n} ${n === 1 ? one : many}` : '')
    summary = [lbl(cnt('Gene'), 'gene'), lbl(cnt('Pathway'), 'pathway'), lbl(cnt('BiologicalProcess'), 'process', 'processes'), lbl(cnt('Disease'), 'similar disease'), lbl(cnt('Phenotype'), 'symptom'), lbl(cnt('Exposure'), 'exposure')].filter(Boolean).join(' · ')
    steps = rowsKept.map((r) => ({ a: { name: r.sn, type: r.sl }, b: { name: r.tn, type: r.tl }, rel: r.relation, phase: r.phase, sources: r.sources, score: r.score }))
  } else if (edgeClaims.length) {
    kind = 'edge'
    const specs = edgeClaims.flatMap((c) => c.edges.map((e) => ({ ...e, c }))).slice(0, 40)
    const refs = uniqBy(specs.flatMap((s) => [s.a, s.b]), (r) => key(r.name))
    let rows: any[]
    if (specs.length <= 4) {
      const res = await Promise.all(refs.map(async (r) => [r, await ids(r)] as [Ref, string[]]))
      res.forEach(([r, i]) => refIds.set(key(r.name), i))
      rows = await inducedEdges(res.flatMap(([, i]) => i))
    } else {
      const count = new Map<string, number>(); specs.forEach((s) => [s.a, s.b].forEach((r) => count.set(key(r.name), (count.get(key(r.name)) || 0) + 1)))
      const anchor = refs.slice().sort((x, y) => (count.get(key(y.name)) || 0) - (count.get(key(x.name)) || 0))[0]
      const aIds = await ids(anchor); refIds.set(key(anchor.name), aIds)
      rows = await anchoredEdges(aIds, refs.filter((r) => r !== anchor).map((r) => r.name))
    }
    for (const s of specs) {
      const m = rows.filter((r) => (key(r.sn) === key(s.a.name) && key(r.tn) === key(s.b.name)) || (key(r.sn) === key(s.b.name) && key(r.tn) === key(s.a.name)))
      const rels = (s.rels || []).map((x) => x.toUpperCase())
      const strict = rels.length ? m.filter((r) => rels.includes(String(r.relation).toUpperCase())) : m
      const use = strict.length ? strict : m
      if (!use.length) { missing.push(`${s.a.name} → ${s.b.name}`); continue }
      use.forEach((r) => { if (!rowsKept.some((k) => edgeId(k) === edgeId(r))) rowsKept.push(r) })
    }
    steps = rowsKept.map((r) => ({ a: { name: r.sn, type: r.sl }, b: { name: r.tn, type: r.tl }, rel: r.relation, phase: r.phase, sources: r.sources, score: r.score }))
    title = steps.length === 1 ? `${steps[0].a.name} → ${steps[0].b.name}` : `${clicked.name} · ${steps.length} recorded claims`
  }

  // nodes: everything touched by a kept edge, plus the entities named in the claim even when no edge was found
  const nodeIds = new Set<string>(); rowsKept.forEach((r) => { nodeIds.add(r.s); nodeIds.add(r.t) })
  const fallback = [...refIds.entries()].filter(([, i]) => !i.some((x) => nodeIds.has(x))).map(([k, i]) => ({ k, id: i[0] })).filter((o) => o.id && (kind !== 'hypothesis' || o.k === key(claims[0].hyp?.drug || '') || o.k === key(claims[0].hyp?.disease || '')))
  fallback.forEach((o) => nodeIds.add(o.id)); if (!nodeIds.size) clickedIds.slice(0, 1).forEach((i) => nodeIds.add(i))
  const info = await nodesById([...nodeIds]).catch(() => [] as any[])
  const nodeMap = new Map<string, GNode>()
  info.forEach((n) => nodeMap.set(n.id, { id: n.id, label: n.label, name: n.name, approved: n.approved || undefined }))
  rowsKept.forEach((r) => { if (!nodeMap.has(r.s)) nodeMap.set(r.s, { id: r.s, label: r.sl, name: r.sn }); if (!nodeMap.has(r.t)) nodeMap.set(r.t, { id: r.t, label: r.tl, name: r.tn }) })

  // light neighbourhood for orientation
  const seeds = uniqBy([...clickedIds.slice(0, 1), ...[...nodeIds].slice(0, 2)].map((x) => ({ x })), (o) => o.x).map((o) => o.x).slice(0, 2)
  const ctx = seeds.length ? await api.subgraph(seeds, opts.contextLimit ?? (kind === 'node' ? 14 : 5)).catch(() => ({ nodes: [], edges: [] })) : { nodes: [], edges: [] }

  const nodes = [...nodeMap.values()]
  return {
    title, kind, clicked, claims, nodes, edges: rowsKept.map(toEdge), ctxNodes: ctx.nodes, ctxEdges: ctx.edges,
    hlNodes: new Set(nodes.map((n) => n.id)), hlEdges: new Set(rowsKept.map(edgeId)),
    focusIds: clickedIds.filter((i) => nodeMap.has(i)), steps: steps.slice(0, 8), nSteps: steps.length, summary,
    probe: rowsKept[0] ? { src: rowsKept[0].s, dst: rowsKept[0].t, type: rowsKept[0].type } : undefined, missing,
  }
}

/** a hypothesis claim built from a ranked candidate's own evidence block (used when a candidate row is picked) */
export function claimFromCandidate(c: any, disease: string): Claim {
  const e = c.evidence || {}; const parts: Ref[] = [{ name: c.drug, type: 'Drug' }, { name: disease, type: 'Disease' }]
  const take = (k: string, t: string, n: number) => (e[k] || []).slice(0, n).forEach((x: any) => x.name && parts.push({ name: x.name, type: t }))
  take('genes', 'Gene', 4); take('pathway', 'Pathway', 2); take('go_bp', 'BiologicalProcess', 2); take('similar_diseases_treated', 'Disease', 3)
  const kinds: Record<string, string> = {}
  parts.forEach((p, i) => { kinds[p.name.toLowerCase()] = i === 0 ? 'drug' : i === 1 ? 'disease' : p.type === 'Gene' ? 'gene' : p.type === 'Disease' ? 'similar' : 'term' })
  return { id: 'cand:' + c.drug, text: `HYPOTHESIS ${c.drug}`, kind: 'hypothesis', tier: 'MODEL', edges: [], parts, roles: {}, kinds, bridges: [], rels: [], sources: [], refs: [],
    hyp: { drug: c.drug, disease, flags: [], usedIn: [] } }
}
