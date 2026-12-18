// The key lives in localStorage, not sessionStorage: a shared link is opened, closed and reopened, and
// sessionStorage dies with the tab, so every visit asked for the key again. Both accessors are guarded -
// storage throws outright in a private window or with site data blocked, and an uncaught throw here used to
// take the whole app down before the login box could render.
const KEY = 'wb_token'
let mem = ''                                  // fallback when storage is unavailable
export const getToken = () => { try { return localStorage.getItem(KEY) || mem } catch { return mem } }
export const setToken = (t: string) => { mem = t; try { localStorage.setItem(KEY, t) } catch {} }
export const clearToken = () => { mem = ''; try { localStorage.removeItem(KEY); sessionStorage.removeItem(KEY) } catch {} }

/** Does this key actually work? Lets the gate say "that key was not accepted" instead of bouncing silently. */
export async function checkToken(t: string): Promise<boolean> {
  try {
    const r = await fetch('/api/auth-check', { headers: { Authorization: `Bearer ${t}` } })
    return r.ok
  } catch { return false }
}
export class AuthError extends Error {}
async function call(path: string, init?: RequestInit) {
  const r = await fetch(path, { ...init, headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${getToken()}` } })
  if (r.status === 401) {
    // Auth can be switched on while a tab is already open; every caller should drop to the gate, not just
    // the ones that happen to wrap their call in guard().
    try { window.dispatchEvent(new CustomEvent('wb-unauthorized')) } catch {}
    throw new AuthError('unauthorized')
  }
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`)
  return r.json()
}
const q = (o: Record<string, any>) => '?' + Object.entries(o).filter(([, v]) => v !== undefined && v !== null && v !== '').map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join('&')
export const api = {
  ask: (question: string, answer = true) => call('/api/ask', { method: 'POST', body: JSON.stringify({ question, answer }) }),
  summarize: (question: string, intent: string, entities: any[], evidence: string[]) => call('/api/summarize', { method: 'POST', body: JSON.stringify({ question, intent, entities, evidence }) }),
  link: (q_: string, type?: string) => call('/api/link' + q({ q: q_, type })),
  schema: () => call('/api/schema'),
  cypher: (cypher: string, params?: any) => call('/api/cypher', { method: 'POST', body: JSON.stringify({ cypher, params }) }),
  expand: (id: string, rels?: string, limit = 25) => call('/api/expand' + q({ id, rels, limit })),
  subgraph: (ids: string[], limit = 15) => call('/api/subgraph' + q({ ids: ids.join(','), limit })),
  edge: (src: string, dst: string, type: string) => call('/api/edge' + q({ src, dst, type })),
  candidates: (p: { disease?: string; drug?: string; k?: number; exclude_family?: boolean }) => call('/api/candidates' + q(p)),
  corroborate: (drug: string, disease: string) => call('/api/corroborate' + q({ drug, disease })),
  literature: (drug?: string, disease?: string) => call('/api/literature' + q({ drug, disease })),
  pair: (drug: string, disease: string) => call('/api/pair' + q({ drug, disease })),
  explain: (drug: string, disease: string) => call('/api/explain' + q({ drug, disease })),
  model: () => call('/api/model'),
  physics: (drug: string, disease: string) => call('/api/physics' + q({ drug, disease })),
  compare: (drugs: string[], disease?: string) => call('/api/compare' + q({ drugs: drugs.join(','), disease })),
  uncertainty: (disease: string) => call('/api/uncertainty' + q({ disease })),
  similar: (drug: string, k = 15) => call('/api/similar' + q({ drug, k })),
  protein: (gene: string) => call('/api/protein' + q({ gene })),
  structure: (gene: string) => call('/api/structure' + q({ gene })),
  align: (a: string, b: string) => call('/api/align' + q({ a, b })),
  /** 2D depiction as a transparent-background SVG string; `smarts` highlights a substructure. `ok:false` carries a `reason`. */
  depict: (drug: string, o: { smarts?: string; w?: number; h?: number; legend?: string } = {}) => call('/api/depict' + q({ drug, ...o })),
  /** one MMFF vacuum conformer as a MOL block (3Dmol format "mol"). Same `{ok:false, reason}` contract. */
  depict3d: (drug: string) => call('/api/depict3d' + q({ drug })),
  /** two coloured depictions: teal atoms are the maximum common substructure, orange is everything that differs */
  compareStructures: (a: string, b: string, o: { w?: number; h?: number } = {}) => call('/api/compare_structures' + q({ a, b, ...o })),
}

/** tiny promise cache so hover cards and traces never fetch the same thing twice */
const memo = new Map<string, Promise<any>>()
export function cached<T>(key: string, f: () => Promise<T>): Promise<T> {
  let p = memo.get(key)
  if (!p) { p = f(); memo.set(key, p); p.catch(() => memo.delete(key)) }
  return p as Promise<T>
}
export const linkC = (name: string, type?: string) => cached(`link:${type || ''}:${name}`, () => api.link(name, type))
const cy = async (cypher: string, params: any) => { const r = await api.cypher(cypher, params); if (!r.ok) throw new Error(r.error); return r.rows as any[] }

/** one-line facts about an entity (what it is) - fetched by id so it is index-backed */
export const entityInfo = (type: string, name: string) => cached(`info:${type}:${name}`, async () => {
  const l = await linkC(name, type); if (!l?.ids?.length) return null
  const rows = await cy(`MATCH (n) WHERE n.id IN $ids RETURN labels(n)[0] AS kind, n.id AS id, n.name AS name, coalesce(n.description, n.full_name, '') AS description,
    n.is_approved AS approved, n.maximum_clinical_trial_phase AS phase, n.black_box_warning AS bbw, n.type AS dtype LIMIT 5`, { ids: l.ids })
  const best = rows.find((r) => r.description) || rows[0]
  return best ? { ...best, ids: l.ids } : { ids: l.ids }
})

const EDGE_COLS = `startNode(r).id AS s, labels(startNode(r))[0] AS sl, startNode(r).name AS sn, endNode(r).id AS t, labels(endNode(r))[0] AS tl, endNode(r).name AS tn,
  type(r) AS type, r.relation AS relation, r.highest_clinical_trial_phase AS phase, r.sources_direct AS sources, r.evidence_score AS score`
/** every edge among a set of node ids (the induced subgraph) */
export const inducedEdges = (ids: string[]) => cy(`MATCH (a)-[r]->(b) WHERE a.id IN $ids AND b.id IN $ids AND a.id <> b.id RETURN ${EDGE_COLS} LIMIT 120`, { ids })
/** edges from anchor ids to nodes known only by name */
export const anchoredEdges = (ids: string[], names: string[]) =>
  cy(`MATCH (a)-[r]-(b) WHERE a.id IN $ids AND b.name IN $names AND a.id <> b.id RETURN ${EDGE_COLS} LIMIT 120`, { ids, names })
export const nodesById = (ids: string[]) => cy(`MATCH (n) WHERE n.id IN $ids RETURN n.id AS id, labels(n)[0] AS label, coalesce(n.name, n.id) AS name, coalesce(n.is_approved,false) AS approved LIMIT 60`, { ids })
