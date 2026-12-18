import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import CodeMirror from '@uiw/react-codemirror'
import { sql } from '@codemirror/lang-sql'
import { api, AuthError, checkToken, clearToken, getToken, linkC, setToken } from './api'
import GraphCanvas, { COLORS, GEdge, GNode, GraphApi } from './GraphCanvas'
import type { Graph3DApi, Layout3D, LabelMode } from './Graph3D'
// three.js and the force engine are ~700 kB that most sessions never open, so the 3D scene is fetched the
// first time somebody actually switches to it rather than on every page load.
const Graph3D = lazy(() => import('./Graph3D'))
import { Splitter, usePanes } from './Splitter'
import Candidates from './Candidates'
import Evidence from './Evidence'
import Answer from './Answer'
import Compare from './Compare'
import QueryBar from './QueryBar'
import PhysicsView from './PhysicsView'
import { Claim, ClaimRow, EntityProvider, Mention, RefChip, Ref, Rich, buildLexicon, refUrl } from './entities'
import { Trace, buildTrace, claimFromCandidate } from './trace'

type Focus = { kind: 'disease' | 'drug'; name: string; ids: string[] } | null
const fmt = (x: any, d = 2) => (x === null || x === undefined ? '—' : typeof x === 'number' ? x.toFixed(d) : String(x))

/** The access gate VERIFIES the key before letting the app render.
 *
 * It used to store whatever was typed and flip straight to the app; the first API call then 401'd and threw
 * the visitor back here with no message, so a wrong key and a broken server looked identical. Now the key is
 * checked against /api/auth-check and the failure is named. Keys arrive pasted out of chat apps, so
 * surrounding whitespace and quotes are trimmed before the check. */
function Gate({ onOk }: { onOk: () => void }) {
  const [t, setT] = useState('')
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const submit = useCallback(async () => {
    const key = t.trim().replace(/^["']|["']$/g, '')
    if (!key) { setErr('Enter the access key you were sent.'); return }
    setBusy(true); setErr('')
    const ok = await checkToken(key)
    setBusy(false)
    if (!ok) { setErr('That key was not accepted. Check for a missing or extra character, and that you copied all of it.'); return }
    setToken(key); onOk()
  }, [t, onOk])
  return <div className="gate"><h1>Therapeutic Workbench</h1><p>Every hypothesis, held to account.</p>
    <input type="password" aria-label="access key" placeholder="access key" autoComplete="off" spellCheck={false}
      autoCapitalize="none" autoCorrect="off" inputMode="text"
      value={t} disabled={busy} onChange={(e) => { setT(e.target.value); setErr('') }}
      onKeyDown={(e) => { if (e.key === 'Enter') submit() }} />
    <button className="primary" disabled={busy} onClick={submit}>{busy ? 'Checking…' : 'Enter'}</button>
    {err && <p className="gate-err" role="alert">{err}</p>}</div>
}

export default function App() {
  const [authed, setAuthed] = useState(!!getToken())
  // Three ways in, checked in order: auth is switched off; the link carries ?key=...; a key is already
  // stored. A key arriving on the URL is verified, kept, and then wiped from the address bar so it is not
  // left sitting in the tab title, bookmarks or the next screenshot.
  useEffect(() => { (async () => {
    try { const m = await (await fetch('/api/auth-mode')).json(); if (!m.required) { setAuthed(true); return } } catch {}
    const u = new URL(window.location.href)
    const k = (u.searchParams.get('key') || '').trim()
    if (k) {
      u.searchParams.delete('key')
      try { window.history.replaceState({}, '', u.pathname + (u.search === '?' ? '' : u.search) + u.hash) } catch {}
      if (await checkToken(k)) { setToken(k); setAuthed(true) }
    }
  })() }, [])
  const [mode, setMode] = useState<'ask' | 'cypher'>('ask')
  const [ent, setEnt] = useState('Alzheimer disease')
  const [entKind, setEntKind] = useState<'disease' | 'drug'>('disease')
  const [question, setQuestion] = useState("Which drugs could be repurposed for Alzheimer's disease?")
  const [cypher, setCypher] = useState("MATCH (d:Drug)-[r:DRUG_DISEASE {relation:'INDICATION'}]->(x:Disease)\nWHERE toLower(x.name) CONTAINS 'parkinson'\nRETURN d.name AS drug, x.name AS disease, r.highest_clinical_trial_phase AS phase\nORDER BY phase DESC LIMIT 25")
  const [params, setParams] = useState('{}')
  const [schema, setSchema] = useState<any>(null)
  const [summarizing, setSummarizing] = useState(false)
  const [busy, setBusy] = useState(''); const [err, setErr] = useState('')
  const [ask, setAsk] = useState<any>(null)
  const [focus, setFocus] = useState<Focus>(null)
  const [method, setMethod] = useState('blend'); const [cands, setCands] = useState<any>(null)
  const [sel, setSel] = useState<any>(null)
  const [nodes, setNodes] = useState<GNode[]>([]); const [edges, setEdges] = useState<GEdge[]>([])
  const [hl, setHl] = useState({ edgeIds: new Set<string>(), nodeIds: new Set<string>() })
  const [tab, setTab] = useState<'cand' | 'evidence' | 'compare' | 'edge' | 'trace' | 'model'>('cand')
  const [edgeInfo, setEdgeInfo] = useState<any>(null); const [nodeInfo, setNodeInfo] = useState<GNode | null>(null)
  const [model, setModel] = useState<any>(null)
  const [cyRes, setCyRes] = useState<any>(null)
  const [gapi, setGapi] = useState<GraphApi | null>(null)
  const [nsel, setNsel] = useState(0)
  const [orbit, setOrbit] = useState(false)
  const [bowlCam, setBowlCam] = useState<'rest' | 'open'>('rest')
  // The 2D canvas and the 3D scene draw the SAME nodes/edges state - switching renderer changes how the
  // graph is drawn, never what is in it.
  const [dims, setDims] = useState<'2d' | '3d'>(() => { try { return (localStorage.getItem('wb_dims') as any) || '2d' } catch { return '2d' } })
  const [g3, setG3] = useState<Graph3DApi | null>(null)
  const [lay3, setLay3] = useState<Layout3D>('shells')
  const [lbl3, setLbl3] = useState<LabelMode>('key')
  const [spin3, setSpin3] = useState(false)
  const [part3, setPart3] = useState(true)
  const [fog3, setFog3] = useState(true)
  const [hoverNode, setHoverNode] = useState<GNode | null>(null)
  // 'auto' follows the OS appearance live, the way a Mac app does; the stored choice is the user's, the
  // resolved one is what the tokens see.
  const [theme, setTheme] = useState<'auto' | 'dark' | 'light'>(() => {
    try { return (localStorage.getItem('wb_theme') as any) || 'auto' } catch { return 'auto' }
  })
  const [osDark, setOsDark] = useState(() => typeof matchMedia === 'undefined' || matchMedia('(prefers-color-scheme: dark)').matches)
  useEffect(() => {
    if (typeof matchMedia === 'undefined') return
    const mq = matchMedia('(prefers-color-scheme: dark)'); const f = () => setOsDark(mq.matches)
    mq.addEventListener('change', f); return () => mq.removeEventListener('change', f)
  }, [])
  const resolved: 'dark' | 'light' = theme === 'auto' ? (osDark ? 'dark' : 'light') : theme
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', resolved)
    try { localStorage.setItem('wb_theme', theme) } catch {}
    gapi?.restyle?.()                       // the graph reads its ink colours from the same tokens
    g3?.restyle?.()                         // 3D labels are baked textures: a theme switch must redraw them
  }, [theme, resolved, gapi, g3])
  const [panes, setPanes] = usePanes('wb_panes', [400, 440])
  const [view, setView] = useState<'answer' | 'workbench' | 'physics'>('answer')
  const [paths, setPaths] = useState<any>(null)
  const [trace, setTrace] = useState<Trace | null>(null)
  const [drawers, setDrawers] = useState({ answer: false, workbench: true })  // the narrative is already on the Answer page, so its drawer starts shut there
  const seq = useRef({ trace: 0, rank: 0 })

  const guard = async <T,>(label: string, f: () => Promise<T>): Promise<T | undefined> => {
    setBusy(label); setErr('')
    try { return await f() } catch (e: any) { if (e instanceof AuthError) { clearToken(); setAuthed(false) } else setErr(e.message?.slice(0, 400) || String(e)) } finally { setBusy('') }
  }
  useEffect(() => {
    const onUnauth = () => { clearToken(); setAuthed(false) }
    window.addEventListener('wb-unauthorized', onUnauth)
    return () => window.removeEventListener('wb-unauthorized', onUnauth)
  }, [])
  useEffect(() => { if (authed) { api.schema().then(setSchema).catch(() => {}); api.model().then(setModel).catch(() => {}) } }, [authed])
  useEffect(() => { try { const h = JSON.parse(localStorage.getItem('wb_hist') || '[]'); if (h[0]) setCypher(h[0]) } catch {} }, [])

  // Removing or hiding is a change to the DATA, not to one renderer's scene. Doing it inside Cytoscape
  // meant a node deleted in 2D reappeared the moment you switched to 3D; both views read this state.
  const removeIds = (ids: string[]) => {
    if (!ids.length) return
    const kill = new Set(ids)
    setNodes((p) => p.filter((n) => !kill.has(n.id)))
    setEdges((p) => p.filter((e) => !kill.has(e.id) && !kill.has(e.source) && !kill.has(e.target)))
    setNsel(0)
  }
  const selectedNow = () => (dims === '3d' ? g3?.selectedIds() || [] : gapi?.selectedIds() || [])
  useEffect(() => {
    const f = (e: Event) => removeIds((e as CustomEvent).detail as string[])
    window.addEventListener('wb-remove-nodes', f as any)
    return () => window.removeEventListener('wb-remove-nodes', f as any)
  }, [])
  useEffect(() => { try { localStorage.setItem('wb_dims', dims) } catch {} }, [dims])
  // Re-apply the 3D switches whenever the scene is built, so swapping renderer does not quietly reset the
  // reader's choices back to defaults.
  useEffect(() => { if (!g3) return; g3.layout(lay3); g3.labels(lbl3); g3.spin(spin3); g3.particles(part3); g3.fog(fog3) }, [g3])

  const merge = (g: { nodes: GNode[]; edges: GEdge[] }, replace = false) => {
    setNodes((p) => { const m = new Map((replace ? [] : p).map((n) => [n.id, n])); g.nodes.forEach((n) => m.set(n.id, n)); return [...m.values()] })
    setEdges((p) => { const m = new Map((replace ? [] : p).map((e) => [e.id, e])); g.edges.forEach((e) => m.set(e.id, e)); return [...m.values()] })
  }
  const loadFocus = async (kind: 'disease' | 'drug', name: string, _m?: string) => {
    const link = await api.link(name, kind === 'disease' ? 'Disease' : 'Drug'); if (!link.ids?.length) { setErr(`could not link "${name}"`); return }
    setFocus({ kind, name: link.name, ids: link.ids }); setSel(null); setPaths(null); setTrace(null); setHl({ edgeIds: new Set(), nodeIds: new Set() })
    const [c, g] = await Promise.all([api.candidates({ [kind]: link.name, k: 40 }), api.subgraph(link.ids.slice(0, 3), 14)])
    setCands(c); merge(g, true); setTab('cand')
  }
  const runAsk = (q?: string) => guard('Retrieving…', async () => {
    const qq = q ?? question; const r = await api.ask(qq, false); setAsk(r); setTab('evidence'); setView('answer')
    if (r.evidence?.length || r.entities?.length) { setSummarizing(true); api.summarize(qq, r.intent, r.entities || [], r.evidence || []).then((a) => setAsk((p: any) => p && p.question === r.question ? { ...p, answer: a.answer, warnings: [...(p.warnings || []), ...a.warnings] } : p)).catch(() => {}).finally(() => setSummarizing(false)) }
    const e = r.entities?.[0]
    if (e && (e.type === 'Disease' || e.type === 'Drug')) await loadFocus(e.type === 'Disease' ? 'disease' : 'drug', e.resolved)
    else if (e) { const l = await api.link(e.resolved, e.type); if (l.ids?.length) { setFocus(null); setCands(null); merge(await api.subgraph(l.ids.slice(0, 3), 14), true) } }
  })
  const runCypher = () => guard('Running…', async () => {
    let p = {}; try { p = JSON.parse(params || '{}') } catch { setErr('params must be JSON'); return }
    const r = await api.cypher(cypher, p); setCyRes(r); setTab('trace'); setView('workbench')   // the result table lives in the Workbench's Trace tab
    const h = [cypher, ...JSON.parse(localStorage.getItem('wb_hist') || '[]')].slice(0, 20); localStorage.setItem('wb_hist', JSON.stringify(h))
    if (!r.ok) setErr(r.error)
  })
  const plotCypher = () => guard('Plotting…', async () => {
    const ids = new Set<string>(); cyRes?.rows?.forEach((row: any) => Object.entries(row).forEach(([k, v]) => { if (/(^|_)id$/.test(k) && typeof v === 'string') ids.add(v) }))
    if (!ids.size) { setErr('no id columns (return n.id AS id) to plot'); return }
    merge(await api.subgraph([...ids].slice(0, 8), 10), true)
  })
  const pickCandidate = (c0: any) => guard('Explaining…', async () => {
    if (!focus) return
    let c = { ...c0, drug: c0.drug ?? focus.name, disease: c0.disease ?? focus.name }
    setSel(c); setTab('cand')
    if (!c.evidence) { try { const full = await api.pair(c.drug, c.disease); c = { ...c, ...full, drug: c.drug, disease: c.disease }; setSel(c) } catch {} }
    const ids: string[] = []
    const e = c.evidence || {}
    ;['genes', 'pathway', 'go_bp', 'similar_diseases_treated'].forEach((k) => (e[k] || []).slice(0, 4).forEach((x: any) => x.id && ids.push(x.id)))
    if (ids.length) { try { merge(await api.subgraph([...focus.ids.slice(0, 2), ...ids].slice(0, 10), 8)) } catch {} }
    try {   // light up the exact evidence behind this score
      const t = await buildTrace({ name: c.drug, type: 'Drug' }, [claimFromCandidate(c, c.disease)], { evidence: c.evidence })
      merge({ nodes: t.nodes, edges: t.edges }); setHl({ edgeIds: t.hlEdges, nodeIds: t.hlNodes }); setTrace(t)
    } catch {}
  })
  const onNode = (n: GNode) => { setNodeInfo(n); setEdgeInfo(null); setTab('edge') }
  const onEdge = (e: GEdge) => guard('Provenance…', async () => { if (e.id.endsWith('|ex')) { setEdgeInfo({ synthetic: true, e }); setTab('edge'); return } const r = await api.edge(e.source, e.target, e.type); setEdgeInfo({ ...r, e }); setNodeInfo(null); setTab('edge') })
  const onExpand = (id: string) => guard('Expanding…', async () => merge(await api.expand(id, undefined, 20)))

  const clearTrace = () => { setTrace(null); setHl({ edgeIds: new Set(), nodeIds: new Set() }) }
  /** rank candidates for a drug/disease without touching the graph (used after a trace click) */
  const rankFor = async (kind: 'disease' | 'drug', name: string, select?: string) => {
    const my = ++seq.current.rank; setCands({ loading: true })
    try {
      const link = await linkC(name, kind === 'disease' ? 'Disease' : 'Drug'); if (!link?.ids?.length) { setCands(null); return }
      const c = await api.candidates({ [kind]: link.name, k: 40 })
      if (my !== seq.current.rank) return
      setCands(c); setFocus({ kind, name: link.name, ids: link.ids })
      if (select) {
        const key = kind === 'disease' ? 'drug' : 'disease'
        let hit = (c.candidates || []).find((x: any) => String(x[key]).toLowerCase() === select.toLowerCase())
        if (!hit) { try { const full = await (kind === 'disease' ? api.pair(select, link.name) : api.pair(link.name, select)); hit = { ...full } } catch {} }
        if (hit && my === seq.current.rank) { setSel({ ...hit, drug: hit.drug ?? (kind === 'drug' ? link.name : select), disease: hit.disease ?? (kind === 'disease' ? link.name : select) }); setTab('cand') }
      }
    } catch (e: any) { if (my === seq.current.rank) { setCands(null); setErr(String(e.message || e).slice(0, 300)) } }
  }
  /** an entity was clicked in the answer: go to the workbench, load it, and light up exactly what the claim came from */
  const openTrace = async (ref: Ref, claims: Claim[]) => {
    const my = ++seq.current.trace
    setView('workbench'); setBusy('Tracing…'); setErr('')
    try {
      const t = await buildTrace(ref, claims)
      if (my !== seq.current.trace) return
      merge({ nodes: t.ctxNodes, edges: t.ctxEdges }, true); merge({ nodes: t.nodes, edges: t.edges })
      setHl({ edgeIds: t.hlEdges, nodeIds: t.hlNodes }); setTrace(t); setNodeInfo(null); setEdgeInfo(null)
      const hyp = t.kind === 'hypothesis' ? claims[0].hyp : null
      if (hyp?.disease && hyp.drug) { setTab('cand'); if (ask?.intent === 'repurpose_for_drug') rankFor('drug', hyp.drug, hyp.disease); else rankFor('disease', hyp.disease, hyp.drug) }
      else {
        if (t.probe) { try { const r = await api.edge(t.probe.src, t.probe.dst, t.probe.type); if (my === seq.current.trace) setEdgeInfo({ ...r, e: t.edges[0] }) } catch {} }
        else setNodeInfo(t.nodes.find((n) => t.focusIds.includes(n.id)) || t.nodes[0] || null)
        setTab('edge')
        if (ref.type === 'Disease' || ref.type === 'Drug') rankFor(ref.type === 'Disease' ? 'disease' : 'drug', ref.name)
      }
    } catch (e: any) { setErr(String(e.message || e).slice(0, 300)) } finally { setBusy('') }
  }
  const openRef = useRef(openTrace); openRef.current = openTrace
  const onOpen = useCallback((r: Ref, c: Claim[]) => { openRef.current(r, c) }, [])
  const lex = useMemo(() => buildLexicon(ask), [ask])
  const citeEv = (n: number) => { setTab('evidence'); requestAnimationFrame(() => document.getElementById(`ev${n}`)?.scrollIntoView({ block: 'center' })) }
  const focusNode = (id: string, name: string) => guard('Expanding…', async () => {
    merge(await api.expand(id, undefined, 20)); setTrace(null); setHl({ edgeIds: new Set(), nodeIds: new Set([id]) }); setNodeInfo({ id, name, label: '' } as any)
  })

  const answerHtml = useMemo(() => (ask?.answer || '').split(/(\[\d+(?:,\s*\d+)*\]|\*\*[^*\n]+\*\*)/g), [ask])
  if (!authed) return <Gate onOk={() => setAuthed(true)} />
  const warn = ask?.warnings || []
  const drawer = view === 'physics' ? false : drawers[view]

  const editor = mode === 'cypher' ? <div className="editor">
    <CodeMirror value={cypher} height="130px" theme={resolved} extensions={[sql()]} onChange={setCypher} />
    <div className="editor-side"><label>params (JSON)</label><textarea value={params} onChange={(e) => setParams(e.target.value)} />
      <small>Read-only: writes/admin rejected · labels & rel-types whitelisted · LIMIT enforced · 30 s timeout</small></div>
  </div> : null
  // Ranking shows its result in the Workbench, so ranking from the Answer page takes you there.
  const onRank = () => guard('Ranking…', async () => { await loadFocus(entKind, ent); if (view === 'answer') setView('workbench') })
  const onTemplate = (intent: string) => {
    const t = schema?.templates.find((x: any) => x.intent === intent)
    if (t) { setCypher(t.cypher.replace(/\s+/g, ' ')); setParams('{"ids": ["CHEMBL941"], "rels": ["INHIBITOR","TARGET"], "limit": 25}') }
  }
  const qprops = {
    mode, setMode, question, setQuestion, onAsk: () => runAsk(), ent, setEnt, entKind, setEntKind, onRank,
    templates: schema?.templates || [], onTemplate, onRunCypher: runCypher, onPlot: plotCypher, busy, editor,
  }
  // Before anything has been asked, the query is the page (hero, rendered by Answer). After that it is a normal
  // field at the top of the content area, outside the scrolling region.
  const heroed = view === 'answer' && !ask

  return <EntityProvider model={model} onOpen={onOpen}><div className="app">
    <header>
      <div className="brand"><span className="mark" aria-hidden="true" />Therapeutic<b>Workbench</b><span className="sub">Evidence · Verification · Uncertainty</span></div>
      <div className="tabs view seg" role="group" aria-label="view">
        <button className={view === 'answer' ? 'on' : ''} aria-pressed={view === 'answer'} onClick={() => setView('answer')}>Answer</button>
        <button className={view === 'workbench' ? 'on' : ''} aria-pressed={view === 'workbench'} onClick={() => setView('workbench')}>Workbench</button>
        <button className={view === 'physics' ? 'on' : ''} aria-pressed={view === 'physics'} onClick={() => setView('physics')}>Physics</button></div>
      <div className="themesw" role="group" aria-label="colour theme">
        {(['auto', 'light', 'dark'] as const).map((t) => (
          <button key={t} className={theme === t ? 'on' : ''} aria-pressed={theme === t} onClick={() => setTheme(t)}
                  title={{ auto: 'follow the system appearance', light: 'warm paper, Goodfire palette', dark: 'graphite workbench' }[t]}>
            {{ auto: 'Auto', light: 'Light', dark: 'Dark' }[t]}</button>))}
      </div>
    </header>
    {!heroed && <QueryBar variant="strip" {...qprops} />}
    {err && <div className="err" onClick={() => setErr('')}>{err}</div>}
    {view === 'answer' ? <main className="single"><Answer res={ask} summarizing={summarizing} lex={lex}
      composer={<QueryBar variant="hero" {...qprops} />}
      onExample={(q) => { setMode('ask'); setQuestion(q); runAsk(q) }} /></main> :
    view === 'physics' ? <main className="single"><PhysicsView cands={cands} /></main> :
    <main style={{ gridTemplateColumns: `${panes[0]}px 6px 1fr 6px ${panes[1]}px` }}>
      <section className="col candidates">
        <div className="col-h"><h3>Candidates {focus && <small>{focus.kind === 'disease' ? 'drugs for ' : 'new indications for '}<b>{focus.name}</b></small>}</h3></div>
        <Candidates data={cands} sel={sel} onPick={pickCandidate} />
      </section>
      <Splitter onDrag={(dx) => setPanes(([a, b]) => [Math.max(280, Math.min(760, a + dx)), b])} onReset={() => setPanes(([, b]) => [400, b])} />
      <section className="col center">
        <div className="col-h"><h3>Knowledge subgraph <small>{nodes.length} nodes · {edges.length} edges<span className="hint"> · drag to move · double-click to expand · right-click to remove</span></small></h3>
          <div className="gtools">
            {/* The renderer, not a layout: 2D is Cytoscape drawing flat ink, 3D is a WebGL scene with a real
                camera and a depth buffer. Both draw the same nodes and edges. */}
            <div className="seg dimsw" role="group" aria-label="renderer">
              <button className={dims === '2d' ? 'on' : ''} aria-pressed={dims === '2d'} onClick={() => setDims('2d')}
                      title="flat ink canvas — fastest, best for reading many labels at once">2D</button>
              <button className={dims === '3d' ? 'on' : ''} aria-pressed={dims === '3d'} onClick={() => setDims('3d')}
                      title="WebGL scene — orbit, pan and dolly a real camera; depth, occlusion and fog are real">3D</button>
            </div>
            <span className="vr" />
            {dims === '2d' ? <>
            <button className="ghost" onClick={() => { gapi?.bowl(bowlCam); }} title="concentric tiers on a tilted plane — the same network seen in depth">Bowl</button>
            <button className="ghost" onClick={() => { const n = bowlCam === 'rest' ? 'open' : 'rest'; setBowlCam(n); gapi?.bowl(n) }} title="swing the camera to the other angle">Angle</button>
            <button className="ghost" onClick={() => gapi?.spin(-0.35)} title="rotate left">↺</button>
            <button className="ghost" onClick={() => gapi?.spin(0.35)} title="rotate right">↻</button>
            <button className={'ghost' + (orbit ? ' on' : '')} aria-pressed={orbit}
                    onClick={() => { const n = !orbit; setOrbit(n); gapi?.orbit(n) }}
                    title={orbit ? 'drag to turn the bowl is ON; click to go back to panning'
                                 : 'drag to turn the projected bowl instead of panning (for real depth use 3D)'}>Turn</button>
            <span className="vr" />
            <button className="ghost" onClick={() => gapi?.layout('flow')} title="layered left-to-right along the mechanism: drug → gene → pathway → phenotype → disease">Flow</button>
            <button className="ghost" onClick={() => gapi?.layout('fcose')} title="force layout (pinned nodes stay put)">Spread</button>
            <button className="ghost" onClick={() => gapi?.layout('concentric')} title="concentric layout">Radial</button>
            </> : <>
            <select value={lay3} onChange={(e) => { const v = e.target.value as Layout3D; setLay3(v); g3?.layout(v) }}
                    title="how the nodes are arranged in space">
              <option value="shells">Shells</option>
              <option value="mechanism">Mechanism</option>
              <option value="force">Force</option>
            </select>
            <select value={lbl3} onChange={(e) => { const v = e.target.value as LabelMode; setLbl3(v); g3?.labels(v) }}
                    title="how many names to draw">
              <option value="key">Labels: key</option>
              <option value="all">Labels: all</option>
              <option value="none">Labels: none</option>
            </select>
            <button className={'ghost' + (spin3 ? ' on' : '')} aria-pressed={spin3}
                    onClick={() => { const n = !spin3; setSpin3(n); g3?.spin(n) }} title="turn the camera slowly around the graph">Spin</button>
            <button className={'ghost' + (part3 ? ' on' : '')} aria-pressed={part3}
                    onClick={() => { const n = !part3; setPart3(n); g3?.particles(n) }} title="animate particles along the traced edges, in the direction the claim runs">Flow</button>
            <button className={'ghost' + (fog3 ? ' on' : '')} aria-pressed={fog3}
                    onClick={() => { const n = !fog3; setFog3(n); g3?.fog(n) }} title="fade distant nodes into the background so depth reads at a glance">Depth</button>
            <button className="ghost" onClick={() => g3?.home()} title="put the camera back where it started">Home</button>
            <button className="ghost" disabled={!nsel} onClick={() => g3?.focusSelected()} title="fly to the selection">Focus</button>
            </>}
            <span className="vr" />
            <button className="ghost" onClick={() => (dims === '3d' ? g3?.fit() : gapi?.fit())}>Fit</button>
            <button className="ghost" disabled={!nsel} onClick={() => (dims === '3d' ? g3?.pinSelected() : gapi?.pinSelected())} title="keep selected nodes in place">Pin{nsel ? ` (${nsel})` : ''}</button>
            <button className="ghost" onClick={() => { dims === '3d' ? g3?.unpinAll() : gapi?.unpinAll() }}>Unpin all</button>
            <button className="ghost" disabled={!nsel} onClick={() => removeIds(selectedNow())} title="remove selected (Delete key works too)">Remove</button>
            <select onChange={(e) => { if (e.target.value) { removeIds(nodes.filter((n) => n.label === e.target.value).map((n) => n.id)); e.target.value = '' } }} title="hide a node type">
              <option value="">Hide type…</option>{Object.keys(COLORS).map((k) => <option key={k} value={k}>{k}</option>)}</select>
            <button className="ghost" onClick={() => (dims === '3d' ? g3?.png() : gapi?.png())}>PNG</button>
            <button className="ghost" onClick={() => { setNodes([]); setEdges([]); setHl({ edgeIds: new Set(), nodeIds: new Set() }) }}>Clear</button>
          </div></div>
        <div className="cywrap">
          {dims === '2d'
            ? <GraphCanvas nodes={nodes} edges={edges} highlight={hl} focusIds={trace?.focusIds?.length ? trace.focusIds : focus?.ids || []} onNode={onNode} onEdge={onEdge} onExpand={onExpand} onApi={setGapi} onSelect={setNsel} onHover={setHoverNode} />
            : <Suspense fallback={<div className="cy-empty"><p>Loading the 3D scene…</p></div>}><Graph3D nodes={nodes} edges={edges} highlight={hl} focusIds={trace?.focusIds?.length ? trace.focusIds : focus?.ids || []} onNode={onNode} onEdge={onEdge} onExpand={onExpand} onApi={setG3} onSelect={setNsel} onHover={setHoverNode} onBackground={clearTrace} /></Suspense>}
        {nsel > 0 && <div className="selhint"><b>{nsel}</b> selected · {dims === '3d' ? 'shift-click to add · Delete to remove' : 'shift-drag to box-select · shift-click to add · drag canvas to pan'}</div>}
        {nsel === 0 && hoverNode && <div className="selhint"><b>{hoverNode.name}</b> · {hoverNode.label} · click to trace · double-click to expand{dims === '3d' ? ' · right-click to fly to it' : ''}</div>}
        {dims === '3d' && !!nodes.length && <div className="g3hint" aria-hidden="true">
          <span><b>drag</b> orbit</span><span><b>right-drag</b> or <b>shift-drag</b> pan</span><span><b>wheel</b> zoom</span>
          <span><b>drag a node</b> move &amp; pin</span><span><b>arrows</b> pan</span></div>}
          {trace && <TraceBar t={trace} onClear={clearTrace} onFit={() => (dims === '3d' ? g3?.fitTrace() : gapi?.fitTrace())} />}
          {!nodes.length && <div className="cy-empty"><p>Nothing on the canvas yet.</p><span>Click an entity in an answer, or rank a disease, to draw its neighbourhood.</span></div>}
        </div>
        <div className="legend">{Object.entries(COLORS).slice(0, 6).map(([k, v]) => <span key={k}><i style={{ background: v }} />{k}</span>)}<span><i className="ring" />approved drug</span><span><i className="pink" />traced claim</span></div>
        {paths && <div className="paths"><b>Mechanistic paths</b> {paths.drug} → {paths.disease}: {paths.paths.slice(0, 4).map((p: any, i: number) => <span key={i} className="chip">{p.nodes.map((n: any) => n.name).join(' → ')} <em>{fmt(p.weight)}</em></span>)}</div>}
      </section>
      <Splitter onDrag={(dx) => setPanes(([a, b]) => [a, Math.max(300, Math.min(860, b - dx))])} onReset={() => setPanes(([a]) => [a, 440])} />
      <section className="col right">
        <div className="tabs t2">{(['cand', 'evidence', 'compare', 'edge', 'trace', 'model'] as const).map((t) => <button key={t} className={tab === t ? 'on' : ''} aria-pressed={tab === t} onClick={() => setTab(t)}>{{ cand: 'Why', evidence: 'Retrieved', compare: 'Compare', edge: 'Provenance', trace: 'Trace', model: 'Model' }[t]}</button>)}</div>
        <div className="panel">
          {tab === 'cand' && <Evidence c={sel} disease={sel?.disease} onNode={focusNode} />}
          {tab === 'compare' && <Compare disease={cands?.disease}
            drugs={[...(sel?.drug ? [sel.drug] : []), ...((cands?.candidates || []).map((c: any) => c.drug).filter((n: string) => n && n !== sel?.drug))].slice(0, 10)} />}
          {tab === 'evidence' && <>{!ask && <p className="muted">Ask a question to see numbered evidence.</p>}
            {lex.claims.map((c, i) => <div key={c.id} id={`ev${i + 1}`} className="ev"><b className="evn">{i + 1}</b><ClaimRow claim={c} lex={lex} /></div>)}
            {ask && !ask.evidence?.length && <p className="muted">No records found in OptimusKG (absence in the graph ≠ absence in reality).</p>}</>}
          {tab === 'edge' && <>{nodeInfo && <div className="prov"><h4>{nodeInfo.label ? <Mention plain name={nodeInfo.name} type={nodeInfo.label} claims={[]} /> : nodeInfo.name}</h4><p className="muted">{nodeInfo.label} · {nodeInfo.id}</p><button onClick={() => onExpand(nodeInfo.id)}>Fetch neighbours</button></div>}
            {edgeInfo?.synthetic && <p className="muted">Model/mechanism path edge ({edgeInfo.e.type}). Click a real KG edge in the graph for source-level provenance.</p>}
            {edgeInfo?.records?.map((r: any, i: number) => <div key={i} className="prov">
              <h4><Mention name={r.source} type={r.source_label} claims={[]} /> <span className="rel"><span>{String(r.relation || r.type).replace(/_/g, ' ').toLowerCase()}</span><i>→</i></span> <Mention name={r.target} type={r.target_label} claims={[]} /></h4>
              <dl>{[['Direct sources', r.sources_direct], ['Indirect sources', r.sources_indirect], ['Per-source assertions', r.assertions], ['References', r.reference_ids || r.references],
                ['Clinical phase', r.phase], ['Evidence score', r.evidence_score], ['Evidence count', r.evidence_count], ['PMIDs', r.pmids], ['Mechanism', r.moa], ['Interaction', r.interaction], ['Source conflict', r.conflict]]
                .filter(([, v]) => v !== null && v !== undefined && !(Array.isArray(v) && !v.length)).map(([k, v]: any) => <div key={k}><dt>{k}</dt><dd>{Array.isArray(v) ? v.slice(0, 12).map((x: string, j: number) => refUrl(String(x)) ? <RefChip key={j} id={String(x)} /> : <span key={j} className="chip">{x}</span>) : String(v)}</dd></div>)}</dl></div>)}
            {edgeInfo && !edgeInfo.synthetic && <><h5>Fetched with</h5><pre>{edgeInfo.cypher}</pre><pre>{JSON.stringify(edgeInfo.params)}</pre></>}
            {!nodeInfo && !edgeInfo && <p className="muted">Click a node or an edge in the graph to see its provenance.</p>}</>}
          {tab === 'trace' && <>
            {cyRes && <div className="trace"><h4>Cypher result</h4>{cyRes.ok ? <><p className="muted">{cyRes.n} rows · {cyRes.ms} ms</p>
              <div className="table-wrap"><table><thead><tr>{cyRes.columns.map((c: string) => <th key={c}>{c}</th>)}</tr></thead><tbody>{cyRes.rows.slice(0, 100).map((r: any, i: number) => <tr key={i}>{cyRes.columns.map((c: string) => <td key={c}>{typeof r[c] === 'object' ? JSON.stringify(r[c]) : String(r[c])}</td>)}</tr>)}</tbody></table></div></> : <p className="err">{cyRes.error}</p>}</div>}
            {ask && <div className="trace"><h4>Question → graph</h4>
              <p><b>Intent</b> {ask.intent} <span className="muted">· route {ask.route} · {ask.rows} rows</span></p>
              <h5>Entity linking</h5>{ask.entities?.map((e: any, i: number) => <div key={i} className="ent"><b>“{e.mention}”</b> → {e.resolved} <span className="pill">{e.type}</span> <span className="muted">score {e.score} · {e.how} · {e.n_ids} ids</span>
                {e.alternatives?.length > 0 && <div className="muted">alternatives: {e.alternatives.join(', ')}</div>}</div>)}
              <h5>Cypher</h5><pre>{ask.cypher}</pre><pre>{JSON.stringify(ask.params)}</pre>
              {mode === 'ask' && ask.cypher && <button className="ghost" onClick={() => { setCypher(ask.cypher); setMode('cypher') }}>Edit &amp; re-run in Cypher mode</button>}
              <h5>Timings (s)</h5><pre>{JSON.stringify(ask.timings)}</pre>
              {warn.length > 0 && <><h5>Checks / warnings</h5>{warn.map((w: string, i: number) => <div key={i} className="warn">{w}</div>)}</>}</div>}
            {!ask && !cyRes && <p className="muted">Run a question or a Cypher query to see the retrieval trace.</p>}</>}
          {tab === 'model' && <div>{model?.caveat && <p className="caveat">{model.caveat}</p>}
            {[['composite', 'Composite — ordinary disease split'], ['composite_zeroshot', 'Composite — ZERO-SHOT (model never saw these diseases\u2019 drugs)']].map(([key, title]: any) => {
              const r = model?.[key]; if (!r) return null
              return <div key={key} className="run"><h4>{title}</h4><CalStrip r={r} />
                <p className="muted">{r.n_diseases?.train} train / {r.n_diseases?.cal} calibration / {r.n_diseases?.test} test diseases · ranking all {r.n_drugs} drugs · base rate 1 in {Math.round(1 / r.base_rate)}</p>
                <table><thead><tr><th>method</th><th>AUPRC</th><th>R@50</th><th>R@100</th><th>med. rank</th></tr></thead><tbody>
                  {Object.entries(r.ranking || {}).sort((a: any, b: any) => b[1].AUPRC - a[1].AUPRC).map(([m, v]: any) => <tr key={m} className={m === 'composite' ? 'sel' : ''}>
                    <td>{m}</td><td>{v.AUPRC.toFixed(4)}</td><td>{v['Recall@50'].toFixed(3)}</td><td>{v['Recall@100'].toFixed(3)}</td><td>{v.median_rank.toFixed(0)}</td></tr>)}
                </tbody></table>
                <h5>Calibration</h5><p className="muted">ECE {r.ece_raw?.toFixed(4)} → <b>{r.ece_calibrated?.toFixed(5)}</b> after isotonic · Brier {r.brier?.toFixed(5)}</p>
                <table><thead><tr><th>predicted</th><th>observed</th><th>n</th></tr></thead><tbody>
                  {(r.reliability || []).map((x: any, i: number) => <tr key={i}><td>{(x.predicted * 100).toFixed(3)}%</td><td>{(x.observed * 100).toFixed(3)}%</td><td>{x.n}</td></tr>)}</tbody></table>
                <h5>Conformal coverage (measured on held-out diseases)</h5>
                <table><thead><tr><th>alpha</th><th>target</th><th>observed</th><th>median set</th></tr></thead><tbody>
                  {Object.entries(r.conformal_coverage || {}).map(([al, cov]: any) => <tr key={al}><td>{al}</td><td>{(1 - parseFloat(al)).toFixed(2)}</td><td className={cov < 1 - parseFloat(al) - 0.02 ? 'under' : ''}>{cov.toFixed(3)}</td><td>{Math.round(r.conformal_set_size?.[al] ?? 0)}</td></tr>)}</tbody></table>
                <p className="muted">Coverage runs 1–10 points below nominal: disease difficulty is not perfectly exchangeable even after within-disease normalisation. Use the measured column, not the target.</p>
                <h5>Channel weights</h5><div className="bars">{Object.entries(r.weights || {}).sort((a: any, b: any) => Math.abs(b[1]) - Math.abs(a[1])).map(([k, v]: any) => <div key={k} className="crow"><span className="cname">{k}</span><div className="ctrack"><i className={v < 0 ? 'neg' : ''} style={{ width: `${Math.min(100, Math.abs(v) * 55)}%` }} /></div><em>{v.toFixed(2)}</em></div>)}</div>
                <h5>Decision policy</h5><p className="muted">utility/pair {r.policy_utility?.toFixed(4)} vs best fixed threshold {r.fixed_threshold_utility?.toFixed(4)} · reward ratio {r.reward_ratio ?? 200}:1 (one confirmed repurposing vs one wasted follow-up)</p>
              </div>})}
            <h4>TxGNN link-prediction runs</h4>
            {model?.runs?.map((r: any) => <div key={r.run} className="run"><h5>{r.run} <span className="pill">{r.mode}</span></h5>
              <p className="muted">train {r.n_train} · test {r.n_test}{r.n_test_diseases ? ` · ${r.n_test_diseases} test diseases` : ''}</p>
              {r.txgnn && <table><thead><tr><th>method</th><th>AUPRC</th><th>AUROC</th><th>R@100</th><th>MRR</th></tr></thead><tbody>
                {['txgnn', 'popularity', 'target_overlap', 'random'].map((k) => <tr key={k} className={k === 'txgnn' ? 'sel' : ''}><td>{k}</td><td>{r[k]?.AUPRC_per_disease?.toFixed(4)}</td><td>{r[k]?.AUROC_per_disease?.toFixed(3)}</td><td>{r[k]?.['Recall@100']?.toFixed(3)}</td><td>{r[k]?.MRR?.toFixed(4)}</td></tr>)}</tbody></table>}</div>)}
          </div>}
        </div>
      </section>
    </main>}
    {view !== 'physics' && <footer className={'drawer' + (drawer ? '' : ' shut')}>
      <button className="drawer-h" aria-expanded={drawer} onClick={() => setDrawers((d) => ({ ...d, [view]: !d[view] }))}><i className="chev" aria-hidden="true" />LLM summary <span className="muted">TxGemma-9B, grounded in the evidence</span>
        {summarizing && ask?.answer !== undefined && <span className="busy"> · updating…</span>}</button>
      {drawer && <div className="ans">{ask?.answer ? <Rich text={ask.answer} lex={lex} onCite={citeEv} /> : <span className="muted">{summarizing ? 'Writing summary with TxGemma… (results are already shown above)' : 'Run an Ask query for a summary.'}</span>}</div>}
    </footer>}
  </div></EntityProvider>
}

function TraceBar({ t, onClear, onFit }: { t: Trace; onClear: () => void; onFit: () => void }) {
  const claim = t.claims[0]
  const [open, setOpen] = useState(t.nSteps <= 3)
  useEffect(() => { setOpen(t.nSteps <= 3) }, [t])
  return <div className="tracebar" role="region" aria-label="highlighted trace">
    <div className="tb-h"><span className="tb-k"><i />Trace</span><b>{t.title}</b>
      <button className="ghost icon" onClick={onFit} aria-label="re-centre on trace" title="Re-centre on the trace"><svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><circle cx="8" cy="8" r="3.2" fill="none" stroke="currentColor" strokeWidth="1.4" /><path d="M8 1.5v3M8 11.5v3M1.5 8h3M11.5 8h3" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" /></svg></button>
      <button className="ghost icon" onClick={onClear} aria-label="clear highlight" title="Clear highlight"><svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true"><path d="M3.5 3.5l9 9M12.5 3.5l-9 9" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" /></svg></button></div>
    {t.nSteps > 3 && <button className="ghost sm tb-toggle" aria-expanded={open} onClick={() => setOpen((o) => !o)}>{open ? 'Hide' : 'Show'} {t.nSteps} highlighted edges</button>}
    {t.nSteps > 0 ? (open || t.nSteps <= 3) && <div className="tb-steps">{t.steps.slice(0, 5).map((s, i) => <div key={i} className="tb-step">
      <Mention plain name={s.a.name} type={s.a.type} claims={t.claims} />
      <span className="rel"><span>{String(s.rel || '').replace(/_/g, ' ').toLowerCase()}</span><i>→</i></span>
      <Mention plain name={s.b.name} type={s.b.type} claims={t.claims} />
      {s.phase != null && <span className="pillm">phase {s.phase}</span>}
      {(s.sources || []).slice(0, 2).map((x) => <span key={x} className="srcchip">{x.replace(/_/g, ' ').toLowerCase()}</span>)}
    </div>)}
      {t.nSteps > 5 && <div className="muted">+ {t.nSteps - 5} more highlighted in the graph</div>}</div>
      : <p className="tb-none">{t.kind === 'node' ? 'Showing this entity and its nearest neighbours.' : 'This claim names entities that have no direct edge between them in the graph. It may come from a trial registry or a model rather than a curated link.'}</p>}
    {t.summary && <div className="tb-meta">{t.summary} on the path</div>}
    {t.missing.length > 0 && <div className="tb-meta warnish">No edge drawn for: {t.missing.slice(0, 4).join(', ')}{t.missing.length > 4 ? '…' : ''}</div>}
    {claim?.refs?.length ? <div className="tb-refs">{claim.refs.slice(0, 4).map((r) => <RefChip key={r} id={r} />)}</div> : null}
  </div>
}

/**
 * Calibration at a glance: four stat tiles and one status bar per conformal level, the pattern of an ops
 * dashboard applied to the claim we actually make. A tile is only green when the number earns it - coverage
 * below its nominal target is shown in amber with the shortfall, never rounded up.
 */
function CalStrip({ r }: { r: any }) {
  const rk = r.ranking || {}, comp = rk.composite, prior = rk.degree_prior
  if (!comp) return null
  const lift = prior?.AUPRC ? comp.AUPRC / prior.AUPRC : null
  const cov = Object.entries(r.conformal_coverage || {}).map(([a, v]: any) => ({ a: parseFloat(a), target: 1 - parseFloat(a), v: v as number }))
    .sort((x, y) => x.a - y.a)
  const tiles = [
    { k: 'Mean AP', v: comp.AUPRC.toFixed(3), sub: lift ? `${lift.toFixed(1)}× degree prior` : '', tone: 'ok' },
    { k: 'Recall@50', v: comp['Recall@50'].toFixed(3), sub: `median rank ${comp.median_rank.toFixed(0)} of ${r.n_drugs}`, tone: 'neutral' },
    { k: 'ECE', v: r.ece_calibrated?.toFixed(5), sub: `from ${r.ece_raw?.toFixed(3)} raw`, tone: 'ok' },
    { k: 'Base rate', v: `1 in ${Math.round(1 / r.base_rate)}`, sub: 'chance level for AP', tone: 'neutral' },
  ]
  return <div className="calstrip">
    <div className="kpis">{tiles.map((t) => <div key={t.k} className={'kpi ' + t.tone}><span className="kpi-k">{t.k}</span>
      <b className="kpi-v">{t.v}</b><span className="kpi-s">{t.sub}</span></div>)}</div>
    {cov.length > 0 && <div className="covbars" aria-label="conformal coverage against target">
      {cov.map((c) => { const short = c.target - c.v, under = short > 0.02
        return <div key={c.a} className="covrow">
          <span className="cov-k">{Math.round(c.target * 100)}% target</span>
          <div className="cov-track"><i className={under ? 'under' : ''} style={{ width: `${c.v * 100}%` }} />
            <em style={{ left: `${c.target * 100}%` }} title="nominal target" /></div>
          <span className={'cov-v' + (under ? ' under' : '')}>{(c.v * 100).toFixed(1)}%{under ? ` (−${(short * 100).toFixed(1)})` : ''}</span>
        </div> })}
      <p className="cov-note">Bars are measured coverage on held-out diseases; the tick is the nominal target. Amber means anti-conservative.</p>
    </div>}
  </div>
}
