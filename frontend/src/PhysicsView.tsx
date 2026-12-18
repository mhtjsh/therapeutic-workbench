import { useEffect, useMemo, useState } from 'react'
import { api, cached } from './api'
import { Admet, ToolCard } from './Evidence'
import { Meter } from './entities'
import { Molecule } from './Molecule'

/**
 * The stage AFTER retrieval and ranking.
 *
 * The ranker has already produced a calibrated probability for each candidate from the graph. This view takes
 * the top k of them and asks the question the graph cannot answer: as a physical object, is this molecule
 * capable of doing the job? No graph evidence and no reference ranking goes into any number shown here.
 *
 * Three rules this page keeps, because the project depends on them:
 *   - `limits` is always rendered. Every tool ships with what it cannot see.
 *   - Disagreement between tools is surfaced, never averaged away. A CONFLICT is the loudest thing in a row.
 *   - "Cannot be scored" is a statement, not a blank and not a zero. A biologic has no SMILES; the reason is
 *     printed where the number would be.
 */

type St = { s: 'idle' | 'load' | 'ok' | 'err'; d?: any; e?: string }

/** Fetch-through-the-promise-cache, keyed. A null key is idle. Stale responses are dropped, not shown. */
function useFetch(key: string | null, f: () => Promise<any>): St {
  const [st, setSt] = useState<St>({ s: 'idle' })
  useEffect(() => {
    if (!key) { setSt({ s: 'idle' }); return }
    let live = true
    setSt({ s: 'load' })
    cached(key, f)
      .then((d) => live && setSt({ s: 'ok', d }))
      .catch((e: any) => live && setSt({ s: 'err', e: String(e?.message || e).slice(0, 200) }))
    return () => { live = false }
  }, [key])
  return st
}

const K_OPTIONS = [5, 10, 20, 40]
const AXES: [string, string][] = [['absorption', 'A'], ['distribution', 'D'], ['metabolism', 'M'], ['excretion', 'E'], ['toxicity', 'T']]
/** the nine tools, offline first and the two that need the network last */
const TOOL_ORDER = ['descriptors', 'ionization', 'chemotype', 'property_envelope', 'toxicophore', 'herg', 'clearance', 'measured_affinity', 'structure']
/** mirrors physics.NON_VOTING: an elimination route is not a quality judgement, so it never colours anything */
const NON_VOTING = new Set(['clearance'])
const tone = (s: number) => (s >= 0.6 ? 'ok' : s >= 0.35 ? 'mid' : 'bad')   // same cut-offs as the PhysChip in the Workbench
const isConflict = (a?: string) => /conflict/i.test(a || '')
const isPartly = (a?: string) => /partly/i.test(a || '')
const pct = (x: any, d = 1) => (typeof x === 'number' ? (x * 100).toFixed(d) : '—')
const num = (x: any, d = 2) => (typeof x === 'number' ? x.toFixed(d) : '—')

function Agreement({ a }: { a?: string }) {
  if (!a) return <span className="muted">—</span>
  if (isConflict(a)) return <span className="agr conf" title={a}>CONFLICT</span>
  if (isPartly(a)) return <span className="agr part" title={a}>partly disagree</span>
  return <span className="agr ok" title={a}>agree</span>
}

/** Five letters, one per ADMET axis. Colour is the lowest score among the tools that VOTE on that axis; an axis
 *  with only a route (excretion) or nothing computed is left neutral rather than made to look fine or bad. */
function AdmetChips({ p }: { p: any }) {
  return <span className="ax-row" aria-label="ADMET summary">{AXES.map(([axis, letter]) => {
    const tools = Object.entries<string>(p.admet?.[axis] || {})
    const scores = tools.filter(([k]) => !NON_VOTING.has(k)).map(([k]) => p.tools?.[k]?.score).filter((x: any) => typeof x === 'number')
    const cls = !tools.length ? 'none' : scores.length ? tone(Math.min(...scores)) : ''
    const tip = tools.length ? `${axis}\n` + tools.map(([k, v]) => `${k}: ${v}`).join('\n') : `${axis}: nothing computed`
    return <span key={axis} className={'ax ' + cls} title={tip} aria-label={tip.replace(/\n/g, '; ')}>{letter}</span>
  })}</span>
}

/* ───────────────────────── uncertainty ───────────────────────── */
function Uncertainty({ disease }: { disease: string }) {
  const st = useFetch(`unc:${disease}`, () => api.uncertainty(disease))
  const n = st.d?.nucleus
  if (st.s === 'load' || st.s === 'idle') return <p className="muted"><span className="writing">Measuring how diffuse the ranking is<i>.</i><i>.</i><i>.</i></span> <span>this scores 200 candidates and can take up to half a minute the first time.</span></p>
  if (st.s === 'err' || !n) return <p className="err inline">{st.e || 'No uncertainty available for this disease.'}</p>
  const diffuse = typeof n.uncertainty === 'number' && n.uncertainty >= 0.5     // display threshold only; the server's own reading is printed below
  return <>
    <div className="kpis">
      <div className="kpi"><span className="kpi-k">Nucleus size</span><b className="kpi-v">{n.nucleus_size ?? '—'}</b>
        <span className="kpi-s">candidates holding the probability mass{st.d.n_scored ? `, of ${st.d.n_scored} scored` : ''}</span></div>
      <div className="kpi"><span className="kpi-k">Normalised entropy</span><b className="kpi-v">{num(n.entropy, 3)}</b>
        <span className="kpi-s">1.0 means every candidate is equally likely</span></div>
      <div className="kpi"><span className="kpi-k">First vs second</span><b className="kpi-v">{num(n.margin, 3)}</b>
        <span className="kpi-s">probability gap between the top two</span></div>
      <div className={'kpi ' + (diffuse ? 'caution' : 'ok')}><span className="kpi-k">Ranking uncertainty</span><b className="kpi-v">{num(n.uncertainty, 2)}</b>
        <span className="kpi-s">{diffuse ? 'diffuse: trust each number less' : 'concentrated'}</span></div>
    </div>
    {n.interpretation && <div className={diffuse ? 'warn' : 'phx-note'} style={{ marginTop: 12 }}>{n.interpretation}.</div>}
    <p className="phx-note">A diffuse ranking means less trust in every individual number, the way a flat next-token distribution
      does. The adjudicated confidence in the table below is already discounted by this.</p>
  </>
}

/* ───────────────────────── the selected candidate ───────────────────────── */
function Detail({ c, disease }: { c: any; disease: string }) {
  const p = c.physics
  const [hi, setHi] = useState<number | null>(null)
  const full = useFetch(p?.checkable ? `physics:${c.drug}:${disease}` : null, () => api.physics(c.drug, disease))
  if (!p) return <p className="muted">No physics result came back with this candidate.</p>
  if (!p.checkable) return <div className="phx-box">
    <div className="phx-dh"><h3>{c.drug}</h3><span className="pill na">not assessable</span></div>
    <p className="phx-note"><b>Not assessable by physical chemistry.</b> {p.reason}</p>
    <p className="phx-note">This is a missing instrument, not a bad verdict. For this candidate the plausibility rests on the
      target evidence the ranker already used, and nothing on this page should be read as counting against it.</p>
    {p.limits && <p className="limits"><span>Limits</span>{p.limits}</p>}
    <div className="phx-mol"><Molecule key={c.drug} drug={c.drug} label="Structure" compact /></div>
  </div>
  const a = full.s === 'ok' && full.d?.adjudication ? full.d.adjudication : p        // deeper adjudication replaces the offline one once it arrives
  const per: Record<string, number> = a.per_tool || p.per_tool || {}
  const tools = full.s === 'ok' ? full.d?.tools || {} : null
  const ordered = tools ? [...TOOL_ORDER.filter((k) => tools[k]), ...Object.keys(tools).filter((k) => !TOOL_ORDER.includes(k))] : []
  const spread = Object.entries(per).sort((x, y) => y[1] - x[1])
  // What the physics tools found, as things that can be pointed at on the picture. Only findings that
  // carry a SMARTS are offered - a chip that highlighted nothing would be worse than no chip.
  // The always-on screen already carries these, so the chips appear immediately rather than waiting on
  // the ChEMBL/AlphaFold round-trip. The deeper run supersedes them when it lands.
  const marks: { label: string; smarts: string; why: string }[] = (() => {
    const out: { label: string; smarts: string; why: string }[] = (p.findings || [])
      .filter((f: any) => f?.smarts)
      .map((f: any) => ({ label: f.label, smarts: f.smarts, why: f.why }))
    const ion: any = (tools as any)?.ionization
    for (const g of (ion?.ionisable_groups || []))
      if (g?.smarts && !out.some((o) => o.smarts === g.smarts))
        out.push({ label: g.group, smarts: g.smarts, why: `pKa ${g.pKa}, ${g.type}` })
    const tox: any = (tools as any)?.toxicophore
    for (const al of (tox?.reactive_metabolite_alerts || []))
      if (al?.smarts && !out.some((o) => o.smarts === al.smarts))
        out.push({ label: al.alert, smarts: al.smarts, why: al.why })
    return out
  })()
  const hiSmarts = hi !== null && marks[hi] ? marks[hi] : null
  return <div className="phx-grid">
    <div>
      {/* The pill can differ from the one in the table, and that is correct rather than a glitch: the row is
          the 7 offline tools, this is all 9 once ChEMBL and the structure lookup have answered. More tools
          means a different spread. The suffix says which run you are reading so the two never look like a
          contradiction. */}
      <div className="phx-dh"><h3>{c.drug}</h3><Agreement a={a.agreement} />
        <span className="muted phx-scope">{full.s === 'ok' ? 'across all 9 tools' : 'offline tools only'}</span></div>
      {/* The structure, with the part a tool is ACTUALLY talking about highlighted. The SMARTS comes from
          the server alongside each finding, so the picture and the verdict come from one pattern - a
          frontend that re-typed the pattern to draw it would be a second copy of the logic, free to drift
          from the one that produced the number. */}
      <div className="phx-mol">
        <Molecule key={c.drug + (hiSmarts?.smarts || '')} drug={c.drug} smarts={hiSmarts?.smarts}
                  label={hiSmarts ? `Structure · ${hiSmarts.label}` : 'Structure'} />
        {!!marks.length && <div className="mol-marks">
          <button className={'chip' + (hi === null ? ' on' : '')} onClick={() => setHi(null)}>plain</button>
          {marks.map((m, i) => <button key={m.label} className={'chip' + (hi === i ? ' on' : '')}
            title={m.why} onClick={() => setHi(i)}>{m.label}</button>)}
        </div>}
      </div>
      <Meter v={a.score} label={a.verdict} value={num(a.score)} />
      <div className="kv">
        <span>confidence <b>{num(a.confidence)}</b></span>
        <span>disagreement <b>{num(a.disagreement)}</b></span>
        <span>{full.s === 'ok' ? <>tools used <b>{a.n_tools ?? Object.keys(per).length}</b> of 9</> : <>offline tools <b>{Object.keys(per).length}</b> of 7</>}</span>
      </div>
      {isConflict(a.agreement) && <div className="warn conflict">{a.agreement}</div>}
      {isPartly(a.agreement) && <div className="warn">{a.agreement}</div>}
      {(a.flags || p.flags || []).map((f: string) => <div key={f} className="warn">{f}</div>)}

      <h4 className="phx-h3" style={{ marginTop: 18 }}>Where the tools stand <span className="muted" style={{ textTransform: 'none', letterSpacing: 0, fontWeight: 400 }}>each one, never averaged</span></h4>
      <div className="bars">{spread.map(([k, v]) => <div key={k} className="crow" title={`${k}: ${v.toFixed(2)}`}>
        <span className="cname">{k}</span>
        <div className="ctrack"><i style={{ width: `${Math.max(2, Math.min(100, v * 100))}%` }} /></div>
        <em>{v.toFixed(2)}</em></div>)}</div>
      <Admet admet={p.admet} />
      <p className="phx-note" style={{ marginTop: 10 }}>Clearance is shown in the ADMET block but carries no vote: an elimination route is not a quality judgement.</p>
    </div>

    <div className="phx-tools">
      <h4 className="phx-h3">Per-tool verdicts, measured accuracy and limits</h4>
      {full.s === 'load' && <p className="muted"><span className="writing">Querying ChEMBL and AlphaFold for measured binding and structure<i>.</i><i>.</i><i>.</i></span> <span>about 3 seconds. The seven offline tools are below.</span></p>}
      {full.s === 'err' && <p className="err inline">{full.e}</p>}
      {full.s === 'ok' && !ordered.length && <p className="muted">The deeper check returned no tools for this pair.</p>}
      {ordered.map((k) => <ToolCard key={k} k={k} t={tools![k]} />)}
      {full.s !== 'ok' && <>
        {Object.entries(p.tools || {}).map(([k, t]: any) => <div key={k} className="tool-v sm"><b>{k}</b>: {t.ok === false ? <span className="muted">{t.reason}</span> : t.verdict}</div>)}
        {p.limits && <p className="limits"><span>Limits of the offline screen</span>{p.limits}</p>}
      </>}
    </div>
  </div>
}

/* ───────────────────────── structurally nearest molecules ───────────────────────── */
function SimilarPanel({ drug }: { drug: string }) {
  const st = useFetch(`similar:${drug}:15`, () => api.similar(drug, 15))
  const [all, setAll] = useState(false)
  useEffect(() => setAll(false), [drug])
  const d = st.d
  const hits: any[] = d?.hits || []
  const shown = all ? hits : hits.slice(0, 6)
  return <>
    <h2 className="s-h">Nearest molecules <small>structurally closest to {drug}, and what they are used for</small></h2>
    {(st.s === 'load' || st.s === 'idle') && <p className="muted"><span className="writing">Comparing fingerprints<i>.</i><i>.</i><i>.</i></span></p>}
    {st.s === 'err' && <p className="err inline">{st.e}</p>}
    {d && d.checkable === false && <div className="phx-box"><p className="phx-note" style={{ marginTop: 0 }}><span className="pill na">not checkable</span> {d.reason}</p>
      {d.limits && <p className="limits"><span>Limits</span>{d.limits}</p>}</div>}
    {d && d.checkable !== false && <>
      <div className="phx-tw"><table className="phx-t sm"><thead><tr>
        <th>Molecule</th><th title={`Tanimoto similarity on the ${d.primary || 'primary'} fingerprint`}>Tanimoto ({d.primary || 'primary'})</th>
        <th title="how many of the four fingerprints (Morgan, MACCS, RDKit, scaffold) call this a near neighbour">Fingerprints agreeing</th><th>Scaffold</th><th>Used for</th></tr></thead>
        <tbody>{shown.map((h) => <tr key={h.drug} className="nohover">
          <td><span className="dname">{h.name}</span></td>
          <td><div className="bar" style={{ minWidth: 70 }}><i style={{ width: `${Math.min(100, (h.tanimoto || 0) * 100)}%` }} /><em>{num(h.tanimoto)}</em></div></td>
          <td className="fpn" title={Object.entries(h.per_fingerprint || {}).map(([k, v]: any) => `${k} ${v.toFixed(2)}`).join(' · ')}><b>{h.n_fingerprints_agreeing}</b> of 4</td>
          <td>{h.same_scaffold ? <span className="tag ph">same scaffold</span> : <span className="muted">different</span>}</td>
          <td className="phx-ind">{h.indications?.length
            ? <>{h.indications.slice(0, 3).join(', ')}{h.n_indications > 3 && <em> · +{h.n_indications - 3} more</em>}</>
            : <em>no recorded indication</em>}</td>
        </tr>)}</tbody></table></div>
      {hits.length > 6 && <button className="more" onClick={() => setAll((x) => !x)}>{all ? 'Show fewer' : `Show all ${hits.length}`}</button>}
      {d.coverage && <p className="phx-note">Structures exist for {d.coverage.with_structure?.toLocaleString()} of {d.coverage.pool?.toLocaleString()} drugs ({pct(d.coverage.fraction, 1)}%);
        {' '}{d.coverage.biologics_without_structure?.toLocaleString()} biologics have none and cannot appear here.</p>}
      {d.limits && <p className="limits"><span>Limits</span>{d.limits}</p>}
    </>}
  </>
}

/* ───────────────────────── protein and alignment ───────────────────────── */
const ipUrl = (id: string) => id.startsWith('PF') ? `https://www.ebi.ac.uk/interpro/entry/pfam/${id}` : `https://www.ebi.ac.uk/interpro/entry/InterPro/${id}`
const DomainChips = ({ ids, shared }: { ids: string[]; shared?: boolean }) => <span className="phx-dom">
  {ids.map((id) => <a key={id} className={'refchip' + (shared ? ' shared' : '')} href={ipUrl(id)} target="_blank" rel="noreferrer">{id}</a>)}</span>
const cleanLoc = (s?: string) => (s || '').replace(/\{ECO:[^}]*\}/g, '').split(/SUBCELLULAR LOCATION:/i).map((x) => x.replace(/\s+\./g, '.').replace(/\s+/g, ' ').trim()).filter(Boolean).join(' | ')

function Suggest({ items, onPick }: { items: { label: string; v: string }[]; onPick: (v: string) => void }) {
  if (!items.length) return null
  return <div className="phx-sug"><span>try</span>{items.map((i) => <button key={i.label} className="ghost" onClick={() => onPick(i.v)}>{i.label}</button>)}</div>
}

function StructureBlock({ gene }: { gene: string }) {
  const st = useFetch(gene ? `afdb:${gene}` : null, () => api.structure(gene))
  const d = st.d
  if (st.s === 'load') return <p className="muted"><span className="writing">Asking AlphaFold DB<i>.</i><i>.</i><i>.</i></span></p>
  if (!d || st.s === 'err') return null
  if (d.ok === false || d.error) return <p className="phx-note"><span className="pill na">no AlphaFold model</span> {d.reason || d.error}</p>
  const f = d.fractions || {}
  const seg = [['very high', f.very_high, '#2F6FA8'], ['confident', f.confident, '#7FB8D6'], ['low', f.low, '#F2B134'], ['very low', f.very_low, '#F08646']] as const
  return <div className="phx-box afdb">
    <div className="phx-dh"><h3>Predicted structure <span className="muted" style={{ fontWeight: 400 }}>AlphaFold DB</span></h3>
      <a className="refchip" href={`https://alphafold.ebi.ac.uk/entry/${d.accession}`} target="_blank" rel="noreferrer">{d.entry}</a></div>
    <div className="kpi-row"><div className="kpi"><span className="kpi-k">Mean pLDDT</span><b className="kpi-v">{Number(d.mean_plddt).toFixed(1)}</b><span className="kpi-s">0–100, model confidence</span></div></div>
    <div className="afdb-bar" role="img" aria-label="share of residues by confidence band">{seg.map(([n, v, c]) => <i key={n} style={{ width: `${(Number(v) || 0) * 100}%`, background: c }} title={`${n}: ${((Number(v) || 0) * 100).toFixed(0)}%`} />)}</div>
    <div className="afdb-leg">{seg.map(([n, v, c]) => <span key={n}><i style={{ background: c }} />{n} {((Number(v) || 0) * 100).toFixed(0)}%</span>)}</div>
    {d.contact_residue_confidence?.length ? <>
      <h4 className="phx-h3" style={{ marginTop: 14 }}>Confidence at curated contact residues <span className="muted" style={{ textTransform: 'none', letterSpacing: 0, fontWeight: 400 }}>per ligand</span></h4>
      <div className="phx-tw"><table className="phx-t sm"><thead><tr><th>Ligand</th><th>Residues</th><th>Mean pLDDT</th><th>Band</th><th>Evidence</th></tr></thead>
        <tbody>{d.contact_residue_confidence.map((r: any) => <tr key={r.ligand}><td>{r.ligand}</td><td>{r.n_residues}</td><td>{r.mean_plddt}</td><td>{r.band}</td><td>{r.evidence}</td></tr>)}</tbody></table></div>
    </> : <p className="muted" style={{ fontSize: 12 }}>No residue-level ligand contacts are curated for this protein: unannotated, not unbindable.</p>}
    <p className="phx-note" style={{ marginBottom: 0 }}>{d.limits}</p>
  </div>
}

function ProteinPanel({ genes }: { genes: string[] }) {
  const [gene, setGene] = useState('')
  const [q, setQ] = useState('')
  const first = genes[0] || ''
  useEffect(() => { setGene(first); setQ(first) }, [first])      // follow the selected candidate's first disease-gene target
  const st = useFetch(q ? `protein:${q}` : null, () => api.protein(q))
  const go = (g = gene) => setQ(g.trim().toUpperCase())
  const d = st.d
  const bad = d && (d.ok === false || d.error)
  return <>
    <h2 className="s-h">Protein <small>sequence, family and domains for a target gene</small></h2>
    <div className="phx-form">
      <input aria-label="gene symbol" value={gene} placeholder="GENE" onChange={(e) => setGene(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && go()} />
      <button onClick={() => go()}>Look up</button>
    </div>
    <Suggest items={genes.slice(0, 5).map((g) => ({ label: g, v: g }))} onPick={(g) => { setGene(g); go(g) }} />
    {st.s === 'load' && <p className="muted"><span className="writing">Reading UniProt record<i>.</i><i>.</i><i>.</i></span></p>}
    {st.s === 'err' && <p className="err inline">{st.e}</p>}
    {st.s === 'idle' && <p className="muted">Enter a gene symbol, or pick one of this candidate's disease-gene targets.</p>}
    {bad && <p className="phx-note"><span className="pill na">not found</span> {d.reason || d.error || 'no record for this gene'}</p>}
    {d?.ok && <div className="phx-box"><dl className="phx-dl">
      <dt className="muted">Gene</dt><dd><b>{d.gene || q}</b> · <a className="refchip" href={`https://www.uniprot.org/uniprotkb/${d.accession}`} target="_blank" rel="noreferrer">{d.accession}</a> · {d.length} residues</dd>
      <dt className="muted">Family</dt><dd>{d.family || <span className="muted">not annotated</span>}</dd>
      <dt className="muted">Pfam</dt><dd>{d.pfam?.length ? <DomainChips ids={d.pfam} /> : <span className="muted">none annotated</span>}</dd>
      <dt className="muted">InterPro</dt><dd>{d.interpro?.length ? <DomainChips ids={d.interpro} /> : <span className="muted">none annotated</span>}</dd>
      <dt className="muted">Location</dt><dd title={d.subcellular_location}>{cleanLoc(d.subcellular_location).slice(0, 240) || <span className="muted">not annotated</span>}</dd>
      <dt className="muted">Signal peptide</dt><dd>{d.signal_peptide ? 'yes' : 'no'}</dd>
      <dt className="muted">Peptide features</dt><dd>{d.peptide_features ? 'yes' : 'none annotated'}</dd>
    </dl>
      {d.source && <p className="phx-note" style={{ marginBottom: 0 }}>Source: {d.source}.</p>}
    </div>}
    {d?.ok && <StructureBlock gene={q} />}
  </>
}

function AlignPanel({ genes }: { genes: string[] }) {
  const [a, setA] = useState('ABL1'); const [b, setB] = useState('KIT')
  const [pair, setPair] = useState<[string, string] | null>(['ABL1', 'KIT'])
  const g0 = genes[0] || '', g1 = genes[1] || ''
  useEffect(() => { if (g0 && g1) { setA(g0); setB(g1); setPair([g0, g1]) } }, [g0, g1])  // a candidate with two targets starts on them
  const st = useFetch(pair ? `align:${pair[0]}:${pair[1]}` : null, () => api.align(pair![0], pair![1]))
  const go = (x = a, y = b) => { const p: [string, string] = [x.trim().toUpperCase(), y.trim().toUpperCase()]; if (p[0] && p[1]) setPair(p) }
  const d = st.d
  const bad = d && (d.ok === false || d.error)
  const pick = (x: string, y: string) => { setA(x); setB(y); go(x, y) }
  const sug = [{ label: 'ABL1 vs KIT', v: ['ABL1', 'KIT'] }, { label: 'ABL1 vs ALB', v: ['ABL1', 'ALB'] }]
  if (g0 && g1) sug.push({ label: `${g0} vs ${g1}`, v: [g0, g1] })
  return <>
    <h2 className="s-h">Alignment <small>how related are two target proteins</small></h2>
    <div className="phx-form">
      <input aria-label="gene a" value={a} placeholder="GENE A" onChange={(e) => setA(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && go()} />
      <span className="vs">vs</span>
      <input aria-label="gene b" value={b} placeholder="GENE B" onChange={(e) => setB(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && go()} />
      <button onClick={() => go()}>Align</button>
    </div>
    <Suggest items={sug.map((x) => ({ label: x.label, v: x.v.join('|') }))} onPick={(v) => { const [x, y] = v.split('|'); pick(x, y) }} />
    {st.s === 'load' && <p className="muted"><span className="writing">Aligning<i>.</i><i>.</i><i>.</i></span></p>}
    {st.s === 'err' && <p className="err inline">{st.e}</p>}
    {bad && <p className="phx-note"><span className="pill na">no alignment</span> {d.reason || d.error || 'one of the genes has no sequence'}</p>}
    {d?.ok && <div className="phx-box">
      <div className="phx-dh"><h3>{d.a} <span className="muted" style={{ fontWeight: 400 }}>vs</span> {d.b}</h3></div>
      {/* identity is the LAST tile and shares a row with the three numbers that qualify it: it is never shown alone */}
      <div className="kpis" style={{ gridTemplateColumns: 'repeat(auto-fit,minmax(104px,1fr))' }}>
        <div className="kpi"><span className="kpi-k">Score</span><b className="kpi-v">{num(d.score, 0)}</b><span className="kpi-s">BLOSUM62 alignment</span></div>
        <div className="kpi"><span className="kpi-k">Coverage</span><b className="kpi-v">{pct(d.coverage, 0)}%</b><span className="kpi-s">{d.aligned_residues} residues aligned</span></div>
        <div className={'kpi ' + (d.shared_pfam?.length ? 'ok' : 'caution')}><span className="kpi-k">Shared Pfam</span><b className="kpi-v">{d.shared_pfam?.length ?? 0}</b><span className="kpi-s">{d.shared_interpro?.length ?? 0} InterPro</span></div>
        <div className="kpi"><span className="kpi-k">Identity</span><b className="kpi-v">{pct(d.identity, 1)}%</b><span className="kpi-s">read with the three beside it</span></div>
      </div>
      <dl className="phx-dl" style={{ marginTop: 14 }}>
        <dt className="muted">Shared Pfam</dt><dd>{d.shared_pfam?.length ? <DomainChips ids={d.shared_pfam} shared /> : <span className="muted">none shared</span>}</dd>
        <dt className="muted">Shared InterPro</dt><dd>{d.shared_interpro?.length ? <DomainChips ids={d.shared_interpro} shared /> : <span className="muted">none shared</span>}</dd>
        <dt className="muted">Lengths</dt><dd>{d.length?.[0]} and {d.length?.[1]} residues · {d.accession?.join(', ')}</dd>
      </dl>
      {d.caution && <div className="warn" style={{ marginTop: 12 }}><b>Read this first.</b> {d.caution}</div>}
      {d.limits && <p className="limits"><span>Limits</span>{d.limits}</p>}
      {d.method && <p className="phx-note" style={{ marginBottom: 0 }}>Method: {d.method}.</p>}
    </div>}
  </>
}

/* ───────────────────────── the view ───────────────────────── */
export default function PhysicsView({ cands }: { cands: any }) {
  const [k, setK] = useState(10)
  const [selDrug, setSelDrug] = useState('')
  const byDisease = cands?.disease !== undefined
  const disease: string = cands?.disease || ''
  const rows: any[] = useMemo(() => (byDisease ? (cands.candidates || []).slice(0, k) : []), [cands, k, byDisease])
  const total = (cands?.candidates || []).length
  // keep the selection valid: when the list or k changes, fall back to the first candidate that CAN be scored
  useEffect(() => {
    if (!rows.length) { setSelDrug(''); return }
    if (!rows.some((r) => r.drug === selDrug)) setSelDrug((rows.find((r) => r.physics?.checkable) || rows[0]).drug)
  }, [rows])
  const sel = rows.find((r) => r.drug === selDrug) || null
  const genes: string[] = useMemo(() => [...new Set<string>(((sel?.evidence?.genes || []) as any[]).map((g) => g.name).filter(Boolean))], [sel])

  const head = <div className="phx-head">
    <div className="eyebrow">Physics &amp; verification <span>· the stage after retrieval and ranking</span></div>
    <h1 className="a-title">Does the chemistry <em>hold up?</em></h1>
    {byDisease && rows.length > 0
      ? <p className="lede">These are the top {rows.length} candidates the ranker just produced for <b>{disease}</b>. Each is judged here against absolute
          molecular criteria, with no graph evidence and no reference ranking in any number. Where the tools disagree, the disagreement is
          shown rather than averaged. Everything on this page is a computational hypothesis, never clinical advice.</p>
      : <p className="lede">This view analyses the candidates the ranker has just produced, so it needs a ranking first.</p>}
  </div>

  if (!cands) return <div className="phx">{head}<p className="phx-note">Nothing has been ranked yet. Ask a question about a disease, or type a disease into the
    rank field above and press <b>Rank</b>; its top candidates will be analysed here.</p></div>
  if (cands.loading) return <div className="phx">{head}<p className="muted"><span className="writing">Ranking candidates<i>.</i><i>.</i><i>.</i></span></p></div>
  if (cands.error) return <div className="phx">{head}<p className="err inline">{cands.error}</p></div>
  if (!byDisease) return <div className="phx">{head}<p className="phx-note">The current ranking is of new indications for a single drug
    ({cands.drug}), so there is no list of candidate molecules to analyse. Rank a <b>disease</b> instead (choose "disease" beside the rank field above)
    to see its top candidates here.</p></div>

  return <div className="phx">
    {head}
    <div className="phx-ctl">
      <span className="phx-k">Top <b>k</b>
        <div className="tabs seg" role="group" aria-label="number of candidates">{K_OPTIONS.filter((n) => n <= Math.max(total, 5)).map((n) =>
          <button key={n} className={k === n ? 'on' : ''} aria-pressed={k === n} onClick={() => setK(n)}>{n}</button>)}</div></span>
      <span>for <b>{disease}</b> · {rows.filter((r) => r.physics?.checkable).length} of {rows.length} can be scored by physical chemistry</span>
    </div>

    <section>
      <h2 className="s-h">How diffuse is the ranking <small>a flat distribution means less trust in every number below</small></h2>
      <Uncertainty disease={disease} />
    </section>

    <section>
      <h2 className="s-h">Top {rows.length} candidates <small>calibrated probability from the ranker, physics score from the adjudicated tools. Select a row for detail.</small></h2>
      <div className="phx-tw"><table className="phx-t"><thead><tr>
        <th>#</th><th>Candidate</th><th title="calibrated probability that this is a true indication">Calibrated P</th>
        <th title="adjudicated physics score, 0 to 1">Physics score</th><th title="do the tools agree with one another">Tool agreement</th>
        <th title="A absorption · D distribution · M metabolism · E excretion · T toxicity. Hover a letter for the verdicts.">ADMET</th></tr></thead>
        <tbody>{rows.map((c, i) => {
          const p = c.physics
          const cls = (c.drug === selDrug ? 'on ' : '') + (p?.checkable && isConflict(p.agreement) ? 'conflict' : '')
          const pick = () => setSelDrug(c.drug)
          return <tr key={c.drug + i} className={cls} onClick={pick} tabIndex={0} aria-selected={c.drug === selDrug}
                     onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick() } }}>
            <td className="ix">{i + 1}</td>
            <td><span className="dname">{c.drug}</span></td>
            <td className="pp"><span className="phx-p">{pct(c.probability)}<small>%</small></span></td>
            {p?.checkable ? <>
              <td className="ps"><div className={'phx-sc ' + tone(p.score)}><b>{num(p.score)}</b><span>{p.verdict}</span></div></td>
              <td className="ag"><Agreement a={p.agreement} /></td>
              <td><AdmetChips p={p} /></td>
            </> : <td colSpan={3} className="na-reason"><span className="pill na">not assessable</span>{p?.reason || 'no physics result returned for this candidate'}</td>}
          </tr>
        })}</tbody></table></div>
      <p className="phx-note">A D M E T are absorption, distribution, metabolism, excretion and toxicity. Each letter takes the colour of the lowest score among the
        tools that vote on that axis; excretion is a route rather than a judgement, so it stays neutral, and a dashed letter means nothing was computed.
        A candidate marked <i>not assessable</i> has no score on purpose: biologics cannot be judged by small-molecule chemistry, and a drug with no recorded structure
        is missing data. Neither is a negative result.</p>
    </section>

    {sel && <section>
      <h2 className="s-h">Selected candidate <small>every tool's verdict, how accurate it has been, and what it cannot see</small></h2>
      <Detail key={sel.drug + disease} c={sel} disease={disease} />
    </section>}

    {sel && <section><SimilarPanel drug={sel.drug} /></section>}

    <section className="phx-grid2">
      <div><ProteinPanel genes={genes} /></div>
      <div><AlignPanel genes={genes} /></div>
    </section>

    <p className="phx-foot">Computational hypotheses, not clinical advice. The physics tools judge a molecule against absolute criteria; none of them
      predicts efficacy, and the seven offline tools take about 3.5 ms a molecule. Measured binding and structure come from ChEMBL and AlphaFold and are
      fetched on demand. No tool here performs docking or estimates binding free energy.</p>
  </div>
}
