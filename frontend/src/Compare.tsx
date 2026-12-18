import { useEffect, useState } from 'react'
import { api, cached } from './api'
import { Molecule, Modal, MolSlot, Smiles, Svg, failReason } from './Molecule'

/**
 * Drug-level physical comparison — the layer that asks a question the graph cannot.
 *
 * The ranker answers "does the evidence connect this drug to this disease". This panel answers the
 * orthogonal one, with no graph in it at all: as a MOLECULE, is this the same kind of thing as what already
 * works for this indication? Every candidate's structure and descriptors sit next to the envelope built from
 * the drugs the graph already records for the disease, property by property.
 *
 * A molecule outside the envelope is NOT disqualified — that is also exactly how a genuinely new chemotype
 * looks. The panel says so on screen, because an unlabelled red cell would be read as a verdict.
 */
const NUM = ['MW', 'cLogP', 'TPSA', 'HBD', 'HBA', 'rotatable_bonds', 'Fsp3', 'QED'] as const
const SHORT: Record<string, string> = { rotatable_bonds: 'RotB' }

function Properties({ disease, drugs }: { disease?: string; drugs: string[] }) {
  const [st, setSt] = useState<{ s: 'idle' | 'load' | 'ok' | 'err'; d?: any; e?: string }>({ s: 'idle' })
  const key = (disease || '') + '|' + drugs.join(',')
  useEffect(() => {
    if (!drugs.length) { setSt({ s: 'idle' }); return }
    let live = true
    setSt({ s: 'load' })
    api.compare(drugs, disease)
      .then((d) => live && setSt({ s: 'ok', d }))
      .catch((e: any) => live && setSt({ s: 'err', e: String(e.message || e).slice(0, 180) }))
    return () => { live = false }
  }, [key])

  if (!drugs.length) return <p className="muted">Rank a disease first — the top candidates are compared here against the drugs already used for it.</p>
  if (st.s === 'load') return <p className="muted"><span className="writing">Reading structures<i>.</i><i>.</i><i>.</i></span></p>
  if (st.s === 'err') return <p className="err inline">{st.e}</p>
  const d = st.d
  if (!d) return null
  const rows = d.drugs || []
  const envOf = (x: any, prop: string) => (x.envelope?.properties || []).find((p: any) => p.property === (SHORT[prop] || prop))

  return <>
    <h4>Physical comparison <small>no graph evidence in this panel</small></h4>
    <p className="muted">
      {d.n_reference > 0
        ? <>Envelope from the <b>{d.n_reference}</b> drug(s) recorded for <b>{d.disease}</b> that have a structure. A cell is marked when it falls outside their 10th–90th percentile.</>
        : <>No reference set for this disease, so only the raw properties are shown.</>}
    </p>
    <div className="table-wrap"><table className="cmp-t"><thead><tr>
      <th>Drug</th>{NUM.map((p) => <th key={p} title={p}>{SHORT[p] || p}</th>)}<th>logD<sub>7.4</sub></th><th>fit</th>
    </tr></thead><tbody>
      {rows.map((x: any) => {
        const p = x.profile
        if (!p) return <tr key={x.drug} className="na"><td className="nm">{x.drug}</td>
          <td colSpan={NUM.length + 2} className="muted">{x.reason}</td></tr>
        return <tr key={x.drug}>
          <td className="nm">{x.drug}</td>
          {NUM.map((k) => { const e = envOf(x, k); const out = e && !e.inside_p10_p90
            return <td key={k} className={'num' + (out ? ' out' : '')}
              title={e ? `${e.value} · this disease: median ${e.median_here}, p10–p90 ${e.p10}–${e.p90}${e.robust_z === null ? '' : `, robust z ${e.robust_z}`}` : String(p[k])}>
              {typeof p[k] === 'number' ? (p[k] >= 100 ? p[k].toFixed(0) : p[k].toFixed(2)) : '—'}</td> })}
          <td className="num" title={(p.ionisable || []).join(', ') || 'no ionisable group found'}>{p['logD_7.4'] ?? '—'}</td>
          <td className="num">{x.envelope?.score !== undefined && x.envelope?.score !== null
            ? <b className={x.envelope.score >= 0.75 ? 'ok-fg' : x.envelope.score >= 0.4 ? 'warn-fg' : 'bad-fg'}>{(x.envelope.score * 100).toFixed(0)}%</b>
            : <span className="muted">—</span>}</td>
        </tr> })}
    </tbody></table></div>

    {rows.length >= 2 && <Structures names={rows.map((x: any) => x.drug)} />}

    <div className="cmp-smiles">
      {rows.filter((x: any) => x.smiles).map((x: any) => <div key={x.drug} className="sm-row">
        <b>{x.drug}</b>
        {x.profile?.salt_stripped && <span className="pill" title="a counterion was removed before computing: it is not part of the molecule that has to cross a membrane">salt stripped</span>}
        {x.profile?.permanent_cation && <span className="pill bad" title="quaternary ammonium: charged at every pH">permanent cation</span>}
        <code>{x.smiles}</code>
        <div className="muted">{x.profile?.druglikeness}{x.profile?.cns ? ` · ${x.profile.cns}` : ''}
          {x.profile?.ionisable?.length ? ` · ionisable: ${x.profile.ionisable.join(', ')}` : ''}</div>
      </div>)}
    </div>
    {d.unresolved?.length > 0 && <p className="muted">Not found: {d.unresolved.map((u: any) => u.query).join(', ')}.</p>}
    <p className="caveat">{d.note}</p>
  </>
}

/** Two or more drugs are selected, so show what they look like. Six at first: every tile is a request. */
function Structures({ names }: { names: string[] }) {
  const [all, setAll] = useState(false)
  const shown = all ? names : names.slice(0, 6)
  return <div className="cmp-struct">
    <h4>Structures <small>click one to enlarge; 3D is one vacuum conformer, never a bound pose</small></h4>
    <div className="cs-grid">{shown.map((n) => <Molecule key={n} drug={n} label={n} w={280} h={220} compact />)}</div>
    {names.length > 6 && <button className="more" onClick={() => setAll((x) => !x)}>{all ? 'Show fewer' : `Show all ${names.length}`}</button>}
    <p className="muted cs-note">A drug marked with a reason instead of a picture has no small-molecule structure to draw. That is missing data, not a negative result.</p>
  </div>
}

/* ───────────────────────── compare two ───────────────────────── */
const fmt = (x: any, d = 3) => (typeof x === 'number' ? x.toFixed(d) : '-')
const pctf = (x: any) => (typeof x === 'number' ? `${(x * 100).toFixed(0)}%` : '-')

/** teal = the maximum common substructure, orange = everything that differs. The wording is the server's. */
function PairLegend({ legend }: { legend?: { shared?: string; differs?: string } }) {
  return <div className="pair-legend">
    <span><i className="sw shared" />{legend?.shared || 'shared core'}</span>
    <span><i className="sw differs" />{legend?.differs || 'differs'}</span>
  </div>
}

function Indications({ list, all }: { list?: string[]; all?: boolean }) {
  const l = list || []
  if (!l.length) return <p className="pair-ind muted">no recorded indication</p>
  const shown = all ? l : l.slice(0, 5)
  return <p className="pair-ind"><span className="mol-k">Recorded for</span>{shown.join(', ')}{l.length > shown.length && <em className="muted"> and {l.length - shown.length} more</em>}</p>
}

function PairBody({ d, big }: { d: any; big?: boolean }) {
  const sides: ['a' | 'b', string][] = [['a', 'A'], ['b', 'B']]
  return <>
    <PairLegend legend={d.legend} />
    <div className="kv pair-kv">
      <span>Tanimoto (ECFP4) <b>{fmt(d.tanimoto_ecfp4)}</b></span>
      <span>shared core <b>{d.mcs_atoms}</b> atoms, <b>{d.mcs_bonds}</b> bonds</span>
      <span>{d.a.name} shares <b>{pctf(d.a.fraction_shared)}</b> of its atoms</span>
      <span>{d.b.name} shares <b>{pctf(d.b.fraction_shared)}</b> of its atoms</span>
    </div>
    <div className={'pair-cols' + (big ? ' big' : '')}>
      {sides.map(([k]) => <div key={k} className="pair-col">
        <div className="pair-h"><b>{d[k].name}</b><span className="muted">{d[k].n_atoms} atoms, {d[k].n_shared} shared</span></div>
        <Svg svg={d[k].svg} />
        <Indications list={d.indications?.[k]} all={big} />
        {big && d.smiles?.[k] && <Smiles label="SMILES" value={d.smiles[k]} />}
      </div>)}
    </div>
    {d.limits && <p className="limits"><span>Limits</span>{d.limits}</p>}
  </>
}

/** Both molecules at once, re-fetched at a size where the difference is legible. The two sit side by side so
 *  the eye can go from one to the other without scrolling; the width of each is half the window. */
function PairLightbox({ a, b, onClose }: { a: string; b: string; onClose: () => void }) {
  const [[w, h]] = useState(() => { const w = Math.max(360, Math.min(760, Math.floor((window.innerWidth * 0.94 - 96) / 2))); return [w, Math.round(w * 0.8)] })
  const st = usePair([a, b], w, h)
  const d = st.d?.ok ? st.d : null
  return <Modal wide title={<>{d?.a?.name || a} <span className="muted">compared with</span> {d?.b?.name || b}</>} onClose={onClose}>
    {st.s === 'load' ? <MolSlot w={2 * w} h={h}><span className="writing">Drawing both at {w} x {h}<i>.</i><i>.</i><i>.</i></span></MolSlot>
      : !d ? <MolSlot w={2 * w} h={h} na>{failReason(st) || 'could not compare these two'}</MolSlot>
      : <PairBody d={d} big />}
    <p className="mol-note">Computational hypotheses, never clinical advice. Sharing a core says the molecules look alike, not that they treat the same disease.</p>
  </Modal>
}

type PairSt = { s: 'idle' | 'load' | 'ok' | 'err'; d?: any; e?: string }
/** compare_structures through the promise cache; a null pair is idle, a stale response is dropped */
function usePair(pair: [string, string] | null, w: number, h: number): PairSt {
  const [st, setSt] = useState<PairSt>({ s: pair ? 'load' : 'idle' })
  useEffect(() => {
    if (!pair) { setSt({ s: 'idle' }); return }
    let live = true
    setSt({ s: 'load' })
    cached(`cs:${pair[0]}|${pair[1]}|${w}x${h}`, () => api.compareStructures(pair[0], pair[1], { w, h }))
      .then((d) => live && setSt({ s: 'ok', d }))
      .catch((e: any) => live && setSt({ s: 'err', e: String(e?.message || e).slice(0, 200) }))
    return () => { live = false }
  }, [pair?.[0], pair?.[1], w, h])
  return st
}

const PAIRS: [string, string][] = [['atorvastatin', 'simvastatin'], ['omeprazole', 'esomeprazole']]

function ComparePair({ drugs }: { drugs: string[] }) {
  const [a, setA] = useState(drugs[0] || '')
  const [b, setB] = useState(drugs[1] || '')
  const [run, setRun] = useState<[string, string] | null>(null)
  const [open, setOpen] = useState(false)
  const go = (x = a, y = b) => { x = x.trim(); y = y.trim(); if (x && y) { setRun([x, y]) } }
  const st = usePair(run, 280, 230)
  const d = st.d?.ok ? st.d : null
  const pick = (x: string, y: string) => { setA(x); setB(y); go(x, y) }
  return <>
    <h4>Compare two structures <small>what two molecules share, and where they part</small></h4>
    <datalist id="cmp-drugs">{drugs.map((n) => <option key={n} value={n} />)}</datalist>
    <div className="pair-form">
      <input aria-label="drug A" list="cmp-drugs" value={a} placeholder="drug A" onChange={(e) => setA(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && go()} />
      <span className="vs">vs</span>
      <input aria-label="drug B" list="cmp-drugs" value={b} placeholder="drug B" onChange={(e) => setB(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && go()} />
      <button className="primary sm" onClick={() => go()} disabled={!a.trim() || !b.trim()}>Compare</button>
    </div>
    <div className="phx-sug"><span>try</span>
      {PAIRS.map(([x, y]) => <button key={x} className="ghost" onClick={() => pick(x, y)}>{x} vs {y}</button>)}
      {drugs.length >= 2 && <button className="ghost" onClick={() => pick(drugs[0], drugs[1])}>top two: {drugs[0]} vs {drugs[1]}</button>}
    </div>
    {!run && <p className="muted">Pick a drug A and a drug B, or one of the suggestions. Teal atoms are the part the two molecules share; orange atoms are everything that differs.</p>}
    {run && st.s === 'load' && <p className="muted"><span className="writing">Finding the common core<i>.</i><i>.</i><i>.</i></span></p>}
    {run && st.s !== 'load' && !d && <div className="mol-slot na pair-na">{failReason(st) || 'could not compare these two'}</div>}
    {run && d && <>
      <div className="pair-top">
        <button className="ghost sm" onClick={() => setOpen(true)}>Enlarge both side by side</button>
      </div>
      <div onClick={(e) => { if ((e.target as HTMLElement).closest('.mol-svg')) setOpen(true) }} className="pair-click" title="Click a structure to enlarge both">
        <PairBody d={d} />
      </div>
      <p className="mol-note">Computational hypotheses, never clinical advice.</p>
    </>}
    {open && run && <PairLightbox a={run[0]} b={run[1]} onClose={() => setOpen(false)} />}
  </>
}

export default function Compare({ disease, drugs }: { disease?: string; drugs: string[] }) {
  const [view, setView] = useState<'props' | 'pair'>('props')
  return <div className="cmp">
    <div className="seg sm cmp-seg" role="group" aria-label="comparison mode">
      <button className={view === 'props' ? 'on' : ''} aria-pressed={view === 'props'} onClick={() => setView('props')}>Properties and structures</button>
      <button className={view === 'pair' ? 'on' : ''} aria-pressed={view === 'pair'} onClick={() => setView('pair')}>Compare two</button>
    </div>
    {view === 'props' ? <Properties disease={disease} drugs={drugs} /> : <ComparePair drugs={drugs} />}
  </div>
}
