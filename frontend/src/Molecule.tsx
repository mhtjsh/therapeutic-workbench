import { useEffect, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { api, cached } from './api'

/**
 * Molecular structure rendering: 2D (server-drawn SVG), 3D (3Dmol, lazy-loaded) and the lightbox they share.
 *
 * Three rules this file keeps, because they are the contract of the endpoints behind it:
 *   - `{ok:false, reason}` is rendered as text where the picture would have been. A biologic has no SMILES;
 *     a blank box would read as a bug, the reason reads as a fact.
 *   - The 3D view always prints the server's `limits`: one vacuum conformer, not a bound pose, not a crystal
 *     structure, nothing here docks anything. If the response carries none, a fixed copy of that caveat is
 *     shown instead - the sentence is never absent.
 *   - Enlarging re-fetches at the larger size. The depiction is vector, but RDKit computes bond lengths, label
 *     sizes and line widths at the requested canvas, so a re-fetch is sharper than CSS-scaling a small one.
 */

export type St = { s: 'idle' | 'load' | 'ok' | 'err'; d?: any; e?: string }

/** Fetch through the shared promise cache; a stale response (key changed under it) is dropped, never shown. */
function useCached(key: string, f: () => Promise<any>): St {
  const [st, setSt] = useState<St>({ s: 'load' })
  useEffect(() => {
    let live = true
    setSt({ s: 'load' })
    cached(key, f)
      .then((d) => live && setSt({ s: 'ok', d }))
      .catch((e: any) => live && setSt({ s: 'err', e: String(e?.message || e).slice(0, 200) }))
    return () => { live = false }
  }, [key])
  return st
}

export const useDepict = (drug: string, smarts: string | undefined, w: number, h: number) =>
  useCached(`depict:${drug}|${smarts || ''}|${w}x${h}`, () => api.depict(drug, { smarts, w, h }))

/** Drop the XML prolog and the fixed pixel size so the SVG scales to its container; the viewBox stays. The
 *  layout was already computed at the requested size, so this only changes the box it is shown in. */
export const fitSvg = (svg: string) => (svg || '')
  .replace(/^\s*<\?xml[^>]*\?>\s*/, '')
  .replace(/<svg\b[^>]*>/, (tag) => tag.replace(/\s(?:width|height)=(?:'[^']*'|"[^"]*")/g, ''))

export const failReason = (st: St) => (st.s === 'err' ? st.e : st.d?.ok === false ? st.d.reason || 'no structure available' : '')

/** Inline-SVG injection. The markup is our own server's RDKit output for a drug name, not user content. */
export function Svg({ svg }: { svg: string }) {
  return <div className="mol-svg" dangerouslySetInnerHTML={{ __html: fitSvg(svg) }} />
}

/** Where a picture would have been: loading, or the reason there is none. */
export function MolSlot({ w, h, children, na }: { w: number; h: number; children: ReactNode; na?: boolean }) {
  return <div className={'mol-slot' + (na ? ' na' : '')} style={{ aspectRatio: `${w} / ${h}` }}>{children}</div>
}

/* ───────────────────────── modal shell ───────────────────────── */
export function Modal({ title, onClose, children, wide, bar }: { title: ReactNode; onClose: () => void; children: ReactNode; wide?: boolean; bar?: ReactNode }) {
  const closeRef = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    const prev = document.activeElement as HTMLElement | null
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.stopPropagation(); onClose() } }
    window.addEventListener('keydown', key, true)
    const sc = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    closeRef.current?.focus()
    return () => { window.removeEventListener('keydown', key, true); document.body.style.overflow = sc; prev?.focus?.() }
  }, [])
  return createPortal(
    <div className="mol-back" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <div className={'mol-modal' + (wide ? ' wide' : '')} role="dialog" aria-modal="true" aria-label={typeof title === 'string' ? title : 'Structure'}>
        <div className="mol-mh">
          <h3>{title}</h3>
          <span className="mol-mbar">{bar}<button ref={closeRef} className="ghost sm" onClick={onClose}>Close</button></span>
        </div>
        {children}
      </div>
    </div>, document.body)
}

/** SMILES the user can select or copy. `navigator.clipboard` is undefined on a plain-http origin (the tailnet
 *  address is one), so fall back to selecting the text and execCommand. */
export function Smiles({ label, value }: { label?: string; value: string }) {
  const [done, setDone] = useState(false)
  const ref = useRef<HTMLElement>(null)
  const copy = async () => {
    try {
      if (navigator.clipboard?.writeText) await navigator.clipboard.writeText(value)
      else {
        const r = document.createRange(); r.selectNodeContents(ref.current!)
        const s = window.getSelection(); s?.removeAllRanges(); s?.addRange(r)
        document.execCommand('copy')
      }
      setDone(true); setTimeout(() => setDone(false), 1400)
    } catch {}
  }
  return <div className="mol-smiles">
    {label && <span className="mol-k">{label}</span>}
    <code ref={ref} tabIndex={0} aria-label="SMILES">{value}</code>
    <button className="ghost sm" onClick={copy}>{done ? 'Copied' : 'Copy'}</button>
  </div>
}

/* ───────────────────────── 3D ───────────────────────── */
const FALLBACK_3D = 'One computed vacuum conformer: not a bound pose, not a crystal structure, and nothing on this page docks anything.'
const isLight = () => document.documentElement.getAttribute('data-theme') === 'light'
/** the 3Dmol canvas takes the colour of the element it sits in, so it can never be a white box in dark mode */
const hostBg = (el: HTMLElement) => {
  const m = getComputedStyle(el).backgroundColor.match(/\d+(\.\d+)?/g)
  return m ? (Math.round(+m[0]) << 16) | (Math.round(+m[1]) << 8) | Math.round(+m[2]) : 0x1f2228
}
function styleModel(v: any, showH: boolean) {
  const carbon = isLight() ? '#4A5356' : '#9AA3B2'
  v.setStyle({}, {})
  v.setStyle({ elem: 'C' }, { stick: { radius: 0.14, color: carbon }, sphere: { scale: 0.24, color: carbon } })
  v.setStyle({ not: { elem: ['C', 'H'] } }, { stick: { radius: 0.14, colorscheme: 'Jmol' }, sphere: { scale: 0.27, colorscheme: 'Jmol' } })
  if (showH) v.setStyle({ elem: 'H' }, { stick: { radius: 0.09, color: isLight() ? '#9AA1A4' : '#6B7280' }, sphere: { scale: 0.14, color: isLight() ? '#9AA1A4' : '#6B7280' } })
}

/** One MMFF vacuum conformer in 3Dmol. The library (~500 kB) is imported only when this component mounts, i.e.
 *  only when somebody asks for the 3D view. */
export function Molecule3D({ drug, height = 280 }: { drug: string; height?: number }) {
  const st = useCached(`depict3d:${drug}`, () => api.depict3d(drug))
  const host = useRef<HTMLDivElement>(null)
  const viewer = useRef<any>(null)
  const [showH, setShowH] = useState(false)
  const [boot, setBoot] = useState<'idle' | 'loading' | 'ready' | 'err'>('idle')
  const [bootErr, setBootErr] = useState('')
  const hRef = useRef(showH); hRef.current = showH
  const d = st.d
  const ok = st.s === 'ok' && d?.ok

  useEffect(() => {
    if (!ok || !host.current) return
    let dead = false
    let v: any = null
    let ro: ResizeObserver | null = null
    let mo: MutationObserver | null = null
    setBoot('loading')
    ;(async () => {
      try {
        const $3 = await import('3dmol')
        if (dead || !host.current) return
        v = ($3 as any).createViewer(host.current, { backgroundColor: hostBg(host.current), antialias: true })
        v.addModel(d.molblock, 'mol')
        styleModel(v, hRef.current)
        v.zoomTo(); v.zoom(0.92); v.render()
        viewer.current = v
        setBoot('ready')
        // a theme switch changes the host's background and the carbon colour; follow it without a refetch
        mo = new MutationObserver(() => { if (!host.current) return; v.setBackgroundColor(hostBg(host.current)); styleModel(v, hRef.current); v.render() })
        mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] })
        ro = new ResizeObserver(() => { v.resize(); v.render() })
        ro.observe(host.current)
      } catch (e: any) { if (!dead) { setBoot('err'); setBootErr(String(e?.message || e).slice(0, 160)) } }
    })()
    return () => {
      dead = true; ro?.disconnect(); mo?.disconnect()
      try { v?.clear() } catch {}
      viewer.current = null
      if (host.current) host.current.innerHTML = ''
    }
  }, [d?.molblock, ok])

  useEffect(() => { const v = viewer.current; if (v) { styleModel(v, showH); v.render() } }, [showH])

  const limits = d?.limits || FALLBACK_3D
  return <div className="mol3d">
    {st.s === 'load' && <MolSlot w={4} h={3}><span className="writing">Building a 3D conformer<i>.</i><i>.</i><i>.</i></span></MolSlot>}
    {st.s !== 'load' && !ok && <MolSlot w={4} h={3} na>{failReason(st) || 'no 3D structure available'}</MolSlot>}
    {ok && <>
      <div className="mol3d-host" ref={host} style={{ height }} aria-label={`3D structure of ${d.drug || drug}`} />
      <div className="mol3d-bar">
        <span className="muted">{boot === 'loading' ? 'loading 3D viewer...' : boot === 'err' ? `3D viewer failed: ${bootErr}` : 'drag to rotate, scroll to zoom'}</span>
        <button className={'ghost sm' + (showH ? ' on' : '')} aria-pressed={showH} onClick={() => setShowH((x) => !x)}>hydrogens</button>
      </div>
      {d.mmff_converged === false && <p className="mol-note">The force-field minimisation did not converge, so this geometry is approximate.</p>}
    </>}
    {/* always on screen, in every state: this is what stops a rotating model being read as a binding pose */}
    <p className="limits"><span>Limits</span>{limits}</p>
  </div>
}

/* ───────────────────────── lightbox for one molecule ───────────────────────── */
/** 900 x 700 where there is room, smaller (same aspect) on a narrow window, so the re-fetch is never wider than the dialog. */
const bigSize = () => { const w = Math.max(480, Math.min(900, Math.floor(window.innerWidth * 0.86))); return [w, Math.round(w * 700 / 900)] as const }

function MolLightbox({ drug, smarts, mode0, onClose }: { drug: string; smarts?: string; mode0: '2d' | '3d'; onClose: () => void }) {
  const [mode, setMode] = useState(mode0)
  const [[w, h]] = useState(bigSize)
  const st = useDepict(drug, smarts, w, h)
  const d = st.d?.ok ? st.d : null
  return <Modal title={d?.drug || drug} onClose={onClose} bar={<ModeToggle mode={mode} onMode={setMode} />}>
    {mode === '2d'
      ? (st.s === 'load' ? <MolSlot w={w} h={h}><span className="writing">Drawing at {w} x {h}<i>.</i><i>.</i><i>.</i></span></MolSlot>
        : !d ? <MolSlot w={w} h={h} na>{failReason(st) || 'no structure available'}</MolSlot>
        : <Svg svg={d.svg} />)
      : <Molecule3D drug={drug} height={Math.min(560, h)} />}
    {d && <dl className="mol-meta">
      <div><dt>SMILES</dt><dd><Smiles value={d.smiles} /></dd></div>
      <div><dt>Heavy atoms</dt><dd>{d.n_atoms}</dd></div>
      {smarts && <div><dt>Highlighted</dt><dd>{(d.highlighted || []).length} atoms matching a substructure</dd></div>}
      {mode === '2d' && d.limits && <div><dt>Limits</dt><dd><p className="limits flat">{d.limits}</p></dd></div>}
    </dl>}
    <p className="mol-note">A computational depiction. It is a hypothesis aid, never clinical advice.</p>
  </Modal>
}

/* ───────────────────────── the toggle and the component ───────────────────────── */
export function ModeToggle({ mode, onMode }: { mode: '2d' | '3d'; onMode: (m: '2d' | '3d') => void }) {
  return <div className="seg sm" role="group" aria-label="2D or 3D structure">
    {(['2d', '3d'] as const).map((m) => <button key={m} className={mode === m ? 'on' : ''} aria-pressed={mode === m} onClick={() => onMode(m)}>{m.toUpperCase()}</button>)}
  </div>
}

/**
 * The 2D depiction of one drug (default), with a quiet 2D / 3D toggle and click-to-enlarge.
 * `smarts` highlights a substructure; pass it only when something real supplies one.
 */
export function Molecule({ drug, smarts, w = 340, h = 260, label, toggle = true, mode: mode0 = '2d', compact }:
  { drug: string; smarts?: string; w?: number; h?: number; label?: ReactNode; toggle?: boolean; mode?: '2d' | '3d'; compact?: boolean }) {
  const [mode, setMode] = useState(mode0)
  const [open, setOpen] = useState(false)
  const st = useDepict(drug, smarts, w, h)
  const d = st.d?.ok ? st.d : null
  return <figure className={'mol' + (compact ? ' compact' : '') + (mode === '3d' ? ' is3d' : '')}>
    <div className="mol-bar">
      <span className="mol-name">{label ?? ''}</span>
      <span className="mol-actions">
        {toggle && <ModeToggle mode={mode} onMode={setMode} />}
        {(mode === '3d' || d) && <button className="ghost sm mol-enl" onClick={() => setOpen(true)} aria-label={`Enlarge the structure of ${drug}`}>Enlarge</button>}
      </span>
    </div>
    {mode === '2d'
      ? st.s === 'load' ? <MolSlot w={w} h={h}><span className="writing">Drawing<i>.</i><i>.</i><i>.</i></span></MolSlot>
        : !d ? <MolSlot w={w} h={h} na>{failReason(st) || 'no structure available'}</MolSlot>
        : <button className="mol-hit" onClick={() => setOpen(true)} title="Click to enlarge" aria-label={`Structure of ${d.drug || drug}. Click to enlarge.`}><Svg svg={d.svg} /></button>
      : <Molecule3D drug={drug} height={compact ? 220 : 260} />}
    {open && <MolLightbox drug={drug} smarts={smarts} mode0={mode} onClose={() => setOpen(false)} />}
  </figure>
}
