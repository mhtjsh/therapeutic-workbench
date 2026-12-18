import { ReactNode } from 'react'

/**
 * The query is the thing you came to use, so it lives in the content, not in the title bar.
 *
 *   hero   the Answer page before anything has been asked: a large field with Run attached, sitting in the
 *          flow of the page under the headline. The mode switch and the "rank a disease directly" control sit
 *          quietly beneath it.
 *   strip  every other state (an answer on screen, the Workbench, the Physics view): one normal-sized row at
 *          the top of the content area, outside the scrolling region, so it can never be scrolled away.
 *
 * Both render the same controls with the same labels and test ids (`aria-label="question"`,
 * `data-testid="entity"`, `data-testid="rank"`). This is a module-level component on purpose: defined inside
 * App it would be a new component type every render and the field would lose focus on each keystroke.
 */
export type QueryBarProps = {
  variant: 'hero' | 'strip'
  mode: 'ask' | 'cypher'; setMode: (m: 'ask' | 'cypher') => void
  question: string; setQuestion: (q: string) => void; onAsk: () => void
  ent: string; setEnt: (e: string) => void
  entKind: 'disease' | 'drug'; setEntKind: (k: 'disease' | 'drug') => void
  onRank: () => void
  templates: { intent: string }[]; onTemplate: (intent: string) => void
  onRunCypher: () => void; onPlot: () => void
  busy: string
  editor?: ReactNode
}

export default function QueryBar(p: QueryBarProps) {
  const hero = p.variant === 'hero'
  const modeSw = <div className="tabs seg" role="group" aria-label="mode">
    <button className={p.mode === 'ask' ? 'on' : ''} aria-pressed={p.mode === 'ask'} onClick={() => p.setMode('ask')}>Ask</button>
    <button className={p.mode === 'cypher' ? 'on' : ''} aria-pressed={p.mode === 'cypher'} onClick={() => p.setMode('cypher')}>Cypher</button></div>
  const status = <div className="qstatus" role="status" aria-live="polite">
    {p.busy && <span className="busy"><i className="spin" aria-hidden="true" />{p.busy}</span>}</div>

  const field = p.mode === 'ask'
    ? <div className="qfield">
        <input value={p.question} aria-label="question" onChange={(e) => p.setQuestion(e.target.value)}
               onKeyDown={(e) => e.key === 'Enter' && p.onAsk()} autoFocus={hero}
               placeholder="Write a question, e.g. What are the targets of imatinib?" />
        <button className="primary" onClick={p.onAsk}>Run</button>
      </div>
    : <div className="qfield cypher">
        <select aria-label="query template" onChange={(e) => p.onTemplate(e.target.value)}>
          <option>Template…</option>{p.templates.map((t) => <option key={t.intent} value={t.intent}>{t.intent}</option>)}</select>
        <span className="qgrow" />
        <button className="ghost" onClick={p.onPlot}>Plot on graph</button>
        <button className="primary" onClick={p.onRunCypher}>Run</button>
      </div>

  const rank = <div className="qrank">
    {hero && <span>or rank every drug for a disease</span>}
    <input className="entity" data-testid="entity" aria-label="entity to rank" value={p.ent} onChange={(e) => p.setEnt(e.target.value)}
           onKeyDown={(e) => e.key === 'Enter' && p.onRank()}
           placeholder={p.entKind === 'disease' ? 'rank drugs for a disease…' : 'rank new uses for a drug…'} />
    <select value={p.entKind} aria-label="entity kind" onChange={(e) => p.setEntKind(e.target.value as any)}><option value="disease">disease</option><option value="drug">drug</option></select>
    <button data-testid="rank" onClick={p.onRank}>Rank</button>
  </div>

  if (hero) return <div className="qhero" role="search">
    {field}
    {p.editor}
    <div className="qmeta">{modeSw}{rank}</div>
    {status}
  </div>

  return <div className="qstrip" role="search"><div className="qin">
    {modeSw}{field}{p.mode === 'ask' && <><span className="vr" aria-hidden="true" />{rank}</>}{status}
    {p.editor}
  </div></div>
}
