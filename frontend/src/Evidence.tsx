import { useState } from 'react'
import { ChannelBars, FLAG_LABEL, Status } from './Candidates'
import { Mention, Meter, candidateClaim } from './entities'
import { api } from './api'
import { Molecule } from './Molecule'

const SEC: [string, string, string][] = [
  ['genes', 'Disease genes the drug targets', 'Gene'], ['ppi_bridges', 'Interactome bridges to disease genes', 'Gene'],
  ['pathway', 'Shared Reactome pathways', 'Pathway'], ['go_bp', 'Shared GO biological processes', 'BiologicalProcess'],
  ['go_mf', 'Shared GO molecular functions', 'MolecularFunction'], ['go_cc', 'Shared GO cellular components', 'CellularComponent'],
  ['tissue', 'Shared tissue / anatomy', 'Anatomy'], ['phenotypes_treated', 'Disease symptoms the drug is indicated for', 'Phenotype'],
  ['phenotypes_caused', 'Disease symptoms the drug CAUSES (counter-evidence)', 'Phenotype'],
  ['phenotypes_contra', 'Symptoms where the drug is contraindicated', 'Phenotype'],
  ['similar_diseases_treated', 'Similar diseases where the drug is already used', 'Disease'],
  ['exposures', 'Environmental exposures linked to the disease', 'Exposure'],
]

/** `screen` is the offline result the ranker already attached to every candidate - seven tools at ~3.5 ms a
 *  molecule, including the three ADMET ones. The button adds only the two that need the network (measured
 *  ChEMBL binding, target structure). Nothing is hidden behind a click; clicking only goes deeper. */

/** ADMET, grouped the way a pharmacologist reads it. Shown as the tools' own verdicts rather than a letter
 *  score, because that is all we can honestly compute: an alert is a substructure match and a route is not
 *  a quality judgement. Axes with nothing to say are omitted, never shown empty. */
export function Admet({ admet }: { admet?: Record<string, Record<string, string>> }) {
  const axes = Object.entries(admet || {}).filter(([, v]) => v && Object.keys(v).length)
  if (!axes.length) return null
  return <div className="admet">
    <div className="admet-h">ADMET <small>absolute molecular criteria - no graph, no reference set</small></div>
    {axes.map(([axis, tools]) => <div key={axis} className="admet-row">
      <span className="admet-k">{axis}</span>
      <span className="admet-v">{Object.values(tools).join(' · ')}</span>
    </div>)}
  </div>
}
/** One physics tool, with the three things that make it honest: what it concluded, how accurate that kind of
 *  conclusion has been on labelled cases, and the limits. `limits` is always rendered when the tool returns
 *  one - it is part of the contract, not decoration. Shared by the Why panel and the Physics view. */
export function ToolCard({ k, t }: { k: string; t: any }) {
  return <div className="tool">
    <div className="tool-h"><b>{t.label || k}</b><span className={'tag ' + (t.kind === 'measured' ? 'ph' : 'inv')}>{t.kind}</span></div>
    {t.ok === false ? <div className="muted">{t.verdict || t.reason || 'unavailable for this pair'}</div> : <>
      <div className="tool-v">{t.verdict}</div>
      {typeof t.score === 'number' && <Meter v={t.score} label="tool score" value={t.score.toFixed(2)} />}
      {t.measured_accuracy && <div className="acc">Measured accuracy on {t.measured_accuracy.task}: <b>{t.measured_accuracy.correct}/{t.measured_accuracy.n}</b>
        {t.measured_accuracy.misses && Object.keys(t.measured_accuracy.misses).length > 0 && <> · misses: {Object.entries(t.measured_accuracy.misses).map(([n, why]) => `${n} (${why})`).join('; ')}</>}
        {t.measured_accuracy.weights_vote === false && <> · <span className="muted">does not carry a vote in the adjudicated score</span></>}</div>}
    </>}
    {t.limits && <p className="limits"><span>Limits</span>{t.limits}</p>}
  </div>
}
function Physics({ drug, disease, screen }: { drug: string; disease: string; screen?: any }) {
  const [st, setSt] = useState<{ s: 'idle' | 'load' | 'ok' | 'err'; d?: any; e?: string }>({ s: 'idle' })
  const run = async () => { setSt({ s: 'load' }); try { setSt({ s: 'ok', d: await api.physics(drug, disease) }) } catch (e: any) { setSt({ s: 'err', e: String(e.message || e).slice(0, 160) }) } }
  const a = st.d?.adjudication
  return <div className="sec physics">
    <h5>Physical plausibility <small>independent of the graph model</small></h5>
    {st.s !== 'ok' && screen && !screen.checkable && <div className="adj">
      <p className="muted"><b>Not assessable by physical chemistry.</b> {screen.reason}</p>
    </div>}
    {st.s !== 'ok' && screen?.checkable && <div className="adj">
      <Meter v={screen.score} label={screen.verdict} value={screen.score?.toFixed(2)} />
      <div className="muted">offline screen · {screen.agreement} · confidence {screen.confidence?.toFixed(2)}</div>
      {screen.flags?.map((f: string) => <div key={f} className="warn">{f}</div>)}
      <Admet admet={screen.admet} />
      {Object.entries(screen.tools || {}).map(([k, t]: any) => <div key={k} className="tool-v sm">
        <b>{k}</b>: {t.ok === false ? <span className="muted">{t.reason}</span> : t.verdict}</div>)}
    </div>}
    {st.s === 'idle' && <><button className="ghost sm" onClick={run}>Add measured binding &amp; structure</button> <span className="muted">about 3 seconds · queries ChEMBL and AlphaFold</span></>}
    {st.s === 'load' && <p className="muted"><span className="writing">Querying ChEMBL and AlphaFold<i>.</i><i>.</i><i>.</i></span></p>}
    {st.s === 'err' && <p className="err inline">{st.e}</p>}
    {st.s === 'ok' && a && <>
      <div className="adj">
        <Meter v={a.score} label={a.verdict} value={a.score.toFixed(2)} />
        <div className="muted">{a.n_tools} tools · confidence {a.confidence} · disagreement {a.disagreement}</div>
        {/conflict/i.test(a.agreement) && <div className="warn conflict">{a.agreement}</div>}
      </div>
      {Object.entries(st.d.tools || {}).map(([k, t]: any) => <ToolCard key={k} k={k} t={t} />)}
    </>}
  </div>
}

/** The independent second stage. It judges the MOLECULE and its fit to the disease using signals the
 *  ranker never sees, and is deliberately stripped of every popularity feature, so agreement between the
 *  two is informative rather than circular. Disagreement is the interesting case and is styled as such. */
function Verification({ v }: { v?: any }) {
  if (!v) return null
  const cls = v.verdict === 'agree' ? 'ok' : 'warn'
  return <div className="sec">
    <h5>Second opinion <small>independent verifier, no graph popularity in it</small></h5>
    <div className={'verif ' + v.verdict}>
      <div className="verif-h"><b className={cls === 'ok' ? '' : 'dis'}>{v.reading || v.verdict}</b></div>
      <div className="kv">
        <span>verifier probability <b>{v.probability?.toFixed(3)}</b></span>
        <span>combined <b>{v.combined?.toFixed(3)}</b></span>
        <span>gap <b>{v.gap_log10?.toFixed(2)}</b> log10</span>
        <span>confidence <b>{v.confidence?.toFixed(2)}</b></span>
      </div>
      {v.limits && <p className="limits"><span>Limits</span>{v.limits}</p>}
    </div>
  </div>
}

export default function Evidence({ c, disease, onNode }: { c: any; disease?: string; onNode?: (id: string, name: string) => void }) {
  if (!c) return <p className="muted">Pick a candidate to see every layer of evidence behind its score.</p>
  const e = c.evidence || {}; const claim = candidateClaim(c, { drug: c.drug, disease })
  return <div className="why">
    <h4 className="why-t"><Mention name={c.drug} type="Drug" claims={[claim]} /> <span className="tags"><Status c={c} /></span></h4>
    <div className="kv">
      <span>calibrated P <b>{(c.probability * 100).toFixed(2)}%</b></span>
      <span>after penalties <b>{(c.adjusted_probability * 100).toFixed(2)}%</b></span>
      <span>outranks <b>{((c.conformal_pct ?? 0) * 100).toFixed(0)}%</b> of known true indications</span>
      <span>decision <b>{c.decision}</b></span>
    </div>
    <div className="why-mol"><Molecule key={c.drug} drug={c.drug} w={300} h={220} compact label="Structure" /></div>
    {Object.keys(c.flags || {}).length > 0 && <div className="flags">
      <h5>Confounders detected</h5>
      {Object.entries(c.flags).map(([k, v]: any) => <div key={k} className="warn"><b>{FLAG_LABEL[k] || k}:</b> {v}</div>)}
      <p className="muted">Trust factor {c.trust} applied to the probability.</p></div>}
    <h5>Evidence channels</h5>
    <ChannelBars channels={c.channels || {}} />
    {SEC.map(([k, label, type]) => {
      const v = e[k]; if (!v || !v.length) return null
      return <div key={k} className="sec"><h5>{label}</h5>
        {v.map((x: any, i: number) => {
          const nm = x.name || x.disease_gene || x.via_target
          return <div key={i} className="erow">
            {k === 'ppi_bridges'
              ? <><Mention name={x.via_target} type="Gene" claims={[]} onActivate={onNode && x.id ? () => onNode(x.id, x.via_target) : undefined} /> <span className="rel"><i>→</i></span> <Mention name={x.disease_gene} type="Gene" claims={[]} /></>
              : <Mention name={nm} type={type} claims={[]} onActivate={onNode && x.id ? () => onNode(x.id, nm) : undefined} />}
            {x.disease_assoc !== undefined && <em> assoc {x.disease_assoc}</em>}
            {x.promiscuity !== undefined && <em className="muted"> · in {x.promiscuity} diseases</em>}
            {x.similarity !== undefined && <em> sim {x.similarity}</em>}
            {x.drug_target && <em className="muted"> · via {x.drug_target}</em>}
            {x.shared_disease_genes?.length > 0 && <em className="muted"> · shares {x.shared_disease_genes.join(', ')}</em>}
            {x.assoc !== undefined && <em> assoc {x.assoc}</em>}
          </div>
        })}</div>
    })}
    {!Object.values(e).some((v: any) => v?.length) && <p className="muted">No layer-level evidence: this candidate is carried by the learned model and the transfer channels alone.</p>}
    <Verification v={c.verification} />
    {disease && <Physics key={c.drug + disease} drug={c.drug} disease={disease} screen={c.physics} />}
  </div>
}
