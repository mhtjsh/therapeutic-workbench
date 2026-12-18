import { useState, useMemo } from 'react'
import { Mention, candidateClaim } from './entities'

const DEC: Record<string, string> = { PRIORITISE: 'go', WATCHLIST: 'mid', DISCARD: 'no' }
export const CH_LABEL: Record<string, string> = {
  gene_direct: 'targets are disease genes', ppi_proximity: 'targets next to disease genes (interactome)',
  pathway: 'shared Reactome pathways', go_bp: 'shared GO process', go_mf: 'shared GO function',
  go_cc: 'shared GO component', tissue: 'expressed in disease tissue', pheno_treat: 'treats the symptoms',
  pheno_adr: 'CAUSES the symptoms (counter-evidence)', dis_transfer: 'used in similar diseases',
  drug_transfer: 'similar to drugs that treat it', exposure: 'linked environmental exposure', txgnn: 'TxGNN graph model',
}
export const FLAG_LABEL: Record<string, string> = {
  degree_prior: 'popularity', ontology_leak: 'ontology leak', comorbidity: 'comorbidity',
  hub_gene: 'hub gene', single_source: 'one source', single_channel: 'one channel',
  adr_conflict: 'causes symptoms', contraindicated: 'contraindicated',
}

export function Status({ c }: { c: any }) {
  return <>
    {c.approved && <span className="tag ok" title={`Approved drug · max clinical phase ${c.max_phase} · ${c.n_indications} existing indications`}>Approved</span>}
    {!c.approved && c.max_phase > 0 && <span className="tag ph" title="highest clinical trial phase reached">Ph {c.max_phase}</span>}
    {!c.approved && !c.max_phase && <span className="tag inv" title="investigational / preclinical">Investigational</span>}
    {c.withdrawn && <span className="tag bad" title="withdrawn from market">Withdrawn</span>}
    {c.black_box && <span className="tag warn" title="carries a black-box warning">Black box</span>}
  </>
}

export function ChannelBars({ channels }: { channels: Record<string, number> }) {
  const on = Object.entries(channels).filter(([, v]) => Math.abs(v) >= 1).sort((a, b) => b[1] - a[1])
  if (!on.length) return <span className="muted">no channel above noise</span>
  const max = Math.max(...on.map(([, v]) => Math.abs(v)))
  return <div className="bars">{on.map(([k, v]) => (
    <div key={k} className="crow" title={`${CH_LABEL[k] || k}: z = ${v.toFixed(2)}`}>
      <span className="cname">{k}</span>
      <div className="ctrack"><i className={v < 0 ? 'neg' : ''} style={{ width: `${(Math.abs(v) / max) * 100}%` }} /></div>
      <em>{v.toFixed(1)}</em>
    </div>))}</div>
}

/** The always-on physical screen, shown for EVERY candidate.
 *
 * Physics is the last stage of this pipeline, so a candidate that ships without it has skipped the step that
 * makes the ranking more than graph topology. When it cannot be computed - a biologic, or no structure in
 * the graph - that is stated, never left blank: silence next to a drug reads as a bad verdict, and for an
 * inflammatory disease the strongest candidates are exactly the antibodies this tool cannot judge. */
export function PhysChip({ p }: { p: any }) {
  if (!p) return null
  if (!p.checkable) return <span className="pill na" title={p.reason}>physics n/a</span>
  const tone = p.score >= 0.6 ? 'ok' : p.score >= 0.35 ? 'mid' : 'bad'
  const conflict = /CONFLICT/i.test(p.agreement || '')
  return <span className={'pill phys ' + tone} title={`${p.verdict} (${p.score?.toFixed(2)})` +
    (p.flags?.length ? ' — ' + p.flags.join('; ') : '') + (p.agreement ? ' — ' + p.agreement : '')}>
    phys {p.score?.toFixed(2)}{conflict ? ' ⚠' : ''}</span>
}

type Sort = 'rank' | 'p' | 'adj' | 'name'
export default function Candidates({ data, sel, onPick }: { data: any; sel: any; onPick: (c: any) => void }) {
  const [filter, setFilter] = useState<'all' | 'approved' | 'PRIORITISE' | 'clean' | 'plausible'>('all')
  const [sort, setSort] = useState<Sort>('rank')
  const byDisease = data?.disease !== undefined  // ranking drugs for a disease (else: ranking diseases for a drug)
  const nm = (c: any): string => (byDisease ? c.drug : c.disease) || ''
  const rows = useMemo(() => {
    let r = [...(data?.candidates || [])]
    if (filter === 'approved') r = r.filter((c) => c.approved)
    if (filter === 'PRIORITISE') r = r.filter((c) => c.decision === 'PRIORITISE')
    if (filter === 'clean') r = r.filter((c) => !Object.keys(c.flags || {}).length)
    if (filter === 'plausible') r = r.filter((c) => !c.physics?.checkable || (c.physics?.score ?? 0) >= 0.35)
    if (sort === 'p') r.sort((a, b) => b.probability - a.probability)
    if (sort === 'adj') r.sort((a, b) => b.adjusted_probability - a.adjusted_probability)
    if (sort === 'name') r.sort((a, b) => nm(a).localeCompare(nm(b)))
    return r
  }, [data, filter, sort])
  if (!data) return <div className="empty"><p>Enter a disease above and press <b>Rank</b> to score all 14,920 drugs against it.</p></div>
  if (data.loading) return <div className="skels" aria-busy="true" aria-label="ranking candidates">{Array.from({ length: 9 }, (_, i) => <div key={i} className="skelrow" style={{ animationDelay: `${i * 60}ms` }}><i className="skel s0" /><i className="skel s2" /><i className="skel s0" /></div>)}</div>
  if (data.error) return <p className="muted pad">{data.error}{data.alternatives?.length ? ` — did you mean ${data.alternatives.map((a: any) => a.name).join(', ')}?` : ''}</p>
  const nApproved = (data.candidates || []).filter((c: any) => c.approved).length
  return <>
    <div className="subbar">
      {byDisease
        ? <span className="muted">{data.n_known_drugs} already indicated · {data.excluded_ontology_family} ontology neighbours excluded · <b>{nApproved}</b> approved in list</span>
        : <span className="muted">{data.n_known_diseases} diseases already indicated · {data.excluded_measurement_traits} measurement traits excluded</span>}
    </div>
    <div className="subbar">
      <div className="chips">
        {(byDisease ? ['all', 'approved', 'PRIORITISE', 'clean', 'plausible'] as const : ['all', 'PRIORITISE', 'clean', 'plausible'] as const).map((f) => (
          <button key={f} className={'fchip' + (filter === f ? ' on' : '')} onClick={() => setFilter(f)}
                  title={f === 'clean' ? 'no confounder flags' : f === 'approved' ? 'already-approved drugs only'
                    : f === 'plausible' ? 'drops candidates the physical screen calls implausible; keeps those it cannot judge' : ''}>
            {f === 'PRIORITISE' ? 'prioritised' : f}</button>))}
      </div>
      <select value={sort} onChange={(e) => setSort(e.target.value as Sort)} title="sort">
        <option value="rank">model rank</option><option value="adj">adjusted P</option>
        <option value="p">raw P</option><option value="name">name</option></select>
    </div>
    <div className="table-wrap"><table className="cand"><thead><tr>
      <th>#</th><th>{byDisease ? 'Drug' : 'Disease'}</th><th title="calibrated probability that this is a true indication">P</th>
      <th title="after confounder penalties">adj</th><th>flags</th></tr></thead>
      <tbody>{rows.map((c: any, i: number) => <tr key={nm(c) + i} data-row className={(byDisease ? sel?.drug : sel?.disease) === nm(c) ? 'sel' : ''} onClick={() => onPick(c)} aria-selected={(byDisease ? sel?.drug : sel?.disease) === nm(c)}>
        <td className="ix">{i + 1}</td>
        <td className="nm"><div className="dname"><Mention plain name={nm(c)} type={byDisease ? 'Drug' : 'Disease'} claims={[candidateClaim(c, byDisease ? { disease: data.disease } : { drug: data.drug })]} /></div><div className="tags">{byDisease && <Status c={c} />}<span className={'dec ' + DEC[c.decision]}>{c.decision[0] + c.decision.slice(1).toLowerCase()}</span></div></td>
        <td><div className="bar"><i style={{ width: `${Math.min(100, c.probability * 200)}%` }} /><em>{(c.probability * 100).toFixed(1)}</em></div></td>
        <td className="num">{(c.adjusted_probability * 100).toFixed(1)}</td>
        <td className="fl"><PhysChip p={c.physics} />{Object.keys(c.flags || {}).map((f) => <span key={f} className="pill bad" title={c.flags[f]}>{FLAG_LABEL[f] || f}</span>)}</td>
      </tr>)}</tbody></table></div>
    <p className="caveat">Computational <b>hypotheses</b>, not clinical advice. P is calibrated against held-out
      indications (ECE {data.report?.ece_calibrated?.toFixed(5) ?? '—'}); it is not a probability of clinical success.</p>
  </>
}
