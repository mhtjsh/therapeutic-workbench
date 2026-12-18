import { ReactNode, useEffect, useMemo, useState } from 'react'
import { api } from './api'
import { Molecule } from './Molecule'
import { ClaimRow, Lexicon, Mention, Meter, RefChip, Rich, TypeLegend } from './entities'

const INTENT_LABEL: Record<string, string> = {
  drug_targets: 'Drug targets', drug_metabolism: 'Drug metabolism', drug_indications: 'Drug indications', drug_contraindications: 'Contraindications',
  drug_side_effects: 'Side effects', drug_interactions: 'Drug interactions', disease_drugs: 'Treatments', disease_genes: 'Disease genes',
  disease_phenotypes: 'Disease phenotypes', phenotype_genes: 'Phenotype genes', phenotype_drugs: 'Phenotype drugs', gene_diseases: 'Gene diseases',
  gene_drugs: 'Gene drugs', gene_pathways: 'Gene pathways', pathway_genes: 'Pathway genes', gene_interactors: 'Interactors', shared_targets: 'Shared targets',
  repurpose_for_disease: 'Repurposing hypotheses', repurpose_for_drug: 'Repurposing hypotheses', connection: 'Connection', entity_info: 'Entity',
  shared_genes: 'Shared genes', shared_drugs: 'Shared drugs', multi_target_drugs: 'Multi-target drugs', pair_check: 'Pair check', target_class_drugs: 'Target class',
  drug_composition: 'Composition',
  drug_for_disease: 'Drug–disease check', drug_causes_condition: 'Adverse effect check',
}
const EXAMPLES = ['semaglutide is used for which diseases other than obesity and sugar?', 'best drug for IBD from cardiac pathology', 'which genes are linked to fits?',
  'which compound does montelukast contain as the lead molecule?', 'is aspirin contraindicated in asthma?', 'drugs that could be repurposed for alzheimers excluding donepezil']


function Composition({ comp }: { comp: any }) {
  const [hl, setHl] = useState<Record<number, string>>({})
  if (!comp?.parents?.length) return null
  return <section className="comp" aria-label="composition">
    {comp.parents.map((p: any, i: number) => {
      const lead = [...p.forms].sort((a: any, b: any) => a.name.length - b.name.length)[0]?.name || ''
      return <div className="comp-card" key={i}>
        <Molecule drug={lead} smarts={hl[i]} w={320} h={240} label={<span>Lead molecule · {lead.toLowerCase()}</span>} />
        <div className="comp-body">
          <div className="comp-k">Parent molecule</div>
          <div className="comp-v">{p.parent_formula} · MW {p.parent_mw} · {p.rings} rings · {p.stereocentres} stereocentre{p.stereocentres === 1 ? '' : 's'}</div>
          <div className="comp-k">Forms in the graph</div>
          <ul className="comp-forms">{p.forms.map((f: any) => <li key={f.id}><b>{f.name.toLowerCase()}</b> <span>{f.id}</span>{f.counter_ions?.length ? <em> salt · counter-ion {f.counter_ions.join(', ')}</em> : f.counter_ions === null ? <em> same skeleton</em> : <em> parent</em>}</li>)}</ul>
          <div className="comp-k">Defining groups <span className="comp-hint">click to highlight on the structure</span></div>
          <div className="comp-chips">{p.groups.map((g: any) => <button key={g.group} className={'chip' + (hl[i] === g.smarts ? ' on' : '')} title={'SMARTS ' + g.smarts} onClick={() => setHl({ ...hl, [i]: hl[i] === g.smarts ? '' : g.smarts })}>{g.group}{g.count > 1 ? ` ×${g.count}` : ''}</button>)}</div>
          <p className="mol-note">Computed by RDKit from the graph's own structures. The counter-ion is formulation, not the active part. Excipients are not in the graph.</p>
        </div>
      </div>
    })}
  </section>
}

export default function Answer({ res, summarizing, lex, onExample, composer }: {
  res: any; summarizing: boolean; lex: Lexicon; onExample: (q: string) => void; composer: ReactNode }) {
  const [lit, setLit] = useState<any>(null)
  const [litFor, setLitFor] = useState('')
  const [all, setAll] = useState(false)
  const [flash, setFlash] = useState<number | null>(null)
  const st = res?.statement
  const pair = res?.entities?.length >= 1 ? res.entities : []
  useEffect(() => { setLit(null); setLitFor(''); setAll(false) }, [res?.question])

  const fetchLit = async (drug: string, disease: string) => {
    setLitFor(`${drug} + ${disease}`); setLit({ loading: true })
    try { setLit(await api.corroborate(drug, disease)) } catch (e: any) { setLit({ error: String(e).slice(0, 200) }) }
  }
  const cite = (n: number) => {
    setAll(true); setFlash(n)
    requestAnimationFrame(() => document.getElementById(`claim-${n}`)?.scrollIntoView({ block: 'center', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' }))
    window.setTimeout(() => setFlash(null), 1600)
  }
  const claims = lex.claims
  const shown = all ? claims : claims.slice(0, 6)
  const itemEntries = useMemo(() => (st?.items || []).map((n: string) => lex.map.get(n.toLowerCase())).filter(Boolean), [st, lex])

  if (!res) return <div className="answer-empty">
    <div className="eyebrow">Therapeutic Workbench</div>
    <h1 className="a-title">Every hypothesis, <em>held to account.</em></h1>
    <p className="lede">Ask in plain language. Every answer is assembled from evidence rather than generated
      from memory, so it cannot invent a fact.</p>
    {composer}
    <div className="try">
      <span className="try-k">Try one of these</span>
      <div className="examples" role="list">
        {EXAMPLES.map((q) => <button key={q} role="listitem" className="example" onClick={() => onExample(q)}><span>{q}</span><i aria-hidden="true">↵</i></button>)}
      </div>
    </div>
    <div className="how">
      <p className="lede">Then it has to earn its place. Each candidate is ranked against all 14,920 drugs,
        screened for the ways a knowledge graph quietly misleads, and tested against the chemistry of the
        molecule itself.</p>
      <p className="lede">What comes back is a probability that means what it says — and a straight account of
        what it doesn't.</p>
      <p className="lede sub">Hover any term to see which database asserted it, which trial tested it, and how
        far to trust it. Click it to follow the claim into the graph. Everything here is a computational
        hypothesis, never clinical advice.</p>
    </div>
  </div>

  return <div className="answer">
    <header className="a-head">
      <div className="eyebrow">{INTENT_LABEL[res.intent] || res.intent}<span> · {res.rows} graph record{res.rows === 1 ? '' : 's'} · {res.route}</span></div>
      <h1 className={"a-title" + ((st?.headline || "").length < 64 ? " wide" : "")}><Rich text={st?.headline || "—"} lex={lex} /></h1>
      {st?.body?.filter((b: string) => b && !/^Caveats: ?$/.test(b) && !(itemEntries.length > 2 && /^(They are|They include|Top candidates|Targets|Strongest|Candidates)\b/.test(b))).map((b: string, i: number) => <p key={i} className="a-body"><Rich text={b} lex={lex} /></p>)}
      {itemEntries.length > 0 && <div className="itemwrap" aria-label="answer entities">
        {itemEntries.map((e: any) => {
          const ph = e.claims.map((c: any) => c.phase).filter((x: any) => x != null); const p = ph.length ? Math.max(...ph) : null
          const h = e.claims.find((c: any) => c.hyp)?.hyp
          return <Mention key={e.ref.name} pill name={e.ref.name} type={e.ref.type} claims={e.claims}
            extra={p != null ? <span className="em-x">Ph {p}</span> : h?.p !== undefined ? <span className="em-x">{h.p.toFixed(0)}%</span> : undefined} />
        })}
      </div>}
      <TypeLegend types={lex.types} />
    </header>
    {res.intent === 'drug_composition' && <Composition comp={res.extra?.composition} />}

    <section>
      <h2 className="s-h">Where this came from <small>{claims.length} record{claims.length === 1 ? '' : 's'}. Click any name to see it in the graph.</small></h2>
      <div className="claims">
        {shown.map((c, i) => <div key={c.id} className={'claim-wrap' + (flash === i + 1 ? ' flash' : '')}><ClaimRow claim={c} lex={lex} index={i} /></div>)}
      </div>
      {claims.length > 6 && <button className="more" onClick={() => setAll((x) => !x)}>{all ? 'Show fewer' : `Show all ${claims.length}`}</button>}
      {!claims.length && <p className="muted">No records found in OptimusKG. Absence in the graph is not absence in reality.</p>}
    </section>

    <section>
      <h2 className="s-h">Model narrative <small>TxGemma-9B, restricted to the records above</small></h2>
      {res.answer ? <div className="narr"><Rich text={res.answer} lex={lex} onCite={cite} /></div>
        : <p className="muted">{summarizing ? <span className="writing">Writing<i>.</i><i>.</i><i>.</i></span> : 'Not requested.'}</p>}
      {(res.warnings || []).length > 0 && <div className="warns">{res.warnings.map((w: string, i: number) => <div key={i} className="warn">{w}</div>)}</div>}
    </section>

    <section>
      <h2 className="s-h">External check <small>papers and trials the model never saw</small></h2>
      <div className="chipwrap">
        {pair.map((e: any) => <Mention key={e.resolved} pill name={e.resolved} type={e.type} claims={lex.map.get(e.resolved.toLowerCase())?.claims || []} />)}
        {(st?.items || []).slice(0, 6).map((it: string) => {
          const ent = pair[0]?.resolved; if (!ent) return null
          const isDis = pair[0]?.type === 'Disease'
          const drug = isDis ? it : ent, disease = isDis ? ent : it
          return <button key={it} className="chip big" onClick={() => fetchLit(drug, disease)}>Check {it}</button>
        })}
      </div>
      {lit?.loading && <p className="muted">Searching PubMed and ClinicalTrials.gov…</p>}
      {lit?.error && <p className="err inline">{lit.error}</p>}
      {lit?.corroboration && <div className="corr">
        <h3>{litFor}</h3>
        <Meter v={lit.corroboration.score} label="External corroboration" value={`${(lit.corroboration.score * 100).toFixed(0)}%`} />
        <div className="kv">
          <span>novelty <b>{lit.corroboration.novelty}</b></span>
          <span>in the graph <b>{lit.kg_edge_exists ? 'yes' : 'no'}</b></span>
          <span>{lit.corroboration.n_pubmed} papers · {lit.corroboration.n_trials} trials ({lit.corroboration.n_active_trials} active)</span>
        </div>
        <p className="muted">{lit.corroboration.verdict}. {lit.corroboration.note}</p>
        {lit.corroboration.top_trials?.map((t: any) => <div key={t.nct} className="erow">
          <span className="tag ph">{t.phase || 'n/a'}</span> <RefChip id={t.nct} href={t.url} />
          <em className="muted"> {t.status}</em> {t.title}</div>)}
        {lit.corroboration.top_papers?.map((p: any, i: number) => <div key={i} className="erow">
          <span className="tag inv">paper</span> <RefChip id={`paper-${i}`} href={p.doi_url || p.url} label={`${p.year || 'n.d.'}`} />
          <em className="muted"> {p.journal}</em> {p.title}</div>)}
      </div>}
      <p className="caveat">Precedence: a curated graph edge outranks a trial registration, which outranks a paper. Literature is never folded into the calibrated
        probability. A pair that is already an indication is also already in PubMed, so using it as a feature would leak the answer.</p>
    </section>
  </div>
}
