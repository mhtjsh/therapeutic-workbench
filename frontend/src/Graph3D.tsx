/**
 * The knowledge subgraph as REAL 3D.
 *
 * The previous "3D" was a projection: 3D coordinates flattened into Cytoscape, which is a 2D renderer. No
 * depth buffer, no camera, edges drawn as flat lines whatever their z. Nodes behind other nodes were painted
 * over them in document order, so the picture contradicted the geometry. That can be made prettier; it can
 * never be made correct.
 *
 * This is a WebGL scene: a perspective camera you orbit, pan, dolly and fly, meshes with a depth buffer so a
 * gene genuinely occludes the pathway behind it, tube edges with directional arrows and animated particles,
 * depth fog, and labels as camera-facing sprites that shrink with distance. The layout runs in three
 * dimensions (d3-force-3d), and the two structured layouts place nodes on real shells and real planes.
 *
 * The palette, the shape-per-type convention and the tier order are the SAME as the 2D canvas, deliberately:
 * switching renderer must not change what a colour means.
 */
import { useEffect, useRef } from 'react'
import * as THREE from 'three'
import ForceGraph3D, { type ForceGraph3DInstance, type ConfigOptions } from '3d-force-graph'
import { COLORS, TIER, TIER_LABEL, type GNode, type GEdge } from './GraphCanvas'

export type Layout3D = 'force' | 'shells' | 'mechanism'
export type LabelMode = 'all' | 'key' | 'none'

export type Graph3DApi = {
  layout: (l: Layout3D) => void
  fit: () => void
  fitTrace: () => void
  home: () => void
  spin: (on: boolean) => void
  labels: (m: LabelMode) => void
  particles: (on: boolean) => void
  fog: (on: boolean) => void
  png: () => void
  restyle: () => void
  selectedIds: () => string[]
  clearSelection: () => void
  pinSelected: () => void
  unpinAll: () => void
  focusSelected: () => void
}

const cssVar = (n: string, fb: string) => {
  if (typeof getComputedStyle === 'undefined') return fb
  return getComputedStyle(document.documentElement).getPropertyValue(n).trim() || fb
}
const reduced = () => typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches
const TRACE = '#C7466B'
const NEUTRAL = '#8A929C'

/** Same deterministic hash the 2D bowl uses, so a given graph lays out the same way every time. */
const hash01 = (a: number, b: number) => {
  let n = Math.imul(a + 1, 2654435761) ^ Math.imul(b + 7, 1597334677)
  n = Math.imul(n ^ (n >>> 15), 2246822507); n ^= n >>> 13
  return (n >>> 0) % 10007 / 10007
}

// Edge colour says what KIND of claim a line is, exactly as in 2D: the colour of the type it leads to.
const EDGE_COLOR: Record<string, string> = {
  DRUG_DISEASE: COLORS.Disease, DRUG_GENE: COLORS.Drug, DISEASE_GENE: COLORS.Disease,
  PATHWAY_GENE: COLORS.Pathway, DRUG_PHENOTYPE: COLORS.Phenotype, DISEASE_PHENOTYPE: COLORS.Phenotype,
  GENE_GENE: NEUTRAL, ANATOMY_GENE: NEUTRAL,
}
const EDGE_ALPHA: Record<string, number> = {
  DRUG_DISEASE: 0.92, DRUG_GENE: 0.72, DISEASE_GENE: 0.6, PATHWAY_GENE: 0.55,
  DRUG_PHENOTYPE: 0.6, DISEASE_PHENOTYPE: 0.5, GENE_GENE: 0.3, ANATOMY_GENE: 0.26,
}
// Interactome and anatomy edges are context, not evidence: they stay hairlines so they never out-shout a
// drug-disease claim just by being numerous. Every width is non-zero on purpose - a width of 0 makes
// three-forcegraph draw a GL line, which is one pixel wide at every distance and so carries no depth at
// all, and which cannot take the flat material below.
const EDGE_W: Record<string, number> = { DRUG_DISEASE: 2.4, DRUG_GENE: 1.6, DISEASE_GENE: 1.3, PATHWAY_GENE: 1.1,
  DRUG_PHENOTYPE: 1.3, DISEASE_PHENOTYPE: 1.1, GENE_GENE: 0.7, ANATOMY_GENE: 0.6 }
const UNDIRECTED = new Set(['GENE_GENE', 'ANATOMY_GENE'])

/**
 * Edges are drawn UNLIT.
 *
 * three-forcegraph gives a tube edge a MeshLambertMaterial, so an edge's colour is whatever the scene
 * lights do to it - which meant the same graph had legible edges on paper and nearly black ones on the dark
 * theme, from one set of lights. An edge is a statement, not a surface: it should be exactly the colour the
 * legend says it is, at every angle. Materials are cached by colour string, so the handful of
 * type-and-state combinations share a handful of materials however many edges there are.
 */
const LINK_MATS = new Map<string, THREE.MeshBasicMaterial>()
function linkMaterial(css: string) {
  let m = LINK_MATS.get(css)
  if (!m) {
    const p = css.startsWith('rgba') ? css.slice(5, -1).split(',').map(Number) : null
    const col = p ? new THREE.Color(p[0] / 255, p[1] / 255, p[2] / 255) : new THREE.Color(css)
    const a = p ? p[3] : 1
    m = new THREE.MeshBasicMaterial({ color: col, transparent: a < 1, opacity: a, depthWrite: a >= 0.95 })
    LINK_MATS.set(css, m)
  }
  return m
}

const rgba = (hex: string, a: number) => {
  const h = hex.replace('#', '')
  const n = parseInt(h.length === 3 ? h.split('').map((c) => c + c).join('') : h, 16)
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a.toFixed(3)})`
}

/* ─────────────────────────── geometry per node type ───────────────────────────
   Shape carries the type as well as colour - the same contract the 2D canvas keeps - so the graph stays
   readable when colours are dimmed during a trace and for anyone who cannot separate the hues. Unit-sized
   geometries, scaled per node, so there is one buffer per shape however many nodes are drawn. */
const unit = (): Record<string, THREE.BufferGeometry> => ({
  Drug: new THREE.BoxGeometry(1.5, 1.5, 1.5),
  Gene: new THREE.SphereGeometry(1, 20, 14),
  Disease: new THREE.OctahedronGeometry(1.35, 0),
  Phenotype: new THREE.TetrahedronGeometry(1.45, 0),
  Pathway: new THREE.CylinderGeometry(1.15, 1.15, 1.1, 6),
  Anatomy: new THREE.DodecahedronGeometry(1.1, 0),
  BiologicalProcess: new THREE.IcosahedronGeometry(1.1, 0),
  CellularComponent: new THREE.DodecahedronGeometry(1.1, 0),
  MolecularFunction: new THREE.IcosahedronGeometry(1.1, 0),
  Exposure: new THREE.ConeGeometry(1.15, 2, 6),
  _default: new THREE.SphereGeometry(1, 16, 12),
})
let GEO: Record<string, THREE.BufferGeometry> | null = null
const geoFor = (label: string) => { GEO = GEO || unit(); return GEO[label] || GEO._default }

/**
 * A label as a camera-facing sprite drawn from a 2D canvas.
 *
 * Sprites are used rather than CSS2D elements on purpose: a DOM label always paints on top of the scene, so
 * the name of a node hidden behind the disease would still float in front of it and the depth you just built
 * would read as a lie. A sprite is a scene object - it is occluded, it shrinks with distance, and it fogs.
 */
function textSprite(text: string, color: string, halo: string, size = 8) {
  const FS = 56, pad = 10
  const cv = document.createElement('canvas')
  const g = cv.getContext('2d')!
  const font = `600 ${FS}px ${cssVar('--font', 'system-ui')}`
  g.font = font
  const w = Math.ceil(g.measureText(text).width) + pad * 2
  const h = FS + pad * 2
  cv.width = w; cv.height = h
  const g2 = cv.getContext('2d')!
  g2.font = font; g2.textBaseline = 'middle'
  // A stroke in the paper colour keeps the name legible where it crosses an edge or another node, which is
  // most of the time in a graph of any density.
  g2.lineWidth = 7; g2.lineJoin = 'round'; g2.strokeStyle = halo
  g2.strokeText(text, pad, h / 2)
  g2.fillStyle = color; g2.fillText(text, pad, h / 2)
  const tex = new THREE.CanvasTexture(cv)
  tex.minFilter = THREE.LinearFilter
  tex.anisotropy = 4
  // fog:false on purpose - a name at the back of the volume must stay readable even where its node has
  // faded into the paper, otherwise depth costs you the labels you came for.
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false, fog: false })
  const s = new THREE.Sprite(mat)
  const H = size
  s.scale.set((w / h) * H, H, 1)
  s.userData.ratio = w / h
  return s
}

type FNode = {
  id: string; raw: GNode; label: string; tier: number; r: number; color: string; deg: number
  x?: number; y?: number; z?: number
  fx?: number | null; fy?: number | null; fz?: number | null
  pinned?: boolean
  __threeObj?: THREE.Object3D
}
type FLink = { id: string; source: string | FNode; target: string | FNode; raw: GEdge; type: string; rel: string }

const nid = (e: string | FNode | undefined) => (typeof e === 'string' ? e : e?.id || '')
const GOLDEN = Math.PI * (3 - Math.sqrt(5))

/* ─────────────────────────────── layouts ───────────────────────────────
   Three of them, and each answers a different question.
     force     - "what clusters with what", d3-force in three dimensions
     shells    - "how far from the thing I asked about", concentric spheres by tier distance
     mechanism - "which way does the explanation run", tiers as parallel planes along the mechanistic chain
   The structured two pin every node (fx/fy/fz), so the simulation holds them exactly where they are placed
   instead of drifting them back together. */

function applyForce(fg: ForceGraph3DInstance<FNode, FLink>) {
  const { nodes } = fg.graphData()
  nodes.forEach((n) => { if (!n.pinned) { n.fx = null; n.fy = null; n.fz = null } })
  fg.d3ReheatSimulation()
}

function applyShells(fg: ForceGraph3DInstance<FNode, FLink>) {
  const { nodes } = fg.graphData()
  if (!nodes.length) return
  const cols: FNode[][] = [[], [], [], [], []]
  nodes.forEach((n) => cols[Math.min(4, Math.max(0, n.tier))].push(n))
  // Whatever the subgraph is ABOUT goes in the middle. Anchoring on raw tier index put the single disease
  // node on the outermost shell, at one edge of the volume with every edge fanning away from a corner; a
  // one-node tier is the thing being asked about, so it belongs at the origin.
  const sizes = cols.map((c) => c.length)
  let hub = sizes.findIndex((n) => n === 1)
  if (hub < 0) hub = sizes.indexOf(Math.max(...sizes))
  // Shells are numbered by RANK among the tiers that are actually present, not by the gap in tier index.
  // A disease (tier 4) with only genes (tier 1) around it has a gap of three, and numbering by the gap put
  // those genes on the fourth shell with three empty ones inside - a graph four times wider than its
  // content, which the camera then has to pull back from until the nodes are specks.
  const used = cols.map((c, i) => i).filter((i) => cols[i].length).sort((a, b) => Math.abs(a - hub) - Math.abs(b - hub))
  const pointHub = cols[used[0]].length === 1 && used[0] === hub
  const R0 = 95, dR = 105
  used.forEach((tier, k) => {
    const col = cols[tier]
    if (k === 0 && pointHub) { const n = col[0]; n.fx = 0; n.fy = 0; n.fz = 0; return }
    // A shell's radius also grows with how many nodes it has to hold, or forty genes would be packed onto
    // the same sphere as four and overlap into a solid ball.
    const shell = pointHub ? k : k + 1
    const R = R0 + (shell - 1) * dR + Math.sqrt(col.length) * 9
    const n = col.length
    col.forEach((node, i) => {
      // Fibonacci sphere: y sweeps pole to pole linearly, theta advances by the golden angle. Random points
      // clump badly at the sizes we actually draw (a 15-node tier); the golden angle does not.
      const yy = n === 1 ? 0 : 1 - (i / (n - 1)) * 2
      const rad = Math.sqrt(Math.max(0, 1 - yy * yy))
      const th = GOLDEN * i + hash01(tier, i) * 0.5
      const rr = R * (0.95 + hash01(i, tier) * 0.1)
      node.fx = Math.cos(th) * rad * rr
      node.fy = yy * rr
      node.fz = Math.sin(th) * rad * rr
    })
  })
  fg.d3ReheatSimulation()
}

function applyMechanism(fg: ForceGraph3DInstance<FNode, FLink>) {
  const { nodes } = fg.graphData()
  if (!nodes.length) return
  const cols: FNode[][] = [[], [], [], [], []]
  nodes.forEach((n) => cols[Math.min(4, Math.max(0, n.tier))].push(n))
  const used = cols.map((c, i) => [i, c] as const).filter(([, c]) => c.length)
  const GAP = 265
  used.forEach(([, col], slot) => {
    const x = (slot - (used.length - 1) / 2) * GAP
    const n = col.length
    // Vogel's phyllotaxis disc: even density from the centre out at any n, no rings and no gaps.
    // Vogel's disc, sized so the NAMES have room: packed to the nodes alone, a dozen genes sit close
    // enough that their labels overlap into an unreadable smear, which is the only thing a reader of this
    // layout is there for.
    const R = 34 + 26 * Math.sqrt(n)
    col.forEach((node, i) => {
      const r = n === 1 ? 0 : R * Math.sqrt((i + 0.5) / n)
      const th = GOLDEN * i + hash01(slot, i) * 0.4
      node.fx = x
      node.fy = Math.cos(th) * r
      node.fz = Math.sin(th) * r
    })
  })
  fg.d3ReheatSimulation()
}

/** Floating tier captions, so a plane or a shell says what it IS without a legend lookup. */
function tierSigns(fg: ForceGraph3DInstance<FNode, FLink>, layout: Layout3D, group: THREE.Group) {
  group.clear()
  if (layout === 'force') return
  const { nodes } = fg.graphData()
  const cols: FNode[][] = [[], [], [], [], []]
  nodes.forEach((n) => cols[Math.min(4, Math.max(0, n.tier))].push(n))
  const used = cols.map((c, i) => [i, c] as const).filter(([, c]) => c.length)
  const ink = cssVar('--mut', '#858b96'), paper = cssVar('--graph-bg', '#17191d')
  used.forEach(([tier, col], slot) => {
    const s = textSprite(TIER_LABEL[tier].toUpperCase(), ink, paper)
    s.scale.multiplyScalar(1.15)
    if (layout === 'mechanism') {
      const n = col.length
      const R = 34 + 26 * Math.sqrt(n)
      s.position.set((slot - (used.length - 1) / 2) * 265, R + 34, 0)
    } else {
      const ys = col.map((c) => c.fy ?? 0)
      const xs = col.map((c) => c.fx ?? 0)
      s.position.set(xs.reduce((a, b) => a + b, 0) / col.length, Math.max(...ys) + 26, 0)
    }
    group.add(s)
  })
}

export default function Graph3D({ nodes, edges, highlight, focusIds, onNode, onEdge, onExpand, onApi, onSelect, onHover, onBackground }: {
  nodes: GNode[]; edges: GEdge[]; highlight: { edgeIds: Set<string>; nodeIds: Set<string> }; focusIds: string[]
  onNode: (n: GNode) => void; onEdge: (e: GEdge) => void; onExpand: (id: string) => void
  onApi?: (a: Graph3DApi) => void; onSelect?: (n: number) => void
  onHover?: (n: GNode | null) => void; onBackground?: () => void
}) {
  const host = useRef<HTMLDivElement>(null)
  const fgRef = useRef<ForceGraph3DInstance<FNode, FLink> | null>(null)
  const signs = useRef<THREE.Group>(new THREE.Group())
  const cbs = useRef({ onNode, onEdge, onExpand, onSelect, onHover, onBackground })
  cbs.current = { onNode, onEdge, onExpand, onSelect, onHover, onBackground }

  // Live state the accessors read. Kept in refs, not React state, because they are consulted inside the
  // render loop and a re-render per hover would be a frame budget spent on nothing.
  const byId = useRef(new Map<string, FNode>())
  const nbr = useRef(new Map<string, Set<string>>())
  const hoverId = useRef<string | null>(null)
  const selected = useRef(new Set<string>())
  const hlRef = useRef(highlight)
  const focusRef = useRef(new Set<string>())
  const layout = useRef<Layout3D>('shells')
  const labelMode = useRef<LabelMode>('key')
  const few = useRef(true)
  const over = useRef(false)
  const dense = useRef(false)
  const dragGuard = useRef({ x: 0, y: 0, moved: false })
  const wantFit = useRef(false)
  const fitAtStop = useRef(false)
  const fogOn = useRef(true)
  const span = useRef(600)
  const fogRef = useRef<() => void>(() => {})
  const lastClick = useRef({ id: '', t: 0 })

  hlRef.current = highlight
  focusRef.current = new Set(focusIds)

  /** Three states and nothing else: the subject, its context, and everything the trace is not about. */
  const stateOf = (id: string): 'hl' | 'dim' | 'norm' => {
    const h = hlRef.current
    const tracing = h.nodeIds.size + h.edgeIds.size > 0
    const hov = hoverId.current
    if (hov) {
      if (id === hov) return 'hl'
      return nbr.current.get(hov)?.has(id) ? 'norm' : 'dim'
    }
    if (!tracing) return 'norm'
    return h.nodeIds.has(id) ? 'hl' : 'dim'
  }
  const linkState = (l: FLink): 'hl' | 'dim' | 'norm' => {
    const h = hlRef.current
    const tracing = h.nodeIds.size + h.edgeIds.size > 0
    const hov = hoverId.current
    const s = nid(l.source), t = nid(l.target)
    if (hov) return s === hov || t === hov ? 'hl' : 'dim'
    if (!tracing) return 'norm'
    return h.edgeIds.has(l.id) ? 'hl' : 'dim'
  }

  /* ── node appearance ───────────────────────────────────────────────────────
     Materials are cloned per node rather than shared by colour, because selection, tracing and hover all
     work by changing ONE node's opacity and emissive: with a shared material, lighting one node would light
     every node of its type. */
  const paintNode = (n: FNode) => {
    const obj = n.__threeObj as any
    if (!obj || !obj.userData?.body) return
    const st = stateOf(n.id)
    const body: THREE.Mesh = obj.userData.body
    const ring: THREE.Mesh = obj.userData.ring
    const lbl: THREE.Sprite | undefined = obj.userData.label
    const m = body.material as THREE.MeshLambertMaterial
    const sel = selected.current.has(n.id), foc = focusRef.current.has(n.id)
    m.opacity = st === 'dim' ? 0.14 : 1
    m.transparent = m.opacity < 1
    // Most of a node's colour is emissive: lighting then only SHADES it, so #2EA38F is recognisably the
    // legend's teal whether the page is paper or graphite, instead of being whatever the lights make of it.
    m.emissiveIntensity = st === 'hl' ? 1 : 0.68
    const rm = ring.material as THREE.MeshBasicMaterial
    const marked = sel || foc || st === 'hl' || !!n.pinned
    ring.visible = marked || !dense.current
    rm.color.set(sel ? cssVar('--sel-ink', '#fff') : st === 'hl' ? TRACE : n.pinned ? cssVar('--acc', '#6FA8D6') : cssVar('--graph-ink', '#9aa3b2'))
    rm.opacity = st === 'dim' ? 0.08 : marked ? 0.95 : 0.5
    if (sel) m.emissiveIntensity = 0.95
    const scale = n.r * (st === 'hl' ? 1.18 : 1)
    body.scale.setScalar(scale)
    ring.scale.setScalar(scale * (sel ? 1.55 : marked ? 1.34 : 1.09))
    if (lbl) {
      const show = labelMode.current === 'none' ? false
        : labelMode.current === 'all' ? true
        : few.current || st === 'hl' || sel || foc || n.deg >= 3 || n.label === 'Disease' || n.label === 'Drug'
      lbl.visible = show && st !== 'dim'
      ;(lbl.material as THREE.SpriteMaterial).opacity = st === 'hl' ? 1 : 0.88
      lbl.position.set(0, n.r * 1.2 + (lbl.scale.y / 2), 0)
    }
  }
  const paintAll = () => {
    const ns = fgRef.current?.graphData().nodes
    if (!ns) return
    // "Key" is a budget, not a rule: on a graph you could read anyway, every name fits, and withholding
    // them just to honour a threshold makes the view look emptier than the data is.
    few.current = ns.length <= 30
    // Every node carries a back-face hull as its outline, which doubles the node draw calls. On a big
    // graph that is the single most expensive thing on screen and the least useful - the outlines are
    // what separate two nodes of a similar hue sitting on top of each other, and at that density you are
    // reading structure, not individual nodes. Past ~80 the hull is kept only where it MEANS something:
    // selected, traced, focused or pinned.
    dense.current = ns.length > 80
    ns.forEach(paintNode)
  }

  /** Links restyle through the accessor, not by mutating materials: three-forcegraph shares one material
   *  per colour string, so writing to link.__lineObj.material would recolour every link of that colour.
   *
   *  The accessor has to be handed back WRAPPED. kapsule only re-runs a digest when the prop's value
   *  changes, so passing the identical function object back is a no-op - which is why a trace used to dim
   *  nothing. And a prop that has never been set reads back as its default CONSTANT, not a function, so it
   *  is normalised here; calling that number threw "D is not a function" on every mount. */
  const refreshLinks = () => {
    const fg = fgRef.current
    if (!fg) return
    const asFn = (v: any) => (typeof v === 'function' ? v : () => v)
    const col = asFn(fg.linkColor()), par = asFn(fg.linkDirectionalParticles())
    const arr = asFn(fg.linkDirectionalArrowColor()), wid = asFn(fg.linkWidth()), mat = asFn(fg.linkMaterial())
    fg.linkColor(((l: FLink) => col(l)) as any)
    fg.linkMaterial(((l: FLink) => mat(l)) as any)
    fg.linkWidth(((l: FLink) => wid(l)) as any)
    fg.linkDirectionalArrowColor(((l: FLink) => arr(l)) as any)
    fg.linkDirectionalParticles(((l: FLink) => par(l)) as any)
  }

  useEffect(() => {
    if (!host.current) return
    // The package exports the constructor already bound to its default node/link types, so it is re-typed
    // here rather than parameterised at the call site - the alternative is `any` through every accessor.
    const Ctor = ForceGraph3D as unknown as new (el: HTMLElement, cfg?: ConfigOptions) => ForceGraph3DInstance<FNode, FLink>
    const fg = new Ctor(host.current, {
      controlType: 'orbit',
      // preserveDrawingBuffer so the PNG button can read the canvas back; alpha so the paper texture and
      // vignette behind the canvas show through instead of a flat slab of colour.
      rendererConfig: { antialias: true, alpha: true, preserveDrawingBuffer: true },
    })
    fgRef.current = fg
    ;(window as any).__graph3d = fg      // debug handle: scripts/45_check_graph3d.py probes the live scene
    fg.backgroundColor('rgba(0,0,0,0)')
      .showNavInfo(false)
      .nodeId('id')
      .nodeRelSize(1)
      .nodeVal((n) => n.r ** 3)          // arrows and particles sit off the node surface, not inside it
      .nodeLabel(() => '')               // the tooltip is handled by the app's own hover strip
      .enableNodeDrag(true)
      .numDimensions(3)
      .warmupTicks(20)
      .cooldownTicks(180)
      .linkOpacity(1)
      .linkResolution(6)
      .linkCurvature(0)
      .linkDirectionalArrowLength((l) => (UNDIRECTED.has(l.type) ? 0 : 3.4))
      .linkDirectionalArrowRelPos(0.96)
      .linkDirectionalArrowResolution(6)
      .linkDirectionalParticleWidth(1.1)
      .linkDirectionalParticleSpeed(0.006)

    fg.nodeThreeObject((n) => {
      const g = new THREE.Group()
      const col = new THREE.Color(n.color)
      const mat = new THREE.MeshLambertMaterial({ color: col, emissive: col, emissiveIntensity: 0.68, transparent: true, opacity: 1 })
      const body = new THREE.Mesh(geoFor(n.label), mat)
      body.scale.setScalar(n.r)
      // A back-face hull one step larger reads as an ink outline at every angle and distance - it is what
      // keeps a node legible against a node of a similar hue sitting right behind it.
      const ring = new THREE.Mesh(geoFor(n.label), new THREE.MeshBasicMaterial({ color: cssVar('--graph-ink', '#9aa3b2'), side: THREE.BackSide, transparent: true, opacity: 0.55, depthWrite: false }))
      ring.scale.setScalar(n.r * 1.09)
      g.add(ring); g.add(body)
      const lbl = textSprite(n.raw.name.length > 28 ? n.raw.name.slice(0, 26) + '…' : n.raw.name,
                            cssVar('--node-label', '#e6e8ec'), cssVar('--graph-bg', '#17191d'),
                            8 + n.r * 0.3)
      lbl.position.set(0, n.r * 1.15 + 5, 0)
      g.add(lbl)
      g.userData = { body, ring, label: lbl }
      // Approved drugs keep their double ring from the 2D canvas: a visual fact that does not rely on hue.
      if (n.raw.approved) {
        const halo = new THREE.Mesh(new THREE.TorusGeometry(n.r * 1.5, n.r * 0.09, 8, 28),
                                    new THREE.MeshBasicMaterial({ color: cssVar('--approved', '#F2B134'), transparent: true, opacity: 0.9 }))
        halo.rotation.x = Math.PI / 2
        g.add(halo)
      }
      return g
    })

    const linkCss = (l: FLink) => {
      const st = linkState(l)
      const base = EDGE_COLOR[l.type] || NEUTRAL
      const a = EDGE_ALPHA[l.type] ?? 0.5
      return st === 'hl' ? rgba(TRACE, 1) : st === 'dim' ? rgba(base, Math.min(a, 0.07)) : rgba(base, a)
    }
    fg.linkColor(linkCss)
    fg.linkMaterial((l) => linkMaterial(linkCss(l)))
    fg.linkWidth((l) => (EDGE_W[l.type] ?? 1) * (linkState(l) === 'hl' ? 2.1 : 1))
    fg.linkDirectionalArrowColor((l) => (linkState(l) === 'hl' ? TRACE : EDGE_COLOR[l.type] || NEUTRAL))
    fg.linkDirectionalParticleColor(() => TRACE)

    /* ── interaction ─────────────────────────────────────────────────────────
       Orbit, not trackball. Trackball lets the scene tumble around an arbitrary axis and people get lost in
       it; orbit keeps "up" where it was, which is what makes the structure stay legible while you turn it. */
    const ctl: any = fg.controls()
    ctl.enableDamping = true
    ctl.dampingFactor = 0.12
    ctl.screenSpacePanning = true          // pan moves the scene with the cursor, not along the ground plane
    ctl.rotateSpeed = 0.85
    ctl.panSpeed = 0.9
    ctl.zoomSpeed = 1.0
    ctl.minDistance = 20
    ctl.maxDistance = 6000
    ctl.autoRotateSpeed = 0.75
    ctl.mouseButtons = { LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN }
    ctl.touches = { ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_PAN }
    // OrbitControls' own key handling is not used. Bound to the window it hijacks the arrow keys of every
    // text field in the app; bound to the canvas it needs the canvas to be focusable, and a focusable div
    // draws a focus ring on every single click. Panning by pointer-over is what a 3D viewer does anyway.

    // Intensities are deliberately modest. Lit at 1.5 ambient plus 1.6 of directional, every node washed
    // out to a pale tint of itself and the ten-colour palette stopped meaning anything.
    const lights = [
      new THREE.AmbientLight(0xffffff, 0.45),
      new THREE.DirectionalLight(0xffffff, 0.52),
      new THREE.DirectionalLight(0xffffff, 0.2),
    ]
    ;(lights[1] as THREE.DirectionalLight).position.set(1, 1, 1)
    ;(lights[2] as THREE.DirectionalLight).position.set(-1, -0.6, -0.8)
    fg.lights(lights)
    fg.scene().add(signs.current)

    // Not everyone has a right mouse button, and a trackpad right-drag is awkward: hold shift and the left
    // button pans instead of rotating, which is the gesture people already know from design tools.
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Shift') ctl.mouseButtons = { LEFT: THREE.MOUSE.PAN, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN }
    }
    const offKey = (e: KeyboardEvent) => {
      if (e.key === 'Shift') ctl.mouseButtons = { LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN }
    }
    window.addEventListener('keydown', onKey)
    window.addEventListener('keyup', offKey)

    // A rotation that happens to finish on top of a node must not also count as a click on it. Without this
    // guard, orbiting the graph fires a trace almost every time you let go.
    const pd = (e: PointerEvent) => { dragGuard.current = { x: e.clientX, y: e.clientY, moved: false } }
    const enter = () => { over.current = true }
    const leave = () => { over.current = false }
    const pm = (e: PointerEvent) => {
      const d = dragGuard.current
      if (Math.abs(e.clientX - d.x) + Math.abs(e.clientY - d.y) > 5) d.moved = true
    }
    host.current.addEventListener('pointerdown', pd)
    host.current.addEventListener('pointermove', pm)
    host.current.addEventListener('pointerenter', enter)
    host.current.addEventListener('pointerleave', leave)

    /* Keyboard: arrows pan, +/- dolly, while the pointer is over the graph.
       Panning is done by hand rather than through the controls because moving the camera alone would
       swing the orbit: the target has to travel with it, or the next drag rotates around a point that is
       no longer in the middle of what you are looking at. */
    const keys = (e: KeyboardEvent) => {
      if (!over.current) return
      const t = e.target as HTMLElement
      if (t && (/^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName) || t.isContentEditable)) return
      const cam = fg.camera() as THREE.PerspectiveCamera
      const step = (e.shiftKey ? 3 : 1) * span.current * 0.045
      const fwd = new THREE.Vector3(); cam.getWorldDirection(fwd)
      const right = new THREE.Vector3().crossVectors(fwd, cam.up).normalize()
      const up = new THREE.Vector3().crossVectors(right, fwd).normalize()
      const d = new THREE.Vector3()
      if (e.key === 'ArrowLeft') d.copy(right).multiplyScalar(step)
      else if (e.key === 'ArrowRight') d.copy(right).multiplyScalar(-step)
      else if (e.key === 'ArrowUp') d.copy(up).multiplyScalar(-step)
      else if (e.key === 'ArrowDown') d.copy(up).multiplyScalar(step)
      else if (e.key === '+' || e.key === '=') d.copy(fwd).multiplyScalar(step * 2)
      else if (e.key === '-' || e.key === '_') d.copy(fwd).multiplyScalar(-step * 2)
      else return
      e.preventDefault()
      cam.position.add(d)
      ctl.target.add(e.key === '+' || e.key === '=' || e.key === '-' || e.key === '_' ? new THREE.Vector3() : d)
      ctl.update()
    }
    window.addEventListener('keydown', keys)

    fg.onNodeHover((n) => {
      const id = n?.id || null
      if (id === hoverId.current) return
      hoverId.current = id
      paintAll(); refreshLinks()
      cbs.current.onHover?.(n?.raw || null)
      if (host.current) host.current.style.cursor = n ? 'pointer' : ''
    })
    fg.onNodeClick((n, e) => {
      if (dragGuard.current.moved) return
      const now = performance.now()
      if (lastClick.current.id === n.id && now - lastClick.current.t < 320) {
        lastClick.current = { id: '', t: 0 }
        cbs.current.onExpand(n.id)
        return
      }
      lastClick.current = { id: n.id, t: now }
      if (e.shiftKey || e.ctrlKey || e.metaKey) {
        selected.current.has(n.id) ? selected.current.delete(n.id) : selected.current.add(n.id)
        cbs.current.onSelect?.(selected.current.size)
        paintAll()
        return
      }
      cbs.current.onNode(n.raw)
    })
    // Right-click flies the camera to a node rather than deleting it. In 3D the right button is also the pan
    // gesture, so a destructive action on the same button would fire by accident; removal lives on a button
    // and on the Delete key, where a misfire is impossible.
    fg.onNodeRightClick((n) => {
      if (dragGuard.current.moved) return
      const d = 70 + n.r * 6
      const p = { x: n.x || 0, y: n.y || 0, z: n.z || 0 }
      const cam = fg.cameraPosition()
      const v = new THREE.Vector3(cam.x - p.x, cam.y - p.y, cam.z - p.z)
      if (v.length() < 1e-3) v.set(0, 0, 1)
      v.setLength(d)
      fg.cameraPosition({ x: p.x + v.x, y: p.y + v.y, z: p.z + v.z }, p, reduced() ? 0 : 700)
    })
    fg.onLinkClick((l) => { if (!dragGuard.current.moved) cbs.current.onEdge(l.raw) })
    fg.onBackgroundClick(() => {
      if (dragGuard.current.moved) return
      if (selected.current.size) { selected.current.clear(); cbs.current.onSelect?.(0); paintAll() }
      cbs.current.onBackground?.()
    })
    // Pinning: a node you have placed by hand stays placed, in every layout, until you unpin it.
    fg.onNodeDragEnd((n) => { n.fx = n.x; n.fy = n.y; n.fz = n.z; n.pinned = true; paintNode(n) })
    /* Framing waits for the layout to HAVE an extent.
       Fitting on a timer was the bug that made the whole thing look broken: at 420 ms the nodes had not
       been moved to their fixed positions yet, so the bounding box was a few units wide, fitToBbox worked
       out a camera distance of 21 - and parked the camera INSIDE the graph, where all you can see is the
       one node you are sitting on. Now a fit is requested, and taken on the first tick where the graph is
       actually bigger than a node, then once more when the engine settles. */
    const tryFit = () => {
      if (!wantFit.current) return
      const bb = fg.getGraphBbox()
      if (!bb) return
      const sp = Math.max(bb.x[1] - bb.x[0], bb.y[1] - bb.y[0], bb.z[1] - bb.z[0])
      if (sp < 25) return
      wantFit.current = false
      span.current = sp
      applyFog()
      fg.zoomToFit(reduced() ? 0 : 650, 44)
    }
    const applyFog = () => {
      /* Fog has to be scaled to the scene AND placed relative to where the fitted camera ends up, or it is
         either invisible or a white-out. The first version used near = 0.55 x span, which put the near
         plane in FRONT of the graph: every node was 30-60% blended into the paper and the whole thing
         looked like a watermark. Framing a sphere of diameter `span` leaves the camera about 1.4 x span
         from its centre, so the near plane belongs at ~1.15 x span - just behind the closest node - and
         the far plane far enough out that the back of the graph fades by about half, never more. */
      fg.scene().fog = fogOn.current
        ? new THREE.Fog(new THREE.Color(cssVar('--graph-bg', '#17191d')).getHex(), span.current * 1.15, span.current * 4.2)
        : null
    }
    fogRef.current = applyFog
    fg.onEngineTick(tryFit)
    // Two fits, on purpose. The early one (first tick with any extent) gets the graph on screen at once so
    // nothing appears to hang; the settled one is the accurate frame, and matters most for the force layout,
    // which is still spreading out when the first fit happens.
    fg.onEngineStop(() => {
      tierSigns(fg, layout.current, signs.current)
      if (!wantFit.current && !fitAtStop.current) return
      wantFit.current = false; fitAtStop.current = false
      const bb = fg.getGraphBbox()
      if (bb) span.current = Math.max(bb.x[1] - bb.x[0], bb.y[1] - bb.y[0], bb.z[1] - bb.z[0], 60)
      applyFog()
      fg.zoomToFit(reduced() ? 0 : 650, 44)
    })

    const ro = new ResizeObserver(() => {
      const r = host.current?.getBoundingClientRect()
      if (r && r.width && r.height) fg.width(r.width).height(r.height)
    })
    ro.observe(host.current)
    const r0 = host.current.getBoundingClientRect()
    fg.width(r0.width || 800).height(r0.height || 600)

    return () => {
      ro.disconnect()
      window.removeEventListener('keydown', onKey)
      window.removeEventListener('keyup', offKey)
      window.removeEventListener('keydown', keys)
      host.current?.removeEventListener('pointerdown', pd)
      host.current?.removeEventListener('pointermove', pm)
      host.current?.removeEventListener('pointerenter', enter)
      host.current?.removeEventListener('pointerleave', leave)
      fg._destructor()
      fgRef.current = null
    }
  }, [])

  /* ── data in ──────────────────────────────────────────────────────────────
     Node objects are REUSED across updates. Rebuilding them from the props would hand d3 a fresh set of
     coordinates every time a candidate is expanded, and the whole graph would jump back to the origin and
     re-settle - which looks like a bug and loses whatever arrangement the reader had made. */
  useEffect(() => {
    const fg = fgRef.current
    if (!fg) return
    const deg = new Map<string, number>()
    edges.forEach((e) => { deg.set(e.source, (deg.get(e.source) || 0) + 1); deg.set(e.target, (deg.get(e.target) || 0) + 1) })
    const maxDeg = Math.max(1, ...deg.values())
    const keep = new Set(nodes.map((n) => n.id))
    const next: FNode[] = []
    const n2 = new Map<string, FNode>()
    nodes.forEach((n) => {
      const prev = byId.current.get(n.id)
      const d = deg.get(n.id) || 0
      const base = n.label === 'Disease' || n.label === 'Drug' ? 9.5 : 6.5
      const r = base + 7 * Math.sqrt(d / maxDeg)
      const f: FNode = prev || { id: n.id, raw: n, label: n.label, tier: TIER[n.label] ?? 2, r, color: COLORS[n.label] || '#9ca3af', deg: d }
      f.raw = n; f.label = n.label; f.tier = TIER[n.label] ?? 2; f.deg = d
      f.color = COLORS[n.label] || '#9ca3af'
      f.r = r
      next.push(f); n2.set(n.id, f)
    })
    byId.current = n2
    const links: FLink[] = edges.filter((e) => keep.has(e.source) && keep.has(e.target))
      .map((e) => ({ id: e.id, source: e.source, target: e.target, raw: e, type: e.type,
                     rel: (e.relation || e.type || '').toLowerCase().replace(/_/g, ' ') }))
    const nb = new Map<string, Set<string>>()
    links.forEach((l) => {
      const s = nid(l.source), t = nid(l.target)
      if (!nb.has(s)) nb.set(s, new Set()); if (!nb.has(t)) nb.set(t, new Set())
      nb.get(s)!.add(t); nb.get(t)!.add(s)
    })
    nbr.current = nb
    selected.current = new Set([...selected.current].filter((id) => keep.has(id)))

    fg.graphData({ nodes: next, links })
    const ch: any = fg.d3Force('charge'); ch?.strength?.(-190)?.distanceMax?.(900)
    const lk: any = fg.d3Force('link')
    lk?.distance?.((l: FLink) => (l.type === 'GENE_GENE' ? 40 : 78))?.strength?.(0.55)
    if (layout.current === 'shells') applyShells(fg)
    else if (layout.current === 'mechanism') applyMechanism(fg)
    else applyForce(fg)
    wantFit.current = true; fitAtStop.current = true
    setTimeout(() => { paintAll(); refreshLinks() }, 350)
  }, [nodes, edges])

  useEffect(() => { paintAll(); refreshLinks() }, [highlight, focusIds])

  useEffect(() => {
    if (!onApi) return
    const api: Graph3DApi = {
      layout: (l) => {
        const fg = fgRef.current; if (!fg) return
        layout.current = l
        if (l === 'shells') applyShells(fg); else if (l === 'mechanism') applyMechanism(fg); else applyForce(fg)
        tierSigns(fg, l, signs.current)
        wantFit.current = true; fitAtStop.current = true
      },
      fit: () => fgRef.current?.zoomToFit(reduced() ? 0 : 500, 44),
      fitTrace: () => {
        const h = hlRef.current
        if (!h.nodeIds.size) return
        // Widen a one-node trace to its neighbourhood: fitting to a single sphere flies the camera into it.
        const ids = new Set(h.nodeIds)
        if (ids.size <= 1) { const only = [...ids][0]; nbr.current.get(only)?.forEach((x) => ids.add(x)) }
        fgRef.current?.zoomToFit(reduced() ? 0 : 600, 90, (n) => ids.has(n.id))
      },
      home: () => {
        const fg = fgRef.current; if (!fg) return
        const d = span.current * 1.1
        fg.cameraPosition({ x: d * 0.35, y: d * 0.28, z: d }, { x: 0, y: 0, z: 0 }, reduced() ? 0 : 700)
      },
      spin: (on) => { const c: any = fgRef.current?.controls(); if (c) c.autoRotate = on },
      labels: (m) => { labelMode.current = m; paintAll() },
      particles: (on) => {
        const fg = fgRef.current; if (!fg) return
        // Particles ride only the lines the trace is about. Running them on every edge is a screensaver:
        // motion everywhere carries no information and costs a draw call per particle.
        fg.linkDirectionalParticles((l) => (on && linkState(l) === 'hl' ? 3 : 0))
      },
      fog: (on) => { fogOn.current = on; fogRef.current() },
      png: () => {
        const fg = fgRef.current; if (!fg) return
        const src = fg.renderer().domElement
        const cv = document.createElement('canvas')
        cv.width = src.width; cv.height = src.height
        const g = cv.getContext('2d')!
        g.fillStyle = cssVar('--graph-bg', '#17191d'); g.fillRect(0, 0, cv.width, cv.height)
        g.drawImage(src, 0, 0)
        const a = document.createElement('a'); a.href = cv.toDataURL('image/png'); a.download = 'subgraph-3d.png'; a.click()
      },
      restyle: () => {
        const fg = fgRef.current; if (!fg) return
        // Labels are baked into a texture, so a theme switch has to redraw them: nothing here is a CSS rule
        // the browser can re-cascade.
        const mk = fg.nodeThreeObject() as any
        fg.nodeThreeObject(((n: FNode) => mk(n)) as any)
        fogRef.current()                                   // the fog is the paper colour; the paper changed
        tierSigns(fg, layout.current, signs.current)
        setTimeout(() => { paintAll(); refreshLinks() }, 60)
      },
      selectedIds: () => [...selected.current],
      clearSelection: () => { selected.current.clear(); onSelect?.(0); paintAll() },
      pinSelected: () => {
        selected.current.forEach((id) => { const n = byId.current.get(id); if (n) { n.fx = n.x; n.fy = n.y; n.fz = n.z; n.pinned = true; paintNode(n) } })
      },
      unpinAll: () => {
        byId.current.forEach((n) => { n.pinned = false; paintNode(n) })
        const fg = fgRef.current; if (!fg) return
        if (layout.current === 'force') applyForce(fg)
      },
      focusSelected: () => {
        const fg = fgRef.current; if (!fg || !selected.current.size) return
        const ids = selected.current
        fg.zoomToFit(reduced() ? 0 : 600, 90, (n) => ids.has(n.id))
      },
    }
    onApi(api)
  }, [onApi, onSelect])

  // Delete removes what is selected; it is the one destructive gesture and it is on a key you cannot press
  // by accident while dragging.
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement
      if (t && (/^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName) || t.isContentEditable)) return
      if ((e.key === 'Delete' || e.key === 'Backspace') && selected.current.size) {
        e.preventDefault()
        window.dispatchEvent(new CustomEvent('wb-remove-nodes', { detail: [...selected.current] }))
        selected.current.clear(); onSelect?.(0)
      }
    }
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [onSelect])

  return <div ref={host} className="g3d" role="img" aria-label="knowledge subgraph in 3D" />
}
