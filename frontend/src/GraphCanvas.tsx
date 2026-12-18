import { useEffect, useRef } from 'react'
import cytoscape from 'cytoscape'
import fcose from 'cytoscape-fcose'

cytoscape.use(fcose)

// Shape carries the type as well as colour, so the graph stays readable when colours are dimmed during a
// trace and for anyone who cannot separate the hues.
export const SHAPES: Record<string, string> = {
  Drug: 'round-rectangle', Gene: 'ellipse', Disease: 'diamond', Phenotype: 'round-triangle',
  Pathway: 'hexagon', Anatomy: 'round-tag', BiologicalProcess: 'octagon',
  CellularComponent: 'pentagon', MolecularFunction: 'octagon', Exposure: 'rhomboid',
}

// Left-to-right mechanistic order: what you are exposed to, what it acts on, what that does, what you feel,
// what you are diagnosed with - with the drug entering at the far left where it intervenes.
export const TIER: Record<string, number> = {
  Drug: 0, Exposure: 0, Gene: 1, Pathway: 2, BiologicalProcess: 2, MolecularFunction: 2,
  CellularComponent: 2, Anatomy: 2, Phenotype: 3, Disease: 4,
}
export const TIER_LABEL = ['Drug / exposure', 'Gene / protein', 'Pathway / process', 'Phenotype', 'Disease']

/**
 * "Bowl" view - concentric tiers on a tilted plane, drawn as flat ink.
 *
 * Geometry and feel follow Goodfire's hero canvas: base tilt -0.74 rad, spread 2.9, two camera presets it
 * eases between with smoothstep, straight strokes only (their renderer uses moveTo/lineTo and never a bezier,
 * a gradient, a shadow or globalAlpha). Depth is carried by size and opacity, not blur - flat ink on paper.
 */
const CAM = { rest: [-1.05, -0.5] as [number, number], open: [-1.34, -0.2] as [number, number] }
const BASE_TILT = -0.74, SPREAD = 2.9
const smoothstep = (t: number) => { t = t < 0 ? 0 : t > 1 ? 1 : t; return t * t * (3 - 2 * t) }
// deterministic per-node jitter so a layout is stable across redraws (their Math.imul hash, same idea)
const hash01 = (a: number, b: number) => {
  let n = Math.imul(a + 1, 2654435761) ^ Math.imul(b + 7, 1597334677)
  n = Math.imul(n ^ (n >>> 15), 2246822507); n ^= n >>> 13
  return (n >>> 0) % 10007 / 10007
}

function project(X: number, Y: number, Z: number, yaw: number, tilt: number) {
  const cx = Math.cos(yaw), sx = Math.sin(yaw)
  const x1 = X * cx - Y * sx, y1 = X * sx + Y * cx
  const ct = Math.cos(tilt), st = Math.sin(tilt)
  const y2 = y1 * ct - Z * st, z2 = y1 * st + Z * ct
  // z2 is already in layout units (hundreds), so it divides directly. Scaling it first made the denominator
  // go negative and folded the whole graph onto the origin.
  const f = 1500, k = f / (f + z2)                // gentle perspective: far side reads smaller
  return { x: x1 * k, y: y2 * k, depth: z2 }
}

// Goodfire's ten-colour ink palette, read from their hero bundle. Warm and cool are interleaved so adjacent
// biological tiers never sit on neighbouring hues.
export const COLORS: Record<string, string> = {
  Drug: '#2F6FA8', Gene: '#2EA38F', Disease: '#E4572E', Phenotype: '#F2B134', Pathway: '#7B5EA7',
  Anatomy: '#6B7275', BiologicalProcess: '#5FA35A', CellularComponent: '#4A5356',
  MolecularFunction: '#C7466B', Exposure: '#F08646',
}
export type GNode = { id: string; label: string; name: string; approved?: boolean }
export type GEdge = { id: string; source: string; target: string; type: string; relation?: string; score?: number; phase?: number; sources?: string[] }

export type GraphApi = { layout: (n?: string) => void; fit: () => void; fitTrace: () => void; removeSelected: () => void;
  pinSelected: () => void; unpinAll: () => void; hideType: (t: string) => void; png: () => void; tidy: () => void
  bowl: (preset?: 'rest' | 'open') => void; spin: (d: number) => void; restyle: () => void
  orbit: (on: boolean) => void; selectedIds: () => string[] }
const reduced = () => typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches
const cssVar = (n: string, fb: string) => {
  if (typeof getComputedStyle === 'undefined') return fb
  return getComputedStyle(document.documentElement).getPropertyValue(n).trim() || fb
}
const TRACE = '#C7466B'   // Goodfire rose; reads on both paper and graphite

/**
 * The whole Cytoscape stylesheet, built from the CSS theme tokens so the graph is never "dark ink on dark" or
 * "white selection on white paper". Called at mount and again by restyle() on every theme switch.
 *
 * Edge colours reuse the node palette of the type they lead to (drug→gene in Drug blue, disease→gene in
 * Disease vermilion, pathway→gene in Pathway violet), so the colour of a line says what kind of claim it is
 * without a second legend. Interactome edges stay neutral and faint: they are context, not evidence.
 */
function sheet() {
  const ink = cssVar('--graph-ink', '#9aa3b2'), label = cssVar('--node-label', '#e6e8ec')
  const bg = cssVar('--graph-bg', '#17191d'), stroke = cssVar('--node-stroke', 'rgba(255,255,255,.55)')
  const sel = cssVar('--sel-ink', '#ffffff'), appr = cssVar('--approved', '#F2B134'), mut = cssVar('--mut', '#858b96')
  const line = cssVar('--line2', 'rgba(255,255,255,.16)'), tx2 = cssVar('--tx2', '#b3b8c1'), acc = cssVar('--acc', '#6FA8D6')
  const edge = (type: string, col: string, extra: object = {}) =>
    ({ selector: `edge[type = "${type}"]`, style: { 'line-color': col, 'target-arrow-color': col, ...extra } })
  return [
    { selector: 'node', style: { 'background-color': 'data(color)', shape: 'data(shape)', label: 'data(short)', color: label,
      'font-family': cssVar('--font', 'system-ui'), 'font-size': 10, 'font-weight': 500, 'text-valign': 'bottom', 'text-margin-y': 4,
      // 8 meant every label vanished below zoom 0.8 - which is exactly what a graph with more than a
      // handful of nodes fits to, so expanding the graph silently erased every name.
      'text-wrap': 'ellipsis', 'text-max-width': '120px', 'min-zoomed-font-size': 4,
      'text-outline-color': bg, 'text-outline-width': 2.5, 'text-outline-opacity': 0.9,
      width: 'data(size)', height: 'data(size)', 'border-width': 1.2, 'border-color': stroke, 'border-opacity': 0.9,
      'underlay-color': TRACE, 'underlay-opacity': 0, 'underlay-padding': 6, 'underlay-shape': 'ellipse',
      opacity: 'data(depth)',
      'transition-property': 'opacity, text-opacity, border-width, border-color, underlay-opacity, underlay-padding',
      'transition-duration': 200, 'transition-timing-function': 'ease-out' } },
    // approved drugs: a double ring reads at every zoom and does not depend on hue alone
    { selector: 'node[approved]', style: { 'border-width': 3, 'border-color': appr, 'border-style': 'double' } },
    { selector: 'node.focus', style: { 'border-width': 3.5, 'border-color': sel, 'font-weight': 700 } },
    // Every edge states its relation. It used to be drawn only on .hl / .nbr, so an un-hovered graph was a
    // bundle of anonymous arrows: the reader could see THAT two things were connected but not HOW, which is
    // the only part that carries meaning. min-zoomed-font-size hides the text when the graph is zoomed far
    // out, so a dense view stays readable instead of becoming a wall of words.
    { selector: 'edge', style: { width: 1.1, 'line-color': ink, 'target-arrow-color': ink, 'target-arrow-shape': 'triangle',
      'curve-style': 'straight', 'arrow-scale': 0.75, opacity: 0.42, 'font-size': 9, color: tx2, 'text-rotation': 'autorotate',
      label: 'data(rel)', 'text-opacity': 0.68, 'min-zoomed-font-size': 7, 'text-max-width': '110px', 'text-wrap': 'ellipsis',
      'text-background-color': bg, 'text-background-opacity': 0.6, 'text-background-padding': '2px', 'text-background-shape': 'roundrectangle',
      'transition-property': 'opacity, width, line-color, target-arrow-color', 'transition-duration': 200, 'transition-timing-function': 'ease-out' } },
    edge('DRUG_DISEASE', COLORS.Disease, { opacity: 0.85, width: 1.9 }),
    edge('DRUG_GENE', COLORS.Drug, { opacity: 0.7, width: 1.4 }),
    edge('DISEASE_GENE', COLORS.Disease, { opacity: 0.55 }),
    edge('PATHWAY_GENE', COLORS.Pathway, { opacity: 0.55 }),
    edge('DRUG_PHENOTYPE', COLORS.Phenotype, { opacity: 0.6 }),
    edge('DISEASE_PHENOTYPE', COLORS.Phenotype, { opacity: 0.5 }),
    edge('GENE_GENE', line, { opacity: 0.5, 'target-arrow-shape': 'none', width: 0.8 }),
    edge('ANATOMY_GENE', line, { opacity: 0.35, 'target-arrow-shape': 'none', width: 0.8 }),
    { selector: 'edge[relation = "CONTRAINDICATION"]', style: { 'line-style': 'dashed', 'line-dash-pattern': [5, 4] } },
    { selector: 'node.tierlbl', style: { 'background-opacity': 0, 'border-width': 0, label: 'data(name)', color: mut,
      'font-size': 10.5, 'font-weight': 650, 'text-valign': 'center', 'text-transform': 'uppercase',
      'text-outline-width': 0, 'text-max-width': '200px', 'min-zoomed-font-size': 0, opacity: 1, events: 'no', 'z-index': 0 } },
    { selector: '.dim', style: { opacity: 0.12, 'text-opacity': 0 } },
    { selector: 'node.hl', style: { 'border-width': 3, 'border-color': sel, 'underlay-opacity': 0.34, 'font-size': 12.5, 'font-weight': 700,
      color: label, label: 'data(short)', 'min-zoomed-font-size': 0, 'text-max-width': '150px', 'z-index': 20 } },
    { selector: 'edge.hl', style: { width: 3.2, 'line-color': TRACE, 'target-arrow-color': TRACE, opacity: 1, label: 'data(rel)',
      'text-background-opacity': 0.92, 'z-index': 19 } },
    { selector: 'edge.nbr', style: { width: 2.2, 'line-color': TRACE, 'target-arrow-color': TRACE, opacity: 0.95,
      label: 'data(rel)', 'text-background-opacity': 0.88, 'z-index': 18 } },
    { selector: 'node.nbrnode', style: { 'border-width': 2.2, 'border-color': TRACE, opacity: 1, label: 'data(short)', 'min-zoomed-font-size': 0, 'z-index': 19 } },
    { selector: 'node.hover', style: { 'border-width': 3, 'border-color': TRACE, 'underlay-color': TRACE, 'underlay-opacity': 0.18,
      'underlay-padding': 10, label: 'data(name)', 'font-size': 12, 'font-weight': 700, 'min-zoomed-font-size': 0,
      'text-max-width': '180px', 'z-index': 30, opacity: 1 } },
    { selector: 'node:selected', style: { 'border-width': 3.5, 'border-color': sel, 'underlay-color': sel, 'underlay-opacity': 0.16,
      'underlay-padding': 9, 'z-index': 25, opacity: 1 } },
    { selector: 'edge:selected', style: { width: 3, 'line-color': sel, 'target-arrow-color': sel, opacity: 1 } },
    { selector: 'node.pinned', style: { shape: 'round-rectangle', 'border-width': 2.5, 'border-color': acc } },
  ]
}

/** Scale each node by how connected it is, so hubs read as hubs at a glance. */
function sizeByDegree(c: cytoscape.Core) {
  const real = c.nodes().filter((n: any) => !n.hasClass('tierlbl'))
  const max = Math.max(1, ...real.map((n: any) => n.degree(false) as number))
  real.forEach((n: any) => {
    const base = ['Disease', 'Drug'].includes(n.data('raw')?.label) ? 26 : 17
    n.data('size', Math.round(base + 20 * Math.sqrt(n.degree(false) / max)))
    return undefined
  })
}

/**
 * Layered left-to-right layout along the mechanistic chain
 *   drug/exposure -> gene -> pathway/process -> phenotype -> disease
 * A force layout shows that something is connected; this shows WHICH WAY the explanation runs, which is the
 * thing a reader is actually trying to follow. Within each column nodes are ordered by the mean position of
 * their neighbours (one barycentre pass) to cut edge crossings.
 */
function flow(c: cytoscape.Core) {
  c.nodes('.tierlbl').remove()
  const real = c.nodes().filter((n: any) => !n.hasClass('tierlbl'))
  if (real.length === 0) return
  const cols: any[][] = [[], [], [], [], []]
  real.forEach((n: any) => { cols[Math.min(4, Math.max(0, n.data('tier') ?? 2))].push(n) })
  const used = cols.map((col, i) => [i, col] as const).filter(([, col]) => col.length)
  const COLW = 300, ROWH = 86
  const order = new Map<string, number>()
  used.forEach(([, col]) => col.forEach((n: any, i: number) => order.set(n.id(), i)))
  for (let pass = 0; pass < 3; pass++) {
    used.forEach(([, col]) => {
      const bary = new Map<string, number>()
      col.forEach((n: any) => {
        const nb = n.neighborhood('node').filter((m: any) => order.has(m.id()))
        const vals = nb.map((m: any) => order.get(m.id()) as number)
        bary.set(n.id(), vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : order.get(n.id()) ?? 0)
      })
      col.sort((a, b) => (bary.get(a.id()) as number) - (bary.get(b.id()) as number))
      col.forEach((n: any, i: number) => order.set(n.id(), i))
    })
  }
  // A tier with forty genes in it would make one 3,000px column and the whole graph would shrink to a dot,
  // so tall columns wrap into sub-columns and the row pitch adapts to the canvas instead of being fixed.
  const H = Math.max(c.height() - 140, 420)
  const tallest = Math.max(...used.map(([, col]) => col.length))
  const ROW = Math.max(30, Math.min(ROWH, H / Math.max(tallest, 1)))
  const perCol = Math.max(4, Math.floor(H / ROW))
  let x = 0
  const placed: Array<[number, number]> = []
  used.forEach(([tier, col]) => {
    const subs = Math.ceil(col.length / perCol)
    const startX = x
    for (let s2 = 0; s2 < subs; s2++) {
      const part = col.slice(s2 * perCol, (s2 + 1) * perCol)
      const off = (Math.min(perCol, tallest) - part.length) / 2
      part.forEach((n: any, i: number) => n.position({ x, y: (i + off) * ROW }))
      x += subs > 1 ? COLW * 0.55 : COLW
    }
    placed.push([tier, (startX + x - (subs > 1 ? COLW * 0.55 : COLW)) / 2])
  })
  placed.forEach(([tier, cx]) => {
    c.add({ group: 'nodes', data: { id: `__tier_${tier}`, name: TIER_LABEL[tier], size: 1, color: '#000', shape: 'ellipse' },
            position: { x: cx, y: -ROW * 2 }, classes: 'tierlbl', selectable: false, grabbable: false } as any)
  })
  sizeByDegree(c)
  const hl = c.elements('.hl')
  // With a trace active, fill the canvas with the trace itself: the untraced remainder is context, not the
  // subject, and fitting to all 80 nodes shrinks the explanation to an unreadable thread.
  const target = hl.nonempty() ? hl.union(c.nodes('.tierlbl')) : c.elements()
  c.animate({ fit: { eles: target, padding: 70 }, duration: reduced() ? 0 : 420, easing: 'ease-in-out-cubic' } as any)
}

/**
 * Lay the graph out as concentric tiers on a tilted plane and project to 2D.
 * yaw/tilt are the camera; changing them re-projects the SAME 3D structure, which is what gives the
 * "same network from another angle" reading rather than a different layout each time.
 */
/**
 * The 3D points behind the bowl, cached per graph.
 *
 * bowl() used to recompute the ring geometry AND remove/re-add the tier-label nodes on every call. That is
 * fine for a camera preset that fires twice, and ruinous at 60 fps: adding and removing nodes mid-drag
 * churns Cytoscape's internal indices and the labels visibly flicker. Orbiting therefore re-projects THESE
 * points instead, touching only positions.
 */
type BowlGeom = { pts: Array<[any, number, number, number]>; lbls: Array<[number, number, number]> }
const GEOM = new WeakMap<cytoscape.Core, BowlGeom>()

/** Re-project the cached bowl at a new camera. No animation, no fit, no element churn - orbit calls this. */
export function orbitTo(c: cytoscape.Core, yaw: number, tilt: number) {
  const g = GEOM.get(c)
  if (!g) return false
  g.pts.forEach(([n, X, Y, Z]) => {
    if (n.removed && n.removed()) return
    const p = project(X, Y, Z, yaw, tilt)
    n.position({ x: p.x * (SPREAD / 2.9), y: p.y * (SPREAD / 2.9) })
    n.data('depth', Math.max(0.35, Math.min(1, (p.depth + 400) / 800)))
  })
  g.lbls.forEach(([tier, R, Z]) => {
    const n = c.getElementById(`__tier_${tier}`)
    if (!n || n.length === 0) return
    const lp = project(0, -(R + 30), Z, yaw, tilt)
    n.position({ x: lp.x * (SPREAD / 2.9), y: lp.y * (SPREAD / 2.9) })
  })
  return true
}

function bowl(c: cytoscape.Core, yaw: number, tilt: number, animate = true, doFit = true) {
  c.nodes('.tierlbl').remove()
  GEOM.delete(c)
  const real = c.nodes().filter((n: any) => !n.hasClass('tierlbl'))
  if (real.length === 0) return
  const cols: any[][] = [[], [], [], [], []]
  real.forEach((n: any) => { cols[Math.min(4, Math.max(0, n.data('tier') ?? 2))].push(n) })
  // Radii are tuned so the projected dish is about as wide as the canvas: bigger rings look impressive in
  // isolation but force the fit to zoom out until the specks are unreadable.
  const R0 = 105, dR = 92, LIFT = 46
  const pts: Array<[any, number, number]> = []
  const geo: BowlGeom = { pts: [], lbls: [] }
  cols.forEach((col, tier) => {
    if (!col.length) return
    const R = R0 + tier * dR
    // a bowl: outer tiers sit higher, so the structure reads as a dish rather than a flat disc
    const Z = (tier * tier) * LIFT * 0.22 - 40
    col.forEach((n: any, i: number) => {
      const jitter = (hash01(tier, i) - 0.5) * 0.35
      const theta = (i / col.length) * Math.PI * 2 + jitter + tier * 0.4
      const rr = R * (0.94 + hash01(i, tier) * 0.12)
      const X = Math.cos(theta) * rr, Y = Math.sin(theta) * rr
      geo.pts.push([n, X, Y, Z])
      const p = project(X, Y, Z, yaw, tilt)
      pts.push([n, p.x * (SPREAD / 2.9), p.y * (SPREAD / 2.9)])
      // depth cue: nearer nodes are larger and fully opaque
      const d = (p.depth + 400) / 800
      n.data('depth', Math.max(0.35, Math.min(1, d)))
    })
    geo.lbls.push([tier, R, Z])
    const lp = project(0, -(R + 30), Z, yaw, tilt)
    c.add({ group: 'nodes', data: { id: `__tier_${tier}`, name: TIER_LABEL[tier], size: 1, color: '#000', shape: 'ellipse' },
            position: { x: lp.x * (SPREAD / 2.9), y: lp.y * (SPREAD / 2.9) },
            classes: 'tierlbl', selectable: false, grabbable: false } as any)
  })
  if (animate && !reduced()) {
    pts.forEach(([n, x, y]) => n.animate({ position: { x, y } } as any, { duration: 520, easing: 'ease-in-out-cubic' }))
  } else pts.forEach(([n, x, y]) => n.position({ x, y }))
  GEOM.set(c, geo)
  sizeByDegree(c)
  // The bowl IS the subject here, so frame the whole dish - fitting to the trace alone collapses the view.
  // doFit is false while the camera is easing: re-fitting on every frame makes sixty fits fight each other.
  if (doFit) setTimeout(() => c.animate({ fit: { eles: c.elements(), padding: 60 }, duration: reduced() ? 0 : 360, easing: 'ease-in-out-cubic' } as any),
                        animate && !reduced() ? 540 : 0)
}

/**
 * A VOLUME, not a dish.
 *
 * The bowl arranges everything on one curved surface, which is 3D geometry but still reads as a plane seen
 * at an angle - and "make the graph 3D" does not mean that to anyone. Here each biological tier becomes a
 * concentric SHELL and its nodes are spread over that shell, so the structure has genuine inside and
 * outside: the disease sits at the centre, its genes in the first shell around it, pathways beyond, and
 * turning the camera moves nodes past one another instead of just foreshortening a disc.
 *
 * Points are placed by a Fibonacci spiral rather than at random, because random points on a sphere clump
 * badly at small n and a 15-node subgraph is exactly that case. The golden-angle spiral gives near-even
 * spacing at any count, and the same deterministic hash the bowl uses keeps a given graph stable across
 * redraws.
 */
function globe(c: cytoscape.Core, yaw: number, tilt: number, animate = true, doFit = true) {
  c.nodes('.tierlbl').remove()
  GEOM.delete(c)
  const real = c.nodes().filter((n: any) => !n.hasClass('tierlbl'))
  if (real.length === 0) return
  const cols: any[][] = [[], [], [], [], []]
  real.forEach((n: any) => { cols[Math.min(4, Math.max(0, n.data('tier') ?? 2))].push(n) })
  const R0 = 70, dR = 86
  const geo: BowlGeom = { pts: [], lbls: [] }
  const placed: Array<[any, number, number]> = []
  const GOLDEN = Math.PI * (3 - Math.sqrt(5))
  // Whatever the subgraph is ABOUT goes in the middle, and shells are ordered by distance from it.
  //
  // Placing shells by raw tier index put the single disease node on the OUTERMOST shell - at one edge of
  // the volume, with every edge fanning away from a corner. A one-node tier is the thing being asked
  // about, so it belongs at the origin; the tiers either side of it become the first shell, and so on.
  const sizes = cols.map((c) => c.length)
  let hub = sizes.findIndex((n) => n === 1)
  if (hub < 0) hub = sizes.indexOf(Math.max(...sizes))      // no singleton: anchor on the biggest tier
  cols.forEach((col, tier) => {
    if (!col.length) return
    if (col.length === 1 && tier === hub) {
      const node = col[0]
      geo.pts.push([node, 0, 0, 0])
      const pr = project(0, 0, 0, yaw, tilt)
      placed.push([node, pr.x * (SPREAD / 2.9), pr.y * (SPREAD / 2.9)])
      node.data('depth', 1)
      return
    }
    const R = R0 + Math.max(0, Math.abs(tier - hub) - (sizes[hub] === 1 ? 1 : 0)) * dR
    const n = col.length
    col.forEach((node: any, i: number) => {
      // Fibonacci sphere: y sweeps the poles linearly, theta advances by the golden angle
      const yy = n === 1 ? 0 : 1 - (i / (n - 1)) * 2
      const rad = Math.sqrt(Math.max(0, 1 - yy * yy))
      const th = GOLDEN * i + hash01(tier, i) * 0.6
      const rr = R * (0.93 + hash01(i, tier) * 0.14)
      const X = Math.cos(th) * rad * rr, Y = yy * rr, Z = Math.sin(th) * rad * rr
      geo.pts.push([node, X, Y, Z])
      const pr = project(X, Y, Z, yaw, tilt)
      placed.push([node, pr.x * (SPREAD / 2.9), pr.y * (SPREAD / 2.9)])
      node.data('depth', Math.max(0.35, Math.min(1, (pr.depth + 400) / 800)))
    })
  })
  if (animate && !reduced()) {
    placed.forEach(([n, x, y]) => n.animate({ position: { x, y } } as any, { duration: 520, easing: 'ease-in-out-cubic' }))
  } else placed.forEach(([n, x, y]) => n.position({ x, y }))
  GEOM.set(c, geo)
  sizeByDegree(c)
  if (doFit) setTimeout(() => c.animate({ fit: { eles: c.elements(), padding: 70 }, duration: reduced() ? 0 : 360, easing: 'ease-in-out-cubic' } as any),
                        animate && !reduced() ? 540 : 0)
}

/**
 * Paint the bowl itself: concentric tier rings projected at the same camera, filled with a soft
 * bottom-to-top wash so the dish has a visible floor and rim.
 *
 * Without this the nodes float with nothing to sit on and there is no way to see where the structure starts
 * or which way it is tilted - which is exactly the orientation Goodfire's hero gets from its ring scaffold.
 */
function paintBowl(cv: HTMLCanvasElement, cy: cytoscape.Core, yaw: number, tilt: number, ink: string, paper: boolean) {
  const dpr = Math.min(devicePixelRatio || 1, 2)
  const w = cv.clientWidth, h = cv.clientHeight
  if (!w || !h) return
  cv.width = w * dpr; cv.height = h * dpr
  const g = cv.getContext('2d'); if (!g) return
  g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h)
  const pan = cy.pan(), z = cy.zoom()
  const R0 = 105, dR = 92, LIFT = 46
  const toScreen = (X: number, Y: number, Z: number) => {
    const p = project(X, Y, Z, yaw, tilt)
    return { x: p.x * z + pan.x, y: p.y * z + pan.y }
  }
  // floor wash: bottom of the dish is denser, rim fades out
  const mid = toScreen(0, 0, -40)
  const far = toScreen(0, R0 + 4 * dR, (16) * LIFT * 0.22 - 40)
  const grad = g.createLinearGradient(mid.x, Math.max(mid.y, far.y), mid.x, Math.min(mid.y, far.y) - 120 * z)
  grad.addColorStop(0, paper ? 'rgba(29,39,42,.085)' : 'rgba(170,200,255,.085)')
  grad.addColorStop(1, 'rgba(0,0,0,0)')
  for (let tier = 4; tier >= 0; tier--) {
    const R = R0 + tier * dR, Z = tier * tier * LIFT * 0.22 - 40
    g.beginPath()
    for (let a = 0; a <= 72; a++) {
      const th = (a / 72) * Math.PI * 2
      const p = toScreen(Math.cos(th) * R, Math.sin(th) * R, Z)
      a ? g.lineTo(p.x, p.y) : g.moveTo(p.x, p.y)
    }
    g.closePath()
    if (tier === 4) { g.fillStyle = grad; g.fill() }
    g.strokeStyle = ink; g.lineWidth = tier === 0 ? 1.4 : 1
    g.globalAlpha = 0.32 - tier * 0.045
    g.stroke(); g.globalAlpha = 1
  }
  // spokes mark the tilt axis so the direction of depth is unambiguous
  g.globalAlpha = 0.16; g.strokeStyle = ink; g.lineWidth = 1
  for (let k = 0; k < 8; k++) {
    const th = (k / 8) * Math.PI * 2
    const a = toScreen(Math.cos(th) * R0, Math.sin(th) * R0, -40)
    const b = toScreen(Math.cos(th) * (R0 + 4 * dR), Math.sin(th) * (R0 + 4 * dR), 16 * LIFT * 0.22 - 40)
    g.beginPath(); g.moveTo(a.x, a.y); g.lineTo(b.x, b.y); g.stroke()
  }
  g.globalAlpha = 1
}

export default function GraphCanvas({ nodes, edges, highlight, focusIds, onNode, onEdge, onExpand, onApi, onSelect, onBackground, onHover }: {
  nodes: GNode[]; edges: GEdge[]; highlight: { edgeIds: Set<string>; nodeIds: Set<string> }; focusIds: string[]
  onNode: (n: GNode) => void; onEdge: (e: GEdge) => void; onExpand: (id: string) => void
  onApi?: (a: GraphApi) => void; onSelect?: (n: number) => void; onBackground?: () => void
  onHover?: (n: GNode | null) => void }) {
  const el = useRef<HTMLDivElement>(null); const cy = useRef<cytoscape.Core | null>(null)
  const bowlCv = useRef<HTMLCanvasElement>(null)
  const cbs = useRef({ onNode, onEdge, onExpand, onSelect, onBackground, onHover }); cbs.current = { onNode, onEdge, onExpand, onSelect, onBackground, onHover }
  const lastHl = useRef<unknown>(null)
  const pos = useRef<Record<string, { x: number; y: number }>>({})
  const cam = useRef<[number, number]>([...CAM.rest] as [number, number])
  const mode = useRef<'free' | 'bowl' | 'globe'>('free')
  const orbiting = useRef(false)          // is drag-to-orbit armed?
  const dragging = useRef<null | { x: number; y: number; yaw: number; tilt: number }>(null)
  const redrawRef = useRef<() => void>(() => {})
  const cleanups = useRef<Array<() => void>>([])

  useEffect(() => {
    cy.current = cytoscape({
      // Drag on empty canvas PANS; hold shift to rubber-band select. That is the behaviour people expect
      // from a map, and it keeps panning available at every zoom level.
      container: el.current, wheelSensitivity: 0.25, minZoom: 0.05, maxZoom: 4,
      boxSelectionEnabled: true, selectionType: 'additive', autoungrabify: false, userPanningEnabled: true,
      style: sheet() as any,
    })
    cy.current.on('tap', (e) => { if (e.target === cy.current) cbs.current.onBackground?.() })
    cy.current.on('tap', 'node', (e) => {
      // shift / ctrl / cmd keeps the current selection and adds to it; a plain click replaces it
      const oe: any = e.originalEvent || {}
      if (oe.shiftKey || oe.ctrlKey || oe.metaKey) { e.target.select(); return }
      cbs.current.onNode(e.target.data().raw)
    })
    cy.current.on('mouseover', 'node', (e) => {
      // light this node AND everything it touches, so a hover answers "what is this connected to?"
      const n = e.target
      n.addClass('hover'); n.connectedEdges().addClass('nbr'); n.neighborhood('node').addClass('nbrnode')
      cbs.current.onHover?.(n.data().raw)
    })
    cy.current.on('mouseout', 'node', (e) => {
      e.target.removeClass('hover')
      cy.current!.elements('.nbr, .nbrnode').removeClass('nbr nbrnode')
      cbs.current.onHover?.(null)
    })
    cy.current.on('dragfree', 'node', (e) => { pos.current[e.target.id()] = { ...e.target.position() }; e.target.addClass('pinned') })
    cy.current.on('select unselect', () => cbs.current.onSelect?.(cy.current!.$('node:selected').length))
    cy.current.on('cxttap', 'node', (e) => { pos.current[e.target.id()] = undefined as any; e.target.remove() })
    cy.current.on('dbltap', 'node', (e) => cbs.current.onExpand(e.target.id()))
    cy.current.on('tap', 'edge', (e) => cbs.current.onEdge(e.target.data().raw))
    const redraw = () => {
      const c = bowlCv.current
      if (!c || !cy.current) return
      // the ring scaffold belongs to the dish; a volume has no floor to draw
      if (mode.current !== 'bowl') { const g = c.getContext('2d'); g && g.clearRect(0, 0, c.width, c.height); return }
      paintBowl(c, cy.current, cam.current[0], BASE_TILT + cam.current[1],
                cssVar('--graph-ink', '#9aa3b2'),
                document.documentElement.getAttribute('data-theme') === 'light')
    }
    redrawRef.current = redraw
    cy.current.on('pan zoom resize', redraw)

    // ---- drag to orbit -------------------------------------------------------------------------
    // The bowl was always 3D - project() does a real perspective divide and the nodes carry a depth cue -
    // but the camera only ever moved between two fixed presets, so it read as a picture OF a 3D thing
    // rather than a thing you can turn. These handlers put the camera in the user's hand.
    //
    // Cytoscape's own panning is switched OFF while orbit is armed: otherwise a drag would pan the canvas
    // and rotate the scene at the same time, and neither would feel controllable.
    const host = el.current!
    const down = (e: PointerEvent) => {
      if (!orbiting.current || mode.current === 'free' || e.button !== 0) return
      const c = cy.current!
      // a drag that starts on a node should still move the node, not the camera
      const hit = c.nodes().filter((n: any) => {
        const bb = n.renderedBoundingBox(); const r = host.getBoundingClientRect()
        const x = e.clientX - r.left, y = e.clientY - r.top
        return x >= bb.x1 && x <= bb.x2 && y >= bb.y1 && y <= bb.y2
      })
      if (hit.length) return
      dragging.current = { x: e.clientX, y: e.clientY, yaw: cam.current[0], tilt: cam.current[1] }
      host.setPointerCapture?.(e.pointerId)
      host.classList.add('orbiting')
    }
    const move = (e: PointerEvent) => {
      const d = dragging.current
      if (!d) return
      e.preventDefault()
      // ~1 screen width = half a turn.
      //
      // The vertical clamp is tight on purpose, and the first version was not: it allowed the camera to
      // reach about 85 degrees, where the dish goes edge-on, every ring collapses onto one line and the
      // labels pile up illegibly. Offsets are relative to BASE_TILT (-0.74 rad), so this range keeps the
      // total between roughly -1.14 and -0.29 rad - steep enough to read as depth, never flat enough to
      // lose the structure.
      const yaw = d.yaw + (e.clientX - d.x) * 0.006
      const tilt = Math.max(-0.40, Math.min(0.45, d.tilt - (e.clientY - d.y) * 0.004))
      cam.current = [yaw, tilt]
      if (orbitTo(cy.current!, yaw, BASE_TILT + tilt)) redraw()
    }
    const up = (e: PointerEvent) => {
      if (!dragging.current) return
      dragging.current = null
      host.releasePointerCapture?.(e.pointerId)
      host.classList.remove('orbiting')
      // Re-frame ONCE, when the drag ends. Fitting during the drag was the documented bug that had sixty
      // fits a second fighting each other; not fitting at all leaves the dish drifting off-centre as the
      // projection changes shape.
      const c = cy.current
      if (c) {
        c.animate({ fit: { eles: c.elements(), padding: 60 }, duration: reduced() ? 0 : 260,
                    easing: 'ease-in-out-cubic' } as any)
        setTimeout(redraw, reduced() ? 0 : 300)
      }
    }
    host.addEventListener('pointerdown', down)
    host.addEventListener('pointermove', move)
    host.addEventListener('pointerup', up)
    host.addEventListener('pointercancel', up)
    cleanups.current.push(() => {
      host.removeEventListener('pointerdown', down); host.removeEventListener('pointermove', move)
      host.removeEventListener('pointerup', up); host.removeEventListener('pointercancel', up)
    })
    onApi?.({
      tidy: () => { mode.current = 'free'; orbiting.current = false; cy.current!.userPanningEnabled(true)
                    el.current?.classList.remove('orbit-armed'); flow(cy.current!); redraw() },
      // Arming orbit takes panning away from the drag gesture and gives it to the camera. Entering also
      // forces the bowl, because orbiting a force layout would rotate nothing - the depth is in the bowl.
      orbit: (on: boolean) => {
        const c = cy.current!; orbiting.current = on
        c.userPanningEnabled(!on)
        el.current?.classList.toggle('orbit-armed', on)
        // Entering 3D puts the graph in the VOLUME layout, because that is what "3D" means to a reader -
        // the bowl is 3D geometry but still reads as one surface seen at an angle.
        if (on && mode.current !== 'globe') { mode.current = 'globe'; globe(c, cam.current[0], BASE_TILT + cam.current[1]) }
        if (!on) { mode.current = 'bowl'; bowl(c, cam.current[0], BASE_TILT + cam.current[1]) }
        redraw()
      },
      bowl: (preset: 'rest' | 'open' = 'rest') => {
        const from = cam.current, to = CAM[preset]
        mode.current = 'bowl'
        if (reduced()) { cam.current = [...to] as [number, number]; bowl(cy.current!, to[0], BASE_TILT + to[1], false, true); return }
        // ease between the two camera presets instead of cutting, so the eye keeps track of which node is which
        const t0 = performance.now(), DUR = 620
        const step = () => {
          const k = smoothstep(Math.min(1, (performance.now() - t0) / DUR))
          const yaw = from[0] + (to[0] - from[0]) * k, tl = from[1] + (to[1] - from[1]) * k
          cam.current = [yaw, tl]
          bowl(cy.current!, yaw, BASE_TILT + tl, false, false); redraw()
          if (k < 1) requestAnimationFrame(step)
          else { bowl(cy.current!, yaw, BASE_TILT + tl, false, true); setTimeout(redraw, 420) }
        }
        requestAnimationFrame(step)
      },
      restyle: () => {
        const c = cy.current!
        c.style(sheet() as any)                          // rebuild from the new theme's tokens, nothing cached
        redraw()
      },
      spin: (d: number) => {
        mode.current = 'bowl'
        cam.current = [cam.current[0] + d, cam.current[1]]
        bowl(cy.current!, cam.current[0], BASE_TILT + cam.current[1], false)
        redraw()
      },
      layout: (n = 'fcose') => { mode.current = n === 'flow' ? 'free' : 'free'; redraw(); return n === 'flow' ? flow(cy.current!) : cy.current!.layout({ name: n === 'cose' ? 'fcose' : n, animate: true, animationDuration: 400,
        quality: 'proof', nodeSeparation: 110, idealEdgeLength: (e: any) => (e.data('type') === 'GENE_GENE' ? 55 : 95),
        nodeRepulsion: () => 9000, padding: 40,
        stop: () => sizeByDegree(cy.current!),
        // keep pinned nodes where the user put them
        fixedNodeConstraint: cy.current!.$('node.pinned').map((x: any) => ({ nodeId: x.id(), position: x.position() })) } as any).run() },
      fit: () => cy.current!.animate({ fit: { eles: cy.current!.elements(), padding: 40 }, duration: reduced() ? 0 : 260, easing: 'ease-in-out-cubic' } as any),
      fitTrace: () => {
        const c = cy.current!
        let h = c.elements('.hl')
        if (h.empty()) return
        // A single traced node has no extent, so fitting to it alone zooms to maximum and the surrounding
        // labels smear across the canvas. Include its immediate neighbourhood so the trace keeps its context.
        if (h.filter('node').length <= 1) h = h.closedNeighborhood()
        c.animate({ fit: { eles: h, padding: 90 }, duration: reduced() ? 0 : 380, easing: 'ease-in-out-cubic',
                    complete: () => { if (c.zoom() > 1.15) { c.zoom(1.15); c.center(h) } } } as any)
      },
      removeSelected: () => cy.current!.$(':selected').remove(),
      selectedIds: () => cy.current!.$('node:selected').map((x: any) => x.id() as string),
      pinSelected: () => cy.current!.$('node:selected').forEach((x) => { pos.current[x.id()] = { ...x.position() }; x.addClass('pinned') }),
      unpinAll: () => { pos.current = {}; cy.current!.$('node').removeClass('pinned') },
      hideType: (t) => cy.current!.$(`node[label = "${t}"]`).remove(),
      png: () => { const u = cy.current!.png({ full: true, bg: cssVar('--graph-bg', '#17191d'), scale: 2 }); const a = document.createElement('a'); a.href = u; a.download = 'subgraph.png'; a.click() },
    })
    return () => { cleanups.current.forEach((f) => f()); cleanups.current = []; cy.current?.destroy() }
  }, [])

  useEffect(() => {
    const c = cy.current!; const have = new Set(c.elements().map((x) => x.id()))
    const add: any[] = []
    nodes.forEach((n) => { if (!have.has(n.id)) add.push({ group: 'nodes', data: { id: n.id, raw: n, name: n.name, color: COLORS[n.label] || '#9ca3af', shape: SHAPES[n.label] || 'ellipse', tier: TIER[n.label] ?? 2,
      bg: cssVar('--graph-bg', '#171d2a'),
      short: n.name.length > 26 ? n.name.slice(0, 24) + '…' : n.name,
      size: n.label === 'Disease' || n.label === 'Drug' ? 28 : 18, approved: n.approved ? 1 : undefined } }) })
    edges.forEach((e) => { if (!have.has(e.id) && (have.has(e.source) || nodes.find((n) => n.id === e.source)) && (have.has(e.target) || nodes.find((n) => n.id === e.target))) add.push({ group: 'edges', data: { id: e.id, source: e.source, target: e.target, type: e.type, relation: e.relation, bg: cssVar('--graph-bg', '#171d2a'), rel: (e.relation || e.type || '').toLowerCase().replace(/_/g, ' '), raw: e } }) })
    if (add.length) {
      c.add(add)
      Object.entries(pos.current).forEach(([id, p]) => { const n = c.getElementById(id); if (n.nonempty() && p) { n.position(p); n.addClass('pinned') } })
      c.layout({ name: 'fcose', animate: false, quality: 'default', nodeSeparation: 110,
                 nodeRepulsion: () => 9000, idealEdgeLength: (e: any) => (e.data('type') === 'GENE_GENE' ? 55 : 95), padding: 40,
                 stop: () => sizeByDegree(c),
                 fixedNodeConstraint: c.$('node.pinned').map((x: any) => ({ nodeId: x.id(), position: x.position() })) } as any).run()
    }
    // drop elements no longer present
    const ids = new Set([...nodes.map((n) => n.id), ...edges.map((e) => e.id)]); c.elements().filter((x) => !ids.has(x.id())).remove()
  }, [nodes, edges])

  useEffect(() => {
    const c = cy.current!; c.elements().removeClass('hl focus dim')
    const on = highlight.edgeIds.size + highlight.nodeIds.size > 0
    const hl = c.collection()
    highlight.edgeIds.forEach((id) => { const e = c.getElementById(id); if (e.nonempty()) hl.merge(e) })
    highlight.nodeIds.forEach((id) => { const n = c.getElementById(id); if (n.nonempty()) hl.merge(n) })
    if (on && hl.nonempty()) { c.elements().addClass('dim'); hl.removeClass('dim'); hl.addClass('hl') }
    focusIds.forEach((id) => c.getElementById(id).addClass('focus'))
    // a new trace: bring it into view and give it one soft pulse so the eye lands on it
    if (highlight !== lastHl.current) {
      lastHl.current = highlight
      // A trace of one node has no extent, so fitting to it alone zooms to the limit and the surrounding
      // labels smear across the canvas. Widen to its neighbourhood and cap the zoom so context survives.
      const target = hl.filter('node').length <= 1 ? hl.closedNeighborhood() : hl
      const CAP = 1.15
      if (on && hl.nonempty() && !reduced()) {
        c.animate({ fit: { eles: target, padding: 90 }, duration: 380, easing: 'ease-in-out-cubic',
                    complete: () => { if (c.zoom() > CAP) { c.zoom(CAP); c.center(target) } } } as any)
        hl.nodes().animate({ style: { 'underlay-padding': 16, 'underlay-opacity': 0.55 } } as any, { duration: 220 }).animate({ style: { 'underlay-padding': 6, 'underlay-opacity': 0.38 } } as any, { duration: 320 })
      } else if (on && hl.nonempty()) {
        c.fit(target, 90)
        if (c.zoom() > CAP) { c.zoom(CAP); c.center(target) }
      }
    }
  }, [highlight, focusIds, nodes, edges])

  return <div className="bowlhost"><canvas ref={bowlCv} className="bowlbg" aria-hidden="true" /><div ref={el} className="cy" /></div>
}
