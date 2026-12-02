// The head seen from above: electrode positions, spherical-spline scalp maps (Perrin et al., 1989), contour lines,
// viridis, and a canvas view that draws the montage's derivations or a map and reports the electrode under the
// pointer. Geometry and interpolation are pure (tested in node); HeadCanvas is the only part that touches the DOM.

import { clamp } from './util.js';
import { font, tabWidth, tabText } from './plot.js';
import { snapper } from './layout.js';

// ---------------------------------------------------------------------------
// Electrode positions
//
// Head-map units: nose up (+y), left of the head on the left (−x), Cz at the origin, the 10-20 outer ring (Fpz, T7,
// Oz, T8) at radius 0.8 and the nasion level at 1. The positions are an azimuthal equidistant projection of an
// idealised spherical head: distance from Cz is the angle from the vertex, so they map back onto the sphere exactly.

const DEG = Math.PI / 180;
function sph(theta, phi) {
  const t = theta * DEG, p = phi * DEG;
  return [Math.sin(t) * Math.sin(p), Math.sin(t) * Math.cos(p), Math.cos(t)];
}
function slerp(a, b, f) {
  const d = clamp(a[0] * b[0] + a[1] * b[1] + a[2] * b[2], -1, 1);
  const om = Math.acos(d);
  if (om < 1e-6) return a;
  const s = Math.sin(om), wa = Math.sin((1 - f) * om) / s, wb = Math.sin(f * om) / s;
  return [a[0] * wa + b[0] * wb, a[1] * wa + b[1] * wb, a[2] * wa + b[2] * wb];
}
function project(v) {
  const r = Math.acos(clamp(v[2], -1, 1)) / DEG / 90;
  const phi = Math.atan2(v[0], v[1]);
  return [r * Math.sin(phi), r * Math.cos(phi)];
}

/** The 19 sites of the classic 10-20 system, in modern names. */
export const TEN_TWENTY = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T7', 'C3', 'Cz', 'C4', 'T8', 'P7', 'P3', 'Pz', 'P4', 'P8', 'O1', 'O2'];

/** Legacy 10-20 temporal names (and the AASM eye names) -> the 10-10 site they share a position with. */
const ALIASES = { T3: 'T7', T4: 'T8', T5: 'P7', T6: 'P8', E1: 'LOC', E2: 'ROC' };

function buildTable() {
  const list = [];
  const add = (name, [x, y], scalp = true) => list.push({ name, key: name.toUpperCase(), x, y, scalp });
  const midline = [['Nz', 90, false], ['Fpz', 72, false], ['AFz', 54, false], ['Fz', 36, false], ['FCz', 18, false], ['Cz', 0, false],
    ['CPz', 18, true], ['Pz', 36, true], ['POz', 54, true], ['Oz', 72, true], ['Iz', 90, true]];
  for (const [n, th, back] of midline) add(n, project(sph(th, back ? 180 : 0)));
  for (const [n, phi] of [['Fp1', -18], ['Fp2', 18], ['O1', -162], ['O2', 162]]) add(n, project(sph(72, phi)));
  // [row, polar angle of its midline site, behind Cz, azimuth of its outer-ring site, outer name]
  const rows = [['AF', 54, false, 36, 'AF'], ['F', 36, false, 54, 'F'], ['FC', 18, false, 72, 'FT'], ['C', 0, false, 90, 'T'],
    ['CP', 18, true, 108, 'TP'], ['P', 36, true, 126, 'P'], ['PO', 54, true, 144, 'PO']];
  for (const [row, th, back, phiOuter, outer] of rows) {
    const mid = sph(th, back ? 180 : 0);
    for (const side of [-1, 1]) {
      const outerV = sph(72, side * phiOuter);
      const odd = side < 0;
      for (const [k, f] of [[1, 0.25], [3, 0.5], [5, 0.75]]) add(`${row}${odd ? k : k + 1}`, project(slerp(mid, outerV, f)));
      add(`${outer}${odd ? 7 : 8}`, project(outerV));
      add(`${outer}${odd ? 9 : 10}`, project(sph(90, side * phiOuter)));
    }
  }
  const specials = [['A1', -1.12, 0], ['A2', 1.12, 0], ['M1', -1.06, -0.24], ['M2', 1.06, -0.24], ['T1', -0.95, 0.38, true], ['T2', 0.95, 0.38, true],
    ['Sp1', -1.04, 0.53], ['Sp2', 1.04, 0.53], ['PG1', -0.15, 1.13], ['PG2', 0.15, 1.13], ['LOC', -0.42, 1.04], ['ROC', 0.42, 1.04]];
  for (const [n, x, y, scalp = false] of specials) add(n, [x, y], scalp);
  const byKey = new Map(list.map((e) => [e.key, e]));
  return { list, byKey };
}
let TABLE = null;
const table = () => (TABLE || (TABLE = buildTable()));

/** Every known site (10-10 and a few off-scalp ones), for tests and the empty 10-20 rings. */
export function allSites() { return table().list; }

/**
 * Look up an electrode by its modern or legacy name, case-insensitively, with "EEG " prefixes and "-REF" suffixes
 * dropped. Returns {key, name, x, y, side, scalp} — `key` is the 10-10 site (T3 and T7 share one), `name` the name as
 * the file writes it, in the usual capitalisation (Fp1, T3, AFz) — or null for a name with no known position.
 */
export function electrode(raw) {
  const up = cleanName(raw);
  if (!up) return null;
  const t = table();
  const site = t.byKey.get(ALIASES[up] || up);
  if (!site) return null;
  const name = ALIASES[up] ? up : site.name;
  return { key: site.key, name, x: site.x, y: site.y, side: sideOf(site.x), scalp: site.scalp };
}

function cleanName(raw) {
  let s = String(raw == null ? '' : raw).toUpperCase().trim();
  s = s.replace(/^(EEG|EOG)[\s_:]+/, '').replace(/\s+/g, '');
  s = s.replace(/-(REF|LE|AR|AVG|AV|CAR|A1A2|LINKED|MEAN)$/, '');
  return s;
}
const sideOf = (x) => (x < -0.02 ? 'L' : x > 0.02 ? 'R' : 'Z');

const REF_SUFFIX = /-(REF|LE|AR|AVG|AV|CAR|M1|M2|A1|A2|A1A2|LINKED|MEAN)$/;
/**
 * The placed electrodes of a channel: "FP1-F7" -> [FP1, F7], "EEG C3-REF" -> [C3], "C3-M2" -> [C3]; names with no
 * known position are dropped ("ECG" -> []).
 */
export function channelElectrodes(name) {
  let s = String(name).toUpperCase().trim().replace(/^(EEG|EOG)[\s_:]+/, '').replace(/\s+/g, '').replace(REF_SUFFIX, '');
  return s.split('-').filter(Boolean).map(electrode).filter(Boolean);
}

// ---------------------------------------------------------------------------
// Spherical splines (Perrin et al., 1989): m = 4, Legendre series to n = 50, sampled over cos(angle).

const KERNEL_SAMPLES = 4096;
/** Added to the diagonal so coincident electrodes cannot make the system singular; small enough that the map
 * still passes through the electrode values. */
const LAMBDA = 1e-11;
let KERNEL = null;
function kernel() {
  if (KERNEL) return KERNEL;
  KERNEL = new Float64Array(KERNEL_SAMPLES);
  for (let i = 0; i < KERNEL_SAMPLES; i++) {
    const x = -1 + (2 * i) / (KERNEL_SAMPLES - 1);
    let p0 = 1, p1 = x, sum = 0;
    for (let n = 1; n <= 50; n++) {
      sum += (2 * n + 1) / Math.pow(n * (n + 1), 4) * p1;
      const p2 = ((2 * n + 1) * x * p1 - n * p0) / (n + 1);
      p0 = p1; p1 = p2;
    }
    KERNEL[i] = sum / (4 * Math.PI);
  }
  return KERNEL;
}
function g(cos) {
  const k = kernel();
  const x = (clamp(cos, -1, 1) + 1) * 0.5 * (KERNEL_SAMPLES - 1);
  const i = Math.min(Math.floor(x), KERNEL_SAMPLES - 2);
  const f = x - i;
  return k[i] * (1 - f) + k[i + 1] * f;
}
function toSphere(x, y) {
  const th = Math.hypot(x, y) * Math.PI / 2;
  const phi = Math.atan2(x, y);
  return [Math.sin(th) * Math.sin(phi), Math.sin(th) * Math.cos(phi), Math.cos(th)];
}
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** Gauss-Jordan inverse with partial pivoting of an m x m row-major matrix; null when singular. */
function invert(a, m) {
  a = Float64Array.from(a);
  const inv = new Float64Array(m * m);
  for (let i = 0; i < m; i++) inv[i * m + i] = 1;
  for (let col = 0; col < m; col++) {
    let piv = col;
    for (let i = col + 1; i < m; i++) if (Math.abs(a[i * m + col]) > Math.abs(a[piv * m + col])) piv = i;
    if (!(Math.abs(a[piv * m + col]) >= 1e-14)) return null;
    if (piv !== col) for (let k = 0; k < m; k++) {
      let t = a[col * m + k]; a[col * m + k] = a[piv * m + k]; a[piv * m + k] = t;
      t = inv[col * m + k]; inv[col * m + k] = inv[piv * m + k]; inv[piv * m + k] = t;
    }
    const d = a[col * m + col];
    for (let k = 0; k < m; k++) { a[col * m + k] /= d; inv[col * m + k] /= d; }
    for (let row = 0; row < m; row++) {
      const f = a[row * m + col];
      if (row === col || f === 0) continue;
      for (let k = 0; k < m; k++) { a[row * m + k] -= f * a[col * m + k]; inv[row * m + k] -= f * inv[col * m + k]; }
    }
  }
  return inv;
}

/** Spherical-spline interpolation over fixed head-map points [[x, y], ...]. */
export class Interpolator {
  /** Returns null for fewer than 4 points or a degenerate layout. */
  static create(points) {
    if (!points || points.length < 4) return null;
    const it = new Interpolator(points);
    return it.inv ? it : null;
  }
  constructor(points) {
    this.n = points.length;
    this.pos = points.map(([x, y]) => toSphere(x, y));
    const n = this.n, m = n + 1;
    const a = new Float64Array(m * m);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) a[i * m + j] = g(dot(this.pos[i], this.pos[j])) + (i === j ? LAMBDA : 0);
      a[i * m + n] = 1; a[n * m + i] = 1;
    }
    this.inv = invert(a, m);
  }
  /** Spline weights for one value per point, the constant term last. */
  fit(values) {
    const m = this.n + 1, w = new Float64Array(m);
    for (let i = 0; i < m; i++) { let s = 0; for (let j = 0; j < this.n; j++) s += this.inv[i * m + j] * values[j]; w[i] = s; }
    return w;
  }
  evalAt(w, x, y) {
    const p = toSphere(x, y);
    let s = w[this.n];
    for (let i = 0; i < this.n; i++) s += w[i] * g(dot(p, this.pos[i]));
    return s;
  }
  valueAt(values, x, y) { return this.evalAt(this.fit(values), x, y); }
  /** Values on a res x res grid of cell centres over [-1, 1]², rows from the front of the head; NaN beyond `limit`. */
  grid(values, res, limit = 1) {
    const w = this.fit(values), out = new Float32Array(res * res), cell = 2 / res;
    for (let r = 0; r < res; r++) {
      const y = 1 - (r + 0.5) * cell;
      for (let c = 0; c < res; c++) {
        const x = -1 + (c + 0.5) * cell;
        out[r * res + c] = Math.hypot(x, y) > limit ? NaN : this.evalAt(w, x, y);
      }
    }
    return out;
  }
}

/** Contour segments [[x0, y0], [x1, y1]] of a grid (as from Interpolator.grid) at `level`, by marching squares. */
export function isolines(grid, res, level, out = []) {
  const cell = 2 / res;
  const at = (c, r) => [-1 + (c + 0.5) * cell, 1 - (r + 0.5) * cell];
  const corner = [[0, 0], [1, 0], [1, 1], [0, 1]];
  for (let r = 0; r < res - 1; r++) {
    for (let c = 0; c < res - 1; c++) {
      const v = [grid[r * res + c], grid[r * res + c + 1], grid[(r + 1) * res + c + 1], grid[(r + 1) * res + c]];
      if (!v.every(Number.isFinite)) continue;
      const cross = [];
      for (let k = 0; k < 4; k++) {
        const a = v[k], b = v[(k + 1) % 4];
        if ((a >= level) !== (b >= level)) {
          const t = (level - a) / (b - a), p = corner[k], q = corner[(k + 1) % 4];
          cross.push(at(c + p[0] + t * (q[0] - p[0]), r + p[1] + t * (q[1] - p[1])));
        }
      }
      if (cross.length === 2) out.push([cross[0], cross[1]]);
      else if (cross.length === 4) {
        const centre = (v[0] + v[1] + v[2] + v[3]) / 4;
        if ((centre >= level) === (v[0] >= level)) { out.push([cross[0], cross[1]], [cross[2], cross[3]]); }
        else { out.push([cross[3], cross[0]], [cross[1], cross[2]]); }
      }
    }
  }
  return out;
}

/** Viridis, sampled at eleven points; t in [0, 1] -> [r, g, b]. */
const VIRIDIS = [0x440154, 0x482475, 0x414487, 0x355f8d, 0x2a788e, 0x21918c, 0x22a884, 0x44bf70, 0x7ad151, 0xbddf26, 0xfde725];
export function viridis(t) {
  const x = clamp(Number.isFinite(t) ? t : 0, 0, 1) * 10;
  const i = Math.min(Math.floor(x), 9), f = x - i;
  const ch = (s) => Math.round(((VIRIDIS[i] >> s) & 255) * (1 - f) + ((VIRIDIS[i + 1] >> s) & 255) * f);
  return [ch(16), ch(8), ch(0)];
}
/** CSS stops for a viridis bar. */
export const viridisCss = () => VIRIDIS.map((c, i) => `#${c.toString(16).padStart(6, '0')} ${i * 10}%`).join(', ');

export const MAP_RES = 96;
const CONTOURS = 5;

/**
 * A scalp map from electrodes [{key, x, y, value|null}]. Null (or, for ratios, non-positive) values are left out of
 * the interpolation. Ratios are interpolated and coloured on a log scale. Returns {grid, res, lo, hi (in the
 * values' own units), contours, used} or null when fewer than four electrodes have values.
 */
export function buildMap(electrodes, { log = false, res = MAP_RES, cache = null } = {}) {
  const ok = electrodes.filter((e) => e.value != null && Number.isFinite(e.value) && (!log || e.value > 0));
  if (ok.length < 4) return null;
  const key = ok.map((e) => e.key).join(',');
  let it = cache && cache.key === key ? cache.it : null;
  if (!it) {
    it = Interpolator.create(ok.map((e) => [e.x, e.y]));
    if (cache) { cache.key = key; cache.it = it; }
  }
  if (!it) return null;
  const shown = ok.map((e) => (log ? Math.log(e.value) : e.value));
  let lo = Infinity, hi = -Infinity;
  for (const v of shown) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  const range = Math.max(hi - lo, 1e-9);
  // Two cells beyond the outline, so smoothing never fades the head's edge.
  const grid = it.grid(shown, res, 1 + 4 / res);
  const contours = [];
  if (hi - lo > 1e-9) for (let k = 1; k <= CONTOURS; k++) isolines(grid, res, lo + (range * k) / (CONTOURS + 1), contours);
  const inside = contours.filter((s) => s.every((p) => Math.hypot(p[0], p[1]) <= 1));
  const unscale = (v) => (log ? Math.exp(v) : v);
  return { grid, res, lo: unscale(lo), hi: unscale(hi), logLo: lo, range, log, contours: inside, used: new Set(ok.map((e) => e.key)) };
}

/** Two significant digits: 0.042, 0.42, 4.2, 42, 420. */
export function twoDigits(v) {
  if (v == null || !Number.isFinite(v)) return '–';
  if (v === 0) return '0';
  const dec = Math.max(0, 1 - Math.floor(Math.log10(Math.abs(v))));
  return v.toFixed(dec).replace('-', '−');
}

// ---------------------------------------------------------------------------
// Drawing

/** Room around the head circle for the nose, ears, off-scalp electrodes and names. */
const MARGIN = 1.3;
/** Room above (nose, frontal names) and below (occipital names, L and R) the centre, in head radii. */
const TOP = 1.2, BOTTOM = 1.12;

/**
 * A square canvas that draws the head. set({...}) replaces the scene; the view redraws on the next frame only when
 * something changed, and eases map cross-fades and the montage/map switch.
 * scene: {pal, electrodes: [{key, name, x, y, side, used, value, hollow}], lines: [{a, b, side, rows}],
 *         map: buildMap() result | null, highlight: Set(keys), labels: bool, format(v)}
 * onHover(electrode | null) is called when the electrode under the pointer changes.
 */
export class HeadCanvas {
  constructor(canvas, { onHover = () => {} } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.onHover = onHover;
    this.scene = null;
    this.size = 0;
    this.hover = null;       // electrode key under the pointer
    this.pointer = null;     // {x, y} in CSS px
    this.raf = 0;
    this.layers = [];        // [{img (offscreen canvas) | null, map, alpha, target}] — the newest last
    this.labelAlpha = 1;
    this.prev = 0;
    canvas.addEventListener('pointermove', (e) => this.move(e));
    canvas.addEventListener('pointerleave', () => { this.pointer = null; this.setHover(null); });
    canvas.addEventListener('pointerdown', (e) => this.move(e));
  }

  resize(size) {
    size = Math.max(0, Math.floor(size));
    const dpr = window.devicePixelRatio || 1;
    if (size === this.size && dpr === this.dpr) return;
    this.size = size; this.dpr = dpr;
    // As wide as given; only as tall as the head with its nose, labels and ears needs.
    this.height = Math.round(size / 2 / MARGIN * (TOP + BOTTOM));
    this.canvas.style.width = `${size}px`;
    this.canvas.style.height = `${this.height}px`;
    this.canvas.width = Math.round(size * dpr);
    this.canvas.height = Math.round(this.height * dpr);
    this.invalidate();
  }

  set(scene) {
    const oldMap = this.scene ? this.scene.map : undefined;
    this.scene = scene;
    if (scene.map !== oldMap) {
      for (const l of this.layers) l.target = 0;
      if (scene.map) this.layers.push({ img: this.mapImage(scene.map), map: scene.map, alpha: 0, target: 1 });
    }
    this.invalidate();
  }

  invalidate() {
    if (!this.raf) this.raf = requestAnimationFrame((t) => { this.raf = 0; if (this.draw(t)) this.invalidate(); });
  }

  geom() {
    const s = this.size, r = (s / 2) / MARGIN;
    return { cx: s / 2, cy: Math.round(r * TOP), r };
  }
  toPx(x, y) { const g = this.geom(); return [g.cx + x * g.r, g.cy - y * g.r]; }

  move(e) {
    const rect = this.canvas.getBoundingClientRect();
    this.pointer = { x: e.clientX - rect.left, y: e.clientY - rect.top };
    this.setHover(this.hit(this.pointer));
  }

  /** The electrode under a point: within 12 px of a dot; on a map, the nearest electrode anywhere on the scalp. */
  hit(p) {
    const sc = this.scene;
    if (!sc || !p) return null;
    const g = this.geom();
    let best = null, bd = Infinity;
    for (const e of sc.electrodes) {
      const [x, y] = this.toPx(e.x, e.y);
      const d = Math.hypot(p.x - x, p.y - y);
      if (d < bd) { bd = d; best = e; }
    }
    const onScalp = Math.hypot(p.x - g.cx, p.y - g.cy) <= g.r;
    if (best && (bd <= 12 || (sc.map && onScalp))) return best.key;
    return null;
  }

  setHover(key) {
    if (key === this.hover) return;
    this.hover = key;
    this.invalidate();
    const e = key && this.scene ? this.scene.electrodes.find((x) => x.key === key) : null;
    this.onHover(e || null);
  }

  /** The map painted into a res x res offscreen canvas (one texel per grid cell). */
  mapImage(m) {
    if (typeof document === 'undefined') return null;
    const c = document.createElement('canvas');
    c.width = m.res; c.height = m.res;
    const cx = c.getContext('2d');
    const img = cx.createImageData(m.res, m.res);
    const base = m.log ? m.logLo : m.lo;
    for (let i = 0; i < m.grid.length; i++) {
      const v = m.grid[i];
      if (!Number.isFinite(v)) continue;
      const [r, gg, b] = viridis((v - base) / m.range);
      img.data[4 * i] = r; img.data[4 * i + 1] = gg; img.data[4 * i + 2] = b; img.data[4 * i + 3] = 255;
    }
    cx.putImageData(img, 0, 0);
    return c;
  }

  draw(now) {
    const sc = this.scene;
    const ctx = this.ctx;
    const dpr = this.dpr || 1;
    const S = this.size, SH = this.height;
    if (!sc || !S) return false;
    const dt = this.prev ? clamp(now - this.prev, 0, 100) : 16;
    this.prev = now;
    let animating = false;
    // Ease the map layers: the newest fades in, older ones out, over about 200 ms.
    const a = 1 - Math.exp(-dt / 70);
    for (const l of this.layers) {
      l.alpha += (l.target - l.alpha) * a;
      if (Math.abs(l.alpha - l.target) < 0.01) l.alpha = l.target; else animating = true;
    }
    this.layers = this.layers.filter((l) => l.target > 0 || l.alpha > 0);
    const mapAlpha = this.layers.reduce((m, l) => Math.max(m, l.alpha), 0);
    const pal = sc.pal;
    const s = snapper(dpr);
    const { cx, cy, r } = this.geom();
    const P = (x, y) => [cx + x * r, cy - y * r];

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, S, SH);

    // Scalp: the plot colour inside the outline, so the head reads as a surface on the chrome.
    ctx.fillStyle = pal.bg;
    ctx.beginPath(); ctx.arc(cx, cy, r, 0, 2 * Math.PI); ctx.fill();

    // Map layers, clipped to the head.
    if (this.layers.length) {
      ctx.save();
      ctx.beginPath(); ctx.arc(cx, cy, r, 0, 2 * Math.PI); ctx.clip();
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      for (const l of this.layers) {
        if (!l.img || l.alpha <= 0) continue;
        ctx.globalAlpha = l.alpha;
        ctx.drawImage(l.img, cx - r, cy - r, 2 * r, 2 * r);
        // Contours: thin dark lines between the colours.
        ctx.strokeStyle = 'rgba(0, 0, 0, 0.32)';
        ctx.lineWidth = Math.max(0.75, 1 / dpr);
        ctx.beginPath();
        for (const [p0, p1] of l.map.contours) {
          const [x0, y0] = P(p0[0], p0[1]), [x1, y1] = P(p1[0], p1[1]);
          ctx.moveTo(x0, y0); ctx.lineTo(x1, y1);
        }
        ctx.stroke();
      }
      ctx.restore();
      ctx.globalAlpha = 1;
    }

    // Outline, nose and ears in one hairline.
    ctx.strokeStyle = pal.faint;
    ctx.lineWidth = 1;
    ctx.lineJoin = 'round'; ctx.lineCap = 'round';
    ctx.beginPath(); ctx.arc(cx, cy, r, 0, 2 * Math.PI); ctx.stroke();
    ctx.beginPath();
    let q = P(-0.11, 0.994); ctx.moveTo(q[0], q[1]);
    q = P(0, 1.1); ctx.lineTo(q[0], q[1]);
    q = P(0.11, 0.994); ctx.lineTo(q[0], q[1]);
    ctx.stroke();
    for (const side of [-1, 1]) {
      ctx.beginPath();
      for (let k = 0; k <= 16; k++) {
        const ang = Math.PI * (k / 16 - 0.5);
        const [x, y] = P(side * (0.995 + 0.07 * Math.cos(ang)), 0.14 * Math.sin(ang) - 0.01);
        if (k) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      }
      ctx.stroke();
    }
    // L and R, below the ears.
    ctx.font = font(11, 500);
    ctx.fillStyle = pal.muted;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'center';
    const [lx, ly] = P(-1.02, -0.26), [rx] = P(1.02, -0.26);
    ctx.fillText('L', s.edge(lx), s.edge(ly));
    ctx.fillText('R', s.edge(rx), s.edge(ly));
    ctx.textAlign = 'left';

    const hl = new Set(sc.highlight || []);
    if (this.hover) hl.add(this.hover);
    const anyHl = hl.size > 0;
    const sideCol = (side) => (side === 'L' ? pal.left : side === 'R' ? pal.right : side === 'Z' ? pal.mid : pal.other);
    const byKey = new Map(sc.electrodes.map((e) => [e.key, e]));

    // Empty 10-20 sites as faint rings, so a missing electrode shows.
    if (!sc.map) {
      ctx.strokeStyle = pal.faint;
      ctx.globalAlpha = 0.7 * (1 - mapAlpha);
      for (const n of TEN_TWENTY) {
        const e = electrode(n);
        if (byKey.has(e.key)) continue;
        const [x, y] = P(e.x, e.y);
        ctx.beginPath(); ctx.arc(x, y, 2.5, 0, 2 * Math.PI); ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }

    // Derivations: lines between the two electrodes of each channel, faded out under a map.
    const lineAlpha = 1 - mapAlpha;
    if (lineAlpha > 0.01) {
      const hot = [], cold = [];
      // Hot: the derivation of the hovered trace row, or any derivation touching the hovered electrode.
      for (const ln of sc.lines) (ln.hot || (this.hover && (ln.a === this.hover || ln.b === this.hover)) ? hot : cold).push(ln);
      for (const ln of cold) {
        const ea = byKey.get(ln.a), eb = byKey.get(ln.b);
        if (!ea || !eb) continue;
        ctx.globalAlpha = lineAlpha * (hot.length ? 0.3 : ln.hidden ? 0.25 : 0.8);
        ctx.strokeStyle = sideCol(ln.side);
        ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(...P(ea.x, ea.y)); ctx.lineTo(...P(eb.x, eb.y)); ctx.stroke();
      }
      for (const ln of hot) {
        const ea = byKey.get(ln.a), eb = byKey.get(ln.b);
        if (!ea || !eb) continue;
        ctx.globalAlpha = lineAlpha;
        ctx.strokeStyle = pal.accent;
        ctx.lineWidth = 2.5;
        ctx.beginPath(); ctx.moveTo(...P(ea.x, ea.y)); ctx.lineTo(...P(eb.x, eb.y)); ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }

    // Electrodes.
    const dotR = clamp(S / 90, 2.6, 4);
    for (const e of sc.electrodes) {
      const [x, y] = P(e.x, e.y);
      const isHot = hl.has(e.key);
      if (sc.map || mapAlpha > 0.5) {
        // On a map: dark with a light rim, readable on any colour; hollow when the electrode has no value.
        const rr = isHot ? dotR + 1 : dotR * 0.85;
        ctx.beginPath(); ctx.arc(x, y, rr, 0, 2 * Math.PI);
        if (e.hollow) {
          ctx.fillStyle = pal.bg; ctx.fill();
          ctx.strokeStyle = isHot ? pal.accent : pal.muted; ctx.lineWidth = 1.2; ctx.stroke();
        } else {
          ctx.fillStyle = isHot ? pal.accent : 'rgba(20, 20, 24, 0.82)'; ctx.fill();
          ctx.strokeStyle = 'rgba(255, 255, 255, 0.85)'; ctx.lineWidth = 1; ctx.stroke();
        }
      } else {
        ctx.beginPath(); ctx.arc(x, y, isHot ? dotR + 1.2 : dotR, 0, 2 * Math.PI);
        ctx.fillStyle = isHot ? pal.accent : e.used ? sideCol(e.side) : pal.faint;
        ctx.fill();
      }
    }

    // Names, outward from the centre, on the montage; faded out under a map.
    const nameAlpha = sc.labels ? 1 - mapAlpha : 0;
    if (nameAlpha > 0.01) {
      ctx.font = font(9.5, 400);
      ctx.textBaseline = 'middle';
      for (const e of sc.electrodes) {
        if (hl.has(e.key) && this.hover === e.key) continue;   // the chip carries it
        const [x, y] = P(e.x, e.y);
        let dx = x - cx, dy = y - cy;
        const len = Math.hypot(dx, dy);
        if (len < r * 0.15) { dx = 1; dy = 0; } else { dx /= len; dy /= len; }
        const w = ctx.measureText(e.name).width;
        const off = dotR + 3 + Math.max(w / 2, 5) * 0.9;
        const tx = x + dx * off, ty = y + dy * off;
        ctx.globalAlpha = nameAlpha;
        ctx.fillStyle = hl.has(e.key) ? pal.accent : e.used ? pal.muted : pal.faint;
        ctx.textAlign = 'center';
        ctx.fillText(e.name, Math.round(tx * dpr) / dpr, Math.round(ty * dpr) / dpr);
      }
      ctx.globalAlpha = 1;
      ctx.textAlign = 'left';
    }

    // The hovered electrode: a chip with its name (and value), as the cursor chip on the traces.
    const he = this.hover ? byKey.get(this.hover) : null;
    if (he) {
      const [x, y] = P(he.x, he.y);
      const text = sc.map ? `${he.name} · ${he.value == null ? 'no value' : sc.format(he.value)}` : he.name;
      ctx.font = font(11.5, 400, true);
      const tw = tabWidth(ctx, text), padX = 7, ch = 20, cw = tw + 2 * padX;
      let bx = x - cw / 2, by = y - dotR - 6 - ch;
      if (by < 2) by = y + dotR + 6;
      bx = s.edge(clamp(bx, 2, S - cw - 2)); by = s.edge(by);
      ctx.fillStyle = pal.accent;
      roundRect(ctx, bx, by, cw, ch, 4); ctx.fill();
      ctx.fillStyle = pal.onAccent;
      ctx.textBaseline = 'middle';
      tabText(ctx, text, bx + padX, by + ch / 2 + 0.5, 'left');
    }
    return animating;
  }
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}
