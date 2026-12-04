// Canvas drawing. Every coordinate comes from the layout object (layout.js) and the view {t0, span},
// so overlays that share an edge are computed from the same numbers.

import { chooseTicks, formatTime, formatHMS, rgba, smoothstep, clamp, scaleBarValue } from './util.js';
import { snapper, xOf, TREND_GAP } from './layout.js';
import { paintSpec, fmtTrend, trendRow, ASYM_CLIP } from './trends.js';
import { itemsInRange, voteColor, voteShares, colorKey, stageRow } from './annotations.js';
import { gridWindows, minTokenWidth, runScale, scaled } from './model.js';
import { matchingRows, modelRowMatches } from './channels.js';
import { passKey, modelClass, expertClass, argmax, normConcept, STAGE_ROWS } from './predict.js';

// Font stacks come from the CSS custom properties --font-ui and --font-mono (main.js calls setFonts).
let fontUi = 'system-ui, sans-serif', fontMono = 'ui-monospace, monospace';
export const font = (px, weight = 400, mono = false) => `${weight} ${px}px ${mono ? fontMono : fontUi}`;
/** Set the canvas font stacks; clears the measured digit advances. */
export function setFonts(ui, mono) {
  if (ui) fontUi = ui;
  if (mono) fontMono = mono;
  advCache.clear();
  fontRev++;
}
let fontRev = 0;
/** Changes whenever the fonts were (re)set, so cached text measurements can be dropped. */
export const fontKey = () => fontRev;

// ---------------------------------------------------------------------------
// Tabular-figure text: canvas has no font-variant-numeric, so digits are laid out on a fixed advance.

const advCache = new Map();
function advances(ctx) {
  const k = ctx.font;
  let a = advCache.get(k);
  if (!a) {
    let dmax = 0;
    for (const d of '0123456789') dmax = Math.max(dmax, ctx.measureText(d).width);
    a = { digit: dmax, chars: new Map() };
    advCache.set(k, a);
  }
  return a;
}
function charW(ctx, a, ch) {
  if (ch >= '0' && ch <= '9') return a.digit;
  let w = a.chars.get(ch);
  if (w === undefined) { w = ctx.measureText(ch).width; a.chars.set(ch, w); }
  return w;
}
export function tabWidth(ctx, s) {
  const a = advances(ctx);
  let w = 0;
  for (const ch of s) w += charW(ctx, a, ch);
  return w;
}
/** Draw text with tabular digits. align: 'left' | 'center' | 'right'. Returns the width. */
export function tabText(ctx, s, x, y, align = 'left') {
  const a = advances(ctx);
  const w = tabWidth(ctx, s);
  let cx = align === 'center' ? x - w / 2 : align === 'right' ? x - w : x;
  const saved = ctx.textAlign;
  ctx.textAlign = 'left';
  for (const ch of s) {
    const cw = charW(ctx, a, ch);
    if (ch >= '0' && ch <= '9') {
      const dw = ctx.measureText(ch).width;
      ctx.fillText(ch, cx + (cw - dw) / 2, y);
    } else ctx.fillText(ch, cx, y);
    cx += cw;
  }
  ctx.textAlign = saved;
  return w;
}

function roundRect(ctx, x, y, w, h, r) {
  r = Math.max(0, Math.min(r, w / 2, h / 2));
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

/** Colour of a row by side: left, right, midline; non-EEG channels use "other". */
export function sideColor(pal, side, kind) {
  if (kind && kind !== 'eeg' && kind !== 'eog') return pal.other;
  return side === 'L' ? pal.left : side === 'R' ? pal.right : side === 'Z' ? pal.mid : pal.other;
}

// ---------------------------------------------------------------------------
// Frame

export function beginFrame(ctx, L, pal) {
  ctx.setTransform(L.dpr, 0, 0, L.dpr, 0, 0);
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, L.w, L.h);
  // The strip under the plot (navigator) sits on the chrome colour, behind a hairline.
  const s = snapper(L.dpr);
  ctx.fillStyle = pal.chrome;
  ctx.fillRect(0, L.foot.y0, L.w, L.foot.y1 - L.foot.y0);
  ctx.fillStyle = pal.line;
  ctx.fillRect(0, s.edge(L.foot.y0), L.w, s.px);
}

// ---------------------------------------------------------------------------
// Ruler and grid

/** Decimals for ruler labels: tenths (or finer) once the ticks are below a second. */
const rulerDec = (step) => (step >= 1 ? 0 : step >= 0.1 ? 1 : step >= 0.01 ? 2 : 3);

export function drawRuler(ctx, L, v, pal) {
  const s = snapper(L.dpr);
  ctx.font = font(L.compact ? 10.5 : 11.5, 400, true);
  const labelW = tabWidth(ctx, formatHMS(0, 1)) + (L.compact ? 14 : 22);
  const ticks = chooseTicks(v.t0, v.span, L.plot.w, labelW);
  const pxMinor = (ticks.minor / v.span) * L.plot.w;
  ctx.save();
  ctx.beginPath();
  ctx.rect(L.plot.x0, 0, L.plot.w, L.traces.y1);
  ctx.clip();
  const gy0 = L.ruler.y1, gy1 = L.traces.y1;
  if (pxMinor >= 10) {
    ctx.beginPath();
    for (const t of ticks.minorTicks) { const x = s.line(xOf(L, v, t)); ctx.moveTo(x, gy0); ctx.lineTo(x, gy1); }
    ctx.globalAlpha = smoothstep(10, 22, pxMinor); ctx.strokeStyle = pal.grid; ctx.lineWidth = s.px; ctx.stroke(); ctx.globalAlpha = 1;
  }
  ctx.beginPath();
  for (const t of ticks.major) { const x = s.line(xOf(L, v, t)); ctx.moveTo(x, gy0 - 4); ctx.lineTo(x, gy1); }
  ctx.strokeStyle = pal.gridStrong; ctx.lineWidth = s.px; ctx.stroke();
  // Labels centred on each major tick.
  ctx.fillStyle = pal.muted;
  ctx.textBaseline = 'middle';
  const dec = rulerDec(ticks.step);
  const ly = L.ruler.y1 / 2 + 1;
  for (const t of ticks.major) {
    const label = formatHMS(t, dec), x = xOf(L, v, t), hw = tabWidth(ctx, label) / 2;
    if (x - hw < L.plot.x0 + 2 || x + hw > L.plot.x1 - 2) continue;   // never half a label at an edge
    tabText(ctx, label, x, ly, 'center');
  }
  ctx.restore();
  // The page's start as an offset in the corner above the gutter.
  ctx.fillStyle = pal.faint;
  ctx.font = font(L.compact ? 10 : 11, 400, true);
  ctx.textBaseline = 'middle';
  tabText(ctx, '+' + formatTime(v.t0, v.span < 10 ? 1 : 0), L.compact ? 4 : 10, ly, 'left');
  return ticks;
}

/** Hairline at the left edge of the plot. */
export function drawFrame(ctx, L, pal) {
  const s = snapper(L.dpr);
  ctx.fillStyle = pal.gridStrong;
  ctx.fillRect(s.edge(L.plot.x0) - s.px, L.ruler.y1, s.px, L.traces.y1 - L.ruler.y1);
}

// ---------------------------------------------------------------------------
// Traces

let colBuf = null;
function buffers(n) {
  if (!colBuf || colBuf.lo.length < n) colBuf = { lo: new Float32Array(n), hi: new Float32Array(n), mid: new Float32Array(n) };
  return colBuf;
}

/** How far a trace may swing from its centre line, in row heights: big deflections overlap the neighbouring
 * rows, as on paper, but a whole-night envelope or a seizure cannot bury the rest of the page. */
const MAX_EXCURSION = 1.25;

/**
 * Draw one trace layer.
 * layer: {alpha, pieces: [{tile, t0, t1, level}], chanOf: rowIdx -> tile channel (or -1)}
 * rows: [{gain (px per unit, signed), base (value subtracted), color, width}] aligned with L.rows.
 */
export function drawTraceLayer(ctx, L, v, pal, rows, layer) {
  if (!layer.pieces.length || layer.alpha <= 0.001) return;
  const s = snapper(L.dpr);
  const dpr = L.dpr;
  const Wd = Math.max(1, Math.round(L.plot.w * dpr));
  const vt0 = v.t0, vt1 = v.t0 + v.span;
  const pieces = [...layer.pieces].sort((a, b) => a.t0 - b.t0);
  const samplePieces = pieces.filter((p) => !p.tile.minmax);
  const envPieces = pieces.filter((p) => p.tile.minmax);
  const pxPerSec = L.plot.w / v.span;
  // A few samples per column still reads as a trace and may overlap its neighbours; hundreds per column is a
  // band of activity, which stays inside its own row so every channel remains readable.
  const envLevel = envPieces.reduce((m, p) => Math.max(m, p.tile.level || 0), 0);
  const envExcursion = MAX_EXCURSION + (0.5 - MAX_EXCURSION) * smoothstep(3, 7, envLevel);
  const baseWidth = dpr >= 2 ? 1.15 : 1;

  ctx.save();
  ctx.beginPath();
  ctx.rect(L.plot.x0, L.traces.y0, L.plot.w, L.traces.h);
  ctx.clip();
  ctx.globalAlpha = layer.alpha;
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  const buf = buffers(Wd);

  for (let r = 0; r < L.rows.length; r++) {
    const ch = layer.chanOf[r];
    if (ch == null || ch < 0) continue;
    const row = L.rows[r];
    if (row.h < 0.5) continue;
    const g = rows[r].gain, base = rows[r].base || 0, yc = row.yc;
    const color = rows[r].color || pal.ink, lw = (rows[r].width || 1) * baseWidth;
    const lim = row.h * MAX_EXCURSION;   // a trace may reach this far from its own centre line, no further
    // --- min-max levels: per device column, stitched across tiles.
    if (envPieces.length) {
      const { lo, hi, mid } = buf;
      lo.fill(NaN, 0, Wd); hi.fill(NaN, 0, Wd);
      let any = false;
      for (const p of envPieces) {
        const tl = p.tile;
        if (ch >= tl.channels) continue;
        const dt = tl.dt, d = tl.data, nb = tl.validBins, off = ch * tl.bins * 2;
        const a = Math.max(p.t0, vt0), b = Math.min(p.t1, vt1);
        if (!(b > a)) continue;
        const b0 = Math.max(0, Math.floor((a - tl.t0) / dt));
        const b1 = Math.min(nb, Math.ceil((b - tl.t0) / dt));
        for (let i = b0; i < b1; i++) {
          const mn = d[off + 2 * i], mx = d[off + 2 * i + 1];
          if (mn !== mn || mx !== mx) continue;   // NaN: gap
          const ta = tl.t0 + i * dt;
          let c0 = Math.floor(((Math.max(ta, p.t0) - vt0) / v.span) * Wd);
          let c1 = Math.ceil(((Math.min(ta + dt, p.t1) - vt0) / v.span) * Wd) - 1;
          if (c1 < c0) c1 = c0;
          if (c0 < 0) c0 = 0;
          if (c1 > Wd - 1) c1 = Wd - 1;
          for (let c = c0; c <= c1; c++) {
            if (lo[c] !== lo[c] || mn < lo[c]) lo[c] = mn;
            if (hi[c] !== hi[c] || mx > hi[c]) hi[c] = mx;
          }
          any = true;
        }
      }
      if (any) drawEnvelope(ctx, L, lo, hi, mid, Wd, yc, g, base, color, lw, row.h * envExcursion);
    }
    // --- samples (level 0): one polyline through all sample tiles, broken at NaN.
    if (samplePieces.length) {
      ctx.beginPath();
      let pen = false, lastT = -Infinity, nPts = 0;
      const dots = [];
      const showDots = samplePieces[0].tile.dt * pxPerSec >= 6;
      for (const p of samplePieces) {
        const tl = p.tile;
        if (ch >= tl.channels) continue;
        const dt = tl.dt, d = tl.data, nb = tl.validBins, off = ch * tl.bins;
        // One sample beyond each edge so the line reaches the plot edge and the next tile.
        const a = Math.max(p.t0, vt0 - dt), b = Math.min(p.t1, vt1 + dt);
        if (!(b > a)) continue;
        const i0 = Math.max(0, Math.floor((a - tl.t0) / dt));
        const i1 = Math.min(nb, Math.ceil((b - tl.t0) / dt));
        for (let i = i0; i < i1; i++) {
          const t = tl.t0 + i * dt;
          if (t < p.t0 - 1e-9 || t >= p.t1 - 1e-9) continue;
          const val = d[off + i];
          if (val !== val) { pen = false; continue; }
          const x = L.plot.x0 + (t - vt0) * pxPerSec;
          const y = clamp(yc - (val - base) * g, yc - lim, yc + lim);
          if (pen && t - lastT < dt * 1.5) ctx.lineTo(x, y); else ctx.moveTo(x, y);
          pen = true; lastT = t; nPts++;
          if (showDots) dots.push(x, y);
        }
      }
      if (nPts) {
        ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.stroke();
        if (dots.length) {
          ctx.beginPath();
          for (let i = 0; i < dots.length; i += 2) { ctx.moveTo(dots[i] + 1.6, dots[i + 1]); ctx.arc(dots[i], dots[i + 1], 1.6, 0, Math.PI * 2); }
          ctx.fillStyle = color; ctx.fill();
        }
      }
    }
  }
  ctx.restore();
}

function drawEnvelope(ctx, L, lo, hi, mid, Wd, yc, g, base, color, lw, lim) {
  const dpr = L.dpr, x0 = L.plot.x0;
  // Connect neighbouring columns so steep slopes read as a continuous trace.
  const yHi = new Float32Array(Wd), yLo = new Float32Array(Wd);
  let prevLo = NaN, prevHi = NaN;
  const minH = 1 / dpr;
  for (let c = 0; c < Wd; c++) {
    let a = lo[c], b = hi[c];
    if (a !== a) { yHi[c] = NaN; prevLo = prevHi = NaN; mid[c] = NaN; continue; }
    mid[c] = (a + b) / 2;
    if (prevLo === prevLo) { const pa = a, pb = b; a = Math.min(a, prevHi); b = Math.max(b, prevLo); prevLo = pa; prevHi = pb; }
    else { prevLo = a; prevHi = b; }
    let top = yc - (b - base) * g, bot = yc - (a - base) * g;
    if (top > bot) { const t = top; top = bot; bot = t; }   // negative-up polarity
    top = clamp(top, yc - lim, yc + lim); bot = clamp(bot, yc - lim, yc + lim);
    if (bot - top < minH) { const m = (top + bot) / 2; top = m - minH / 2; bot = m + minH / 2; }
    yHi[c] = top; yLo[c] = bot;
  }
  ctx.beginPath();
  let c = 0;
  while (c < Wd) {
    if (yHi[c] !== yHi[c]) { c++; continue; }
    let e = c;
    while (e + 1 < Wd && yHi[e + 1] === yHi[e + 1]) e++;
    ctx.moveTo(x0 + c / dpr, yHi[c]);
    for (let k = c; k <= e; k++) ctx.lineTo(x0 + (k + 0.5) / dpr, yHi[k]);
    ctx.lineTo(x0 + (e + 1) / dpr, yHi[e]);
    ctx.lineTo(x0 + (e + 1) / dpr, yLo[e]);
    for (let k = e; k >= c; k--) ctx.lineTo(x0 + (k + 0.5) / dpr, yLo[k]);
    ctx.lineTo(x0 + c / dpr, yLo[c]);
    ctx.closePath();
    c = e + 1;
  }
  ctx.fillStyle = rgba(color, 0.35); ctx.fill();
  // Centre stroke at full colour.
  ctx.beginPath();
  let pen = false;
  for (let k = 0; k < Wd; k++) {
    const m = mid[k];
    if (m !== m) { pen = false; continue; }
    const x = x0 + (k + 0.5) / dpr, y = clamp(yc - (m - base) * g, yc - lim, yc + lim);
    if (pen) ctx.lineTo(x, y); else { ctx.moveTo(x, y); pen = true; }
  }
  ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.stroke();
}

/** Shimmer placeholders over [xa, xb] ranges (CSS px) for every row (or `n` placeholder rows). */
export function drawSkeleton(ctx, L, pal, ranges, now, nPlaceholder = 0) {
  const rows = L.rows.length ? L.rows.filter((r) => r.h > 0.5) : placeholderRows(L, nPlaceholder);
  if (!ranges.length || !rows.length) return;
  const w = L.plot.w;
  const phase = ((now / 1600) % 1) * 1.6 - 0.3;
  const gx = L.plot.x0 + phase * w;
  const grad = ctx.createLinearGradient(gx - w * 0.25, 0, gx + w * 0.25, 0);
  grad.addColorStop(0, pal.grid); grad.addColorStop(0.5, pal.gridStrong); grad.addColorStop(1, pal.grid);
  ctx.save();
  ctx.beginPath();
  ctx.rect(L.plot.x0, L.traces.y0, L.plot.w, L.traces.h);
  ctx.clip();
  ctx.fillStyle = grad;
  for (const r of rows) {
    const h = clamp(r.h * 0.18, 2, 4);
    for (const [xa, xb] of ranges) {
      const a = Math.max(L.plot.x0 + 6, xa), b = Math.min(L.plot.x1 - 6, xb);
      if (b - a < 2) continue;
      roundRect(ctx, a, r.yc - h / 2, b - a, h, h / 2);
      ctx.fill();
    }
  }
  ctx.restore();
}
function placeholderRows(L, n) {
  const out = [];
  for (let i = 0; i < n; i++) {
    const y0 = L.traces.y0 + (i * L.traces.h) / n, y1 = L.traces.y0 + ((i + 1) * L.traces.h) / n;
    out.push({ y0, y1, h: y1 - y0, yc: (y0 + y1) / 2 });
  }
  return out;
}

// ---------------------------------------------------------------------------
// Gutter labels

/** labels: [{name, color}] aligned with L.rows. hoverRow gets an accent-soft pill and the accent colour. */
export function drawGutter(ctx, L, pal, labels, { hoverRow = -1 } = {}) {
  const s = snapper(L.dpr);
  const fs = L.compact ? 9.5 : 12;
  ctx.font = font(fs, 400);
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'right';
  const rowH = L.rowH;
  const every = Math.max(1, Math.ceil((fs + 1) / Math.max(1, rowH)));
  let shown = 0;
  const xr = L.gutter.x1 - (L.compact ? 4 : 10);
  const maxW = xr - 2;
  for (let i = 0; i < L.rows.length; i++) {
    const r = L.rows[i], lab = labels[i];
    if (r.h >= 0.5 && (shown++ % every !== 0) && i !== hoverRow) continue;
    if (!lab || r.h < fs * 0.5) continue;
    ctx.globalAlpha = clamp(r.h / Math.max(1, rowH), 0, 1);
    let text = lab.name;
    if (ctx.measureText(text).width > maxW) text = fitText(ctx, text, maxW);
    if (i === hoverRow) {
      const tw = ctx.measureText(text).width;
      ctx.fillStyle = pal.accentSoft;
      roundRect(ctx, xr - tw - 6, r.yc - fs * 0.85, tw + 12, fs * 1.7, 5); ctx.fill();
      ctx.fillStyle = pal.accent;
    } else ctx.fillStyle = lab.color;
    ctx.fillText(text, xr, s.edge(r.yc) + 0.5);
  }
  ctx.globalAlpha = 1;
  ctx.textAlign = 'left';
}

/**
 * The scale bar: an L at the bottom-right inside the plot. Vertical leg a round microvolt value, horizontal leg a
 * round time value, on a plot-coloured halo so it reads over the traces.
 */
export function drawScaleBar(ctx, L, v, pal, { pxPerUv, neg }) {
  if (!(pxPerUv > 0)) return;
  const s = snapper(L.dpr);
  const uv = scaleBarValue(pxPerUv, clamp(L.rowH * 1.4, 14, 56));
  const sec = scaleBarValue(L.plot.w / v.span, L.compact ? 46 : 64);
  if (!uv || !sec) return;
  const hpx = uv * pxPerUv, wpx = sec * (L.plot.w / v.span);
  const fs = L.compact ? 10 : 11;
  ctx.font = font(fs, 400);
  const uvText = `${fmtScale(uv)} µV`;
  const tText = sec < 1 ? `${Math.round(sec * 1000)} ms` : `${fmtScale(sec)} s`;
  const uvW = tabWidth(ctx, uvText);
  const xc = s.line(L.plot.x1 - wpx - 10);      // the corner of the L
  const yc = s.line(L.traces.y1 - fs - 8);
  // Halo.
  const hx0 = xc - uvW - 10, hy0 = yc - hpx - 4, hx1 = xc + wpx + 4, hy1 = yc + fs + 6;
  ctx.fillStyle = rgba(pal.bg, 0.82);
  roundRect(ctx, hx0, hy0, hx1 - hx0, hy1 - hy0, 4); ctx.fill();
  ctx.beginPath();
  ctx.moveTo(xc, yc - hpx); ctx.lineTo(xc, yc); ctx.lineTo(xc + wpx, yc);
  ctx.strokeStyle = pal.ink; ctx.lineWidth = 1.25; ctx.lineJoin = 'miter'; ctx.lineCap = 'butt'; ctx.stroke();
  ctx.fillStyle = pal.ink; ctx.textBaseline = 'middle';
  tabText(ctx, uvText, xc - 5, yc - hpx + fs * 0.55, 'right');
  if (neg) { ctx.fillStyle = pal.faint; ctx.font = font(fs - 1.5, 400); ctx.fillText('neg. up', xc - 5 - ctx.measureText('neg. up').width, yc - hpx + fs * 1.65); }
  ctx.fillStyle = pal.ink; ctx.font = font(fs, 400);
  tabText(ctx, tText, xc + wpx, yc + fs * 0.75, 'right');
}
function fmtScale(v) { return v >= 1 ? String(+v.toPrecision(3)) : String(+v.toPrecision(2)); }

function fitText(ctx, text, maxW) {
  let t = text;
  while (t.length > 2 && ctx.measureText(t + '…').width > maxW) t = t.slice(0, -1);
  return t + '…';
}
function fitText2(ctx, t, w) { return ctx.measureText(t).width <= w ? t : fitText(ctx, t, w); }

// ---------------------------------------------------------------------------
// Annotations

/** Translucent bands over the traces: the colour at 10 % with 1 px edges at 35 %. */
export function drawBands(ctx, L, v, pal, ann) {
  const s = snapper(L.dpr);
  ctx.save();
  ctx.beginPath(); ctx.rect(L.plot.x0, L.traces.y0, L.plot.w, L.traces.h); ctx.clip();
  const vt1 = v.t0 + v.span;
  for (const tr of ann.bandTracks) {
    const items = itemsInRange(tr, v.t0, vt1);
    for (const it of items) {
      if (!ann.isOn(tr, it.label)) continue;
      const col = tr.kind === 'votes' ? voteColor(tr, it, ann.colors) : ann.colors.get(colorKey(tr, it.label));
      let xa = s.edge(xOf(L, v, it.t0)), xb = s.edge(xOf(L, v, it.t1));
      if (xb - xa < 2) { const m = (xa + xb) / 2; xa = s.edge(m - 1); xb = xa + 2; }
      const spans = [];
      if (tr.kind === 'events' && it.channel) {
        for (const r of rowsFor(it, ann.rowNames)) {
          const row = L.rows[r];
          if (row && row.h >= 0.5) spans.push([row.y0, row.y1]);
        }
      } else spans.push([L.traces.y0, L.traces.y1]);
      for (const [y0, y1] of spans) {
        ctx.fillStyle = rgba(col, 0.10);
        ctx.fillRect(xa, y0, xb - xa, y1 - y0);
        if (xb - xa >= 3) {
          ctx.fillStyle = rgba(col, 0.35);
          ctx.fillRect(xa, y0, s.px, y1 - y0);
          ctx.fillRect(xb - s.px, y0, s.px, y1 - y0);
        }
      }
    }
  }
  ctx.restore();
}

const rowCache = new WeakMap();
function rowsFor(item, rowNames) {
  const key = rowNames.join('\u0001');
  const c = rowCache.get(item);
  if (c && c.key === key) return c.rows;
  const rows = matchingRows(rowNames, item.channel);
  rowCache.set(item, { key, rows });
  return rows;
}

/** One lane per visible track: 3 px-radius bars at 85 % of their colour, no lane background. */
export function drawAnnotationLanes(ctx, L, v, pal, ann, hover) {
  const s = snapper(L.dpr);
  const vt1 = v.t0 + v.span;
  for (const tr of ann.laneTracks) {
    const lane = L.lanes.find((l) => l.id === 'ann:' + tr.id);
    if (!lane) continue;
    const h = lane.y1 - lane.y0;
    if (h < 2) continue;
    ctx.save();
    ctx.beginPath(); ctx.rect(L.plot.x0, lane.y0, L.plot.w, h); ctx.clip();
    const items = itemsInRange(tr, v.t0, vt1);
    if (tr.kind === 'stages') drawHypnogram(ctx, L, v, pal, ann, tr, lane, items);
    else {
      ctx.font = font(L.compact ? 9.5 : 10.5, 500);
      ctx.textBaseline = 'middle';
      const inset = h >= 17 ? 3 : 1.5;
      const y0 = lane.y0 + inset, hh = h - 2 * inset;
      for (const it of items) {
        if (!ann.isOn(tr, it.label)) continue;
        let xa = s.edge(xOf(L, v, it.t0)), xb = s.edge(xOf(L, v, it.t1));
        const instant = xb - xa < 3;
        if (instant) { const m = s.edge((xa + xb) / 2); xa = m - 1; xb = m + 1; }
        const isHover = hover && hover.item === it;
        if (tr.kind === 'votes') {
          ctx.save();
          roundRect(ctx, xa, y0, xb - xa, hh, 3); ctx.clip();
          let x = xa;
          for (const sh of voteShares(tr, it)) {
            const w = sh.share * (xb - xa);
            ctx.fillStyle = rgba(ann.colors.get(sh.label), 0.85);
            ctx.fillRect(x, y0, w + 0.5, hh);
            x += w;
          }
          ctx.restore();
        } else {
          const col = ann.colors.get(colorKey(tr, it.label));
          ctx.fillStyle = rgba(col, isHover ? 1 : 0.85);
          roundRect(ctx, xa, y0, xb - xa, hh, instant ? 1 : 3); ctx.fill();
        }
        // Label inside the bar when it fits.
        const label = it.label + (it.channel ? ' · ' + it.channel : '');
        const tw = ctx.measureText(label).width;
        if (!instant && tw + 10 < xb - xa) {
          ctx.fillStyle = pal.onBar;
          const tx = clamp((xa + xb) / 2 - tw / 2, Math.max(xa + 4, L.plot.x0 + 4), Math.min(xb - 4, L.plot.x1 - 4) - tw);
          ctx.fillText(label, tx, (lane.y0 + lane.y1) / 2 + 0.5);
        }
      }
    }
    ctx.restore();
    laneName(ctx, L, pal, L.compact ? (tr.short || String(tr.name).split(/\s+/)[0]) : tr.name, (lane.y0 + lane.y1) / 2);
  }
}

function laneName(ctx, L, pal, name, y, color = null, mark = false) {
  ctx.fillStyle = color || pal.muted;
  ctx.font = font(L.compact ? 8.5 : 11, 400);
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  const xr = L.gutter.x1 - (L.compact ? 4 : 10);
  const room = xr - 2 - (mark ? MARK_W : 0);
  const text = fitText2(ctx, name, room);
  ctx.fillText(text, xr, y + 0.5);
  if (mark) modelMark(ctx, L, pal, xr - ctx.measureText(text).width - MARK_W / 2 - 1, y);
  ctx.textAlign = 'left';
}

/** The model's mark: a small accent dot before every prediction lane or row name, so a head named after a
 * dataset never reads as an annotation track. MARK_W is the room it takes before the name. */
export const MARK_W = 9;
function modelMark(ctx, L, pal, x, y) {
  const s = snapper(L.dpr);
  ctx.fillStyle = pal.accent;
  ctx.beginPath(); ctx.arc(s.edge(x), s.edge(y) + 0.5 / L.dpr, L.compact ? 1.75 : 2.25, 0, Math.PI * 2); ctx.fill();
}

function drawHypnogram(ctx, L, v, pal, ann, tr, lane, items) {
  const s = snapper(L.dpr);
  const n = Math.max(1, tr.labels.length);
  const pad = 4;
  const yFor = (label) => lane.y0 + pad + (stageRow(tr, label) + 0.5) * ((lane.y1 - lane.y0 - 2 * pad) / n);
  // Thin connectors between stages.
  ctx.beginPath();
  let prev = null;
  for (const it of items) {
    const xa = s.line(xOf(L, v, it.t0));
    if (prev && Math.abs(prev.t1 - it.t0) < 1e-6 && prev.label !== it.label) { ctx.moveTo(xa, yFor(prev.label)); ctx.lineTo(xa, yFor(it.label)); }
    prev = it;
  }
  ctx.strokeStyle = pal.gridStrong; ctx.lineWidth = s.px; ctx.stroke();
  // Stage segments, 2 px, in the stage colour.
  for (const it of items) {
    if (!ann.isOn(tr, it.label)) continue;
    const xa = s.edge(xOf(L, v, it.t0)), xb = s.edge(xOf(L, v, it.t1));
    ctx.fillStyle = ann.colors.get(colorKey(tr, it.label));
    ctx.fillRect(xa, s.edge(yFor(it.label) - 1), Math.max(s.px, xb - xa), 2);
  }
}

/** Hit test lanes: returns {track, item} under (x, y) or null. */
export function hitAnnotation(L, v, ann, x, y) {
  for (const tr of ann.laneTracks) {
    const lane = L.lanes.find((l) => l.id === 'ann:' + tr.id);
    if (!lane || y < lane.y0 || y >= lane.y1) continue;
    const t = v.t0 + ((x - L.plot.x0) / L.plot.w) * v.span;
    const tol = (6 / L.plot.w) * v.span;
    const items = itemsInRange(tr, t - tol, t + tol).filter((it) => ann.isOn(tr, it.label));
    if (!items.length) return null;
    let best = null, bd = Infinity;
    for (const it of items) {
      const d = t < it.t0 ? it.t0 - t : t > it.t1 ? t - it.t1 : 0;
      if (d < bd || (d === bd && best && it.t1 - it.t0 < best.t1 - best.t0)) { bd = d; best = it; }
    }
    return best ? { track: tr, item: best } : null;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Navigator

/**
 * Full-width strip: activity texture (if known), annotation marks, the viewport, and three labels underneath.
 * activity: Float32Array of 0..1 intensities across the recording, or null.
 */
export function drawNavigator(ctx, L, v, pal, duration, ann, { active = false, activity = null } = {}) {
  const s = snapper(L.dpr);
  const { x0, x1, w, y0, y1 } = L.nav;
  const h = y1 - y0;
  ctx.save();
  roundRect(ctx, x0, y0, w, h, 4); ctx.clip();
  ctx.fillStyle = pal.bg;
  ctx.fillRect(x0, y0, w, h);
  // Activity: one column per bin, accent-soft intensity.
  if (activity && activity.length) {
    const n = activity.length;
    const cw = w / n;
    for (let i = 0; i < n; i++) {
      const a = activity[i];
      if (!(a > 0)) continue;
      ctx.fillStyle = rgba(pal.accent, 0.04 + 0.30 * a);
      ctx.fillRect(x0 + i * cw, y0, cw + 0.5, h);
    }
  }
  // Annotation marks: one thin strip per lane track, along the bottom.
  const tracks = ann ? ann.laneTracks.slice(0, 4) : [];
  if (tracks.length) {
    const sh = 3, gap = 2;
    tracks.forEach((tr, i) => {
      const ys = y1 - 4 - (i + 1) * sh - i * gap;
      for (const it of tr.items) {
        if (!ann.isOn(tr, it.label)) continue;
        const xa = x0 + (it.t0 / duration) * w, xb = x0 + (it.t1 / duration) * w;
        ctx.fillStyle = tr.kind === 'votes' ? voteColor(tr, it, ann.colors) : ann.colors.get(colorKey(tr, it.label));
        ctx.fillRect(Math.floor(xa * L.dpr) / L.dpr, ys, Math.max(1.5 / L.dpr, xb - xa), sh);
      }
    });
  }
  ctx.restore();
  ctx.strokeStyle = pal.line; ctx.lineWidth = s.px;
  roundRect(ctx, x0 + s.px / 2, y0 + s.px / 2, w - s.px, h - s.px, 4); ctx.stroke();
  // Viewport.
  let hx0 = x0 + (v.t0 / duration) * w, hx1 = x0 + ((v.t0 + v.span) / duration) * w;
  if (hx1 - hx0 < 6) { const m = (hx0 + hx1) / 2; hx0 = m - 3; hx1 = m + 3; }
  hx0 = s.edge(hx0); hx1 = s.edge(hx1);
  ctx.fillStyle = active ? rgba(pal.accent, 0.2) : pal.accentSoft;
  roundRect(ctx, hx0, y0, hx1 - hx0, h, 3); ctx.fill();
  ctx.strokeStyle = pal.accent; ctx.lineWidth = 1.5;
  roundRect(ctx, hx0 + 0.75, y0 + 0.75, hx1 - hx0 - 1.5, h - 1.5, 3); ctx.stroke();
  // Labels under the strip.
  ctx.fillStyle = pal.muted;
  ctx.font = font(L.compact ? 10 : 11, 400, true);
  ctx.textBaseline = 'middle';
  const ty = L.navText.y;
  const dec = v.span < 10 ? 1 : 0;
  tabText(ctx, formatHMS(0), x0, ty, 'left');
  tabText(ctx, formatHMS(duration), x1, ty, 'right');
  const mid = `${formatHMS(v.t0, dec)} – ${formatHMS(v.t0 + v.span, dec)} · of ${formatTime(duration)}`;
  const leftW = tabWidth(ctx, formatHMS(0)) + 12;
  if (tabWidth(ctx, mid) < w - 2 * leftW) tabText(ctx, mid, (x0 + x1) / 2, ty, 'center');
  return { hx0, hx1 };
}

/** Navigator activity from the top-level tile: per bin, the mean over channels of max - min, scaled 0..1. */
export function activityFromTile(tile, chans = null) {
  if (!tile || !tile.minmax) return null;
  const n = tile.validBins;
  const out = new Float32Array(n);
  const use = [];
  for (let c = 0; c < tile.channels; c++) if (!chans || chans[c]) use.push(c);
  if (!use.length) return null;
  for (let i = 0; i < n; i++) {
    let sum = 0, k = 0;
    for (const c of use) {
      const o = (c * tile.bins + i) * 2;
      const a = tile.data[o], b = tile.data[o + 1];
      if (a === a && b === b) { sum += b - a; k++; }
    }
    out[i] = k ? sum / k : NaN;
  }
  // Scale between the 5th and the 98th percentile so one artefact does not flatten the rest.
  const sorted = Array.from(out).filter((x) => x === x).sort((a, b) => a - b);
  if (!sorted.length) return null;
  const lo = sorted[Math.floor(sorted.length * 0.05)], hi = sorted[Math.floor((sorted.length - 1) * 0.98)];
  for (let i = 0; i < n; i++) out[i] = out[i] === out[i] && hi > lo ? clamp((out[i] - lo) / (hi - lo), 0, 1) : 0;
  return out;
}

// ---------------------------------------------------------------------------
// Model overlay

/**
 * m: {model, offset, duration, showWindows, showTokens, showP, runFor(k) -> entry|null, ramp(f) -> colour,
 *     rowNames[], now}
 */
export function drawModelInRows(ctx, L, v, pal, m) {
  const s = snapper(L.dpr);
  const model = m.model;
  const W = model.window_s;
  const vt1 = v.t0 + v.span;
  const wins = gridWindows(v.t0, vt1, W, m.offset, m.duration);
  const pxPerSec = L.plot.w / v.span;
  ctx.save();
  ctx.beginPath(); ctx.rect(L.plot.x0, L.traces.y0, L.plot.w, L.traces.h); ctx.clip();
  const baseEdges = model.token_edges_s || [];
  const tokenFade = m.showTokens ? smoothstep(4, 8, minTokenWidth(baseEdges) * pxPerSec) : 0;
  const winPx = W * pxPerSec;
  const fixedPath = new Path2D(), cutPath = new Path2D(), strongPath = new Path2D();
  const heat = [];
  for (const w of wins) {
    const e = m.runFor(w.k);
    const run = e && e.status === 'ok' ? e.result : null;
    const map = run ? runRowMap(run, m.rowNames) : null;
    const cutsLearned = run && run.cuts && run.cuts !== 'fixed';
    for (let r = 0; r < L.rows.length; r++) {
      const row = L.rows[r];
      if (row.h < 0.5) continue;
      const rr = map ? map[r] : -1;
      const edges = rr >= 0 ? run.rows[rr].edges_s : rr === SHARED ? run.rows[0].edges_s : null;
      if (edges) {
        const fade = cutsLearned ? 1 : smoothstep(3, 7, minTokenWidth(edges) * pxPerSec);
        const path = cutsLearned ? strongPath : cutPath;
        if (fade > 0 && (m.showTokens || cutsLearned)) {
          for (let i = 1; i < edges.length - 1; i++) {
            const x = s.line(xOf(L, v, w.start + edges[i]));
            if (x < L.plot.x0 || x > L.plot.x1) continue;
            path.moveTo(x, row.y0 + 1); path.lineTo(x, row.y1 - 1);
          }
        }
        const ch = rr >= 0 ? run.rows[rr].change : null;
        if (ch && ch.length) heat.push({ w, row, edges, change: ch, scale: runScale(run).rows, p: run.rows[rr].p });
        else if (rr >= 0 && m.showP && run.rows[rr].p) heat.push({ w, row, edges, change: [], scale: null, p: run.rows[rr].p });
      } else if (tokenFade > 0) {
        for (let i = 1; i < baseEdges.length - 1; i++) {
          const x = s.line(xOf(L, v, w.start + baseEdges[i]));
          if (x < L.plot.x0 || x > L.plot.x1) continue;
          fixedPath.moveTo(x, row.y0 + 1); fixedPath.lineTo(x, row.y1 - 1);
        }
      }
    }
  }
  ctx.lineWidth = s.px;
  if (tokenFade > 0) { ctx.strokeStyle = rgba(pal.ink, 0.10 * tokenFade); ctx.stroke(fixedPath); }
  ctx.strokeStyle = rgba(pal.ink, 0.16); ctx.stroke(cutPath);
  ctx.lineWidth = Math.max(s.px, 1); ctx.strokeStyle = rgba(pal.accent, 0.8); ctx.stroke(strongPath);
  // Heat strips along the bottom of each row: transparent to the accent.
  for (const hrow of heat) {
    const hh = clamp(hrow.row.h * 0.2, 3, 5);
    const yb = hrow.row.y1 - s.px, yt = s.edge(yb - hh);
    for (let i = 1; i < hrow.change.length && i < hrow.edges.length - 1; i++) {
      const xa = s.edge(xOf(L, v, hrow.w.start + hrow.edges[i])), xb = s.edge(xOf(L, v, hrow.w.start + hrow.edges[i + 1]));
      if (xb < L.plot.x0 || xa > L.plot.x1) continue;
      ctx.fillStyle = m.ramp(scaled(hrow.change[i], hrow.scale));
      ctx.fillRect(xa, yt, Math.max(s.px, xb - xa), s.edge(yb) - yt);
    }
    if (m.showP && hrow.p && hrow.p.length && model.frame_s > 0) {
      ctx.beginPath();
      const ph = hrow.row.h * 0.38, base = hrow.row.y1 - hh - 2;
      hrow.p.forEach((p, i) => {
        const x = xOf(L, v, hrow.w.start + (i + 0.5) * model.frame_s), y = base - clamp(p, 0, 1) * ph;
        if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      });
      ctx.strokeStyle = rgba(pal.accent, 0.85); ctx.lineWidth = 1; ctx.stroke();
    }
  }
  ctx.restore();
  // Window lines: 1 px ink at 30 %, through lanes and traces.
  if (m.showWindows && winPx >= 3) {
    ctx.beginPath();
    for (const w of wins) {
      if (w.start < v.t0 || w.start > vt1) continue;
      const x = s.line(xOf(L, v, w.start));
      ctx.moveTo(x, L.ruler.y1); ctx.lineTo(x, L.traces.y1);
    }
    ctx.strokeStyle = rgba(pal.ink, 0.3 * smoothstep(3, 14, winPx)); ctx.lineWidth = s.px; ctx.stroke();
  }
}

/**
 * Map displayed rows to run rows (cached on the run object): the index of the run row whose
 * `channel` matches exactly (normalised), else SHARED (-2) when all channels share one grid
 * (cut ticks only, no heat), else -1.
 */
export const SHARED = -2;
function runRowMap(run, rowNames) {
  const key = rowNames.join('\u0001');
  if (run._map && run._mapKey === key) return run._map;
  const shared = !!run.shared_across_channels && run.rows && run.rows.length > 0;
  const map = rowNames.map((n) => {
    const i = run.rows.findIndex((r) => modelRowMatches(n, r.channel));
    return i >= 0 ? i : shared ? SHARED : -1;
  });
  run._map = map; run._mapKey = key;
  return map;
}
export { runRowMap };

/** The model lane (16 px): window index in muted text, token ticks, change_all, spinners. */
export function drawModelLane(ctx, L, v, pal, m) {
  const s = snapper(L.dpr);
  const lane = L.lanes.find((l) => l.id === 'model');
  if (!lane) return;
  const model = m.model, W = model.window_s;
  const vt1 = v.t0 + v.span;
  const h = lane.y1 - lane.y0;
  if (h < 2) return;
  ctx.save();
  ctx.beginPath(); ctx.rect(L.plot.x0, lane.y0, L.plot.w, h); ctx.clip();
  const wins = gridWindows(v.t0, vt1, W, m.offset, m.duration);
  const pxPerSec = L.plot.w / v.span;
  const winPx = W * pxPerSec;
  const baseEdges = model.token_edges_s || [];
  const tokFade = m.showTokens ? smoothstep(4, 8, minTokenWidth(baseEdges) * pxPerSec) : 0;
  ctx.font = font(L.compact ? 9.5 : 10.5, 400);
  ctx.textBaseline = 'middle';
  const ticks = new Path2D(), sep = new Path2D();
  for (const w of wins) {
    const xa = s.edge(xOf(L, v, w.start)), xb = s.edge(xOf(L, v, w.end));
    const e = m.runFor(w.k);
    const run = e && e.status === 'ok' ? e.result : null;
    const heatH = 3;
    if (run && run.change_all && run.change_all.change && run.change_all.change.length) {
      const ed = run.change_all.edges_s, ch = run.change_all.change, sc = runScale(run).all;
      const yt = lane.y1 - heatH, yb = lane.y1;
      for (let i = 1; i < ch.length && i < ed.length - 1; i++) {
        const a = s.edge(xOf(L, v, w.start + ed[i])), b = s.edge(xOf(L, v, w.start + ed[i + 1]));
        if (b < L.plot.x0 || a > L.plot.x1) continue;
        ctx.fillStyle = m.ramp(scaled(ch[i], sc));
        ctx.fillRect(a, yt, Math.max(s.px, b - a), yb - yt);
      }
    }
    const edges = run && run.change_all && run.change_all.edges_s ? run.change_all.edges_s
      : run && run.rows && run.rows.length && run.shared_across_channels ? run.rows[0].edges_s : baseEdges;
    const fade = run ? smoothstep(3, 7, minTokenWidth(edges) * pxPerSec) : tokFade;
    if (fade > 0) {
      for (let i = 1; i < edges.length - 1; i++) {
        const x = s.line(xOf(L, v, w.start + edges[i]));
        ticks.moveTo(x, lane.y1 - 4); ticks.lineTo(x, lane.y1);
      }
    }
    if (m.showWindows && winPx >= 3) { const x = s.line(xa); sep.moveTo(x, lane.y0); sep.lineTo(x, lane.y1); }
    const cx = clamp((Math.max(xa, L.plot.x0) + Math.min(xb, L.plot.x1)) / 2, L.plot.x0, L.plot.x1);
    const ly = (lane.y0 + lane.y1 - (run ? heatH : 0)) / 2 + 0.5;
    let label = winPx > 26 ? String(w.k) : '';
    if (run && run.cuts && run.cuts !== 'fixed' && winPx > 140) label += ` · ${run.cuts} cuts`;
    if (!w.full && winPx > 60) label += ' · partial';
    const busy = e && (e.status === 'running' || e.status === 'queued');
    const err = e && e.status === 'error';
    ctx.fillStyle = err ? pal.error : pal.muted;
    if (label) tabText(ctx, label, cx + (busy || err ? 7 : 0), ly, 'center');
    if (busy || err) {
      const tw = label ? tabWidth(ctx, label) : 0;
      const sx = label ? cx - tw / 2 : cx;
      if (busy) drawSpinner(ctx, sx, ly - 0.5, 3.8, pal, m.now, e.status === 'queued');
      else ctx.fillText('!', sx - 2, ly);
    }
  }
  ctx.lineWidth = s.px;
  ctx.strokeStyle = rgba(pal.ink, 0.25); ctx.stroke(ticks);
  ctx.strokeStyle = rgba(pal.ink, 0.3 * smoothstep(3, 14, winPx)); ctx.stroke(sep);
  ctx.restore();
  laneName(ctx, L, pal, 'Model', (lane.y0 + lane.y1) / 2);
}

function drawSpinner(ctx, x, y, r, pal, now, queued) {
  ctx.save();
  ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.strokeStyle = rgba(pal.muted, 0.3); ctx.lineWidth = 1.3; ctx.stroke();
  if (!queued) {
    const a = ((now / 900) % 1) * Math.PI * 2;
    ctx.beginPath(); ctx.arc(x, y, r, a, a + Math.PI * 0.6);
    ctx.strokeStyle = pal.accent; ctx.lineCap = 'round'; ctx.stroke();
  }
  ctx.restore();
}

/** Window index under x in the model lane (or null). */
export function hitModelWindow(L, v, m, x) {
  const t = v.t0 + ((x - L.plot.x0) / L.plot.w) * v.span;
  const W = m.model.window_s;
  if (t < m.offset || t > m.duration) return null;
  const k = Math.floor((t - m.offset) / W);
  return { k, start: m.offset + k * W, end: m.offset + (k + 1) * W };
}

// ---------------------------------------------------------------------------
// Cursor

/**
 * A 1 px accent hairline with a chip at its top: accent background, white text, 4 px radius. The chip sits right
 * of the line and flips to the left near the right edge.
 */
export function drawCursor(ctx, L, v, pal, t, text) {
  if (t == null || t < v.t0 || t > v.t0 + v.span) return;
  const s = snapper(L.dpr);
  const x = s.line(xOf(L, v, t));
  ctx.fillStyle = pal.accent;
  ctx.fillRect(x - s.px / 2, L.ruler.y1, s.px, L.traces.y1 - L.ruler.y1);
  if (!text) return;
  drawChip(ctx, L, pal, x, L.traces.y0 + 2, text, L.plot.x0, L.plot.x1);
}

/** Chip height in CSS px. */
export const chipHeight = (L) => (L.compact ? 18 : 20);

/**
 * A chip beside x (right of it, flipping left near xmax), top at y, kept inside [xmin, xmax]. style 'accent'
 * (the cursor's: accent fill, on-accent text) or 'soft' (plot-coloured halo, accent hairline, ink text).
 * Returns the chip's rect.
 */
export function drawChip(ctx, L, pal, x, y, text, xmin, xmax, { style = 'accent', centre = false } = {}) {
  const s = snapper(L.dpr);
  ctx.font = font(L.compact ? 10.5 : 11.5, 400, true);
  const maxW = xmax - xmin - 16;
  let label = text;
  if (tabWidth(ctx, label) > maxW) { while (label.length > 4 && tabWidth(ctx, label + '…') > maxW) label = label.slice(0, -1); label += '…'; }
  const tw = tabWidth(ctx, label);
  const ch = chipHeight(L), padX = 7;
  const cw = tw + 2 * padX;
  let cx = centre ? x - cw / 2 : x + 4;
  if (!centre && cx + cw > xmax - 2) cx = x - 4 - cw;
  cx = s.edge(clamp(cx, xmin + 2, xmax - cw - 2));
  const cy = s.edge(y);
  if (style === 'soft') {
    ctx.fillStyle = rgba(pal.bg, 0.92);
    roundRect(ctx, cx, cy, cw, ch, 4); ctx.fill();
    ctx.strokeStyle = rgba(pal.accent, 0.55); ctx.lineWidth = s.px;
    roundRect(ctx, cx + s.px / 2, cy + s.px / 2, cw - s.px, ch - s.px, 4); ctx.stroke();
    ctx.fillStyle = pal.ink;
  } else {
    ctx.fillStyle = pal.accent;
    roundRect(ctx, cx, cy, cw, ch, 4); ctx.fill();
    ctx.fillStyle = pal.onAccent;
  }
  ctx.textBaseline = 'middle';
  tabText(ctx, label, cx + padX, cy + ch / 2 + 0.5, 'left');
  return { x0: cx, y0: cy, x1: cx + cw, y1: cy + ch };
}

// ---------------------------------------------------------------------------
// Measurement selection (shift-drag in the traces)

/** The readout: duration (ms under 1 s, else s with 2 decimals), 1/duration under 2 s, peak-to-peak. */
export function formatSelection(dur, p2p = null) {
  if (!(dur > 0)) return '';
  const parts = [dur < 1 ? `${Math.round(dur * 1000)} ms` : `${dur.toFixed(2)} s`];
  if (dur < 2) { const f = 1 / dur; parts.push(`${f >= 100 ? f.toFixed(0) : f >= 10 ? f.toFixed(1) : f.toFixed(2)} Hz`); }
  if (p2p && p2p.value != null && p2p.value === p2p.value) {
    const a = Math.abs(p2p.value);
    const val = a >= 100 ? p2p.value.toFixed(0) : a >= 10 ? p2p.value.toFixed(1) : p2p.value.toFixed(2);
    parts.push(`${p2p.name ? p2p.name + ' ' : ''}${val} ${p2p.unit || '\u00b5V'} p-p`);
  }
  return parts.join(' \u00b7 ');
}

/** Peak-to-peak of channel ch within [t0, t1] from loaded pieces (min-max bins or samples), or null. */
export function peakToPeak(pieces, ch, t0, t1) {
  let lo = Infinity, hi = -Infinity;
  for (const p of pieces) {
    const a = Math.max(p.t0, t0), b = Math.min(p.t1, t1);
    if (!(b >= a)) continue;
    const tl = p.tile;
    if (ch >= tl.channels) continue;
    const dt = tl.dt, d = tl.data, nb = tl.validBins;
    if (tl.minmax) {
      const off = ch * tl.bins * 2;
      const i0 = Math.max(0, Math.floor((a - tl.t0) / dt)), i1 = Math.min(nb, Math.ceil((b - tl.t0) / dt));
      for (let i = i0; i < Math.max(i1, i0 + 1) && i < nb; i++) {
        const mn = d[off + 2 * i], mx = d[off + 2 * i + 1];
        if (mn === mn && mn < lo) lo = mn;
        if (mx === mx && mx > hi) hi = mx;
      }
    } else {
      const off = ch * tl.bins;
      const i0 = Math.max(0, Math.ceil((a - tl.t0) / dt - 1e-9)), i1 = Math.min(nb - 1, Math.floor((b - tl.t0) / dt + 1e-9));
      for (let i = i0; i <= i1; i++) {
        const val = d[off + i];
        if (val !== val) continue;
        if (val < lo) lo = val;
        if (val > hi) hi = val;
      }
    }
  }
  return hi >= lo ? hi - lo : null;
}

/** Soft band over the trace rows between the selection's times (drawn beneath the traces). */
export function drawSelectionBand(ctx, L, v, pal, sel) {
  if (!sel) return;
  const s = snapper(L.dpr);
  const xa = Math.max(L.plot.x0, s.edge(xOf(L, v, sel.t0))), xb = Math.min(L.plot.x1, s.edge(xOf(L, v, sel.t1)));
  if (xb <= xa) return;
  ctx.fillStyle = rgba(pal.accent, pal.dark ? 0.12 : 0.08);
  ctx.fillRect(xa, L.traces.y0, xb - xa, L.traces.h);
}

/** The selection's hairline edges (over the traces) and its readout chip near the top. */
export function drawSelection(ctx, L, v, pal, sel, text) {
  if (!sel) return;
  const s = snapper(L.dpr);
  const xa = xOf(L, v, sel.t0), xb = xOf(L, v, sel.t1);
  if (xb < L.plot.x0 || xa > L.plot.x1) return;
  ctx.fillStyle = rgba(pal.accent, 0.7);
  for (const x of [xa, xb]) {
    if (x < L.plot.x0 - 0.5 || x > L.plot.x1 + 0.5) continue;
    ctx.fillRect(s.line(x) - s.px / 2, L.traces.y0, s.px, L.traces.h);
  }
  if (!text) return;
  const ca = Math.max(L.plot.x0, xa), cb = Math.min(L.plot.x1, xb);
  drawChip(ctx, L, pal, (ca + cb) / 2, L.traces.y0 + chipHeight(L) + 6, text, L.plot.x0, L.plot.x1, { style: 'soft', centre: true });
}

// ---------------------------------------------------------------------------
// Trend strip (above the navigator, on the same time axis)

let hatch = null;
function hatchPattern(ctx, pal, dpr, makeCanvas) {
  const key = `${pal.grid}|${pal.gridStrong}|${dpr}`;
  if (hatch && hatch.key === key) return hatch.p;
  const n = Math.max(4, Math.round(5 * dpr));
  const c = makeCanvas(n, n);
  const g = c.getContext('2d');
  g.strokeStyle = pal.gridStrong; g.lineWidth = 1;
  g.beginPath();
  for (const o of [-n, 0, n]) { g.moveTo(o, n); g.lineTo(o + n, 0); }
  g.stroke();
  const p = ctx.createPattern(c, 'repeat');
  if (p && p.setTransform && typeof DOMMatrix !== 'undefined') p.setTransform(new DOMMatrix([1 / dpr, 0, 0, 1 / dpr, 0, 0]));
  hatch = { key, p };
  return p;
}

/** Cached Path2D per set version and row geometry, so a still frame allocates nothing per epoch. */
function cachedPath(set, key, build) {
  if (!set._paths || set._pathsVersion !== set.version) { set._paths = new Map(); set._pathsVersion = set.version; }
  let p = set._paths.get(key);
  if (!p) {
    if (set._paths.size > 64) set._paths.clear();
    p = build();
    set._paths.set(key, p);
  }
  return p;
}

function seriesPath(series, n, xAt, yAt) {
  const p = new Path2D();
  let pen = false;
  for (let e = 0; e < n; e++) {
    const val = series[e];
    if (val !== val) { pen = false; continue; }
    const x = xAt(e + 0.5), y = yAt(val);
    if (pen) p.lineTo(x, y);
    else {
      const nx = e + 1 < n ? series[e + 1] : NaN;
      p.moveTo(x, y);
      if (nx !== nx) { p.moveTo(x - 1, y); p.lineTo(x + 1, y); }   // a lone value: a short dash
      pen = true;
    }
  }
  return p;
}

function haloText(ctx, pal, text, x, y, align) {
  ctx.textAlign = align;
  ctx.lineJoin = 'round';
  ctx.lineWidth = 3;
  ctx.strokeStyle = rgba(pal.chrome, 0.85);
  ctx.strokeText(text, x, y);
  ctx.fillText(text, x, y);
}

/**
 * The trend strip. sc: {set (TrendSet | null), now, hover: {x, id, fy} | null, page: {hx0, hx1} | null,
 * makeCanvas(w, h), message: {text, retry} | null}. Rows come from L.trends. Returns
 * {animating, retry: rect | null, labelX}.
 */
export function drawTrends(ctx, L, v, pal, duration, sc) {
  const T = L.trends;
  const out = { animating: false, retry: null, labelX: T ? T.x0 : 0 };
  if (!T || !T.rows.length || !(duration > 0)) return out;
  const s = snapper(L.dpr);
  const set = sc.set;
  const { x0, x1, w } = T;
  const epoch = set ? set.epoch : 1;
  const xAt = (e) => x0 + ((e * epoch) / duration) * w;
  const pending = [], fading = [];
  if (set) {
    for (const c of set.chunks) {
      const a = s.edge(xAt(c.e0)), b = s.edge(Math.min(x1, xAt(c.e1)));
      if (c.state !== 'ok') pending.push([a, b]);
      else { const f = set.fade(c, sc.now); if (f < 1) { fading.push([a, b, f]); out.animating = true; } }
    }
  } else pending.push([x0, x1]);
  const images = set && set.F ? paintSpec(set, sc.makeCanvas) : null;
  const hp = pending.length ? hatchPattern(ctx, pal, L.dpr, sc.makeCanvas) : null;

  for (const r of T.rows) {
    if (r.h < 1) continue;
    const k = clamp(r.h / Math.max(1, r.full - TREND_GAP), 0, 1);
    if (isPredRow(r.id)) {
      // A prediction row: the same painter as the model lanes, on the recording's time axis.
      if (sc.pred) {
        ctx.save();
        ctx.globalAlpha = k;
        if (paintPredictionRow(ctx, L, pal, sc.pred, r, (t) => x0 + (t / duration) * w, x0, x1, sc.makeCanvas)) out.animating = true;
        ctx.restore();
      }
      continue;
    }
    ctx.save();
    ctx.beginPath(); ctx.rect(x0, r.y0, w, r.h); ctx.clip();
    ctx.globalAlpha = k;
    if (hp) { ctx.fillStyle = hp; for (const [a, b] of pending) ctx.fillRect(a, r.y0, b - a, r.h); }
    if (set) drawTrendRow(ctx, L, s, pal, set, r, images, xAt, duration);
    for (const [a, b, f] of fading) {
      ctx.globalAlpha = k * (1 - f);
      ctx.fillStyle = pal.chrome; ctx.fillRect(a, r.y0, b - a, r.h);
      if (hp) { ctx.fillStyle = hp; ctx.fillRect(a, r.y0, b - a, r.h); }
    }
    ctx.restore();
  }

  // Labels: axis values faint at the strip's left edge; row names right-aligned on the lane labels' edge where
  // the gutter leaves room after the axis values, else just after them, the same edge for every row.
  const axisFont = font(L.compact ? 8 : 9, 400, true), nameFont = font(L.compact ? 8.5 : 11, 400);
  const axes = T.rows.map((r) => (set && r.h >= 8 && !isPredRow(r.id) ? axisLabels(set, r) : []));
  ctx.font = axisFont;
  let axisW = 0;
  for (const a of axes) for (const it of a) axisW = Math.max(axisW, tabWidth(ctx, it.text));
  // Row names go in the gutter, right-aligned on the lane names' edge (the strip starts at the plot's left edge).
  const xr = L.gutter.x1 - (L.compact ? 4 : 10);
  const nameAlpha = clamp((x0 - xr - 2) / 6, 0, 1);   // hidden while the strip is still sliding over the gutter
  out.labelX = x0 + 4 + (axisW ? axisW + 6 : 0);
  // Light axis text only where the spectrogram under it has arrived (else it would sit on the bare strip).
  let underLabels = !!set;
  if (set) {
    const eEnd = Math.min(set.n, Math.ceil(((out.labelX - x0) / w) * duration / set.epoch) + 1);
    for (let e = 0; e < eEnd; e++) if (!set.loaded[e]) { underLabels = false; break; }
    for (const [a, , f] of fading) if (a < out.labelX && f < 1) underLabels = false;
  }
  ctx.textBaseline = 'middle';
  T.rows.forEach((r, i) => {
    if (r.h < 6) return;
    const k = clamp(r.h / Math.max(1, r.full - TREND_GAP), 0, 1);
    // Over a spectrogram (the same colours in both themes): light text with a soft shadow; elsewhere the
    // page's muted text with a halo of the strip's background.
    const onImage = (r.id === 'specL' || r.id === 'specR') && images && underLabels;
    ctx.save();
    if (onImage) { ctx.shadowColor = 'rgba(0, 0, 0, 0.6)'; ctx.shadowBlur = 3; }
    ctx.font = axisFont;
    for (const it of axes[i]) {
      ctx.globalAlpha = k * (onImage ? 0.75 : 1);
      if (onImage) ctx.fillStyle = '#ffffff';
      else {
        ctx.fillStyle = pal.faint;
        ctx.textAlign = 'left'; ctx.lineJoin = 'round'; ctx.lineWidth = 3; ctx.strokeStyle = rgba(pal.chrome, 0.85);
        ctx.strokeText(it.text, x0 + 3, it.y);
      }
      tabText(ctx, it.text, x0 + 3, it.y, 'left');
    }
    ctx.restore();
    ctx.save();
    ctx.globalAlpha = k * nameAlpha;
    ctx.font = nameFont; ctx.fillStyle = pal.muted; ctx.textAlign = 'right';
    const pred = isPredRow(r.id);
    const name = pred ? (sc.pred ? sc.pred.nameOf(r.id) : '') : trendRow(r.id).label;
    const text = fitText2(ctx, name, xr - 2 - (pred ? MARK_W : 0));
    ctx.fillText(text, xr, (r.y0 + r.y1) / 2 + 0.5);
    if (pred && text) modelMark(ctx, L, pal, xr - ctx.measureText(text).width - MARK_W / 2 - 1, (r.y0 + r.y1) / 2);
    ctx.restore();
  });
  ctx.globalAlpha = 1;
  ctx.textAlign = 'left';

  // The page, carried up from the navigator as two hairlines.
  if (sc.page) {
    ctx.fillStyle = rgba(pal.accent, 0.6);
    const yb = L.nav.y0 + 1;
    for (const hx of [sc.page.hx0 + 0.75, sc.page.hx1 - 0.75]) ctx.fillRect(s.line(hx) - s.px / 2, T.y0, s.px, yb - T.y0);
  }
  // Hover hairline, through the strip and the navigator.
  if (sc.hover && sc.hover.x >= x0 && sc.hover.x <= x1) {
    ctx.fillStyle = pal.accent;
    ctx.fillRect(s.line(sc.hover.x) - s.px / 2, T.y0, s.px, L.nav.y1 - T.y0);
  }
  // A quiet message (error with Retry, or unavailable), over the trend rows only.
  const trendRows = T.rows.filter((r) => !isPredRow(r.id));
  if (sc.message && trendRows.length) {
    const m = sc.message;
    ctx.font = font(L.compact ? 10 : 11, 400);
    ctx.textBaseline = 'middle';
    const sep = m.retry ? ' \u2014 ' : '';
    const tw = ctx.measureText(m.text).width, sw = ctx.measureText(sep).width, rw = m.retry ? ctx.measureText('Retry').width : 0;
    const total = tw + sw + rw;
    const cx = (x0 + x1) / 2, y = (trendRows[0].y0 + trendRows[trendRows.length - 1].y1) / 2;
    let x = cx - total / 2;
    ctx.fillStyle = rgba(pal.chrome, 0.9);
    roundRect(ctx, x - 8, y - 9, total + 16, 18, 4); ctx.fill();
    ctx.fillStyle = pal.muted; ctx.textAlign = 'left';
    ctx.fillText(m.text + sep, x, y + 0.5);
    if (m.retry) {
      x += tw + sw;
      ctx.fillStyle = pal.accent;
      ctx.fillText('Retry', x, y + 0.5);
      out.retry = { x0: x - 4, x1: x + rw + 4, y0: y - 10, y1: y + 10 };
    }
  }
  return out;
}

function axisLabels(set, r) {
  const mid = (r.y0 + r.y1) / 2;
  if ((r.id === 'specL' || r.id === 'specR') && set.F) {
    const out = [];
    for (const f of [20, 10]) {
      let i = 0, bd = Infinity;
      for (let j = 0; j < set.F; j++) { const d = Math.abs(set.freqs[j] - f); if (d < bd) { bd = d; i = j; } }
      out.push({ text: String(f), y: r.y0 + ((set.F - 1 - i + 0.5) / set.F) * r.h + 0.5 });
    }
    return out;
  }
  const rg = r.id === 'adr' ? set.ranges.adr : r.id === 'sef' ? set.ranges.sef : null;
  if (rg && r.h >= 20) return [{ text: fmtTrend(rg[1]), y: r.y0 + 5 }, { text: fmtTrend(rg[0]), y: r.y1 - 4.5 }];
  return [];
}

function drawTrendRow(ctx, L, s, pal, set, r, images, xAt, duration) {
  const n = set.n, ser = set.series;
  const gkey = `${r.id}|${r.y0}|${r.h}|${xAt(0)}|${xAt(n)}|${L.dpr}`;
  const imgW = xAt(n) - xAt(0);
  if (r.id === 'specL' || r.id === 'specR') {
    const img = images && images[r.id === 'specL' ? 'L' : 'R'];
    if (!img) return;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'medium';
    ctx.drawImage(img, 0, 0, n, set.F, xAt(0), r.y0, imgW, r.h);
    return;
  }
  if (r.id === 'adr' || r.id === 'sef') {
    const rg = r.id === 'adr' ? set.ranges.adr : set.ranges.sef;
    if (!rg) return;
    const log = r.id === 'adr';
    const lo = log ? Math.log(rg[0]) : rg[0], hi = log ? Math.log(rg[1]) : rg[1];
    const pad = 3, top = r.y0 + pad, span = Math.max(1, r.h - 2 * pad);
    const yAt = (val) => {
      const u = ((log ? Math.log(val) : val) - lo) / (hi - lo || 1);
      return clamp(top + span - u * span, r.y0 + 0.75, r.y1 - 0.75);
    };
    const [a, b] = r.id === 'adr' ? [ser.adrL, ser.adrR] : [ser.sefL, ser.sefR];
    const pl = cachedPath(set, gkey + '|L', () => seriesPath(a, n, xAt, yAt));
    const pr = cachedPath(set, gkey + '|R', () => seriesPath(b, n, xAt, yAt));
    ctx.lineJoin = 'round'; ctx.lineCap = 'round'; ctx.lineWidth = L.dpr >= 2 ? 1.15 : 1;
    ctx.strokeStyle = pal.left; ctx.stroke(pl);
    ctx.strokeStyle = pal.right; ctx.stroke(pr);
    return;
  }
  if (r.id === 'asym') {
    const yc = s.line(r.y0 + r.h / 2);
    const half = r.h / 2 - 1;
    const paths = cachedPath(set, gkey, () => {
      const neg = new Path2D(), pos = new Path2D();
      for (let e = 0; e < n; e++) {
        const val = ser.ai[e];
        if (val !== val || val === 0) continue;
        let xa = s.edge(xAt(e)), xb = s.edge(xAt(e + 1));
        if (xb - xa >= 3) xb -= s.px;
        if (xb - xa < s.px) xb = xa + s.px;
        const hh = Math.max(s.px, (Math.min(Math.abs(val), ASYM_CLIP) / ASYM_CLIP) * half);
        if (val < 0) neg.rect(xa, yc + s.px / 2, xb - xa, hh);
        else pos.rect(xa, yc - s.px / 2 - hh, xb - xa, hh);
      }
      return { neg, pos };
    });
    ctx.fillStyle = pal.gridStrong; ctx.fillRect(xAt(0), yc - s.px / 2, imgW, s.px);
    ctx.fillStyle = rgba(pal.left, 0.85); ctx.fill(paths.neg);
    ctx.fillStyle = rgba(pal.right, 0.85); ctx.fill(paths.pos);
    return;
  }
  if (r.id === 'supp') {
    const p = cachedPath(set, gkey, () => {
      const path = new Path2D();
      for (let e = 0; e < n; e++) {
        const val = ser.supp[e];
        if (!(val > 0)) continue;
        const xa = s.edge(xAt(e)), xb = s.edge(xAt(e + 1));
        const hh = Math.max(s.px, clamp(val, 0, 1) * (r.h - 1));
        path.rect(xa, r.y1 - hh, Math.max(s.px, xb - xa), hh);
      }
      return path;
    });
    ctx.fillStyle = rgba(pal.muted, 0.6); ctx.fill(p);
    ctx.fillStyle = pal.grid; ctx.fillRect(xAt(0), r.y1 - s.px, imgW, s.px);
  }
}

/** Find the tile sample/bin value at time t for one channel from a list of pieces. */
export function valueAt(pieces, ch, t) {
  for (const p of pieces) {
    if (t < p.t0 || t >= p.t1) continue;
    const tl = p.tile;
    if (ch >= tl.channels) return null;
    const i = Math.floor((t - tl.t0) / tl.dt + (tl.minmax ? 0 : 0.5));
    if (i < 0 || i >= tl.validBins) return null;
    if (tl.minmax) {
      const mn = tl.data[ch * tl.bins * 2 + 2 * i], mx = tl.data[ch * tl.bins * 2 + 2 * i + 1];
      return mn === mn ? { min: mn, max: mx } : null;
    }
    const val = tl.data[ch * tl.bins + i];
    return val === val ? { value: val } : null;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Predictions: model lanes under the annotation lanes and rows of the trend strip, one painter for both.
// The model is filled colour, the expert a thin outline or line, a dark rail underneath marks where they differ.

const isPredRow = (id) => typeof id === 'string' && id.startsWith('pred:');
export { isPredRow };

/**
 * ps (the predictions scene, from main.js): {set, alpha, items: [{id, head, parsed, mark, track}], byId: Map,
 * now, tok(cssVar) -> colour, header: {left, right, error}, hoverT, nameOf(id), gate(item, win) -> bool}.
 * box: {x0, x1, y0, y1}; xAt(t) -> x. lane: true in the lanes (2 px insets), false in the strip (1 px).
 * Returns true while cells are still fading in.
 */
export function paintPrediction(ctx, L, pal, ps, item, box, xAt, { lane = true, makeCanvas = null } = {}) {
  const set = ps.set;
  if (!set || box.y1 - box.y0 < 3) return false;
  const s = snapper(L.dpr);
  const { head, parsed, mark = 0.5, track } = item;
  const key = passKey(head);
  const pass = set.passes.get(key);
  const y0 = box.y0, y1 = box.y1;
  const inset = lane ? 2 : 1, rail = 2;
  const top = y0 + inset, bot = y1 - rail - inset;
  const hh = Math.max(1, bot - top);
  const tok = ps.tok;
  const level = head.level === 'recording' ? 0.6 : 1;
  const base = (ps.alpha ?? 1) * level;
  let animating = false;
  ctx.save();
  ctx.beginPath(); ctx.rect(box.x0, y0, box.x1 - box.x0, y1 - y0); ctx.clip();
  const vis0 = box.x0 - 2, vis1 = box.x1 + 2;
  const cellX = (w) => {
    const c = w.t0 + pass.window_s / 2;
    let xa = s.edge(xAt(c - w.hop / 2)), xb = s.edge(xAt(c + w.hop / 2));
    if (xb - xa >= 5) xb -= s.px;
    if (xb - xa < s.px) xb = xa + s.px;
    return [xa, xb];
  };
  // Queued windows of a whole-recording job: the trend strip's hatch. The window being read: accent-soft.
  const q = set.queued.get(key);
  if (q && q.size && pass && makeCanvas) {
    ctx.fillStyle = hatchPattern(ctx, pal, L.dpr, makeCanvas);
    for (const k of q) {
      const t0 = k / 1000, c = t0 + pass.window_s / 2;
      const xa = s.edge(xAt(c - pass.window_s / 2)), xb = s.edge(xAt(c + pass.window_s / 2));
      if (xb < vis0 || xa > vis1) continue;
      ctx.fillRect(xa, y0, xb - xa, y1 - y0 - rail - 1);
    }
  }
  if (set.reading && set.reading.pass === key && pass) {
    const c = set.reading.start + pass.window_s / 2;
    const w = pass.wins.get(Math.round(set.reading.start * 1000));
    const hop = w ? w.hop : Math.min(pass.window_s, ps.hopOf ? ps.hopOf(key) : pass.window_s);
    const xa = s.edge(xAt(c - hop / 2)), xb = s.edge(xAt(c + hop / 2));
    ctx.fillStyle = pal.accentSoft; ctx.fillRect(xa, y0, Math.max(s.px, xb - xa), y1 - y0);
  }
  if (!pass || !parsed) { ctx.restore(); return false; }
  const rowsN = STAGE_ROWS.length;
  const stagePad = lane ? 4 : 2;
  const yStage = (cls) => {
    const r = STAGE_ROWS.indexOf(head.classes[cls]);
    return y0 + stagePad + (Math.max(0, r) + 0.5) * ((y1 - y0 - 2 * stagePad) / rowsN);
  };
  // Stages: the expert hypnogram first, as a thin line under the model's segments.
  if (head.kind === 'stages' && track) {
    ctx.beginPath();
    let prevY = null;
    for (const it of track.items) {
      const xa = xAt(it.t0), xb = xAt(it.t1);
      if (xb < vis0 || xa > vis1) { prevY = null; continue; }
      const cls = expertClass(head, track, it.t0, it.t1);
      if (cls == null) { prevY = null; continue; }
      const yy = s.line(yStage(cls));
      if (prevY != null && prevY !== yy) { ctx.moveTo(s.line(xa), prevY); ctx.lineTo(s.line(xa), yy); }
      ctx.moveTo(xa, yy); ctx.lineTo(xb, yy);
      prevY = yy;
    }
    ctx.strokeStyle = rgba(pal.muted, 0.7); ctx.lineWidth = s.px; ctx.stroke();
  }
  // Probability, not a label: each window is a soft area up to its probability with a crisp edge on top (cap),
  // drawn over a faint baseline, so a lane reads as a chart of the model's output rather than a bar of events.
  const cap = Math.max(s.px, s.edge(1.5));
  const pairMid = s.line((top + bot) / 2);
  if (head.kind === 'pair') { ctx.fillStyle = rgba(pal.ink, 0.18); ctx.fillRect(box.x0, pairMid - s.px / 2, box.x1 - box.x0, s.px); }
  else if (head.kind !== 'stages') { ctx.fillStyle = pal.gridStrong; ctx.fillRect(box.x0, s.edge(bot), box.x1 - box.x0, s.px); }
  for (const w of set.cells(key)) {
    const [xa, xb] = cellX(w);
    if (xb < vis0 || xa > vis1) continue;
    const pr = set.probs(w, head.id, parsed);
    if (!pr) continue;
    const f = set.fade(w, ps.now);
    if (f < 1) animating = true;
    const a = base * f;
    const wd = xb - xa;
    if (head.kind === 'binary') {
      const p1 = pr[1], on = p1 >= mark, col = tok(head.tokens[1]);
      const yb = s.edge(bot), yt = Math.min(s.edge(bot - p1 * hh), yb - s.px);   // never less than a device pixel
      ctx.fillStyle = rgba(col, (on ? 0.42 : 0.16) * a);
      ctx.fillRect(xa, yt, wd, yb - yt);
      ctx.fillStyle = rgba(col, (on ? 1 : 0.55) * a);
      ctx.fillRect(xa, yt, wd, Math.min(cap, yb - yt));
    } else if (head.kind === 'pair') {
      const up = pr[0] >= pr[1];
      const mag = Math.abs(pr[1] - 0.5) * 2 * ((bot - top) / 2);
      const g = ps.gate ? ps.gate(item, w) : true;
      const col = tok(head.tokens[up ? 0 : 1]);
      const hgt = Math.max(s.px, s.edge(mag));
      ctx.fillStyle = rgba(col, (g ? 0.42 : 0.16) * a);
      if (up) ctx.fillRect(xa, pairMid - hgt, wd, hgt); else ctx.fillRect(xa, pairMid, wd, hgt);
      ctx.fillStyle = rgba(col, (g ? 1 : 0.55) * a);
      const ch = Math.min(cap, hgt);
      if (up) ctx.fillRect(xa, pairMid - hgt, wd, ch); else ctx.fillRect(xa, pairMid + hgt - ch, wd, ch);
    } else if (head.kind === 'stacked') {
      // The classes stacked up from the baseline; the none class is left empty, so the height is the chance of
      // any finding. The top class is the strongest colour and carries the cap.
      const top1 = argmax(pr);
      let yy = bot, yCap = null, cCap = -1;
      for (let c = 0; c < pr.length; c++) {
        if (c === head.noneClass) continue;
        const sh = pr[c] * hh;
        if (sh <= 0) continue;
        ctx.fillStyle = rgba(tok(head.tokens[c]), (c === top1 ? 0.5 : 0.22) * a);
        ctx.fillRect(xa, yy - sh, wd, sh + 0.2);
        if (c === top1) { yCap = yy - sh; cCap = c; }
        yy -= sh;
      }
      if (cCap >= 0) {
        ctx.fillStyle = rgba(tok(head.tokens[cCap]), a);
        ctx.fillRect(xa, s.edge(yCap), wd, Math.min(cap, Math.max(s.px, pr[cCap] * hh)));
      }
    } else if (head.kind === 'stages') {
      const c = argmax(pr);
      ctx.fillStyle = rgba(tok(head.tokens[c]), (0.35 + 0.65 * clamp((pr[c] - 0.4) / 0.5, 0, 1)) * a);
      ctx.fillRect(xa, s.edge(yStage(c) - 1.5), Math.max(s.px, wd + (wd >= 5 - s.px ? s.px : 0)), 3);
    }
    // The differ rail.
    if (track) {
      const e = expertClass(head, track, w.t0, w.t0 + pass.window_s);
      if (e != null && e !== modelClass(head, pr, mark)) {
        ctx.fillStyle = rgba(pal.ink, 0.85 * (ps.alpha ?? 1));
        ctx.fillRect(xa, y1 - rail, Math.max(s.px, wd + (head.kind === 'stages' && wd >= 5 - s.px ? s.px : 0)), rail);
      }
    }
  }
  if (head.kind === 'binary') {
    // The mark, and the expert's intervals as an outline.
    const ty = s.line(bot - mark * hh);
    ctx.setLineDash([2, 3]); ctx.strokeStyle = rgba(pal.ink, 0.28); ctx.lineWidth = s.px;
    ctx.beginPath(); ctx.moveTo(box.x0, ty); ctx.lineTo(box.x1, ty); ctx.stroke(); ctx.setLineDash([]);
    if (track && head.expert === 'seizure') {
      ctx.strokeStyle = rgba(pal.muted, 0.9); ctx.lineWidth = s.px;
      for (const it of track.items) {
        if (normConcept(it.label) !== 'seizure') continue;
        const xa = s.line(xAt(it.t0)), xb = s.line(xAt(it.t1) - s.px);
        if (xb < vis0 || xa > vis1 || xb - xa < 3) continue;
        ctx.strokeRect(xa, s.line(top - 1), xb - xa, s.edge(bot) - s.line(top - 1));
      }
    }
  }
  ctx.restore();
  return animating;
}

function paintPredictionRow(ctx, L, pal, ps, r, xAt, x0, x1, makeCanvas) {
  const item = ps.byId.get(r.id);
  if (!item) return false;
  const a = paintPrediction(ctx, L, pal, ps, item, { x0, x1, y0: r.y0, y1: r.y1 }, xAt, { lane: false, makeCanvas });
  ctx.fillStyle = pal.grid;
  const s = snapper(L.dpr);
  if (!ps.set || !ps.set.passes.get(passKey(item.head))) ctx.fillRect(x0, s.line(r.y1 - 3), x1 - x0, s.px);   // an empty row reads as a row
  return a;
}

/** The Model header row and one lane per head shown. Returns true while cells fade in. */
export function drawPredictionLanes(ctx, L, v, pal, ps) {
  const s = snapper(L.dpr);
  let animating = false;
  const xAt = (t) => xOf(L, v, t);
  for (const lane of L.lanes) {
    if (lane.id !== 'pred' && !isPredRow(lane.id)) continue;
    const h = lane.y1 - lane.y0;
    if (h < 2) continue;
    const ym = (lane.y0 + lane.y1) / 2;
    const k = clamp(h / (lane.full || h), 0, 1);
    ctx.save();
    ctx.globalAlpha = k;
    // The whole model block (header and lanes) sits on one faint accent wash, gutter included, so it reads as
    // one region apart from the annotation lanes above it.
    ctx.fillStyle = rgba(pal.accent, pal.dark ? 0.06 : 0.04);
    ctx.fillRect(L.gutter.x0, s.edge(lane.y0), L.plot.x1 - L.gutter.x0, s.edge(lane.y1) - s.edge(lane.y0));
    if (lane.id === 'pred') {
      ctx.save();
      ctx.font = font(L.compact ? 8.5 : 11, 600); ctx.fillStyle = pal.accent;
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      ctx.fillText('Model', L.gutter.x1 - (L.compact ? 4 : 10), ym + 0.5);
      ctx.restore();
      ctx.save();
      ctx.beginPath(); ctx.rect(L.plot.x0, lane.y0, L.plot.w, h); ctx.clip();
      ctx.font = font(10.5, 400); ctx.fillStyle = pal.faint; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
      ctx.fillText(ps.header.left, L.plot.x0 + 4, ym + 0.5);
      let right = L.plot.x1 - 4;
      if (ps.header.right) {
        ctx.font = font(10.5, 400, true);
        right -= tabText(ctx, ps.header.right, right, ym + 0.5, 'right') + 8;
      }
      if (ps.header.error) {
        ctx.font = font(10.5, 600); ctx.fillStyle = pal.error;
        ctx.textAlign = 'right'; ctx.fillText('!', right, ym + 0.5); ctx.textAlign = 'left';
      }
      ctx.restore();
      ctx.fillStyle = rgba(pal.accent, 0.28); ctx.fillRect(L.gutter.x0, s.line(lane.y0) - s.px / 2, L.plot.x1 - L.gutter.x0, s.px);
      ctx.restore();
      continue;
    }
    const item = ps.byId.get(lane.id);
    if (item) {
      if (paintPrediction(ctx, L, pal, ps, item, { x0: L.plot.x0, x1: L.plot.x1, y0: lane.y0, y1: lane.y1 }, xAt, { lane: true, makeCanvas: ps.makeCanvas })) animating = true;
      laneName(ctx, L, pal, L.compact ? item.head.name.split(' ')[0] : item.head.name, ym, null, true);
      // The hovered (or pinned) window: a 1 px accent frame over this head's own cell.
      const t = ps.hoverT;
      const set = ps.set;
      const pass = set && set.passes.get(passKey(item.head));
      const w = t != null && pass ? set.cellAt(passKey(item.head), t) : null;
      if (w) {
        const c = w.t0 + pass.window_s / 2;
        const xa = s.line(xAt(c - w.hop / 2)), xb = s.line(xAt(c + w.hop / 2) - s.px);
        if (xb - xa > 3) {
          ctx.save(); ctx.beginPath(); ctx.rect(L.plot.x0, lane.y0, L.plot.w, h); ctx.clip();
          ctx.strokeStyle = pal.accent; ctx.lineWidth = s.px;
          ctx.strokeRect(xa, s.line(lane.y0), xb - xa, s.line(lane.y1 - s.px) - s.line(lane.y0));
          ctx.restore();
        }
      }
    }
    ctx.restore();
  }
  return animating;
}

/** Soft accent band through the traces over the hovered window's extent (drawn beneath the traces). */
export function drawWindowBand(ctx, L, v, pal, t0, t1) {
  const s = snapper(L.dpr);
  const xa = Math.max(L.plot.x0, s.edge(xOf(L, v, t0))), xb = Math.min(L.plot.x1, s.edge(xOf(L, v, t1)));
  if (xb <= xa) return;
  ctx.fillStyle = pal.accentSoft;
  ctx.fillRect(xa, L.traces.y0, xb - xa, L.traces.h);
}

/** {item, win} of the model lane cell under (x, y), or {item, win: null} over an unread stretch; null elsewhere. */
export function hitPrediction(L, v, ps, x, y) {
  if (!ps) return null;
  for (const lane of L.lanes) {
    if (!isPredRow(lane.id) || y < lane.y0 || y >= lane.y1) continue;
    const item = ps.byId.get(lane.id);
    if (!item) return null;
    const t = v.t0 + ((x - L.plot.x0) / L.plot.w) * v.span;
    const win = ps.set ? ps.set.cellAt(passKey(item.head), t) : null;
    return { item, win, t };
  }
  return null;
}
